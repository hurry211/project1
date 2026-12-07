
#include "mfem.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>
using namespace mfem;
constexpr double pi = 3.14159265358979323846;
Mesh seed()
{
   Mesh m(2,17,12,8,2);
   for(int i=0;i<8;++i)
   {
      double t=i*pi/4, x=cos(t),y=sin(t),z=.35/std::max(std::abs(x),std::abs(y));
      m.AddVertex(z*x,z*y);
   }
   m.AddVertex(0.,0.);
   for(int i=0;i<8;++i) m.AddVertex(cos(i*pi/4),sin(i*pi/4));
   for(int i=0;i<8;i+=2) m.AddQuad(8,i,(i+1)%8,(i+2)%8,1);
   for(int i=0;i<8;++i)
   {
      int j=(i+1)%8;
      m.AddQuad(i,9+i,9+j,j,1);
      m.AddBdrSegment(9+i,9+j,1+i/2);
   }
   m.FinalizeQuadMesh(1,0,true);
   m.EnsureNCMesh();
   m.SetCurvature(2);
   return m;
}

double project_circle(Mesh &m)
{
   auto &nodes=*m.GetNodes();
   auto &space=*nodes.FESpace();
   Array<int> dofs;
   Array<int> touched(space.GetNDofs()); touched=0;
   nodes.HostReadWrite();
   double maximum=0.;
   for (int i=0;i<m.GetNBE();++i)
   {
      space.GetBdrElementDofs(i,dofs);
      for(int d:dofs)
      {
         MFEM_VERIFY(d>=0,"Unexpected sign in H1 geometry DOF");
         if(touched[d]) continue;
         touched[d]=1;
         double &x=nodes[space.DofToVDof(d,0)], &y=nodes[space.DofToVDof(d,1)];
         double r=hypot(x,y);
         MFEM_VERIFY(r>0.,"Cannot project zero-radius boundary node");
         maximum=std::max(maximum,std::abs(r-1));
         x/=r;y/=r;
      }
   }
   m.NodesUpdated();
   return maximum;
}

struct GeometryAudit { double area=0,perimeter=0,defect=0,normal_dot=1, angle=0; };
GeometryAudit geometry(Mesh &mesh)
{
   GeometryAudit out;
   const auto &q=IntRules.Get(Geometry::SQUARE,12);
   const auto &s=IntRules.Get(Geometry::SEGMENT,18);
   for(int k=0;k<mesh.GetNE();++k)
   {
      auto *t=mesh.GetElementTransformation(k);
      for(int j=0;j<q.GetNPoints();++j)
      {
         const auto &ip=q.IntPoint(j);t->SetIntPoint(&ip);
         MFEM_VERIFY(t->Jacobian().Det()>0,"Inverted curved leaf");
         out.area+=ip.weight*t->Weight();
      }
   }
   Vector x(2),n(2);
   for(int k=0;k<mesh.GetNBE();++k)
   {
      auto *t=mesh.GetBdrElementTransformation(k);
      for(int j=0;j<s.GetNPoints();++j)
      {
         const auto &ip=s.IntPoint(j);t->SetIntPoint(&ip);t->Transform(ip,x);
         CalcOrtho(t->Jacobian(),n);
         const double r=x.Norml2(), speed=n.Norml2(), dot=(x*n)/(r*speed);
         out.normal_dot=std::min(out.normal_dot,dot);
         out.defect=std::max(out.defect,std::abs(r-1));
         out.perimeter+=ip.weight*speed;
         out.angle+=ip.weight*(x*n)/(r*r);
         double theta=std::atan2(x[1],x[0]); if(theta<0)theta+=2*pi;
         MFEM_VERIFY(mesh.GetBdrAttribute(k)==1+int(theta/(pi/2)),"Arc tag does not match angle");
      }
   }
   MFEM_VERIFY(std::abs(out.angle-2*pi)<1e-7 && out.normal_dot>.99,"Boundary coverage or normal failed");
   return out;
}

void export_leaves(Mesh &mesh, GridFunction &u, const std::string &prefix)
{
   std::ofstream cells(prefix+".cells");
   cells<<std::setprecision(17);
   Vector x(2);
   Array<int> ids;
   for(int e=0;e<mesh.GetNE();++e)
   {
      auto *T=mesh.GetElementTransformation(e);
      for(int j=0;j<3;++j)
      for(int i=0;i<3;++i)
      {
         IntegrationPoint ip;
         ip.Set2(.5*i,.5*j);
         T->Transform(ip,x);
         cells<<x[0]<<' '<<x[1]<<' ';
      }
      for(int j=0;j<2;++j)
      for(int i=0;i<2;++i)
      {
         IntegrationPoint ip;
         ip.Set2(i,j);
         cells<<u.GetValue(e,ip)<<' ';
      }
      u.FESpace()->GetElementDofs(e,ids);
      for(int j:{0,1,3,2}) cells<<ids[j]<<' ';
      cells<<'\n';
   }
   std::ofstream arcs(prefix+".arcs");
   arcs<<std::setprecision(17);
   for(int e=0;e<mesh.GetNBE();++e)
   {
      auto *T=mesh.GetBdrElementTransformation(e);
      arcs<<mesh.GetBdrAttribute(e);
      for(int i=0;i<3;++i)
      {
         IntegrationPoint ip;
         ip.x=.5*i;
         T->Transform(ip,x);
         arcs<<' '<<x[0]<<' '<<x[1];
      }
      arcs<<'\n';
   }
   MFEM_VERIFY(cells && arcs,"Cannot export independent verification data");
}

int main(int argc,char **argv)
{
   if(argc!=4) return 2;
   bool gpu=std::string(argv[1])=="cuda";
   bool adaptive=std::string(argv[2])=="adaptive";
   Device device(gpu?"cuda":"cpu");
   Mesh mesh=seed();
   H1_FECollection basis(1,2);
   L2_FECollection flux_basis(1,2);
   using Clock=std::chrono::steady_clock;
   std::cout<<std::setprecision(16);
   std::cout<<"step,elements,true_dofs,local_dofs,l2_discrete_domain,curved_area,curved_perimeter,max_radial_defect,min_normal_dot,preprojection_defect,relative_linear_residual,marks,end_to_end_s,iterations\n";
   auto begin=Clock::now();
   double last_area_error=1, last_length_error=1, last_defect=1;
   Vector warm;
   for(int k=0;k<std::stoi(argv[3]);++k)
   {
      const double projection=project_circle(mesh);
      const auto geo=geometry(mesh);
      MFEM_VERIFY(std::abs(geo.area-pi)<=last_area_error+1e-9 &&
                  std::abs(geo.perimeter-2*pi)<=last_length_error+1e-9 &&
                  geo.defect<=last_defect+1e-9,"Curve geometry regressed");
      last_area_error=std::abs(geo.area-pi); last_length_error=std::abs(geo.perimeter-2*pi); last_defect=geo.defect;
      FiniteElementSpace space(&mesh,&basis);
      GridFunction u(&space);u=0.;
      if(warm.Size()) { MFEM_VERIFY(warm.Size()==u.Size(),"Transfer size mismatch");u=warm; }
      FunctionCoefficient exact([](const Vector&p)
      {
         return std::exp(-140*((p[0]-.86)*(p[0]-.86)+(p[1]-.28)*(p[1]-.28)));
      });
      FunctionCoefficient source([](const Vector&p)
      {
         double q=140*((p[0]-.86)*(p[0]-.86)+(p[1]-.28)*(p[1]-.28));
         return 560*(1-q)*exp(-q);
      });
      ConstantCoefficient one(1.);
      const auto &q=IntRules.Get(Geometry::SQUARE,59);
      Array<int> bdr(4),ess;bdr=1;
      u.ProjectBdrCoefficient(exact,bdr);space.GetEssentialTrueDofs(bdr,ess);
      LinearForm f(&space);f.AddDomainIntegrator(new DomainLFIntegrator(source,&q));f.Assemble();
      BilinearForm a(&space);
      auto *integ=new DiffusionIntegrator(one,&q);
      a.AddDomainIntegrator(integ);a.Assemble();
      OperatorPtr A;Vector X,B;
      a.FormLinearSystem(ess,u,f,A,X,B,1);
      if(gpu) A.As<SparseMatrix>()->UseGPUSparse(true);
      CGSolver cg;cg.iterative_mode=true;cg.SetOperator(*A);cg.SetRelTol(1e-12);cg.SetMaxIter(6000);cg.SetPrintLevel(-1);
      cg.Mult(B,X);
      MFEM_VERIFY(cg.GetConverged(),"CG failed");
      Vector residual(B.Size()); A->Mult(X,residual);residual-=B;
      double rel=residual.Norml2()/B.Norml2();
      a.RecoverFEMSolution(X,f,u);
      const IntegrationRule *rules[Geometry::NumGeom]={};
      rules[Geometry::SQUARE]=&q;
      double error=u.ComputeL2Error(exact,rules);
      Array<int> marked;
      if(adaptive)
      {
         FiniteElementSpace flux(&mesh,&flux_basis,2);
         KellyErrorEstimator estimator(*integ,u,flux);
         const auto &jumps=estimator.GetLocalErrors();
         std::vector<double> eta(mesh.GetNE());
         std::vector<int> sorted(mesh.GetNE());
         std::iota(sorted.begin(),sorted.end(),0);
         Vector lap;
         for(int e:sorted)
         {
            u.GetLaplacians(e,q,lap);
            auto *t=mesh.GetElementTransformation(e);
            double area=0,volume=0;
            for(int j=0;j<q.GetNPoints();++j)
            {
               auto &ip=q.IntPoint(j);t->SetIntPoint(&ip);
               const double w=ip.weight*t->Weight(), val=source.Eval(*t,ip)+lap[j];
               area+=w;volume+=w*val*val;
            }
            eta[e]=area*volume+jumps[e]*jumps[e];
         }
         std::stable_sort(sorted.begin(),sorted.end(),[&](int x,int y){return eta[x]>eta[y];});
         double half=.5*std::accumulate(eta.begin(),eta.end(),0.),sum=0;
         std::ofstream indicators("adaptive-"+std::to_string(k)+".indicator");
         indicators<<std::setprecision(17);
         for(int e:sorted) indicators<<e<<' '<<eta[e]<<'\n';
         for(int e:sorted)
         {
            if(marked.Size()>=std::max(1,mesh.GetNE()/4)||sum>=half)break;
            marked.Append(e);sum+=eta[e];
         }
      }
      std::string prefix=std::string(argv[2])+"-"+std::to_string(k);
      export_leaves(mesh,u,prefix);
      if(const auto *P=space.GetConformingProlongation())
      {
         std::ofstream con(prefix+".constraints");
         con<<std::setprecision(17);
         auto *I=P->HostReadI(), *J=P->HostReadJ();
         auto *D=P->HostReadData(), *U=u.HostRead();
         for(int i=0;i<P->Height();++i)
         for(int j=I[i];j<I[i+1];++j)
         { con<<i<<' '<<J[j]<<' '<<D[j]<<' '<<U[i]<<'\n'; }
      }
      std::ofstream mesh_out(prefix+".mesh"), field_out(prefix+".gf");
      mesh_out<<std::setprecision(17);field_out<<std::setprecision(17);mesh.Print(mesh_out);u.Save(field_out);
      std::cout<<k<<','<<mesh.GetNE()<<','<<space.GetTrueVSize()<<','<<u.Size()<<','<<error<<','<<geo.area<<','
               <<geo.perimeter<<','<<geo.defect<<','<<geo.normal_dot<<','<<projection<<','<<rel<<','<<marked.Size()<<','
               <<std::chrono::duration<double>(Clock::now()-begin).count()<<','<<cg.GetNumIterations()<<std::endl;
      if(k+1<std::stoi(argv[3]))
      {
         if(adaptive) mesh.GeneralRefinement(marked,1,1);
         else mesh.UniformRefinement();
         const auto &ref=mesh.GetRefinementTransforms();
         space.Update();u.Update();warm=u;
         std::ofstream transfer(prefix+".transfer");
         transfer<<std::setprecision(17);
         for(int e=0;e<mesh.GetNE();++e)
         {
            const auto &embedding=ref.embeddings[e];
            const auto &pm=ref.point_matrices[embedding.geom](embedding.matrix);
            for (int j=0;j<4;++j)
            {
               IntegrationPoint ip;
               ip.Set2(j==1||j==2,j>=2);
               transfer<<embedding.parent<<' '<<pm(0,j)<<' '<<pm(1,j)<<' '<<u.GetValue(e,ip)<<'\n';
            }
         }
      }
   }
}


