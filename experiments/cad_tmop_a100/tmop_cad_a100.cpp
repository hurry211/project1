// OpenCASCADE/STEP CAD curved Q2 mesh + MFEM CUDA PA TMOP optimization + PDE solve on A100.
#include "mfem.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace mfem;
using namespace std;

namespace
{
constexpr double PI = 3.14159265358979323846;

void SyncCuda()
{
   cudaError_t st = cudaDeviceSynchronize();
   MFEM_VERIFY(st == cudaSuccess, cudaGetErrorString(st));
}

// Smooth manufactured solution on the perforated CAD plate [0,2]x[0,1] \ (D1 U D2)
// u*(x,y) = sin(pi*x)*cos(pi*y) + 0.35*x*x + 0.25*y
double ExactU(const Vector &p)
{
   return sin(PI * p[0]) * cos(PI * p[1]) + 0.35 * p[0] * p[0] + 0.25 * p[1];
}

void GradExactU(const Vector &p, Vector &g)
{
   g.SetSize(2);
   g[0] = PI * cos(PI * p[0]) * cos(PI * p[1]) + 0.70 * p[0];
   g[1] = -PI * sin(PI * p[0]) * sin(PI * p[1]) + 0.25;
}

double Kappa(const Vector &p)
{
   return 1.0 + 0.25 * p[0] + 0.15 * p[1];
}

double SourceF(const Vector &p)
{
   // f = -div(kappa grad u) = -(grad kappa . grad u + kappa * laplacian u)
   Vector g(2);
   GradExactU(p, g);
   const double lap = -2.0 * PI * PI * sin(PI * p[0]) * cos(PI * p[1]) + 0.70;
   return -(0.25 * g[0] + 0.15 * g[1] + Kappa(p) * lap);
}

// Boundary flux kappa * grad(u) . n by attribute:
// 1: x=0 (Dirichlet), 2: x=2 (Dirichlet)
// 3: y=0 (Neumann, n=(0,-1)), 4: y=1 (Neumann, n=(0,1))
// 5: circle1 center (0.65, 0.50), r=0.20 (outward into hole: (0.65-x, 0.50-y)/r)
// 6: circle2 center (1.35, 0.50), r=0.16 (outward into hole: (1.35-x, 0.50-y)/r)
class CadNeumannCoeff : public Coefficient
{
public:
   double Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      Vector p(2), g(2);
      T.Transform(ip, p);
      GradExactU(p, g);
      const double k = Kappa(p);
      const int attr = T.Attribute;
      double nx = 0.0, ny = 0.0;
      if (attr == 3) { nx = 0.0; ny = -1.0; }
      else if (attr == 4) { nx = 0.0; ny = 1.0; }
      else if (attr == 5)
      {
         const double dx = 0.65 - p[0], dy = 0.50 - p[1];
         const double r = hypot(dx, dy);
         nx = dx / r; ny = dy / r;
      }
      else if (attr == 6)
      {
         const double dx = 1.35 - p[0], dy = 0.50 - p[1];
         const double r = hypot(dx, dy);
         nx = dx / r; ny = dy / r;
      }
      return k * (g[0] * nx + g[1] * ny);
   }
};

struct QualityStats
{
   double min_detJ;
   double max_detJ;
   double area;
   double mean_mu2;
   double max_mu2;
   int inverted_qpts;
   int total_qpts;
};

QualityStats MeasureQuality(Mesh &mesh, int quad_order = 8)
{
   const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, quad_order);
   const int ne = mesh.GetNE();
   double min_det = numeric_limits<double>::infinity();
   double max_det = -numeric_limits<double>::infinity();
   double area = 0.0;
   double sum_mu2 = 0.0;
   double max_mu2 = 0.0;
   int inv = 0;
   int total = 0;

   for (int e = 0; e < ne; ++e)
   {
      ElementTransformation *T = mesh.GetElementTransformation(e);
      for (int q = 0; q < ir.GetNPoints(); ++q)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         T->SetIntPoint(&ip);
         const DenseMatrix &J = T->Jacobian();
         const double det = J.Det();
         const double frob2 = J(0, 0) * J(0, 0) + J(0, 1) * J(0, 1)
                            + J(1, 0) * J(1, 0) + J(1, 1) * J(1, 1);
         const double mu2 = (det > 0.0) ? (0.5 * frob2 / det - 1.0) : 1e30;
         min_det = min(min_det, det);
         max_det = max(max_det, det);
         if (det <= 0.0) { ++inv; }
         const double w_phys = ip.weight * fabs(det);
         area += w_phys;
         sum_mu2 += mu2 * w_phys;
         max_mu2 = max(max_mu2, mu2);
         ++total;
      }
   }
   return {min_det, max_det, area, sum_mu2 / max(area, 1e-30), max_mu2, inv, total};
}

void PrintQuality(const string &tag, const QualityStats &q)
{
   cout << setprecision(17)
        << "quality," << tag
        << ",min_detJ=" << q.min_detJ
        << ",max_detJ=" << q.max_detJ
        << ",area=" << q.area
        << ",mean_mu2=" << q.mean_mu2
        << ",max_mu2=" << q.max_mu2
        << ",inverted_qpts=" << q.inverted_qpts
        << ",total_qpts=" << q.total_qpts << endl;
}

void PerturbInteriorNodes(Mesh &mesh, FiniteElementSpace &fes_nodes, GridFunction &x,
                          double amp_factor, double &max_bdr_drift_out)
{
   const GridFunction x_before(x);
   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   Array<int> bdr_vdofs;
   fes_nodes.GetEssentialVDofs(ess_bdr, bdr_vdofs);

   // Estimate local element spacing per vertex/node
   const int ndofs = fes_nodes.GetNDofs();
   Vector h0(ndofs);
   h0 = numeric_limits<double>::infinity();
   Array<int> edofs;
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      fes_nodes.GetElementDofs(e, edofs);
      const double he = mesh.GetElementSize(e);
      for (int j = 0; j < edofs.Size(); ++j)
      {
         h0(edofs[j]) = min(h0(edofs[j]), he);
      }
   }

   double *xp = x.HostReadWrite();
   const int vdim = 2;
   // Ordering::byNODES -> component c at index c*ndofs + i
   for (int i = 0; i < ndofs; ++i)
   {
      const double px = xp[i];
      const double py = xp[ndofs + i];
      const double dx = amp_factor * h0(i) * sin(2.0 * PI * px) * sin(PI * py);
      const double dy = amp_factor * h0(i) * cos(1.5 * PI * px) * sin(2.0 * PI * py);
      xp[i] += dx;
      xp[ndofs + i] += dy;
   }
   // Zero perturbation strictly on boundary vdofs
   for (int k = 0; k < bdr_vdofs.Size(); ++k)
   {
      if (bdr_vdofs[k] == -1)
      {
         xp[k] = x_before(k);
      }
   }
   // Verify max boundary drift
   max_bdr_drift_out = 0.0;
   for (int k = 0; k < bdr_vdofs.Size(); ++k)
   {
      if (bdr_vdofs[k] == -1)
      {
         max_bdr_drift_out = max(max_bdr_drift_out, fabs(xp[k] - x_before(k)));
      }
   }
   (void)vdim;
}

struct SolveSummary
{
   int dofs;
   int iters;
   double rel_res;
   double l2_err;
   double h1_semi_err;
   double solve_s;
};

SolveSummary SolveMixedCADPoisson(Mesh &mesh, int order, const string &export_qp_csv)
{
   const QualityStats q = MeasureQuality(mesh, 8);
   MFEM_VERIFY(q.min_detJ > 0.0 && q.inverted_qpts == 0,
               "Pre-solve Jacobian gate rejected mesh: min_detJ=" << q.min_detJ);

   StopWatch timer;
   timer.Start();

   H1_FECollection fec(order, 2);
   FiniteElementSpace fes(&mesh, &fec);
   const int dofs = fes.GetTrueVSize();

   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 0;
   // Attributes 1 (inlet x=0) and 2 (outlet x=2) are Dirichlet; 3,4,5,6 are Neumann
   if (ess_bdr.Size() >= 1) { ess_bdr[0] = 1; }
   if (ess_bdr.Size() >= 2) { ess_bdr[1] = 1; }
   Array<int> ess_tdof;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof);

   Array<int> neu_bdr(mesh.bdr_attributes.Max());
   neu_bdr = 0;
   for (int attr = 3; attr <= mesh.bdr_attributes.Max(); ++attr)
   {
      neu_bdr[attr - 1] = 1;
   }

   FunctionCoefficient kappa_coeff(Kappa);
   FunctionCoefficient src_coeff(SourceF);
   FunctionCoefficient exact_coeff(ExactU);
   VectorFunctionCoefficient grad_exact_coeff(2, GradExactU);
   CadNeumannCoeff neu_coeff;

   BilinearForm a(&fes);
   a.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   a.AddDomainIntegrator(new DiffusionIntegrator(kappa_coeff));
   a.Assemble();

   LinearForm b(&fes);
   b.AddDomainIntegrator(new DomainLFIntegrator(src_coeff));
   b.AddBoundaryIntegrator(new BoundaryLFIntegrator(neu_coeff), neu_bdr);
   b.Assemble();

   GridFunction u(&fes);
   u = 0.0;
   u.ProjectBdrCoefficient(exact_coeff, ess_bdr);

   OperatorPtr A;
   Vector X, B;
   a.FormLinearSystem(ess_tdof, u, b, A, X, B);

   OperatorJacobiSmoother prec(a, ess_tdof);
   CGSolver cg;
   cg.SetRelTol(1e-13);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(8000);
   cg.SetPrintLevel(0);
   cg.SetOperator(*A);
   cg.SetPreconditioner(prec);
   cg.Mult(B, X);

   Vector r(B.Size());
   A->Mult(X, r);
   r -= B;
   const double rel_res = r.Norml2() / B.Norml2();
   MFEM_VERIFY(cg.GetConverged() && rel_res <= 1e-10,
               "Curved CAD PCG failed: rel_res=" << rel_res);

   a.RecoverFEMSolution(X, b, u);
   SyncCuda();
   const double solve_s = timer.RealTime();

   const IntegrationRule *irs[Geometry::NumGeom];
   for (int g = 0; g < Geometry::NumGeom; ++g) { irs[g] = nullptr; }
   irs[Geometry::SQUARE] = &IntRules.Get(Geometry::SQUARE, 10);

   const double l2_err = u.ComputeL2Error(exact_coeff, irs);
   const double h1_full = u.ComputeH1Error(&exact_coeff, &grad_exact_coeff, irs);
   const double h1_semi_err = sqrt(max(0.0, h1_full * h1_full - l2_err * l2_err));

   if (!export_qp_csv.empty() && export_qp_csv != "-")
   {
      ofstream ofs(export_qp_csv);
      ofs << setprecision(17);
      ofs << "x,y,weight,uh,grad_x,grad_y\n";
      const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 6);
      Vector p(2), grad_u(2);
      for (int e = 0; e < mesh.GetNE(); ++e)
      {
         ElementTransformation *T = mesh.GetElementTransformation(e);
         for (int q_idx = 0; q_idx < ir.GetNPoints(); ++q_idx)
         {
            const IntegrationPoint &ip = ir.IntPoint(q_idx);
            T->SetIntPoint(&ip);
            T->Transform(ip, p);
            const double val = u.GetValue(*T, ip);
            u.GetGradient(*T, grad_u);
            const double w_phys = ip.weight * T->Weight();
            ofs << p[0] << ',' << p[1] << ',' << w_phys << ','
                << val << ',' << grad_u[0] << ',' << grad_u[1] << '\n';
         }
      }
   }

   return {dofs, cg.GetNumIterations(), rel_res, l2_err, h1_semi_err, solve_s};
}
} // namespace

int main(int argc, char **argv)
{
   Mpi::Init(argc, argv);
   Hypre::Init();
   Device device("cuda", 0);

   // Modes:
   //   reject-inverted <msh_file>
   //   tmop-solve <msh_file> <order> <qp_csv_or_dash>
   //   convergence-solve <msh_file> <order> <qp_csv_or_dash>
   MFEM_VERIFY(argc >= 3, "Usage: tmop_cad_a100 <reject-inverted|tmop-solve|convergence-solve> <msh_file> ...");
   const string mode = argv[1];
   const string msh_file = argv[2];

   Mesh mesh(msh_file.c_str(), 1, 1, false);
   MFEM_VERIFY(mesh.Dimension() == 2, "Expected 2D CAD mesh");

   // Ensure curved Q2 nodal space with Ordering::byNODES for TMOP PA support
   H1_FECollection fec_nodes(2, 2);
   FiniteElementSpace fes_nodes(&mesh, &fec_nodes, 2, Ordering::byNODES);
   if (mesh.GetNodes() == nullptr ||
       mesh.GetNodes()->FESpace()->GetOrdering() != Ordering::byNODES ||
       mesh.GetNodes()->FESpace()->GetMaxElementOrder() < 2)
   {
      GridFunction *new_nodes = new GridFunction(&fes_nodes);
      if (mesh.GetNodes() != nullptr)
      {
         VectorGridFunctionCoefficient nodes_coeff(mesh.GetNodes());
         new_nodes->ProjectCoefficient(nodes_coeff);
      }
      mesh.SetNodalGridFunction(new_nodes, true);
   }
   GridFunction *x_ptr = mesh.GetNodes();
   MFEM_VERIFY(x_ptr != nullptr && x_ptr->FESpace()->GetOrdering() == Ordering::byNODES,
               "Failed to set Ordering::byNODES curved nodal space");
   FiniteElementSpace *nodes_fes = x_ptr->FESpace();

   if (mode == "reject-inverted")
   {
      double bdr_drift = 0.0;
      PerturbInteriorNodes(mesh, *nodes_fes, *x_ptr, 1.80, bdr_drift);
      const QualityStats q = MeasureQuality(mesh, 8);
      PrintQuality("inverted_control", q);
      if (q.min_detJ <= 0.0 || q.inverted_qpts > 0)
      {
         cout << "status=REJECTED_INVERTED_MESH,min_detJ=" << setprecision(17) << q.min_detJ << endl;
         return 0;
      }
      MFEM_ABORT("Inverted mesh negative control was NOT rejected!");
   }

   if (mode == "convergence-solve")
   {
      MFEM_VERIFY(argc == 5, "convergence-solve <msh_file> <order> <qp_csv_or_dash>");
      const int order = stoi(argv[3]);
      const string qp_csv = argv[4];
      const QualityStats q = MeasureQuality(mesh, 8);
      PrintQuality("cad_raw", q);
      const SolveSummary s = SolveMixedCADPoisson(mesh, order, qp_csv);
      cout << setprecision(17)
           << "solve_summary,tag=cad_raw"
           << ",ne=" << mesh.GetNE()
           << ",dofs=" << s.dofs
           << ",iters=" << s.iters
           << ",rel_res=" << s.rel_res
           << ",l2_err=" << s.l2_err
           << ",h1_semi_err=" << s.h1_semi_err
           << ",solve_s=" << s.solve_s << endl;
      return 0;
   }

   MFEM_VERIFY(mode == "tmop-solve" && argc == 5, "tmop-solve <msh_file> <order> <qp_csv_or_dash>");
   const int order = stoi(argv[3]);
   const string qp_csv = argv[4];

   const QualityStats q_raw = MeasureQuality(mesh, 8);
   PrintQuality("cad_raw", q_raw);

   const GridFunction x_bdr_ref(*x_ptr);
   double bdr_drift_perturb = 0.0;
   // Deterministic interior distortion (preserves curved STEP hole boundaries and positivity)
   PerturbInteriorNodes(mesh, *nodes_fes, *x_ptr, 0.15, bdr_drift_perturb);
   mesh.NodesUpdated();
   const QualityStats q_dist = MeasureQuality(mesh, 8);
   PrintQuality("distorted_before_tmop", q_dist);
   MFEM_VERIFY(q_dist.min_detJ > 0.0, "Perturbed starting mesh unexpectedly inverted; reduce amplitude");

   const SolveSummary s_dist = SolveMixedCADPoisson(mesh, order, "-");
   cout << setprecision(17)
        << "solve_summary,tag=distorted_before_tmop"
        << ",ne=" << mesh.GetNE()
        << ",dofs=" << s_dist.dofs
        << ",iters=" << s_dist.iters
        << ",rel_res=" << s_dist.rel_res
        << ",l2_err=" << s_dist.l2_err
        << ",h1_semi_err=" << s_dist.h1_semi_err
        << ",solve_s=" << s_dist.solve_s << endl;

   // Setup MFEM CUDA Partial-Assembly TMOP polyconvex shape optimization (TMOP_Metric_002)
   TMOP_Metric_002 metric;
   TargetConstructor tc(TargetConstructor::IDEAL_SHAPE_UNIT_SIZE);
   tc.SetNodes(x_bdr_ref);
   auto *tmop_integ = new TMOP_Integrator(&metric, &tc);
   const int tmop_quad_order = 6;
   tmop_integ->SetIntegrationRules(IntRules, tmop_quad_order);

   NonlinearForm a(nodes_fes);
   a.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   a.AddDomainIntegrator(tmop_integ);
   a.Setup();

   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   a.SetEssentialBC(ess_bdr);

   const double init_energy = a.GetGridFunctionEnergy(*x_ptr);

   MINRESSolver minres;
   OperatorJacobiSmoother jacobi;
   jacobi.SetPositiveDiagonal(true);
   minres.SetPreconditioner(jacobi);
   minres.SetMaxIter(400);
   minres.SetRelTol(1e-10);
   minres.SetAbsTol(0.0);
   minres.SetPrintLevel(0);

   double min_det_tracker = q_dist.min_detJ;
   const IntegrationRule &ir_tmop = IntRules.Get(Geometry::SQUARE, tmop_quad_order);
   TMOPNewtonSolver solver(ir_tmop, 0);
   solver.SetIntegrationRules(IntRules, tmop_quad_order);
   solver.SetPreconditioner(minres);
   solver.SetMinDetPtr(&min_det_tracker);
   solver.SetMinimumDeterminantThreshold(0.0);
   solver.EnsurePositiveDeterminantBound(mesh, 4, 4);
   solver.SetMaxIter(40);
   solver.SetRelTol(1e-8);
   solver.SetAbsTol(0.0);
   solver.SetPrintLevel(0);
   solver.SetOperator(a);

   StopWatch tmop_timer;
   tmop_timer.Start();
   Vector zero_rhs;
   solver.Mult(zero_rhs, *x_ptr);
   SyncCuda();
   const double tmop_s = tmop_timer.RealTime();
   x_ptr->HostRead();
   mesh.NodesUpdated();

   const double final_energy = a.GetGridFunctionEnergy(*x_ptr);
   const QualityStats q_opt = MeasureQuality(mesh, 8);
   PrintQuality("after_tmop", q_opt);

   // Check boundary nodes stayed fixed on CAD STEP geometry
   Array<int> bdr_vdofs;
   nodes_fes->GetEssentialVDofs(ess_bdr, bdr_vdofs);
   double max_bdr_drift_tmop = 0.0;
   const double *x_opt_h = x_ptr->HostRead();
   const double *x_ref_h = x_bdr_ref.HostRead();
   for (int k = 0; k < bdr_vdofs.Size(); ++k)
   {
      if (bdr_vdofs[k] == -1)
      {
         max_bdr_drift_tmop = max(max_bdr_drift_tmop, fabs(x_opt_h[k] - x_ref_h[k]));
      }
   }

   cout << setprecision(17)
        << "tmop_metrics,init_energy=" << init_energy
        << ",final_energy=" << final_energy
        << ",tmop_iters=" << solver.GetNumIterations()
        << ",tmop_converged=" << (solver.GetConverged() ? 1 : 0)
        << ",tmop_wall_s=" << tmop_s
        << ",max_bdr_drift=" << max_bdr_drift_tmop << endl;

   const SolveSummary s_opt = SolveMixedCADPoisson(mesh, order, qp_csv);
   cout << setprecision(17)
        << "solve_summary,tag=after_tmop"
        << ",ne=" << mesh.GetNE()
        << ",dofs=" << s_opt.dofs
        << ",iters=" << s_opt.iters
        << ",rel_res=" << s_opt.rel_res
        << ",l2_err=" << s_opt.l2_err
        << ",h1_semi_err=" << s_opt.h1_semi_err
        << ",solve_s=" << s_opt.solve_s << endl;
   return 0;
}
