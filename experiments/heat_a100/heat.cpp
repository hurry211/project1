#include "mfem.hpp"
#ifdef MFEM_USE_CUDA
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

using namespace mfem;
using namespace std;

namespace
{
constexpr double pi = 3.14159265358979323846;
constexpr double final_time = 0.5;

double Mode(const Vector &x) { return sin(pi*x[0])*sin(pi*x[1]); }

void Export(Mesh &mesh, GridFunction &field, int p, const string &prefix)
{
   field.HostRead();
   ofstream mesh_out(prefix + ".mesh"), gf_out(prefix + ".gf"), cells(prefix + ".csv");
   mesh_out << setprecision(17);
   gf_out << setprecision(17);
   cells << setprecision(17);
   mesh.Print(mesh_out);
   field.Save(gf_out);
   // Export the same field in portable tensor-product nodal form for offline integration.
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      auto &map = *mesh.GetElementTransformation(e);
      Vector corner(2), opposite(2);
      IntegrationPoint ip;
      ip.Set2(0.0, 0.0);
      map.Transform(ip, corner);
      ip.Set2(1.0, 1.0);
      map.Transform(ip, opposite);
      cells << corner[0] << ',' << corner[1] << ',' << opposite[0] << ',' << opposite[1];
      for (int j = 0; j <= p; ++j)
      {
         for (int i = 0; i <= p; ++i)
         {
            ip.Set2(double(i)/p, double(j)/p);
            cells << ',' << field.GetValue(e, ip);
         }
      }
      cells << '\n';
   }
   MFEM_VERIFY(mesh_out && gf_out && cells, "unable to export heat solution");
}
}

int main(int argc, char **argv)
{
#ifdef MFEM_USE_MPI
   Mpi::Init(argc, argv);
   Hypre::Init();
   MFEM_VERIFY(Mpi::WorldSize() == 1, "heat_a100 requires one MPI rank");
#endif
   MFEM_VERIFY(argc == 7, "heat_a100 cpu/cuda n p dt_denominator variable/wrong-constant prefix");
   const string backend = argv[1], variant = argv[5], prefix = argv[6];
   const int n = stoi(argv[2]), p = stoi(argv[3]), denominator = stoi(argv[4]);
   MFEM_VERIFY(backend == "cuda" || backend == "cpu", "unknown backend");
   MFEM_VERIFY(n > 0 && (p == 1 || p == 2) && denominator > 0 && denominator % 2 == 0,
               "invalid heat grid or time step");
   MFEM_VERIFY(variant == "variable" || variant == "wrong-constant", "unknown diffusion coefficient");
   const bool wrong = variant == "wrong-constant";
   const double dt = 1.0 / denominator;
#ifndef MFEM_USE_CUDA
   MFEM_VERIFY(backend == "cpu", "heat_a100 was built with CPU-only MFEM");
#endif
   Device device(backend.c_str());
   device.Print();

   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, true, 1.0, 1.0);
   H1_FECollection collection(p, 2);
   FiniteElementSpace space(&mesh, &collection);
   Array<int> boundary(mesh.bdr_attributes.Max()), essential;
   boundary = 1;
   space.GetEssentialTrueDofs(boundary, essential);

   // Evolve v = u - xy*t/10 with homogeneous boundary data. The wrong-kappa run
   // uses the original forcing and boundary data, so its lifted forcing includes -yt/20.
   FunctionCoefficient exponential_load([](const Vector &x)
   {
      return (2*pi*pi*(1.0 + x[0]/2) - 1.0)*Mode(x) - 0.5*pi*cos(pi*x[0])*sin(pi*x[1]);
   });
   FunctionCoefficient linear_load([wrong](const Vector &x) { return wrong ? -x[1]/20 : 0.0; });
   FunctionCoefficient half_kappa([dt, wrong](const Vector &x)
   {
      return 0.5*dt*(wrong ? 1.0 : 1.0 + x[0]/2);
   });
   const IntegrationRule &high_order = IntRules.Get(Geometry::SQUARE, 2*p + 16);
   LinearForm exponential(&space), linear(&space);
   exponential.AddDomainIntegrator(new DomainLFIntegrator(exponential_load, &high_order));
   linear.AddDomainIntegrator(new DomainLFIntegrator(linear_load, &high_order));
   exponential.Assemble();
   linear.Assemble();

   BilinearForm mass(&space), diffusion(&space), left(&space);
   for (auto *form : {&mass, &diffusion, &left}) { form->SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   mass.AddDomainIntegrator(new MassIntegrator);
   diffusion.AddDomainIntegrator(new DiffusionIntegrator(half_kappa));
   left.AddDomainIntegrator(new MassIntegrator);
   left.AddDomainIntegrator(new DiffusionIntegrator(half_kappa));
   mass.Assemble();
   diffusion.Assemble();
   left.Assemble();

   OperatorHandle system;
   left.FormSystemMatrix(essential, system);
   OperatorJacobiSmoother jacobi(left, essential);
   CGSolver pcg;
   pcg.SetOperator(*system);
   pcg.SetPreconditioner(jacobi);
   pcg.SetRelTol(1e-12);
   pcg.SetAbsTol(0.0);
   pcg.SetMaxIter(3000);
   pcg.SetPrintLevel(0);
   pcg.iterative_mode = true;

   FunctionCoefficient initial(Mode);
   GridFunction field(&space);
   field.ProjectCoefficient(initial);
   field.SetSubVector(essential, 0.0);
   Vector rhs(space.GetVSize()), work(space.GetVSize());
   int maximum_iterations = 0;
   double maximum_residual = 0.0;
   cout << setprecision(17);
   StopWatch elapsed;
   elapsed.Start();
   for (int step = 0; step < denominator / 2; ++step)
   {
      const double t0 = step*dt, t1 = (step + 1)*dt;
      mass.Mult(field, rhs);
      diffusion.Mult(field, work);
      rhs -= work;
      rhs.Add(0.5*dt*(exp(-t0) + exp(-t1)), exponential);
      rhs.Add(0.5*dt*(t0 + t1), linear);
      rhs.SetSubVector(essential, 0.0);
      pcg.Mult(rhs, field);
      system->Mult(field, work);
      work -= rhs;
      const double residual = work.Norml2() / rhs.Norml2();
      cout << "step," << step + 1 << ',' << t1 << ',' << pcg.GetNumIterations() << ','
           << residual << ',' << pcg.GetConverged() << endl;
      MFEM_VERIFY(pcg.GetConverged() && isfinite(residual), "heat PCG failed");
      maximum_iterations = max(maximum_iterations, pcg.GetNumIterations());
      maximum_residual = max(maximum_residual, residual);
   }
#ifdef MFEM_USE_CUDA
   if (backend == "cuda")
   {
      const auto status = cudaDeviceSynchronize();
      MFEM_VERIFY(status == cudaSuccess, cudaGetErrorString(status));
   }
#endif
   const double seconds = elapsed.RealTime();
   FunctionCoefficient lift([](const Vector &x) { return 0.1*final_time*x[0]*x[1]; });
   GridFunction lifted(&space);
   lifted.ProjectCoefficient(lift);
   field += lifted;

   FunctionCoefficient exact([](const Vector &x)
   {
      return exp(-final_time)*Mode(x) + 0.1*final_time*x[0]*x[1];
   });
   const IntegrationRule *rules[Geometry::NumGeom] = {};
   rules[Geometry::SQUARE] = &high_order;
   const double l2 = field.ComputeL2Error(exact, rules);
   MFEM_VERIFY(isfinite(l2), "non-finite MFEM L2 error");
   Export(mesh, field, p, prefix);
   cout << "heat," << n << ',' << p << ',' << denominator << ',' << variant << ','
        << space.GetVSize() << ',' << l2 << ',' << maximum_iterations << ','
        << maximum_residual << ',' << seconds << endl;
}
