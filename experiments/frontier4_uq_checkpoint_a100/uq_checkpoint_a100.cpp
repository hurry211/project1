// Bit-exact CUDA Crank-Nicolson checkpoint/restart and 2D Gauss-Legendre UQ ensemble on A100.
#include "mfem.hpp"
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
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

// ---------- Mode 1: Bit-exact Checkpoint / Restart for Transient Heat PDE ----------
// u*(x,y,t) = exp(-t) * sin(pi*x) * sin(pi*y)
// kappa(x,y) = 1.0 + 0.4*x + 0.3*y
// f(x,y,t) = u_t - div(kappa * grad u)
double HeatExact(const Vector &x, double t)
{
   return exp(-t) * sin(PI * x[0]) * sin(PI * x[1]);
}

double HeatKappa(const Vector &x)
{
   return 1.0 + 0.4 * x[0] + 0.3 * x[1];
}

double HeatSource(const Vector &x, double t)
{
   const double px = x[0], py = x[1];
   const double sx = sin(PI * px), cx = cos(PI * px);
   const double sy = sin(PI * py), cy = cos(PI * py);
   const double k = HeatKappa(x);
   const double u = exp(-t) * sx * sy;
   const double grad_dot = exp(-t) * (0.4 * PI * cx * sy + 0.3 * PI * sx * cy);
   const double lap = -2.0 * PI * PI * u;
   return -u - (grad_dot + k * lap);
}

void WriteBinaryField(const string &path, const Vector &v)
{
   const double *h = v.HostRead();
   ofstream ofs(path, ios::binary);
   MFEM_VERIFY(ofs.good(), "Cannot open output binary file: " << path);
   const int n = v.Size();
   ofs.write(reinterpret_cast<const char *>(&n), sizeof(int));
   ofs.write(reinterpret_cast<const char *>(h), sizeof(double) * n);
   MFEM_VERIFY(ofs.good(), "Failed writing field binary: " << path);
}

void ReadBinaryField(const string &path, Vector &v)
{
   ifstream ifs(path, ios::binary);
   MFEM_VERIFY(ifs.good(), "Cannot open checkpoint binary file: " << path);
   int n = -1;
   ifs.read(reinterpret_cast<char *>(&n), sizeof(int));
   MFEM_VERIFY(ifs.good() && n == v.Size(), "Checkpoint DOF mismatch: " << n << " vs " << v.Size());
   double *h = v.HostWrite();
   ifs.read(reinterpret_cast<char *>(h), sizeof(double) * n);
   MFEM_VERIFY(ifs.good(), "Failed reading checkpoint binary: " << path);
}

int RunCheckpoint(int argc, char **argv)
{
   // Args: checkpoint <action: run|diff> <args...>
   // run <n> <order> <dt> <start_step> <end_step> <load_ckpt_or_dash> <save_final>
   MFEM_VERIFY(argc >= 3, "checkpoint <run|diff> ...");
   const string action = argv[2];

   Mesh mesh = Mesh::MakeCartesian2D(64, 64, Element::QUADRILATERAL, false, 1.0, 1.0);
   H1_FECollection fec(2, 2);
   FiniteElementSpace fes(&mesh, &fec);
   const int dofs = fes.GetTrueVSize();

   if (action == "diff")
   {
      MFEM_VERIFY(argc == 5, "checkpoint diff <bin_a> <bin_b>");
      GridFunction a(&fes), b(&fes);
      ReadBinaryField(argv[3], a);
      ReadBinaryField(argv[4], b);
      Vector diff(dofs);
      subtract(a, b, diff);
      const double max_abs = diff.Normlinf();
      // Compute exact continuous L2 difference using MFEM quadrature
      GridFunctionCoefficient coeff_a(&a);
      FunctionCoefficient zero_c([](const Vector &) { return 0.0; });
      GridFunction dgf(&fes);
      dgf = diff;
      const double l2_diff = dgf.ComputeL2Error(zero_c);
      cout << setprecision(17)
           << "ckpt_diff,dofs=" << dofs
           << ",l2_diff=" << l2_diff
           << ",max_abs_diff=" << max_abs << endl;
      return 0;
   }

   MFEM_VERIFY(action == "run" && argc == 10,
               "checkpoint run <n> <p> <dt> <start_step> <end_step> <load_ckpt_or_-> <save_bin>");
   const int n = stoi(argv[3]);
   const int p = stoi(argv[4]);
   const double dt = stod(argv[5]);
   const int step_start = stoi(argv[6]);
   const int step_end = stoi(argv[7]);
   const string load_ckpt = argv[8];
   const string save_bin = argv[9];
   MFEM_VERIFY(n == 64 && p == 2, "Use n=64 p=2 for reproducible audit");

   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   Array<int> ess_tdof;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof);

   FunctionCoefficient kappa_coeff(HeatKappa);
   ProductCoefficient half_dt_kappa(0.5 * dt, kappa_coeff);

   BilinearForm mass(&fes), diffusion(&fes), left(&fes);
   for (auto *form : {&mass, &diffusion, &left})
   {
      form->SetAssemblyLevel(AssemblyLevel::PARTIAL);
   }
   mass.AddDomainIntegrator(new MassIntegrator);
   diffusion.AddDomainIntegrator(new DiffusionIntegrator(half_dt_kappa));
   left.AddDomainIntegrator(new MassIntegrator);
   left.AddDomainIntegrator(new DiffusionIntegrator(half_dt_kappa));
   mass.Assemble();
   diffusion.Assemble();
   left.Assemble();

   OperatorHandle system_op;
   left.FormSystemMatrix(ess_tdof, system_op);
   OperatorJacobiSmoother prec(left, ess_tdof);

   CGSolver cg;
   cg.SetRelTol(1e-13);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(2000);
   cg.SetPrintLevel(0);
   cg.SetOperator(*system_op);
   cg.SetPreconditioner(prec);
   cg.iterative_mode = true;

   GridFunction u(&fes);
   if (load_ckpt != "-")
   {
      ReadBinaryField(load_ckpt, u);
   }
   else
   {
      FunctionCoefficient u0([](const Vector &x) { return HeatExact(x, 0.0); });
      u.ProjectCoefficient(u0);
      u.SetSubVector(ess_tdof, 0.0);
   }

   double t_eval = step_start * dt;
   FunctionCoefficient src_coeff([&t_eval](const Vector &x) { return HeatSource(x, t_eval); });
   LinearForm f_prev(&fes), f_curr(&fes);
   f_prev.AddDomainIntegrator(new DomainLFIntegrator(src_coeff));
   f_curr.AddDomainIntegrator(new DomainLFIntegrator(src_coeff));

   t_eval = step_start * dt;
   f_prev.Assemble();

   Vector rhs_vec(dofs), work_vec(dofs);
   for (int step = step_start + 1; step <= step_end; ++step)
   {
      t_eval = step * dt;
      f_curr.Assemble();

      mass.Mult(u, rhs_vec);
      diffusion.Mult(u, work_vec);
      rhs_vec -= work_vec;
      rhs_vec.Add(0.5 * dt, f_prev);
      rhs_vec.Add(0.5 * dt, f_curr);
      rhs_vec.SetSubVector(ess_tdof, 0.0);

      cg.Mult(rhs_vec, u);
      MFEM_VERIFY(cg.GetConverged(), "CN CG did not converge at step " << step);
      f_prev = f_curr;
   }
   SyncCuda();

   WriteBinaryField(save_bin, u);

   const double t_end = step_end * dt;
   FunctionCoefficient u_exact([t_end](const Vector &x) { return HeatExact(x, t_end); });
   const double l2_err = u.ComputeL2Error(u_exact);
   cout << setprecision(17)
        << "ckpt_run,step_start=" << step_start
        << ",step_end=" << step_end
        << ",t_end=" << t_end
        << ",dofs=" << dofs
        << ",l2_err=" << l2_err << endl;
   return 0;
}

// ---------- Mode 2: 2D Gauss-Legendre Stochastic Collocation Ensemble on A100 ----------
// kappa(x,y;xi1,xi2) = 1.0 + (0.50 + 0.20*xi1)*x + (0.30 + 0.15*xi2)*y^2
// f(x,y;xi1,xi2)     = 10.0*(1.0 + 0.10*xi1 - 0.05*xi2)*sin(pi*x)*sin(pi*y)
int RunUQSample(int argc, char **argv)
{
   // Args: uq <n> <p> <xi1> <xi2>
   MFEM_VERIFY(argc == 6, "uq <n> <p> <xi1> <xi2>");
   const int n = stoi(argv[2]);
   const int p = stoi(argv[3]);
   const double xi1 = stod(argv[4]);
   const double xi2 = stod(argv[5]);

   StopWatch timer;
   timer.Start();

   Mesh mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, false, 1.0, 1.0);
   H1_FECollection fec(p, 2);
   FiniteElementSpace fes(&mesh, &fec);
   const int dofs = fes.GetTrueVSize();

   Array<int> ess_bdr(mesh.bdr_attributes.Max());
   ess_bdr = 1;
   Array<int> ess_tdof;
   fes.GetEssentialTrueDofs(ess_bdr, ess_tdof);

   const double c1 = 0.50 + 0.20 * xi1;
   const double c2 = 0.30 + 0.15 * xi2;
   const double fload = 10.0 * (1.0 + 0.10 * xi1 - 0.05 * xi2);

   FunctionCoefficient kappa([c1, c2](const Vector &x) {
      return 1.0 + c1 * x[0] + c2 * x[1] * x[1];
   });
   FunctionCoefficient f_coeff([fload](const Vector &x) {
      return fload * sin(PI * x[0]) * sin(PI * x[1]);
   });

   BilinearForm a(&fes);
   a.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   a.AddDomainIntegrator(new DiffusionIntegrator(kappa));
   a.Assemble();

   LinearForm b(&fes);
   b.AddDomainIntegrator(new DomainLFIntegrator(f_coeff));
   b.Assemble();

   GridFunction u(&fes);
   u = 0.0;
   OperatorPtr A;
   Vector X, B;
   a.FormLinearSystem(ess_tdof, u, b, A, X, B);

   OperatorJacobiSmoother prec(a, ess_tdof);
   CGSolver cg;
   cg.SetRelTol(1e-13);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(3000);
   cg.SetPrintLevel(0);
   cg.SetOperator(*A);
   cg.SetPreconditioner(prec);
   cg.Mult(B, X);

   Vector r(B.Size());
   A->Mult(X, r);
   r -= B;
   const double rel_res = r.Norml2() / B.Norml2();
   MFEM_VERIFY(cg.GetConverged() && rel_res <= 1e-10, "UQ sample CG failed: " << rel_res);

   // Compliance QoI = inner_product(b, u) / (|domain| * f_scale) -> raw compliance (f, u) = B * X
   const double compliance = InnerProduct(B, X);
   a.RecoverFEMSolution(X, b, u);
   ConstantCoefficient zero(0.0);
   const double l2_norm = u.ComputeL2Error(zero);

   // Center point u(0.5, 0.5) at middle vertex/DOF for even n
   IntegrationPoint ip;
   ip.Set2(0.5, 0.5);
   // Simple center evaluation via FindPoints or direct mesh center element:
   // For n even, (n/2)*n + (n/2) has bottom-left vertex at (0.5, 0.5), i.e., reference point (0,0)!
   IntegrationPoint corner;
   corner.Set2(0.0, 0.0);
   const int center_el = (n / 2) * n + (n / 2);
   const double u_center = u.GetValue(center_el, corner);

   SyncCuda();
   const double wall = timer.RealTime();
   cout << setprecision(17)
        << "uq_sample,n=" << n
        << ",p=" << p
        << ",dofs=" << dofs
        << ",xi1=" << xi1
        << ",xi2=" << xi2
        << ",compliance=" << compliance
        << ",u_center=" << u_center
        << ",l2_norm=" << l2_norm
        << ",iters=" << cg.GetNumIterations()
        << ",rel_res=" << rel_res
        << ",wall_s=" << wall << endl;
   return 0;
}
} // namespace

int main(int argc, char **argv)
{
   Mpi::Init(argc, argv);
   Hypre::Init();
   Device device("cuda", 0);
   MFEM_VERIFY(argc >= 2, "Usage: uq_checkpoint_a100 <checkpoint|uq> ...");
   const string mode = argv[1];
   if (mode == "checkpoint") { return RunCheckpoint(argc, argv); }
   if (mode == "uq") { return RunUQSample(argc, argv); }
   MFEM_ABORT("Unknown mode: " << mode);
   return 1;
}
