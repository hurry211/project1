#include "mfem.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace mfem;
using namespace std;

namespace
{
constexpr double pi = 3.14159265358979323846;

void Sync(bool on_gpu)
{
   if (on_gpu)
   {
      const auto st = cudaDeviceSynchronize();
      MFEM_VERIFY(st == cudaSuccess, cudaGetErrorString(st));
   }
}

void ExportScalar2D(ParMesh &mesh, ParGridFunction &field, int p, const string &prefix)
{
   field.HostRead();
   ofstream out(prefix + ".csv");
   out << setprecision(17);
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      auto &tr = *mesh.GetElementTransformation(e);
      Vector c0(2), c1(2);
      IntegrationPoint ip;
      ip.Set2(0.0, 0.0);
      tr.Transform(ip, c0);
      ip.Set2(1.0, 1.0);
      tr.Transform(ip, c1);
      out << c0[0] << ',' << c0[1] << ',' << c1[0] << ',' << c1[1];
      for (int j = 0; j <= p; ++j)
      {
         for (int i = 0; i <= p; ++i)
         {
            ip.Set2(double(i) / p, double(j) / p);
            out << ',' << field.GetValue(e, ip);
         }
      }
      out << '\n';
   }
   MFEM_VERIFY(bool(out), "failed to write 2D scalar export");
}

void ExportVector3D(ParMesh &mesh, ParGridFunction &field, const string &prefix)
{
   // Export 3D vector field evaluated at 3x3x3 Gauss-Legendre points per hexahedron
   // so an independent Python verifier can integrate L2 error without calling MFEM.
   field.HostRead();
   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, 9); // 5x5x5 = 125 pts
   ofstream out(prefix + ".csv");
   out << setprecision(17);
   Vector val(3), phys(3);
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      auto &tr = *mesh.GetElementTransformation(e);
      for (int q = 0; q < ir.GetNPoints(); ++q)
      {
         const IntegrationPoint &ip = ir.IntPoint(q);
         tr.SetIntPoint(&ip);
         tr.Transform(ip, phys);
         field.GetVectorValue(tr, ip, val);
         const double w_phys = ip.weight * tr.Weight();
         out << phys[0] << ',' << phys[1] << ',' << phys[2] << ',' << w_phys << ','
             << val[0] << ',' << val[1] << ',' << val[2] << '\n';
      }
   }
   MFEM_VERIFY(bool(out), "failed to write 3D vector export");
}

// -----------------------------------------------------------------------------
// M1: H(curl) Maxwell: curl(curl E) + kappa^2 E = f on (0,1)^3, n x E = 0
// -----------------------------------------------------------------------------
void ExactE(const Vector &x, Vector &E)
{
   E.SetSize(3);
   E[0] = sin(pi * x[1]) * sin(pi * x[2]);
   E[1] = sin(pi * x[2]) * sin(pi * x[0]);
   E[2] = sin(pi * x[0]) * sin(pi * x[1]);
}

void ExactRhsE(const Vector &x, Vector &f)
{
   ExactE(x, f);
   f *= (2.0 * pi * pi + 1.5); // kappa^2 = 1.5
}

void RunHCurl(bool on_gpu, int n, int order, const string &variant, const string &prefix)
{
   const bool wrong = (variant == "wrong-mass");
   MFEM_VERIFY(variant == "nominal" || wrong, "unknown hcurl variant");

   Mesh smesh = Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   ParMesh pmesh(MPI_COMM_WORLD, smesh);
   ND_FECollection fec(order, 3);
   ParFiniteElementSpace fespace(&pmesh, &fec);
   Array<int> ess_bdr(pmesh.bdr_attributes.Max()), ess_tdof;
   ess_bdr = 1;
   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof);

   ConstantCoefficient one(1.0);
   ConstantCoefficient kappa2(wrong ? 0.1 : 1.5);
   VectorFunctionCoefficient rhs_coeff(3, ExactRhsE);
   VectorFunctionCoefficient exact_coeff(3, ExactE);

   ParLinearForm b(&fespace);
   b.AddDomainIntegrator(new VectorFEDomainLFIntegrator(rhs_coeff));
   b.Assemble();

   ParBilinearForm a(&fespace);
   a.AddDomainIntegrator(new CurlCurlIntegrator(one));
   a.AddDomainIntegrator(new VectorFEMassIntegrator(kappa2));
   a.Assemble();

   ParGridFunction E(&fespace);
   E = 0.0;
   OperatorPtr A;
   Vector X, B;
   a.FormLinearSystem(ess_tdof, E, b, A, X, B);

   StopWatch timer;
   Sync(on_gpu);
   timer.Start();
   HypreAMS ams(*A.As<HypreParMatrix>(), &fespace);
   ams.SetPrintLevel(0);
   CGSolver cg(MPI_COMM_WORLD);
   cg.SetRelTol(1e-12);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(2000);
   cg.SetPrintLevel(0);
   cg.SetOperator(*A);
   cg.SetPreconditioner(ams);
   cg.Mult(B, X);
   Sync(on_gpu);
   const double solve_s = timer.RealTime();

   Vector R(B.Size());
   A->Mult(X, R);
   R -= B;
   const double rel_res = R.Norml2() / B.Norml2();
   MFEM_VERIFY(cg.GetConverged() && isfinite(rel_res) && rel_res <= 1e-10, "H(curl) PCG failed");

   a.RecoverFEMSolution(X, b, E);
   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, 2 * order + 6);
   const IntegrationRule *irs[Geometry::NumGeom] = {};
   irs[Geometry::CUBE] = &ir;
   const double l2_err = E.ComputeL2Error(exact_coeff, irs);
   ExportVector3D(pmesh, E, prefix);

   cout << "stage2,hcurl," << n << ',' << order << ',' << variant << ','
        << fespace.GlobalTrueVSize() << ',' << cg.GetNumIterations() << ','
        << rel_res << ',' << l2_err << ',' << solve_s << endl;
}

// -----------------------------------------------------------------------------
// M2: H(div) grad-div: -grad(alpha div F) + beta F = f on (0,1)^3, F.n = 0
// -----------------------------------------------------------------------------
void ExactF(const Vector &x, Vector &F)
{
   F.SetSize(3);
   F[0] = sin(pi * x[0]) * cos(pi * x[1]) * cos(pi * x[2]);
   F[1] = cos(pi * x[0]) * sin(pi * x[1]) * cos(pi * x[2]);
   F[2] = cos(pi * x[0]) * cos(pi * x[1]) * sin(pi * x[2]);
}

void ExactRhsF(const Vector &x, Vector &f)
{
   ExactF(x, f);
   f *= (3.0 * 1.2 * pi * pi + 1.0); // alpha = 1.2, beta = 1.0
}

void RunHDiv(bool on_gpu, int n, int order, const string &variant, const string &prefix)
{
   const bool wrong = (variant == "wrong-alpha");
   MFEM_VERIFY(variant == "nominal" || wrong, "unknown hdiv variant");

   Mesh smesh = Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   ParMesh pmesh(MPI_COMM_WORLD, smesh);
   RT_FECollection fec(order - 1, 3);
   ParFiniteElementSpace fespace(&pmesh, &fec);
   Array<int> ess_bdr(pmesh.bdr_attributes.Max()), ess_tdof;
   ess_bdr = 1;
   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof);

   ConstantCoefficient alpha(wrong ? 0.1 : 1.2);
   ConstantCoefficient beta(1.0);
   VectorFunctionCoefficient rhs_coeff(3, ExactRhsF);
   VectorFunctionCoefficient exact_coeff(3, ExactF);

   ParLinearForm b(&fespace);
   b.AddDomainIntegrator(new VectorFEDomainLFIntegrator(rhs_coeff));
   b.Assemble();

   ParBilinearForm a(&fespace);
   a.AddDomainIntegrator(new DivDivIntegrator(alpha));
   a.AddDomainIntegrator(new VectorFEMassIntegrator(beta));
   a.Assemble();

   ParGridFunction F(&fespace);
   F = 0.0;
   OperatorPtr A;
   Vector X, B;
   a.FormLinearSystem(ess_tdof, F, b, A, X, B);

   StopWatch timer;
   Sync(on_gpu);
   timer.Start();
   HypreADS ads(*A.As<HypreParMatrix>(), &fespace);
   ads.SetPrintLevel(0);
   CGSolver cg(MPI_COMM_WORLD);
   cg.SetRelTol(1e-12);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(2000);
   cg.SetPrintLevel(0);
   cg.SetOperator(*A);
   cg.SetPreconditioner(ads);
   cg.Mult(B, X);
   Sync(on_gpu);
   const double solve_s = timer.RealTime();

   Vector R(B.Size());
   A->Mult(X, R);
   R -= B;
   const double rel_res = R.Norml2() / B.Norml2();
   MFEM_VERIFY(cg.GetConverged() && isfinite(rel_res) && rel_res <= 1e-10, "H(div) PCG failed");

   a.RecoverFEMSolution(X, b, F);
   const IntegrationRule &ir = IntRules.Get(Geometry::CUBE, 2 * order + 6);
   const IntegrationRule *irs[Geometry::NumGeom] = {};
   irs[Geometry::CUBE] = &ir;
   const double l2_err = F.ComputeL2Error(exact_coeff, irs);
   ExportVector3D(pmesh, F, prefix);

   cout << "stage2,hdiv," << n << ',' << order << ',' << variant << ','
        << fespace.GlobalTrueVSize() << ',' << cg.GetNumIterations() << ','
        << rel_res << ',' << l2_err << ',' << solve_s << endl;
}

// -----------------------------------------------------------------------------
// M3: DG (L2 SIPG) variable diffusion on (0,1)^2
// -----------------------------------------------------------------------------
void RunDG(bool on_gpu, int n, int order, const string &variant, const string &prefix)
{
   const bool wrong = (variant == "wrong-coeff");
   MFEM_VERIFY(variant == "nominal" || wrong, "unknown dg variant");

   Mesh smesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, true, 1.0, 1.0);
   ParMesh pmesh(MPI_COMM_WORLD, smesh);
   DG_FECollection fec(order, 2, BasisType::GaussLobatto);
   ParFiniteElementSpace fespace(&pmesh, &fec);

   FunctionCoefficient diff_coeff([wrong](const Vector &x) { return wrong ? 1.0 : 1.0 + 0.5 * x[0]; });
   FunctionCoefficient rhs_coeff([](const Vector &x) {
      const double s = sin(pi * x[0]) * sin(pi * x[1]);
      return 2.0 * pi * pi * (1.0 + 0.5 * x[0]) * s - 0.5 * pi * cos(pi * x[0]) * sin(pi * x[1]);
   });
   FunctionCoefficient exact_coeff([](const Vector &x) { return sin(pi * x[0]) * sin(pi * x[1]); });
   ConstantCoefficient zero(0.0);

   const double sigma = -1.0;
   const double kappa = (order + 1.0) * (order + 1.0) * 2.0;

   ParLinearForm b(&fespace);
   b.AddDomainIntegrator(new DomainLFIntegrator(rhs_coeff));
   b.AddBdrFaceIntegrator(new DGDirichletLFIntegrator(zero, diff_coeff, sigma, kappa));
   b.Assemble();

   ParBilinearForm a(&fespace);
   a.AddDomainIntegrator(new DiffusionIntegrator(diff_coeff));
   a.AddInteriorFaceIntegrator(new DGDiffusionIntegrator(diff_coeff, sigma, kappa));
   a.AddBdrFaceIntegrator(new DGDiffusionIntegrator(diff_coeff, sigma, kappa));
   a.Assemble();
   a.Finalize();

   unique_ptr<HypreParMatrix> A(a.ParallelAssemble());
   unique_ptr<HypreParVector> B(b.ParallelAssemble());
   ParGridFunction u(&fespace);
   u = 0.0;
   unique_ptr<HypreParVector> X(u.ParallelProject());

   StopWatch timer;
   Sync(on_gpu);
   timer.Start();
   HypreBoomerAMG amg(*A);
   amg.SetPrintLevel(0);
   CGSolver cg(MPI_COMM_WORLD);
   cg.SetRelTol(1e-12);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(2000);
   cg.SetPrintLevel(0);
   cg.SetOperator(*A);
   cg.SetPreconditioner(amg);
   cg.Mult(*B, *X);
   Sync(on_gpu);
   const double solve_s = timer.RealTime();

   Vector R(B->Size());
   A->Mult(*X, R);
   R -= *B;
   const double rel_res = R.Norml2() / B->Norml2();
   MFEM_VERIFY(cg.GetConverged() && isfinite(rel_res) && rel_res <= 1e-10, "DG PCG failed");

   u = *X;
   const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 2 * order + 10);
   const IntegrationRule *irs[Geometry::NumGeom] = {};
   irs[Geometry::SQUARE] = &ir;
   const double l2_err = u.ComputeL2Error(exact_coeff, irs);
   ExportScalar2D(pmesh, u, order, prefix);

   cout << "stage2,dg," << n << ',' << order << ',' << variant << ','
        << fespace.GlobalTrueVSize() << ',' << cg.GetNumIterations() << ','
        << rel_res << ',' << l2_err << ',' << solve_s << endl;
}

// -----------------------------------------------------------------------------
// M4: Nonlinear diffusion -div((1 + gamma * u^2) grad u) = f via Newton-Krylov
// -----------------------------------------------------------------------------
class NonlinearDiffCoeff : public Coefficient
{
   const ParGridFunction &u;
   double gamma;
public:
   NonlinearDiffCoeff(const ParGridFunction &u_, double g) : u(u_), gamma(g) {}
   double Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      const double val = u.GetValue(T, ip);
      return 1.0 + gamma * val * val;
   }
};

class NonlinearConvCoeff : public VectorCoefficient
{
   const ParGridFunction &u;
   double gamma;
public:
   NonlinearConvCoeff(const ParGridFunction &u_, double g) : VectorCoefficient(2), u(u_), gamma(g) {}
   void Eval(Vector &V, ElementTransformation &T, const IntegrationPoint &ip) override
   {
      const double val = u.GetValue(T, ip);
      Vector grad(2);
      u.GetGradient(T, grad);
      V.SetSize(2);
      V[0] = 2.0 * gamma * val * grad[0];
      V[1] = 2.0 * gamma * val * grad[1];
   }
};

void RunNonlinear(bool on_gpu, int n, int order, const string &variant, const string &prefix)
{
   const bool wrong = (variant == "linearized-bug");
   MFEM_VERIFY(variant == "nominal" || wrong, "unknown nonlinear variant");
   const double gamma = wrong ? 0.0 : 2.0;

   Mesh smesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, true, 1.0, 1.0);
   ParMesh pmesh(MPI_COMM_WORLD, smesh);
   H1_FECollection fec(order, 2);
   ParFiniteElementSpace fespace(&pmesh, &fec);
   Array<int> ess_bdr(pmesh.bdr_attributes.Max()), ess_tdof;
   ess_bdr = 1;
   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof);

   const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 2 * order + 12);
   FunctionCoefficient rhs_coeff([](const Vector &x) {
      const double sx = sin(pi * x[0]), cx = cos(pi * x[0]);
      const double sy = sin(pi * x[1]), cy = cos(pi * x[1]);
      const double u = sx * sy;
      const double grad2 = pi * pi * (cx * cx * sy * sy + sx * sx * cy * cy);
      return 2.0 * pi * pi * (1.0 + 2.0 * u * u) * u - 4.0 * u * grad2;
   });
   FunctionCoefficient exact_coeff([](const Vector &x) { return sin(pi * x[0]) * sin(pi * x[1]); });

   ParLinearForm b_form(&fespace);
   b_form.AddDomainIntegrator(new DomainLFIntegrator(rhs_coeff, &ir));
   b_form.Assemble();
   Vector B_true(fespace.GetTrueVSize());
   b_form.ParallelAssemble(B_true);
   B_true.SetSubVector(ess_tdof, 0.0);
   const double b_norm = B_true.Norml2();

   ParGridFunction u(&fespace);
   u = 0.0;
   Vector U_true(fespace.GetTrueVSize());
   U_true = 0.0;

   StopWatch timer;
   Sync(on_gpu);
   timer.Start();
   int newton_iters = 0;
   double final_rel_res = 1.0;
   for (int iter = 0; iter < 15; ++iter)
   {
      u.SetFromTrueDofs(U_true);
      u.HostRead();
      NonlinearDiffCoeff k_coeff(u, gamma);
      ParBilinearForm k_form(&fespace);
      k_form.AddDomainIntegrator(new DiffusionIntegrator(k_coeff, &ir));
      k_form.Assemble();
      k_form.Finalize();
      unique_ptr<HypreParMatrix> K(k_form.ParallelAssemble());

      Vector res(fespace.GetTrueVSize());
      K->Mult(U_true, res);
      res -= B_true;
      res.SetSubVector(ess_tdof, 0.0);
      final_rel_res = res.Norml2() / b_norm;
      cout << "newton_step," << iter << ',' << final_rel_res << endl;
      if (final_rel_res <= 1e-12)
      {
         break;
      }

      // Exact tangent Jacobian J = Diffusion(1 + gamma u^2) + Transpose(Convection(2 gamma u grad u))
      NonlinearConvCoeff c_coeff(u, gamma);
      ParBilinearForm j_form(&fespace);
      j_form.AddDomainIntegrator(new DiffusionIntegrator(k_coeff, &ir));
      if (gamma != 0.0)
      {
         j_form.AddDomainIntegrator(new TransposeIntegrator(new ConvectionIntegrator(c_coeff, 1.0)));
      }
      j_form.Assemble();
      j_form.Finalize();
      ParGridFunction zero_gf(&fespace);
      zero_gf = 0.0;
      ParLinearForm zero_lf(&fespace);
      zero_lf = 0.0;
      OperatorPtr J;
      Vector dU(fespace.GetTrueVSize()), neg_res(res);
      neg_res.Neg();
      dU = 0.0;
      j_form.FormSystemMatrix(ess_tdof, J);

      HypreBoomerAMG amg(*J.As<HypreParMatrix>());
      amg.SetPrintLevel(0);
      GMRESSolver gmres(MPI_COMM_WORLD);
      gmres.SetRelTol(1e-12);
      gmres.SetAbsTol(0.0);
      gmres.SetMaxIter(500);
      gmres.SetKDim(50);
      gmres.SetPrintLevel(0);
      gmres.SetOperator(*J);
      gmres.SetPreconditioner(amg);
      gmres.Mult(neg_res, dU);
      MFEM_VERIFY(gmres.GetConverged(), "Newton inner GMRES failed");
      dU.SetSubVector(ess_tdof, 0.0);
      U_true += dU;
      newton_iters = iter + 1;
   }
   Sync(on_gpu);
   const double solve_s = timer.RealTime();
   MFEM_VERIFY(isfinite(final_rel_res) && final_rel_res <= 1e-11, "Newton solver did not converge");

   u.SetFromTrueDofs(U_true);
   const IntegrationRule *irs[Geometry::NumGeom] = {};
   irs[Geometry::SQUARE] = &ir;
   const double l2_err = u.ComputeL2Error(exact_coeff, irs);
   ExportScalar2D(pmesh, u, order, prefix);

   cout << "stage2,nonlinear," << n << ',' << order << ',' << variant << ','
        << fespace.GlobalTrueVSize() << ',' << newton_iters << ','
        << final_rel_res << ',' << l2_err << ',' << solve_s << endl;
}

// -----------------------------------------------------------------------------
// M5: Non-symmetric 2-field strongly coupled PDE system via BlockOperator + GMRES
//   -div((1+0.3x) grad T) + 2.0 T - 3.0 c = f_T
//   -div((1+0.4y) grad c) + 1.5 c + 2.5 T = f_c
// -----------------------------------------------------------------------------
void RunCoupled(bool on_gpu, int n, int order, const string &variant, const string &prefix)
{
   const bool wrong = (variant == "decoupled-bug");
   MFEM_VERIFY(variant == "nominal" || wrong, "unknown coupled variant");

   Mesh smesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, true, 1.0, 1.0);
   ParMesh pmesh(MPI_COMM_WORLD, smesh);
   H1_FECollection fec(order, 2);
   ParFiniteElementSpace fespace(&pmesh, &fec);
   Array<int> ess_bdr(pmesh.bdr_attributes.Max()), ess_tdof;
   ess_bdr = 1;
   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof);

   const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 2 * order + 12);
   FunctionCoefficient kT([](const Vector &x) { return 1.0 + 0.3 * x[0]; });
   FunctionCoefficient kC([](const Vector &x) { return 1.0 + 0.4 * x[1]; });
   ConstantCoefficient alpha1(2.0), alpha2(1.5);
   ConstantCoefficient c12(wrong ? 0.0 : -3.0), c21(wrong ? 0.0 : 2.5);

   FunctionCoefficient exactT([](const Vector &x) { return sin(pi * x[0]) * sin(pi * x[1]); });
   FunctionCoefficient exactC([](const Vector &x) { return sin(2.0 * pi * x[0]) * sin(pi * x[1]); });
   FunctionCoefficient rhsT([](const Vector &x) {
      const double T = sin(pi * x[0]) * sin(pi * x[1]);
      const double C = sin(2.0 * pi * x[0]) * sin(pi * x[1]);
      return 2.0 * pi * pi * (1.0 + 0.3 * x[0]) * T - 0.3 * pi * cos(pi * x[0]) * sin(pi * x[1])
             + 2.0 * T - 3.0 * C;
   });
   FunctionCoefficient rhsC([](const Vector &x) {
      const double T = sin(pi * x[0]) * sin(pi * x[1]);
      const double C = sin(2.0 * pi * x[0]) * sin(pi * x[1]);
      return 5.0 * pi * pi * (1.0 + 0.4 * x[1]) * C - 0.4 * pi * sin(2.0 * pi * x[0]) * cos(pi * x[1])
             + 1.5 * C + 2.5 * T;
   });

   ParBilinearForm a11(&fespace), a22(&fespace), a12(&fespace), a21(&fespace);
   a11.AddDomainIntegrator(new DiffusionIntegrator(kT, &ir));
   a11.AddDomainIntegrator(new MassIntegrator(alpha1, &ir));
   a11.Assemble();
   a22.AddDomainIntegrator(new DiffusionIntegrator(kC, &ir));
   a22.AddDomainIntegrator(new MassIntegrator(alpha2, &ir));
   a22.Assemble();
   a12.AddDomainIntegrator(new MassIntegrator(c12, &ir));
   a12.Assemble();
   a21.AddDomainIntegrator(new MassIntegrator(c21, &ir));
   a21.Assemble();

   OperatorPtr A11, A22;
   a11.FormSystemMatrix(ess_tdof, A11);
   a22.FormSystemMatrix(ess_tdof, A22);
   a12.EliminateEssentialBC(ess_bdr, Operator::DIAG_ZERO);
   a21.EliminateEssentialBC(ess_bdr, Operator::DIAG_ZERO);
   a12.Finalize();
   a21.Finalize();
   unique_ptr<HypreParMatrix> M12(a12.ParallelAssemble());
   unique_ptr<HypreParMatrix> M21(a21.ParallelAssemble());

   ParLinearForm bT(&fespace), bC(&fespace);
   bT.AddDomainIntegrator(new DomainLFIntegrator(rhsT, &ir));
   bT.Assemble();
   bC.AddDomainIntegrator(new DomainLFIntegrator(rhsC, &ir));
   bC.Assemble();

   Array<int> offsets(3);
   offsets[0] = 0;
   offsets[1] = fespace.GetTrueVSize();
   offsets[2] = 2 * fespace.GetTrueVSize();

   BlockOperator blockA(offsets);
   blockA.SetBlock(0, 0, A11.As<HypreParMatrix>());
   blockA.SetBlock(1, 1, A22.As<HypreParMatrix>());
   if (!wrong)
   {
      blockA.SetBlock(0, 1, M12.get());
      blockA.SetBlock(1, 0, M21.get());
   }

   BlockVector X(offsets, Device::GetDeviceMemoryType());
   BlockVector B(offsets, Device::GetDeviceMemoryType());
   X = 0.0;
   B = 0.0;
   bT.ParallelAssemble(B.GetBlock(0));
   bC.ParallelAssemble(B.GetBlock(1));
   B.GetBlock(0).SetSubVector(ess_tdof, 0.0);
   B.GetBlock(1).SetSubVector(ess_tdof, 0.0);
   B.SyncFromBlocks();

   StopWatch timer;
   Sync(on_gpu);
   timer.Start();
   HypreBoomerAMG amg1(*A11.As<HypreParMatrix>());
   HypreBoomerAMG amg2(*A22.As<HypreParMatrix>());
   amg1.SetPrintLevel(0);
   amg1.SetMaxIter(1);
   amg1.SetTol(0.0);
   amg2.SetPrintLevel(0);
   amg2.SetMaxIter(1);
   amg2.SetTol(0.0);
   BlockDiagonalPreconditioner prec(offsets);
   prec.SetDiagonalBlock(0, &amg1);
   prec.SetDiagonalBlock(1, &amg2);

   GMRESSolver gmres(MPI_COMM_WORLD);
   gmres.SetRelTol(1e-13);
   gmres.SetAbsTol(0.0);
   gmres.SetMaxIter(500);
   gmres.SetKDim(50);
   gmres.SetPrintLevel(0);
   gmres.SetOperator(blockA);
   gmres.SetPreconditioner(prec);
   gmres.Mult(B, X);
   Sync(on_gpu);
   const double solve_s = timer.RealTime();

   BlockVector R(offsets, Device::GetDeviceMemoryType());
   R = 0.0;
   blockA.Mult(X, R);
   R -= B;
   const double rel_res = R.Norml2() / B.Norml2();
   MFEM_VERIFY(gmres.GetConverged() && isfinite(rel_res) && rel_res <= 1e-10,
               "Coupled GMRES failed: conv=" << gmres.GetConverged()
               << " iters=" << gmres.GetNumIterations() << " res=" << rel_res);

   X.SyncToBlocks();
   ParGridFunction T_gf(&fespace), C_gf(&fespace);
   T_gf.SetFromTrueDofs(X.GetBlock(0));
   C_gf.SetFromTrueDofs(X.GetBlock(1));
   const IntegrationRule *irs[Geometry::NumGeom] = {};
   irs[Geometry::SQUARE] = &ir;
   const double l2_T = T_gf.ComputeL2Error(exactT, irs);
   const double l2_C = C_gf.ComputeL2Error(exactC, irs);
   ExportScalar2D(pmesh, T_gf, order, prefix + "_T");
   ExportScalar2D(pmesh, C_gf, order, prefix + "_C");

   cout << "stage2,coupled," << n << ',' << order << ',' << variant << ','
        << (2 * fespace.GlobalTrueVSize()) << ',' << gmres.GetNumIterations() << ','
        << rel_res << ',' << l2_T << ',' << l2_C << ',' << solve_s << endl;
}
} // namespace

int main(int argc, char **argv)
{
   Mpi::Init(argc, argv);
   Hypre::Init();
   MFEM_VERIFY(Mpi::WorldSize() == 1, "stage2_a100 requires one MPI rank");
   MFEM_VERIFY(argc == 7, "stage2_a100 hcurl|hdiv|dg|nonlinear|coupled cpu|cuda n order variant prefix");
   const string mode = argv[1], backend = argv[2], variant = argv[5], prefix = argv[6];
   const int n = stoi(argv[3]), order = stoi(argv[4]);
   const bool on_gpu = (backend == "cuda");
   Device device(backend.c_str());
   device.Print();
   cout << setprecision(17);

   if (mode == "hcurl") { RunHCurl(on_gpu, n, order, variant, prefix); }
   else if (mode == "hdiv") { RunHDiv(on_gpu, n, order, variant, prefix); }
   else if (mode == "dg") { RunDG(on_gpu, n, order, variant, prefix); }
   else if (mode == "nonlinear") { RunNonlinear(on_gpu, n, order, variant, prefix); }
   else if (mode == "coupled") { RunCoupled(on_gpu, n, order, variant, prefix); }
   else { MFEM_ABORT("unknown mode: " << mode); }
   return 0;
}
