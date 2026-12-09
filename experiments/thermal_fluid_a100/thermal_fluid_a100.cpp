// Coupled Unsteady Incompressible Taylor-Green Fluid-Thermal Benchmark on A100
// Fluid: (u, p) in Taylor-Hood Q2-Q1 with Crank-Nicolson + Cahouet-Chabard MINRES
// Thermal: T in Q2 coupled via fluid advection u_h . grad(T) & viscous dissipation Phi(u_h)
#include "mfem.hpp"
#include <cuda_runtime_api.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace mfem;

namespace
{
constexpr double pi = 3.14159265358979323846;

void SyncGpu(bool use_cuda)
{
   if (use_cuda)
   {
      const cudaError_t err = cudaDeviceSynchronize();
      MFEM_VERIFY(err == cudaSuccess, cudaGetErrorString(err));
   }
}

// Sum-based Cahouet-Chabard Schur preconditioner:
// P_S^{-1} = (nu / 2) * diag(M_p)^{-1} + (1 / dt) * AMG(K_p + eps*M_p)
class CahouetChabardPreconditioner : public Solver
{
private:
   Vector inv_mp_diag_;
   double alpha_m_;
   double alpha_k_;
   HypreBoomerAMG amg_kp_;
   mutable Vector tmp_m_, tmp_k_;

public:
   CahouetChabardPreconditioner(const HypreParMatrix &mp, const HypreParMatrix &kp_reg,
                                 double nu, double dt)
      : Solver(mp.Height()),
        inv_mp_diag_(mp.Height()),
        alpha_m_(0.5 * nu),
        alpha_k_(1.0 / dt),
        amg_kp_(kp_reg),
        tmp_m_(mp.Height()),
        tmp_k_(mp.Height())
   {
      Vector diag(mp.Height());
      mp.GetDiag(diag);
      diag.HostRead();
      inv_mp_diag_.HostWrite();
      for (int i = 0; i < diag.Size(); ++i)
      {
         inv_mp_diag_(i) = (diag(i) > 1e-18) ? (1.0 / diag(i)) : 0.0;
      }
      amg_kp_.SetPrintLevel(0);
      amg_kp_.SetMaxIter(1);
      amg_kp_.SetTol(0.0);
   }

   void Mult(const Vector &x, Vector &y) const override
   {
      y.SetSize(x.Size());
      amg_kp_.Mult(x, tmp_k_);
      // Vectorwise diagonal scaling on host/device cleanly
      const auto *dx = x.HostRead();
      const auto *dinv = inv_mp_diag_.HostRead();
      const auto *dk = tmp_k_.HostRead();
      auto *dy = y.HostWrite();
      for (int i = 0; i < x.Size(); ++i)
      {
         dy[i] = alpha_m_ * dinv[i] * dx[i] + alpha_k_ * dk[i];
      }
   }

   void SetOperator(const Operator &) override {}
};

// Evaluates exact Taylor-Green velocity u(x, y, t)
void ExactVelocityVec(const Vector &x, double t, double nu, Vector &u)
{
   u.SetSize(2);
   const double decay = std::exp(-2.0 * pi * pi * nu * t);
   u[0] = decay * std::sin(pi * x[0]) * std::cos(pi * x[1]);
   u[1] = -decay * std::cos(pi * x[0]) * std::sin(pi * x[1]);
}

double ExactPressureVal(const Vector &x, double t, double nu)
{
   const double decay2 = std::exp(-4.0 * pi * pi * nu * t);
   return 0.25 * decay2 * (std::cos(2.0 * pi * x[0]) + std::cos(2.0 * pi * x[1]));
}

double ExactTempVal(const Vector &x, double t)
{
   return std::exp(-t) * std::sin(pi * x[0]) * std::sin(pi * x[1]);
}

// Compute analytical viscous dissipation Phi_exact = 2*nu*|D(u)|^2 at (x,t)
double ExactDissipationVal(const Vector &x, double t, double nu)
{
   const double decay = std::exp(-2.0 * pi * pi * nu * t);
   const double sx = std::sin(pi * x[0]), cx = std::cos(pi * x[0]);
   const double sy = std::sin(pi * x[1]), cy = std::cos(pi * x[1]);
   // du_x/dx = pi*cx*cy, du_y/dy = -pi*cx*cy, sym shear = 0.5*(-pi*sx*sy + pi*sx*sy) = 0
   const double d11 = decay * pi * cx * cy;
   return 4.0 * nu * d11 * d11;
}

// Manufactures q_ext for exact T(x,y,t) = e^-t sin(pi x) sin(pi y) coupled with exact u and Phi_exact
double ThermalExtSource(const Vector &x, double t, double nu, double kappa_T, bool omit_dissipation)
{
   const double et = std::exp(-t);
   const double sx = std::sin(pi * x[0]), cx = std::cos(pi * x[0]);
   const double sy = std::sin(pi * x[1]), cy = std::cos(pi * x[1]);
   const double T = et * sx * sy;
   const double dT_dt = -T;
   const double lap_T = -2.0 * pi * pi * T;
   const double dT_dx = et * pi * cx * sy;
   const double dT_dy = et * pi * sx * cy;

   Vector u(2);
   ExactVelocityVec(x, t, nu, u);
   const double adv = u[0] * dT_dx + u[1] * dT_dy;
   const double phi_ex = ExactDissipationVal(x, t, nu);
   // PDE: dT/dt + u.grad T - kappa_T lap T = Phi(u_h) + q_ext
   // Thus q_ext = dT/dt + u.grad T - kappa_T lap T - Phi_exact (or + 0 if fault skips subtracting?)
   // Notice: if solver uses Phi(u_h) + q_ext, then Phi(u_h) + q_ext = dT/dt + u.grad T - kappa lap T + (Phi(u_h)-Phi_exact).
   // Fault mode drops Phi(u_h) from solver RHS while keeping q_ext unchanged!
   (void)omit_dissipation;
   return dT_dt + adv - kappa_T * lap_T - phi_ex;
}

// GridFunctionCoefficient evaluating viscous dissipation 2*nu*|D(u_h)|^2 from live FEM velocity u_h
class ViscousDissipationCoeff : public Coefficient
{
private:
   const ParGridFunction &u_gf_;
   double nu_;
   mutable DenseMatrix grad_u_;

public:
   ViscousDissipationCoeff(const ParGridFunction &u_gf, double nu)
      : u_gf_(u_gf), nu_(nu), grad_u_(2, 2) {}

   double Eval(ElementTransformation &T, const IntegrationPoint &ip) override
   {
      T.SetIntPoint(&ip);
      u_gf_.GetVectorGradient(T, grad_u_);
      const double d00 = grad_u_(0, 0);
      const double d11 = grad_u_(1, 1);
      const double d01 = 0.5 * (grad_u_(0, 1) + grad_u_(1, 0));
      return 2.0 * nu_ * (d00 * d00 + d11 * d11 + 2.0 * d01 * d01);
   }
};

void ExportField2D(ParMesh &pmesh, ParGridFunction &gf, int p, const std::string &path, int vdim)
{
   gf.HostRead();
   std::ofstream out(path);
   out << std::setprecision(17);
   Vector vec(vdim);
   for (int e = 0; e < pmesh.GetNE(); ++e)
   {
      auto &tr = *pmesh.GetElementTransformation(e);
      Vector c0(2), c1(2);
      IntegrationPoint ip;
      ip.Set2(0.0, 0.0); tr.Transform(ip, c0);
      ip.Set2(1.0, 1.0); tr.Transform(ip, c1);
      out << c0[0] << ',' << c0[1] << ',' << c1[0] << ',' << c1[1];
      for (int j = 0; j <= p; ++j)
      {
         for (int i = 0; i <= p; ++i)
         {
            ip.Set2(static_cast<double>(i) / p, static_cast<double>(j) / p);
            if (vdim == 1)
            {
               out << ',' << gf.GetValue(e, ip);
            }
            else
            {
               gf.GetVectorValue(tr, ip, vec);
               for (int d = 0; d < vdim; ++d) { out << ',' << vec[d]; }
            }
         }
      }
      out << '\n';
   }
   MFEM_VERIFY(bool(out), "failed writing 2D export");
}
void AppendMidpointVelocityQ2(ParMesh &pmesh, ParGridFunction &u_mid_gf, int n, std::ofstream &out)
{
   u_mid_gf.HostRead();
   const int ne = pmesh.GetNE();
   std::vector<double> buf(static_cast<size_t>(n) * n * 18, 0.0);
   Vector vec(2);
   IntegrationPoint ip;
   for (int e = 0; e < ne; ++e)
   {
      auto &tr = *pmesh.GetElementTransformation(e);
      Vector c0(2);
      ip.Set2(0.0, 0.0);
      tr.Transform(ip, c0);
      const int ex = static_cast<int>(std::llround(c0[0] * n));
      const int ey = static_cast<int>(std::llround(c0[1] * n));
      const size_t base = (static_cast<size_t>(ey) * n + ex) * 18;
      size_t off = 0;
      for (int j = 0; j <= 2; ++j)
      {
         for (int i = 0; i <= 2; ++i)
         {
            ip.Set2(0.5 * i, 0.5 * j);
            u_mid_gf.GetVectorValue(tr, ip, vec);
            buf[base + off++] = vec[0];
            buf[base + off++] = vec[1];
         }
      }
   }
   out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(double)));
   MFEM_VERIFY(bool(out), "failed appending midpoint velocity snapshot");
}
} // namespace

int main(int argc, char **argv)
{
   Mpi::Init(argc, argv);
   Hypre::Init();
   const int myid = Mpi::WorldRank();

   if (argc < 6)
   {
      if (myid == 0)
      {
         std::cerr << "Usage: thermal_fluid_a100 <n> <nsteps> <nu> <kappa_T> <prefix> [variant:nominal|no-dissipation|wrong-nu] [device:cuda|cpu]\n";
      }
      return 2;
   }

   const int n = std::stoi(argv[1]);
   const int nsteps = std::stoi(argv[2]);
   const double nu_nominal = std::stod(argv[3]);
   const double kappa_T = std::stod(argv[4]);
   const std::string prefix = argv[5];
   const std::string variant = (argc >= 7) ? argv[6] : "nominal";
   const std::string dev_str = (argc >= 8) ? argv[7] : "cuda";
   const bool use_cuda = (dev_str.find("cuda") != std::string::npos);

   const bool fault_no_diss = (variant == "no-dissipation");
   const bool fault_wrong_nu = (variant == "wrong-nu");
   const double nu_used = fault_wrong_nu ? (0.2 * nu_nominal) : nu_nominal;
   const double t_end = 0.5;
   const double dt = t_end / nsteps;

   int gpu_count = 0;
   if (use_cuda)
   {
      cudaGetDeviceCount(&gpu_count);
      if (gpu_count > 0) { cudaSetDevice(myid % gpu_count); }
   }
   Device device(dev_str.c_str());

   Mesh serial_mesh = Mesh::MakeCartesian2D(n, n, Element::QUADRILATERAL, true, 1.0, 1.0);
   ParMesh pmesh(MPI_COMM_WORLD, serial_mesh);
   serial_mesh.Clear();

   // Taylor-Hood Q2-Q1 for fluid + Q2 for thermal
   H1_FECollection vel_fec(2, 2);
   H1_FECollection pres_fec(1, 2);
   ParFiniteElementSpace u_space(&pmesh, &vel_fec, 2);
   ParFiniteElementSpace p_space(&pmesh, &pres_fec, 1);
   ParFiniteElementSpace t_space(&pmesh, &vel_fec, 1);

   Array<int> all_bdr(pmesh.bdr_attributes.Max());
   all_bdr = 1;
   Array<int> u_ess_tdof, t_ess_tdof, p_ess_tdof;
   u_space.GetEssentialTrueDofs(all_bdr, u_ess_tdof);
   t_space.GetEssentialTrueDofs(all_bdr, t_ess_tdof);
   // Pin 1 pressure DOF on rank 0 to fix additive constant
   if (myid == 0 && p_space.GetTrueVSize() > 0) { p_ess_tdof.Append(0); }

   const IntegrationRule &ir = IntRules.Get(Geometry::SQUARE, 7);

   // Assemble static fluid operators
   ConstantCoefficient one(1.0), inv_dt(1.0 / dt), half_nu(0.5 * nu_used), minus_half_nu(-0.5 * nu_used);
   ConstantCoefficient half_kT(0.5 * kappa_T), minus_one(-1.0);

   ParBilinearForm a_imp(&u_space), a_exp(&u_space);
   a_imp.AddDomainIntegrator(new VectorMassIntegrator(inv_dt, &ir));
   a_imp.AddDomainIntegrator(new VectorDiffusionIntegrator(half_nu, &ir));
   a_imp.Assemble();
   a_imp.Finalize();
   std::unique_ptr<HypreParMatrix> A_imp_full(a_imp.ParallelAssemble());

   a_exp.AddDomainIntegrator(new VectorMassIntegrator(inv_dt, &ir));
   a_exp.AddDomainIntegrator(new VectorDiffusionIntegrator(minus_half_nu, &ir));
   a_exp.Assemble();
   a_exp.Finalize();
   std::unique_ptr<HypreParMatrix> A_exp(a_exp.ParallelAssemble());

   ParMixedBilinearForm b_div_full(&u_space, &p_space);
   b_div_full.AddDomainIntegrator(new VectorDivergenceIntegrator(minus_one));
   b_div_full.Assemble();
   b_div_full.Finalize();
   std::unique_ptr<HypreParMatrix> B_full(b_div_full.ParallelAssemble());

   std::unique_ptr<HypreParMatrix> B(new HypreParMatrix(*B_full));
   std::unique_ptr<HypreParMatrix> B_col_eliminated(B->EliminateCols(u_ess_tdof));
   (void)B_col_eliminated;
   if (p_ess_tdof.Size() > 0)
   {
      B->EliminateRows(p_ess_tdof);
   }
   std::unique_ptr<HypreParMatrix> BT(B->Transpose());

   OperatorPtr A_imp_op;
   a_imp.FormSystemMatrix(u_ess_tdof, A_imp_op);
   HypreParMatrix *A_imp_h = A_imp_op.As<HypreParMatrix>();

   // Schur preconditioner matrices M_p and K_p + eps M_p
   ParBilinearForm mp_form(&p_space), kp_form(&p_space);
   ConstantCoefficient eps_reg(1e-10);
   mp_form.AddDomainIntegrator(new MassIntegrator(one, &ir));
   mp_form.Assemble();
   kp_form.AddDomainIntegrator(new DiffusionIntegrator(one, &ir));
   kp_form.AddDomainIntegrator(new MassIntegrator(eps_reg, &ir));
   kp_form.Assemble();
   OperatorPtr Mp_op, Kp_op;
   mp_form.FormSystemMatrix(p_ess_tdof, Mp_op);
   kp_form.FormSystemMatrix(p_ess_tdof, Kp_op);

   HypreBoomerAMG amg_u(*A_imp_h);
   amg_u.SetPrintLevel(0); amg_u.SetMaxIter(1); amg_u.SetTol(0.0);
   CahouetChabardPreconditioner schur_prec(*Mp_op.As<HypreParMatrix>(), *Kp_op.As<HypreParMatrix>(), nu_used, dt);

   Array<int> stokes_offsets(3);
   stokes_offsets[0] = 0;
   stokes_offsets[1] = u_space.GetTrueVSize();
   stokes_offsets[2] = stokes_offsets[1] + p_space.GetTrueVSize();

   // Assemble static thermal Mass & Diffusion
   ParBilinearForm mt_form(&t_space), kt_form(&t_space);
   mt_form.AddDomainIntegrator(new MassIntegrator(one, &ir));
   kt_form.AddDomainIntegrator(new DiffusionIntegrator(one, &ir));
   mt_form.Assemble();
   kt_form.Assemble();
   mt_form.Finalize();
   kt_form.Finalize();
   std::unique_ptr<HypreParMatrix> M_T(mt_form.ParallelAssemble());
   std::unique_ptr<HypreParMatrix> K_T(kt_form.ParallelAssemble());

   // Initialize u, p, T at t = 0
   ParGridFunction u_gf(&u_space), u_mid_gf(&u_space), p_gf(&p_space), t_gf(&t_space);
   VectorFunctionCoefficient u0_coeff(2, [nu_nominal](const Vector &x, Vector &u) {
      ExactVelocityVec(x, 0.0, nu_nominal, u);
   });
   FunctionCoefficient t0_coeff([](const Vector &x) { return ExactTempVal(x, 0.0); });
   u_gf.ProjectCoefficient(u0_coeff);
   p_gf = 0.0;
   t_gf.ProjectCoefficient(t0_coeff);

   Vector u_true(u_space.GetTrueVSize()), u_new(u_space.GetTrueVSize());
   Vector t_true(t_space.GetTrueVSize());
   u_gf.GetTrueDofs(u_true);
   t_gf.GetTrueDofs(t_true);

   double integral_diss_num = 0.0;
   double integral_diss_exact = 0.0;
   double last_stokes_res = 0.0;
   double last_thermal_res = 0.0;
   int total_stokes_iters = 0;
   int total_thermal_iters = 0;

   StopWatch timer;
   SyncGpu(use_cuda);
   timer.Start();

   BlockOperator stokes_op(stokes_offsets);
   stokes_op.SetBlock(0, 0, A_imp_h);
   stokes_op.SetBlock(0, 1, BT.get());
   stokes_op.SetBlock(1, 0, B.get());

   BlockDiagonalPreconditioner stokes_prec(stokes_offsets);
   stokes_prec.SetDiagonalBlock(0, &amg_u);
   stokes_prec.SetDiagonalBlock(1, &schur_prec);

   BlockVector X_s(stokes_offsets, Device::GetDeviceMemoryType());
   BlockVector B_s(stokes_offsets, Device::GetDeviceMemoryType());
   MINRESSolver minres(MPI_COMM_WORLD);
   minres.SetRelTol(1e-11);
   minres.SetAbsTol(1e-13);
   minres.SetMaxIter(400);
   minres.SetPrintLevel(0);
   minres.SetOperator(stokes_op);
   minres.SetPreconditioner(stokes_prec);

   std::ofstream umid_out;
   if (myid == 0)
   {
      umid_out.open(prefix + "_umid.bin", std::ios::binary | std::ios::trunc);
      MFEM_VERIFY(bool(umid_out), "failed opening umid.bin");
   }

   for (int step = 0; step < nsteps; ++step)
   {
      const double t_curr = step * dt;
      const double t_next = (step + 1) * dt;
      const double t_mid = 0.5 * (t_curr + t_next);

      // 1) Fluid Stokes step (u^{n+1}, p^{n+1/2})
      VectorFunctionCoefficient u_bc_next(2, [t_next, nu_used](const Vector &x, Vector &u) {
         ExactVelocityVec(x, t_next, nu_used, u);
      });
      ParGridFunction u_next_bc_gf(&u_space);
      u_next_bc_gf = u_gf;
      u_next_bc_gf.ProjectBdrCoefficient(u_bc_next, all_bdr);
      u_next_bc_gf.GetTrueDofs(u_new); // carries boundary DOF values for EliminateBC without mutating u_gf(t_curr)

      X_s = 0.0;
      X_s.GetBlock(0) = u_new;
      B_s = 0.0;
      A_exp->Mult(u_true, B_s.GetBlock(0));
      ParGridFunction u_bc_gf(&u_space);
      u_bc_gf = 0.0;
      u_bc_gf.ProjectBdrCoefficient(u_bc_next, all_bdr);
      Vector u_bc_true(u_space.GetTrueVSize());
      u_bc_gf.GetTrueDofs(u_bc_true);

      Vector lift_true(u_space.GetTrueVSize());
      A_imp_full->Mult(u_bc_true, lift_true);

      B_s.GetBlock(0) -= lift_true;
      Vector ess_vals(u_ess_tdof.Size());
      u_bc_true.GetSubVector(u_ess_tdof, ess_vals);
      B_s.GetBlock(0).SetSubVector(u_ess_tdof, ess_vals);

      // Pressure divergence RHS from essential velocity: -B_full * u_bc
      Vector b_lift(p_space.GetTrueVSize());
      B_full->Mult(u_bc_true, b_lift);
      b_lift *= -1.0;
      b_lift.SetSubVector(p_ess_tdof, 0.0);
      B_s.GetBlock(1) = b_lift;
      B_s.SyncFromBlocks();

      minres.Mult(B_s, X_s);
      X_s.SyncToBlocks();
      total_stokes_iters += minres.GetNumIterations();
      BlockVector R_s(stokes_offsets);
      stokes_op.Mult(X_s, R_s);
      R_s -= B_s;
      last_stokes_res = R_s.Norml2() / std::max(1e-16, B_s.Norml2());
      MFEM_VERIFY(minres.GetConverged() && std::isfinite(last_stokes_res), "Stokes MINRES failed");

      // Midpoint velocity u_mid = 0.5*(u_curr + u_next)
      ParGridFunction u_next_gf(&u_space);
      u_next_gf.SetFromTrueDofs(X_s.GetBlock(0));
      u_mid_gf = u_gf;
      u_mid_gf += u_next_gf;
      u_mid_gf *= 0.5;
      if (myid == 0 && Mpi::WorldSize() == 1)
      {
         AppendMidpointVelocityQ2(pmesh, u_mid_gf, n, umid_out);
      }
      p_gf.SetFromTrueDofs(X_s.GetBlock(1));

      u_gf = u_next_gf;
      u_true = X_s.GetBlock(0);

      // Integrate physical viscous dissipation at midpoint t_mid via quadrature on u_mid_gf
      ViscousDissipationCoeff phi_mid_coeff(u_mid_gf, nu_used);
      ParLinearForm phi_lf(&t_space);
      phi_lf.AddDomainIntegrator(new DomainLFIntegrator(phi_mid_coeff, &ir));
      phi_lf.Assemble();
      // Sum over domain (integral_K Phi dx = sum_i (phi_lf_i * 1))
      ParGridFunction ones_gf(&t_space);
      ones_gf = 1.0;
      phi_lf.HostRead();
      ones_gf.HostRead();
      const double step_diss_num = phi_lf(ones_gf);
      double global_diss_num = 0.0;
      MPI_Allreduce(&step_diss_num, &global_diss_num, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
      integral_diss_num += dt * global_diss_num;

      // Analytical reference integral at t_mid
      const double step_diss_ex = nu_nominal * pi * pi * std::exp(-4.0 * pi * pi * nu_nominal * t_mid);
      integral_diss_exact += dt * step_diss_ex;

      // 2) Coupled Thermal step with live advection u_mid_gf . grad(T) and dissipation Phi(u_mid_gf)
      VectorGridFunctionCoefficient u_adv_coeff(&u_mid_gf);
      ParBilinearForm t_imp(&t_space), t_exp(&t_space);
      t_imp.AddDomainIntegrator(new MassIntegrator(inv_dt, &ir));
      t_imp.AddDomainIntegrator(new DiffusionIntegrator(half_kT, &ir));
      ConstantCoefficient half_c(0.5);
      t_imp.AddDomainIntegrator(new ConvectionIntegrator(u_adv_coeff, 0.5));
      t_imp.Assemble();

      t_exp.AddDomainIntegrator(new MassIntegrator(inv_dt, &ir));
      ConstantCoefficient minus_half_kT(-0.5 * kappa_T);
      t_exp.AddDomainIntegrator(new DiffusionIntegrator(minus_half_kT, &ir));
      t_exp.AddDomainIntegrator(new ConvectionIntegrator(u_adv_coeff, -0.5));
      t_exp.Assemble();
      t_exp.EliminateEssentialBC(all_bdr, Operator::DIAG_ZERO);
      t_exp.Finalize();
      std::unique_ptr<HypreParMatrix> T_exp_h(t_exp.ParallelAssemble());

      ParLinearForm b_t(&t_space);
      FunctionCoefficient q_ext_coeff([t_mid, nu_nominal, kappa_T](const Vector &x) {
         return ThermalExtSource(x, t_mid, nu_nominal, kappa_T, false);
      });
      b_t.AddDomainIntegrator(new DomainLFIntegrator(q_ext_coeff, &ir));
      if (!fault_no_diss)
      {
         b_t.AddDomainIntegrator(new DomainLFIntegrator(phi_mid_coeff, &ir));
      }
      b_t.Assemble();

      // Add explicit previous-step contribution T_exp_h * t_true into true-dof RHS
      Vector t_rhs_true(t_space.GetTrueVSize());
      b_t.ParallelAssemble(t_rhs_true);
      Vector t_exp_vec(t_space.GetTrueVSize());
      T_exp_h->Mult(t_true, t_exp_vec);
      t_rhs_true += t_exp_vec;
      t_rhs_true.SetSubVector(t_ess_tdof, 0.0);

      OperatorPtr T_imp_op;
      t_imp.FormSystemMatrix(t_ess_tdof, T_imp_op);
      HypreParMatrix *T_imp_h = T_imp_op.As<HypreParMatrix>();
      HypreBoomerAMG amg_t(*T_imp_h);
      amg_t.SetPrintLevel(0);
      GMRESSolver gmres_t(MPI_COMM_WORLD);
      gmres_t.SetRelTol(1e-12);
      gmres_t.SetAbsTol(1e-14);
      gmres_t.SetMaxIter(200);
      gmres_t.SetKDim(30);
      gmres_t.SetPrintLevel(0);
      gmres_t.SetOperator(*T_imp_h);
      gmres_t.SetPreconditioner(amg_t);
      Vector t_sol(t_space.GetTrueVSize());
      t_sol = 0.0;
      gmres_t.Mult(t_rhs_true, t_sol);
      total_thermal_iters += gmres_t.GetNumIterations();
      Vector t_res(t_space.GetTrueVSize());
      T_imp_h->Mult(t_sol, t_res);
      t_res -= t_rhs_true;
      last_thermal_res = t_res.Norml2() / std::max(1e-16, t_rhs_true.Norml2());
      MFEM_VERIFY(gmres_t.GetConverged() && std::isfinite(last_thermal_res), "Thermal GMRES failed");

      t_true = t_sol;
      t_gf.SetFromTrueDofs(t_true);
   }

   SyncGpu(use_cuda);
   const double solve_s = timer.RealTime();

   // Compute kinetic energy at t_end and final L2 errors
   VectorFunctionCoefficient u_ex_end(2, [t_end, nu_nominal](const Vector &x, Vector &u) {
      ExactVelocityVec(x, t_end, nu_nominal, u);
   });
   FunctionCoefficient t_ex_end([t_end](const Vector &x) { return ExactTempVal(x, t_end); });
   const IntegrationRule *irs[Geometry::NumGeom] = {};
   irs[Geometry::SQUARE] = &ir;
   const double l2_u = u_gf.ComputeL2Error(u_ex_end, irs);
   const double l2_t = t_gf.ComputeL2Error(t_ex_end, irs);

   // Export Q2 fields for independent Python physics & error verification
   ExportField2D(pmesh, u_gf, 2, prefix + "_u.csv", 2);
   ExportField2D(pmesh, p_gf, 1, prefix + "_p.csv", 1);
   ExportField2D(pmesh, t_gf, 2, prefix + "_T.csv", 1);

   if (myid == 0)
   {
      const long long total_dofs = u_space.GlobalTrueVSize() + p_space.GlobalTrueVSize() + t_space.GlobalTrueVSize();
      std::cout << std::setprecision(12)
                << "RESULT"
                << ",n=" << n
                << ",nsteps=" << nsteps
                << ",variant=" << variant
                << ",nu=" << nu_used
                << ",kappa_T=" << kappa_T
                << ",dofs=" << total_dofs
                << ",stokes_iters=" << total_stokes_iters
                << ",thermal_iters=" << total_thermal_iters
                << ",stokes_res=" << last_stokes_res
                << ",thermal_res=" << last_thermal_res
                << ",l2_u=" << l2_u
                << ",l2_T=" << l2_t
                << ",diss_int_num=" << integral_diss_num
                << ",diss_int_exact=" << integral_diss_exact
                << ",solve_s=" << solve_s
                << "\n";
   }
   return 0;
}
