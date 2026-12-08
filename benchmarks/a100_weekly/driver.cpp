#include "mfem.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace mfem;
using namespace std;
namespace
{
bool on_gpu;
constexpr double pi = 3.14159265358979323846;

void Sync()
{
   if (on_gpu)
   {
      const auto status = cudaDeviceSynchronize();
      MFEM_VERIFY(status == cudaSuccess, cudaGetErrorString(status));
   }
}

double Elapsed(StopWatch &clock)
{
   Sync();
   const double seconds = clock.RealTime();
   clock.Clear();
   clock.Start();
   return seconds;
}

double Wave(const Vector &x, bool rhs)
{
   constexpr int modes[][3] = {{1,1,1}, {7,3,5}, {5,8,2}};
   constexpr double weights[] = {1.0, 0.23, 0.11};
   double ans = 0.0;
   for (int k = 0; k < 3; ++k)
   {
      double term = weights[k], eigenvalue = 0.0;
      for (int d = 0; d < 3; ++d)
      {
         const double q = modes[k][d] * pi;
         term *= sin(q * x[d]);
         eigenvalue += q * q;
      }
      ans += rhs ? term * eigenvalue : term;
   }
   return ans;
}

double Gaussian(const Vector &x, bool rhs)
{
   const double r2 = pow(x[0] - 0.375, 2) + pow(x[1] - 0.375, 2);
   const double result = exp(-100.0 * r2);
   return rhs ? 400.0 * (1.0 - 100.0 * r2) * result : result;
}

void ReadyAMG(HypreBoomerAMG &amg)
{
   amg.SetPrintLevel(0);
   amg.SetMaxIter(1);
   amg.SetTol(0.0);
   Vector zero(amg.Width()), result(amg.Height());
   zero = 0.0;
   result = 0.0;
   amg.Setup(zero, result);
}

class PMultigrid : public GeometricMultigrid
{
   ConstantCoefficient one{1.0};

public:
   PMultigrid(ParFiniteElementSpaceHierarchy &spaces, const Array<int> &boundary,
              ParBilinearForm &fine_form, Operator &fine_operator)
      : GeometricMultigrid(spaces, boundary)
   {
      auto &coarse = spaces.GetFESpaceAtLevel(0);
      auto *coarse_form = new ParBilinearForm(&coarse);
      coarse_form->AddDomainIntegrator(new DiffusionIntegrator(one));
      coarse_form->Assemble();
      bfs.Append(coarse_form);
      auto *matrix = new HypreParMatrix;
      coarse_form->FormSystemMatrix(*essentialTrueDofs[0], *matrix);
      auto *amg = new HypreBoomerAMG(*matrix);
      ReadyAMG(*amg);
      AddLevel(matrix, amg, true, true);

      const int last = spaces.GetNumLevels() - 1;
      for (int level = 1; level <= last; ++level)
      {
         auto &space = spaces.GetFESpaceAtLevel(level);
         const auto &ess = *essentialTrueDofs[level];
         auto *form = &fine_form;
         auto *op = &fine_operator;
         if (level < last)
         {
            form = new ParBilinearForm(&space);
            form->SetAssemblyLevel(AssemblyLevel::PARTIAL);
            form->AddDomainIntegrator(new DiffusionIntegrator(one));
            form->Assemble();
            bfs.Append(form);
            OperatorHandle handle;
            form->FormSystemMatrix(ess, handle);
            handle.SetOperatorOwner(false);
            op = handle.Ptr();
         }
         Vector diag(space.GetTrueVSize());
         form->AssembleDiagonal(diag);
         auto *smoother = new OperatorChebyshevSmoother(*op, diag, ess, 2, MPI_COMM_WORLD);
         AddLevel(op, smoother, level < last, true);
      }
      SetCycleType(Multigrid::CycleType::VCYCLE, 1, 1);
   }
};

struct SolveResult
{
   int iterations;
   double seconds;
   double residual;
};

SolveResult Solve(Operator &a, Solver &prec, const Vector &b, Vector &x, bool use_initial,
                  bool distributed = false)
{
   CGSolver cg(MPI_COMM_WORLD);
   cg.iterative_mode = use_initial;
   cg.SetRelTol(1e-12);
   cg.SetAbsTol(0.0);
   cg.SetMaxIter(3000);
   cg.SetPrintLevel(0);
   cg.SetOperator(a);
   cg.SetPreconditioner(prec);
   if (!use_initial) { x = 0.0; }
   Sync();
   if (distributed) { MPI_Barrier(MPI_COMM_WORLD); }
   StopWatch clock;
   clock.Start();
   cg.Mult(b, x);
   const double elapsed = Elapsed(clock);

   Vector r(b.Size());
   a.Mult(x, r);
   r -= b;
   const double residual = distributed ?
       sqrt(InnerProduct(MPI_COMM_WORLD, r, r) / InnerProduct(MPI_COMM_WORLD, b, b)) :
       r.Norml2() / b.Norml2();
   MFEM_VERIFY(cg.GetConverged() && std::isfinite(residual) && residual <= 3e-10,
               "PCG validation failed, true relative residual = " << residual);
   return {cg.GetNumIterations(), elapsed, residual};
}

void Fixed(int n, int p, const string &method, int repetitions, const string &field_path,
           bool multiple_rhs = false, bool localized_rhs = false)
{
   StopWatch timer;
   timer.Start();
   Mesh mesh = Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
   ParMesh parallel(MPI_COMM_WORLD, mesh);
   vector<unique_ptr<H1_FECollection>> collections;
   collections.emplace_back(new H1_FECollection(1, 3));
   ParFiniteElementSpaceHierarchy spaces(&parallel,
      new ParFiniteElementSpace(&parallel, collections.back().get()), false, true);
   for (int order = 2; order <= p; order *= 2)
   {
      collections.emplace_back(new H1_FECollection(order, 3));
      spaces.AddOrderRefinedLevel(collections.back().get());
   }
   auto &space = spaces.GetFinestFESpace();
   Array<int> boundary(parallel.bdr_attributes.Max()), ess;
   boundary = 1;
   space.GetEssentialTrueDofs(boundary, ess);
   const double mesh_s = Elapsed(timer);

   const IntegrationRule &rule = IntRules.Get(Geometry::CUBE, 2*p+8);
   const IntegrationRule *errors[Geometry::NumGeom] = {};
   errors[Geometry::CUBE] = &rule;
   FunctionCoefficient exact([](const Vector &x) { return Wave(x, false); });
   int rhs_index = 0;
   FunctionCoefficient rhs([&rhs_index, multiple_rhs, localized_rhs](const Vector &x)
   {
      if (!localized_rhs)
      {
         const double base = Wave(x, true);
         if (rhs_index == 0) { return base; }
         const int kx = rhs_index + 1, ky = rhs_index % 5 + 2, kz = rhs_index % 7 + 2;
         return base + 0.2*pi*pi*(kx*kx + ky*ky + kz*kz) *
                sin(kx*pi*x[0])*sin(ky*pi*x[1])*sin(kz*pi*x[2]);
      }
      if (!multiple_rhs) { return Wave(x, true); }
      // Exact u = exp(-a * |x-center|^2) times the product of sin(pi*x_d).
      // Coprime moduli enumerate every center/width pair in twelve loads.
      constexpr double centers[4][3] = {
         {0.50, 0.50, 0.50}, {0.22, 0.37, 0.63},
         {0.75, 0.74, 0.29}, {0.13, 0.68, 0.50}
      };
      constexpr double widths[] = {48.0, 96.0, 192.0};
      const auto &center = centers[rhs_index % 4];
      const double a = widths[rhs_index % 3];
      double sine[3], second[3], r2 = 0.0;
      for (int d = 0; d < 3; ++d)
      {
         const double delta = x[d] - center[d];
         r2 += delta * delta;
         sine[d] = sin(pi*x[d]);
         second[d] = (4*a*a*delta*delta - 2*a - pi*pi)*sine[d]
                     - 4*a*pi*delta*cos(pi*x[d]);
      }
      return -exp(-a*r2) * (second[0]*sine[1]*sine[2] +
                            sine[0]*second[1]*sine[2] +
                            sine[0]*sine[1]*second[2]);
   });
   ConstantCoefficient one(1.0);
   ParLinearForm b(&space);
   b.AddDomainIntegrator(new DomainLFIntegrator(rhs, &rule));
   b.Assemble();
   ParGridFunction field(&space);
   field = 0.0;
   ParBilinearForm a(&space);
   if (method != "full") { a.SetAssemblyLevel(AssemblyLevel::PARTIAL); }
   a.AddDomainIntegrator(new DiffusionIntegrator(one));
   a.Assemble();
   OperatorHandle op;
   Vector x, btrue;
   a.FormLinearSystem(ess, field, b, op, x, btrue);
   const double assembly_s = Elapsed(timer);

   auto make_preconditioner = [&](const string &name, unique_ptr<ParLORDiscretization> &lor)
   {

      unique_ptr<Solver> preconditioner;
      if (name == "jacobi")
      {
         preconditioner.reset(new OperatorJacobiSmoother(a, ess));
      }
      else if (name == "p-mg")
      {
         preconditioner.reset(new PMultigrid(spaces, boundary, a, *op));
      }
      else
      {
         auto *matrix = op.Is<HypreParMatrix>();
         if (name == "lor-amg")
         {
            lor.reset(new ParLORDiscretization(space));
            if (p == 8)
            {
               // The batched Q8 matrix produces NaNs on this MFEM/CUDA build.
               // Keep the LOR discretization and use the legacy assembly path.
               lor->LegacyAssembleSystem(a, ess);
            }
            else { lor->AssembleSystem(a, ess); }
            matrix = &lor->GetAssembledMatrix();
         }
         MFEM_VERIFY(matrix, "assembled AMG matrix is required");
         auto *amg = new HypreBoomerAMG(*matrix);
         preconditioner.reset(amg);
         ReadyAMG(*amg);
      }
      return preconditioner;
   };

   if (multiple_rhs)
   {
      constexpr int count = 12;
      vector<Vector> loads(count);
      loads[0] = btrue;
      timer.Clear();
      timer.Start();
      for (rhs_index = 1; rhs_index < count; ++rhs_index)
      {
         b.Assemble();
         loads[rhs_index].SetSize(space.GetTrueVSize());
         b.ParallelAssemble(loads[rhs_index]);
         loads[rhs_index].SetSubVector(ess, 0.0);
      }
      const double extra_loads_s = Elapsed(timer);
      Vector work(x.Size());
      op->Mult(loads[0], work);
      Sync();
      cout << "preparation," << mesh_s << ',' << assembly_s << ',' << extra_loads_s << endl;

      const string methods[] = {"jacobi", "lor-amg", "p-mg"};
      for (int round = 0; round < repetitions; ++round)
      {
         for (int position = 0; position < 3; ++position)
         {
            const string &name = methods[(round + position) % 3];
            unique_ptr<ParLORDiscretization> lor;
            timer.Clear();
            timer.Start();
            auto preconditioner = make_preconditioner(name, lor);
            const double setup_s = Elapsed(timer);
            double cumulative = setup_s;
            double cumulative_wall = setup_s;
            for (int k = 0; k < count; ++k)
            {
               timer.Clear();
               timer.Start();
               const auto solved = Solve(*op, *preconditioner, loads[k], x, false);
               cumulative_wall += Elapsed(timer);
               cumulative += solved.seconds;
               cout << "multirhs," << round+1 << ',' << position+1 << ',' << name << ',' << k+1
                    << ',' << space.GlobalTrueVSize() << ',' << setup_s << ',' << solved.seconds
                    << ',' << solved.iterations << ',' << solved.residual << ',' << cumulative
                    << ',' << cumulative_wall << endl;
            }
         }
      }
      return;
   }

   for (int repetition = 0; repetition <= repetitions; ++repetition)
   {
      Sync();
      timer.Clear();
      timer.Start();
      unique_ptr<ParLORDiscretization> lor;
      auto preconditioner = make_preconditioner(method, lor);
      const double setup_s = Elapsed(timer);
      const auto first = Solve(*op, *preconditioner, btrue, x, false);
      const auto reused = Solve(*op, *preconditioner, btrue, x, false);

      // Check the manufactured error on the warm-up and the last formal solve.
      double l2_error = -1.0;
      if (repetition == 0 || repetition == repetitions)
      {
         a.RecoverFEMSolution(x, b, field);
         l2_error = field.ComputeL2Error(exact, errors);
         MFEM_VERIFY(isfinite(l2_error) && l2_error <= 0.1, "manufactured error exceeds tolerance");
      }
      cout << "fixed," << method << ',' << n << ',' << p << ',' << space.GlobalTrueVSize()
           << ',' << repetition << ',' << mesh_s << ',' << assembly_s << ',' << setup_s
           << ',' << first.seconds << ',' << first.iterations << ',' << first.residual
           << ',' << reused.seconds << ',' << reused.iterations << ',' << reused.residual
           << ',' << l2_error << endl;
   }
   if (field_path != "-")
   {
      ofstream out(field_path);
      out.precision(17);
      const double *values = x.HostRead();
      for (int i = 0; i < x.Size(); ++i) { out << values[i] << '\n'; }
      MFEM_VERIFY(out, "unable to write smoke test field");
   }
}



void Scaling(int n, int p, const string &method, int repeats, int local_rank)
{
   const MPI_Comm comm = MPI_COMM_WORLD;
   const int rank = Mpi::WorldRank(), ranks = Mpi::WorldSize();
   ConstantCoefficient one(1.0);
   FunctionCoefficient exact([](const Vector &x) { return Wave(x, false); });
   FunctionCoefficient rhs([](const Vector &x) { return Wave(x, true); });
   const IntegrationRule &rule = IntRules.Get(Geometry::CUBE, 2*p+8);
   const IntegrationRule *errors[Geometry::NumGeom] = {};
   errors[Geometry::CUBE] = &rule;
   const auto phase_start = [&]()
   {
      Sync();
      MPI_Barrier(comm);
      return MPI_Wtime();
   };
#ifdef _WIN32
   const int pid = _getpid();
#else
   const int pid = getpid();
#endif
   for (int rep = 0; rep <= repeats; ++rep)
   {
      const double start = phase_start();
      Mesh mesh = Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
      ParMesh parallel(comm, mesh);
      H1_FECollection collection(p, 3);
      ParFiniteElementSpace space(&parallel, &collection);
      const auto dofs = space.GlobalTrueVSize();
      Array<int> boundary(parallel.bdr_attributes.Max()), ess;
      boundary = 1;
      space.GetEssentialTrueDofs(boundary, ess);
      const double mesh_s = MPI_Wtime() - start;

      const double assembly_start = phase_start();
      ParGridFunction field(&space);
      field = 0.0;
      ParLinearForm load(&space);
      load.AddDomainIntegrator(new DomainLFIntegrator(rhs, &rule));
      load.Assemble();
      ParBilinearForm form(&space);
      form.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      form.AddDomainIntegrator(new DiffusionIntegrator(one));
      form.Assemble();
      OperatorHandle op;
      Vector x, b;
      form.FormLinearSystem(ess, field, load, op, x, b);
      Sync();
      const double assembly_s = MPI_Wtime() - assembly_start;

      const double setup_start = phase_start();
      unique_ptr<ParLORDiscretization> lor;
      unique_ptr<Solver> prec;
      if (method == "jacobi")
      {
         prec = make_unique<OperatorJacobiSmoother>(form, ess);
      }
      else
      {
         lor = make_unique<ParLORDiscretization>(space);
         lor->AssembleSystem(form, ess);
         auto amg = make_unique<HypreBoomerAMG>(lor->GetAssembledMatrix());
         ReadyAMG(*amg);
         prec = std::move(amg);
      }
      Sync();
      const double setup_s = MPI_Wtime() - setup_start;

      const auto first = Solve(*op, *prec, b, x, false, true);
      Sync();
      const double end_to_end_s = MPI_Wtime() - start;
      const auto reused = Solve(*op, *prec, b, x, false, true);
      form.RecoverFEMSolution(x, load, field);
      const double error = field.ComputeL2Error(exact, errors);
      MFEM_VERIFY(isfinite(error) && error <= 0.1, "manufactured error exceeds tolerance");

      const double local[] = {mesh_s, assembly_s, setup_s, first.seconds, reused.seconds, end_to_end_s};
      constexpr int phases = sizeof(local) / sizeof(local[0]);
      vector<double> times(ranks * phases);
      double maximum[phases];
      MPI_Gather(local, phases, MPI_DOUBLE, times.data(), phases, MPI_DOUBLE, 0, comm);
      MPI_Reduce(local, maximum, phases, MPI_DOUBLE, MPI_MAX, 0, comm);
      const int identity[] = {local_rank, pid};
      vector<int> identities(ranks * 2);
      MPI_Gather(identity, 2, MPI_INT, identities.data(), 2, MPI_INT, 0, comm);
      if (rank == 0)
      {
         const auto emit = [&](int r, int gpu, int process, const double *values)
         {
            cout << "scaling," << method << ',' << n << ',' << p << ',' << ranks << ','
                 << rep << ',' << r << ',' << gpu << ',' << process << ',' << dofs;
            for (int i = 0; i < phases; ++i) { cout << ',' << values[i]; }
            cout << ',' << first.iterations << ',' << first.residual << ','
                 << reused.iterations << ',' << reused.residual << ',' << error << endl;
         };
         for (int r = 0; r < ranks; ++r)
         {
            emit(r, identities[2*r], identities[2*r + 1], &times[r * phases]);
         }
         emit(-1, -1, -1, maximum);
      }
   }
}

void ExportQuadField(ParMesh &mesh, ParGridFunction &field, const string &path)
{
   ofstream out(path);
   out.precision(17);
   for (int e = 0; e < mesh.GetNE(); ++e)
   {
      auto &map = *mesh.GetElementTransformation(e);
      Vector corner(2), opposite(2);
      IntegrationPoint ip;
      ip.Set2(0.0, 0.0);
      map.Transform(ip, corner);
      ip.Set2(1.0, 1.0);
      map.Transform(ip, opposite);
      out << corner[0] << ',' << corner[1] << ',' << opposite[0] << ',' << opposite[1];
      for (int j = 0; j < 3; ++j)
      {
         for (int i = 0; i < 3; ++i)
         {
            ip.Set2(0.5*i, 0.5*j);
            out << ',' << field.GetValue(e, ip);
         }
      }
      out << '\n';
   }
   MFEM_VERIFY(out, "unable to write AMR field");
}

void Adaptive(const string &strategy, const string &plan, const string &prefix)
{
   constexpr double target = 3.2e-5;
   constexpr int max_steps = 20;
   StopWatch timer;
   timer.Start();
   Mesh mesh = Mesh::MakeCartesian2D(4, 4, Element::QUADRILATERAL, true, 1.0, 1.0);
   mesh.EnsureNCMesh();
   ParMesh parallel(MPI_COMM_WORLD, mesh);
   H1_FECollection h1(2, 2);
   ParFiniteElementSpace space(&parallel, &h1);
   L2_FECollection l2(2, 2);
   RT_FECollection rt(1, 2);
   ParFiniteElementSpace flux(&parallel, &l2, 2), smooth_flux(&parallel, &rt);
   ParGridFunction field(&space);
   field = 0.0;
   Array<int> boundary(parallel.bdr_attributes.Max());
   boundary = 1;
   FunctionCoefficient exact([](const Vector &x) { return Gaussian(x, false); });
   FunctionCoefficient rhs([](const Vector &x) { return Gaussian(x, true); });
   ConstantCoefficient one(1.0);
   DiffusionIntegrator flux_integrator(one);
   const IntegrationRule &rule = IntRules.Get(Geometry::SQUARE, 18);
   const IntegrationRule *errors[Geometry::NumGeom] = {};
   errors[Geometry::SQUARE] = &rule;
   const bool record = strategy == "pilot";
   const bool local = strategy != "uniform";
   ifstream replay;
   if (local && !record) { replay.open(plan); MFEM_VERIFY(replay, "missing AMR replay sequence"); }
   ofstream marks;
   if (record) { marks.open(plan); MFEM_VERIFY(marks, "cannot save AMR replay sequence"); }
   const double initial_s = Elapsed(timer);

   for (int step = 0; step < max_steps; ++step)
   {
      const int ne = parallel.GetNE();
      const long long ndof = space.GlobalTrueVSize();
      Array<int> essential;
      StopWatch stage;
      stage.Start();
      space.GetEssentialTrueDofs(boundary, essential);
      field.ProjectBdrCoefficient(exact, boundary);
      ParLinearForm b(&space);
      b.AddDomainIntegrator(new DomainLFIntegrator(rhs, &rule));
      b.Assemble();
      ParBilinearForm a(&space);
      a.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      a.SetDiagonalPolicy(Operator::DIAG_ONE);
      a.AddDomainIntegrator(new DiffusionIntegrator(one));
      a.Assemble();
      OperatorHandle op;
      Vector x, btrue;
      a.FormLinearSystem(essential, field, b, op, x, btrue, 1);
      const double assembly_s = Elapsed(stage);
      OperatorJacobiSmoother prec(a, essential);
      const double setup_s = Elapsed(stage);
      const auto solve = Solve(*op, prec, btrue, x, true);
      const double verify_residual_s = Elapsed(stage) - solve.seconds;
      cout << "amr_residual," << step << ',' << verify_residual_s << endl;
      a.RecoverFEMSolution(x, b, field);
      const double error = field.ComputeL2Error(exact, errors);
      const double recover_error_s = Elapsed(stage);

      double estimate_s = 0.0, mesh_s = 0.0, transfer_s = 0.0;
      if (error > target)
      {
         Array<Refinement> ids;
         if (local)
         {
            L2ZienkiewiczZhuEstimator estimator(flux_integrator, field, flux, smooth_flux);
            ThresholdRefiner refiner(estimator);
            refiner.SetTotalErrorFraction(0.7);
            refiner.MarkWithoutRefining(parallel, ids);
         }
         estimate_s = Elapsed(stage);

         if (record)
         {
            marks << ne << ' ' << ids.Size();
            for (const auto &id : ids) { marks << ' ' << id.index; }
            marks << endl;
         }
         if (local && !record)
         {
            int expected_ne = 0, count = 0;
            replay >> expected_ne >> count;
            MFEM_VERIFY(replay && expected_ne == ne && count > 0, "AMR replay mesh differs");
            ids.SetSize(0);
            for (int i = 0; i < count; ++i)
            {
               int element = -1;
               replay >> element;
               MFEM_VERIFY(replay && element >= 0 && element < ne, "invalid replay element");
               ids.Append(Refinement(element));
            }
         }

         if (local)
         {
            MFEM_VERIFY(ids.Size() > 0, "AMR selected zero elements");
            parallel.GeneralRefinement(ids, 1, 1);
         }
         else { parallel.UniformRefinement(); }
         mesh_s = Elapsed(stage);
         space.Update();
         field.Update();
         flux.Update(false);
         smooth_flux.Update(false);
         space.UpdatesFinished();
         transfer_s = Elapsed(stage);
      }
      cout << "amr," << strategy << ',' << step << ',' << ne << ',' << ndof << ','
           << (step == 0 ? initial_s : 0.0) << ',' << assembly_s << ',' << setup_s << ','
           << solve.seconds << ',' << solve.iterations << ',' << solve.residual << ','
           << error << ',' << recover_error_s << ',' << estimate_s << ',' << mesh_s << ','
           << transfer_s << endl;
      if (error <= target)
      {
         stage.Clear();
         stage.Start();
         ExportQuadField(parallel, field, prefix);
         cout << "amr_export," << Elapsed(stage) << endl;
         return;
      }
   }
   MFEM_ABORT("AMR reached step limit without meeting the error target");
}
}

int main(int argc, char **argv)
{
   const auto process_start = chrono::steady_clock::now();
   Mpi::Init(argc, argv);
   MFEM_VERIFY(argc >= 3, "expected a benchmark mode and cpu/cuda");
   const string mode = argv[1], backend = argv[2];
   MFEM_VERIFY(backend == "cuda" || backend == "cpu", "unknown backend");
   on_gpu = backend == "cuda";
   const bool scaling = mode == "scaling";
   MFEM_VERIFY(scaling || Mpi::WorldSize() == 1, "this benchmark mode requires one MPI rank");
   int local_rank = 0;
   int dev_id = 0;
   if (scaling)
   {
      const char *env = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
      MFEM_VERIFY(env || Mpi::WorldSize() == 1, "missing Open MPI local rank");
      if (env) { local_rank = stoi(env); }
      dev_id = local_rank;
      if (on_gpu)
      {
         int visible_devices = 0;
         const auto status = cudaGetDeviceCount(&visible_devices);
         MFEM_VERIFY(status == cudaSuccess, cudaGetErrorString(status));
         const char *shared_env = getenv("MFEM_ALLOW_SHARED_GPU");
         const bool allow_shared = (shared_env && string(shared_env) == "1");
         if (allow_shared)
         {
            MFEM_VERIFY(visible_devices > 0 && local_rank >= 0, "no visible CUDA device");
            dev_id = local_rank % visible_devices;
         }
         else
         {
            MFEM_VERIFY(local_rank >= 0 && local_rank < visible_devices, "local rank has no visible CUDA device");
         }
      }
   }
   if (!scaling) { Hypre::Init(); }
   Device device(backend.c_str(), dev_id);
   const char *ga = getenv("MFEM_GPU_AWARE_MPI");
   Device::SetGPUAwareMPI(ga != nullptr && string(ga) == "1");
   if (scaling) { Hypre::Init(); }
   if (Mpi::WorldRank() == 0)
   {
      device.Print();
      cout << "gpu_aware_mpi," << (Device::GetGPUAwareMPI() ? 1 : 0) << endl;
   }
   cout << setprecision(17);
   if (scaling)
   {
      MFEM_VERIFY(argc == 7, "scaling cpu/cuda n p jacobi/lor-amg repeats");
      const string method = argv[5];
      const int n = stoi(argv[3]), p = stoi(argv[4]), repeats = stoi(argv[6]);
      MFEM_VERIFY(n > 0 && (p == 2 || p == 4) && repeats > 0, "invalid scaling grid or repetitions");
      MFEM_VERIFY(method == "jacobi" || method == "lor-amg", "unknown scaling preconditioner");
      Scaling(n, p, method, repeats, dev_id);
   }
   else if (mode == "fixed")
   {
      MFEM_VERIFY(argc == 8, "fixed cpu/cuda n p jacobi/lor-amg/p-mg/full repeats field_path");
      const string method = argv[5];
      MFEM_VERIFY(method == "jacobi" || method == "lor-amg" || method == "p-mg" ||
                  method == "full", "unknown preconditioner");
      Fixed(stoi(argv[3]), stoi(argv[4]), method, stoi(argv[6]), argv[7]);
   }
   else if (mode == "multirhs")
   {
      MFEM_VERIFY(argc == 4 || argc == 5, "multirhs cuda rounds [sine|localized]");
      const string cohort = argc == 5 ? argv[4] : "sine";
      MFEM_VERIFY(cohort == "sine" || cohort == "localized", "unknown multirhs cohort");
      Fixed(12, 8, "shared", stoi(argv[3]), "-", true, cohort == "localized");
   }
   else
   {
      MFEM_VERIFY(mode == "amr" && argc == 6, "amr cpu/cuda pilot/local/uniform plan field_path");
      const string strategy = argv[3];
      MFEM_VERIFY(strategy == "pilot" || strategy == "local" || strategy == "uniform",
                  "unknown refinement strategy");
      Sync();
      cout << "amr_startup," << chrono::duration<double>(chrono::steady_clock::now() - process_start).count() << endl;
      Adaptive(strategy, argv[4], argv[5]);
   }
}
