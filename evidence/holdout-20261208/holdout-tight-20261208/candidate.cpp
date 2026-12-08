#include "mfem.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>

using namespace mfem;

enum BoundaryType { D, N, R };

int main(int argc, char **argv)
{
   if (argc != 2 && argc != 3) { return 2; }
   const std::string fault = argc == 3 ? argv[2] : "";
   Mesh mesh(argv[1], 1, 1);
   H1_FECollection collection(1, mesh.Dimension());
   FiniteElementSpace space(&mesh, &collection);
   GridFunction field(&space);
   field = 0.0;

   std::array<BoundaryType, 4> types = {D, N, R, D};
   using ScalarField = double (*)(const Vector &);
   const std::array<ScalarField, 4> data = {[](const Vector &p) -> double { return pow(p[0], 2) + 1.0/4.0; }, [](const Vector &p) -> double { return ((1.0/2.0)*p[1] + 3)*((5.0/2.0)*p[1] + 2); }, [](const Vector &p) -> double { return ((1.0/4.0)*p[0] + 1)*(2*pow(p[0], 2) + (1.0/2.0)*p[0] + 5.0/4.0) + (p[0] + 5.0/2.0)*(pow(p[0], 2) + (1.0/2.0)*p[0] + 2); }, [](const Vector &p) -> double { return pow(p[1], 2) + 1.0/4.0; }};
   const std::array<ScalarField, 4> beta = {[](const Vector &p) -> double { return 0; }, [](const Vector &p) -> double { return 0; }, [](const Vector &p) -> double { return (1.0/4.0)*p[0] + 1; }, [](const Vector &p) -> double { return 0; }};
   const std::array<ScalarField, 4> flux = {[](const Vector &p) -> double { return pow(p[0], 2) + 1.0/4.0; }, [](const Vector &p) -> double { return ((1.0/2.0)*p[1] + 3)*((5.0/2.0)*p[1] + 2); }, [](const Vector &p) -> double { return ((1.0/4.0)*p[0] + 1)*(2*pow(p[0], 2) + (1.0/2.0)*p[0] + 5.0/4.0) + (p[0] + 5.0/2.0)*(pow(p[0], 2) + (1.0/2.0)*p[0] + 2); }, [](const Vector &p) -> double { return pow(p[1], 2) + 1.0/4.0; }};
   FunctionCoefficient diffusion([](const Vector &p)
   {
      const double value = p[0] + (1.0/2.0)*p[1] + 2;
      MFEM_VERIFY(std::isfinite(value) && value > 0.0, "Diffusion must be finite and positive");
      return value;
   });
   FunctionCoefficient source([](const Vector &p) -> double { return -1.0/2.0*pow(p[0], 2) - 2*p[0]*(p[1] + 1) - 1.0/4.0*p[0] - 3.0/2.0*p[1] + (2*p[1] + 4)*(-p[0] - 1.0/2.0*p[1] - 2); });
   const IntegrationRule &segment_rule = IntRules.Get(Geometry::SEGMENT, 15);
   const IntegrationRule &cell_rule = IntRules.Get(Geometry::SQUARE, 15);
   std::array<Array<int>, 4> markers;
   std::array<std::unique_ptr<FunctionCoefficient>, 4> values;
   std::array<std::unique_ptr<FunctionCoefficient>, 4> betas;
   LinearForm load(&space);
#if 0
   std::ofstream native_load("native_boundary_load.dat");
   native_load << std::setprecision(17);
#endif
   BilinearForm form(&space);
   load.AddDomainIntegrator(new DomainLFIntegrator(source, &cell_rule));
   Array<int> dirichlet(4), essential;
   dirichlet = 0;

   const auto natural = std::find(types.begin(), types.end(), N);
   const int affected = natural == types.end() ? -1 : static_cast<int>(natural - types.begin());
   const auto robin = std::find(types.begin(), types.end(), R);
   const int robin_side = robin == types.end() ? -1 : static_cast<int>(robin - types.begin());
   if (fault == "boundary_type" && affected >= 0) { types[affected] = D; }

   for (int side = 0; side < 4; ++side)
   {
      markers[side].SetSize(4);
      markers[side] = 0;
      markers[side][side] = 1;
      values[side] = std::make_unique<FunctionCoefficient>([&, side](const Vector &p)
      {
         double value = data[side](p);
         if (side == affected)
         {
            if (fault == "neumann_flux") { value += 0.5; }
            if (fault == "outward_normal" || fault == "neumann_sign") { value = -value; }
         }
         if (fault == "outer_flux_sign" && side == 4 && types[side] == N) { value = -value; }
         if (types[side] == R && side == robin_side && fault == "robin_flux_sign")
         { value -= 2.0*flux[side](p); }
         return value;
      });

      if (types[side] == D)
      {
         dirichlet[side] = 1;
         field.ProjectBdrCoefficient(*values[side], markers[side]);
      }
      else
      {
#if !0
         auto *integrator = new BoundaryLFIntegrator(*values[side]);
         integrator->SetIntRule(&segment_rule);
         load.AddBoundaryIntegrator(integrator, markers[side]);
#endif
      }
      if (types[side] == R)
      {
         betas[side] = std::make_unique<FunctionCoefficient>([&, side](const Vector &p)
         {
            const double value = beta[side](p);
            MFEM_VERIFY(std::isfinite(value) && value >= 0.0, "Robin beta must be finite and nonnegative");
            if (side == robin_side && fault == "robin_coefficient") { return value + 0.5; }
            if (side == robin_side && fault == "robin_sign") { return -value; }
            return value;
         });
         form.AddBoundaryIntegrator(new MassIntegrator(*betas[side], &segment_rule), markers[side]);
      }
   }

   space.GetEssentialTrueDofs(dirichlet, essential);
   load.Assemble();
#if 0
   for (int side = 0; side < 4; ++side)
   {
      if (types[side] == D) { continue; }
      LinearForm term(&space);
      auto *integrator = new BoundaryLFIntegrator(*values[side]);
      integrator->SetIntRule(&segment_rule);
      term.AddBoundaryIntegrator(integrator, markers[side]);
      term.Assemble();
      load += term;
      native_load << side+1;
      for (int i = 0; i < term.Size(); ++i) { native_load << ' ' << term[i]; }
      native_load << '\n';
   }
   if (!native_load) { return 7; }
#endif
   const bool zero_mean = std::all_of(types.begin(), types.end(), [](BoundaryType kind) { return kind == N; });
   if (zero_mean)
   {
      double scale = 0.0;
      for (int i = 0; i < load.Size(); ++i) { scale += std::abs(load[i]); }
      if (std::abs(load.Sum()) > 2e-10*scale + 2e-14)
      {
         mfem::err << "Pure Neumann compatibility failed for the native load: " << load.Sum() << "\n";
         return 6;
      }
      // Eliminate the constant nullspace by pinning a vertex during CG.
      Array<int> vertex;
      space.GetVertexDofs(0, vertex);
      essential.Append(vertex[0]);
   }
   form.AddDomainIntegrator(new DiffusionIntegrator(diffusion, &cell_rule));
   form.Assemble();
   OperatorPtr op;
   Vector x, b;
   form.FormLinearSystem(essential, field, load, op, x, b);
   GSSmoother preconditioner(*op.As<SparseMatrix>());
   CGSolver cg;
   cg.SetOperator(*op);
   cg.SetPreconditioner(preconditioner);
   cg.SetRelTol(1e-12);
   cg.SetMaxIter(5000);
   cg.SetPrintLevel(-1);
   cg.Mult(b, x);
   form.RecoverFEMSolution(x, load, field);
   if (zero_mean)
   {
      ConstantCoefficient one(1.0);
      LinearForm integral(&space);
      integral.AddDomainIntegrator(new DomainLFIntegrator(one, &cell_rule));
      integral.Assemble();
      field -= integral(field)/integral.Sum();
   }

   std::ofstream result("sol.gf"), metrics("solver.json"), used_mesh("used.mesh");
   result << std::setprecision(17);
   used_mesh << std::setprecision(17);
   field.Save(result);
   mesh.Print(used_mesh);
   metrics << "{\"dofs\":" << space.GetTrueVSize()
           << ",\"iterations\":" << cg.GetNumIterations()
           << ",\"converged\":" << (cg.GetConverged() ? "true" : "false") << "}\n";
   return result && metrics && used_mesh && cg.GetConverged() ? 0 : 4;
}

