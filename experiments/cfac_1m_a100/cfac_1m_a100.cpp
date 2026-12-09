#include "mfem.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace mfem;

namespace
{
double NonPolySource(double x, double y)
{
   return std::exp(x) * std::cos(3.0 * y);
}

void SyncGpu(bool use_cuda)
{
   if (use_cuda)
   {
      const cudaError_t err = cudaDeviceSynchronize();
      MFEM_VERIFY(err == cudaSuccess, cudaGetErrorString(err));
   }
}

Mesh BuildUniformRisingMesh(int n)
{
   const int nv = (n + 1) * (n + 1);
   const int ne = 2 * n * n;
   const int nb = 4 * n;
   Mesh mesh(2, nv, ne, nb, 2);

   for (int j = 0; j <= n; ++j)
   {
      const double y = static_cast<double>(j) / n;
      for (int i = 0; i <= n; ++i)
      {
         const double x = static_cast<double>(i) / n;
         double coords[2] = {x, y};
         mesh.AddVertex(coords);
      }
   }

   int tri[3];
   for (int j = 0; j < n; ++j)
   {
      for (int i = 0; i < n; ++i)
      {
         const int sw = j * (n + 1) + i;
         const int se = sw + 1;
         const int nw = sw + n + 1;
         const int ne_v = nw + 1;

         tri[0] = sw; tri[1] = se; tri[2] = ne_v;
         mesh.AddTriangle(tri, 1);

         tri[0] = sw; tri[1] = ne_v; tri[2] = nw;
         mesh.AddTriangle(tri, 1);
      }
   }

   int seg[2];
   for (int i = 0; i < n; ++i)
   {
      seg[0] = i; seg[1] = i + 1;
      mesh.AddBdrSegment(seg, 1);
      seg[0] = n * (n + 1) + i + 1; seg[1] = n * (n + 1) + i;
      mesh.AddBdrSegment(seg, 1);
   }
   for (int j = 0; j < n; ++j)
   {
      seg[0] = (j + 1) * (n + 1) + n; seg[1] = j * (n + 1) + n;
      mesh.AddBdrSegment(seg, 1);
      seg[0] = j * (n + 1); seg[1] = (j + 1) * (n + 1);
      mesh.AddBdrSegment(seg, 1);
   }

   mesh.FinalizeTriMesh(1, 0, true);
   return mesh;
}
} // namespace

int main(int argc, char **argv)
{
   Mpi::Init(argc, argv);
   Hypre::Init();
   const int myid = Mpi::WorldRank();
   const int num_procs = Mpi::WorldSize();

   if (argc < 3)
   {
      if (myid == 0)
      {
         std::cerr << "Usage: cfac_1m_a100 <n> <out_prefix> [cuda|cpu] [write_bin:0|1]\n";
      }
      return 2;
   }

   const int n = std::stoi(argv[1]);
   const std::string out_prefix = argv[2];
   const std::string dev_str = (argc >= 4) ? argv[3] : "cuda";
   const bool use_cuda = (dev_str.find("cuda") != std::string::npos);
   const bool write_bin = (argc >= 5) ? (std::stoi(argv[4]) != 0) : true;

   int gpu_count = 0;
   int dev_id = -1;
   if (use_cuda)
   {
      cudaGetDeviceCount(&gpu_count);
      if (gpu_count > 0)
      {
         dev_id = myid % gpu_count;
         cudaSetDevice(dev_id);
      }
   }
   Device device(dev_str.c_str());

   using clock_t = std::chrono::steady_clock;
   const auto t_mesh0 = clock_t::now();

   Mesh serial_mesh = BuildUniformRisingMesh(n);
   ParMesh pmesh(MPI_COMM_WORLD, serial_mesh);
   serial_mesh.Clear();

   // Assign per-element centroid P0 loads into an L2(0) CUDA GridFunction
   L2_FECollection l2_fec(0, 2);
   ParFiniteElementSpace l2_space(&pmesh, &l2_fec);
   ParGridFunction p0_gf(&l2_space);
   p0_gf.HostWrite();
   const int local_ne = pmesh.GetNE();
   for (int e = 0; e < local_ne; ++e)
   {
      Array<int> verts;
      pmesh.GetElementVertices(e, verts);
      double cx = 0.0, cy = 0.0;
      for (int k = 0; k < 3; ++k)
      {
         const double *coords = pmesh.GetVertex(verts[k]);
         cx += coords[0];
         cy += coords[1];
      }
      p0_gf(e) = NonPolySource(cx / 3.0, cy / 3.0);
   }

   H1_FECollection fec(1, 2);
   ParFiniteElementSpace fespace(&pmesh, &fec);
   const HYPRE_BigInt true_dofs = fespace.GlobalTrueVSize();

   Array<int> ess_bdr(pmesh.bdr_attributes.Size() ? pmesh.bdr_attributes.Max() : 1);
   ess_bdr = 1;
   Array<int> ess_tdof_list;
   fespace.GetEssentialTrueDofs(ess_bdr, ess_tdof_list);

   const auto t_mesh1 = clock_t::now();
   SyncGpu(use_cuda);
   const auto t_asm0 = clock_t::now();

   GridFunctionCoefficient f_coeff(&p0_gf);
   ConstantCoefficient one(1.0);
   ConstantCoefficient zero(0.0);

   ParLinearForm b(&fespace);
   b.AddDomainIntegrator(new DomainLFIntegrator(f_coeff));
   b.Assemble();

   ParBilinearForm a(&fespace);
   a.AddDomainIntegrator(new DiffusionIntegrator(one));
   a.Assemble();

   ParGridFunction x(&fespace);
   x = 0.0;
   x.ProjectBdrCoefficient(zero, ess_bdr);

   OperatorPtr A;
   Vector B, X;
   a.FormLinearSystem(ess_tdof_list, x, b, A, X, B);

   SyncGpu(use_cuda);
   const auto t_asm1 = clock_t::now();

   HypreParMatrix *A_hypre = A.As<HypreParMatrix>();
   HypreBoomerAMG amg(*A_hypre);
   amg.SetPrintLevel(0);

   SyncGpu(use_cuda);
   const auto t_amg1 = clock_t::now();

   HyprePCG pcg(*A_hypre);
   pcg.SetTol(1e-12);
   pcg.SetAbsTol(0.0);
   pcg.SetMaxIter(300);
   pcg.SetPrintLevel(0);
   pcg.SetPreconditioner(amg);
   pcg.Mult(B, X);

   SyncGpu(use_cuda);
   const auto t_solve1 = clock_t::now();

   HYPRE_Int iters = 0;
   double res_norm = 0.0;
   pcg.GetNumIterations(iters);
   pcg.GetFinalResidualNorm(res_norm);
   a.RecoverFEMSolution(X, b, x);
   x.HostRead();

   // Count global interior free DOFs robustly from vertices
   const int nv_global = (n + 1) * (n + 1);
   const int ne_global = 2 * n * n;
   std::vector<double> u_local_sum(write_bin ? nv_global : 0, 0.0);
   std::vector<int> u_local_cnt(write_bin ? nv_global : 0, 0);

   const auto t_gather0 = clock_t::now();
   if (write_bin)
   {
      Array<int> dofs;
      for (int v = 0; v < pmesh.GetNV(); ++v)
      {
         const double *c = pmesh.GetVertex(v);
         const int gi = static_cast<int>(std::llround(c[0] * n));
         const int gj = static_cast<int>(std::llround(c[1] * n));
         const int gidx = gj * (n + 1) + gi;
         if (u_local_cnt[gidx] == 0)
         {
            fespace.GetVertexDofs(v, dofs);
            u_local_sum[gidx] = x(dofs[0]);
            u_local_cnt[gidx] = 1;
         }
      }

      std::vector<double> u_glob_sum(myid == 0 ? nv_global : 0, 0.0);
      std::vector<int> u_glob_cnt(myid == 0 ? nv_global : 0, 0);
      MPI_Reduce(u_local_sum.data(), u_glob_sum.data(), nv_global, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
      MPI_Reduce(u_local_cnt.data(), u_glob_cnt.data(), nv_global, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

      if (myid == 0)
      {
         std::vector<double> u_out(nv_global, 0.0);
         for (int k = 0; k < nv_global; ++k)
         {
            if (u_glob_cnt[k] > 0)
            {
               u_out[k] = u_glob_sum[k] / static_cast<double>(u_glob_cnt[k]);
            }
         }
         std::ofstream fu(out_prefix + "_u.bin", std::ios::binary);
         fu.write(reinterpret_cast<const char *>(u_out.data()), static_cast<std::streamsize>(nv_global * sizeof(double)));
         fu.close();
         MFEM_VERIFY(bool(fu), "failed writing u.bin");

         // Deterministic rising-diagonal P0 load table matching uniform_arrays(n)
         std::vector<double> loads_out(ne_global);
         const double h = 1.0 / n;
         for (int j = 0; j < n; ++j)
         {
            for (int i = 0; i < n; ++i)
            {
               const int sq = j * n + i;
               const double cx1 = (i + 2.0 / 3.0) * h;
               const double cy1 = (j + 1.0 / 3.0) * h;
               const double cx2 = (i + 1.0 / 3.0) * h;
               const double cy2 = (j + 2.0 / 3.0) * h;
               loads_out[2 * sq] = NonPolySource(cx1, cy1);
               loads_out[2 * sq + 1] = NonPolySource(cx2, cy2);
            }
         }
         std::ofstream fl(out_prefix + "_loads.bin", std::ios::binary);
         fl.write(reinterpret_cast<const char *>(loads_out.data()), static_cast<std::streamsize>(ne_global * sizeof(double)));
         fl.close();
         MFEM_VERIFY(bool(fl), "failed writing loads.bin");
      }
   }
   const auto t_gather1 = clock_t::now();

   const double mesh_s = std::chrono::duration<double>(t_mesh1 - t_mesh0).count();
   const double asm_s = std::chrono::duration<double>(t_asm1 - t_asm0).count();
   const double amg_setup_s = std::chrono::duration<double>(t_amg1 - t_asm1).count();
   const double solve_s = std::chrono::duration<double>(t_solve1 - t_amg1).count();
   const double gather_s = std::chrono::duration<double>(t_gather1 - t_gather0).count();

   double max_mesh_s = 0.0, max_asm_s = 0.0, max_amg_s = 0.0, max_solve_s = 0.0, max_gather_s = 0.0;
   MPI_Reduce(&mesh_s, &max_mesh_s, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
   MPI_Reduce(&asm_s, &max_asm_s, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
   MPI_Reduce(&amg_setup_s, &max_amg_s, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
   MPI_Reduce(&solve_s, &max_solve_s, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
   MPI_Reduce(&gather_s, &max_gather_s, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

   if (myid == 0)
   {
      const HYPRE_BigInt free_dofs = static_cast<HYPRE_BigInt>(n - 1) * static_cast<HYPRE_BigInt>(n - 1);
      std::cout << std::setprecision(12)
                << "RESULT"
                << ",n=" << n
                << ",np=" << num_procs
                << ",device=" << dev_str
                << ",gpu_count=" << gpu_count
                << ",global_verts=" << nv_global
                << ",global_cells=" << ne_global
                << ",true_dofs=" << true_dofs
                << ",free_dofs=" << free_dofs
                << ",iters=" << iters
                << ",res_norm=" << res_norm
                << ",mesh_s=" << max_mesh_s
                << ",assemble_s=" << max_asm_s
                << ",amg_setup_s=" << max_amg_s
                << ",solve_s=" << max_solve_s
                << ",gather_s=" << max_gather_s
                << "\n";
   }
   return 0;
}
