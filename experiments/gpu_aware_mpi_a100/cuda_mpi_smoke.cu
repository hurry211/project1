// Microbenchmark & smoke test for raw device-pointer GPU-aware MPI vs host-staged MPI.
#include <cuda_runtime.h>
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(expr)                                                          \
   do {                                                                           \
      cudaError_t err = (expr);                                                   \
      if (err != cudaSuccess) {                                                   \
         fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,            \
                 cudaGetErrorString(err));                                        \
         MPI_Abort(MPI_COMM_WORLD, 1);                                            \
      }                                                                           \
   } while (0)

__global__ void fill_pattern(double *buf, int n, double offset)
{
   int idx = blockIdx.x * blockDim.x + threadIdx.x;
   if (idx < n) { buf[idx] = offset + static_cast<double>(idx) * 1e-6; }
}

__global__ void verify_pattern(const double *buf, int n, double expected_offset, double *max_err_out)
{
   int idx = blockIdx.x * blockDim.x + threadIdx.x;
   if (idx == 0)
   {
      double m = 0.0;
      for (int i = 0; i < n; i += 257)
      {
         double diff = fabs(buf[i] - (expected_offset + static_cast<double>(i) * 1e-6));
         if (diff > m) { m = diff; }
      }
      *max_err_out = m;
   }
}

int main(int argc, char **argv)
{
   MPI_Init(&argc, &argv);
   int rank = 0, size = 1;
   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
   MPI_Comm_size(MPI_COMM_WORLD, &size);
   if (size != 2)
   {
      if (rank == 0) { fprintf(stderr, "Requires -np 2\n"); }
      MPI_Finalize();
      return 1;
   }

   int visible = 0;
   CUDA_CHECK(cudaGetDeviceCount(&visible));
   int dev = (visible > 1) ? (rank % visible) : 0;
   CUDA_CHECK(cudaSetDevice(dev));

   int can01 = -1, can10 = -1;
   if (rank == 0 && visible > 1)
   {
      CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, 0, 1));
      CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, 1, 0));
      printf("p2p,visible=%d,canAccessPeer_0_1=%d,canAccessPeer_1_0=%d\n", visible, can01, can10);
   }
   else if (rank == 0)
   {
      printf("p2p,visible=%d,canAccessPeer_0_1=0,canAccessPeer_1_0=0\n", visible);
   }

   const int N = 1 << 20; // 1,048,576 doubles = 8 MiB
   const size_t bytes = static_cast<size_t>(N) * sizeof(double);
   double *d_send = nullptr, *d_recv = nullptr, *d_err = nullptr;
   CUDA_CHECK(cudaMalloc(&d_send, bytes));
   CUDA_CHECK(cudaMalloc(&d_recv, bytes));
   CUDA_CHECK(cudaMalloc(&d_err, sizeof(double)));

   std::vector<double> h_send(N), h_recv(N);

   const double my_off = (rank == 0) ? 10.0 : 20.0;
   const double peer_off = (rank == 0) ? 20.0 : 10.0;
   fill_pattern<<<(N + 255) / 256, 256>>>(d_send, N, my_off);
   CUDA_CHECK(cudaDeviceSynchronize());

   const int peer = 1 - rank;
   const int warmup = 5, iters = 50;

   // 1) Direct GPU-aware MPI_Sendrecv on cudaMalloc pointers
   for (int i = 0; i < warmup; ++i)
   {
      MPI_Sendrecv(d_send, N, MPI_DOUBLE, peer, 100,
                   d_recv, N, MPI_DOUBLE, peer, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
   }
   MPI_Barrier(MPI_COMM_WORLD);
   double t0 = MPI_Wtime();
   for (int i = 0; i < iters; ++i)
   {
      MPI_Sendrecv(d_send, N, MPI_DOUBLE, peer, 100,
                   d_recv, N, MPI_DOUBLE, peer, 100, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
   }
   MPI_Barrier(MPI_COMM_WORLD);
   double dt_direct = (MPI_Wtime() - t0) / iters;

   double h_err_direct = -1.0;
   verify_pattern<<<1, 1>>>(d_recv, N, peer_off, d_err);
   CUDA_CHECK(cudaMemcpy(&h_err_direct, d_err, sizeof(double), cudaMemcpyDeviceToHost));

   // 2) Host-staged D2H -> MPI_Sendrecv -> H2D
   for (int i = 0; i < warmup; ++i)
   {
      CUDA_CHECK(cudaMemcpy(h_send.data(), d_send, bytes, cudaMemcpyDeviceToHost));
      MPI_Sendrecv(h_send.data(), N, MPI_DOUBLE, peer, 200,
                   h_recv.data(), N, MPI_DOUBLE, peer, 200, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      CUDA_CHECK(cudaMemcpy(d_recv, h_recv.data(), bytes, cudaMemcpyHostToDevice));
   }
   MPI_Barrier(MPI_COMM_WORLD);
   t0 = MPI_Wtime();
   for (int i = 0; i < iters; ++i)
   {
      CUDA_CHECK(cudaMemcpy(h_send.data(), d_send, bytes, cudaMemcpyDeviceToHost));
      MPI_Sendrecv(h_send.data(), N, MPI_DOUBLE, peer, 200,
                   h_recv.data(), N, MPI_DOUBLE, peer, 200, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      CUDA_CHECK(cudaMemcpy(d_recv, h_recv.data(), bytes, cudaMemcpyHostToDevice));
   }
   MPI_Barrier(MPI_COMM_WORLD);
   double dt_staged = (MPI_Wtime() - t0) / iters;

   double h_err_staged = -1.0;
   verify_pattern<<<1, 1>>>(d_recv, N, peer_off, d_err);
   CUDA_CHECK(cudaMemcpy(&h_err_staged, d_err, sizeof(double), cudaMemcpyDeviceToHost));

   double max_err = fmax(h_err_direct, h_err_staged);
   double global_err = 0.0;
   MPI_Reduce(&max_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
   if (rank == 0)
   {
      const double gib = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
      printf("bench,bytes=%zu,direct_ms=%.4f,direct_gbps=%.3f,staged_ms=%.4f,staged_gbps=%.3f,max_err=%.3e\n",
             bytes, dt_direct * 1e3, gib / dt_direct, dt_staged * 1e3, gib / dt_staged, global_err);
   }

   CUDA_CHECK(cudaFree(d_send));
   CUDA_CHECK(cudaFree(d_recv));
   CUDA_CHECK(cudaFree(d_err));
   MPI_Finalize();
   return (global_err == 0.0) ? 0 : 2;
}
