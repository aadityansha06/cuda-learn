//%%writefile vec_add.cu

#include <cuda_runtime.h>
#include <iostream>
#include <stdio.h>

__global__ void vectoradd(float *a, float *b, float *c, int N) {
  int threadId = blockIdx.x * blockDim.x + threadIdx.x;

  if (threadId < N) {
    c[threadId] = a[threadId] + b[threadId];
    printf("Block %d Thread %d Global %d -> %f + %f = %f\n", blockIdx.x,
           threadIdx.x, threadId, a[threadId], b[threadId], c[threadId]);
  }
}

int main() {

  int N = 1024;
  size_t size = N * sizeof(float);

  float *h_a = new float[N];
  float *h_b = new float[N];
  float *h_c = new float[N];
  for (int i = 0; i < 1024; i++) {
    h_a[i] = i;
    h_b[i] = 2 * i;
  }

  float *d_a, *d_b, *d_c;

  cudaMalloc(&d_a, size);
  cudaMalloc(&d_b, size);
  cudaMalloc(&d_c, size);

  cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_c, h_c, size, cudaMemcpyHostToDevice);

  int threadperblock = 256;
  dim3 dimBLock(threadperblock); // thread per Block
  int blockpergird = (N + dimBLock.x - 1) / threadperblock;
  dim3 dimGrid(blockpergird);

  vectoradd<<<dimGrid, dimBLock>>>(d_a, d_b, d_c, N);
  cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  delete[] h_a;
  delete[] h_b;
  delete[] h_c;

  return 0;
}
