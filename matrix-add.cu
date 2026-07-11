//%%writefile matrix_add.cu


// Tensor T-4 collab 


#include <stdio.h>
#include <cuda_runtime.h>
#include <iostream>


__global__ void add(float *a, float *b, float *c, int N){
int tx= blockIdx.x * blockDim.x + threadIdx.x;
int ty= blockIdx.y * blockDim.y + threadIdx.y;


if(tx<N && ty<N){
   c[ty*N+tx] =   a[ty*N+tx]  + b[ty*N+tx];


}


}

int main(){

   int N=1024;
size_t size = N *N*sizeof(float);

  float *h_a = new float[N*N];
  float *h_b = new float[N*N];
    float *h_c = new float[N*N];

for(int i=0;i<N;i++){
  for(int j=0;j<N;j++){
       h_a[i*1024+j] = j;
      h_b[i*1024+j] = 2*j;
  }
}
float *d_a,*d_b,*d_c;

cudaMalloc(&d_a,size);
cudaMalloc(&d_b,size);
cudaMalloc(&d_c,size);


cudaMemcpy(d_a,h_a,size,cudaMemcpyHostToDevice);
cudaMemcpy(d_b, h_b,size, cudaMemcpyHostToDevice);
cudaMemcpy(d_c, h_c,size, cudaMemcpyHostToDevice);

dim3 dimGrid(32,32);
dim3 dimBlock(32,32);

// warmup-run
add<<<dimGrid, dimBlock>>>(d_a, d_b, d_c, N);
cudaDeviceSynchronize();


cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
add<<<dimGrid, dimBlock>>>(d_a, d_b, d_c, N);
cudaDeviceSynchronize();

cudaEventRecord(stop);
cudaEventSynchronize(stop); // CPU just wait until the GPU has actually reached and recorded the stop event

float ms = 0;
cudaEventElapsedTime(&ms, start, stop);
printf("Kernel time: %f ms\n", ms);
cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

for(int i=0;i<1;i++){
  for(int j=0;j<N/64;j++){
printf("\n %d value: %f",j,h_c[i*N+j]);
  }}
cudaFree(d_a);
cudaFree(d_b);
cudaFree(d_c);

delete []h_a;
delete []h_b;
delete []h_c;

  return 0;
}
