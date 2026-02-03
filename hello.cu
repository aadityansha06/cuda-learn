#include <stdio.h>
#include <cuda_runtime.h>

__global__ void hello(){
    printf("\nHello world");
}

int main (){
   
hello<<<1,1>>>();

    cudaDeviceSynchronize();
    printf("\n Back to Cpu");
    return 0;
}
