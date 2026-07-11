#include <stdio.h>
#include <cuda_runtime.h>


__global__ void display(){
    int th=threadIdx.x;
    printf("\n%d\n",th*th);
}


int main(){

 display<<<1,1000000>>>();
 printf("\nBack to CPU ");

// display<<<1,1>>>();
// display<<<1,1>>>();

 cudaDeviceSynchronize();
 return 0;
}

