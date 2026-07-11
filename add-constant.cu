#include<stdio.h>
#include<cuda_runtime.h>


__global__ void add(){
 int result = threadIdx.x + blockDim.x * blockIdx.x + 1; 
    // blockDim is no. of thread per block in this case 32-thread per block 
    printf("\n%d",result);

}


int main(){
   
    add<<<2,32>>>();
 
 cudaDeviceSynchronize();


    return 0;
}

