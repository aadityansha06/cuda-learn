#include <stdio.h>
#include <cuda_runtime.h>

#define n 10
__global__ void even(int *a){

   int id = threadIdx.x + blockIdx.x * blockDim.x;
    printf("\n %d",a[id]);  

 /*   if(a[threadIdx.x]%2==0){
        printf("\n%d",a[threadIdx.x]);
    }*/

}

int main(){

int arr[n] ={1,2,3,4,5,6,7,8,9,10};
int *dr; // device memory-allocated address 
/* for (int i =0;i<n;i++){
     arr[i]=i; // filling array with input 0,1,2,3....50
 }*/

 cudaMalloc((void**)&dr,n * sizeof(int)); 
 /* store the allocated address on v-ram in daddr variable*/
 
cudaMemcpy(dr,arr, n * sizeof(int),cudaMemcpyHostToDevice);
 even<<<1,n>>>(dr);

// copying the value from system's RAM to GpU's RAM 
cudaDeviceSynchronize(); 

  cudaFree(dr); 

    return 0;
}
