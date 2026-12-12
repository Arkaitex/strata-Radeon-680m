#pragma once
// Experimental one-request CUDA/HIP device-only UNA logit patch.
// Compile with nvcc or hipcc; no host access to device pointers. No fast math.
// Device CSR layout is the exact validated ByteLayout. The caller owns all
// allocations and synchronizes the stream before releasing them. The active
// memory vector is pre-pooled on device, including sqrt count normalization.
// FP32 weights/logits; dim <= 256, rank <= 128, max_bias <= 8.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#else
#error "Compile this research header with nvcc or hipcc"
#endif
#include <cstdint>
#include <cmath>
namespace strata::una::device {
#if defined(__HIPCC__)
using Stream=hipStream_t;using Error=hipError_t;
inline Error last(){return hipGetLastError();}
inline Error reset(int* p,Stream s){return hipMemsetAsync(p,0,sizeof(int),s);}
constexpr Error success=hipSuccess;
constexpr Error bad=hipErrorInvalidValue;
#else
using Stream=cudaStream_t;using Error=cudaError_t;
inline Error last(){return cudaGetLastError();}
inline Error reset(int* p,Stream s){return cudaMemsetAsync(p,0,sizeof(int),s);}
constexpr Error success=cudaSuccess;
constexpr Error bad=cudaErrorInvalidValue;
#endif
struct Bank {
    const float* memory;       // [dim] already normalized by count, device
    const float* read;         // [rank,256]
    const float* mem_read;     // [rank,dim]
    const float* gate;         // [rank,dim]
    const float* write;        // [256,rank]
    const float* mem_write;    // [256,dim]
    const float* mix;          // [dim+rank], mixture only
    const float* mix_bias;     // [1], mixture only
    int dim,rank;bool mixture;float max_bias;
};
struct Scratch {
    float* mass;               // [257] incl special group
    float* correction;         // [256]
    int* invalid;              // [1], nonzero => unmodified logits
};
// Each CTA processes one group; reductions remain stable for large logits.
static __global__ void reduce(const float* x,const int32_t* offsets,const int32_t* members,int n,float* mass,int* invalid) {
    int g=blockIdx.x,t=threadIdx.x;__shared__ float data[256];float top=-INFINITY;
    int begin=offsets[g],end=offsets[g+1];
    if(begin<0||end<begin||end>n){if(t==0){atomicExch(invalid,1);mass[g]=-INFINITY;}return;}
    for(int j=begin+t;j<end;j+=256){int id=members[j];if(id<0||id>=n){atomicExch(invalid,1);continue;}float v=x[id];if(isnan(v)||v==INFINITY){atomicExch(invalid,1);continue;}top=fmaxf(top,v);}
    data[t]=top;__syncthreads();for(int k=128;k;k>>=1){if(t<k)data[t]=fmaxf(data[t],data[t+k]);__syncthreads();}
    top=data[0];__syncthreads();float sum=0.f;
    if(isfinite(top))for(int j=begin+t;j<end;j+=256){int id=members[j];if(id>=0&&id<n&&isfinite(x[id]))sum+=expf(x[id]-top);}
    data[t]=sum;__syncthreads();for(int k=128;k;k>>=1){if(t<k)data[t]+=data[t+k];__syncthreads();}
    if(t==0)mass[g]=data[0]>0.f?top+logf(data[0]):-INFINITY;
}
// Tiny neural correction is computed on GPU, not copied back to the CPU.
// One block, 256 lanes. This is a straightforward reference kernel for
// validation before tuning occupancy or reductions on actual GPUs.
static __global__ void predict(Bank b,const float* mass,float* correction,int* invalid) {
    int t=threadIdx.x;__shared__ float p[256],h[128],v[256],tmp[256],mix_value;
    if(*invalid){correction[t]=0.f;return;}
    // One serial 256-element reduction is intentionally simple; later tune.
    if(t==0){float top=-INFINITY;for(int i=0;i<256;++i)top=fmaxf(top,mass[i]);
        float sum=0.f;if(isfinite(top))for(int i=0;i<256;++i)if(isfinite(mass[i]))sum+=expf(mass[i]-top);
        tmp[0]=sum>0.f?top+logf(sum):-INFINITY;
    }__syncthreads();float norm=tmp[0];__syncthreads();
    if(!isfinite(norm)){correction[t]=0.f;return;}
    p[t]=isfinite(mass[t])?expf(mass[t]-norm):0.f;
    if(t<b.dim)v[t]=b.memory[t];__syncthreads();
    if(t<b.rank){float z=0.f,u=0.f,g=0.f;
        for(int j=0;j<256;++j)z+=b.read[t*256+j]*p[j];
        for(int j=0;j<b.dim;++j){u+=b.mem_read[t*b.dim+j]*v[j];g+=b.gate[t*b.dim+j]*v[j];}
        h[t]=tanhf(z+u+z*g);
    }__syncthreads();
    float score=0.f;for(int j=0;j<b.rank;++j)score+=b.write[t*b.rank+j]*h[j];
    for(int j=0;j<b.dim;++j)score+=b.mem_write[t*b.dim+j]*v[j];
    if(b.mixture){
        tmp[t]=isfinite(mass[t])?score:-INFINITY;__syncthreads();
        if(t==0){float top=-INFINITY,sum=0.f,z=*b.mix_bias;
            for(int i=0;i<256;++i)top=fmaxf(top,tmp[i]);
            for(int i=0;i<256;++i)if(isfinite(tmp[i]))sum+=expf(tmp[i]-top);
            for(int i=0;i<b.dim;++i)z+=b.mix[i]*v[i];
            for(int i=0;i<b.rank;++i)z+=b.mix[b.dim+i]*h[i];
            // Match V12's .99 sigmoid gate. Clamp only to FP32 representability.
            mix_value=.99f/(1.f+expf(-z));tmp[0]=top+logf(sum);
        }__syncthreads();float logq=score-tmp[0],logp=mass[t]-norm;float m=mix_value;
        // Stable logaddexp, avoid underflow of the original byte probability.
        if(isfinite(mass[t])){float a=logp+log1pf(-m),bb=logq+logf(m),top=fmaxf(a,bb);correction[t]=top+logf(expf(a-top)+expf(bb-top))-logp;}else correction[t]=0.f;
    }else{
        float delta=b.max_bias*tanhf(score/b.max_bias);tmp[t]=mass[t]+delta;__syncthreads();
        if(t==0){float top=-INFINITY,sum=0.f;for(int i=0;i<256;++i)top=fmaxf(top,tmp[i]);for(int i=0;i<256;++i)if(isfinite(tmp[i]))sum+=expf(tmp[i]-top);tmp[0]=top+logf(sum);}
        __syncthreads();correction[t]=delta+norm-tmp[0];
    }
    if(!isfinite(correction[t]))atomicExch(invalid,1);
}
static __global__ void apply(float* owned,const int16_t* groups,int n,const float* correction,const int* invalid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||*invalid)return;
    int g=groups[i];if(g>=0&&g<256&&isfinite(owned[i]))owned[i]+=correction[g];
}
// The device pointers and exact CSR contents are validated/attested at install
// time; this function only checks host metadata. All-inactive bypass launches
// no kernels. No implicit fallback to CPU or speculative decode.
inline Error patch(float* owned,const int16_t* groups,int n,const int32_t* offsets,const int32_t* members,
                   Bank b,Scratch tmp,bool authorized,bool has_matching_memory,Stream stream) {
    if(!authorized||!has_matching_memory)return success;
    if(!owned||!groups||!offsets||!members||n<1||n>1000000||!tmp.mass||!tmp.correction||!tmp.invalid||
       !b.memory||!b.read||!b.mem_read||!b.gate||!b.write||!b.mem_write||b.dim<4||b.dim>256||b.rank<1||b.rank>128||
       !std::isfinite(b.max_bias)||b.max_bias<=0.f||b.max_bias>8.f||(b.mixture&&(!b.mix||!b.mix_bias)))return bad;
    auto err=reset(tmp.invalid,stream);if(err!=success)return err;
    reduce<<<257,256,0,stream>>>(owned,offsets,members,n,tmp.mass,tmp.invalid);err=last();if(err!=success)return err;
    predict<<<1,256,0,stream>>>(b,tmp.mass,tmp.correction,tmp.invalid);err=last();if(err!=success)return err;
    apply<<<(n+255)/256,256,0,stream>>>(owned,groups,n,tmp.correction,tmp.invalid);return last();
}
} // namespace strata::una::device
