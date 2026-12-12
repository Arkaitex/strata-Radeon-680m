// Optional standalone GPU smoke. Build and run with nvcc or hipcc on device.
#include "una_byte_device.cuh"
#include "una_byte_layout.hpp"
#include <cassert>
#include <iostream>
#include <vector>
#include <cstdlib>
#if defined(__HIPCC__)
#define DEV(name) hip##name
#else
#define DEV(name) cuda##name
#endif
using namespace strata::una;
void check(device::Error e){if(e!=device::success){std::cerr<<"GPU runtime error "<<int(e)<<"\n";std::exit(1);}}
template<class T> T* put(const std::vector<T>& h){T* p=nullptr;check(DEV(Malloc)((void**)&p,h.size()*sizeof(T)));check(DEV(Memcpy)(p,h.data(),h.size()*sizeof(T),DEV(MemcpyHostToDevice)));return p;}
int main(){
    ByteLayout b({97,97,98,-1},std::string(64,'a'),std::string(64,'b'));
    auto groups=put(b.groups);auto offsets=put(std::vector<int32_t>(b.offsets.begin(),b.offsets.end()));auto members=put(b.members);
    auto x=put(std::vector<float>{1.f,2.f,3.f,-2.f});auto mass=put(std::vector<float>(257));auto correction=put(std::vector<float>(256));auto invalid=put(std::vector<int>(1));
    auto memory=put(std::vector<float>{1,0,0,0});auto read=put(std::vector<float>(256));auto mr=put(std::vector<float>(4));auto gate=put(std::vector<float>(4));auto write=put(std::vector<float>(256));std::vector<float> mw(256*4);mw[97*4]=1.f;auto memwrite=put(mw);auto mix=put(std::vector<float>(5));auto mb=put(std::vector<float>{0.f});
    device::Bank bank{memory,read,mr,gate,write,memwrite,mix,mb,4,1,false,4.f};device::Scratch scratch{mass,correction,invalid};
    const std::vector<float> original{1.f,2.f,3.f,-2.f};std::vector<float> result(4);
    double a=std::exp(1.)+std::exp(2.),c=std::exp(3.),sum=a+c,delta=4.*std::tanh(.25);
    for(bool mixture:{false,true}){
        bank.mixture=mixture;check(DEV(Memcpy)(x,original.data(),4*sizeof(float),DEV(MemcpyHostToDevice)));
        check(device::patch(x,groups,4,offsets,members,bank,scratch,true,true,nullptr));check(DEV(DeviceSynchronize)());check(DEV(Memcpy)(result.data(),x,4*sizeof(float),DEV(MemcpyDeviceToHost)));
        double da,db;if(mixture){double pa=a/sum,pb=c/sum,qa=.505*pa+.495*std::exp(1.)/(std::exp(1.)+1.),qb=.505*pb+.495/(std::exp(1.)+1.);da=std::log(qa/pa);db=std::log(qb/pb);}else{double z=std::log(sum/(a*std::exp(delta)+c));da=delta+z;db=z;}
        assert(std::abs(result[0]-float(1+da))<3e-5&&std::abs(result[1]-float(2+da))<3e-5&&std::abs(result[2]-float(3+db))<3e-5&&result[3]==-2.f);
    }
    auto bad=original;bad[3]=std::numeric_limits<float>::infinity();check(DEV(Memcpy)(x,bad.data(),4*sizeof(float),DEV(MemcpyHostToDevice)));check(device::patch(x,groups,4,offsets,members,bank,scratch,true,true,nullptr));check(DEV(DeviceSynchronize)());check(DEV(Memcpy)(result.data(),x,4*sizeof(float),DEV(MemcpyDeviceToHost)));assert(result==bad);
    for(void* p:{(void*)groups,(void*)offsets,(void*)members,(void*)x,(void*)mass,(void*)correction,(void*)invalid,(void*)memory,(void*)read,(void*)mr,(void*)gate,(void*)write,(void*)memwrite,(void*)mix,(void*)mb})check(DEV(Free)(p));
    std::cout<<"UNA CUDA/HIP smoke passed\n";
}
