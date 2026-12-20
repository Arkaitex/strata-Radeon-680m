"""Run the production host-side parser/packing code against real adapters on CPU.

Extract exact functions, compile for native _Float16 and the documented Q4 Lite
geometry. Stop at the device allocation boundary. No simulated device success.
"""
from pathlib import Path
import subprocess
import sys
import tempfile

ENGINE=Path(__file__).resolve().parents[2]/'engine'

def build(dest):
    src=(ENGINE/'src/kernels/cuda/peft_lora.cu').read_text()
    def block(first,end):
        i=src.index(first)
        return src[i:src.index(end,i)]
    text = r'''
#define STRATA_HAVE_PEFT_LORA 1
#include "strata/kernels/peft_lora.hpp"
#include <set>
#include <cstring>
using __half=_Float16;
inline __half __float2half(float f){return static_cast<__half>(f);}
inline float __half2float(__half f){return static_cast<float>(f);}
namespace strata::core {
struct Geometry {
    int n_embd=2048, n_head=16, head_dim=256, n_head_kv=2, ssm_conv_channels=8192,
        ssm_value_dim=4096, ssm_v_heads=32, n_expert=256, n_ff_shexp=512;
};
constexpr Geometry kCompiledGeometry{};
bool is_qsa_layer(Geometry,int layer){return layer%4==3;}
}
namespace strata::kernels {
float f32_from_bf16(uint16_t bits){
    uint32_t v=static_cast<uint32_t>(bits)<<16;
    float x; std::memcpy(&x,&v,4); return x;
}
}
'''
    text+=block('#include <algorithm>','struct DevHook')
    text+=block('struct JsonVal','// ---- Optimized FP16')
    text+=block('PeftLoraRegistry g_reg;', 'DevStore g_devs')+'\n}\n'
    text+=block('const PeftLoraRegistry& peft_lora()','    DevStore& st = g_devs[cur_device()];')
    text+='\nreturn true;\n}\n'
    text+=block('bool peft_lora_parse_spec(', 'bool peft_lora_set_active(')
    text+=block('uint64_t peft_lora_cache_key(', 'void peft_lora_free()')
    text+=r'''
}
int main(int argc,char**argv){
    using namespace strata::kernels;
    std::string summary,err;
    for(int i=1;i<argc;++i){
        if(!peft_lora_load("a"+std::to_string(i),argv[i],0,40,summary,err)){
            std::fprintf(stderr,"%s\n",err.c_str()); return 2;
        }
        const auto& a=peft_lora().adapters.back();
        std::fprintf(stderr,"%s: %d projections, rank <= %d\n",a.name.c_str(),a.num_hooks,a.max_rank);
        for(const auto& h:g_host_hooks.back()){
            const int32_t desc[]={i,(int)h.layer,(int)h.target,h.rank,h.in_dim,h.out_dim};
            std::fwrite(desc,sizeof(desc),1,stdout);
            std::fwrite(h.a_f16.data(),2,h.a_f16.size(),stdout);
            std::fwrite(h.b_eff_t16.data(),2,h.b_eff_t16.size(),stdout);
        }
    }
    if(argc>=3){
        std::vector<float> s;
        std::set<uint64_t> keys;
        for(auto spec:{"none","a1","a2","a1:0.6,a2:0.6","a1","none"}){
            if(!peft_lora_parse_spec(spec,s,err))return 3;
            keys.insert(peft_lora_cache_key(s));
        }
        if(keys.size()!=4 || peft_lora_cache_key(s)!=0)return 4;
        for(auto spec:{"a1,a1","a1,","a2:nan","missing","a1:-1","a2:2"})
            if(peft_lora_parse_spec(spec,s,err))return 5;
    }
}
'''
    cpp=dest.with_suffix('.cpp')
    cpp.write_text(text)
    subprocess.run(['g++','-std=c++17','-O2','-I',str(ENGINE/'include'),str(cpp),'-o',str(dest)],check=True)

def verify(sources):
    import numpy as np
    import struct
    from gguf_to_peft import read_adapter, convert
    targets=['attn_qkv','attn_gate','ssm_alpha','ssm_beta','ssm_out','attn_q','attn_k','attn_v',
             'attn_output','ffn_gate_inp','ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp']
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'weights'
        build(exe)
        if not sources:
            subprocess.run([str(exe)],check=True)
            return
        models=[]
        for i,src in enumerate(sources):
            model=Path(tmp)/str(i)
            convert(src,model)
            models.append(model)
        packed=Path(tmp)/'host.bin'
        with packed.open('wb') as out:
            subprocess.run([str(exe),*map(str,models)],stdout=out,check=True)
        total=0
        with packed.open('rb') as f:
            for index,src in enumerate(sources,1):
                tensors,alpha=read_adapter(src)
                count=len(tensors)//2
                for _ in range(count):
                    adapter,layer,target,r,ni,no=struct.unpack('<6i',f.read(24))
                    if adapter!=index: raise ValueError('wrong adapter index')
                    prefix=f'blk.{layer}.{targets[target]}.weight.lora_'
                    a=tensors.pop(prefix+'a').astype('f2')
                    b=(tensors.pop(prefix+'b')*(alpha/r if alpha else 1)).astype('f2')
                    pa=np.fromfile(f,'<f2',count=r*ni).reshape(r,ni)
                    pb=np.fromfile(f,'<f2',count=r*no).reshape(r,no).T
                    np.testing.assert_array_equal(pa,a)
                    np.testing.assert_array_equal(pb,b)
                    total+=1
                if tensors: raise ValueError('missing projections')
            if f.read(1): raise ValueError('unexpected extra projection')
        print(f'PASS: {total} projection pairs match GGUF after host FP16 packing')

if __name__=='__main__':
    verify([Path(p) for p in sys.argv[1:]])
