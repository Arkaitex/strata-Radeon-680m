"""Strict GGUF LoRA -> HF-layout PEFT converter for Strata q4_lite (not a general converter)."""
import argparse
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

MAX_FILE = 512 << 20
BASE = "Qwen/Qwen4-35B-A3B"
# input, output, HF module, layer kind
TARGETS = {
    "attn_q": (2048,8192,"self_attn.q_proj","qsa"),
    "attn_k": (2048,512,"self_attn.k_proj","qsa"),
    "attn_v": (2048,512,"self_attn.v_proj","qsa"),
    "attn_output": (4096,2048,"self_attn.o_proj","qsa"),
    "attn_qkv": (2048,8192,"linear_attn.in_proj_qkv","gdn"),
    "attn_gate": (2048,4096,"linear_attn.in_proj_z","gdn"),
    "ssm_alpha": (2048,32,"linear_attn.in_proj_a","gdn"),
    "ssm_beta": (2048,32,"linear_attn.in_proj_b","gdn"),
    "ssm_out": (4096,2048,"linear_attn.out_proj","gdn"),
    "ffn_gate_inp": (2048,256,"mlp.gate","any"),
    "ffn_gate_shexp": (2048,512,"mlp.shared_expert.gate_proj","any"),
    "ffn_up_shexp": (2048,512,"mlp.shared_expert.up_proj","any"),
    "ffn_down_shexp": (512,2048,"mlp.shared_expert.down_proj","any"),
}

def read_adapter(path):
    """Read only v3 little-endian, rank-2, unquantized adapter tensors, with bounded sizes."""
    if not 24 <= path.stat().st_size <= MAX_FILE:
        raise ValueError("adapter file outside size limit")
    with path.open("rb") as f:
        size = path.stat().st_size
        def take(n):
            if n < 0 or n > size-f.tell():
                raise ValueError("truncated GGUF")
            return f.read(n)
        def unpack(fmt):
            return struct.unpack("<"+fmt, take(struct.calcsize("<"+fmt)))[0]
        def string():
            n=unpack("Q")
            if n>1<<20: raise ValueError("oversized GGUF string")
            return take(n).decode("utf-8")
        def value(kind):
            formats={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
            if kind==8: return string()
            if kind==9:
                sub,n=unpack("I"),unpack("Q")
                if sub==9 or n>100000: raise ValueError("unsupported GGUF metadata array")
                for _ in range(n): value(sub)
                return None
            if kind not in formats: raise ValueError("unknown GGUF metadata type")
            return unpack(formats[kind])
        if take(4)!=b"GGUF" or unpack("I")!=3:
            raise ValueError("requires little-endian GGUF v3")
        nt,nm=unpack("Q"),unpack("Q")
        if not 1<=nt<=1040 or nm>4096: raise ValueError("invalid GGUF counts")
        meta={}
        for _ in range(nm):
            key=string()
            if key in meta: raise ValueError("duplicate GGUF metadata")
            meta[key]=value(unpack("I"))
        if (meta.get("general.type"),meta.get("adapter.type"),meta.get("general.architecture"))!=("adapter","lora","qwen4exp"):
            raise ValueError("not a qwen4exp LoRA adapter")
        alpha=meta.get("adapter.lora.alpha")
        if type(alpha) not in (float,int) or not math.isfinite(alpha) or alpha<0:
            raise ValueError("invalid or missing GGUF alpha")
        align=meta.get("general.alignment",32)
        if type(align)!=int or align<1 or align>4096 or align&(align-1): raise ValueError("invalid GGUF alignment")
        infos={}
        for _ in range(nt):
            name=string()
            if name in infos or unpack("I")!=2: raise ValueError("duplicate or non-matrix tensor")
            d0,d1=unpack("Q"),unpack("Q")
            dtype,off=unpack("I"),unpack("Q")
            if not 1<=d0<=8192 or not 1<=d1<=8192 or dtype not in (0,1,30):
                raise ValueError("unsupported shape or quantized tensor: "+name)
            nbytes=d0*d1*(4 if dtype==0 else 2)
            infos[name]=(d0,d1,dtype,off,nbytes)
        data=(f.tell()+align-1)&~(align-1)
        intervals=[]
        for name,(_,_,_,off,nbytes) in infos.items():
            if off%align or data+off+nbytes>size: raise ValueError("invalid tensor offset: "+name)
            intervals.append((off,off+nbytes))
        intervals.sort()
        if any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])): raise ValueError("overlapping tensor ranges")
        tensors={}
        for name,(d0,d1,dtype,off,nbytes) in infos.items():
            f.seek(data+off)
            raw=take(nbytes)
            arr=np.frombuffer(raw,dtype={0:"<f4",1:"<f2",30:"<u2"}[dtype])
            if dtype==30: arr=(arr.astype(np.uint32)<<16).view(np.float32)
            tensors[name]=arr.astype(np.float32).reshape(d1,d0)
        return tensors,float(alpha)

def hf_index(head_dim):
    return np.array([((h%2)*16+h//2)*head_dim+d for h in range(32) for d in range(head_dim)])

def convert_tensors(tensors,alpha):
    if not math.isfinite(alpha) or alpha<0: raise ValueError("invalid alpha")
    result={}; ranks={}; modules=set(); used=set()
    for name,a in tensors.items():
        if not name.endswith(".lora_a"): continue
        m=re.fullmatch(r"blk\.(\d+)\.([a-z0-9_]+)\.weight\.lora_a",name)
        if not m or m[2] not in TARGETS: raise ValueError("unsupported projection: "+name)
        layer,target=int(m[1]),m[2]
        ni,no,module,kind=TARGETS[target]
        if not 0<=layer<40 or (kind!="any" and (layer%4==3)!=(kind=="qsa")):
            raise ValueError("invalid projection layer: "+name)
        bn=name[:-1]+"b"; b=tensors.get(bn)
        rank=a.shape[0]
        if b is None or a.ndim!=2 or b.ndim!=2 or not 1<=rank<=256 or a.shape!=(rank,ni) or b.shape!=(no,rank):
            raise ValueError("incompatible LoRA pair: "+name)
        # GGUF stores GDN V-heads in tiled order; return to HF grouped order.
        if target=="attn_qkv": b=np.concatenate((b[:4096],b[4096:][hf_index(128)]),axis=0)
        elif target=="attn_gate": b=b[hf_index(128)]
        elif target in ("ssm_alpha","ssm_beta"): b=b[hf_index(1)]
        elif target=="ssm_out": a=a[:,hf_index(128)]
        b=b*(alpha/rank if alpha else 1.0)
        if not np.isfinite(a).all() or not np.isfinite(b).all() or np.max(np.abs(a))>65504 or np.max(np.abs(b))>65504:
            raise ValueError("nonfinite or FP16-overflowing values")
        stem=f"base_model.model.model.layers.{layer}.{module}"
        if stem+".lora_A.weight" in result: raise ValueError("duplicate target")
        result[stem+".lora_A.weight"]=np.ascontiguousarray(a,dtype=np.float32)
        result[stem+".lora_B.weight"]=np.ascontiguousarray(b,dtype=np.float32)
        ranks[f"layers.{layer}.{module}"]=rank; modules.add(module); used.update((name,bn))
    if not result or used!=set(tensors): raise ValueError("orphaned or unsupported GGUF tensors")
    default=max(ranks.values())
    config={"base_model_name_or_path":BASE,"peft_type":"LORA","task_type":"CAUSAL_LM","r":default,"lora_alpha":default,
            "rank_pattern":ranks,"alpha_pattern":ranks,"target_modules":sorted(modules),"bias":"none","use_dora":False,
            "use_rslora":False,"fan_in_fan_out":False,"lora_dropout":0.0,"inference_mode":True}
    return result,config

def convert(src,dst):
    tensors,alpha=read_adapter(src)
    weights,config=convert_tensors(tensors,alpha)
    dst.mkdir(parents=True,exist_ok=False)
    save_file(weights,str(dst/"adapter_model.safetensors"))
    (dst/"adapter_config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    print(f"Converted {len(weights)//2} pairs to {dst}; real-model parity still required")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("src",type=Path);p.add_argument("dst",type=Path)
    args=p.parse_args();convert(args.src,args.dst)
