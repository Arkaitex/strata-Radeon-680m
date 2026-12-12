"""Fit a candidate PLE delta from a verified TaskChat dataset on a suitable host."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
from ple_delta import inspect, sha256


def load_job(root, identity):
    root=Path(root)
    job=json.loads((root/'job.json').read_text(encoding='utf-8'))
    m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    train,validation=([json.loads(line) for line in (root/(name+'.jsonl')).read_text(encoding='utf-8').splitlines() if line.strip()]
                      for name in ('train','validation'))
    h=hashlib.sha256(json.dumps([train,validation],sort_keys=True).encode()).hexdigest()
    if (not train or not validation or job.get('dataset_sha256')!=h or m.get('dataset_sha256')!=h
            or job.get('base_gguf_sha256')!=identity['trunk_sha256']
            or m.get('specialist_verified') is not True or m.get('verified_success_only') is not True
            or m.get('contains_synthetic') is not False):
        raise ValueError('Export identity, provenance or dataset checksum mismatch')
    groups={s:set() for s in ('train','validation')}
    counts={s:0 for s in groups}
    for s in m['samples']:
        groups[s['split']].add(s['group_hash']); counts[s['split']]+=1
    if groups['train']&groups['validation'] or counts!={'train':len(train),'validation':len(validation)}:
        raise ValueError('Invalid project-group splits or manifest counts')
    if {json.dumps(x['messages'][:-1],sort_keys=True) for x in train}&{json.dumps(x['messages'][:-1],sort_keys=True) for x in validation}:
        raise ValueError('Identical prompts cross training/validation')
    return train,validation,job


def tokenize(rows,tokenizer,identity,max_length):
    def ids(value):
        if hasattr(value,'keys'): value=value['input_ids']
        if not isinstance(value,list) or any(type(t) is not int or not 0<=t<identity['token_count'] for t in value):
            raise ValueError('Expected a flat token ID list from the exact tokenizer')
        return value
    result=[]
    for row in rows:
        messages=row['messages']
        if not messages or messages[-1]['role']!='assistant': raise ValueError('Missing assistant target')
        prefix=ids(tokenizer.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True))
        full=ids(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=False))
        if len(full)>max_length or len(full)<=len(prefix) or full[:len(prefix)]!=prefix:
            raise ValueError('Context too long or chat-template prefix mismatch; no truncation')
        result.append((full,[-100]*len(prefix)+full[len(prefix):]))
    return result


def verify_tokenizer(tokenizer,trunk):
    from gguf_reader import GGUFFile
    m=GGUFFile(Path(trunk)).metadata
    tokens=m['tokenizer.ggml.tokens']
    if any(not 0<=i<len(tokens) or tokens[i]!=t for t,i in tokenizer.get_vocab().items()):
        raise ValueError('HF and GGUF vocabularies differ')
    model=json.loads(tokenizer.backend_tokenizer.to_str())['model']
    def merges(v): return [x if isinstance(x,str) else ' '.join(x) for x in v]
    if 'tokenizer.ggml.merges' in m and merges(model.get('merges',[]))!=m['tokenizer.ggml.merges']:
        raise ValueError('HF and GGUF merge rules differ')
    template=m.get('tokenizer.chat_template')
    if not tokenizer.chat_template or (template and tokenizer.chat_template!=template):
        raise ValueError('Chat template mismatch')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('job-dir','trunk','table','hf-model','out'): p.add_argument('--'+name,required=True)
    p.add_argument('--parent'); p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--max-length',type=int,default=512); p.add_argument('--steps',type=int,default=100)
    p.add_argument('--lr',type=float,default=.01); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--confirm-matching-hf',action='store_true',help='Confirm local HF checkpoint is the source of the exact GGUF trunk/table')
    a=p.parse_args()
    if not a.confirm_matching_hf or not 16<=a.max_length<=4096: p.error('Confirm checkpoint pairing and valid context limit')
    if Path(a.out).exists(): p.error('Choose a new delta file')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import torch
    import psutil
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText
    from ple_delta_torch import install_qwen4, fit
    root=Path(a.hf_model).resolve(strict=True)
    files=sorted(root.glob('*.safetensors'))
    if not files: raise ValueError('Local safetensors checkpoint required')
    cfg=AutoConfig.from_pretrained(root,trust_remote_code=False,local_files_only=True)
    if cfg.model_type not in ('qwen4_moe','qwen4_moe_text','qwen4_exp','qwen4_exp_text') or getattr(cfg,'quantization_config',None):
        raise ValueError('Use a supported unquantized Qwen4 HF training checkpoint')
    # Conservative initial-load guard, not a guarantee; no full offload training yet.
    weight_bytes=sum(f.stat().st_size for f in files)
    estimate=weight_bytes+8*1024**3
    if psutil.virtual_memory().available<estimate:
        raise ValueError('Insufficient free host RAM for initial full checkpoint load; use a larger training host')
    if a.device=='cuda' and (not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<estimate):
        raise ValueError('Insufficient free CUDA memory for this single-device trainer')
    identity=inspect(a.trunk,a.table)
    train,validation,job=load_job(a.job_dir,identity)
    tokenizer=AutoTokenizer.from_pretrained(root,trust_remote_code=False,local_files_only=True)
    verify_tokenizer(tokenizer,a.trunk)
    train=tokenize(train,tokenizer,identity,a.max_length)
    validation=tokenize(validation,tokenizer,identity,a.max_length)
    # Fingerprint every local checkpoint file used by this experiment.
    artifacts={f.name:sha256(f) for f in files+[root/'config.json',root/'tokenizer.json']}
    torch.manual_seed(a.seed)
    model_class=AutoModelForImageTextToText if cfg.model_type in ('qwen4_moe','qwen4_exp') else AutoModelForCausalLM
    model=model_class.from_pretrained(root,trust_remote_code=False,local_files_only=True,
                                      torch_dtype=torch.bfloat16,use_safetensors=True).to(a.device)
    layer=install_qwen4(model,identity,a.table,[x for x,_ in train],a.parent)
    report=fit(model,layer,train,validation,steps=a.steps,lr=a.lr)
    provenance={'job':job['id'],'skill':job['skill'],'dataset_sha256':job['dataset_sha256'],
                'hf_artifacts':artifacts,'operator_confirmed_checkpoint_pair':True,'seed':a.seed,
                'parent_delta_sha256':sha256(a.parent) if a.parent else None,'training':report}
    print(json.dumps({'delta_sha256':layer.export(a.out,provenance),'report':report},indent=2))


if __name__=='__main__': main()
