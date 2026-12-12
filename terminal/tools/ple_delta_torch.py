"""Train sparse PLE row corrections against a frozen differentiable model.

This module deliberately does not load arbitrary model code or claim that the
full Qwen4 trunk fits a particular GPU. It operates on an already loaded model.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from ple_delta import DIM, MAX_ROWS, row_ids, decode, write_delta, read_delta, sha256


class SparsePLE(nn.Module):
    def __init__(self, identity, table_path, selected, device='cpu', dtype=torch.float32, parent=None):
        super().__init__()
        selected=np.unique(np.asarray(selected,dtype=np.int64))
        if not 0<len(selected)<=MAX_ROWS or selected[0]<0 or selected[-1]>=identity['rows']:
            raise ValueError('Invalid sparse training row set')
        self.identity=identity
        self.table_path=table_path
        if sha256(table_path)!=identity['table_sha256']:
            raise ValueError('Wrong PLE table')
        self.register_buffer('row_index',torch.as_tensor(selected,device=device))
        self.register_buffer('weight',torch.empty(0,device=device,dtype=dtype)) # placement contract
        self.register_buffer('row_norm',torch.tensor(np.linalg.norm(self.read(selected),axis=1),device=device,dtype=torch.float32))
        self.delta=nn.Parameter(torch.zeros((len(selected),DIM),device=device,dtype=torch.float32))
        if parent:
            ids,d,_=read_delta(parent,identity)
            slots=np.searchsorted(selected,ids)
            if np.any(slots>=len(selected)) or np.any(selected[slots]!=ids):
                raise ValueError('Parent rows must be included in this round')
            with torch.no_grad(): self.delta[torch.as_tensor(slots,device=device)]=torch.as_tensor(d,device=device)

    def read(self, ids):
        unique,inverse=np.unique(np.asarray(ids,dtype=np.int64).ravel(),return_inverse=True)
        if np.any(unique<0) or np.any(unique>=self.identity['rows']): raise ValueError('PLE row out of range')
        result=np.empty((len(unique),DIM),np.float32)
        with open(self.table_path,'rb') as f:
            for k,i in enumerate(unique):
                f.seek(self.identity['offset']+int(i)*self.identity['row_bytes'])
                result[k]=decode(f.read(self.identity['row_bytes']),self.identity['format'])
        if not np.isfinite(result).all(): raise ValueError('Invalid base row')
        return result[inverse]

    def forward(self, ids):
        ids=ids.to(self.row_index.device,dtype=torch.long)
        flat=ids.reshape(-1)
        base=torch.as_tensor(self.read(flat.detach().cpu().numpy()),device=ids.device,dtype=torch.float32)
        slot=torch.searchsorted(self.row_index,flat).clamp(max=len(self.row_index)-1)
        match=self.row_index[slot]==flat
        out=base+torch.where(match[:,None],self.delta[slot],0)
        return out.reshape(*ids.shape,DIM).to(self.weight.dtype)

    @torch.no_grad()
    def clamp(self,max_relative=0.25):
        if not 0<max_relative<=1: raise ValueError('Invalid norm bound')
        norm=self.delta.norm(dim=1).clamp_min(1e-12)
        scale=(max_relative*self.row_norm.clamp_min(1e-6)/norm).clamp(max=1)
        self.delta.mul_(scale[:,None])

    def export(self,path,provenance):
        return write_delta(path,self.identity,self.row_index.cpu().numpy(),self.delta.detach().cpu().numpy(),provenance)


def install_qwen4(model, identity, table_path, training_tokens, parent=None):
    """Bind the actual HF n-gram lookup, not a guessed embedding layer."""
    matches=[m for m in model.modules() if type(m).__name__ in ('Qwen4MoeTextNGramEmbedding','Qwen4ExpTextNGramEmbedding')]
    if len(matches)!=1: raise ValueError('Expected exactly one supported Qwen4 PLE module')
    m=matches[0]; old=m.ngram_embedding
    if (old.num_embeddings!=identity['rows'] or old.embedding_dim!=DIM or m.ngram_size!=3
            or m.heads_per_ngram!=8 or m.eos_token_id!=identity['hash_eos']
            or m.unigram_vocab_size!=identity['token_count']):
        raise ValueError('Qwen4 embedding geometry/EOS does not match the Strata artifact')
    for name,key in [('layer_multipliers','mult'),('ngram_heads_vocab_sizes','vocab'),('ngram_heads_offsets','head_offsets')]:
        if getattr(m,name).detach().cpu().tolist()!=identity[key]: raise ValueError('PLE hash constants differ')
    selected=np.unique(np.concatenate([row_ids(t,identity).ravel() for t in training_tokens]))
    if parent: selected=np.union1d(selected,read_delta(parent,identity)[0])
    if old.weight.device.type=='meta': raise ValueError('Use a materialized compatible model; offloaded meta embedding not supported yet')
    # Verify actual model-emitted row indices against the engine hash on every training sequence.
    seen=[]
    def capture(_module,args): seen.append(args[0].detach().cpu().numpy())
    handle=old.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            for t in training_tokens:
                seen.clear()
                m(torch.tensor([t],device=m.layer_multipliers.device),cache=None)
                if len(seen)!=1 or not np.array_equal(seen[0].reshape(-1,16),row_ids(t,identity)):
                    raise ValueError('HF and Strata row-index parity failed')
    finally: handle.remove()
    model.requires_grad_(False)
    layer=SparsePLE(identity,table_path,selected,old.weight.device,old.weight.dtype,parent)
    m.ngram_embedding=layer
    return layer


def fit(model, layer, train, validation, steps=100, lr=0.01, max_relative=0.25):
    """Assistant-masked causal LM loss; no full table optimizer or gradient."""
    if not train or not validation or not 1<=steps<=10000 or not 0<lr<=0.1:
        raise ValueError('Invalid training/validation configuration')
    if {tuple(x) for x,_ in train}&{tuple(x) for x,_ in validation}:
        raise ValueError('Exact training/validation token overlap')
    if any(len(x)!=len(y) or len(x)<2 or not any(v!=-100 for v in y[1:]) for x,y in train+validation):
        raise ValueError('Invalid assistant-masked sequence')
    trainable=[p for p in model.parameters() if p.requires_grad]
    if len(trainable)!=1 or trainable[0] is not layer.delta:
        raise ValueError('Only sparse PLE delta may be trainable')
    device=model.get_input_embeddings().weight.device
    opt=torch.optim.AdamW([layer.delta],lr=lr,weight_decay=0.0)
    def loss(row):
        x,y=row
        return model(input_ids=torch.tensor([x],device=device),labels=torch.tensor([y],device=device),use_cache=False).loss
    def evaluate():
        model.eval()
        with torch.no_grad(): vals=[float(loss(r)) for r in validation]
        if not np.isfinite(vals).all(): raise ValueError('Nonfinite validation loss')
        return sum(vals)/len(vals)
    before=evaluate(); model.train(); losses=[]
    for step in range(steps):
        opt.zero_grad(); value=loss(train[step%len(train)])
        if not torch.isfinite(value): raise ValueError('Nonfinite training loss')
        value.backward()
        if layer.delta.grad is None or not torch.isfinite(layer.delta.grad).all(): raise ValueError('Missing/nonfinite PLE gradient')
        torch.nn.utils.clip_grad_norm_([layer.delta],1.0); opt.step(); layer.clamp(max_relative)
        losses.append(float(value.detach()))
    after=evaluate()
    return {'validation_before':before,'validation_after':after,'steps':steps,'rows':len(layer.row_index),'losses':losses,'status':'CANDIDATE_NOT_EVALUATED'}
