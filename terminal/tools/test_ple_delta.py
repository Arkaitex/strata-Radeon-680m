import json
import struct
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
import ple_delta as p
from ple_delta_torch import SparsePLE, fit


def identity(path,fmt='BF16'):
    return {'schema':1,'trunk_sha256':'a'*64,'table_sha256':p.sha256(path),'format':fmt,
            'rows':64,'dim':128,'offset':0,'row_bytes':p.FORMATS[fmt],
            'mult':[123456789,37,83],'vocab':[4]*16,'head_offsets':list(range(0,64,4)),
            'hash_eos':248044,'token_count':248320,'tokenizer_sha256':'b'*64}


def test_hash_eos_and_zero(tmp_path):
    path=tmp_path/'table'; path.write_bytes(b'')
    i=identity(path)
    r=p.row_ids([1,2,0,248044,7,8],i)
    assert r.shape==(6,16)
    assert np.array_equal(r[4],p.row_ids([7],i)[0])
    assert np.array_equal(r[5],p.row_ids([7,8],i)[1])
    assert not np.array_equal(r[2],p.row_ids([0],i)[0])
    assert all(4*h<=r[0,h]<4*h+4 for h in range(16))
    with pytest.raises(ValueError): p.row_ids([-1],i)


@pytest.mark.parametrize('fmt',['BF16','IQ4_NL','Q8_0'])
def test_row_codec(fmt):
    x=np.linspace(-1,1,128,dtype=np.float32)
    raw=p.encode(x,fmt,b'\0'*p.FORMATS[fmt]); y=p.decode(raw,fmt)
    assert len(raw)==p.FORMATS[fmt]
    assert np.isfinite(y).all()
    assert np.linalg.norm(x-y)/np.linalg.norm(x)<0.15


def test_iq4_nibble_layout():
    block=struct.pack('<e',0.5)+bytes(range(16))
    y=p.decode(block*4,'IQ4_NL')
    assert np.array_equal(y[:16],p.CODEBOOK*0.5)
    assert np.all(y[16:32]==p.CODEBOOK[0]*0.5)


def make_table(path,fmt):
    row=p.encode(np.ones(128,np.float32),fmt,b'\0'*p.FORMATS[fmt])
    path.write_bytes(row*64); return row


@pytest.mark.parametrize('fmt',['BF16','IQ4_NL','Q8_0'])
def test_delta_persistence_and_materialize(tmp_path,monkeypatch,fmt):
    base=tmp_path/'table'; raw=make_table(base,fmt); i=identity(base,fmt)
    d=tmp_path/'delta'; out=tmp_path/'table-new'; trunk=tmp_path/'trunk'; trunk.write_bytes(b'x')
    values=np.full((2,128),0.10,dtype=np.float32)
    p.write_delta(d,i,[2,11],values,{'dataset':'example'})
    ids,v,prov=p.read_delta(d,i); assert list(ids)==[2,11] and np.array_equal(v,values)
    assert prov['dataset']=='example'
    with pytest.raises(ValueError): p.read_delta(d,dict(i,table_sha256='x'))
    with pytest.raises(FileExistsError): p.write_delta(d,i,[2,11],values)
    monkeypatch.setattr(p,'inspect',lambda *_: i)
    report=p.materialize(trunk,base,d,out); assert report['rows_changed']==2
    assert base.read_bytes()==raw*64
    b=out.read_bytes(); rb=i['row_bytes']
    for k in range(64):
        assert (b[k*rb:(k+1)*rb]!=raw)==(k in (2,11))
    with pytest.raises(ValueError): p.materialize(trunk,base,d,out)


def test_reject_oversize_and_invalid_delta(tmp_path,monkeypatch):
    base=tmp_path/'table'; make_table(base,'BF16'); i=identity(base)
    with pytest.raises(ValueError): p.write_delta(tmp_path/'bad',i,[2,2],np.zeros((2,128)))
    with pytest.raises(ValueError): p.write_delta(tmp_path/'bad',i,[2],np.full((1,128),np.nan))
    d=tmp_path/'too_big'; p.write_delta(d,i,[2],np.ones((1,128)))
    monkeypatch.setattr(p,'inspect',lambda *_:i)
    with pytest.raises(ValueError): p.materialize(tmp_path/'trunk',base,d,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_real_gradient_only_selected_rows_and_parent(tmp_path):
    base=tmp_path/'table'; make_table(base,'BF16'); i=identity(base)
    layer=SparsePLE(i,base,[1,7]); rows=torch.tensor([1,2,7,1]); before=layer(rows).detach().clone()
    opt=torch.optim.AdamW([layer.delta],lr=0.05,weight_decay=0)
    for _ in range(10):
        opt.zero_grad(); loss=((layer(rows)[[0,2,3]]-1.1)**2).mean(); loss.backward(); opt.step(); layer.clamp()
    after=layer(rows).detach(); assert torch.equal(after[1],before[1]); assert not torch.equal(after[0],before[0])
    assert ((after[[0,2,3]]-1.1)**2).mean()<((before[[0,2,3]]-1.1)**2).mean()
    d=tmp_path/'delta'; layer.export(d,{'test':True}); next_layer=SparsePLE(i,base,[1,5,7],parent=d)
    assert torch.equal(layer(rows),next_layer(rows)); assert p.sha256(base)==i['table_sha256']


class ToyLM(nn.Module):
    def __init__(self,layer):
        super().__init__(); self.layer=layer; self.input=nn.Embedding(64,128); self.input.requires_grad_(False)
        self.head=nn.Linear(128,64,bias=False); self.head.requires_grad_(False)
        torch.manual_seed(5)
        with torch.no_grad(): self.head.weight.normal_(std=.03)
    def get_input_embeddings(self): return self.input
    def forward(self,input_ids,labels,use_cache=False):
        logits=self.head(self.layer(input_ids))
        return SimpleNamespace(loss=nn.functional.cross_entropy(logits[:,:-1].reshape(-1,64),labels[:,1:].reshape(-1)))


def test_masked_lm_fit(tmp_path):
    base=tmp_path/'table'; make_table(base,'BF16'); i=identity(base)
    layer=SparsePLE(i,base,[1,2]); model=ToyLM(layer)
    original=model.head.weight.clone()
    result=fit(model,layer,[([1,2,3],[-100,5,5])],[([1,2,4],[-100,5,5])],steps=15,lr=.05)
    assert result['validation_after']<result['validation_before']; assert torch.equal(model.head.weight,original)
    assert result['status']=='CANDIDATE_NOT_EVALUATED'
