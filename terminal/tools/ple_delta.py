"""Arkaitex sparse Qwen4 PLE updates; never modify the original GGUF."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

MAGIC = b'AKPLE001'
MAX_ROWS = 262144
DIM = 128
EOS = 248044  # Strata's current q4_lite ngram_rows contract, not chat EOS.
TENSOR = 'per_layer_token_embd.weight'
CODEBOOK = np.array([-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113], dtype=np.float32)
FORMATS = {'IQ4_NL': DIM//32*18, 'Q8_0': DIM//32*34, 'BF16': DIM*2}
MASK = (1 << 64)-1


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def inspect(trunk, table):
    """Use the fork's header parser; all geometry comes from the real files."""
    from gguf_reader import GGUFFile
    trunk, table = Path(trunk).resolve(), Path(table).resolve()
    a, b = GGUFFile(trunk), GGUFFile(table)
    if a.metadata.get('general.architecture') != 'qwen4exp':
        raise ValueError('Expected a qwen4exp trunk GGUF')
    def meta(key):
        k = 'qwen4exp.' + key
        x, y = a.metadata.get(k), b.metadata.get(k)
        if x is not None and y is not None and x != y:
            raise ValueError('Trunk/table metadata differs: '+k)
        return x if x is not None else y
    if (meta('embedding_length') != 2048 or meta('embedding_length_per_layer_input') != DIM
            or meta('ple.ngram_size') != 3 or meta('ple.heads_per_ngram') != 8):
        raise ValueError('Only the Qwen4 35B q4_lite geometry is supported')
    matches = [t for t in b.tensors if t.name == TENSOR]
    if len(matches) != 1 or len(b.tensors) != 1:
        raise ValueError('Use a standalone single-tensor PLE GGUF (not a mixed shard)')
    t = matches[0]
    if len(t.shape) != 2 or t.shape[0] != DIM or t.type_name not in FORMATS:
        raise ValueError('Expected 128-wide IQ4_NL, Q8_0 or BF16 PLE rows')
    n = t.shape[1]
    rb = FORMATS[t.type_name]
    offset = b.data_start+t.offset
    if not 0 < n < 2**32 or t.offset != 0 or offset+n*rb != table.stat().st_size:
        raise ValueError('PLE table size/offset mismatch')
    m, v, o = [meta('ple.'+k) for k in ('layer_multipliers','head_vocab_sizes','head_offsets')]
    if any(not isinstance(x,list) for x in (m,v,o)) or [len(x) for x in (m,v,o)] != [3,16,16]:
        raise ValueError('Missing exact hash metadata')
    if any(type(x) is not int or not 0 <= x <= MASK for x in m+v+o):
        raise ValueError('Invalid hash constants')
    if any(not v[h] or o[h]+v[h]>n or (h and o[h]<o[h-1]+v[h-1]) for h in range(16)):
        raise ValueError('Invalid or overlapping PLE head ranges')
    # The Strata hash currently uses a compile-time EOS. Refuse divergence.
    if meta('ple.eos_token_id') not in (None, EOS):
        raise ValueError('PLE EOS differs from this Strata hash contract; verify runtime parity first')
    tokens = a.metadata.get('tokenizer.ggml.tokens')
    if not isinstance(tokens, list) or not tokens or EOS >= len(tokens):
        raise ValueError('Exact tokenizer vocabulary required in trunk GGUF')
    return {'schema':1,'trunk_sha256':sha256(trunk),'table_sha256':sha256(table),
            'format':t.type_name,'rows':n,'dim':DIM,'offset':offset,'row_bytes':rb,
            'mult':m,'vocab':v,'head_offsets':o,'hash_eos':EOS,'token_count':len(tokens),
            'tokenizer_sha256':hashlib.sha256(canonical({k:x for k,x in a.metadata.items() if k.startswith('tokenizer.')})).hexdigest()}


def row_ids(tokens, identity):
    """Match Strata ngram_rows: uint64 wrap, XOR, true modulo, EOS cut."""
    if not isinstance(tokens,list) or any(type(t) is not int or not 0<=t<identity['token_count'] for t in tokens):
        raise ValueError('Invalid tokenizer IDs')
    out = []
    eos = identity['hash_eos']
    for i,t in enumerate(tokens):
        prev = tokens[i-1] if i else eos
        older = tokens[i-2] if i>1 and prev!=eos else eos
        mixed = ((t*identity['mult'][0]) & MASK)^((prev*identity['mult'][1]) & MASK)
        out.extend(mixed%identity['vocab'][h]+identity['head_offsets'][h] for h in range(8))
        mixed ^= (older*identity['mult'][2]) & MASK
        out.extend(mixed%identity['vocab'][h]+identity['head_offsets'][h] for h in range(8,16))
    return np.asarray(out,dtype=np.uint32).reshape(-1,16)


def _arrays(identity, ids, delta):
    ids, delta = np.asarray(ids), np.asarray(delta,dtype=np.float32)
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not 0<len(ids)<=MAX_ROWS:
        raise ValueError('Invalid or too many sparse row IDs')
    if np.any(ids<0) or np.any(ids>=identity['rows']) or np.any(ids[1:]<=ids[:-1]):
        raise ValueError('Row IDs must be sorted, unique and in range')
    if delta.shape!=(len(ids),identity['dim']) or not np.isfinite(delta).all():
        raise ValueError('Invalid sparse delta vectors')
    return ids.astype('<u4'), delta.astype('<f4')


def _publish(temp, out):
    # Hard link publishes a completed file atomically and never replaces an existing revision.
    os.link(temp, out)


def write_delta(path, identity, ids, delta, provenance=None):
    ids, delta = _arrays(identity, ids, delta)
    header = canonical({'identity':identity,'count':len(ids),'provenance':provenance or {}})
    if len(header)>1<<20:
        raise ValueError('Delta metadata too large')
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.ple-delta-')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(MAGIC+struct.pack('<I',len(header))+header)
            f.write(ids.tobytes()); f.write(delta.tobytes()); f.flush(); os.fsync(f.fileno())
        _publish(tmp,path)
    finally:
        os.unlink(tmp)
    return sha256(path)


def read_delta(path, identity):
    path=Path(path)
    with path.open('rb') as f:
        pre=f.read(12)
        if len(pre)!=12 or pre[:8]!=MAGIC:
            raise ValueError('Invalid PLE delta magic')
        size=struct.unpack('<I',pre[8:])[0]
        if not 0<size<=1<<20:
            raise ValueError('Invalid delta header size')
        h=json.loads(f.read(size))
        if h.get('identity')!=identity:
            raise ValueError('Delta base/table/hash/tokenizer identity mismatch')
        n=h.get('count')
        if type(n) is not int or not 0<n<=MAX_ROWS or path.stat().st_size!=12+size+n*(4+4*identity['dim']):
            raise ValueError('Invalid delta file size')
        ids=np.fromfile(f,dtype='<u4',count=n)
        delta=np.fromfile(f,dtype='<f4',count=n*identity['dim']).reshape(n,identity['dim'])
    ids,delta=_arrays(identity,ids,delta)
    return ids,delta,h.get('provenance',{})


def decode(raw, fmt):
    if len(raw)!=FORMATS[fmt]:
        raise ValueError('Short PLE row')
    if fmt=='BF16':
        return (np.frombuffer(raw,dtype='<u2').astype('<u4')<<16).view('<f4')
    width=18 if fmt=='IQ4_NL' else 34
    vals=[]
    for k in range(0,len(raw),width):
        scale=struct.unpack('<e',raw[k:k+2])[0]
        if fmt=='IQ4_NL':
            b=np.frombuffer(raw[k+2:k+18],dtype=np.uint8)
            vals.append(CODEBOOK[np.r_[b&15,b>>4]]*scale)
        else:
            vals.append(np.frombuffer(raw[k+2:k+34],dtype=np.int8).astype(np.float32)*scale)
    return np.concatenate(vals)


def encode(values, fmt, original):
    values=np.asarray(values,dtype=np.float32)
    if values.shape!=(DIM,) or not np.isfinite(values).all():
        raise ValueError('Invalid updated row')
    if fmt=='BF16':
        bits=values.view(np.uint32)
        return ((bits+0x7fff+((bits>>16)&1))>>16).astype('<u2').tobytes()
    out=bytearray(); width=18 if fmt=='IQ4_NL' else 34
    for j in range(0,DIM,32):
        x=values[j:j+32]
        old=struct.unpack('<e',original[(j//32)*width:(j//32)*width+2])[0]
        peak=float(np.max(np.abs(x)))
        if peak==0:
            out.extend(b'\0\0'+(b'\x88'*16 if fmt=='IQ4_NL' else b'\0'*32)); continue
        grid=CODEBOOK if fmt=='IQ4_NL' else np.arange(-127,128,dtype=np.float32)
        best=None
        for initial in (old,peak/float(grid[-1]),-peak/float(grid[0]),-peak/float(grid[-1]),peak/float(-grid[0])):
            scale=initial
            for _ in range(4):
                if not math.isfinite(scale) or abs(scale)>65504 or abs(scale)<2**-24:
                    break
                sb=struct.pack('<e',scale); scale=struct.unpack('<e',sb)[0]
                q=np.argmin(np.abs(x[:,None]-scale*grid[None,:]),axis=1)
                code=grid[q]
                mse=float(np.mean((x-scale*code)**2))
                if best is None or mse<best[0]: best=(mse,sb,q.copy())
                denom=float(code@code)
                if denom==0: break
                scale=float(x@code)/denom
        if best is None: raise ValueError('Cannot represent updated row in source quantization')
        _,sb,q=best; out.extend(sb)
        if fmt=='IQ4_NL': out.extend((q[:16]|(q[16:]<<4)).astype(np.uint8).tobytes())
        else: out.extend(grid[q].astype(np.int8).tobytes())
    return bytes(out)


def materialize(trunk, table, delta_path, out, max_relative=0.25):
    """Write a NEW exact copy with only learned rows patched, then verify it."""
    if not 0<max_relative<=1: raise ValueError('Invalid relative update cap')
    identity=inspect(trunk,table)
    ids,delta,provenance=read_delta(delta_path,identity)
    out=Path(out); table=Path(table)
    if out.exists() or out.resolve() in (Path(trunk).resolve(),table.resolve()):
        raise ValueError('Choose a new output revision; base is immutable')
    out.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=out.parent,prefix='.ple-table-'); os.close(fd)
    changed=0; quant_error=0.0; intended=0.0
    try:
        shutil.copyfile(table,tmp)
        if sha256(tmp)!=identity['table_sha256']:
            raise ValueError('Base changed during copy')
        with open(tmp,'r+b') as f:
            for i,d in zip(ids,delta):
                if not np.any(d): continue
                at=identity['offset']+int(i)*identity['row_bytes']
                f.seek(at); raw=f.read(identity['row_bytes'])
                base=decode(raw,identity['format']); target=base+d
                bn=float(np.linalg.norm(base)); dn=float(np.linalg.norm(d))
                if not math.isfinite(bn+dn) or dn>max_relative*max(bn,1e-6):
                    raise ValueError('Delta exceeds relative row norm bound at row '+str(i))
                new=encode(target,identity['format'],raw)
                actual=decode(new,identity['format'])
                if not np.isfinite(actual).all(): raise ValueError('Nonfinite materialized row')
                quant_error+=float(np.sum((actual-target)**2)); intended+=float(np.sum(d*d))
                if new!=raw:
                    f.seek(at); f.write(new); changed+=1
            f.flush(); os.fsync(f.fileno())
        if not changed: raise ValueError('No row changed after quantization; do not release a no-op')
        output_hash=sha256(tmp)
        _publish(tmp,out)
    finally:
        os.unlink(tmp)
    return {'base':identity,'delta_sha256':sha256(delta_path),'output_sha256':output_hash,
            'rows_requested':len(ids),'rows_changed':changed,'quantization_error_relative_to_delta':math.sqrt(quant_error/max(intended,1e-30)),
            'provenance':provenance,'status':'CANDIDATE_NOT_EVALUATED'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['inspect','rows','materialize'])
    p.add_argument('--trunk',required=True); p.add_argument('--table',required=True)
    p.add_argument('--tokens'); p.add_argument('--delta'); p.add_argument('--out')
    a=p.parse_args()
    if a.operation=='materialize':
        if not a.delta or not a.out: p.error('--delta and --out required')
        result=materialize(a.trunk,a.table,a.delta,a.out)
    else:
        identity=inspect(a.trunk,a.table)
        if a.operation=='inspect': result=identity
        else:
            if not a.tokens: p.error('--tokens JSON file required')
            result={'identity':identity,'rows':np.unique(row_ids(json.loads(Path(a.tokens).read_text()),identity)).tolist()}
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
