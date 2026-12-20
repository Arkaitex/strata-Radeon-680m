import tempfile
import unittest
import struct
from pathlib import Path
import numpy as np
from gguf_to_peft import convert_tensors, hf_index, read_adapter, convert
from safetensors.numpy import load_file

class ConverterTests(unittest.TestCase):
    def test_gdn_inverse_and_scale(self):
        a=np.arange(4096,dtype=np.float32).reshape(2,2048)/4096
        b=np.arange(16384,dtype=np.float32).reshape(8192,2)/16384
        stem='blk.0.attn_qkv.weight.lora_'
        weights,cfg=convert_tensors({stem+'a':a,stem+'b':b},4)
        x=weights['base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight']
        np.testing.assert_array_equal(x[:4096],b[:4096]*2)
        np.testing.assert_array_equal(x[4096:],b[4096:][hf_index(128)]*2)
        np.testing.assert_array_equal(x[4096:][np.argsort(hf_index(128))],b[4096:]*2)
        self.assertEqual(cfg['lora_alpha'],2)
    def test_invalid_pairs(self):
        a=np.ones((2,2048),dtype=np.float32);b=np.ones((512,2),dtype=np.float32)
        for stem in ['blk.0.attn_k.weight.lora_','blk.3.ffn_gate_exps.weight.lora_','output.weight.lora_']:
            with self.assertRaises(ValueError): convert_tensors({stem+'a':a,stem+'b':b},2)
        with self.assertRaises(ValueError): convert_tensors({'blk.3.attn_k.weight.lora_a':a},2)
    def test_synthetic_gguf_roundtrip(self):
        q=lambda v:struct.pack('<Q',v)
        i=lambda v:struct.pack('<I',v)
        st=lambda s:q(len(s.encode()))+s.encode()
        entries=[('general.type','adapter'),('adapter.type','lora'),('general.architecture','qwen4exp')]
        data=b'GGUF'+i(3)+q(2)+q(4)
        for k,v in entries:data+=st(k)+i(8)+st(v)
        data+=st('adapter.lora.alpha')+i(6)+struct.pack('<f',2)
        a=np.ones((2,2048),dtype='<f2');b=np.ones((512,2),dtype='<f2')
        for suffix,arr,off in [('a',a,0),('b',b,a.nbytes)]:
            data+=st('blk.3.attn_k.weight.lora_'+suffix)+i(2)+q(arr.shape[1])+q(arr.shape[0])+i(1)+q(off)
        data+=b'\0'*((-len(data))%32)+a.tobytes()+b.tobytes()
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'test.gguf';src.write_bytes(data);dst=Path(td)/'converted';convert(src,dst)
            w=load_file(str(dst/'adapter_model.safetensors'))
            np.testing.assert_array_equal(w['base_model.model.model.layers.3.self_attn.k_proj.lora_A.weight'],a)
            src.write_bytes(data[:-1]);self.assertRaises(ValueError,read_adapter,src)
if __name__=='__main__':unittest.main()
