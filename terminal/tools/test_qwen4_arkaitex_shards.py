"""Metadata-first GGUF three-way round trip, including a real tensor byte comparison."""
import tempfile
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_qwen4_split_gguf import META, N, QKV, GATE, gguf, SPLIT


class ThreeShards(unittest.TestCase):
    def test_numbered_shards(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            files=[Path(tmp)/f"model-{n:05d}-of-00003.gguf" for n in range(1,4)]
            out=Path(tmp)/"trunk.gguf"
            values=np.arange((QKV+GATE)*N,dtype=np.float32).reshape(QKV+GATE,N)
            for i,path in enumerate(files):
                w=gguf.GGUFWriter(str(path),arch="qwen4exp")
                fields={"split.no":i,"split.count":3,"split.tensors.count":3}
                if i==0:
                    fields.update(META)
                for k,v in fields.items():
                    w.add_key_value(k,v,gguf.GGUFValueType.UINT32)
                if i==1:
                    w.add_tensor("per_layer_token_embd.weight",values)
                    w.add_tensor("output.weight",values)
                if i==2:
                    w.add_tensor("blk.0.attn_qkv_gate.weight",values)
                w.write_header_to_file()
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
            args=["split","--gguf",str(files[0]),"--out",str(out),"--combine-shards"]
            with patch.object(sys,"argv",args):
                self.assertEqual(SPLIT.main(),0)
            reader=gguf.GGUFReader(str(out))
            tensors={t.name:t.data for t in reader.tensors}
            np.testing.assert_array_equal(tensors["output.weight"],values)
            np.testing.assert_array_equal(tensors["blk.0.attn_qkv.weight"],values[:QKV])
            np.testing.assert_array_equal(tensors["blk.0.attn_gate.weight"],values[QKV:])
            self.assertNotIn("per_layer_token_embd.weight",tensors)
            files[-1].unlink()
            with patch.object(sys,"argv",args),self.assertRaises(FileNotFoundError):
                SPLIT.main()


if __name__=="__main__":
    unittest.main()
