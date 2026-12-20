"""Run with python -m unittest serve.test_native_lora from terminal/."""
import unittest
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine


class NativeLoraWireTest(unittest.TestCase):
    def test_canonical(self):
        self.assertEqual(StrataEngine.format_lora_spec({"math": .7, "code": .8}), "code:0.8,math:0.7")
        self.assertEqual(StrataEngine.format_lora_spec("math:0.7,code:0.8"), "code:0.8,math:0.7")
        self.assertEqual(StrataEngine.lora_key({"lora": "none"}), " lora=none")
        self.assertEqual(StrataEngine.lora_key({}), "")

    def test_invalid(self):
        for v in (True, "", "x:-1", "x:2", "x:0.4,x:0.2", "x\nGEN", "x:NaN", ["x", 3], {"x": float("nan")}, {"a,b": 0.5}, {"x": True}):
            with self.subTest(v=v), self.assertRaises(ValueError):
                StrataEngine.format_lora_spec(v)
