import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from prepare_native import prepare


class StarterTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.profile = self.root / "profile.json"
        self.config = self.root / "config.json"
        self.config.write_text('{"args":["--model","base.gguf"]}')
        self.out = self.root / "run"
        entries = []
        for name in ("a","b"):
            data = name.encode()
            path = self.root / (name + ".gguf")
            path.write_bytes(data)
            entries.append(dict(name=name, group=name, scale=0.6, enabled=True, path=path.name,
                                sha256=hashlib.sha256(data).hexdigest(), keywords=[name]))
        self.profile.write_text(json.dumps(dict(backend="llama.cpp", max_active=2,
                                                max_total_scale=1.25, adapters=entries)))

    def run_prepare(self, limit=None):
        prepare(self.root, self.config, self.out, None, 8080, 8081, self.profile, limit)

    @patch("prepare_native.convert")
    def test_stack(self, convert):
        self.run_prepare()
        self.assertEqual(convert.call_count, 2)
        data = json.loads((self.out / "mol.local.json").read_text())
        self.assertEqual(data["max_active"], 2)
        self.assertEqual(data["max_total_scale"], 1.25)
        self.assertEqual([a["name"] for a in data["adapters"]], ["a","b"])
        args = json.loads((self.out / "strata-mol.json").read_text())["args"]
        self.assertEqual(args.count("--lora"), 2)
        self.assertEqual(sum(a.endswith(":0") for a in args), 2)

    def test_reject_before_writing(self):
        with self.assertRaises(ValueError):
            self.run_prepare(5)
        (self.root/"b.gguf").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.run_prepare()
        self.assertFalse(self.out.exists())
