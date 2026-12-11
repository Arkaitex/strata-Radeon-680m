import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import preflight


class HardwareAuditTests(unittest.TestCase):
    def test_rocm_parser_requires_architecture_name(self):
        self.assertEqual(preflight.architectures("Name: gfx1035\nName: CPU\nName: gfx1103:sramecc-\n"), ["gfx1035", "gfx1103"])
        self.assertEqual(preflight.architectures("AMD Ryzen CPU"), [])

    def test_windows_display_adapters(self):
        self.assertTrue(preflight.adapters('{"Name":"AMD Radeon(TM) 680M"}'))
        self.assertTrue(preflight.adapters('[{"Name":"Other"},{"Name":"Radeon 680M"}]'))
        self.assertFalse(preflight.adapters("{broken"))

    def test_build_requires_real_linux_gfx1035(self):
        self.assertTrue(preflight.ready("Linux", True, ["gfx1035"], True, False))
        for case in [("Windows", True, ["gfx1035"], True, False),
                     ("Linux", False, ["gfx1035"], True, False),
                     ("Linux", True, ["gfx1030"], True, False),
                     ("Linux", True, ["gfx1035"], False, False),
                     ("Linux", True, ["gfx1035"], True, True)]:
            with self.subTest(case=case):
                self.assertFalse(preflight.ready(*case))

    def test_no_command_needed_on_missing_tool(self):
        self.assertEqual(preflight.run(["arkaitex-nonexistent-executable"]), "")

    def test_ram_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "meminfo"
            file.write_text("MemTotal: 33554432 kB\nMemAvailable: 16777216 kB\n")
            self.assertEqual(preflight.linux_ram(str(file)), (32., 16.))
            file.write_text("bad")
            self.assertEqual(preflight.linux_ram(str(file)), (None, None))

    def test_diagnostic_omits_environment_secrets_and_spoofed_arch(self):
        with patch.object(preflight.platform, "system", return_value="Linux"), \
             patch.object(preflight, "linux_ram", return_value=(32., 16.)), \
             patch.object(preflight.shutil, "which", side_effect=lambda _: "/usr/bin/tool"), \
             patch.object(preflight, "run", side_effect=lambda x: "Name: gfx1035" if x[0]=="rocminfo" else ""), \
             patch.dict(preflight.os.environ, {"HSA_OVERRIDE_GFX_VERSION":"10.3.0", "SECRET":"do_not_share"}):
            output = json.dumps(preflight.collect())
            self.assertNotIn("10.3.0", output)
            self.assertNotIn("do_not_share", output)
            self.assertIn('"native_hip_build_candidate": false', output.lower())


if __name__ == "__main__":
    unittest.main()
