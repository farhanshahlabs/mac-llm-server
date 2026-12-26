"""uninstall.py removes what it is asked to, and nothing else. Runs in a fake home folder with fake launchctl and
uv on PATH, so the real service and tools are never touched."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable


def fake_tool(bin_dir, name, log):
    path = os.path.join(bin_dir, name)
    with open(path, "w") as f:
        f.write(f'#!/bin/sh\necho "{name} $*" >> "{log}"\n')
    os.chmod(path, 0o755)
    return path


class UninstallCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.home = os.path.realpath(self.tmp.name)
        self.bin = os.path.join(t, "fakebin")
        os.makedirs(self.bin)
        self.calls = os.path.join(t, "calls.txt")
        fake_tool(self.bin, "launchctl", self.calls)
        self.uv = fake_tool(self.bin, "uv", self.calls)
        self.plist = os.path.join(t, "Library", "LaunchAgents", "com.localllm.test.plist")
        self.data = os.path.join(t, "Library", "Application Support", "LocalLLMServer")
        self.logs = os.path.join(t, "Library", "Logs", "LocalLLMServer")
        self.model = os.path.join(t, ".cache", "huggingface", "hub", "models--org--model")
        self.other = os.path.join(t, "Documents", "keep.txt")
        self.folder = os.path.join(t, "Apps", "LocalLLMServer")
        for d in (os.path.dirname(self.plist), self.data, self.logs, os.path.join(self.model, "snapshots"),
                  os.path.dirname(self.other), self.folder,
                  os.path.join(t, ".local", "share", "uv", "tools", "mlx-lm")):
            os.makedirs(d, exist_ok=True)
        for f in (self.plist, os.path.join(self.data, "usage.db"), os.path.join(self.logs, "a.log"),
                  os.path.join(self.model, "snapshots", "w.safetensors"), self.other,
                  os.path.join(self.folder, "server.py")):
            with open(f, "w") as fh:
                fh.write("x" * 100)
        self.env = dict(os.environ, HOME=t, PATH=self.bin + ":/usr/bin:/bin", HF_HOME=os.path.join(t, ".cache", "huggingface"))

    def tearDown(self):
        self.tmp.cleanup()

    def run_uninstall(self, *flags):
        cmd = [PY, os.path.join(ROOT, "uninstall.py"), "--label", "com.localllm.test", "--folder-path", self.folder,
               "--uv", self.uv, *flags]
        return subprocess.run(cmd, env=self.env, capture_output=True, text=True, timeout=60)

    def calls_text(self):
        try:
            with open(self.calls) as f:
                return f.read()
        except OSError:
            return ""

    def test_default_only_removes_the_service(self):
        r = self.run_uninstall()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("launchctl bootout gui/", self.calls_text())
        self.assertIn("com.localllm.test", self.calls_text())
        self.assertFalse(os.path.exists(self.plist))
        for p in (self.data, self.logs, self.model, self.folder, self.other):
            self.assertTrue(os.path.exists(p), p)

    def test_all_removes_everything_of_ours_and_nothing_else(self):
        r = self.run_uninstall("--all")
        self.assertEqual(r.returncode, 0, r.stderr)
        for p in (self.plist, self.data, self.logs, self.model, self.folder):
            self.assertFalse(os.path.exists(p), p)
        self.assertTrue(os.path.exists(self.other))
        self.assertIn("uv tool uninstall mlx-lm", self.calls_text())
        self.assertIn("uv tool uninstall mlx-vlm", self.calls_text())

    def test_plan_lists_items_with_sizes_and_changes_nothing(self):
        r = self.run_uninstall("--plan", "--all")
        items = {i["key"]: i for i in json.loads(r.stdout)}
        self.assertEqual(set(items), {"service", "data", "logs", "models", "tools", "folder"})
        self.assertEqual(items["models"]["paths"], [self.model])
        self.assertGreaterEqual(items["models"]["bytes"], 100)
        self.assertTrue(items["service"]["required"])
        self.assertFalse(items["models"]["default"])
        self.assertTrue(os.path.exists(self.plist))
        self.assertEqual(self.calls_text(), "")

    def test_a_folder_without_server_py_is_never_deleted(self):
        os.remove(os.path.join(self.folder, "server.py"))
        self.run_uninstall("--folder")
        self.assertTrue(os.path.isdir(self.folder))

    def test_dangerous_paths_are_refused(self):
        r = subprocess.run([PY, os.path.join(ROOT, "uninstall.py"), "--label", "com.localllm.test", "--data",
                            "--data-dir", self.home, "--log-dir", "/"], env=self.env, capture_output=True, text=True,
                           timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("not a safe path", r.stdout)
        self.assertTrue(os.path.exists(self.other))


if __name__ == "__main__":
    unittest.main()
