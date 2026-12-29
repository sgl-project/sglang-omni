"""Check local worker authentication without starting the model servers."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live import server


class WorkerKeyTests(unittest.TestCase):
    def test_key_lifecycle(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "worker.key"
            key = server.load_worker_key(path)
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            self.assertEqual(server.load_worker_key(path), key)
            state = SimpleNamespace()
            request = SimpleNamespace(app=SimpleNamespace(state=state))
            with self.assertRaises(server.HTTPException):
                server.worker_auth(request, "Bearer ")
            state.worker_key = key
            server.worker_auth(request, "Bearer " + key)
            for header in ("", "Bearer invalid", "Bearer é"):
                with self.assertRaises(server.HTTPException) as exc:
                    server.worker_auth(request, header)
                self.assertEqual(exc.exception.status_code, 401)
            path.write_text("   ")
            with self.assertRaises(ValueError):
                server.load_worker_key(path)


if __name__ == "__main__":
    unittest.main()
