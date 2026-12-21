import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OfflineGuardTests(unittest.TestCase):
    def test_guard_blocks_actual_socket_connection(self):
        script = ROOT / 'scripts/offline_verify.py'
        self.assertTrue(script.is_file(), 'offline verification script not implemented')
        with tempfile.TemporaryDirectory(dir=ROOT / 'temp') as directory:
            proof = Path(directory) / 'proof.json'
            result = subprocess.run([sys.executable, str(script), '--proof', str(proof), '--self-test'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(proof.read_text())
            self.assertTrue(data['guard_self_test_blocked'])
            self.assertEqual(data['transcription_network_attempts'], [])


if __name__ == '__main__':
    unittest.main()
