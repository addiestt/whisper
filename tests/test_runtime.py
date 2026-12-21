import importlib.util
import os
from pathlib import Path
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def test_routes_caches_and_temp_to_project_and_measures_memory(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.runtime'), 'runtime not implemented')
        from scripts.runtime import configure_runtime, ResourceMonitor
        configure_runtime()
        self.assertEqual(Path(tempfile.gettempdir()), ROOT / 'temp')
        self.assertEqual(os.environ['HF_HUB_OFFLINE'], '1')
        self.assertTrue(Path(os.environ['CUDA_CACHE_PATH']).is_relative_to(ROOT))
        with ResourceMonitor(interval=0.1, gpu=False) as monitor:
            data = bytearray(1000000)
            time.sleep(0.2)
        self.assertGreater(monitor.result()['peak_process_ram_bytes'], 0)
        self.assertEqual(len(data), 1000000)

    def test_job_directory_name_is_uuid_and_is_removed_on_failure(self):
        import scripts.runtime as runtime
        import uuid
        self.assertTrue(hasattr(runtime, 'job_directory'), 'UUID-scoped job cleanup not implemented')
        with self.assertRaises(RuntimeError):
            with runtime.job_directory() as directory:
                path = Path(directory)
                uuid.UUID(path.name.split('_', 2)[2])
                (path / 'partial.wav').write_bytes(b'test fixture')
                raise RuntimeError('test cancellation')
        self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
