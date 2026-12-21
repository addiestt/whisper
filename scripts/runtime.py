"""Project-local paths, offline defaults and measured resource sampling."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
_DLL_HANDLES = []


def configure_runtime():
    for name in ('cache', 'temp', 'logs', 'input', 'output', 'config', 'vocabulary'):
        (ROOT / name).mkdir(exist_ok=True)
    values = {
        'TEMP': ROOT / 'temp', 'TMP': ROOT / 'temp', 'TMPDIR': ROOT / 'temp',
        'HF_HOME': ROOT / 'cache' / 'huggingface',
        'HF_HUB_CACHE': ROOT / 'cache' / 'huggingface' / 'hub',
        'HF_DATASETS_CACHE': ROOT / 'cache' / 'datasets',
        'XDG_CACHE_HOME': ROOT / 'cache', 'PIP_CACHE_DIR': ROOT / 'cache' / 'pip',
        'CUDA_CACHE_PATH': ROOT / 'cache' / 'cuda', 'NUMBA_CACHE_DIR': ROOT / 'cache' / 'numba',
    }
    for name, value in values.items():
        value.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(value)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    tempfile.tempdir = str(ROOT / 'temp')
    if sys.platform == 'win32' and not _DLL_HANDLES:
        for path in (ROOT / '.venv' / 'Lib' / 'site-packages' / 'nvidia').glob('*/bin'):
            os.environ['PATH'] = str(path) + os.pathsep + os.environ.get('PATH', '')
            _DLL_HANDLES.append(os.add_dll_directory(str(path)))
    return ROOT


from contextlib import contextmanager


@contextmanager
def job_directory():
    import shutil
    import uuid
    configure_runtime()
    path = ROOT / 'temp' / f'job_{os.getpid()}_{uuid.uuid4().hex}'
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=False)


class ResourceMonitor:
    """Sample process-tree RAM and device-wide GPU memory (WDDM limitation)."""
    def __init__(self, interval=0.5, gpu=True):
        self.interval = interval
        self.gpu = gpu
        self.stop_event = threading.Event()
        self.ram_peak = 0
        self.gpu_peak = None
        self.gpu_baseline = None
        self.samples = 0
        self.errors = []
        self.thread = None

    def sample(self):
        import psutil
        process = psutil.Process()
        processes = [process] + process.children(recursive=True)
        total = 0
        for item in processes:
            try:
                total += item.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self.ram_peak = max(self.ram_peak, total)
        self.samples += 1
        if self.gpu:
            try:
                result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', '--id=0'],
                                        capture_output=True, text=True, timeout=4,
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), check=True)
                used = float(result.stdout.strip().splitlines()[0])
                if self.gpu_baseline is None:
                    self.gpu_baseline = used
                self.gpu_peak = max(self.gpu_peak or 0, used)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                if not self.errors:
                    self.errors.append(type(error).__name__)

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.started = time.perf_counter()
        self.sample()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=6)
        self.sample()
        self.elapsed = time.perf_counter() - self.started

    def result(self):
        return {'peak_process_ram_bytes': self.ram_peak,
                'peak_gpu_total_used_mib': self.gpu_peak,
                'gpu_baseline_used_mib': self.gpu_baseline,
                'gpu_peak_increase_mib': None if self.gpu_peak is None else max(0, self.gpu_peak - self.gpu_baseline),
                'sampling_interval_seconds': self.interval, 'samples': self.samples,
                'gpu_measurement_scope': 'entire GPU, includes desktop/other applications; sampled, not allocator peak',
                'monitor_errors': self.errors}
