"""Non-destructive offline audio preparation using the installed FFmpeg tools."""
from __future__ import annotations

from concurrent.futures import CancelledError
from pathlib import Path
import math
import os
import subprocess
import tempfile


def _check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError('Audio preparation cancelled')


def _run(command: list[str], cancel_event=None) -> str:
    """Drain both pipes while waiting, and reap the child even on cancellation."""
    _check_cancel(cancel_event)
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
    ) as process:
        try:
            while True:
                _check_cancel(cancel_event)
                try:
                    stdout, stderr = process.communicate(timeout=0.05)
                    break
                except subprocess.TimeoutExpired:
                    continue
            _check_cancel(cancel_event)
            if process.returncode:
                raise RuntimeError(f'{Path(command[0]).name} failed: {stderr.strip()[-4000:]}')
            return stdout
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
            raise


def _duration(source: Path, cancel_event=None) -> float:
    output = _run(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
         '-of', 'default=noprint_wrappers=1:nokey=1', str(source)], cancel_event,
    )
    try:
        duration = float(output.strip())
    except ValueError as exc:
        raise ValueError(f'Cannot determine duration of {source}') from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f'Invalid audio duration: {duration}')
    return duration


def audio_duration(source: Path) -> float:
    """Return a finite positive media duration in seconds via installed ffprobe."""
    return _duration(Path(source).resolve())


def prepare_audio(source: Path, destination: Path, mode: str = 'none',
                  start: float | None = None, end: float | None = None,
                  cancel_event=None) -> Path:
    """Create a new mono 16 kHz PCM WAV, never replacing an existing path.

    Filters are opt-in and conservative: at most 6 dB FFT noise reduction and
    bounded dynamic normalization, without a noise gate. Review listening is
    still necessary; no filter can guarantee preservation of every quiet word.
    Raises concurrent.futures.CancelledError on cancellation. Both ffprobe and
    FFmpeg are interruptible; partial work is removed on every failure.
    """
    source, destination = Path(source), Path(destination)
    _check_cancel(cancel_event)
    if source.resolve() == destination.resolve():
        raise ValueError('Source and destination must be different files')
    if destination.exists():
        raise FileExistsError(destination)
    filters = {
        'none': None,
        'normalize': 'dynaudnorm=f=150:g=7:p=0.9:m=4:b=1',
        'denoise': 'afftdn=nr=6:nf=-50:tn=1',
        'enhance': 'afftdn=nr=6:nf=-50:tn=1,dynaudnorm=f=150:g=7:p=0.9:m=4:b=1',
    }
    if mode not in filters:
        raise ValueError(f'Unknown preprocessing mode: {mode!r}')
    for name, value in [('start', start), ('end', end)]:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or value < 0):
            raise ValueError(f'{name} must be a finite non-negative number of seconds')
    begin = 0.0 if start is None else float(start)
    duration = _duration(source.resolve(), cancel_event)
    finish = duration if end is None else float(end)
    if begin >= duration or finish > duration or finish <= begin:
        raise ValueError('Clip must satisfy 0 <= start < end <= duration')
    command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
               '-i', str(source.resolve())]
    if start is not None:
        command.extend(['-ss', str(begin)])
    if end is not None:
        command.extend(['-t', str(finish - begin)])
    if filters[mode]:
        command.extend(['-af', filters[mode]])
    # Work on a private new file, then atomically publish without clobbering.
    # -y applies ONLY to our mkstemp file, never the user's destination.
    fd, name = tempfile.mkstemp(prefix='.whisper-', suffix='.wav', dir=destination.parent)
    os.close(fd)
    partial = Path(name)
    try:
        command.extend(['-vn', '-ac', '1', '-ar', '16000',
                        '-c:a', 'pcm_s16le', '-f', 'wav', str(partial)])
        _run(command, cancel_event)
        _check_cancel(cancel_event)
        # Windows rename is atomic and refuses an existing destination, unlike
        # POSIX rename. It also works on FAT/exFAT, which lack hard links.
        if os.name == 'nt':
            os.rename(partial, destination)
        else:
            os.link(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination
