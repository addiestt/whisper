"""Real FFmpeg tests; generated inputs and outputs stay under project/temp."""
import array
import hashlib
import importlib
import math
from pathlib import Path
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]


class AudioTests(unittest.TestCase):
    def setUp(self):
        (ROOT / 'temp').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT / 'temp')
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.source = self.folder / 'original recording.wav'
        self.samples = array.array('h', (int(650 * math.sin(2 * math.pi * 440 * i / 44100)) for i in range(88200)))
        with wave.open(str(self.source), 'wb') as stream:
            stream.setparams((2, 2, 44100, 0, 'NONE', 'not compressed'))
            stereo = array.array('h', (x for v in self.samples for x in (v, v)))
            stream.writeframes(stereo.tobytes())
        self.original_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()

    def test_none_converts_to_mono_pcm16_at_16khz_without_touching_source(self):
        audio = importlib.import_module('scripts.audio')
        destination = self.folder / 'prepared.wav'
        self.assertEqual(audio.prepare_audio(self.source, destination), destination)
        with wave.open(str(destination), 'rb') as stream:
            self.assertEqual((stream.getnchannels(), stream.getsampwidth(), stream.getframerate()), (1, 2, 16000))
            self.assertAlmostEqual(stream.getnframes() / stream.getframerate(), 2.0, places=3)
        self.assertAlmostEqual(audio.audio_duration(self.source), 2.0, places=3)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), self.original_hash)

    def test_clipping_uses_accurate_seconds_and_preserves_source(self):
        from scripts.audio import audio_duration, prepare_audio
        destination = self.folder / 'clip.wav'
        prepare_audio(self.source, destination, start=0.213, end=1.437)
        self.assertAlmostEqual(audio_duration(destination), 1.224, delta=1 / 16000)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), self.original_hash)

    def test_invalid_times_are_rejected_without_output(self):
        from scripts.audio import prepare_audio
        for start, end in [(-1, None), (1, 1), (1, 0.5), (None, -1),
                           (float('nan'), None), (None, float('inf')),
                           (3, None), (None, 3), ('1', None), (True, None)]:
            with self.subTest(start=start, end=end):
                destination = self.folder / 'invalid.wav'
                with self.assertRaises(ValueError):
                    prepare_audio(self.source, destination, start=start, end=end)
                self.assertFalse(destination.exists())

    def test_source_and_existing_destinations_are_never_overwritten(self):
        from scripts.audio import prepare_audio
        with self.assertRaises(ValueError):
            prepare_audio(self.source, self.source)
        destination = self.folder / 'existing.wav'
        destination.write_bytes(b'keep this exact content')
        with self.assertRaises(FileExistsError):
            prepare_audio(self.source, destination)
        self.assertEqual(destination.read_bytes(), b'keep this exact content')
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), self.original_hash)

    def test_optional_filters_run_and_keep_quiet_audio_audible(self):
        from scripts.audio import prepare_audio
        reference = self.folder / 'reference.wav'
        prepare_audio(self.source, reference)
        with wave.open(str(reference), 'rb') as stream:
            reference_samples = array.array('h', stream.readframes(stream.getnframes()))
        for mode in ['normalize', 'denoise', 'enhance']:
            with self.subTest(mode=mode):
                destination = self.folder / f'{mode}.wav'
                prepare_audio(self.source, destination, mode=mode)
                with wave.open(str(destination), 'rb') as stream:
                    self.assertEqual((stream.getnchannels(), stream.getframerate(), stream.getsampwidth()), (1, 16000, 2))
                    samples = array.array('h', stream.readframes(stream.getnframes()))
                self.assertEqual(len(samples), 32000)
                self.assertTrue(samples != reference_samples, f'{mode} must process the audio')
                rms = math.sqrt(sum(v * v for v in samples) / len(samples))
                self.assertGreater(rms, 80, 'Conservative filters must not gate away quiet speech-like input')
                self.assertLess(max(abs(v) for v in samples), 32760)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), self.original_hash)

    def test_unknown_mode_is_rejected(self):
        from scripts.audio import prepare_audio
        destination = self.folder / 'bad.wav'
        with self.assertRaises(ValueError):
            prepare_audio(self.source, destination, mode='aggressive')
        self.assertFalse(destination.exists())

    def test_pre_cancelled_job_produces_no_output(self):
        from concurrent.futures import CancelledError
        from scripts.audio import prepare_audio
        import threading
        event = threading.Event()
        event.set()
        destination = self.folder / 'cancelled.wav'
        with self.assertRaises(CancelledError):
            prepare_audio(self.source, destination, cancel_event=event)
        self.assertFalse(destination.exists())

    def test_cancel_during_real_ffmpeg_removes_partial_output(self):
        from concurrent.futures import CancelledError
        from scripts.audio import prepare_audio
        import threading
        import time
        # A disk-backed, generated five-minute WAV keeps the real filter busy.
        long_source = self.folder / 'long.wav'
        with wave.open(str(long_source), 'wb') as stream:
            stream.setparams((1, 2, 44100, 0, 'NONE', 'not compressed'))
            for _ in range(150):
                stream.writeframes(self.samples.tobytes())
        event = threading.Event()
        observed = []
        stop = threading.Event()
        destination = self.folder / 'mid-cancel.wav'
        initial = set(self.folder.iterdir())

        def cancel_when_output_starts():
            deadline = time.monotonic() + 8
            while not stop.is_set() and time.monotonic() < deadline:
                outputs = [p for p in self.folder.iterdir() if p not in initial]
                if any(p.exists() and p.stat().st_size > 4096 for p in outputs):
                    observed.append(True)
                    event.set()
                    return
                stop.wait(0.002)

        watcher = threading.Thread(target=cancel_when_output_starts)
        watcher.start()
        began = time.monotonic()
        try:
            with self.assertRaises(CancelledError):
                prepare_audio(long_source, destination, mode='enhance', cancel_event=event)
        finally:
            stop.set()
            watcher.join(timeout=9)
        self.assertTrue(observed, 'Cancellation must happen after real FFmpeg output starts')
        self.assertLess(time.monotonic() - began, 8)
        self.assertFalse(destination.exists())
        self.assertEqual(set(self.folder.iterdir()), initial)

    def test_corrupt_input_failure_leaves_no_output(self):
        from scripts.audio import prepare_audio
        corrupt = self.folder / 'corrupt.wav'
        corrupt.write_bytes(b'not a media file')
        destination = self.folder / 'failed.wav'
        with self.assertRaises((RuntimeError, ValueError)):
            prepare_audio(corrupt, destination)
        self.assertFalse(destination.exists())

    def test_ffmpeg_failure_after_probe_cleans_private_output(self):
        from scripts.audio import audio_duration, prepare_audio
        import subprocess
        video = self.folder / 'no-audio.avi'
        subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
                        '-f', 'lavfi', '-i', 'color=c=black:s=16x16:r=10:d=0.3',
                        '-an', '-c:v', 'rawvideo', str(video)], check=True, capture_output=True)
        self.assertGreater(audio_duration(video), 0)
        before = set(self.folder.iterdir())
        destination = self.folder / 'cannot-convert.wav'
        with self.assertRaises(RuntimeError):
            prepare_audio(video, destination)
        self.assertEqual(set(self.folder.iterdir()), before)

    def test_clip_start_matches_the_correct_region_not_just_its_duration(self):
        from scripts.audio import prepare_audio
        reference = self.folder / 'full.wav'
        clipped = self.folder / 'offset.wav'
        prepare_audio(self.source, reference)
        prepare_audio(self.source, clipped, start=0.213, end=1.437)
        with wave.open(str(reference), 'rb') as stream:
            full = array.array('h', stream.readframes(stream.getnframes()))
        with wave.open(str(clipped), 'rb') as stream:
            part = array.array('h', stream.readframes(stream.getnframes()))
        offset = round(0.213 * 16000)
        # Ignore resampler boundary transients; verify the decoded sample phase.
        errors = [abs(a - b) for a, b in zip(part[100:1100], full[offset + 100:offset + 1100])]
        self.assertLess(sum(errors) / len(errors), 2)


if __name__ == '__main__':
    unittest.main()
