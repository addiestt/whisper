import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class TranscriptExportTest(unittest.TestCase):
    def test_preserves_dotted_input_names_and_unique_suffix(self):
        from transcribe import save_transcript
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            base = Path(directory) / 'meeting.v1_20261212_123456'
            paths = save_transcript(base, [], {'language': 'en'})
            self.assertEqual(paths['txt'].name, 'meeting.v1_20261212_123456.txt')

    def test_exports_text_and_timestamped_subtitles_without_overwriting(self):
        self.assertIsNotNone(importlib.util.find_spec('transcribe'), 'transcribe.py has not been implemented')
        from transcribe import save_transcript
        segments = [{'start': 0.0, 'end': 1.25, 'text': ' Halo dunia.'},
                    {'start': 1.25, 'end': 61.007, 'text': ' Ini tes.'}]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            base = Path(directory) / 'contoh'
            paths = save_transcript(base, segments, {'language': 'id'})
            self.assertEqual(paths['txt'].read_text(encoding='utf-8'), 'Halo dunia.\nIni tes.\n')
            self.assertEqual(paths['srt'].read_text(encoding='utf-8'), '1\n00:00:00,000 --> 00:00:01,250\nHalo dunia.\n\n2\n00:00:01,250 --> 00:01:01,007\nIni tes.\n\n')
            self.assertEqual(json.loads(paths['json'].read_text(encoding='utf-8'))['language'], 'id')
            with self.assertRaises(FileExistsError):
                save_transcript(base, segments, {'language': 'id'})


class AudioDecoderCompatibilityTest(unittest.TestCase):
    def test_decodes_real_wave_through_faster_whisper(self):
        import wave
        from faster_whisper.audio import decode_audio
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / 'silence.wav'
            with wave.open(str(path), 'wb') as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16000)
                stream.writeframes(b'\x00\x00' * 1600)
            audio = decode_audio(str(path))
            self.assertEqual(len(audio), 1600)


class CommandLineTest(unittest.TestCase):
    def test_missing_audio_is_rejected_with_useful_message(self):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('transcribe.py')),
                                 'missing-test-file.wav', '--language', 'id'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('Audio file not found', result.stderr)


if __name__ == '__main__':
    unittest.main()
