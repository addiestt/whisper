"""Real codec/container smoke checks against the installed decoder."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]


class ContainerTests(unittest.TestCase):
    def test_common_audio_and_video_containers_decode(self):
        from scripts.runtime import configure_runtime
        configure_runtime()
        from faster_whisper.audio import decode_audio
        with tempfile.TemporaryDirectory(dir=ROOT / 'temp') as directory:
            root = Path(directory)
            original = root / 'original.wav'
            with wave.open(str(original), 'wb') as output:
                output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                output.writeframes(b'\x00\x00' * 16000)
            for extension, codec in [('mp3', 'libmp3lame'), ('m4a', 'aac'), ('ogg', 'libvorbis'),
                                     ('mp4', 'aac'), ('flac', 'flac'), ('opus', 'libopus'), ('webm', 'libopus')]:
                with self.subTest(format=extension):
                    encoded = root / ('sample.' + extension)
                    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(original),
                                    '-c:a', codec, '-n', str(encoded)], check=True, capture_output=True)
                    self.assertGreater(len(decode_audio(str(encoded))), 0)
            self.assertEqual(len(decode_audio(str(original))), 16000)


if __name__ == '__main__':
    unittest.main()
