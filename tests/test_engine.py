import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_defaults_match_accuracy_baseline_and_reject_invalid_values(self):
        self.assertIsNotNone(importlib.util.find_spec('scripts.engine'), 'accuracy engine not implemented')
        from scripts.engine import load_config
        config = load_config()
        self.assertEqual(config['model'], 'large-v3')
        self.assertEqual(config['language'], 'id')
        self.assertEqual(config['compute_type'], 'int8_float16')
        self.assertEqual(config['temperature'], 0)
        self.assertTrue(config['word_timestamps'])
        self.assertFalse(config['condition_on_previous_text'])
        self.assertEqual(load_config(overrides={'device': 'cpu'})['compute_type'], 'int8')
        with self.assertRaises(ValueError):
            load_config(overrides={'beam_size': 0})
        with self.assertRaises(ValueError):
            load_config(overrides={'preprocessing': 'aggressive'})


class VocabularyTests(unittest.TestCase):
    def test_project_vocabulary_is_optional_and_never_appended_to_dialogue(self):
        from scripts import engine
        self.assertTrue(hasattr(engine, 'load_vocabulary'), 'vocabulary loading is not implemented')
        self.assertEqual(engine.load_vocabulary(None), {'initial_prompt': None, 'hotwords': None})
        with tempfile.TemporaryDirectory(dir=ROOT / 'temp') as directory:
            path = Path(directory) / 'vocab.json'
            path.write_text(json.dumps({'initial_prompt': 'Wawancara sejarah.', 'hotwords': ['nggih'],
                                        'categories': {'geographic': ['Yogyakarta'], 'names': ['Sutomo']}}))
            vocab = engine.load_vocabulary(path)
            self.assertEqual(vocab['initial_prompt'], 'Wawancara sejarah.')
            self.assertEqual(vocab['hotwords'], 'nggih, Yogyakarta, Sutomo')


class EnginePreflightTests(unittest.TestCase):
    def test_missing_source_and_precancel_do_not_load_model(self):
        from scripts import engine
        self.assertTrue(hasattr(engine, 'Transcriber'), 'transcription engine not implemented')
        import threading
        worker = engine.Transcriber(engine.load_config())
        with self.assertRaises(FileNotFoundError):
            worker.transcribe_file(ROOT / 'does-not-exist.wav')
        cancel = threading.Event()
        cancel.set()
        worker = engine.Transcriber(engine.load_config(), cancel_event=cancel)
        with self.assertRaises(engine.CancelledError):
            worker.transcribe_file(ROOT / 'demo/jfk.flac')
        self.assertIsNone(worker.model)


class OutputReviewTests(unittest.TestCase):
    def test_manual_review_preserves_raw_and_unknown_ids_do_not_modify_files(self):
        from scripts.engine import write_run, apply_review
        row = {'id': 0, 'start': 0.2, 'end': 1.2, 'text': 'nggih niku',
               'flags': ['low_word_probability'], 'words': [], 'alternatives': []}
        metadata = {'segments': [row], 'raw_segments': [dict(row)]}
        with tempfile.TemporaryDirectory(dir=ROOT / 'temp') as directory:
            output = write_run(Path(directory) / 'test_interview', metadata)
            expected = {'raw_transcript.txt', 'formatted_transcript.txt', 'subtitles.srt',
                        'transcription_metadata.json', 'uncertain_segments.txt'}
            self.assertEqual({path.name for path in output.iterdir()}, expected)
            raw_before = (output / 'raw_transcript.txt').read_bytes()
            apply_review(output, {'0': {'text': 'nggih niku.', 'resolved': True}})
            self.assertEqual((output / 'raw_transcript.txt').read_bytes(), raw_before)
            self.assertIn('nggih niku.', (output / 'formatted_transcript.txt').read_text(encoding='utf-8').lower())
            metadata_before = (output / 'transcription_metadata.json').read_bytes()
            with self.assertRaises(ValueError):
                apply_review(output, {'999': {'text': 'bad', 'resolved': True}})
            self.assertEqual((output / 'transcription_metadata.json').read_bytes(), metadata_before)


if __name__ == '__main__':
    unittest.main()
