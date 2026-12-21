"""Fast offline GUI tests; no engine/model imports or inference."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('whisper_gui', ROOT / 'scripts' / 'gui.py')
gui = importlib.util.module_from_spec(SPEC)
if SPEC.origin and Path(SPEC.origin).exists():
    SPEC.loader.exec_module(gui)


class ConfigTests(unittest.TestCase):
    def test_config_serializes_controls_without_mutating_defaults(self):
        self.assertTrue(hasattr(gui, 'build_job_config'), 'GUI config helper is missing')
        base = {'vad_parameters': {'threshold': 0.35}, 'word_timestamps': True}
        config = gui.build_job_config(base, model='large-v3', language='auto',
                                      beam_size='8', compute_type='float16',
                                      condition_on_previous_text=True,
                                      preprocessing='denoise', second_pass=True,
                                      vocabulary_file='vocabulary/domain.json')
        value = json.loads(json.dumps(config))
        self.assertIsNone(value['language'])
        self.assertEqual(value['beam_size'], 8)
        self.assertEqual(value['device'], 'cuda')
        self.assertEqual(value['compute_type'], 'float16')
        self.assertEqual(value['preprocessing'], 'denoise')
        self.assertTrue(value['second_pass'])
        self.assertTrue(value['condition_on_previous_text'])
        self.assertEqual(value['vocabulary_file'], 'vocabulary/domain.json')
        config['vad_parameters']['threshold'] = 1
        self.assertEqual(base['vad_parameters']['threshold'], 0.35)
        self.assertNotIn('language', base)


class CommandTests(unittest.TestCase):
    def test_cooperative_cancel_path_is_a_separate_argument(self):
        self.assertIn('cancel_file', __import__('inspect').signature(gui.build_command).parameters,
                      'Cooperative cancellation argument missing')
        command = gui.build_command(ROOT, ['x.wav'], config='job.json', cancel_file='temp/cancel_1.flag')
        self.assertEqual(command[-3:], ['--cancel-file', 'temp/cancel_1.flag', '--events'])

    def test_cli_arguments_are_separate_paths_and_review_modes(self):
        self.assertTrue(hasattr(gui, 'build_command'), 'CLI command builder is missing')
        prefix = [str(ROOT / '.venv' / 'Scripts' / 'python.exe'), '-u', str(ROOT / 'transcribe.py')]
        self.assertEqual(gui.build_command(ROOT, ['a b.wav', 'c.mp4'], config='job config.json'),
                         prefix + ['a b.wav', 'c.mp4', '--config', 'job config.json', '--events'])
        self.assertEqual(gui.build_command(ROOT, review_run='output/run', segments=[0, 2]),
                         prefix + ['--review-run', 'output/run', '--segments', '0,2', '--events'])
        self.assertEqual(gui.build_command(ROOT, review_run='output/run', apply_review='review.json'),
                         prefix + ['--review-run', 'output/run', '--apply-review', 'review.json', '--events'])
        with self.assertRaises(ValueError):
            gui.build_command(ROOT, review_run='run', segments=[], apply_review='review.json')
        with self.assertRaises(ValueError):
            gui.build_command(ROOT, [], config='x.json')


class EventTests(unittest.TestCase):
    def test_json_lines_ignore_noise_and_reject_bad_events(self):
        self.assertTrue(hasattr(gui, 'parse_event'), 'Event parser is missing')
        self.assertIsNone(gui.parse_event('Loading model...'))
        self.assertIsNone(gui.parse_event('{bad'))
        self.assertIsNone(gui.parse_event('[]'))
        self.assertIsNone(gui.parse_event('{"event":"progress","percent":"oops"}'))
        self.assertIsNone(gui.parse_event('{"event":"unknown"}'))
        self.assertIsNone(gui.parse_event('{"event":"complete","file":"a"}'))
        event = gui.parse_event(json.dumps({'event': 'progress', 'file': 'a.wav',
                                          'stage': 'decode', 'percent': 23.5, 'message': 'hi'}))
        self.assertEqual(event['percent'], 23.5)
        self.assertIsNone(gui.parse_event('{"event":"progress","file":"a","percent":NaN}'))
        self.assertEqual(gui.parse_event('{"event":"complete","file":"a","output_dir":"run"}')['output_dir'], 'run')
        self.assertEqual(gui.parse_event('{"event":"error","file":"a","message":"bad"}')['message'], 'bad')


class ReviewTests(unittest.TestCase):
    def test_review_decision_keeps_literal_text_and_string_id(self):
        self.assertTrue(hasattr(gui, 'review_decision'), 'Review serializer is missing')
        value = json.loads(json.dumps(gui.review_decision(2, '  Hallo dunia!\n', True)))
        self.assertEqual(value, {'2': {'text': '  Hallo dunia!\n', 'resolved': True}})
        self.assertEqual(gui.review_decision(0, '', False), {'0': {'text': '', 'resolved': False}})
        with self.assertRaises(ValueError):
            gui.review_decision(-1, 'bad', True)


class TkTests(unittest.TestCase):
    def setUp(self):
        import gc
        gc.collect()
        self.assertTrue(hasattr(gui, 'WhisperApp'), 'Tk desktop app is missing')
        import tkinter as tk
        self.window = tk.Tk()
        self.window.withdraw()
        self.scratch = tempfile.TemporaryDirectory(dir=ROOT / 'temp')
        self.addCleanup(self.scratch.cleanup)
        self.addCleanup(self.window.destroy)
        self.app = gui.WhisperApp(self.window, Path(self.scratch.name))
        self.window.update_idletasks()
        self.addCleanup(self.cleanup_app)

    def cleanup_app(self):
        import gc
        if self.app.process is not None and self.app.process.poll() is None:
            self.app._terminate_tree(self.app.process)
        for thread in (self.app.worker_thread, self.app.cancel_thread):
            if thread:
                thread.join(timeout=5)
        if self.app.poll_after is not None:
            self.window.after_cancel(self.app.poll_after)
            self.app.poll_after = None
        # Tk variables from earlier test windows must be finalized on this thread.
        self.window.update_idletasks()
        gc.collect()

    def test_category_vocabulary_terms_remain_visible_and_survive_editor_save(self):
        path = Path(self.scratch.name) / 'history.json'
        path.write_text(json.dumps({'initial_prompt': '', 'hotwords': ['nggih'],
                                   'categories': {'historical': ['Mataram Islam'], 'places': ['Yogyakarta']}}), encoding='utf-8')
        self.app.load_vocabulary(path)
        self.assertIn('Mataram Islam', self.app.hotwords_text.get('1.0', 'end-1c'))
        self.assertIn('Yogyakarta', self.app.hotwords_text.get('1.0', 'end-1c'))
        self.app.save_vocabulary(path)
        self.assertIn('Mataram Islam', json.loads(path.read_text(encoding='utf-8'))['hotwords'])

    def test_vocabulary_save_load_and_disable(self):
        self.assertTrue(hasattr(self.app, 'save_vocabulary'), 'Vocabulary persistence missing')
        path = Path(self.scratch.name) / 'vocabulary' / 'domain.json'
        self.app.prompt_text.insert('1.0', 'Indonesian lecture.')
        self.app.hotwords_text.insert('1.0', 'Jakarta\n\nCTranslate2\n')
        self.app.save_vocabulary(path)
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')),
                         {'initial_prompt': 'Indonesian lecture.', 'hotwords': ['Jakarta', 'CTranslate2']})
        self.app.clear_vocabulary()
        self.assertIsNone(self.app.vocabulary_path)
        self.app.load_vocabulary(path)
        self.assertEqual(self.app.vocabulary_path, path.resolve())
        self.assertEqual(self.app.hotwords_text.get('1.0', 'end-1c'), 'Jakarta\nCTranslate2')

    def test_run_review_load_candidates_and_cli_save_export(self):
        self.assertTrue(hasattr(self.app, 'load_run'), 'Run review missing')
        run = Path(self.scratch.name) / 'output' / 'run'
        run.mkdir(parents=True)
        metadata = {'segments': [{'id': 2, 'start': 1.5, 'end': 3.2, 'text': 'raw words',
                                  'flags': ['low_confidence'], 'alternatives': [{'text': 'candidate words', 'config': {'beam_size': 8}}],
                                  'review_text': 'human words', 'review_resolved': True}]}
        (run / 'transcription_metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
        (run / 'formatted_transcript.txt').write_text('human words', encoding='utf-8')
        self.app.load_run(run)
        self.assertEqual(self.app.tree.get_children(), ('2',))
        self.app.tree.selection_set('2')
        self.app.select_segment()
        self.assertIn('raw words', self.app.candidates.get('1.0', 'end'))
        self.assertIn('candidate words', self.app.candidates.get('1.0', 'end'))
        self.assertEqual(self.app.review_text.get('1.0', 'end-1c'), 'human words')
        self.assertTrue(self.app.resolved.get())
        launched = []
        self.app.launch = lambda command, **kwargs: launched.append((command, kwargs))
        self.app.review_text.delete('1.0', 'end')
        self.app.review_text.insert('1.0', 'manual correction')
        self.app.save_review()
        command = launched[0][0]
        review_path = Path(command[command.index('--apply-review') + 1])
        self.assertEqual(json.loads(review_path.read_text(encoding='utf-8')),
                         {'2': {'text': 'manual correction', 'resolved': True}})
        self.app.retranscribe()
        self.assertIn('--segments', launched[1][0])
        self.assertEqual(launched[1][0][launched[1][0].index('--segments') + 1], '2')
        exported = Path(self.scratch.name) / 'copy.txt'
        self.app.export_result('formatted_transcript.txt', exported)
        self.assertEqual(exported.read_text(encoding='utf-8'), 'human words')
        self.assertEqual(json.loads((run / 'transcription_metadata.json').read_text(encoding='utf-8')), metadata)

    def test_batch_config_is_written_and_incomplete_model_rejected(self):
        self.assertTrue(hasattr(self.app, 'start_batch'), 'Batch launch missing')
        root = Path(self.scratch.name)
        audio = root / 'audio file.wav'
        audio.write_bytes(b'test path only; no inference')
        self.app.add_paths([audio])
        launched, errors = [], []
        self.app.launch = lambda command, **kwargs: launched.append((command, kwargs))
        self.app.show_error = lambda message: errors.append(str(message))
        self.app.start_batch()
        self.assertEqual(launched, [])
        self.assertIn('installed', errors[-1])
        model = root / 'models' / 'large-v3'
        model.mkdir(parents=True)
        for filename in ('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.json'):
            (model / filename).write_text('fixture', encoding='utf-8')
        self.app.options['language'].set('auto')
        self.app.start_batch()
        command = launched[0][0]
        path = Path(command[command.index('--config') + 1])
        config = json.loads(path.read_text(encoding='utf-8'))
        self.assertIsNone(config['language'])
        self.assertTrue(config['word_timestamps'])
        self.assertEqual(config['vad_parameters']['threshold'], 0.35)
        self.assertIn(str(audio), command)

    def test_background_process_streams_events_finishes_and_loads_run(self):
        self.assertTrue(hasattr(self.app, 'launch'), 'Background subprocess runner missing')
        import sys
        import time
        run = Path(self.scratch.name) / 'output' / 'fixture'
        run.mkdir(parents=True)
        (run / 'transcription_metadata.json').write_text('{"segments":[]}', encoding='utf-8')
        events = [dict(event='progress', file='a.wav', stage='transcribe', percent=40, message='fixture progress'),
                  dict(event='complete', file='a.wav', output_dir=str(run))]
        script = 'import json; print("fixture log", flush=True); ' + '; '.join('print(' + repr(json.dumps(event)) + ', flush=True)' for event in events)
        self.app.launch([sys.executable, '-u', '-c', script])
        self.assertTrue(self.app.active)
        self.assertFalse(self.app.cancel_file.exists())
        deadline = time.monotonic() + 5
        while self.app.active and time.monotonic() < deadline:
            self.window.update()
            time.sleep(0.01)
        self.assertFalse(self.app.active)
        self.assertIsNone(self.app.process)
        self.assertEqual(self.app.run_dir, run.resolve())
        self.assertIn('Finished', self.app.status.get())
        self.assertGreater(self.app.elapsed, 0)
        self.assertIn('fixture log', self.app.log.get('1.0', 'end'))
        self.assertIn('fixture progress', self.app.log.get('1.0', 'end'))
        self.assertFalse(self.app.cancel_file.exists())
        self.assertEqual(str(self.app.cancel_button['state']), 'disabled')

    def test_cancel_creates_flag_and_cleans_only_own_child_temp(self):
        self.assertTrue(hasattr(self.app, 'cancel_job'), 'Cooperative cancellation missing')
        import sys
        import time
        root = Path(self.scratch.name)
        temp = root / 'temp'
        temp.mkdir()
        other = temp / 'job_999999_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        other.mkdir()
        (other / 'keep.txt').write_text('not ours', encoding='utf-8')
        output = root / 'completed.txt'
        output.write_text('preserve', encoding='utf-8')
        ready = root / 'ready.txt'
        script = '''import os,sys,time,uuid
from pathlib import Path
flag=Path(sys.argv[sys.argv.index('--cancel-file')+1])
job=flag.parent / ('job_'+str(os.getpid())+'_'+uuid.uuid4().hex)
job.mkdir()
Path('ready.txt').write_text(str(job))
while not flag.exists():
    time.sleep(.01)
time.sleep(.1)
sys.exit(130)
'''
        self.app.launch([sys.executable, '-u', '-c', script])
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            self.window.update()
            time.sleep(.01)
        self.assertTrue(ready.exists())
        own_job = Path(ready.read_text())
        self.app.cancel_job()
        self.assertTrue(self.app.cancel_file.exists())
        while self.app.active and time.monotonic() < deadline:
            self.window.update()
            time.sleep(.01)
        self.assertFalse(self.app.active)
        self.assertIn('Cancelled', self.app.status.get())
        self.assertFalse(self.app.cancel_file.exists())
        self.assertFalse(own_job.exists())
        self.assertTrue((other / 'keep.txt').exists())
        self.assertEqual(output.read_text(), 'preserve')

    def test_close_confirms_only_for_active_job(self):
        self.assertTrue(hasattr(self.app, 'on_close'), 'Close handler missing')
        from unittest.mock import patch
        with patch.object(gui.messagebox, 'askyesno', return_value=False) as confirm, patch.object(self.window, 'destroy') as destroy:
            self.app.on_close()
            confirm.assert_not_called()
            destroy.assert_called_once()
        self.app.active = True
        with patch.object(gui.messagebox, 'askyesno', return_value=False), patch.object(self.window, 'destroy') as destroy:
            self.app.on_close()
            self.assertFalse(self.app.closing)
            destroy.assert_not_called()
        with patch.object(gui.messagebox, 'askyesno', return_value=True), patch.object(self.app, 'cancel_job') as cancel, patch.object(self.window, 'destroy') as destroy:
            self.app.on_close()
            self.assertTrue(self.app.closing)
            cancel.assert_called_once()
            destroy.assert_not_called()
        self.app.active = False

    def test_cancel_after_worker_exit_does_not_leave_a_flag(self):
        import sys
        self.app.launch([sys.executable, '-c', 'pass'])
        self.assertTrue(self.app.job_finished.wait(5))
        self.app.cancel_job()
        self.assertFalse(self.app.cancel_file.exists(), 'Late Cancel must not recreate a cleaned-up flag')
        self.window.update()
        if self.app.active:
            self.app._drain_events()

    def test_force_cancel_stops_own_windows_child_tree(self):
        import sys
        import time
        self.app.cancel_grace_seconds = .15
        ready = Path(self.scratch.name) / 'ready.txt'
        script = '''import subprocess,sys,time
from pathlib import Path
child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)'])
Path('ready.txt').write_text(str(child.pid))
time.sleep(20)
'''
        self.app.launch([sys.executable, '-u', '-c', script])
        deadline = time.monotonic() + 6
        while not ready.exists() and time.monotonic() < deadline:
            self.window.update()
            time.sleep(.01)
        self.assertTrue(ready.exists())
        self.app.cancel_job()
        while self.app.active and time.monotonic() < deadline:
            self.window.update()
            time.sleep(.01)
        self.assertFalse(self.app.active, 'Own child tree should stop after fallback')
        self.assertIn('timed out', self.app.log.get('1.0', 'end'))
        self.assertIn('Cancelled', self.app.status.get())

    def test_process_spawn_failure_returns_to_idle_with_error(self):
        self.app.launch([str(Path(self.scratch.name) / 'missing.exe')])
        import time
        deadline = time.monotonic() + 4
        while self.app.active and time.monotonic() < deadline:
            self.window.update()
            time.sleep(.01)
        self.assertFalse(self.app.active)
        self.assertIn('errors', self.app.status.get())
        self.assertIn('Process error', self.app.log.get('1.0', 'end'))
        self.assertFalse(self.app.cancel_file.exists())

    def test_layout_idle_controls_and_batch_add_remove(self):
        self.assertFalse(self.app.active)
        self.assertIsNone(self.app.process)
        self.assertEqual(self.app.options['language'].get(), 'id')
        self.assertEqual(self.app.options['model'].get(), 'large-v3')
        self.assertEqual(self.app.notebook.index('end'), 3)
        self.assertTrue(self.app.start_button.winfo_exists())
        self.assertEqual(str(self.app.cancel_button['state']), 'disabled')
        self.app.add_paths(['a b.wav', 'b.mp4', 'a b.wav'])
        self.assertEqual(self.app.file_list.size(), 2)
        self.app.file_list.selection_set(0)
        self.app.remove_files()
        self.assertEqual(self.app.file_list.get(0), str(Path('b.mp4').resolve()))


@unittest.skipUnless(os.name == 'nt', 'Windows native launcher')
class LauncherTests(unittest.TestCase):
    def test_native_batch_launcher_opens_and_closes_idle_window(self):
        launcher = ROOT / 'Open-Whisper.bat'
        self.assertTrue(launcher.is_file(), 'GUI launcher missing')
        import ctypes
        from ctypes import wintypes
        import subprocess
        import time
        user = ctypes.WinDLL('user32', use_last_error=True)
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        user.EnumWindows.argtypes = (callback_type, wintypes.LPARAM)
        user.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
        user.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
        user.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        process = subprocess.Popen([os.environ.get('COMSPEC', r'C:\Windows\System32\cmd.exe'), '/d', '/c', str(launcher)],
                                   cwd=ROOT.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        windows = []
        try:
            deadline = time.monotonic() + 8
            while not windows and process.poll() is None and time.monotonic() < deadline:
                pids = gui.process_tree_pids(process.pid)
                @callback_type
                def inspect(hwnd, unused):
                    pid = wintypes.DWORD()
                    user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                    text = ctypes.create_unicode_buffer(512)
                    user.GetWindowTextW(hwnd, text, len(text))
                    if pid.value in pids and text.value.startswith('Whisper'):
                        windows.append(hwnd)
                    return True
                user.EnumWindows(inspect, 0)
                time.sleep(.05)
            self.assertTrue(windows, 'No native Whisper window appeared')
            user.PostMessageW(windows[0], 0x0010, 0, 0)
            self.assertEqual(process.wait(timeout=5), 0)
        finally:
            if process.poll() is None:
                gui.WhisperApp._terminate_tree(process)
                process.wait(timeout=5)
            if process.stdout:
                process.stdout.close()


if __name__ == '__main__':
    unittest.main()
