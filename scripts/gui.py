"""Standalone offline Tk desktop client for the project's JSON-lines CLI."""
from copy import deepcopy
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = {
    'model': 'large-v3', 'device': 'cuda', 'compute_type': 'int8_float16',
    'language': 'id', 'beam_size': 5, 'temperature': 0.0,
    'word_timestamps': True, 'vad_filter': True,
    'vad_parameters': {'threshold': 0.35, 'min_silence_duration_ms': 1000,
                       'speech_pad_ms': 400},
    'condition_on_previous_text': False, 'preprocessing': 'none',
    'second_pass': False, 'vocabulary_file': None, 'max_second_pass_segments': 20,
}


def build_job_config(defaults=None, **controls):
    """Convert UI values into a new JSON-serializable CLI config."""
    config = deepcopy(DEFAULT_CONFIG)
    config.update(deepcopy(defaults or {}))
    config.update(controls)
    if config['language'] == 'auto':
        config['language'] = None
    config['beam_size'] = int(config['beam_size'])
    if config['beam_size'] not in (5, 8, 10):
        raise ValueError('Beam size must be 5, 8, or 10.')
    if config['language'] not in (None, 'id', 'en', 'jv', 'de'):
        raise ValueError('Choose id, en, jv, de, or auto.')
    if config['compute_type'] not in ('int8_float16', 'float16', 'int8'):
        raise ValueError('Unsupported compute type.')
    if config['preprocessing'] not in ('none', 'normalize', 'denoise', 'enhance'):
        raise ValueError('Unsupported preprocessing mode.')
    config['vocabulary_file'] = str(config['vocabulary_file']) if config['vocabulary_file'] else None
    return config


def build_command(root, files=(), *, config=None, review_run=None,
                  segments=None, apply_review=None, cancel_file=None):
    """Build an argv list, never a shell command; preserve paths with spaces."""
    root = Path(root)
    command = [str(root / '.venv' / 'Scripts' / 'python.exe'), '-u', str(root / 'transcribe.py')]
    if review_run is not None:
        if ((segments is not None) == (apply_review is not None)
                or (segments is not None and not segments) or files or config):
            raise ValueError('Choose selected segments OR a review decision file.')
        command += ['--review-run', str(review_run)]
        if segments:
            command += ['--segments', ','.join(str(int(value)) for value in segments)]
        else:
            command += ['--apply-review', str(apply_review)]
    else:
        if not files or not config or segments is not None or apply_review:
            raise ValueError('Select files and a job config.')
        command += [str(path) for path in files] + ['--config', str(config)]
    if cancel_file is not None:
        command += ['--cancel-file', str(cancel_file)]
    return command + ['--events']


def parse_event(line):
    """Return a validated event or None for ordinary stderr/stdout log lines."""
    import math
    try:
        value = json.loads(line)
        if not isinstance(value, dict) or not isinstance(value.get('file'), str):
            return None
        kind = value.get('event')
        if kind == 'progress':
            percent = float(value['percent'])
            if not math.isfinite(percent):
                return None
            value['percent'] = max(0.0, min(100.0, percent))
        elif kind == 'complete':
            if not isinstance(value.get('output_dir'), str):
                return None
        elif kind == 'error':
            if not isinstance(value.get('message'), str):
                return None
        else:
            return None
        return value
    except (ValueError, TypeError, KeyError):
        return None


def review_decision(segment_id, text, resolved):
    """One human decision; no automatic vocabulary/transcript rewriting."""
    segment_id = int(segment_id)
    if segment_id < 0 or not isinstance(text, str) or not isinstance(resolved, bool):
        raise ValueError('Invalid review decision.')
    return {str(segment_id): {'text': text, 'resolved': resolved}}


def process_tree_pids(root_pid):
    """Read this Windows child tree, including venv's Python redirector child."""
    result = {root_pid}
    if os.name != 'nt':
        return result
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD),
                    ('th32ProcessID', wintypes.DWORD), ('th32DefaultHeapID', ctypes.c_size_t),
                    ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                    ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', wintypes.LONG),
                    ('dwFlags', wintypes.DWORD), ('szExeFile', wintypes.WCHAR * 260)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = (wintypes.HANDLE, ctypes.POINTER(Entry))
    kernel.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(Entry))
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.CreateToolhelp32Snapshot(2, 0)
    if handle == ctypes.c_void_p(-1).value:
        return result
    try:
        entry = Entry()
        entry.dwSize = ctypes.sizeof(entry)
        parents = {}
        valid = kernel.Process32FirstW(handle, ctypes.byref(entry))
        while valid:
            parents[entry.th32ProcessID] = entry.th32ParentProcessID
            valid = kernel.Process32NextW(handle, ctypes.byref(entry))
        while True:
            children = {pid for pid, parent in parents.items() if parent in result}
            if children <= result:
                return result
            result.update(children)
    finally:
        kernel.CloseHandle(handle)


class WhisperApp:
    """All Tk access stays on the main thread; workers only publish queue data."""

    def __init__(self, window, root=ROOT):
        self.window, self.root = window, Path(root)
        self.active = False
        self.process = None
        self.events = queue.Queue()
        self.cancel_event = threading.Event()
        self.cancel_lock = threading.Lock()
        self.worker_thread = None
        self.cancel_thread = None
        self.poll_after = None
        self.cancel_file = None
        self.started = None
        self.elapsed = 0.0
        self.run_dir = None
        self.rows = {}
        self.vocabulary_path = None
        self.pending_files = []
        self.completed_runs = []
        self.had_errors = False
        self.closing = False
        self.refresh_run = None
        self.defaults = deepcopy(DEFAULT_CONFIG)
        try:
            defaults = json.loads((self.root / 'config' / 'default.json').read_text(encoding='utf-8'))
            if isinstance(defaults, dict):
                self.defaults.update(defaults)
        except (OSError, ValueError):
            pass
        window.title('Whisper — Offline transcription & review')
        window.geometry('1120x800')
        window.minsize(840, 620)
        self.options = {}
        for key in ('model', 'language', 'beam_size', 'compute_type', 'preprocessing'):
            value = self.defaults[key]
            self.options[key] = tk.StringVar(window, 'auto' if value is None else str(value))
        for key in ('condition_on_previous_text', 'second_pass'):
            self.options[key] = tk.BooleanVar(window, bool(self.defaults[key]))
        self.status = tk.StringVar(window, 'Ready — no job running. Everything stays on this computer.')
        self.timer = tk.StringVar(window, 'Elapsed: 0.0 s')
        self.vocab_label = tk.StringVar(window, 'No vocabulary selected')
        self.run_label = tk.StringVar(window, 'No run loaded')
        self.resolved = tk.BooleanVar(window, False)
        self.notebook = ttk.Notebook(window)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=8)
        self.batch_tab = ttk.Frame(self.notebook, padding=10)
        self.vocab_tab = ttk.Frame(self.notebook, padding=10)
        self.review_tab = ttk.Frame(self.notebook, padding=10)
        for frame, label in ((self.batch_tab, 'Transcribe'), (self.vocab_tab, 'Vocabulary'), (self.review_tab, 'Review & export')):
            self.notebook.add(frame, text=label)
        self._batch_layout()
        self._vocabulary_layout()
        self._review_layout()
        footer = ttk.Frame(window, padding=(10, 0, 10, 8))
        footer.pack(fill='x')
        ttk.Label(footer, textvariable=self.status, wraplength=950).pack(anchor='w')
        ttk.Label(footer, textvariable=self.timer).pack(anchor='e')
        window.protocol('WM_DELETE_WINDOW', self.on_close)

    def on_close(self):
        if not self.active:
            self.window.destroy()
            return
        if self.closing:
            return
        if messagebox.askyesno('Stop active job?', 'Cancel the active job and close? Completed outputs will be preserved.', parent=self.window):
            self.closing = True
            self.cancel_job()

    def _batch_layout(self):
        tab = self.batch_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(1, weight=1)
        tab.rowconfigure(5, weight=2)
        bar = ttk.Frame(tab)
        bar.grid(row=0, column=0, sticky='ew', pady=(0, 5))
        ttk.Button(bar, text='Add files…', command=lambda: self.add_paths(filedialog.askopenfilenames(
            parent=self.window, title='Add audio or video', filetypes=[('Audio / video', '*.wav *.mp3 *.m4a *.flac *.ogg *.opus *.mp4 *.mkv *.webm'), ('All files', '*.*')]))).pack(side='left')
        ttk.Button(bar, text='Remove selected', command=self.remove_files).pack(side='left', padx=5)
        ttk.Label(bar, text='Batch queue · completed files keep their output if cancelled').pack(side='left', padx=8)
        files = ttk.Frame(tab)
        files.grid(row=1, column=0, sticky='nsew')
        self.file_list = tk.Listbox(files, selectmode='extended', height=5, exportselection=False)
        scroll = ttk.Scrollbar(files, orient='vertical', command=self.file_list.yview)
        self.file_list.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.file_list.pack(fill='both', expand=True)
        settings = ttk.LabelFrame(tab, text='Transcription settings', padding=8)
        settings.grid(row=2, column=0, sticky='ew', pady=8)
        definitions = [('Model (installed locally)', 'model', self.installed_models()),
                       ('Language', 'language', ('id', 'en', 'jv', 'de', 'auto')),
                       ('Beam size', 'beam_size', ('5', '8', '10')),
                       ('Compute precision', 'compute_type', ('int8_float16', 'float16', 'int8')),
                       ('Preprocessing', 'preprocessing', ('none', 'normalize', 'denoise', 'enhance'))]
        for index, (label, key, choices) in enumerate(definitions):
            row, col = divmod(index, 3)
            cell = ttk.Frame(settings)
            cell.grid(row=row, column=col, sticky='ew', padx=5, pady=4)
            settings.columnconfigure(col, weight=1)
            ttk.Label(cell, text=label).pack(anchor='w')
            combo = ttk.Combobox(cell, textvariable=self.options[key], values=choices,
                                 state='normal' if key == 'model' else 'readonly', width=22)
            combo.pack(fill='x')
        checks = ttk.Frame(settings)
        checks.grid(row=2, column=0, columnspan=3, sticky='w', pady=(5, 0))
        ttk.Checkbutton(checks, text='Condition on previous text', variable=self.options['condition_on_previous_text']).pack(side='left')
        ttk.Checkbutton(checks, text='Second pass on flagged segments', variable=self.options['second_pass']).pack(side='left', padx=12)
        ttk.Label(settings, text='CUDA · word timestamps · VAD enabled · temperature 0 · local models only').grid(row=3, column=0, columnspan=3, sticky='w', padx=5, pady=4)
        actions = ttk.Frame(tab)
        actions.grid(row=3, column=0, sticky='ew')
        self.start_button = ttk.Button(actions, text='Start batch', command=lambda: self.start_batch())
        self.start_button.pack(side='left')
        self.cancel_button = ttk.Button(actions, text='Cancel job', state='disabled', command=lambda: self.cancel_job())
        self.cancel_button.pack(side='left', padx=8)
        self.progress = ttk.Progressbar(tab, maximum=100, mode='determinate')
        self.progress.grid(row=4, column=0, sticky='ew', pady=8)
        self.log = ScrolledText(tab, height=8, wrap='word', state='disabled', font=('Consolas', 10))
        self.log.grid(row=5, column=0, sticky='nsew')

    def _vocabulary_layout(self):
        tab = self.vocab_tab
        ttk.Label(tab, text='Optional context only — vocabulary is never mechanically appended to transcripts.').pack(anchor='w')
        ttk.Label(tab, text='Initial prompt').pack(anchor='w', pady=(12, 2))
        self.prompt_text = ScrolledText(tab, height=5, wrap='word')
        self.prompt_text.pack(fill='both', expand=True)
        ttk.Label(tab, text='Hotwords — one term per line').pack(anchor='w', pady=(10, 2))
        self.hotwords_text = ScrolledText(tab, height=7, wrap='word')
        self.hotwords_text.pack(fill='both', expand=True)
        bar = ttk.Frame(tab)
        bar.pack(fill='x', pady=8)
        ttk.Button(bar, text='Load vocabulary…', command=lambda: self.load_vocabulary()).pack(side='left')
        ttk.Button(bar, text='Save & use vocabulary…', command=lambda: self.save_vocabulary()).pack(side='left', padx=8)
        ttk.Button(bar, text='Disable vocabulary', command=lambda: self.clear_vocabulary()).pack(side='left')
        ttk.Label(tab, textvariable=self.vocab_label, wraplength=900).pack(anchor='w')
        ttk.Label(tab, text='Save editor changes before starting a batch. Files are stored under vocabulary by default.').pack(anchor='w', pady=5)

    def _review_layout(self):
        tab = self.review_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=2)
        tab.rowconfigure(4, weight=1)
        tab.rowconfigure(6, weight=1)
        bar = ttk.Frame(tab)
        bar.grid(row=0, column=0, sticky='ew')
        for label, callback in [('Select existing run…', lambda: self.browse_run()), ('Open output folder', lambda: self.open_output()), ('Export TXT…', lambda: self.export_result('formatted_transcript.txt')), ('Export SRT…', lambda: self.export_result('subtitles.srt'))]:
            ttk.Button(bar, text=label, command=callback).pack(side='left', padx=(0, 6))
        ttk.Label(tab, textvariable=self.run_label, wraplength=980).grid(row=1, column=0, sticky='w', pady=6)
        holder = ttk.Frame(tab)
        holder.grid(row=2, column=0, sticky='nsew')
        self.tree = ttk.Treeview(holder, columns=('id', 'start', 'end', 'flags', 'text'), show='headings', selectmode='extended', height=7)
        for name, width in [('id', 45), ('start', 80), ('end', 80), ('flags', 170), ('text', 520)]:
            self.tree.heading(name, text=name.title())
            self.tree.column(name, width=width, stretch=name in ('flags', 'text'))
        scrollbar = ttk.Scrollbar(holder, orient='vertical', command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        self.tree.pack(fill='both', expand=True)
        self.tree.bind('<<TreeviewSelect>>', lambda event: self.select_segment())
        ttk.Label(tab, text='Original / candidate transcriptions (read-only; select one segment to edit)').grid(row=3, column=0, sticky='w', pady=(7, 2))
        self.candidates = ScrolledText(tab, height=5, wrap='word', state='disabled')
        self.candidates.grid(row=4, column=0, sticky='nsew')
        ttk.Label(tab, text='Human review text — raw transcript is preserved').grid(row=5, column=0, sticky='w', pady=(7, 2))
        self.review_text = ScrolledText(tab, height=4, wrap='word')
        self.review_text.grid(row=6, column=0, sticky='nsew')
        actions = ttk.Frame(tab)
        actions.grid(row=7, column=0, sticky='ew', pady=6)
        ttk.Checkbutton(actions, text='Resolved', variable=self.resolved).pack(side='left')
        self.save_review_button = ttk.Button(actions, text='Save selected human review', command=lambda: self.save_review())
        self.save_review_button.pack(side='left', padx=8)
        self.retranscribe_button = ttk.Button(actions, text='Retranscribe selected segment(s)', command=lambda: self.retranscribe())
        self.retranscribe_button.pack(side='left')
        ttk.Label(tab, text='Retranscription adds candidates only. Saving human review applies your decision through the CLI.').grid(row=8, column=0, sticky='w')

    def installed_models(self):
        return sorted(path.name for path in (self.root / 'models').glob('*')
                      if path.is_dir() and all((path / name).is_file() for name in ('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.json')))

    def add_paths(self, paths):
        existing = set(self.file_list.get(0, 'end'))
        for path in paths:
            path = str(Path(path).resolve())
            if path not in existing:
                self.file_list.insert('end', path)
                existing.add(path)

    def remove_files(self):
        for index in reversed(self.file_list.curselection()):
            self.file_list.delete(index)

    def show_error(self, message):
        self.status.set(str(message))
        messagebox.showerror('Whisper', str(message), parent=self.window)

    def save_vocabulary(self, path=None):
        directory = self.root / 'vocabulary'
        try:
            directory.mkdir(parents=True, exist_ok=True)
            if path is None:
                path = filedialog.asksaveasfilename(parent=self.window, title='Save vocabulary',
                    initialdir=str(directory), defaultextension='.json', filetypes=[('Vocabulary JSON', '*.json')])
            if not path:
                return
            path = Path(path).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            value = {'initial_prompt': self.prompt_text.get('1.0', 'end-1c'),
                     'hotwords': [line.strip() for line in self.hotwords_text.get('1.0', 'end-1c').splitlines() if line.strip()]}
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            self.vocabulary_path = path
            self.vocab_label.set(f'Using vocabulary: {path}')
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def load_vocabulary(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(parent=self.window, title='Load vocabulary',
                initialdir=str(self.root / 'vocabulary'), filetypes=[('Vocabulary JSON', '*.json')])
        if not path:
            return
        try:
            path = Path(path).resolve()
            value = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(value, dict) or not isinstance(value.get('initial_prompt', ''), str) or not isinstance(value.get('hotwords', []), list) or not all(isinstance(word, str) for word in value.get('hotwords', [])):
                raise ValueError('Vocabulary must contain initial_prompt text and a hotwords list of text.')
            self.prompt_text.delete('1.0', 'end')
            self.prompt_text.insert('1.0', value.get('initial_prompt', ''))
            self.hotwords_text.delete('1.0', 'end')
            terms = list(value.get('hotwords', []))
            categories = value.get('categories', {})
            if not isinstance(categories, dict):
                raise ValueError('Vocabulary categories must be an object of term lists.')
            for category in categories.values():
                if not isinstance(category, list) or not all(isinstance(term, str) for term in category):
                    raise ValueError('Vocabulary categories must contain lists of text terms.')
                terms.extend(category)
            terms = list(dict.fromkeys(terms))
            self.hotwords_text.insert('1.0', '\n'.join(terms))
            self.vocabulary_path = path
            self.vocab_label.set(f'Using vocabulary: {path}')
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def clear_vocabulary(self):
        self.vocabulary_path = None
        self.vocab_label.set('No vocabulary selected (editor contents are not used)')

    def start_batch(self):
        if self.active:
            return
        try:
            files = list(self.file_list.get(0, 'end'))
            if not files:
                raise ValueError('Add at least one audio/video file.')
            missing = [path for path in files if not Path(path).is_file()]
            if missing:
                raise ValueError('Input file missing: ' + missing[0])
            model = self.options['model'].get()
            if model not in self.installed_models():
                raise ValueError(f'Model {model!r} is not completely installed under models. Select an installed local model; no download will be attempted.')
            config = build_job_config(self.defaults, **{key: value.get() for key, value in self.options.items()}, vocabulary_file=self.vocabulary_path)
            if self.vocabulary_path and not self.vocabulary_path.is_file():
                raise ValueError('Selected vocabulary file no longer exists.')
            path = self._write_temp_json('gui_config', config)
            self.pending_files = files
            self.launch(build_command(self.root, files, config=path), owned_files=[path])
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def browse_run(self):
        if self.active:
            return
        path = filedialog.askdirectory(parent=self.window, title='Select a transcription run folder', initialdir=str(self.root / 'output'))
        if path:
            self.load_run(path)

    def load_run(self, directory):
        try:
            directory = Path(directory).resolve()
            metadata = json.loads((directory / 'transcription_metadata.json').read_text(encoding='utf-8'))
            if not isinstance(metadata, dict) or not isinstance(metadata.get('segments'), list):
                raise ValueError('Metadata must contain a segments list.')
            rows = {}
            for row in metadata['segments']:
                if not isinstance(row, dict):
                    raise ValueError('Invalid metadata segment.')
                key = str(int(row['id']))
                if key in rows or int(key) < 0 or not isinstance(row['text'], str):
                    raise ValueError('Invalid or duplicate segment id/text.')
                float(row['start'])
                float(row['end'])
                rows[key] = row
            # Validate first so a broken run never erases the current review.
            self.rows, self.run_dir = rows, directory
            self.tree.delete(*self.tree.get_children())
            for key, row in rows.items():
                flags = ', '.join(str(flag) for flag in row.get('flags', []))
                if row.get('review_resolved'):
                    flags = 'resolved' + ('; ' + flags if flags else '')
                self.tree.insert('', 'end', iid=key, values=(key, f"{row['start']:.2f} s", f"{row['end']:.2f} s", flags, row.get('review_text', row['text'])))
            self.run_label.set(str(directory))
            self.select_segment()
            self.notebook.select(self.review_tab)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.show_error(f'Cannot load run: {exc}')

    def select_segment(self):
        selected = self.tree.selection()
        self.candidates.configure(state='normal')
        self.candidates.delete('1.0', 'end')
        self.review_text.delete('1.0', 'end')
        self.resolved.set(False)
        if len(selected) == 1 and selected[0] in self.rows:
            row = self.rows[selected[0]]
            blocks = ['ORIGINAL\n' + row['text']]
            for index, candidate in enumerate(row.get('alternatives', []), 1):
                blocks.append(f"CANDIDATE {index}\n{candidate.get('text', '')}\nSettings: {json.dumps(candidate.get('config', {}), ensure_ascii=False)}")
            self.candidates.insert('1.0', '\n\n'.join(blocks))
            self.review_text.insert('1.0', row.get('review_text', row['text']))
            self.resolved.set(bool(row.get('review_resolved', False)))
        elif selected:
            self.candidates.insert('1.0', f'{len(selected)} segments selected for retranscription. Select one to edit its human review.')
        self.candidates.configure(state='disabled')

    def _write_temp_json(self, prefix, value):
        directory = self.root / 'temp'
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{prefix}_{uuid.uuid4().hex}.json'
        with path.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
        return path

    def save_review(self):
        if self.active:
            return
        selected = self.tree.selection()
        if self.run_dir is None or len(selected) != 1:
            self.show_error('Select exactly one segment to save its review.')
            return
        try:
            decision = review_decision(selected[0], self.review_text.get('1.0', 'end-1c'), self.resolved.get())
            path = self._write_temp_json('gui_review', decision)
            command = build_command(self.root, review_run=self.run_dir, apply_review=path)
            self.launch(command, refresh_run=self.run_dir, owned_files=[path])
        except (OSError, ValueError) as exc:
            self.show_error(exc)

    def retranscribe(self):
        if self.active:
            return
        selected = self.tree.selection()
        if self.run_dir is None or not selected:
            self.show_error('Select one or more segments to retranscribe.')
            return
        self.launch(build_command(self.root, review_run=self.run_dir, segments=selected), refresh_run=self.run_dir)

    def launch(self, command, *, refresh_run=None, owned_files=()):
        if self.active:
            return
        try:
            directory = self.root / 'temp'
            directory.mkdir(parents=True, exist_ok=True)
            self.cancel_file = directory / f'cancel_{uuid.uuid4().hex}.flag'
            command = list(command)
            # Every task, including review tasks, gets its own cooperative flag.
            command.extend(['--cancel-file', str(self.cancel_file)])
            self.cancel_event = threading.Event()
            self.job_finished = threading.Event()
            self.process_holder = {}
            self.refresh_run = refresh_run
            self.completed_runs = []
            self.had_errors = False
            self.active = True
            self.started = time.perf_counter()
            self.progress['value'] = 0
            self.status.set('Starting local process…')
            self.start_button.configure(state='disabled')
            self.cancel_button.configure(state='normal')
            self.save_review_button.configure(state='disabled')
            self.retranscribe_button.configure(state='disabled')
            self._append_log('Starting: ' + subprocess.list2cmdline(command))
            self.worker_thread = threading.Thread(target=self._worker, args=(command, self.cancel_file, tuple(owned_files), self.process_holder, self.job_finished), daemon=True)
            self.worker_thread.start()
            self.poll_after = self.window.after(80, self._drain_events)
        except OSError as exc:
            self.active = False
            self.show_error(exc)

    def _worker(self, command, cancel_file, owned_files, holder, finished):
        """Never call Tk here. Merged output prevents a full stderr pipe deadlock."""
        process = None
        code = 130
        preexisting = set(cancel_file.parent.glob('job_*'))
        try:
            if not self.cancel_event.is_set():
                env = os.environ.copy()
                env['PYTHONIOENCODING'] = 'utf-8'
                env['PYTHONUNBUFFERED'] = '1'
                process = subprocess.Popen(command, cwd=self.root, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                    env=env, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                self.process = process
                holder['process'] = process
                holder.setdefault('pids', set()).update(process_tree_pids(process.pid))
                with process.stdout:
                    for line in process.stdout:
                        if process.poll() is None:
                            holder['pids'].update(process_tree_pids(process.pid))
                        self.events.put(('line', line.rstrip('\r\n')))
                code = process.wait()
        except Exception as exc:
            self.events.put(('worker_error', str(exc)))
            code = 1
            if process and process.poll() is None:
                self._terminate_tree(process)
                process.wait()
        finally:
            # Only new job_<owned process PID>_<UUID> directories qualify.
            # Include the venv redirector's actual Python child, never all temp.
            if process is not None:
                directories = [path for pid in holder.get('pids', {process.pid}).copy()
                               for path in cancel_file.parent.glob(f'job_{pid}_*')]
                for directory in directories:
                    if directory in preexisting or directory.is_symlink() or directory.is_junction():
                        continue
                    try:
                        uuid.UUID(directory.name.split('_', 2)[2])
                        if directory.is_dir():
                            shutil.rmtree(directory)
                    except (ValueError, OSError) as exc:
                        self.events.put(('line', f'Could not clean own job directory {directory}: {exc}'))
            with self.cancel_lock:
                for path in (*owned_files, cancel_file):
                    try:
                        Path(path).unlink(missing_ok=True)
                    except OSError as exc:
                        self.events.put(('line', f'Could not remove own temporary file {path}: {exc}'))
                finished.set()
            self.events.put(('done', code))

    def cancel_job(self):
        if not self.active or self.cancel_event.is_set():
            return
        with self.cancel_lock:
            if self.job_finished.is_set():
                return
            self.cancel_event.set()
            try:
                self.cancel_file.touch(exist_ok=False)
            except OSError as exc:
                self._append_log(f'Could not create cancellation flag: {exc}; forced cancellation will still run.')
        self.status.set('Cancelling — waiting for safe cleanup (up to 8 seconds)…')
        self.cancel_button.configure(state='disabled')
        self._append_log('Cancellation requested; completed outputs will be preserved.')
        self.cancel_thread = threading.Thread(target=self._cancel_fallback,
                         args=(self.process_holder, self.job_finished), daemon=True)
        self.cancel_thread.start()

    def _cancel_fallback(self, holder, finished):
        deadline = time.monotonic() + getattr(self, 'cancel_grace_seconds', 8.0)
        while not finished.is_set():
            process = holder.get('process')
            if process is not None and process.poll() is None:
                holder.setdefault('pids', set()).update(process_tree_pids(process.pid))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            finished.wait(min(0.05, remaining))
        if finished.is_set():
            return
        process = holder.get('process')
        if process is not None and process.poll() is None:
            self.events.put(('line', 'Safe cancellation timed out; stopping this child process tree.'))
            self._terminate_tree(process)

    @staticmethod
    def _terminate_tree(process):
        if process.poll() is not None:
            return
        if os.name == 'nt':
            try:
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
                    creationflags=subprocess.CREATE_NO_WINDOW, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
            except OSError:
                pass

    def _append_log(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', str(text) + '\n')
        # Bound widget memory during very long recordings.
        if int(self.log.index('end-1c').split('.')[0]) > 3000:
            self.log.delete('1.0', '501.0')
        self.log.see('end')
        self.log.configure(state='disabled')

    def _drain_events(self):
        # Bounded drain keeps the UI responsive even with a noisy process.
        for _ in range(200):
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'line':
                event = parse_event(value)
                if event is None:
                    self._append_log(value)
                    continue
                name = Path(event['file']).name
                if event['event'] == 'progress':
                    self.progress['value'] = event['percent']
                    message = f"{name} · {event.get('stage', '')} · {event['percent']:.1f}% · {event.get('message', '')}"
                    self.status.set(message)
                    self._append_log(message)
                elif event['event'] == 'complete':
                    self.completed_runs.append(event['output_dir'])
                    self._append_log(f"Completed {name}: {event['output_dir']}")
                elif event['event'] == 'error':
                    self.had_errors = True
                    self.status.set(f"Error in {name}: {event['message']}")
                    self._append_log(self.status.get())
            elif kind == 'worker_error':
                self.had_errors = True
                self._append_log('Process error: ' + value)
            elif kind == 'done':
                self._finish(value)
                return
        if self.active:
            self.timer.set(f'Elapsed: {time.perf_counter() - self.started:.1f} s (wall clock)')
            self.poll_after = self.window.after(80, self._drain_events)

    def _finish(self, code):
        if self.poll_after is not None:
            self.window.after_cancel(self.poll_after)
            self.poll_after = None
        for thread in (self.worker_thread, self.cancel_thread):
            if thread is not None:
                thread.join(timeout=0.2)
        self.active = False
        self.process = None
        self.elapsed = time.perf_counter() - self.started
        self.timer.set(f'Elapsed: {self.elapsed:.1f} s (wall clock)')
        self.start_button.configure(state='normal')
        self.cancel_button.configure(state='disabled')
        self.save_review_button.configure(state='normal')
        self.retranscribe_button.configure(state='normal')
        if self.cancel_event.is_set() or code == 130:
            message = 'Cancelled — completed outputs are preserved.'
        elif code or self.had_errors:
            message = f'Job finished with errors (exit {code}). See the log; completed outputs are preserved.'
        else:
            message = f'Finished — {len(self.completed_runs)} output run(s).'
            self.progress['value'] = 100
        self.status.set(message)
        self._append_log(f'{message} Processing time: {self.elapsed:.2f} s.')
        target = self.refresh_run or (self.completed_runs[-1] if self.completed_runs else None)
        if target and not self.closing:
            self.load_run(target)
        self.pending_files = []
        if self.closing:
            self.window.destroy()

    def open_output(self):
        if self.run_dir is None:
            self.show_error('Load a run first.')
            return
        try:
            os.startfile(str(self.run_dir))
        except OSError as exc:
            self.show_error(exc)

    def export_result(self, filename, destination=None):
        if self.run_dir is None:
            self.show_error('Load a run first.')
            return
        try:
            source = self.run_dir / filename
            if not source.is_file():
                raise FileNotFoundError(f'{filename} has not been generated for this run.')
            if destination is None:
                destination = filedialog.asksaveasfilename(parent=self.window, title='Export a copy',
                    initialfile=filename, defaultextension=source.suffix,
                    filetypes=[('Transcript', '*' + source.suffix)])
            if destination:
                if source.resolve() != Path(destination).resolve():
                    shutil.copyfile(source, destination)
                self.status.set(f'Exported: {destination}')
        except OSError as exc:
            self.show_error(exc)


def main():
    window = tk.Tk()
    WhisperApp(window)
    window.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
