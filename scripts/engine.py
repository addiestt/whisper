"""Accuracy-first local transcription, without cloud services."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    'model': 'large-v3', 'device': 'cuda', 'compute_type': 'int8_float16',
    'language': 'id', 'task': 'transcribe', 'beam_size': 5, 'temperature': 0.0,
    'word_timestamps': True, 'vad_filter': True,
    'vad_parameters': {'threshold': 0.35, 'min_silence_duration_ms': 1000, 'speech_pad_ms': 400},
    'condition_on_previous_text': False, 'preprocessing': 'none', 'second_pass': False,
    'max_second_pass_segments': 20, 'vocabulary_file': None, 'quality_thresholds': {},
    'second_pass_beam_size': 8, 'second_pass_preprocessing': 'none',
    'initial_prompt': None, 'hotwords': None,
}


def load_config(path=None, overrides=None):
    config = copy.deepcopy(DEFAULTS)
    if path:
        updates = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(updates, dict):
            raise ValueError('Configuration must be a JSON object')
        config.update(updates)
    if overrides:
        config.update(overrides)
    if config['model'] not in ('large-v3', 'large-v3-turbo'):
        raise ValueError('Only installed large-v3 / large-v3-turbo models are supported')
    if config['device'] not in ('cuda', 'cpu'):
        raise ValueError('device must be cuda or cpu')
    if config['compute_type'] not in ('int8_float16', 'float16', 'int8', 'float32'):
        raise ValueError('Unsupported precision')
    if not isinstance(config['beam_size'], int) or not 1 <= config['beam_size'] <= 20:
        raise ValueError('beam_size must be between 1 and 20')
    if config['preprocessing'] not in ('none', 'normalize', 'denoise', 'enhance'):
        raise ValueError('Unsupported preprocessing mode')
    if config['task'] != 'transcribe':
        raise ValueError('Only transcription is supported; no automatic translation')
    if config['device'] == 'cpu' and config['compute_type'] == 'int8_float16':
        config['compute_type'] = 'int8'
    if config['language'] == 'auto':
        config['language'] = None
    if not 0 <= config['temperature'] <= 1:
        raise ValueError('temperature must be between 0 and 1')
    if not isinstance(config['max_second_pass_segments'], int) or not 0 <= config['max_second_pass_segments'] <= 100:
        raise ValueError('max_second_pass_segments must be between 0 and 100')
    return config


def load_vocabulary(path):
    if not path:
        return {'initial_prompt': None, 'hotwords': None}
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Vocabulary must be a JSON object')
    prompt = data.get('initial_prompt', '')
    hotwords = data.get('hotwords', [])
    if not isinstance(prompt, str) or not isinstance(hotwords, (str, list)):
        raise ValueError('initial_prompt must be text; hotwords must be text or a list of terms')
    terms = [hotwords] if isinstance(hotwords, str) else list(hotwords)
    categories = data.get('categories', {})
    if not isinstance(categories, dict):
        raise ValueError('categories must be an object of term lists')
    for category in categories.values():
        if not isinstance(category, list):
            raise ValueError('Every vocabulary category must be a term list')
        terms.extend(category)
    if not all(isinstance(term, str) for term in terms):
        raise ValueError('Vocabulary terms must be strings')
    terms = list(dict.fromkeys(term.strip() for term in terms if term.strip()))
    hotwords = ', '.join(terms)
    if len(prompt) > 2000 or len(hotwords) > 4000:
        raise ValueError('Vocabulary is too long; use a focused project-specific list')
    return {'initial_prompt': prompt.strip() or None, 'hotwords': hotwords or None}


class CancelledError(RuntimeError):
    pass


def write_run(directory, metadata, preserve_raw=True):
    from scripts.quality import render_transcripts
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rendered = render_transcripts(metadata['segments'])
    raw_rows = metadata.get('raw_segments', metadata['segments'])
    raw = ''.join(row['text'].strip() + '\n' for row in raw_rows)
    files = {'raw_transcript.txt': raw,
             'formatted_transcript.txt': rendered['formatted_transcript'],
             'subtitles.srt': rendered['subtitles'],
             'uncertain_segments.txt': rendered['uncertain_segments'],
             'transcription_metadata.json': json.dumps(metadata, ensure_ascii=False, indent=2) + '\n'}
    for name, content in files.items():
        path = directory / name
        if name == 'raw_transcript.txt' and preserve_raw and path.exists():
            continue
        temp = path.with_name(path.name + '.tmp')
        with temp.open('w', encoding='utf-8', newline='\n') as stream:
            stream.write(content)
        temp.replace(path)
    return directory


class Transcriber:
    def __init__(self, config=None, progress=None, cancel_event=None):
        self.config = load_config(overrides=config or {})
        self.progress = progress or (lambda event: None)
        self.cancel_event = cancel_event
        self.model = None
        self.current_source = None

    def check_cancelled(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CancelledError('Transcription cancelled; completed transcripts are preserved.')

    def emit(self, stage, percent=0, message=''):
        self.progress({'event': 'progress', 'file': str(self.current_source or ''),
                       'stage': stage, 'percent': percent, 'message': message})

    def load_model(self):
        self.check_cancelled()
        if self.model is not None:
            return self.model
        from scripts.runtime import configure_runtime
        configure_runtime()
        from faster_whisper import WhisperModel
        path = ROOT / 'models' / self.config['model']
        if not (path / 'model.bin').is_file():
            raise FileNotFoundError(f'Local model missing: {path}. No automatic network download is permitted.')
        self.emit('loading', message=f"Loading {self.config['model']} on {self.config['device']} ({self.config['compute_type']})")
        self.model = WhisperModel(str(path), device=self.config['device'],
                                  compute_type=self.config['compute_type'], local_files_only=True)
        self.check_cancelled()
        return self.model

    def decode(self, path, overrides=None, offset=0.0, stage='transcribing'):
        settings = load_config(overrides={**self.config, **(overrides or {})})
        vocabulary = load_vocabulary(settings.get('vocabulary_file'))
        prompt = settings.get('initial_prompt') or vocabulary['initial_prompt']
        hotwords = settings.get('hotwords') or vocabulary['hotwords']
        model = self.load_model()
        kwargs = {key: settings[key] for key in ('language', 'task', 'beam_size', 'temperature',
                                                'word_timestamps', 'vad_filter', 'condition_on_previous_text')}
        kwargs.update(vad_parameters=settings['vad_parameters'] if settings['vad_filter'] else None,
                      initial_prompt=prompt, hotwords=hotwords)
        generated, info = model.transcribe(str(path), **kwargs)
        rows = []
        for index, segment in enumerate(generated):
            self.check_cancelled()
            words = [{'start': word.start + offset, 'end': word.end + offset,
                      'word': word.word, 'probability': word.probability} for word in (segment.words or [])]
            rows.append({'id': index, 'start': segment.start + offset, 'end': segment.end + offset,
                         'text': segment.text.strip(), 'avg_logprob': segment.avg_logprob,
                         'compression_ratio': segment.compression_ratio, 'no_speech_prob': segment.no_speech_prob,
                         'words': words, 'flags': [], 'alternatives': []})
            self.emit(stage, min(99.0, 100 * segment.end / max(info.duration, 0.001)), segment.text.strip())
        self.check_cancelled()
        return rows, info

    def transcribe_file(self, source, output_root=None):
        import os
        import tempfile
        import time
        from datetime import datetime
        from scripts.runtime import configure_runtime, ResourceMonitor, job_directory
        source = Path(source).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f'Audio file not found: {source}')
        self.check_cancelled()
        self.current_source = source
        configure_runtime()
        from scripts.audio import prepare_audio
        from scripts.quality import flag_segments
        started = time.perf_counter()
        with ResourceMonitor() as monitor:
            with job_directory() as temporary:
                audio = source
                if self.config['preprocessing'] != 'none':
                    self.emit('preprocessing', message=self.config['preprocessing'])
                    audio = prepare_audio(source, Path(temporary) / 'prepared.wav',
                                          mode=self.config['preprocessing'], cancel_event=self.cancel_event)
                rows, info = self.decode(audio)
                raw_rows = copy.deepcopy(rows)
                rows = flag_segments(rows, info.duration, self.config.get('quality_thresholds'))
                metadata = {'schema_version': 2, 'source': str(source), 'source_filename': source.name,
                            'model': self.config['model'], 'device': self.config['device'],
                            'compute_type': self.config['compute_type'], 'config': copy.deepcopy(self.config),
                            'language': info.language, 'language_probability': info.language_probability,
                            'duration_seconds': info.duration, 'raw_segments': raw_rows, 'segments': rows,
                            'review_history': [], 'status': 'complete',
                            'notes': ['Confidence flags are heuristics, not accuracy scores.',
                                      'Alternative ASR text is never substituted automatically; human review is required.',
                                      'Vocabulary conditions decoding only; terms are never appended to dialogue.']}
                if self.config['second_pass']:
                    ids = [row['id'] for row in rows if row.get('flags')][:self.config['max_second_pass_segments']]
                    self._alternatives(metadata, ids, Path(temporary))
        self.check_cancelled()
        metadata['processing_seconds'] = time.perf_counter() - started
        metadata['resources'] = monitor.result()
        metadata['created_at'] = datetime.now().isoformat()
        directory = Path(output_root or ROOT / 'output') / (source.stem + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        write_run(directory, metadata)
        self.emit('finished', 100, str(directory))
        self.progress({'event': 'complete', 'file': str(source), 'output_dir': str(directory),
                       'processing_seconds': metadata['processing_seconds']})
        return directory

    def _alternatives(self, metadata, segment_ids, temporary, overrides=None):
        from scripts.audio import prepare_audio
        source = Path(metadata['source'])
        settings = {'beam_size': self.config['second_pass_beam_size'],
                    'condition_on_previous_text': not self.config['condition_on_previous_text'],
                    'temperature': 0.0}
        settings.update(overrides or {})
        mode = self.config.get('second_pass_preprocessing', 'none')
        selected = set(int(item) for item in segment_ids)
        for row in metadata['segments']:
            if row['id'] not in selected:
                continue
            self.check_cancelled()
            start = max(0, row['start'] - 0.4)
            end = min(metadata['duration_seconds'], row['end'] + 0.4)
            if end <= start:
                continue
            self.emit('second_pass', message=f"Reviewing segment {row['id']} ({row['start']:.2f}-{row['end']:.2f}s)")
            clip = Path(temporary) / f"segment_{row['id']}.wav"
            prepare_audio(source, clip, mode=mode, start=start, end=end, cancel_event=self.cancel_event)
            try:
                alternatives, _ = self.decode(clip, overrides=settings, offset=start, stage='second_pass')
                text = ' '.join(item['text'] for item in alternatives)
                from datetime import datetime
                row.setdefault('alternatives', []).append({'text': text, 'segments': alternatives,
                                                          'config': settings, 'preprocessing': mode,
                                                          'clip_start': start, 'clip_end': end,
                                                          'matches_original': text.casefold().strip() == row['text'].casefold().strip(),
                                                          'created_at': datetime.now().isoformat()})
                if not row.get('flags'):
                    row['flags'] = ['manual_retranscription_requires_review']
            finally:
                clip.unlink(missing_ok=True)
        unknown = selected - {row['id'] for row in metadata['segments']}
        if unknown:
            raise ValueError(f'Unknown segment IDs: {sorted(unknown)}')

    def retranscribe_run(self, directory, segment_ids, overrides=None):
        import os
        import tempfile
        import time
        from scripts.runtime import configure_runtime, ResourceMonitor, job_directory
        configure_runtime()
        directory = Path(directory).resolve()
        metadata = json.loads((directory / 'transcription_metadata.json').read_text(encoding='utf-8'))
        source = Path(metadata['source'])
        if not source.is_file():
            raise FileNotFoundError(f'Original recording missing: {source}')
        self.current_source = source
        started = time.perf_counter()
        with ResourceMonitor() as monitor:
            with job_directory() as temporary:
                self._alternatives(metadata, segment_ids, Path(temporary), overrides)
        self.check_cancelled()
        metadata.setdefault('review_history', []).append({'action': 'selective_retranscription',
                                                         'segment_ids': list(segment_ids),
                                                         'processing_seconds': time.perf_counter() - started,
                                                         'resources': monitor.result()})
        write_run(directory, metadata)
        self.progress({'event': 'complete', 'file': str(source), 'output_dir': str(directory)})
        return directory


def apply_review(directory, decisions):
    from datetime import datetime
    directory = Path(directory).resolve()
    metadata = json.loads((directory / 'transcription_metadata.json').read_text(encoding='utf-8'))
    known = {str(row['id']) for row in metadata['segments']}
    if not isinstance(decisions, dict) or set(decisions) - known:
        raise ValueError('Review contains unknown segment IDs')
    for row in metadata['segments']:
        decision = decisions.get(str(row['id']))
        if decision is None:
            continue
        if not isinstance(decision, dict) or not isinstance(decision.get('text'), str) or not isinstance(decision.get('resolved'), bool):
            raise ValueError('Review decisions require text and a boolean resolved flag')
        row['review_text'] = decision['text'].strip()
        row['review_resolved'] = decision['resolved']
    metadata.setdefault('review_history', []).append({'action': 'human_review', 'decisions': decisions,
                                                     'created_at': datetime.now().isoformat()})
    write_run(directory, metadata)
    return directory
