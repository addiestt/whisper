"""Standalone offline batch CLI and review entry points."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import threading
import traceback

from scripts.runtime import ROOT, configure_runtime


def build_parser():
    parser = argparse.ArgumentParser(description='Offline full Whisper Large V3: batch transcription and manual review.')
    parser.add_argument('audio', nargs='*', help='Audio/video paths; omit to select multiple files')
    parser.add_argument('--config', type=Path, help='Per-project JSON settings')
    parser.add_argument('--language', help='id (default), jv, en, de, or auto')
    parser.add_argument('--model', choices=['large-v3', 'large-v3-turbo'])
    parser.add_argument('--device', choices=['cuda', 'cpu'])
    parser.add_argument('--compute-type', choices=['int8_float16', 'float16', 'int8', 'float32'])
    parser.add_argument('--beam-size', type=int)
    parser.add_argument('--previous-text', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--preprocessing', choices=['none', 'normalize', 'denoise', 'enhance'])
    parser.add_argument('--second-pass', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--vocabulary', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'output')
    parser.add_argument('--events', action='store_true', help='JSON-lines progress for the standalone desktop UI')
    parser.add_argument('--review-run', type=Path, help='Existing output directory to review')
    parser.add_argument('--segments', help='Comma-separated segment IDs to selectively retranscribe')
    parser.add_argument('--apply-review', type=Path, help='JSON mapping of segment IDs to explicit human review decisions')
    parser.add_argument('--cancel-file', type=Path, help='Cooperative cancellation marker path')
    return parser


class CancellationToken:
    def __init__(self, path=None):
        self.path = path
        self.event = threading.Event()

    def is_set(self):
        return self.event.is_set() or bool(self.path and self.path.exists())


def main(argv=None):
    configure_runtime()
    from scripts.engine import Transcriber, load_config, apply_review, CancelledError
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.audio and not args.review_run:
        import tkinter as tk
        from tkinter.filedialog import askopenfilenames
        window = tk.Tk()
        window.withdraw()
        args.audio = list(askopenfilenames(title='Choose audio/video files for batch transcription', parent=window,
                            filetypes=[('Audio and video', '*.mp4 *.mp3 *.wav *.m4a *.ogg *.flac *.opus *.mkv *.webm'), ('All files', '*.*')]))
        window.destroy()
        if not args.audio:
            return 0
    for source in args.audio:
        if not Path(source).is_file():
            parser.error(f'Audio file not found: {source}')
    token = CancellationToken(args.cancel_file)
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, lambda *_: token.event.set())
    log_path = ROOT / 'logs' / f"job_{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}.jsonl"

    def progress(event):
        event = {**event, 'timestamp': datetime.now().isoformat()}
        line = json.dumps(event, ensure_ascii=False)
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')
        if args.events:
            print(line, flush=True)
        elif event['event'] == 'complete':
            print(f"Saved: {event['output_dir']}", flush=True)
        else:
            print(f"[{event.get('stage', event['event'])}] {event.get('percent', 0):.1f}% {event.get('message', '')}", flush=True)

    try:
        base_path = args.config
        if args.review_run and not base_path:
            previous = json.loads((args.review_run / 'transcription_metadata.json').read_text(encoding='utf-8'))
            config = load_config(overrides=previous.get('config', {}))
        else:
            config = load_config(base_path or (ROOT / 'config/default.json' if (ROOT / 'config/default.json').exists() else None))
        overrides = {key: getattr(args, key) for key in ('model', 'device', 'compute_type', 'beam_size', 'preprocessing', 'second_pass')
                     if getattr(args, key) is not None}
        if args.language is not None:
            overrides['language'] = args.language
        if args.previous_text is not None:
            overrides['condition_on_previous_text'] = args.previous_text
        if args.vocabulary:
            overrides['vocabulary_file'] = str(args.vocabulary.resolve())
        config = load_config(overrides={**config, **overrides})
        worker = Transcriber(config, progress=progress, cancel_event=token)
        if args.review_run:
            if args.apply_review:
                worker.check_cancelled()
                directory = apply_review(args.review_run, json.loads(args.apply_review.read_text(encoding='utf-8')))
                progress({'event': 'complete', 'file': '', 'output_dir': str(directory)})
            elif args.segments:
                ids = [int(item.strip()) for item in args.segments.split(',') if item.strip()]
                if not ids:
                    raise ValueError('Select one or more segment IDs')
                worker.retranscribe_run(args.review_run, ids)
            else:
                raise ValueError('--review-run requires --segments or --apply-review')
            return 0
        failures = 0
        for number, source in enumerate(args.audio, 1):
            worker.check_cancelled()
            progress({'event': 'progress', 'file': str(source), 'stage': 'batch', 'percent': 0,
                      'message': f'Recording {number}/{len(args.audio)}'})
            try:
                worker.transcribe_file(source, args.output_dir)
            except CancelledError:
                raise
            except Exception as error:
                if token.is_set():
                    raise CancelledError('Transcription cancelled') from error
                failures += 1
                progress({'event': 'error', 'file': str(source), 'message': str(error)})
                with log_path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'event': 'traceback', 'message': traceback.format_exc()}) + '\n')
        return 1 if failures else 0
    except (CancelledError, KeyboardInterrupt) as error:
        progress({'event': 'cancelled', 'file': '', 'message': str(error)})
        return 130
    except Exception as error:
        progress({'event': 'error', 'file': '', 'message': str(error)})
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'event': 'traceback', 'message': traceback.format_exc()}) + '\n')
        return 1
