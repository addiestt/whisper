"""Reproducible local configuration comparisons; not an accuracy benchmark."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.runtime import ROOT, configure_runtime
from scripts.engine import Transcriber, load_config


def build_cases():
    return [('turbo', {'model': 'large-v3-turbo'}),
            ('large_baseline', {}),
            ('beam8', {'beam_size': 8}),
            ('beam10', {'beam_size': 10}),
            ('context_on', {'condition_on_previous_text': True}),
            ('vad025', {'vad_parameters': {'threshold': 0.25, 'min_silence_duration_ms': 1000, 'speech_pad_ms': 400}}),
            ('vad050', {'vad_parameters': {'threshold': 0.5, 'min_silence_duration_ms': 1000, 'speech_pad_ms': 400}}),
            ('normalize', {'preprocessing': 'normalize'}),
            ('denoise', {'preprocessing': 'denoise'}),
            ('enhance', {'preprocessing': 'enhance'}),
            ('temperature02', {'temperature': 0.2})]


def main(argv=None):
    configure_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fp16-only', action='store_true')
    parser.add_argument('--labels', nargs='*')
    args = parser.parse_args(argv)
    cases = [('float16', {'compute_type': 'float16'})] if args.fp16_only else build_cases()
    if args.labels:
        cases = [(label, changes) for label, changes in cases if label in args.labels]
    directory = ROOT / 'logs' / 'benchmarks'
    directory.mkdir(exist_ok=True)
    destination = directory / ('fp16_results.json' if args.fp16_only else 'results.json')
    results = []
    worker = None
    model_key = None
    for label, changes in cases:
        config = load_config(overrides=changes)
        key = (config['model'], config['compute_type'])
        if key != model_key:
            if worker and worker.model:
                worker.model.model.unload_model()
            worker = None
            gc.collect()
            worker = Transcriber(config)
            model_key = key
        worker.config = config
        for source in sorted((ROOT / 'input' / 'validation').glob('*_excerpt.wav')):
            started = time.perf_counter()
            cached = worker.model is not None
            print(f'CASE {label} {source.name} cached_model={cached}', flush=True)
            try:
                output = worker.transcribe_file(source, directory / 'runs' / label)
                metadata = json.loads((output / 'transcription_metadata.json').read_text(encoding='utf-8'))
                segments = metadata['segments']
                probabilities = [word['probability'] for segment in segments for word in segment['words']]
                result = {'label': label, 'sample': source.name, 'config': config, 'output_dir': str(output),
                          'processing_seconds': metadata['processing_seconds'], 'audio_seconds': metadata['duration_seconds'],
                          'model_already_loaded': cached, 'resources': metadata['resources'],
                          'text': (output / 'raw_transcript.txt').read_text(encoding='utf-8'),
                          'word_count': sum(len(segment['text'].split()) for segment in segments),
                          'flagged_segments': sum(bool(segment['flags']) for segment in segments),
                          'mean_word_probability': statistics.mean(probabilities) if probabilities else None,
                          'status': 'ok'}
                print(f'PASS {label}: {result["processing_seconds"]:.2f}s; {result["word_count"]} words; {result["flagged_segments"]} flagged', flush=True)
            except Exception as error:
                result = {'label': label, 'sample': source.name, 'config': config, 'status': 'error',
                          'error': repr(error), 'processing_seconds': time.perf_counter() - started}
                print(f'FAIL {label}: {error}', flush=True)
            results.append(result)
            destination.write_text(json.dumps({'notice': 'No verified human reference: these are output/configuration comparisons, not WER or accuracy scores.',
                                              'results': results}, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if results and all(result['status'] == 'ok' for result in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
