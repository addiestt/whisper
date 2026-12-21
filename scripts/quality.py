"""Offline review hints, not assertions that a transcript is right or wrong.

All helpers are pure. Original wording, word scores, candidate alternatives and
other caller metadata are retained; there is no translation or lexical repair.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import re
import unicodedata

DEFAULT_THRESHOLDS = {
    'avg_logprob': -1.0,
    'word_probability': 0.55,
    'compression_ratio': 2.4,
    'no_speech_prob': 0.6,
    'gap_seconds': 8.0,
}


def _approved(row: dict) -> bool:
    return row.get('review_resolved') is True and isinstance(row.get('review_text'), str)


def _unintelligible(row: dict) -> bool:
    return (row.get('unintelligible') is True
            or 'unintelligible' in (row.get('flags') or [])
            or not any(character.isalnum() for character in (row.get('text') or '')))


def flag_segments(segments: list[dict], duration: float,
                  thresholds: dict | None = None) -> list[dict]:
    """Return independent copies with machine-readable heuristic ``flags``.

    Threshold keys: avg_logprob, word_probability, compression_ratio,
    no_speech_prob, gap_seconds. Comparisons are strict; absent scores are not
    assumed to be low confidence. The input order and all candidate metadata
    are retained. ``flags`` and ``review_gaps`` are recomputed on each call.
    Gaps attach to adjacent rows as {start, end, kind}; no synthetic speech is
    inserted. An empty input stays empty (there is no row to attach a gap to).
    Only literal review_resolved=True with a string review_text clears hints.
    """
    limits = DEFAULT_THRESHOLDS | (thresholds or {})
    rows = deepcopy(segments)
    for row in rows:
        flags = ['unintelligible'] if _unintelligible(row) else []
        if row.get('avg_logprob') is not None and row['avg_logprob'] < limits['avg_logprob']:
            flags.append('low_avg_logprob')
        if any(word.get('probability') is not None and word['probability'] < limits['word_probability']
               for word in row.get('words', [])):
            flags.append('low_word_probability')
        if row.get('compression_ratio') is not None and row['compression_ratio'] > limits['compression_ratio']:
            flags.append('high_compression_ratio')
        if row.get('no_speech_prob') is not None and row['no_speech_prob'] > limits['no_speech_prob']:
            flags.append('high_no_speech_prob')
        tokens = re.findall(r'\w+', unicodedata.normalize('NFKC', row.get('text') or '').casefold())
        phrase_loop = any(
            tokens[index:index + width] == tokens[index + width:index + 2 * width] == tokens[index + 2 * width:index + 3 * width]
            for width in range(2, 7) for index in range(max(0, len(tokens) - 3 * width + 1))
        )
        if phrase_loop:
            flags.append('repeated_phrase')
        row['flags'] = flags
        row['review_gaps'] = []

    sentences = defaultdict(list)
    for index, row in enumerate(rows):
        for sentence in re.split(r'[.!?。！？]+|\n+', row.get('text') or ''):
            normalized = ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', sentence).casefold()))
            if normalized:
                sentences[normalized].append(index)
    for occurrences in sentences.values():
        if len(occurrences) > 1:
            for index in set(occurrences):
                rows[index]['flags'].append('repeated_sentence')
    for row in rows:
        row['flags'] = list(dict.fromkeys(row['flags']))

    covered_until = 0.0
    furthest_row = None
    for row in sorted(rows, key=lambda r: (r['start'], r['end'])):
        start, end = float(row['start']), float(row['end'])
        if start - covered_until > limits['gap_seconds']:
            kind = 'leading' if furthest_row is None else 'internal'
            row['flags'].append('leading_gap' if kind == 'leading' else 'abnormal_gap')
            row['review_gaps'].append({'start': covered_until, 'end': start, 'kind': kind})
        if end > covered_until:
            covered_until, furthest_row = end, row
    if furthest_row is not None and duration - covered_until > limits['gap_seconds']:
        furthest_row['flags'].append('trailing_gap')
        furthest_row['review_gaps'].append({'start': covered_until, 'end': float(duration), 'kind': 'trailing'})
    for row in rows:
        if _approved(row):
            row['flags'] = []
            row['review_gaps'] = []
    return rows


def _timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(float(seconds) * 1000)))
    hours, remainder = divmod(milliseconds, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}'


def _surface_format(text: str) -> str:
    text = ' '.join(text.split())
    text = re.sub(r'(^|[.!?]\s+)([\"\'“‘(]*)(\w)',
                  lambda m: m[1] + m[2] + m[3].upper(), text)
    if text and text[-1] not in '.!?。！？…\"\'”’)]':
        text += '.'
    return text


def render_transcripts(segments: list[dict]) -> dict[str, str]:
    """Render four text exports without changing caller data or replacing words.

    Raw output is the original segment text joined with newlines, including its
    original whitespace. Only formatted/subtitle exports receive surface edits.
    SRT timestamps remain absolute, including offsets from clipped recordings.
    """
    raw, formatted, subtitles, reviews = [], [], [], []
    for index, row in enumerate(segments, 1):
        original = row.get('text') or ''
        raw.append(original)
        approved = _approved(row)
        flags = list(row.get('flags') or []) if not approved else []
        if not approved and _unintelligible(row) and 'unintelligible' not in flags:
            flags.append('unintelligible')
        stamp = f'{_timestamp(row["start"])} --> {_timestamp(row["end"])}'
        if approved:
            text = _surface_format(row['review_text']) or '[tidak terdengar jelas]'
        elif 'unintelligible' in flags:
            text = '[tidak terdengar jelas]'
        elif flags:
            text = f'[kurang jelas: {" ".join(original.split())}]'
        else:
            text = _surface_format(original)
        formatted.append(f'[{stamp}] {text}' if flags else text)
        subtitles.append(f'{index}\n{stamp}\n{text}')
        if flags:
            entry = [f'[{stamp}] {text}',
                     'Alasan: ' + ', '.join(flags) + ' (indikator heuristik, bukan kepastian).',
                     'Kandidat asli: ' + original]
            if row.get('alternatives'):
                entry.append('Alternatif: ' + json.dumps(row['alternatives'], ensure_ascii=False, default=str))
            if isinstance(row.get('review_text'), str):
                entry.append('Draf tinjauan (belum dikonfirmasi): ' + row['review_text'])
            reviews.append('\n'.join(entry))
        if not approved:
            for gap in row.get('review_gaps', []):
                gap_stamp = f'{_timestamp(gap["start"])} --> {_timestamp(gap["end"])}'
                reason = {'leading': 'leading_gap', 'internal': 'abnormal_gap',
                          'trailing': 'trailing_gap'}.get(gap['kind'], 'abnormal_gap')
                reviews.append(f'[{gap_stamp}] [tidak terdengar jelas]\nAlasan: {reason}; '
                               'jeda tanpa segmen, dapat berupa hening (indikator heuristik).')
    return {
        'raw_transcript': '\n'.join(raw),
        'formatted_transcript': '\n'.join(formatted),
        'subtitles': '\n\n'.join(subtitles) + ('\n' if subtitles else ''),
        'uncertain_segments': '\n\n'.join(reviews),
    }

