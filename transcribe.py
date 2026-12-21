"""Local accuracy-first Whisper CLI; legacy export helper retained."""
import json
from pathlib import Path


def save_transcript(base, segments, metadata):
    """Export UTF-8 text, SRT and JSON; refuse to overwrite prior results."""
    base = Path(base)
    paths = {kind: base.parent / (base.name + '.' + kind) for kind in ('txt', 'srt', 'json')}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(f'Results already exist for {base}; choose another output name.')
    base.parent.mkdir(parents=True, exist_ok=True)

    def timestamp(seconds):
        total = max(0, round(seconds * 1000))
        hours, remainder = divmod(total, 3600000)
        minutes, remainder = divmod(remainder, 60000)
        seconds, millis = divmod(remainder, 1000)
        return f'{hours:02}:{minutes:02}:{seconds:02},{millis:03}'

    text = ''.join(segment['text'].strip() + '\n' for segment in segments)
    subtitles = ''.join(
        f"{number}\n{timestamp(segment['start'])} --> {timestamp(segment['end'])}\n{segment['text'].strip()}\n\n"
        for number, segment in enumerate(segments, 1)
    )
    contents = {'txt': text, 'srt': subtitles,
                'json': json.dumps({**metadata, 'segments': segments}, ensure_ascii=False, indent=2) + '\n'}
    for kind, path in paths.items():
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(contents[kind])
    return paths


from scripts.cli import build_parser, main


if __name__ == '__main__':
    raise SystemExit(main())

