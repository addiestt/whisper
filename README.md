# Whisper — offline Windows batch transcription and review

A standalone Python application using faster-whisper/CTranslate2, with a
Tkinter desktop interface, batch CLI, optional vocabulary, quality flags,
selected-segment retranscription and explicit human review. It transcribes
in the spoken language; it is not a translation or speaker-diarization tool.
No hosted transcription API, external LLM or Hermes service is required.

## Requirements and clean-checkout setup

Run the commands below from the repository root in Windows PowerShell.
Use 64-bit Python 3.12 with Tkinter. The existing local environment uses this
Python version; other versions/platforms have not been verified. FFmpeg and
ffprobe must be available on PATH for audio preparation and segment review.
CUDA mode also needs a compatible NVIDIA GPU and driver; the requirements
include the packaged CUDA runtime libraries used by this Windows setup.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The runtime manifest pins faster-whisper 1.2.1, CTranslate2 4.9.2, PyAV
16.0.1, psutil and NVIDIA cuBLAS/cuDNN packages. `requirements-lock.txt` is a
snapshot of an existing environment, not proof that every package/version is
available on another platform. No dependencies are bundled in Git.

## Supply model weights separately

The source checkout intentionally contains **no model weights**. Obtain a
CTranslate2-converted Whisper model such as
[Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3)
in a separate, explicit download step. Preserve that model's required files
and place them under:

```text
models/large-v3/
  model.bin
  config.json
  tokenizer.json
  vocabulary.json
  preprocessor_config.json
```

`--model large-v3-turbo` is also supported if compatible weights are supplied
under `models/large-v3-turbo/`. Models are not interchangeable merely by
renaming their directory. The engine loads local paths with
`local_files_only=True` and fails when `model.bin` is absent; it does not
automatically download missing models.

## Run

Launch `Open-Whisper.bat` for the desktop interface, or run
`.\.venv\Scripts\python.exe scripts\gui.py` to keep startup errors visible.
The existing `Transcribe.bat` and `Transcribe-Indonesian.bat` wrappers support
drag-and-drop/command arguments and pause before closing. Running the CLI
without paths opens a multi-file picker.

```powershell
.\.venv\Scripts\python.exe transcribe.py --help
.\.venv\Scripts\python.exe transcribe.py "C:\path\recording.wav" --language id
.\.venv\Scripts\python.exe transcribe.py "C:\path\one.mp4" "C:\path\two.ogg" --language auto
# CPU mode; lower throughput than GPU should be expected, not benchmarked here.
.\.venv\Scripts\python.exe transcribe.py "C:\path\recording.wav" --device cpu --compute-type int8
```

`config/default.json` selects full Large V3, CUDA, int8_float16, Indonesian,
beam 5, word timestamps and VAD. Previous-text conditioning and automatic
second pass are disabled by default. Override with `--config`, `--language`,
`--device`, `--compute-type`, `--preprocessing`, `--second-pass` and other
options shown by `--help`. CPU configuration converts int8_float16 to int8.

Copy `vocabulary/template.json` to a new local JSON file, fill optional
`initial_prompt`, `hotwords` or category lists, and pass `--vocabulary`.
Only the empty template is versioned; project-specific names/terms stay local.
Vocabulary conditions recognition and is not appended to the transcript.

## Output and review

Each input gets a uniquely timestamped directory under `output/` containing
`raw_transcript.txt`, `formatted_transcript.txt`, `subtitles.srt`,
`transcription_metadata.json` and `uncertain_segments.txt`. Raw recognition
and alternatives are kept separately from human edits. Quality flags are
heuristics, **not accuracy scores**, and require listening/review.

Use the desktop interface to review selected segments, or the CLI:

```powershell
.\.venv\Scripts\python.exe transcribe.py --review-run "output\YOUR_RUN" --segments 0,2
.\.venv\Scripts\python.exe transcribe.py --review-run "output\YOUR_RUN" --apply-review "C:\path\review.json"
```

The review JSON maps string segment IDs to objects such as
`{"0": {"text": "Human-confirmed wording.", "resolved": true}}`.
Retranscription still needs the original recording and local model.

## Lightweight offline checks

These existing checks use synthetic data and do not load Whisper weights,
record audio, start the GUI or require a private recording:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_quality.py -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_cli.py -v
.\.venv\Scripts\python.exe -B -m unittest test_transcribe -v
```

Repository preparation ran these successfully: 11 quality tests, 1 CLI-parser
test and 4 export/decoder/missing-input tests. Python source syntax also
passed a parse-only check. This is not a new inference/accuracy benchmark,
physical-offline proof, or interactive GUI acceptance test. Other tests may
require FFmpeg, a display or separately provisioned local fixtures/models;
blanket test discovery is not a minimal clean-checkout check.

## Privacy and local files

Runtime caches/temp files and logs are placed inside this project, with
Hugging Face offline/telemetry-disable flags set by `scripts/runtime.py`.
Output metadata can contain recording paths and recognized text. Keep the
whole workspace private and inspect staging before publishing.

Git excludes environments, models, backups, cache, input, output, logs,
temporary directories, demo media, recordings/subtitles, custom vocabulary,
local validation configuration/acceptance harness and historical operational
reports. The original local files remain in place; a clone contains source,
default settings, the empty vocabulary template and portable tests, not a
ready-to-run model installation or personal recording/transcript corpus.

