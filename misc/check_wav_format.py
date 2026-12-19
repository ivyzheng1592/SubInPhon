#!/usr/bin/env python3
"""Check every WAV under the configured audio_root for 24 kHz mono PCM16."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import hyper_params as hp

PROBE_TIMEOUT_SECONDS = 15
PROGRESS_INTERVAL = 100


def check_wav(ffprobe: str, path: Path) -> list[str]:
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "a",
            "-show_entries", "format=format_name:stream=sample_rate,channels,codec_name,bits_per_sample",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT_SECONDS,
    )
    if result.returncode != 0 or result.stderr.strip():
        return [result.stderr.strip() or f"ffprobe exited with status {result.returncode}"]

    metadata = json.loads(result.stdout)
    streams = metadata.get("streams", [])
    if metadata.get("format", {}).get("format_name") != "wav" or len(streams) != 1:
        return ["expected a WAV container with one audio stream"]

    stream = streams[0]
    rate = stream.get("sample_rate", "unknown")
    channels = stream.get("channels", "unknown")
    codec = stream.get("codec_name", "unknown")
    bits = stream.get("bits_per_sample", "unknown")
    problems = []
    if rate != "24000":
        problems.append(f"sample rate {rate} Hz")
    if channels != 1:
        problems.append(f"channels {channels}")
    if codec not in {"pcm_s16le", "pcm_s16be"} or bits != 16:
        problems.append(f"codec {codec}, {bits} bits per sample")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    directory = Path(hp.audio_root).expanduser().resolve()
    if not directory.is_dir():
        parser.error(f"configured audio_root does not exist: {directory}")

    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        parser.error("ffprobe is required and must be on PATH (it comes with FFmpeg)")

    print(f"Searching for WAV files under {directory}", flush=True)
    wav_files = sorted(path for path in directory.rglob("*") if path.suffix.lower() == ".wav"
                       and not path.is_dir())
    if not wav_files:
        parser.error(f"no WAV files found under {directory}")

    total = len(wav_files)
    print(f"Found {total:,} WAV files. Checking formats.", flush=True)
    failed = 0
    for index, path in enumerate(wav_files, start=1):
        try:
            problems = check_wav(ffprobe, path)
        except subprocess.TimeoutExpired:
            problems = [f"ffprobe timed out after {PROBE_TIMEOUT_SECONDS} seconds"]
        if problems:
            failed += 1
            print(f"{path.relative_to(directory)}: {'; '.join(problems)}", flush=True)
        if index == 1 or index % PROGRESS_INTERVAL == 0:
            print(f"Progress: {index:,}/{total:,} checked, {failed:,} failed.", flush=True)

    print(f"Checked {total:,} WAV files. {total - failed:,} passed, {failed:,} failed.", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
