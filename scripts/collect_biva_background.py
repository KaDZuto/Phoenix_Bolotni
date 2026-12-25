#!/usr/bin/env python3
"""Extract cautiously selected negative windows from the BiVA soundscape.

Only five-second windows with no expert annotation (with a configurable guard
interval) are used. This is not species-labelled data, and one continuous
recording must remain one group in any train/validation/test split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

BASE = "https://catalogue.ceh.ac.uk/datastore/eidchub/be5639e9-75e9-4aa3-afdd-65ba80352591/"
DOI = "https://doi.org/10.5285/be5639e9-75e9-4aa3-afdd-65ba80352591"
LICENSE = "Open Government Licence v3.0; © University of Salford"
UA = "PhoenixBolotniCoursework/1.0 (research reuse; see OGL v3 attribution)"
FILES = (
    "PKTEST_0-1_20150625_120000",
    "PKTEST_0-1_20150625_150641",
    "PKTEST_0-1_20150625_181322",
    "PKTEST_0-1_20150625_212003",
    "PKTEST_0-1_20150625_233432",
)


def get_bytes(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": UA}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    request = urllib.request.Request(url, headers=headers)
    last_error = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
                if byte_range is not None and response.status != 206:
                    raise IOError(f"server ignored byte range (HTTP {response.status})")
                return data
        except Exception as exc:
            last_error = exc
            if attempt < 4:
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_error}")


def wav_header(url: str) -> tuple[int, int, int, int, int]:
    """Return (data offset, channels, sample rate, bits/sample, data bytes)."""
    header = get_bytes(url, (0, 65535))
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError(f"Not a RIFF/WAVE file: {url}")
    channels = sample_rate = bits = data_offset = data_bytes = None
    offset = 12
    while offset + 8 <= len(header):
        chunk_id = header[offset : offset + 4]
        chunk_size = int.from_bytes(header[offset + 4 : offset + 8], "little")
        chunk_start = offset + 8
        if chunk_id == b"fmt ":
            fmt = header[chunk_start : chunk_start + min(chunk_size, 40)]
            audio_format = int.from_bytes(fmt[0:2], "little")
            channels = int.from_bytes(fmt[2:4], "little")
            sample_rate = int.from_bytes(fmt[4:8], "little")
            bits = int.from_bytes(fmt[14:16], "little")
            if audio_format != 1:
                raise ValueError(f"Expected PCM WAV, got format {audio_format}: {url}")
        if chunk_id == b"data":
            data_offset = chunk_start
            data_bytes = chunk_size
            break
        offset = chunk_start + chunk_size + (chunk_size % 2)
    if None in (channels, sample_rate, bits, data_offset, data_bytes):
        raise ValueError(f"Could not parse WAV header: {url}")
    if bits != 16:
        raise ValueError(f"Expected 16-bit PCM, got {bits}-bit: {url}")
    return data_offset, channels, sample_rate, bits, data_bytes


def read_annotation(url: str) -> list[tuple[float, float, str]]:
    text = get_bytes(url).decode("utf-8-sig", errors="replace")
    rows = csv.DictReader(io.StringIO(text), delimiter="\t")
    intervals = []
    for row in rows:
        try:
            begin = float(row["Begin Time (s)"])
            end = float(row["End Time (s)"])
        except (KeyError, TypeError, ValueError):
            continue
        category = (row.get("Sound category") or "").strip()
        intervals.append((begin, end, category))
    return intervals


def unannotated_windows(
    intervals: list[tuple[float, float, str]], guard: float, stride: float,
    clip_seconds: float, recording_duration: float,
) -> list[float]:
    """Candidate starts not overlapping any expert mark plus guard interval."""
    blocked = [(max(0.0, start - guard), end + guard) for start, end, _ in intervals]
    result = []
    t = 0.0
    while t + clip_seconds <= recording_duration:
        if not any(t < stop and t + clip_seconds > start for start, stop in blocked):
            result.append(t)
        t += stride
    return result


def annotation_name(stem: str, listing: str) -> str:
    # The final suffix differs between files; discover the exact published
    # annotation name from the directory listing rather than guessing.
    matches = re.findall(r'href="([^"]*' + re.escape(stem) + r'-Table1-[^"]+\.txt)"', listing)
    if len(matches) != 1:
        raise RuntimeError(f"Could not uniquely find BiVA annotation for {stem}: {matches}")
    return matches[0]


def candidates_for(stem: str, guard: float, stride: float, clip_seconds: float, recording_duration: float, listing: str):
    intervals = read_annotation(BASE + annotation_name(stem, listing))
    return [(stem, t) for t in unannotated_windows(intervals, guard, stride, clip_seconds, recording_duration)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="dataset_pilot/_noise")
    parser.add_argument("--max-files", type=int, default=60)
    parser.add_argument("--clip-seconds", type=float, default=5.0)
    parser.add_argument("--guard-seconds", type=float, default=5.0)
    parser.add_argument("--candidate-stride", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_files < 1 or args.clip_seconds <= 0 or args.candidate_stride <= 0:
        parser.error("max-files, clip-seconds and candidate-stride must be positive")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    listing = get_bytes(BASE).decode("utf-8", errors="replace")
    # Public files are 2-2.15 GB WAVs; only headers, annotations, and selected
    # PCM byte ranges are transferred, never the complete soundscape files.
    candidates = []
    for stem in FILES:
        audio_url = BASE + stem + ".wav"
        data_offset, channels, sample_rate, bits, data_bytes = wav_header(audio_url)
        if (channels, sample_rate, bits) != (2, 48000, 16):
            raise ValueError(f"Unexpected BiVA format for {stem}: {(channels, sample_rate, bits)}")
        duration = data_bytes / (channels * (bits // 8) * sample_rate)
        candidates.extend(
            (stem, start, data_offset, channels, sample_rate, bits)
            for stem, start in candidates_for(
                stem, args.guard_seconds, args.candidate_stride, args.clip_seconds, duration, listing
            )
        )
    if not candidates:
        raise RuntimeError("No unannotated candidate windows found")

    random.Random(args.seed).shuffle(candidates)
    selected = candidates[: args.max_files]
    manifest = []
    for idx, (stem, start, data_offset, channels, sample_rate, bits) in enumerate(selected):
        frames = round(args.clip_seconds * sample_rate)
        frame_bytes = channels * (bits // 8)
        first = data_offset + round(start * sample_rate) * frame_bytes
        raw = get_bytes(BASE + stem + ".wav", (first, first + frames * frame_bytes - 1))
        if len(raw) != frames * frame_bytes:
            raise IOError(f"Short range response for {stem} at {start:.2f}s")
        safe_stem = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8]
        filename = f"biva_{safe_stem}_{round(start * 1000):09d}.wav"
        target = out / filename
        with wave.open(str(target), "wb") as output:
            output.setnchannels(channels)
            output.setsampwidth(bits // 8)
            output.setframerate(sample_rate)
            output.writeframes(raw)
        entry = {
            "filename": filename,
            "recording_id": "biva_chernobyl_20150625_single_soundscape",
            "class_name": "_noise",
            "start_seconds": round(start, 3),
            "duration_seconds": args.clip_seconds,
            "source_dataset": "BiVA",
            "source_recording": stem + ".wav",
            "annotation_source": stem + "-Table1 expert annotation text file",
            "negative_window_policy": "No expert annotation intersects the window plus guard interval; not a claim that all non-bird sounds are absent.",
            "guard_seconds": args.guard_seconds,
            "license": LICENSE,
            "license_url": "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
            "doi": DOI,
            "authors": "Kendrick, P.; Barçante, L.; Beresford, N.A.; Gashchak, S.; Wood, M.D.",
            "location": "Buryakovka, Chernobyl Exclusion Zone, Ukraine",
            "reviewed": False,
        }
        (out / (filename + ".json")).write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append(entry)
        time.sleep(0.2)

    manifest_path = out / "attribution_biva.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Extracted {len(manifest)} clips from one BiVA continuous recording to {out}.")
    print("Keep all clips with recording_id=biva_chernobyl_20150625_single_soundscape in one split.")
    print("The dataset is a negative/background source, not species-labelled or Russian field data.")


if __name__ == "__main__":
    main()
