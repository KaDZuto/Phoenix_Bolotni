#!/usr/bin/env python3
"""Fetch a small, non-bird ESC-50 subset as pilot background examples.

ESC-50 is CC BY-NC 3.0 (educational/non-commercial use only). This script keeps
per-clip source IDs and attribution metadata, excludes bird/chicken/crow classes,
and downloads only selected environmental/noise clips from the official archive.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

URL = "https://codeload.github.com/karoldvl/ESC-50/zip/refs/heads/master"
USER_AGENT = "PhoenixBolotniCoursework/1.0 (non-commercial educational research)"
LICENSE = "CC BY-NC 3.0; see https://github.com/karoldvl/ESC-50/blob/master/LICENSE"
SELECTED = {
    "rain", "sea_waves", "crackling_fire", "crickets", "water_drops", "wind",
    "thunderstorm", "pouring_water", "insects", "engine", "train", "car_horn",
    "airplane", "siren", "footsteps", "church_bells", "chainsaw", "helicopter",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="dataset_pilot/_noise")
    parser.add_argument("--max-files", type=int, default=120)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()

    manifest = []
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_name = next(name for name in archive.namelist() if name.endswith("meta/esc50.csv"))
        license_name = next(name for name in archive.namelist() if name.endswith("LICENSE"))
        attribution_text = archive.read(license_name).decode("utf-8", errors="replace")
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open(csv_name), encoding="utf-8")))
        # Cache attribution by original Freesound source, not each ESC-50 take.
        attribution_by_source = {}
        for match in re.finditer(
            r"^\s*-\s*\[([^\]]+\.ogg)\]:\s*(.*?)\s*\[([^\]]+)\]\s*$",
            attribution_text,
            flags=re.MULTILINE,
        ):
            attribution_by_source[match.group(1)] = (match.group(2).strip(), match.group(3).strip())
        chosen = [row for row in rows if row["category"] in SELECTED]
        for row in chosen:
            if len(manifest) >= args.max_files:
                break
            # Pin the source file in the manifest: different takes/clips of one
            # Freesound upload must not leak across train/validation/test.
            audio_name = next(
                name for name in archive.namelist()
                if name.endswith("/audio/" + row["filename"])
            )
            # ESC-50 CSV filenames append the class target ID (e.g.
            # 1-101296-A-19.wav), while LICENSE lists the original Freesound
            # derivative as 1-101296-A.ogg. Match that actual source key.
            source_clip_name = row["filename"].rsplit("-", 1)[0] + ".ogg"
            attribution = attribution_by_source.get(source_clip_name)
            original_description, original_license = attribution or ("", "")
            normalized_source_license = original_license.upper().replace(" ", "").replace("_", "-")
            if not normalized_source_license or not any(
                allowed in normalized_source_license
                for allowed in ("CC0", "CC-BY", "CC-BY-NC")
            ):
                continue
            output_name = f"esc50_{row['src_file']}_{row['take']}_{row['category']}.wav"
            (out / output_name).write_bytes(archive.read(audio_name))
            entry = {
                "filename": output_name,
                "recording_id": f"freesound_{row['src_file']}",
                "class_name": "_noise",
                "source_category": row["category"],
                "esc50_fold": int(row["fold"]),
                "freesound_source_id": row["src_file"],
                "take": row["take"],
                "license": LICENSE,
                "original_clip_license": original_license,
                "original_clip_attribution": original_description,
                "original_clip_source_url": re.search(r"\((https?://[^)]+)\)", original_description).group(1)
                    if re.search(r"\((https?://[^)]+)\)", original_description) else "",
                "source_dataset": "ESC-50",
                "source_url": "https://github.com/karoldvl/ESC-50",
                "reviewed": False,
                "label_note": "Non-bird environmental class; verify audio before research use.",
            }
            (out / (output_name + ".json")).write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest.append(entry)

    (out / "attribution_esc50.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    expected = {entry["filename"] for entry in manifest}
    expected |= {name + ".json" for name in expected}
    stale = [path for path in out.glob("esc50_*") if path.name not in expected]
    for path in stale:
        path.unlink()
    print(f"Downloaded {len(manifest)} background clips into {out}.")
    if stale:
        print(f"Removed {len(stale)} stale ESC-50 file(s) without current attribution.")
    print("ESC-50 is CC BY-NC 3.0; this pilot must remain non-commercial and cite the dataset/clip sources.")


if __name__ == "__main__":
    main()
