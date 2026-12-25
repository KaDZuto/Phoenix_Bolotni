#!/usr/bin/env python3
"""Focused, disk-aware Hugging Face bird-audio training pipeline.

Replaces the noisy 79-class Colab notebook with a reproducible local run:
10 priority species + `_noise` (other birds) + `_background` (FSD50K),
grouped split by observer/uploader, validation-only threshold calibration,
single test evaluation, plots and a Markdown report.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

TARGET_SPECIES = [
    ("carduelis_carduelis", "Carduelis carduelis", "Черноголовый щегол"),
    ("coloeus_monedula", "Coloeus monedula", "Галка"),
    ("columba_palumbus", "Columba palumbus", "Вяхирь"),
    ("corvus_frugilegus", "Corvus frugilegus", "Грач"),
    ("fringilla_coelebs", "Fringilla coelebs", "Зяблик"),
    ("hirundo_rustica", "Hirundo rustica", "Деревенская ласточка"),
    ("parus_major", "Parus major", "Большая синица"),
    ("pica_pica", "Pica pica", "Обыкновенная сорока"),
    ("strix_aluco", "Strix aluco", "Обыкновенная неясыть"),
    ("turdus_merula", "Turdus merula", "Чёрный дрозд"),
]
SLUG_TO_SCI = {slug: sci for slug, sci, _ in TARGET_SPECIES}
SLUG_TO_RU = {slug: ru for slug, _, ru in TARGET_SPECIES}
SCI_TO_SLUG = {sci.casefold(): slug for slug, sci, _ in TARGET_SPECIES}
NOISE = "_noise"
BACKGROUND = "_background"
REJECT = "_reject"

HF_REPO = "SaiPavankumar22/bird-sounds"
HF_MANIFEST = "manifests/permissive_only.csv"
FSD_REPO = "Fhrozen/FSD50k"
TARGET_SR = 32_000
CLIP_SECONDS = 5.0
CLIP_SAMPLES = int(TARGET_SR * CLIP_SECONDS)
N_FFT = 1024
HOP = 320
N_MELS = 128
N_FRAMES = CLIP_SAMPLES // HOP + 1
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)

BG_GROUPS = {
    "background_rain": {"rain", "rainfall", "thunderstorm", "raindrops", "rain on surface"},
    "background_wind": {"wind", "wind noise", "wind gust", "wind blowing"},
    "background_vehicle": {
        "vehicle", "motor vehicle", "motor vehicle road", "car", "car passing by",
        "car horn", "traffic noise", "traffic noise and roadway noise", "truck",
        "motorcycle", "train", "rail transport", "bus", "engine", "engine starting",
    },
    "background_forest_proxy": {
        "forest", "woods", "cricket", "insect", "frog", "rustling leaves", "stream", "river", "water",
    },
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", default=".")
    p.add_argument("--out-dir", default="hf_run_v3")
    p.add_argument("--cache-dir", default=".cache_hf")
    p.add_argument("--docs-dir", default="docs")
    p.add_argument("--max-per-species", type=int, default=15)
    p.add_argument("--max-unknown-per-taxon", type=int, default=3)
    p.add_argument("--max-unknown-birds", type=int, default=96)
    p.add_argument("--background-per-type", type=int, default=40)
    p.add_argument("--windows-per-recording", type=int, default=2)
    p.add_argument("--epochs", type=int, default=22)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr-backbone", type=float, default=2e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--download-workers", type=int, default=4)
    p.add_argument("--keep-raw", action="store_true", help="Do not delete downloaded raw audio after features are cached.")
    args = p.parse_args()
    args.project_root = Path(args.project_root).resolve()
    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def disk_free_gb(path: Path) -> float:
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize / (1024 ** 3)


def dir_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 ** 3)


def clean_text(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def normalize_label(value) -> str:
    return re.sub(r"[^a-z0-9]+", " ", clean_text(value).casefold()).strip()


def is_cc0(value) -> bool:
    s = clean_text(value).casefold().replace(" ", "")
    return "cc0" in s or "publicdomain/zero" in s or "creativecommonszero" in s


def license_is_cc0_or_ccby(value) -> bool:
    s = clean_text(value).casefold()
    compact = re.sub(r"[^a-z0-9]+", "", s)
    if any(x in s for x in ("noncommercial", "sampling+", "no derivatives", "share alike")):
        return False
    if re.search(r"(^|[^a-z])nc([^a-z]|$)", s) or re.search(r"(^|[^a-z])nd([^a-z]|$)", s):
        return False
    return (
        "cc0" in compact or "publicdomainzero" in compact or "/zero/" in s
        or "creativecommons.org/licenses/by/" in s or "cc-by" in s or "cc by" in s
    )


def map_repo_path(row) -> str:
    raw = clean_text(row["path"]).replace("\\", "/")
    if raw.startswith("audio/inat/"):
        return raw
    parts = list(PurePosixPath(raw).parts)
    if "inat" in parts:
        idx = parts.index("inat")
        tail = parts[idx + 1:]
        if len(tail) >= 2:
            return PurePosixPath("audio", "inat", *tail).as_posix()
    sci = clean_text(row.get("binomial", "Unknown species")).replace(" ", "_")
    return PurePosixPath("audio", "inat", sci, Path(raw).name).as_posix()


def make_group_id(row) -> str:
    observer = clean_text(row.get("observer"))
    if observer and observer.casefold() not in {"nan", "none", "unknown", "n/a"}:
        return "inat_observer:" + observer.casefold()
    return "inat_clip:" + clean_text(row.get("clip_id", row.get("path", "unknown")))


def select_bird_records(cache: Path, args) -> tuple[pd.DataFrame, Path]:
    manifest_path = Path(hf_hub_download(
        repo_id=HF_REPO, filename=HF_MANIFEST, repo_type="dataset",
        revision="main", local_dir=str(cache),
    ))
    raw = pd.read_csv(manifest_path)
    need = {"clip_id", "path", "binomial", "source", "license", "observer", "url"}
    missing = need - set(raw.columns)
    if missing:
        raise RuntimeError(f"Missing manifest columns: {sorted(missing)}")
    base = raw[raw["source"].astype(str).str.casefold().isin({"inaturalist", "inat", "inaturalist.org"})].copy()
    base = base[base["license"].map(is_cc0)].dropna(subset=["path", "binomial"]).copy()
    base["binomial_norm"] = base["binomial"].astype(str).str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)
    base["repo_path"] = base.apply(map_repo_path, axis=1)
    base["group_id"] = base.apply(make_group_id, axis=1)
    base["recording_id"] = "inat_" + base["clip_id"].astype(str)
    base = base.drop_duplicates(subset=["repo_path"]).reset_index(drop=True)

    chosen = []
    for slug, sci, ru in TARGET_SPECIES:
        part = base[base["binomial_norm"] == sci.casefold()].copy()
        if part.empty:
            print(f"WARN: no CC0 recordings for {sci}")
            continue
        part = part.sort_values("recording_id").drop_duplicates("group_id")
        if len(part) > args.max_per_species:
            part = part.sample(args.max_per_species, random_state=args.seed)
        part["label"] = slug
        part["species_ru"] = ru
        part["background_type"] = ""
        chosen.append(part)

    known_groups = set(base.loc[base["binomial_norm"].isin({s.casefold() for _, s, _ in TARGET_SPECIES}), "group_id"])
    unknown_pool = base[~base["binomial_norm"].isin({s.casefold() for _, s, _ in TARGET_SPECIES})].copy()
    unknown_parts = []
    for taxon, part in unknown_pool.groupby("binomial_norm"):
        part = part.sort_values("recording_id").drop_duplicates("group_id")
        part = part[~part["group_id"].isin(known_groups)]
        if len(part) > args.max_unknown_per_taxon:
            part = part.sample(args.max_unknown_per_taxon, random_state=args.seed)
        if not part.empty:
            unknown_parts.append(part)
    if unknown_parts:
        unknown = pd.concat(unknown_parts, ignore_index=True)
        if len(unknown) > args.max_unknown_birds:
            unknown = unknown.sample(args.max_unknown_birds, random_state=args.seed).reset_index(drop=True)
        unknown["label"] = NOISE
        unknown["species_ru"] = "Неизвестный вид птицы / вне списка"
        unknown["background_type"] = ""
        chosen.append(unknown)

    birds = pd.concat(chosen, ignore_index=True).drop_duplicates("repo_path").reset_index(drop=True)
    birds["source"] = "iNaturalist CC0 via Hugging Face"
    birds["license"] = "CC0 1.0"
    birds["license_url"] = "https://creativecommons.org/publicdomain/zero/1.0/"
    birds["attribution"] = birds.apply(
        lambda r: f"{clean_text(r['observer']) or 'unknown observer'}; iNaturalist observation {clean_text(r['url'])}", axis=1
    )
    birds["source_url"] = birds["url"].astype(str)
    birds["recordist"] = birds["observer"].fillna("Unknown").astype(str)
    birds["observed_species"] = birds["binomial"].astype(str)
    return birds, manifest_path


def first_present(row, keys, default=""):
    for key in keys:
        if key in row and pd.notna(row[key]) and clean_text(row[key]):
            return row[key]
    return default


def find_fsd_meta(fname, metadata):
    keys = {str(fname), f"{fname}.wav"}
    if isinstance(metadata, dict):
        for key in keys:
            if key in metadata:
                return metadata[key]
    if isinstance(metadata, list):
        for item in metadata:
            if clean_text(item.get("fname", item.get("id", ""))) in keys:
                return item
    return {}


def select_background(cache: Path, args) -> tuple[pd.DataFrame, list[Path]]:
    dev_path = Path(hf_hub_download(
        repo_id=FSD_REPO, filename="labels/dev.csv", repo_type="dataset",
        revision="main", local_dir=str(cache),
    ))
    meta_path = Path(hf_hub_download(
        repo_id=FSD_REPO, filename="metadata/dev_clips_info_FSD50K.json", repo_type="dataset",
        revision="main", local_dir=str(cache),
    ))
    dev = pd.read_csv(dev_path)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = []
    for _, row in dev.iterrows():
        labels = [normalize_label(x.strip(" []{}\"'")) for x in re.split(r"[,;|]", clean_text(row.get("labels"))) if clean_text(x)]
        if any("bird" in x or x in {"crow", "gull and seagull", "chicken and rooster", "fowl"} for x in labels):
            continue
        bg_group = None
        for group, aliases in BG_GROUPS.items():
            if any(label in aliases for label in labels):
                bg_group = group
                break
        if bg_group is None:
            continue
        fname = clean_text(row["fname"])
        if fname.endswith(".0"):
            fname = fname[:-2]
        meta = find_fsd_meta(fname, metadata)
        license_value = first_present(meta, ["license", "license_url", "license_name", "license_short"])
        if not license_is_cc0_or_ccby(license_value):
            continue
        uploader = clean_text(first_present(meta, ["uploader", "username", "user", "author"], "Unknown")) or "Unknown"
        title = clean_text(first_present(meta, ["title"], ""))
        rows.append({
            "clip_id": fname,
            "recording_id": f"fsd_{fname}",
            "group_id": f"fsd_uploader:{uploader.casefold()}" if uploader.casefold() != "unknown" else f"fsd_clip:{fname}",
            "repo_path": f"clips/dev/{fname}.wav",
            "label": BACKGROUND,
            "species_ru": "Фоновый звук",
            "background_type": bg_group,
            "observed_species": ", ".join(labels),
            "source": "FSD50K / Freesound",
            "source_url": f"https://freesound.org/s/{fname}/",
            "license": clean_text(license_value),
            "license_url": clean_text(license_value),
            "attribution": f"{uploader}; {title}; FSD50K clip {fname}",
            "recordist": uploader,
            "observer": uploader,
            "binomial": "",
        })
    bg = pd.DataFrame(rows)
    if bg.empty:
        raise RuntimeError("No FSD50K background clips survived label/license filtering.")
    parts = []
    for group, part in bg.groupby("background_type"):
        part = part.drop_duplicates("recording_id")
        if len(part) > args.background_per_type:
            part = part.sample(args.background_per_type, random_state=args.seed)
        parts.append(part)
    bg = pd.concat(parts, ignore_index=True)
    return bg, [dev_path, meta_path]


def download_records(records: pd.DataFrame, cache: Path, raw_dir: Path, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(set(records["repo_path"].astype(str)))
    results, errors = {}, []

    def one(repo_path):
        local = raw_dir / repo_path
        if local.is_file() and local.stat().st_size > 1024:
            return repo_path, str(local), None
        for attempt in range(3):
            try:
                downloaded = Path(hf_hub_download(
                    repo_id=HF_REPO if repo_path.startswith("audio/") else FSD_REPO,
                    filename=repo_path, repo_type="dataset", revision="main",
                    local_dir=str(raw_dir),
                ))
                if downloaded.is_file() and downloaded.stat().st_size > 1024:
                    return repo_path, str(downloaded), None
                raise RuntimeError("downloaded file is empty")
            except Exception as exc:
                if attempt == 2:
                    return repo_path, None, repr(exc)
                time.sleep(1.5 * (attempt + 1))
        return repo_path, None, "unreachable"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, p) for p in paths]
        for future in as_completed(futures):
            repo_path, local, error = future.result()
            if error is None:
                results[repo_path] = local
            else:
                errors.append({"repo_path": repo_path, "error": error})
    records = records.copy()
    records["download_path"] = records["repo_path"].map(results)
    records["audio_path"] = records["download_path"]
    bad = pd.DataFrame(errors)
    print(f"Downloaded {len(results)}/{len(paths)} source files; errors={len(errors)}")
    if results:
        print(f"Free space after download: {disk_free_gb(cache):.1f} GB")
    return records, bad


def linear_resample(wav: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> np.ndarray:
    if src_sr == dst_sr or len(wav) == 0:
        return wav.astype(np.float32)
    ratio = dst_sr / float(src_sr)
    out_len = max(1, int(len(wav) * ratio))
    positions = np.arange(out_len, dtype=np.float64) / ratio
    return np.interp(positions, np.arange(len(wav)), wav).astype(np.float32)


def read_audio(path: Path, decoded_dir: Path) -> np.ndarray:
    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1).astype(np.float32)
    except Exception:
        decoded_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]
        decoded = decoded_dir / f"{key}.wav"
        if not decoded.exists():
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path),
                   "-vn", "-ac", "1", "-c:a", "pcm_s16le", str(decoded)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if proc.returncode != 0 or not decoded.exists():
                raise RuntimeError(proc.stderr[-300:] or "ffmpeg failed")
        wav, sr = sf.read(str(decoded), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1).astype(np.float32)
    return np.clip(linear_resample(wav, int(sr)), -1.0, 1.0)


def pick_windows(wav: np.ndarray, max_windows: int) -> list[int]:
    if len(wav) <= CLIP_SAMPLES:
        return [0]
    hop = max(1, TARGET_SR // 10)
    frames = np.lib.stride_tricks.sliding_window_view(wav, hop)[::hop]
    energy = np.sum(frames ** 2, axis=1)
    energy_win = max(1, CLIP_SAMPLES // hop)
    score = np.convolve(energy, np.ones(energy_win, dtype=np.float32), mode="valid")
    first = int(np.argmax(score))
    if max_windows < 2:
        return [first]
    guard = CLIP_SAMPLES
    masked = score.copy()
    lo, hi = max(0, first - guard // hop), min(len(score), first + guard // hop + 1)
    masked[lo:hi] = -1.0
    second = int(np.argmax(masked)) if masked.max() >= 0 else None
    starts = [first * hop]
    if second is not None and second * hop != starts[0]:
        starts.append(second * hop)
    return starts[:max_windows]


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def make_mel_bank():
    n_freqs = N_FFT // 2 + 1
    points = np.linspace(hz_to_mel(0.0), hz_to_mel(TARGET_SR / 2.0), N_MELS + 2)
    bins = np.clip(np.floor((N_FFT + 1) * mel_to_hz(points) / TARGET_SR).astype(int), 0, n_freqs - 1)
    bank = np.zeros((N_MELS, n_freqs), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        a, b, c = map(int, bins[m - 1:m + 2])
        if b > a:
            bank[m - 1, a:b + 1] = (np.arange(a, b + 1) - a) / float(b - a)
        if c > b:
            bank[m - 1, b:c + 1] = (c - np.arange(b, c + 1)) / float(c - b)
    return torch.from_numpy(bank)


MEL_BANK = make_mel_bank()
HANN = torch.hann_window(N_FFT, periodic=True)


def wav_to_logmel(wav: np.ndarray) -> np.ndarray:
    x = torch.as_tensor(wav, dtype=torch.float32)
    if x.numel() > CLIP_SAMPLES:
        x = x[:CLIP_SAMPLES]
    elif x.numel() < CLIP_SAMPLES:
        x = F.pad(x, (0, CLIP_SAMPLES - x.numel()))
    stft = torch.stft(x, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
                      window=HANN, center=True, pad_mode="constant", return_complex=True)
    mel = MEL_BANK @ (stft.abs() ** 2)
    logmel = torch.log(torch.clamp(mel, min=1e-10))
    logmel = (logmel - logmel.mean()) / (logmel.std(unbiased=False) + 1e-6)
    return logmel.numpy().astype(np.float32)


def build_windows(records: pd.DataFrame, out_dir: Path, decoded_dir: Path, max_windows: int) -> pd.DataFrame:
    clips_dir = out_dir / "clips"
    feats_dir = out_dir / "features"
    clips_dir.mkdir(parents=True, exist_ok=True)
    feats_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    skipped = []
    for _, row in records.iterrows():
        path = row.get("audio_path")
        if not isinstance(path, str) or not Path(path).is_file():
            skipped.append({"recording_id": row.get("recording_id"), "reason": "missing download"})
            continue
        try:
            wav = read_audio(Path(path), decoded_dir)
            if len(wav) == 0:
                raise RuntimeError("empty audio")
            starts = pick_windows(wav, max_windows)
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", clean_text(row["recording_id"]))[:100]
            for idx, start in enumerate(starts):
                clip = np.pad(wav[start:start + CLIP_SAMPLES], (0, max(0, CLIP_SAMPLES - (len(wav) - start))))
                clip = clip[:CLIP_SAMPLES].astype(np.float32)
                stem = f"{safe}_seg{idx:02d}"
                clip_path = clips_dir / clean_text(row["label"]) / f"{stem}.wav"
                feat_path = feats_dir / f"{stem}.npy"
                clip_path.parent.mkdir(parents=True, exist_ok=True)
                if not clip_path.exists():
                    sf.write(str(clip_path), clip, TARGET_SR, subtype="PCM_16")
                if not feat_path.exists():
                    np.save(feat_path, wav_to_logmel(clip))
                item = row.to_dict()
                item.update({"path": str(clip_path), "feature_path": str(feat_path),
                             "segment_index": idx, "start_sec": float(start / TARGET_SR)})
                rows.append(item)
        except Exception as exc:
            skipped.append({"recording_id": row.get("recording_id"), "reason": repr(exc)})
    manifest = pd.DataFrame(rows).drop_duplicates("path").reset_index(drop=True)
    if manifest.empty:
        raise RuntimeError("No 5-second windows could be created.")
    if skipped:
        pd.DataFrame(skipped).to_csv(out_dir / "skipped_recordings.csv", index=False)
        print(f"Skipped {len(skipped)} source recordings; see skipped_recordings.csv")
    return manifest


def grouped_split(manifest: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    counts = manifest.groupby("label")["group_id"].nunique()
    eligible = counts[counts >= 5].index.tolist()
    dropped = sorted(set(manifest.label) - set(eligible))
    if dropped:
        print("Classes excluded (<5 independent groups):", dropped)
    data = manifest[manifest.label.isin(eligible)].reset_index(drop=True)
    if data.label.nunique() < 3:
        raise RuntimeError("Fewer than three usable classes remain.")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(sgkf.split(data, data.label, groups=data.group_id))
    idx = {
        "test": folds[0][1],
        "val": folds[1][1],
        "train": np.concatenate([folds[2][1], folds[3][1], folds[4][1]]),
    }
    splits = {name: data.iloc[ids].reset_index(drop=True) for name, ids in idx.items()}
    sets = {name: set(df.group_id) for name, df in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if sets[a] & sets[b]:
            raise RuntimeError(f"group_id leakage between {a} and {b}")
    rec_sets = {name: set(df.recording_id) for name, df in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if rec_sets[a] & rec_sets[b]:
            raise RuntimeError(f"recording_id leakage between {a} and {b}")
    for name, df in splits.items():
        print(f"{name}: {len(df)} windows, {df.group_id.nunique()} groups, "
              f"{df.label.nunique()} classes")
    return splits


class LogMelDataset(Dataset):
    def __init__(self, df: pd.DataFrame, class_to_idx: dict[str, int], train: bool = False):
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        mel = np.load(row.feature_path).astype(np.float32)
        x = torch.from_numpy(np.repeat(mel[None, :, :], 3, axis=0))
        if self.train:
            if random.random() < 0.6:
                width = random.randint(4, 12)
                start = random.randint(0, max(0, N_MELS - width))
                x[:, start:start + width, :] = 0.0
            if random.random() < 0.6:
                width = random.randint(8, 40)
                start = random.randint(0, max(0, N_FRAMES - width))
                x[:, :, start:start + width] = 0.0
            if random.random() < 0.3:
                x = x + torch.randn_like(x) * 0.01
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x, int(self.class_to_idx[row.label])


def make_loaders(splits, class_to_idx, batch_size, device):
    train_ds = LogMelDataset(splits["train"], class_to_idx, train=True)
    counts = np.bincount([class_to_idx[x] for x in splits["train"].label], minlength=len(class_to_idx))
    weights = 1.0 / np.maximum(counts, 1)
    sample_weights = [weights[class_to_idx[x]] for x in splits["train"].label]
    sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double),
                                    num_samples=len(sample_weights), replacement=True)
    pin = device.startswith("cuda")
    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=pin),
        "val": DataLoader(LogMelDataset(splits["val"], class_to_idx), batch_size=batch_size, shuffle=False,
                          num_workers=0, pin_memory=pin),
        "test": DataLoader(LogMelDataset(splits["test"], class_to_idx), batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=pin),
    }
    return loaders, counts


def build_model(n_classes: int, device: str):
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    return model.to(device)


def run_eval(model, loader, criterion, device):
    model.eval()
    ys, ps, probs, losses = [], [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            losses.append(float(loss.item()))
            ys.extend(y.cpu().tolist())
            ps.extend(logits.argmax(1).cpu().tolist())
            probs.extend(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return float(np.mean(losses)), np.array(ys), np.array(ps), np.stack(probs)


def train_model(model, loaders, args, device):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW([
        {"params": model.features.parameters(), "lr": args.lr_backbone},
        {"params": model.classifier.parameters(), "lr": args.lr_head},
    ], weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    history, best_f1, best_epoch, best_state, wait = [], -1.0, 0, None, 0

    for epoch in range(1, args.epochs + 1):
        if epoch == 3:
            for param in model.features[6:].parameters():
                param.requires_grad = True
            print("Unfroze final EfficientNet blocks")
        model.train()
        running = []
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running.append(float(loss.item()))
        train_loss = float(np.mean(running))
        val_loss, val_y, val_pred, _ = run_eval(model, loaders["val"], criterion, device)
        val_f1 = float(f1_score(val_y, val_pred, average="macro", zero_division=0))
        scheduler.step(val_f1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_macro_f1": val_f1})
        print(f"Epoch {epoch:02d}/{args.epochs}: train={train_loss:.4f} val={val_loss:.4f} val_macro_f1={val_f1:.4f}")
        if val_f1 > best_f1 + 1e-5:
            best_f1, best_epoch, wait = val_f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping after {wait} epochs without improvement")
                break
    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(history), best_f1, best_epoch


def aggregate_recordings(df, probs, method, class_to_idx=None):
    rows, labels, ids = [], [], []
    for rec, positions in df.groupby("recording_id", sort=False).groups.items():
        positions = np.asarray(list(positions))
        labels_rec = np.unique(df.label.iloc[positions].to_numpy())
        if len(labels_rec) != 1:
            raise RuntimeError(f"Recording {rec} has conflicting labels")
        label = labels_rec[0]
        if class_to_idx is not None:
            label = class_to_idx[label]
        p = probs[positions]
        rows.append(p.mean(axis=0) if method == "mean" else p.max(axis=0))
        labels.append(int(label))
        ids.append(rec)
    return np.stack(rows), np.array(labels), np.array(ids)


def detection_curve(target_scores: np.ndarray, is_target: np.ndarray):
    rows = []
    for tau in np.linspace(0.05, 0.95, 181):
        detected = target_scores >= tau
        precision = precision_score(is_target, detected, zero_division=0)
        recall = recall_score(is_target, detected, zero_division=0)
        f05 = (1.25 * precision * recall) / max(0.25 * precision + recall, 1e-12)
        rows.append({"threshold": float(tau), "precision": precision, "recall": recall, "f05": f05,
                     "accepted": int(detected.sum())})
    return pd.DataFrame(rows)


def choose_threshold(curve: pd.DataFrame, target_precision: float = 0.80):
    qualified = curve[(curve.precision >= target_precision) & (curve.accepted > 0)]
    if not qualified.empty:
        row = qualified.sort_values(["recall", "threshold"], ascending=[False, True]).iloc[0]
        method = f"max recall at precision >= {target_precision:.2f}"
    else:
        row = curve.sort_values(["f05", "threshold"], ascending=[False, True]).iloc[0]
        method = "best F0.5; target precision not reached"
    return float(row.threshold), method, row


def decide_from_probabilities(
    probs: np.ndarray,
    target_threshold: float,
    reject_threshold: float,
    known_idx: list[int],
    noise_idx: int,
    bg_idx: int,
    n_classes: int,
):
    """Return class decision, target score, detection flag and abstention flag.

    `_reject` is not a neural class: it is a rule that refuses to name a class
    when even the most probable output is below a validation-calibrated floor.
    """
    target_score = probs[:, known_idx].sum(axis=1)
    detected = target_score >= target_threshold
    abstain = probs.max(axis=1) < reject_threshold

    pred = np.full(len(probs), n_classes, dtype=int)  # _reject index
    species = np.array(known_idx)[probs[:, known_idx].argmax(axis=1)]
    negative = np.where(probs[:, noise_idx] >= probs[:, bg_idx], noise_idx, bg_idx)
    answer = detected & ~abstain
    pred[answer] = species[answer]
    pred[~detected & ~abstain] = negative[~detected & ~abstain]
    return pred, target_score, detected, abstain


def calibration_curve_for_tau(
    probs: np.ndarray,
    y_true: np.ndarray,
    target_threshold: float,
    known_idx: list[int],
    noise_idx: int,
    bg_idx: int,
    n_classes: int,
):
    """Sweep the abstention floor with the target threshold held fixed."""
    rows = []
    for q in np.concatenate(([0.0], np.linspace(0.05, 0.95, 181))):
        pred, _, _, abstain = decide_from_probabilities(
            probs, target_threshold, float(q), known_idx, noise_idx, bg_idx, n_classes
        )
        rows.append({
            "reject_threshold": float(q),
            "validation_accuracy": float(accuracy_score(y_true, pred)),
            "coverage": float((~abstain).mean()),
            "abstention_rate": float(abstain.mean()),
        })
    return pd.DataFrame(rows)


def joint_calibration(
    probs: np.ndarray,
    y_true: np.ndarray,
    known_idx: list[int],
    noise_idx: int,
    bg_idx: int,
    n_classes: int,
    min_coverage: float = 0.40,
):
    """Choose detection and abstention thresholds together on validation only.

    The score uses macro-F1 over the real classes (so abstentions are penalised
    by lost recall) plus a small accuracy bonus for tie-breaking. A coverage
    floor prevents the degenerate 'always abstain' solution.
    """
    candidates = np.concatenate(([0.0], np.linspace(0.05, 0.95, 181)))
    best = None
    for tau in np.linspace(0.05, 0.95, 181):
        for q in candidates:
            pred, _, _, abstain = decide_from_probabilities(
                probs, float(tau), float(q), known_idx, noise_idx, bg_idx, n_classes
            )
            coverage = float((~abstain).mean())
            if coverage < min_coverage:
                continue
            macro_f1 = float(f1_score(
                y_true, pred, labels=list(range(n_classes)), average="macro", zero_division=0
            ))
            accuracy = float(accuracy_score(y_true, pred))
            score = macro_f1 + 0.05 * accuracy
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "threshold": float(tau),
                    "reject_threshold": float(q),
                    "macro_f1": macro_f1,
                    "accuracy": accuracy,
                    "coverage": coverage,
                }
    if best is None:
        raise RuntimeError("No calibration candidate met the coverage floor")
    return best


def choose_reject_threshold(
    probs: np.ndarray,
    y_true: np.ndarray,
    target_threshold: float,
    known_idx: list[int],
    noise_idx: int,
    bg_idx: int,
    n_classes: int,
):
    """Pick the abstention floor using validation data only.

    Validation has no true `_reject` label, so an abstention is counted as an
    error. The threshold with the best overall validation accuracy wins; ties
    are resolved in favour of the lower threshold (higher answer coverage).
    """
    rows = []
    candidates = np.concatenate(([0.0], np.linspace(0.05, 0.95, 181)))
    for q in candidates:
        pred, _, _, abstain = decide_from_probabilities(
            probs, target_threshold, float(q), known_idx, noise_idx, bg_idx, n_classes
        )
        acc = float(accuracy_score(y_true, pred))
        rows.append({
            "reject_threshold": float(q),
            "validation_accuracy": acc,
            "coverage": float((~abstain).mean()),
            "abstention_rate": float(abstain.mean()),
        })
    curve = pd.DataFrame(rows)
    best = curve.sort_values(["validation_accuracy", "reject_threshold"], ascending=[False, True]).iloc[0]
    return float(best.reject_threshold), curve, best


def make_plots(out_dir, splits, history, curve, threshold, reject_curve, reject_threshold,
               cm, names, per_class, report_path):
    fig_dir = report_path.parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = []

    dist = pd.DataFrame({name: df.label.value_counts() for name, df in splits.items()}).fillna(0).astype(int)
    dist = dist.reindex(sorted(dist.index))
    fig, ax = plt.subplots(figsize=(11, 5))
    bottom = np.zeros(len(dist))
    for name, color in (("train", "#46D6C1"), ("val", "#F3BD62"), ("test", "#FF887A")):
        ax.bar(dist.index, dist[name], bottom=bottom, label=name, color=color)
        bottom += dist[name].to_numpy()
    ax.set_xticks(range(len(dist)))
    ax.set_xticklabels(dist.index, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("5-second windows")
    ax.set_title("Class distribution by split")
    ax.legend()
    fig.tight_layout()
    p = fig_dir / "hf_v3_data_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    plot_paths.append(p)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.epoch, history.train_loss, label="train")
    axes[0].plot(history.epoch, history.val_loss, label="validation")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(history.epoch, history.val_macro_f1, color="#F3BD62")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("macro-F1"); axes[1].set_ylim(0, 1); axes[1].grid(alpha=.3)
    fig.suptitle("Training history")
    fig.tight_layout()
    p = fig_dir / "hf_v3_training_curves.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    plot_paths.append(p)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(curve.threshold, curve.precision, label="precision")
    ax.plot(curve.threshold, curve.recall, label="recall")
    ax.plot(curve.threshold, curve.f05, label="F0.5", linestyle="--")
    ax.axvline(threshold, color="#FF887A", linestyle=":", label=f"selected={threshold:.2f}")
    ax.set_xlabel("Target-detection threshold (validation)"); ax.set_ylim(0, 1.02)
    ax.legend(); ax.grid(alpha=.3); ax.set_title("Validation-only threshold calibration")
    fig.tight_layout()
    p = fig_dir / "hf_v3_threshold_curve.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    plot_paths.append(p)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(reject_curve.reject_threshold, reject_curve.validation_accuracy,
            label="validation accuracy")
    ax.plot(reject_curve.reject_threshold, reject_curve.coverage,
            label="answer coverage", linestyle="--")
    ax.axvline(reject_threshold, color="#FF887A", linestyle=":",
               label=f"selected={reject_threshold:.2f}")
    ax.set_xlabel("Abstention floor on max class probability (validation)")
    ax.set_ylim(0, 1.02)
    ax.legend(); ax.grid(alpha=.3)
    ax.set_title("Validation-only abstention calibration")
    fig.tight_layout()
    p = fig_dir / "hf_v3_reject_curve.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    plot_paths.append(p)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=70, ha="right", fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion matrix — independent test recordings")
    fig.tight_layout()
    p = fig_dir / "hf_v3_confusion_matrix.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    plot_paths.append(p)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(per_class.index, per_class["f1-score"], color="#46D6C1")
    ax.set_xticks(range(len(per_class)))
    ax.set_xticklabels(per_class.index, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("F1"); ax.set_ylim(0, 1); ax.grid(alpha=.3, axis="y")
    ax.set_title("Per-class F1 on test recordings")
    fig.tight_layout()
    p = fig_dir / "hf_v3_per_class_f1.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    plot_paths.append(p)
    return plot_paths


def fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def write_report(report_path: Path, args, summary, plot_paths, splits, history, curve_row, metrics):
    rel = lambda p: os.path.relpath(p, report_path.parent).replace(os.sep, "/")
    lines = [
        "# Обучение на разрешённых аудиоданных Hugging Face / FSD50K",
        "",
        "Этот отчёт создан локальным воспроизводимым конвейером `scripts/train_hf_pipeline.py`.",
        "Он заменяет шумный 79-классовый Colab-ноутбук:<br>",
        "- 10 приоритетных видов птиц + `_noise` (другие птицы) + `_background` (FSD50K);",
        "- разбиение по наблюдателю/загрузчику и отдельно по `recording_id`;",
        "- способ агрегации, порог обнаружения и порог отказа выбираются совместно только на validation;",
        "- test оценивается один раз, на уровне независимых исходных записей.",
        "",
        "## Краткий результат",
        "",
        f"- Устройство: `{summary['device']}`, PyTorch `{summary['torch']}`.",
        f"- Окон: train {summary['counts']['train']} / val {summary['counts']['val']} / test {summary['counts']['test']}.",
        f"- Независимых исходных записей: {summary['source_recordings']['total']} "
        f"(train {summary['source_recordings']['train']}, val {summary['source_recordings']['val']}, "
        f"test {summary['source_recordings']['test']}).",
        f"- Лучший validation window macro-F1: **{fmt(summary['best_val_macro_f1'])}** "
        f"(epoch {summary['best_epoch']}).",
        f"- Test window macro-F1: **{fmt(metrics['window']['macro_f1'])}**, "
        f"balanced accuracy **{fmt(metrics['window']['balanced_accuracy'])}**.",
        f"- Test по независимым записям: macro-F1 **{fmt(metrics['recording']['macro_f1'])}**, "
        f"accuracy **{fmt(metrics['recording']['accuracy'])}**.",
        f"- Обнаружение целевой птицы: precision **{fmt(metrics['detection']['precision'])}**, "
        f"recall **{fmt(metrics['detection']['recall'])}**, F1 **{fmt(metrics['detection']['f1'])}**.",
        f"- Порог обнаружения на validation: **{fmt(summary['threshold'])}**; способ агрегации: `{summary['aggregation']}`; "
        f"калибровка: {summary['threshold_method']}.",
        f"- Выбранная validation-точка: macro-F1 **{fmt(summary['validation_calibration']['macro_f1'])}**, "
        f"accuracy **{fmt(summary['validation_calibration']['accuracy'])}**, "
        f"coverage **{fmt(summary['validation_calibration']['coverage'])}**.",
        f"- Порог отказа (`_reject`) на validation: **{fmt(summary['reject_threshold'])}** "
        f"(доля ответов: {fmt(metrics['coverage'])}, отказов: {fmt(metrics['abstention_rate'])} на test).",
        f"- Доля негативных ответов (`_noise`/`_background`) на test: {fmt(metrics['negative_rate'])}.",
        "",
        "## Графики",
        "",
    ]
    for title, path in zip(
        ["Распределение классов", "Кривые обучения", "Калибровка порога обнаружения",
         "Калибровка отказа", "Матрица ошибок (записи test)", "F1 по классам"],
        plot_paths,
    ):
        lines.append(f"### {title}")
        lines.append(f"![{title}]({rel(path)})")
        lines.append("")
    lines += [
        "## Детали оценки",
        "",
        "Метрики считаются двумя способами: по отдельным 5-секундным окнам и по исходным записям.",
        "Для записей вероятности окон агрегируются (`mean` или `max`; выбор — только по validation),",
        "затем применяются два порога: обнаружение целевой птицы и отказ от ответа.",
        "`_reject` — не нейрон, а правило: если максимальная вероятность класса ниже validation-порога,",
        "система не называет вид, класс или фон. В валидации нет истинных `_reject`, поэтому отказ считается ошибкой;",
        "на test мы отдельно показываем coverage и долю отказов.",
        "",
        "| Уровень | accuracy | macro-F1 | balanced accuracy |",
        "|---|---:|---:|---:|",
    ]
    for level, key in (("Окна", "window"), ("Записи", "recording")):
        m = metrics[key]
        lines.append(f"| {level} | {fmt(m['accuracy'])} | {fmt(m['macro_f1'])} | {fmt(m['balanced_accuracy'])} |")
    lines += [
        "",
        "### Поддержка классов на test (записи)",
        "",
        "| Класс | записей |",
        "|---|---:|",
    ]
    for cls, count in sorted(metrics["support"].items()):
        lines.append(f"| `{cls}` | {count} |")
    lines += [
        "",
        "## Что можно и чего нельзя утверждать",
        "",
        "- Можно: сравнить две постановки (окна vs запись), посмотреть ложные срабатывания на `_noise`/`_background` и цену отказа.",
        "- Обязательно смотреть `recording_classification_report_test.csv`: отдельные целевые виды могут иметь F1 = 0 даже при ненулевом macro-F1.",
        "Если validation выбрала порог отказа `0.000`, coverage = 1.000 означает отсутствие отказов, а не доказанную пользу `_reject`.",
        "- Нельзя: называть модель готовой для полевого мониторинга. Метки iNaturalist заданы на уровне записи, а не на временных интервалах; прослушивание орнитологом не проводилось.",
        "- Нельзя: переносить результат на фауну России. В манифесте нет проверки координат/страны; iNaturalist не подтверждает российское происхождение записей.",
        "- `_noise` — это другие виды птиц, а не тишина; `_background` — FSD50K (rain/wind/vehicle/forest proxy), природа-заместитель не гарантирует запись в лесу.",
        "- ESC-50/BiVA из предыдущего пилота здесь не используются; старый diagnostic smoke-test остаётся отдельным артефактом.",
        "",
        "## Данные, лицензии и воспроизводимость",
        "",
        f"- Птицы: `SaiPavankumar22/bird-sounds`, `manifests/permissive_only.csv`, только iNaturalist CC0. "
        f"Выбрано {summary['sources']['birds']} записей; атрибуция и URL сохранены в `hf_selected_manifest.csv`.",
        f"- Фон: `Fhrozen/FSD50k`, `dev.csv` + `dev_clips_info_FSD50K.json`, только индивидуальные CC0/CC-BY. "
        f"Выбрано {summary['sources']['background']} клипов; NC/Sampling+/ShareAlike исключены.",
        f"- Seed: `{args.seed}`; epochs: `{args.epochs}` (фактически {len(history)}), batch: `{args.batch_size}`.",
        f"- Свободное место: {summary['disk_free_start_gb']:.1f} GB до запуска → {summary['disk_free_end_gb']:.1f} GB после. "
        f"Размер каталога запуска: {summary['run_dir_gb']:.2f} GB. "
        + ("Сырое аудио удалено после кэшивания признаков." if not args.keep_raw else "Сырое аудио оставлено (`--keep-raw`)."),
        "- Повтор: `.venv-phoenix/bin/python scripts/train_hf_pipeline.py --out-dir hf_run_v3`.",
        "- Ноутбук `Phoenix_Bolotni_HF_Training_v2.ipynb` переписан в компактную рабочую версию; старая 53 МБ версия сохранена как `Phoenix_Bolotni_HF_Training_v2_original_backup.ipynb`.",
        "",
        "Артефакты: веса, метрики, предсказания и атрибуция — в каталоге запуска; графики — в `docs/figures/`.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def export_onnx(model, out_dir: Path) -> dict:
    """Export a CPU ONNX copy and verify it against PyTorch logits."""
    model = model.to("cpu").eval()
    onnx_path = out_dir / "best.onnx"
    dummy = torch.randn(1, 3, N_MELS, N_FRAMES, dtype=torch.float32)
    with torch.no_grad():
        torch_logits = model(dummy).detach().cpu().numpy()
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True,
    )
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"input": dummy.numpy()})[0]
    result = {
        "path": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / (1024 ** 2), 2),
        "max_abs_diff": float(np.max(np.abs(torch_logits - onnx_logits))),
    }
    save_json(out_dir / "onnx_check.json", result)
    return result


def main():
    args = parse_args()
    root = args.project_root
    out = (root / args.out_dir).resolve()
    cache = (root / args.cache_dir).resolve()
    docs = (root / args.docs_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    free_start = disk_free_gb(root)
    print(f"Free space at start: {free_start:.1f} GB")
    if free_start < 8:
        raise RuntimeError("Less than 8 GB free: refusing to download training data")

    birds, manifest_path = select_bird_records(cache, args)
    background, fsd_paths = select_background(cache, args)
    selected = pd.concat([birds, background], ignore_index=True, sort=False)
    selected.to_csv(out / "selected_manifest.csv", index=False)
    selected[["repo_path", "label", "observed_species", "source", "source_url", "license",
              "attribution", "recordist", "group_id", "recording_id", "background_type"]].to_csv(
        out / "combined_attribution.csv", index=False
    )
    print(f"Selected {len(birds)} bird + {len(background)} background source recordings")
    print(f"Bird classes: {birds.label.nunique()}, background types: {background.background_type.nunique()}")

    records, download_errors = download_records(selected, cache, out / "raw", args.download_workers)
    download_errors.to_csv(out / "download_errors.csv", index=False)
    records = records[records.audio_path.notna()].reset_index(drop=True)
    records.to_csv(out / "hf_selected_manifest.csv", index=False)

    manifest = build_windows(records, out, out / "decoded", args.windows_per_recording)
    manifest.to_csv(out / "manifest_all.csv", index=False)
    splits = grouped_split(manifest, args.seed)
    for name, df in splits.items():
        df.to_csv(out / f"{name}.csv", index=False)

    if not args.keep_raw:
        shutil.rmtree(out / "raw", ignore_errors=True)
        shutil.rmtree(out / "decoded", ignore_errors=True)
        print("Removed raw/decoded audio after feature caching to save disk")

    class_names = sorted(splits["train"].label.unique().tolist())
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    known_idx = [class_to_idx[c] for c in class_names if c not in (NOISE, BACKGROUND)]
    noise_idx, bg_idx = class_to_idx[NOISE], class_to_idx[BACKGROUND]
    loaders, train_counts = make_loaders(splits, class_to_idx, args.batch_size, args.device)
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Train windows per class: {dict(zip(class_names, train_counts.tolist()))}")

    model = build_model(len(class_names), args.device)
    model, history, best_f1, best_epoch = train_model(model, loaders, args, args.device)
    history.to_csv(out / "training_history.csv", index=False)

    criterion = nn.CrossEntropyLoss()
    val_loss, val_y, val_pred, val_probs = run_eval(model, loaders["val"], criterion, args.device)
    test_loss, test_y, test_pred_softmax, test_probs = run_eval(model, loaders["test"], criterion, args.device)

    window_report = classification_report(
        test_y, test_pred_softmax, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    pd.DataFrame(window_report).T.to_csv(out / "window_classification_report_test.csv")
    np.savetxt(out / "window_confusion_matrix_test.csv",
               confusion_matrix(test_y, test_pred_softmax, labels=list(range(len(class_names)))),
               fmt="%d", delimiter=",")

    agg_results = {}
    for method in ("mean", "max"):
        vp, vy, _ = aggregate_recordings(splits["val"], val_probs, method, class_to_idx)
        cal = joint_calibration(vp, vy, known_idx, noise_idx, bg_idx, len(class_names))
        agg_results[method] = {**cal, "aggregation": method}
    best_method = max(agg_results, key=lambda k: agg_results[k]["score"])
    selected = agg_results[best_method]
    threshold = selected["threshold"]
    reject_threshold = selected["reject_threshold"]
    threshold_method = "joint validation macro-F1 + accuracy (coverage >= 0.40)"
    save_json(out / "validation_calibration.json", selected)

    vp, vy, _ = aggregate_recordings(splits["val"], val_probs, best_method, class_to_idx)
    curve = detection_curve(vp[:, known_idx].sum(axis=1), np.isin(vy, known_idx))
    curve.to_csv(out / "detection_calibration_validation.csv", index=False)
    reject_curve = calibration_curve_for_tau(
        vp, vy, threshold, known_idx, noise_idx, bg_idx, len(class_names)
    )
    reject_curve.to_csv(out / "reject_calibration_validation.csv", index=False)
    reject_row = reject_curve.iloc[
        (reject_curve.reject_threshold - reject_threshold).abs().argmin()
    ]
    print(f"Aggregation={best_method}, detection threshold={threshold:.3f}, "
          f"abstention floor={reject_threshold:.3f}")
    print(f"Validation calibration: macro-F1={selected['macro_f1']:.3f}, "
          f"accuracy={selected['accuracy']:.3f}, coverage={selected['coverage']:.3f}")

    tp, ty, tids = aggregate_recordings(splits["test"], test_probs, best_method, class_to_idx)
    pred, target_score, detected, abstain = decide_from_probabilities(
        tp, threshold, reject_threshold, known_idx, noise_idx, bg_idx, len(class_names)
    )
    answered = ~abstain
    is_target = np.isin(ty, known_idx)
    answered_detection = detected & answered
    detection = {
        "precision": float(precision_score(is_target, answered_detection, zero_division=0)),
        "recall": float(recall_score(is_target, answered_detection, zero_division=0)),
        "f1": float(f1_score(is_target, answered_detection, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(is_target, answered_detection)),
        "detected_count": int(answered_detection.sum()),
        "true_target_count": int(is_target.sum()),
    }
    report_labels = list(range(len(class_names) + 1))
    report_names = class_names + [REJECT]
    rec_report = classification_report(
        ty, pred, labels=report_labels, target_names=report_names,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(rec_report).T.to_csv(out / "recording_classification_report_test.csv")
    rec_cm = confusion_matrix(ty, pred, labels=report_labels)
    np.savetxt(out / "recording_confusion_matrix_test.csv", rec_cm, fmt="%d", delimiter=",")
    with (out / "recording_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["recording_id", "true_class", "predicted_class", "target_score",
                    "detected", "abstained"])
        for rid, true_label, pred_label, score, det, abst in zip(
            tids, ty, pred, target_score, detected, abstain
        ):
            w.writerow([
                rid,
                class_names[true_label],
                report_names[pred_label],
                f"{score:.6f}",
                int(det),
                int(abst),
            ])

    metrics = {
        "window": {
            "accuracy": float(accuracy_score(test_y, test_pred_softmax)),
            "macro_f1": float(f1_score(test_y, test_pred_softmax, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(test_y, test_pred_softmax)),
        },
        "recording": {
            "accuracy": float(accuracy_score(ty, pred)),
            "macro_f1": float(f1_score(ty, pred, labels=report_labels, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(ty, pred)),
            "covered_accuracy": float(accuracy_score(ty[answered], pred[answered])) if answered.any() else 0.0,
        },
        "detection": detection,
        "coverage": float(answered.mean()),
        "abstention_rate": float(abstain.mean()),
        "negative_rate": float((~detected & answered).mean()),
        "support": {class_names[i]: int((ty == i).sum()) for i in range(len(class_names))},
    }
    save_json(out / "test_metrics.json", metrics)

    torch.save({
        "model": model.state_dict(),
        "classes": class_names,
        "known_species": [c for c in class_names if c not in (NOISE, BACKGROUND)],
        "threshold": threshold,
        "reject_threshold": reject_threshold,
        "aggregation": best_method,
        "config": {
            "target_sr": TARGET_SR, "n_fft": N_FFT, "hop": HOP, "n_mels": N_MELS,
            "clip_seconds": CLIP_SECONDS, "input_shape": [1, 3, N_MELS, N_FRAMES],
            "seed": args.seed, "best_epoch": best_epoch,
            "known_species": [c for c in class_names if c not in (NOISE, BACKGROUND)],
        },
    }, out / "best.pth")
    onnx_info = None
    try:
        onnx_info = export_onnx(model, out)
        print(f"ONNX exported: {onnx_info['size_mb']} MB; max |PyTorch-ONNX|={onnx_info['max_abs_diff']:.2e}")
    except Exception as exc:
        print(f"WARN: ONNX export/verification failed: {exc!r}")
    save_json(out / "classes.json", class_names)
    save_json(out / "species_ru.json", {c: SLUG_TO_RU.get(c, "Неизвестный/фон") for c in class_names})
    save_json(out / "run_config.json", {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "classes": class_names,
        "best_val_macro_f1": float(best_f1),
        "best_epoch": best_epoch,
        "threshold": threshold,
        "threshold_method": threshold_method,
        "reject_threshold": reject_threshold,
        "reject_validation": {
            "coverage": float(reject_row.coverage),
            "accuracy": float(reject_row.validation_accuracy),
        },
        "validation_calibration": {
            "score": float(selected["score"]),
            "macro_f1": float(selected["macro_f1"]),
            "accuracy": float(selected["accuracy"]),
            "coverage": float(selected["coverage"]),
        },
        "aggregation": best_method,
        "sources": {"birds": int(len(birds)), "background": int(len(background))},
        "counts": {k: len(v) for k, v in splits.items()},
        "source_recordings": {
            "train": int(splits["train"].recording_id.nunique()),
            "val": int(splits["val"].recording_id.nunique()),
            "test": int(splits["test"].recording_id.nunique()),
            "total": int(manifest.recording_id.nunique()),
        },
        "disk_free_start_gb": free_start,
        "disk_free_end_gb": disk_free_gb(root),
        "run_dir_gb": dir_size_gb(out),
        "device": args.device,
        "torch": torch.__version__,
        "onnx": onnx_info,
    })

    report_path = docs / "HF_TRAINING_REPORT.md"
    per_class = pd.DataFrame(rec_report).T.loc[class_names, ["precision", "recall", "f1-score"]]
    plots = make_plots(out, splits, history, curve, threshold, reject_curve,
                       reject_threshold, rec_cm, report_names, per_class, report_path)
    summary = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    write_report(report_path, args, summary, plots, splits, history, curve.iloc[0], metrics)
    print(f"Report: {report_path}")
    print(f"Free space at end: {disk_free_gb(root):.1f} GB")


if __name__ == "__main__":
    main()
