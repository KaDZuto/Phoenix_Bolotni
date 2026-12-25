#!/usr/bin/env python3
"""Quick recognizer for the new `hf_run_v3` ONNX model.

Prints percentages for every class (not just the winner) and applies the same
validation-calibrated detection/reject rules as the training pipeline.

Example:
  .venv-phoenix/bin/python scripts/recognize.py path/to/bird.wav --top 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import onnxruntime as ort

TARGET_SR = 32_000
CLIP_SECONDS = 5.0
CLIP_SAMPLES = int(TARGET_SR * CLIP_SECONDS)
N_FFT = 1024
HOP = 320
N_MELS = 128
STRIDE_SECONDS = 2.5


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def make_mel_bank():
    n_freqs = N_FFT // 2 + 1
    points = np.linspace(hz_to_mel(0.0), hz_to_mel(TARGET_SR / 2.0), N_MELS + 2)
    bins = np.clip(
        np.floor((N_FFT + 1) * mel_to_hz(points) / TARGET_SR).astype(int),
        0,
        n_freqs - 1,
    )
    bank = np.zeros((N_MELS, n_freqs), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        a, b, c = map(int, bins[m - 1 : m + 2])
        if b > a:
            bank[m - 1, a : b + 1] = (np.arange(a, b + 1) - a) / float(b - a)
        if c > b:
            bank[m - 1, b : c + 1] = (c - np.arange(b, c + 1)) / float(c - b)
    return torch.from_numpy(bank)


MEL_BANK = make_mel_bank()
HANN = torch.hann_window(N_FFT, periodic=True)


def wav_to_logmel(wav: np.ndarray) -> np.ndarray:
    x = torch.as_tensor(wav, dtype=torch.float32)
    if x.numel() > CLIP_SAMPLES:
        x = x[:CLIP_SAMPLES]
    elif x.numel() < CLIP_SAMPLES:
        x = F.pad(x, (0, CLIP_SAMPLES - x.numel()))
    stft = torch.stft(
        x,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=N_FFT,
        window=HANN,
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    mel = MEL_BANK @ (stft.abs() ** 2)
    logmel = torch.log(torch.clamp(mel, min=1e-10))
    logmel = (logmel - logmel.mean()) / (logmel.std(unbiased=False) + 1e-6)
    return logmel.numpy().astype(np.float32)


def load_mono(path: Path) -> np.ndarray:
    waveform, sample_rate = torchaudio.load(str(path))
    if sample_rate != TARGET_SR:
        waveform = torchaudio.functional.resample(waveform, sample_rate, TARGET_SR)
    return waveform.mean(dim=0).numpy().astype(np.float32)


def window_wavs(audio: np.ndarray, stride_samples: int) -> list[np.ndarray]:
    if audio.size <= CLIP_SAMPLES:
        return [audio]
    windows = []
    for start in range(0, audio.size - CLIP_SAMPLES + 1, stride_samples):
        windows.append(audio[start : start + CLIP_SAMPLES])
    if not windows:
        windows.append(audio[:CLIP_SAMPLES])
    return windows


def predict_probs(session, windows: list[np.ndarray]) -> np.ndarray:
    feats = np.stack([wav_to_logmel(w) for w in windows])  # (n, 128, 501)
    batch = np.repeat(feats[:, None, :, :], 3, axis=1).astype(np.float32)  # (n, 3, 128, 501)
    logits = session.run(["logits"], {"input": batch})[0]
    return F.softmax(torch.from_numpy(logits), dim=1).numpy().mean(axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", type=Path, help="WAV/FLAC/MP3 file to recognize")
    ap.add_argument("--model", type=Path, default=Path("hf_run_v3/best.onnx"))
    ap.add_argument("--classes", type=Path, default=Path("hf_run_v3/classes.json"))
    ap.add_argument("--russian", type=Path, default=Path("hf_run_v3/species_ru.json"))
    ap.add_argument("--run-config", type=Path, default=Path("hf_run_v3/run_config.json"))
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--reject-threshold", type=float, default=None)
    ap.add_argument("--stride-seconds", type=float, default=STRIDE_SECONDS)
    ap.add_argument("--top", type=int, default=0, help="0 = all classes")
    ap.add_argument("--json", action="store_true", help="also print JSON line")
    args = ap.parse_args()

    classes = json.loads(args.classes.read_text(encoding="utf-8"))
    ru = json.loads(args.russian.read_text(encoding="utf-8"))
    config = json.loads(args.run_config.read_text(encoding="utf-8"))
    threshold = args.threshold if args.threshold is not None else float(config["threshold"])
    reject = (
        args.reject_threshold
        if args.reject_threshold is not None
        else float(config["reject_threshold"])
    )

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    audio = load_mono(args.audio)
    windows = window_wavs(audio, int(args.stride_seconds * TARGET_SR))
    probs = predict_probs(session, windows)

    noise_idx = classes.index("_noise")
    bg_idx = classes.index("_background")
    known = [i for i, c in enumerate(classes) if c not in ("_noise", "_background")]
    target_score = float(probs[known].sum())
    detected = target_score >= threshold
    abstain = float(probs.max()) < reject
    if abstain:
        decision = "_reject"
    elif detected:
        decision = classes[known[int(probs[known].argmax())]]
    else:
        decision = classes[noise_idx if probs[noise_idx] >= probs[bg_idx] else bg_idx]

    order = np.argsort(-probs)
    if args.top > 0:
        order = order[: args.top]

    duration = len(audio) / TARGET_SR
    print(f"Файл: {args.audio}")
    print(f"Длительность: {duration:.2f} с; окон: {len(windows)}; aggregate=mean")
    print(f"Решение: {decision} ({ru.get(decision, 'Отказ от ответа')})")
    print(
        f"Сумма вероятностей целевых видов: {target_score:.3f} "
        f"(порог обнаружения {threshold:.3f}); отказ: {'да' if abstain else 'нет'} "
        f"(порог {reject:.3f})"
    )
    print("Вероятности по классам:")
    width = max(len(c) for c in classes)
    for i in order:
        slug = classes[i]
        mark = "  <--" if slug == decision else ""
        print(f"  {slug:<{width}}  {probs[i] * 100:6.2f}%  {ru.get(slug, '')}{mark}")

    if args.json:
        print(
            json.dumps(
                {
                    "file": str(args.audio),
                    "decision": decision,
                    "decision_ru": ru.get(decision, "Отказ от ответа"),
                    "target_score": target_score,
                    "detected": bool(detected),
                    "abstain": bool(abstain),
                    "windows": len(windows),
                    "probabilities": {c: float(probs[i]) for i, c in enumerate(classes)},
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
