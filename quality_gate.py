# -*- coding: utf-8 -*-
"""Dual-track quality gates for collaborative attention A/B runs.

Track A (image, MOSS 30-step regression): pixel SSIM / PSNR / LPIPS.
Track B (H3 8-step Ref2V): 4-dimensional CPU audio gate (pure numpy/scipy,
``< 0.2 s`` per pair) covering phase/sound-field, metallic timbre, transient
clicks and audio-visual micro-latency.

Heavy optional dependencies (``skimage``, ``lpips``) are imported lazily so the
module (and the audio gate) stays importable in a bare CPU environment.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# Track A: image quality (MOSS 30-step regression)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class QualityThresholds:
    ssim_min: float = 0.99
    psnr_min_db: float = 36.0
    lpips_max: float = 0.02


def evaluate_metrics(metrics: dict[str, float], thresholds: QualityThresholds) -> dict:
    return {
        "ssim_pass": metrics["ssim"] >= thresholds.ssim_min,
        "psnr_pass": metrics["psnr_db"] >= thresholds.psnr_min_db,
        "lpips_pass": metrics["lpips"] <= thresholds.lpips_max,
    }


def compare_images(reference: Path, candidate: Path, thresholds: QualityThresholds) -> dict:
    import lpips
    import torch
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    reference_rgb = np.asarray(Image.open(reference).convert("RGB"), dtype=np.float32)
    candidate_rgb = np.asarray(Image.open(candidate).convert("RGB"), dtype=np.float32)
    if reference_rgb.shape != candidate_rgb.shape:
        raise ValueError(
            f"image shape mismatch: reference={reference_rgb.shape}, candidate={candidate_rgb.shape}"
        )
    reference_tensor = torch.from_numpy(reference_rgb.copy()).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
    candidate_tensor = torch.from_numpy(candidate_rgb.copy()).permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0
    perceptual = lpips.LPIPS(net="alex")
    metrics = {
        "ssim": float(
            structural_similarity(reference_rgb, candidate_rgb, channel_axis=-1, data_range=255)
        ),
        "psnr_db": float(peak_signal_noise_ratio(reference_rgb, candidate_rgb, data_range=255)),
        "lpips": float(perceptual(reference_tensor, candidate_tensor).item()),
        "relative_l2": float(
            np.linalg.norm(reference_rgb - candidate_rgb) / np.linalg.norm(reference_rgb)
        ),
    }
    checks = evaluate_metrics(metrics, thresholds)
    return {
        "reference": str(reference),
        "candidate": str(candidate),
        "thresholds": asdict(thresholds),
        "metrics": metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }


# --------------------------------------------------------------------------- #
# Track B: H3 4-dimensional CPU audio gate
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AudioThresholds:
    ms_db_max: float = 3.0
    antiphase_ratio_max: float = 0.02
    hfr_db_max: float = 2.5
    sfm_max: float = 0.15
    logmel_corr_min: float = 0.95
    sample_peak_max_db: float = 0.0
    crest_frames_max: int = 0
    tonal_frames_max: int = 0
    av_lag_frames_max: int = 2


def _decode_audio(path: Path, sample_rate: int = 48000) -> np.ndarray:
    """Decode any ffmpeg-readable file to float32 stereo ``[n, 2]`` via ffmpeg pipe."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "2", "-ar", str(sample_rate), "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    if data.size % 2 != 0:
        data = data[: data.size - (data.size % 2)]
    return data.reshape(-1, 2).astype(np.float32)


def _frame_rms(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if x.size < frame:
        return np.array([np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-20)])
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-20)


def _frame_peak(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if x.size < frame:
        return np.array([np.max(np.abs(x)) + 1e-20])
    n = 1 + (x.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return np.max(np.abs(x[idx]), axis=1) + 1e-20


def _db(x: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(x, 1e-12))


def _mel_filterbank(n_fft: int, sr: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    def to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(to_mel(fmin), to_mel(min(fmax, sr / 2)), n_mels + 2)
    hz = to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center == left:
            center = left + 1
        if right == center:
            right = center + 1
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(right - center, 1)
    return fb


def _logmel(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256, n_mels: int = 40) -> np.ndarray:
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    window = np.hanning(n_fft)
    n = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * window, axis=1)) ** 2
    fb = _mel_filterbank(n_fft, sr, n_mels, 20.0, sr / 2)
    mel = spec @ fb.T
    return np.log(mel + 1e-10)


def _spectral_flatness(x: np.ndarray, sr: int, f_lo: float, f_hi: float,
                       n_fft: int = 1024, hop: int = 512) -> float:
    if x.size < n_fft:
        return 0.0
    window = np.hanning(n_fft)
    n = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * window, axis=1)) + 1e-12
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    band_spec = spec[:, band]
    gmean = np.exp(np.mean(np.log(band_spec), axis=1))
    amean = np.mean(band_spec, axis=1)
    return float(np.mean(gmean / amean))


def _band_energy_ratio(x: np.ndarray, sr: int, f_lo: float, f_hi: float,
                       n_fft: int = 1024, hop: int = 512) -> float:
    if x.size < n_fft:
        return 0.0
    window = np.hanning(n_fft)
    n = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * window, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    total = np.sum(spec, axis=1) + 1e-20
    return float(np.mean(np.sum(spec[:, band], axis=1) / total))


def _onset_envelope(x: np.ndarray, sr: int, fps: int) -> np.ndarray:
    hop = max(int(sr / fps), 1)
    return _frame_rms(x, hop, hop)


def _xcorr_lag_frames(ref_env: np.ndarray, cand_env: np.ndarray, fps: int,
                      search_frames: int = 5) -> int:
    n = min(ref_env.size, cand_env.size)
    if n < 3:
        return 0
    a = ref_env[:n] - ref_env[:n].mean()
    b = cand_env[:n] - cand_env[:n].mean()
    corr = np.correlate(b, a, mode="full")
    center = n - 1
    # Ambient audio has a broad multi-peak xcorr; a naive global argmax picks a
    # spurious side lobe. Restrict to a physically plausible AV-sync window
    # (perceptible desync is >> 200 ms) so the true zero-lag peak wins.
    lo = max(0, center - search_frames)
    hi = min(corr.size, center + search_frames + 1)
    local = int(np.argmax(corr[lo:hi])) + lo
    return int(round(local - center))


def _highpass(x: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    sos = butter(4, cutoff / (sr / 2), btype="highpass", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def compare_audio(
    reference: Path,
    candidate: Path,
    *,
    fps: int = 24,
    thresholds: AudioThresholds = AudioThresholds(),
    sample_rate: int = 48000,
) -> dict:
    """4-dimensional CPU audio gate: candidate vs. baseline (Track B, §5.1)."""
    ref = _decode_audio(Path(reference), sample_rate)
    cand = _decode_audio(Path(candidate), sample_rate)
    n = min(ref.shape[0], cand.shape[0])
    ref, cand = ref[:n], cand[:n]
    if n == 0:
        raise ValueError("decoded audio is empty")

    ref_m, ref_s = (ref[:, 0] + ref[:, 1]) / 2.0, (ref[:, 0] - ref[:, 1]) / 2.0
    cand_m, cand_s = (cand[:, 0] + cand[:, 1]) / 2.0, (cand[:, 0] - cand[:, 1]) / 2.0

    # --- Dim 1: phase / sound-field ---
    ref_ms_db = float(_db(np.array([np.sqrt(np.mean(ref_s ** 2))]))[0]
                      - _db(np.array([np.sqrt(np.mean(ref_m ** 2))]))[0])
    cand_ms_db = float(_db(np.array([np.sqrt(np.mean(cand_s ** 2))]))[0]
                       - _db(np.array([np.sqrt(np.mean(cand_m ** 2))]))[0])
    ms_db_delta = abs(cand_ms_db - ref_ms_db)
    mono_collapse = bool(np.sqrt(np.mean(cand_s ** 2)) < 1e-4 and np.sqrt(np.mean(ref_s ** 2)) > 1e-3)

    frame = sample_rate // fps
    hop = frame // 2
    ref_frames = ref[: (ref.shape[0] // hop) * hop].reshape(-1, hop, 2)
    cand_frames = cand[: (cand.shape[0] // hop) * hop].reshape(-1, hop, 2)

    def _icc(fr):
        l, r = fr[:, :, 0], fr[:, :, 1]
        num = np.mean((l - l.mean(1, keepdims=True)) * (r - r.mean(1, keepdims=True)), axis=1)
        den = l.std(1) * r.std(1) + 1e-12
        return num / den

    ref_anti = float(np.mean(_icc(ref_frames) < -0.2))
    cand_anti = float(np.mean(_icc(cand_frames) < -0.2))
    antiphase_increase = cand_anti - ref_anti

    # --- Dim 2: metallic timbre (4-16 kHz) ---
    ref_hfr = _band_energy_ratio(ref_m, sample_rate, 4000, 16000)
    cand_hfr = _band_energy_ratio(cand_m, sample_rate, 4000, 16000)
    hfr_db_delta = abs(float(_db(np.array([cand_hfr]))[0] - _db(np.array([ref_hfr]))[0]))
    ref_sfm = _spectral_flatness(ref_m, sample_rate, 4000, 16000)
    cand_sfm = _spectral_flatness(cand_m, sample_rate, 4000, 16000)
    sfm_delta = abs(cand_sfm - ref_sfm)
    ref_mel = _logmel(ref_m, sample_rate)
    cand_mel = _logmel(cand_m, sample_rate)
    m = min(ref_mel.shape[0], cand_mel.shape[0])
    logmel_corr = float(np.corrcoef(ref_mel[:m].ravel(), cand_mel[:m].ravel())[0, 1])

    # --- Dim 3: transient clicks / tones / clipping ---
    sample_peak_db = float(_db(np.array([np.max(np.abs(cand))]))[0])
    ref_hp = _highpass(ref_m, sample_rate, 1000)
    cand_hp = _highpass(cand_m, sample_rate, 1000)
    crest_thr = float(np.max(_db(_frame_rms(ref_hp, 960, 480))))
    cand_crest = _db(_frame_rms(cand_hp, 960, 480))
    # physical floor: a "new crest" only counts if the frame is actually loud
    # (peak > -24 dBFS); quiet-segment RMS wiggles are not audible transients.
    cand_peak_db = _db(_frame_peak(cand_hp, 960, 480))
    new_crest = int(np.sum((cand_crest > crest_thr) & (cand_peak_db > -24.0)))
    # narrowband tonal peak: per-frame max bin prominence over median, > 25 dB
    def _tonal_frames(x):
        if x.size < 1024:
            return 0
        window = np.hanning(1024)
        n = 1 + (x.size - 1024) // 512
        idx = np.arange(1024)[None, :] + 512 * np.arange(n)[:, None]
        spec = np.abs(np.fft.rfft(x[idx] * window, axis=1)) + 1e-12
        peak = spec.max(1)
        med = np.median(spec, axis=1) + 1e-12
        return int(np.sum(_db(peak) - _db(med) > 25.0))

    ref_tonal = _tonal_frames(ref_m)
    cand_tonal = _tonal_frames(cand_m)
    new_tonal = max(cand_tonal - ref_tonal, 0)

    # --- Dim 4: audio-visual micro-latency (onset envelope xcorr) ---
    ref_env = _onset_envelope(ref_m, sample_rate, fps)
    cand_env = _onset_envelope(cand_m, sample_rate, fps)
    av_lag_frames = abs(_xcorr_lag_frames(ref_env, cand_env, fps))

    checks = {
        "phase_soundfield_pass": (ms_db_delta <= thresholds.ms_db_max)
        and (not mono_collapse)
        and (antiphase_increase <= thresholds.antiphase_ratio_max),
        "metallic_pass": (hfr_db_delta <= thresholds.hfr_db_max)
        and (sfm_delta <= thresholds.sfm_max)
        and (logmel_corr >= thresholds.logmel_corr_min),
        "transient_pass": (new_crest <= thresholds.crest_frames_max)
        and (new_tonal <= thresholds.tonal_frames_max)
        and (sample_peak_db <= thresholds.sample_peak_max_db),
        "av_latency_pass": av_lag_frames <= thresholds.av_lag_frames_max,
    }
    metrics = {
        "ms_db_delta": ms_db_delta,
        "antiphase_increase": antiphase_increase,
        "mono_collapse": mono_collapse,
        "hfr_db_delta": hfr_db_delta,
        "sfm_delta": sfm_delta,
        "logmel_corr": logmel_corr,
        "new_crest_frames": new_crest,
        "new_tonal_frames": new_tonal,
        "sample_peak_db": sample_peak_db,
        "av_lag_frames": av_lag_frames,
    }
    return {
        "reference": str(reference),
        "candidate": str(candidate),
        "thresholds": asdict(thresholds),
        "metrics": metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--track", choices=["image", "audio"], default="image")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ssim-min", type=float, default=0.99)
    parser.add_argument("--psnr-min", type=float, default=36.0)
    parser.add_argument("--lpips-max", type=float, default=0.02)
    args = parser.parse_args()
    if args.track == "audio":
        result = compare_audio(args.reference, args.candidate, fps=args.fps)
    else:
        thresholds = QualityThresholds(args.ssim_min, args.psnr_min, args.lpips_max)
        result = compare_images(args.reference, args.candidate, thresholds)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()