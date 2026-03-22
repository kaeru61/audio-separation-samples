from __future__ import annotations

import argparse
import os
import sys
import wave
from pathlib import Path

import numpy as np


if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from echo_canceler.nlms import NLMS
    from echo_canceler.rls import RLS
else:
    from .nlms import NLMS
    from .rls import RLS


def _pcm_to_float(frames: bytes, sample_width: int, channels: int) -> np.ndarray:
    if sample_width == 1:
        x = np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
        x = (x - 128.0) / 128.0
    elif sample_width == 2:
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        x = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )
        x = np.where(x & 0x800000, x - 0x1000000, x).astype(np.float32)
        x /= 8388608.0
    elif sample_width == 4:
        x = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sample_width} bytes")

    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)

    return x


def read_wav_mono(path: str) -> tuple[int, np.ndarray]:
    with wave.open(path, "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frame_count = wf.getnframes()
        frames = wf.readframes(frame_count)

    x = _pcm_to_float(frames, sample_width, channels)
    return sample_rate, x


def write_wav_mono(path: str, sample_rate: int, data: np.ndarray) -> None:
    y = np.clip(data, -1.0, 1.0)
    pcm = (y * 32767.0).astype("<i2")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def build_filter(args: argparse.Namespace):
    if args.filter == "nlms":
        return NLMS(
            numtaps=args.numtaps,
            learning_rate=args.learning_rate,
            eps=args.eps,
        )

    return RLS(
        numtaps=args.numtaps,
        forgetting_factor=args.forgetting_factor,
        delta=args.delta,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run NLMS/RLS filter test using WAV files."
    )
    parser.add_argument("--reference", required=True, help="Reference input WAV (x)")
    parser.add_argument("--desired", required=True, help="Desired/mic WAV (d)")
    parser.add_argument("--output", default="filtered_error.wav", help="Output WAV path")

    parser.add_argument("--filter", choices=["nlms", "rls"], default="nlms")
    parser.add_argument("--numtaps", type=int, default=256)

    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=1e-8)

    parser.add_argument("--forgetting-factor", type=float, default=0.99)
    parser.add_argument("--delta", type=float, default=100.0)

    args = parser.parse_args()

    fs_x, x = read_wav_mono(args.reference)
    fs_d, d = read_wav_mono(args.desired)

    if fs_x != fs_d:
        raise ValueError(f"Sample rates differ: {fs_x} vs {fs_d}")

    if len(d) == 0:
        raise ValueError("Input WAV is empty")
    if len(x) == 0:
        raise ValueError("Reference WAV is empty")

    n = len(d)
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    else:
        x = x[:n]
    d = d[:n]

    adaptive_filter = build_filter(args)
    e = adaptive_filter.predict_error(x, d)

    write_wav_mono(args.output, fs_x, e)

    mse = float(np.mean(e ** 2))
    print(f"saved: {args.output}")
    print(f"samples: {n}")
    print(f"mse: {mse:.8f}")


if __name__ == "__main__":
    main()
