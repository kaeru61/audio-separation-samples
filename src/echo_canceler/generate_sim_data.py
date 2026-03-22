from __future__ import annotations

import argparse
import os
import wave
from pathlib import Path

import numpy as np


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


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2) + 1e-12))


def tile_to_length(x: np.ndarray, length: int) -> np.ndarray:
    if len(x) == 0:
        raise ValueError("source wav is empty")
    reps = int(np.ceil(length / len(x)))
    return np.tile(x, reps)[:length]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate simulated AEC reference/desired wavs")
    parser.add_argument("--farend", required=True, help="Far-end source wav")
    parser.add_argument("--nearend", required=True, help="Near-end source wav")
    parser.add_argument("--out-dir", default="data/wav/sim")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--echo-delay-ms", type=float, default=55.0)
    parser.add_argument("--echo-decay", type=float, default=0.75)
    parser.add_argument("--second-echo-delay-ms", type=float, default=95.0)
    parser.add_argument("--second-echo-decay", type=float, default=0.35)

    parser.add_argument("--nearend-gain", type=float, default=0.35)
    parser.add_argument("--noise-level", type=float, default=0.003)
    args = parser.parse_args()

    fs_f, far_src = read_wav_mono(args.farend)
    fs_n, near_src = read_wav_mono(args.nearend)
    if fs_f != fs_n:
        raise ValueError(f"Sample rates differ: farend={fs_f}, nearend={fs_n}")

    fs = fs_f
    n = int(fs * args.seconds)
    if n <= 0:
        raise ValueError("seconds must be > 0")

    reference = tile_to_length(far_src, n)
    nearend = tile_to_length(near_src, n)

    # Build a simple echo path with two delayed taps.
    d1 = max(1, int(fs * args.echo_delay_ms / 1000.0))
    d2 = max(d1 + 1, int(fs * args.second_echo_delay_ms / 1000.0))
    ir = np.zeros(d2 + 1, dtype=np.float32)
    ir[d1] = args.echo_decay
    ir[d2] = args.second_echo_decay

    echo = np.convolve(reference, ir, mode="full")[:n]

    rng = np.random.default_rng(args.seed)
    noise = rng.standard_normal(n).astype(np.float32) * args.noise_level

    desired = echo + args.nearend_gain * nearend + noise

    peak = max(np.max(np.abs(reference)), np.max(np.abs(desired)), 1e-6)
    reference = reference / peak
    desired = desired / peak

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_path = out_dir / "reference.wav"
    des_path = out_dir / "desired.wav"
    note_path = out_dir / "meta.txt"

    write_wav_mono(str(ref_path), fs, reference)
    write_wav_mono(str(des_path), fs, desired)

    note_path.write_text(
        "\n".join(
            [
                f"fs={fs}",
                f"seconds={args.seconds}",
                f"samples={n}",
                f"echo_delay_ms={args.echo_delay_ms}",
                f"echo_decay={args.echo_decay}",
                f"second_echo_delay_ms={args.second_echo_delay_ms}",
                f"second_echo_decay={args.second_echo_decay}",
                f"nearend_gain={args.nearend_gain}",
                f"noise_level={args.noise_level}",
                f"reference_rms={rms(reference):.6f}",
                f"desired_rms={rms(desired):.6f}",
            ]
        ),
        encoding="utf-8",
    )

    print(f"saved: {ref_path}")
    print(f"saved: {des_path}")
    print(f"saved: {note_path}")


if __name__ == "__main__":
    main()
