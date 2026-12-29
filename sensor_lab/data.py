"""Generate independent simulated devices and signal windows, never real telemetry."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLASSES = ("idle", "steady", "oscillating", "surging")


@dataclass(frozen=True)
class Windows:
    signals: np.ndarray  # [window, channel, sample]
    labels: np.ndarray
    groups: np.ndarray


def generate(seed: int = 42, devices: int = 32, windows_per_class: int = 14,
             samples: int = 128, missing_rate: float = 0.04) -> Windows:
    """Create balanced device groups with calibration variation and noisy regimes.

    Every device has all four operating states. Device-specific gain and offset
    are drawn once per group; phases, noise, frequencies and signal events vary
    independently per window. Missing values are simulated as NaNs.
    """
    if devices < 8 or windows_per_class < 1 or samples < 32:
        raise ValueError("need >=8 devices, >=1 window/class and >=32 samples")
    if not 0 <= missing_rate < 1:
        raise ValueError("missing_rate must be in [0, 1)")
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, samples, endpoint=False)
    signals, labels, groups = [], [], []
    for device in range(devices):
        gain = rng.lognormal(0, 0.25, size=(3, 1))
        offset = rng.normal(0, 0.45, size=(3, 1))
        ambient = rng.normal(0, 0.12)
        for state in CLASSES:
            for _ in range(windows_per_class):
                phase = rng.uniform(0, 2 * np.pi, 3)
                freq = rng.uniform(2, 5)
                sin = np.sin(2 * np.pi * freq * t + phase[0])
                if state == "idle":
                    base = np.array([0.15 * sin, 0.08 * sin, 0.25 * t])
                elif state == "steady":
                    base = np.array([0.35 + 0.2 * sin, 0.4 + 0.12 * sin, 0.3 * t])
                elif state == "oscillating":
                    base = np.array([0.65 * sin, 0.42 * np.sin(2 * np.pi * freq * t + phase[1]), 0.25 * t])
                else:
                    center = rng.uniform(0.2, 0.8)
                    burst = np.exp(-((t - center) / rng.uniform(0.06, 0.17)) ** 2)
                    base = np.array([0.15 + 1.0 * burst, 0.10 + 0.75 * burst, 0.65 * t])
                noise = rng.normal(0, rng.uniform(0.10, 0.30), (3, samples))
                signal = offset + gain * (base + noise + ambient)
                signal[rng.random(signal.shape) < missing_rate] = np.nan
                signals.append(signal)
                labels.append(state)
                groups.append(device)
    return Windows(np.stack(signals), np.array(labels), np.array(groups))


def split_groups(groups: np.ndarray, seed: int = 17) -> dict[str, np.ndarray]:
    """Assign whole device IDs to 60/20/20 train/validation/test partitions."""
    unique = np.unique(groups)
    if len(unique) < 8:
        raise ValueError("need at least eight unique device groups")
    ids = np.random.default_rng(seed).permutation(unique)
    n_train = int(len(ids) * 0.60)
    n_val = int(len(ids) * 0.20)
    partitions = {
        "train": ids[:n_train],
        "validation": ids[n_train:n_train + n_val],
        "test": ids[n_train + n_val:],
    }
    return {name: np.flatnonzero(np.isin(groups, group_ids))
            for name, group_ids in partitions.items()}
