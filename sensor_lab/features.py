"""Window-local features only: no fitted preprocessing or group identifiers."""
import numpy as np


def _channel_features(channel: np.ndarray) -> list[float]:
    finite = np.isfinite(channel)
    values = channel[finite]
    if len(values) == 0:
        return [np.nan] * 8 + [1.0]
    mean = float(values.mean())
    std = float(values.std())
    q05, q95 = np.quantile(values, [0.05, 0.95])
    # Interpolate solely within this window for frequency/difference features.
    indexes = np.arange(len(channel))
    filled = np.interp(indexes, indexes[finite], values)
    centered = filled - filled.mean()
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    power = spectrum[1:]
    dominant = float(np.argmax(power) + 1) if power.sum() > 0 else 0.0
    high_fraction = float(power[5:].sum() / power.sum()) if power.sum() > 0 else 0.0
    slope = float(np.polyfit(indexes / max(1, len(indexes)-1), filled, 1)[0])
    return [mean, std, float(q95-q05), float(np.sqrt(np.mean(centered**2))),
            float(np.mean(np.abs(np.diff(filled)))), dominant, high_fraction,
            slope, float(1-finite.mean())]


def extract(signals: np.ndarray, rich: bool) -> np.ndarray:
    """Compute per-channel means or temporal/spectral features plus missingness."""
    if signals.ndim != 3 or signals.shape[1] < 1 or signals.shape[2] < 2:
        raise ValueError("expected windows x channels x samples")
    if len(signals) == 0:
        raise ValueError("at least one window is required")
    if rich:
        return np.array([[feature for channel in w for feature in _channel_features(channel)]
                         for w in signals], dtype=float)
    output = []
    for window in signals:
        features = []
        for channel in window:
            observed = channel[np.isfinite(channel)]
            features.extend([float(observed.mean()) if len(observed) else np.nan,
                             float(1-len(observed)/len(channel))])
        output.append(features)
    return np.array(output, dtype=float)
