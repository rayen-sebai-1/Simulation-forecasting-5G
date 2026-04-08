"""
enrich_5g.py
------------
Enriches the 5G training dataset with synthetic minute-level time-series
signals for congestion forecasting.

Input:
    train_dataset.csv

Output:
    data/train_dataset_enriched_timeseries.csv

Generated columns:
    - timestamp (1-minute interval)
    - slice_type (numeric labels kept as strings: "1", "2", "3")
    - slice_id (multiple synthetic instances per slice type)
    - cpu_util_pct
    - mem_util_pct
    - bw_util_pct
    - active_users
    - queue_len
    - congestion_flag (binary)

Signal model:
    base daily sinusoid
    + Time-driven hourly prior (derived from source Time 0..23 distribution)
    + random burst events
    + gaussian noise
    + cross-signal correlation (users -> BW -> CPU)
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Configuration
RAW_CSV = Path("train_dataset.csv")
OUT_DIR = Path("data")
OUT_CSV = OUT_DIR / "train_dataset_enriched_timeseries.csv"

START_TIME = pd.Timestamp("2025-01-01 00:00:00")
INSTANCES_PER_SLICE_TYPE = 3
MINUTES_PER_INSTANCE = 1440
RANDOM_SEED = 42

# Slice profiles keyed by raw slice labels from train_dataset.csv
SLICE_PROFILES: dict[str, dict[str, float]] = {
    "1": {"cpu_base": 70, "mem_base": 62, "bw_base": 78, "user_base": 220, "user_scale": 120},
    "2": {"cpu_base": 58, "mem_base": 54, "bw_base": 64, "user_base": 260, "user_scale": 160},
    "3": {"cpu_base": 46, "mem_base": 48, "bw_base": 52, "user_base": 140, "user_scale": 90},
}
DEFAULT_PROFILE = {"cpu_base": 55, "mem_base": 52, "bw_base": 58, "user_base": 180, "user_scale": 100}


def daily_curve(n: int, amplitude: float = 1.0, phase_shift: float = 0.0) -> np.ndarray:
    """Return a smooth sinusoidal daily load curve."""
    t = np.arange(n)
    freq = 2 * np.pi / 1440
    return amplitude * np.sin(freq * t - np.pi / 2 + phase_shift)


def random_bursts(
    n: int,
    rng: np.random.Generator,
    burst_prob: float = 0.002,
    burst_scale: float = 15.0,
    decay: float = 0.92,
) -> np.ndarray:
    """Inject sporadic spikes that decay exponentially."""
    signal = np.zeros(n)
    current = 0.0
    for i in range(n):
        if rng.random() < burst_prob:
            current += rng.uniform(burst_scale * 0.5, burst_scale)
        signal[i] = current
        current *= decay
    return signal


def gaussian_noise(n: int, rng: np.random.Generator, std: float = 2.5) -> np.ndarray:
    """Gaussian random noise."""
    return rng.normal(0, std, n)


def clip(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clip numeric arrays to [lo, hi]."""
    return np.clip(arr, lo, hi)


def detect_column(df: pd.DataFrame, include_tokens: tuple[str, ...]) -> str | None:
    """Find the first column whose name contains all include tokens."""
    for col in df.columns:
        lower = col.lower()
        if all(tok in lower for tok in include_tokens):
            return col
    return None


def build_hourly_priors(
    raw_df: pd.DataFrame,
    slice_col: str,
    time_col: str,
) -> dict[str, np.ndarray]:
    """
    Build a 24-hour load prior per slice type based on source data frequency.

    The resulting vector is centered around 1.0 and slightly amplified so the
    source hourly distribution has visible impact in the generated series.
    """
    data = raw_df[[slice_col, time_col]].copy()
    data[slice_col] = data[slice_col].astype(str).str.strip()
    data[time_col] = pd.to_numeric(data[time_col], errors="coerce")
    data = data[data[time_col].between(0, 23)]
    data[time_col] = data[time_col].round().astype(int)

    priors: dict[str, np.ndarray] = {}
    for st, group in data.groupby(slice_col):
        counts = group[time_col].value_counts().reindex(range(24), fill_value=0).astype(float)
        if counts.sum() == 0:
            weights = np.ones(24, dtype=float)
        else:
            baseline = counts / counts.mean()
            weights = 1.0 + (baseline.to_numpy() - 1.0) * 1.8
            weights = clip(weights, 0.70, 1.35)
        priors[st] = weights
    return priors


def expand_hourly_prior(hourly_weights: np.ndarray, n: int) -> np.ndarray:
    """Expand 24-hour weights to minute-level multipliers."""
    minute_idx = np.arange(n)
    hour_idx = (minute_idx // 60) % 24
    return hourly_weights[hour_idx]


def generate_timeseries_for_instance(
    slice_type: str,
    instance_idx: int,
    n: int,
    profile: dict[str, float],
    hourly_weights: np.ndarray,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate one day of synthetic time-series data for one slice instance."""
    phase = instance_idx * 0.4
    hourly_factor = expand_hourly_prior(hourly_weights, n)

    # active_users (driven by hourly prior + daily wave + bursts + noise)
    user_curve = daily_curve(n, amplitude=profile["user_scale"] * 0.45, phase_shift=phase)
    user_bursts = random_bursts(n, rng, burst_prob=0.003, burst_scale=profile["user_scale"] * 0.3)
    user_noise = gaussian_noise(n, rng, std=profile["user_scale"] * 0.06)
    active_users = (
        profile["user_base"] * hourly_factor
        + user_curve
        + user_bursts
        + user_noise
    )
    active_users = clip(active_users, 1, profile["user_base"] + profile["user_scale"] * 1.6).astype(int)

    # bw_util_pct (correlated with users)
    user_norm = (active_users - active_users.min()) / (active_users.max() - active_users.min() + 1e-6)
    bw_base_signal = profile["bw_base"] + user_norm * 20 + (hourly_factor - 1.0) * 14
    bw_bursts = random_bursts(n, rng, burst_prob=0.002, burst_scale=12.0)
    bw_noise = gaussian_noise(n, rng, std=3.0)
    bw_util_pct = bw_base_signal + bw_bursts + bw_noise
    bw_util_pct = clip(bw_util_pct, 5.0, 99.9)

    # cpu_util_pct (correlated with BW)
    bw_norm = (bw_util_pct - bw_util_pct.min()) / (bw_util_pct.max() - bw_util_pct.min() + 1e-6)
    cpu_base_signal = profile["cpu_base"] + bw_norm * 18 + (hourly_factor - 1.0) * 10
    cpu_bursts = random_bursts(n, rng, burst_prob=0.0025, burst_scale=10.0)
    cpu_noise = gaussian_noise(n, rng, std=2.5)
    cpu_util_pct = cpu_base_signal + cpu_bursts + cpu_noise
    cpu_util_pct = clip(cpu_util_pct, 5.0, 99.9)

    # mem_util_pct (semi-independent with slow drift)
    mem_curve = daily_curve(n, amplitude=8.0, phase_shift=phase + 0.8)
    mem_noise = gaussian_noise(n, rng, std=1.5)
    mem_util_pct = profile["mem_base"] + (hourly_factor - 1.0) * 8 + mem_curve + mem_noise
    mem_util_pct = clip(mem_util_pct, 10.0, 99.9)

    # queue_len (correlated with CPU excess)
    cpu_excess = np.maximum(cpu_util_pct - 75, 0)
    queue_len = (
        cpu_excess * 0.8
        + random_bursts(n, rng, burst_prob=0.003, burst_scale=8.0)
        + gaussian_noise(n, rng, std=1.0)
    )
    queue_len = clip(queue_len, 0, 50).astype(int)

    # congestion_flag
    congestion_flag = (
        (cpu_util_pct > 85)
        | (bw_util_pct > 90)
        | (queue_len > 20)
    ).astype(int)

    global_offset_min = instance_idx * n
    timestamps = pd.date_range(
        start=START_TIME + pd.Timedelta(minutes=global_offset_min),
        periods=n,
        freq="1min",
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "Time": timestamps.hour,
            "slice_type": str(slice_type),
            "slice_id": f"{slice_type}_{instance_idx + 1:02d}",
            "cpu_util_pct": np.round(cpu_util_pct, 2),
            "mem_util_pct": np.round(mem_util_pct, 2),
            "bw_util_pct": np.round(bw_util_pct, 2),
            "active_users": active_users,
            "queue_len": queue_len,
            "congestion_flag": congestion_flag,
        }
    )


def load_raw(path: Path) -> pd.DataFrame:
    """Load the raw 5G training CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    df = pd.read_csv(path)
    print(f"[load_raw] Loaded {len(df):,} rows x {df.shape[1]} cols from '{path}'")
    return df


def enrich(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Build enriched minute-level time-series dataset."""
    rng = np.random.default_rng(RANDOM_SEED)

    slice_col = detect_column(raw_df, ("slice", "type"))
    if not slice_col:
        raise ValueError("Could not detect a slice type column in the raw dataset.")

    time_col = detect_column(raw_df, ("time",))
    if not time_col:
        raise ValueError("Could not detect a Time column in the raw dataset.")

    raw_df = raw_df.copy()
    raw_df[slice_col] = raw_df[slice_col].astype(str).str.strip()
    slice_types = sorted(raw_df[slice_col].dropna().unique().tolist())
    print(f"[enrich] Detected slice types: {slice_types}")

    hourly_priors = build_hourly_priors(raw_df, slice_col=slice_col, time_col=time_col)
    print(f"[enrich] Built hourly priors for {len(hourly_priors)} slice types")

    extra_cols = [c for c in raw_df.columns if c != slice_col]
    raw_by_type: dict[str, pd.DataFrame] = {}
    for st in slice_types:
        raw_by_type[st] = raw_df[raw_df[slice_col] == st].reset_index(drop=True)

    records: list[pd.DataFrame] = []

    for st in slice_types:
        profile = SLICE_PROFILES.get(st, DEFAULT_PROFILE)
        hourly_weights = hourly_priors.get(st, np.ones(24, dtype=float))

        for inst in range(INSTANCES_PER_SLICE_TYPE):
            ts_df = generate_timeseries_for_instance(
                slice_type=st,
                instance_idx=inst,
                n=MINUTES_PER_INSTANCE,
                profile=profile,
                hourly_weights=hourly_weights,
                rng=rng,
            )

            if len(raw_by_type[st]) > 0:
                sample_row = raw_by_type[st].sample(n=1, random_state=RANDOM_SEED + inst).iloc[0]
                for col in extra_cols:
                    if col not in ts_df.columns:
                        ts_df[col] = sample_row.get(col, np.nan)

            records.append(ts_df)
            print(
                f"  [enrich] slice {st} instance {inst + 1}/{INSTANCES_PER_SLICE_TYPE} "
                f"- {MINUTES_PER_INSTANCE} rows generated"
            )

    enriched = pd.concat(records, ignore_index=True)
    enriched.sort_values(["slice_id", "timestamp"], inplace=True)
    enriched.reset_index(drop=True, inplace=True)
    print(f"[enrich] Enriched dataset: {len(enriched):,} rows x {enriched.shape[1]} cols")
    return enriched


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw(RAW_CSV)
    enriched_df = enrich(raw_df)

    enriched_df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved enriched dataset -> {OUT_CSV}")
    print(f"Rows: {len(enriched_df):,} | Columns: {enriched_df.shape[1]}")
    print(f"Slice IDs: {sorted(enriched_df['slice_id'].unique())}")
    print(f"Time range: {enriched_df['timestamp'].min()} -> {enriched_df['timestamp'].max()}")
    print(f"Congestion rate: {enriched_df['congestion_flag'].mean() * 100:.2f}%")


if __name__ == "__main__":
    main()
