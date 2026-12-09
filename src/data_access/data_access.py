"""Data access layer for the StoreNet (Dingle, Ireland) dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pandas as pd

from src.data_access.build_index import build_index
from src.config import CACHE_DIR, HOUSE_IDS, INDEX_PATH, STORENET_DIR

Kind = Literal["W", "Wh"]

_POWER_COL_MAP = {
    "date": "date",
    "Discharge(W)": "discharge_w",
    "Charge(W)": "charge_w",
    "Production(W)": "production_w",
    "Consumption(W)": "consumption_w",
    "State of Charge(%)": "soc_pct",
}

_ENERGY_COL_MAP = {
    "date": "date",
    "Discharge(Wh)": "discharge_wh",
    "Charge(Wh)": "charge_wh",
    "Production(Wh)": "production_wh",
    "Consumption(Wh)": "consumption_wh",
    "Feed-in(Wh)": "feed_in_wh",
    "From grid(Wh)": "from_grid_wh",
    "State of Charge(%)": "soc_pct",
}

_WEATHER_COLS = ["date", "speed", "dir", "drybulb", "cbl", "soltot", "rain"]

_ENERGY_SUM_COLS = [
    "discharge_wh",
    "charge_wh",
    "production_wh",
    "consumption_wh",
    "feed_in_wh",
    "from_grid_wh",
]


def normalize_house_id(house_id: int | str) -> str:
    """Normalize house identifiers such as 1, '1', 'h1', 'H1' -> 'H1'."""
    if isinstance(house_id, int):
        hid = f"H{house_id}"
    else:
        s = str(house_id).strip().upper()
        hid = s if s.startswith("H") else f"H{s}"
    if hid not in HOUSE_IDS:
        raise ValueError(f"Unknown house id {house_id!r}; expected one of H1..H20")
    return hid


def normalize_kind(kind: str) -> Kind:
    """Normalize file kind ('W' or 'Wh')."""
    k = str(kind).strip().lower()
    if k == "w":
        return "W"
    if k == "wh":
        return "Wh"
    raise ValueError(f"Unknown kind {kind!r}; expected 'W' or 'Wh'")


def normalize_resolution(resolution: str | float | int) -> str:
    """Normalize resolution strings or hour steps into pandas frequency strings."""
    if isinstance(resolution, (int, float)):
        minutes = int(round(float(resolution) * 60))
        if minutes <= 0:
            raise ValueError(f"Resolution must be positive, got {resolution!r}")
        return "1h" if minutes == 60 else f"{minutes}min"

    res = str(resolution).strip()
    lower = res.lower()
    if lower in {"1h", "60min", "60t", "h"}:
        return "1h"
    if lower.endswith("t"):
        return f"{lower[:-1]}min"
    return lower


def resolution_to_hours(resolution: str | float | int) -> float:
    """Convert a resolution string or number into hours."""
    if isinstance(resolution, (int, float)):
        return float(resolution)
    res = normalize_resolution(resolution)
    return pd.Timedelta(res).total_seconds() / 3600.0


def load_index(index_path: Path | str = INDEX_PATH) -> dict:
    """Load data/index.json, building it first if missing."""
    path = Path(index_path)
    if not path.exists():
        return build_index(STORENET_DIR, path)
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_storenet_path(rel_path: str, index: dict) -> Path:
    root = Path(index.get("storenet_root", STORENET_DIR))
    if not root.exists():
        root = STORENET_DIR
    return root / rel_path


def _resample_house(df: pd.DataFrame, kind: Kind, resolution: str) -> pd.DataFrame:
    res = normalize_resolution(resolution)
    if res == "1min":
        return df

    if kind == "W":
        return df.resample(res).mean()

    agg = {col: "sum" for col in _ENERGY_SUM_COLS if col in df.columns}
    if "soc_pct" in df.columns:
        agg["soc_pct"] = "mean"
    return df.resample(res).agg(agg)


def _resample_weather(df: pd.DataFrame, resolution: str) -> pd.DataFrame:
    res = normalize_resolution(resolution)
    if res == "1min":
        return df

    agg = {col: "mean" for col in df.columns if col != "rain"}
    if "rain" in df.columns:
        agg["rain"] = "sum"
    return df.resample(res).agg(agg)


def load_raw_house(
    h: int | str,
    kind: str = "W",
    interpolate: bool = True,
    index_path: Path | str = INDEX_PATH,
) -> tuple[pd.DataFrame, float]:
    """Load a raw 1-minute StoreNet house CSV using usecols and return (df, raw_missing_pct)."""
    hid = normalize_house_id(h)
    norm_kind = normalize_kind(kind)
    col_map = _POWER_COL_MAP if norm_kind == "W" else _ENERGY_COL_MAP
    expected_cols = set(col_map.keys())

    index = load_index(index_path)
    csv_path = _resolve_storenet_path(index["houses"][hid][norm_kind], index)

    df = pd.read_csv(
        csv_path,
        usecols=lambda c: c.strip() in expected_cols,
        skipinitialspace=True,
        low_memory=False,
    )
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=col_map)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="first").set_index("date")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    full_grid = pd.date_range(df.index.min(), df.index.max(), freq="1min")
    df = df.reindex(full_grid)
    df.index.name = "date"

    value_cols = [c for c in df.columns if c != "soc_pct"]
    raw_missing_pct = float(df[value_cols].isna().any(axis=1).mean() * 100.0)

    if interpolate:
        df = df.interpolate(method="linear").ffill().bfill()

    for col in df.columns:
        if col == "soc_pct":
            df[col] = df[col].clip(lower=0.0, upper=100.0)
        else:
            df[col] = df[col].clip(lower=0.0)

    return df, raw_missing_pct


def load_raw_weather(
    interpolate: bool = True,
    index_path: Path | str = INDEX_PATH,
) -> tuple[pd.DataFrame, float]:
    """Load raw 1-minute weather.csv with dayfirst date parsing and cleaning."""
    index = load_index(index_path)
    csv_path = _resolve_storenet_path(index["weather"], index)

    df = pd.read_csv(
        csv_path,
        usecols=lambda c: c.strip() in set(_WEATHER_COLS),
        skipinitialspace=True,
        low_memory=False,
    )
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    df = df.drop_duplicates(subset=["date"], keep="first").set_index("date")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Met Eireann uses negative sentinel (e.g. -98.8) for missing solar radiation
    if "soltot" in df.columns:
        df.loc[df["soltot"] < 0, "soltot"] = pd.NA

    full_grid = pd.date_range(df.index.min(), df.index.max(), freq="1min")
    df = df.reindex(full_grid)
    df.index.name = "date"

    raw_missing_pct = float(df.isna().any(axis=1).mean() * 100.0)

    if interpolate:
        df = df.interpolate(method="linear").ffill().bfill()

    for col in ("speed", "soltot", "rain"):
        if col in df.columns:
            df[col] = df[col].clip(lower=0.0)

    return df, raw_missing_pct


def load_house(
    h: int | str,
    kind: str = "W",
    resolution: str | float | int = "15min",
    use_cache: bool = True,
    interpolate: bool = True,
    cache_dir: Path | str = CACHE_DIR,
    index_path: Path | str = INDEX_PATH,
) -> pd.DataFrame:
    """
    Load cleaned StoreNet data for one household at the requested resolution.

    Reads from Parquet in `data/cache/` when `use_cache=True` and a matching
    (or finer 15min) cache file exists; otherwise loads and resamples the raw CSV.
    """
    hid = normalize_house_id(h)
    norm_kind = normalize_kind(kind)
    res = normalize_resolution(resolution)
    cdir = Path(cache_dir)

    if use_cache:
        exact_cache = cdir / f"{hid}_{norm_kind}_{res}.parquet"
        if exact_cache.exists():
            df = pd.read_parquet(exact_cache)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            return df

        base_15 = cdir / f"{hid}_{norm_kind}_15min.parquet"
        if base_15.exists() and pd.Timedelta(res) >= pd.Timedelta("15min"):
            df = pd.read_parquet(base_15)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            return _resample_house(df, norm_kind, res)

    raw_df, _ = load_raw_house(hid, norm_kind, interpolate=interpolate, index_path=index_path)
    return _resample_house(raw_df, norm_kind, res)


def load_weather(
    resolution: str | float | int = "15min",
    use_cache: bool = True,
    interpolate: bool = True,
    cache_dir: Path | str = CACHE_DIR,
    index_path: Path | str = INDEX_PATH,
) -> pd.DataFrame:
    """Load cleaned StoreNet weather data at the requested resolution."""
    res = normalize_resolution(resolution)
    cdir = Path(cache_dir)

    if use_cache:
        exact_cache = cdir / f"weather_{res}.parquet"
        if exact_cache.exists():
            df = pd.read_parquet(exact_cache)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            return df

        base_15 = cdir / "weather_15min.parquet"
        if base_15.exists() and pd.Timedelta(res) >= pd.Timedelta("15min"):
            df = pd.read_parquet(base_15)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            return _resample_weather(df, res)

    raw_df, _ = load_raw_weather(interpolate=interpolate, index_path=index_path)
    return _resample_weather(raw_df, res)

def load_ev(
    resolution: str | float | int = "15min",
    cache_dir: Path | str = CACHE_DIR
) -> pd.DataFrame:
    res = normalize_resolution(resolution)
    cdir = Path(cache_dir)

    exact_cache = cdir / f"ev_15min.parquet"
    if not exact_cache.exists():
        raise FileNotFoundError()

    df = pd.read_parquet(exact_cache)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if res == "15min":
        return df

    return df.resample(res).mean()

def load_all_houses(
    kind: str = "W",
    resolution: str | float | int = "15min",
    use_cache: bool = True,
    cache_dir: Path | str = CACHE_DIR,
    index_path: Path | str = INDEX_PATH,
) -> dict[str, pd.DataFrame]:
    """Load all 20 StoreNet households into a dict keyed by 'H1'..'H20'."""
    return {
        hid: load_house(
            hid,
            kind=kind,
            resolution=resolution,
            use_cache=use_cache,
            cache_dir=cache_dir,
            index_path=index_path,
        )
        for hid in HOUSE_IDS
    }
