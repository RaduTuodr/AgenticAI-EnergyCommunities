from __future__ import annotations

import copy
from pathlib import Path
from typing import Union

import pandas as pd

from src.config import (
    CACHE_DIR,
    DAY_TARIFF_END_HOUR,
    DAY_TARIFF_START_HOUR,
    DEFAULT_DAY_BUY_PRICE_EUR,
    DEFAULT_NIGHT_BUY_PRICE_EUR,
    DEFAULT_SELL_PRICE_EUR,
    DEFAULT_SIMULATION_DAY,
    HOUSE_IDS,
    INDEX_PATH,
    STORENET_BATTERY_SPECS,
)
from src.data_access.data_access import (
    load_house,
    load_weather,
    normalize_house_id,
    normalize_resolution,
    resolution_to_hours,
)

Timestamp = Union[int, str, pd.Timestamp]


class CommunityData:
    """
    Community energy data interface backed by cached StoreNet (Ireland) household data.

    Exposes exogenous household consumption (kW), solar PV production (kW),
    EV consumption (0.0 kW, needs to be augmented with synthetic data), and external electricity
    prices (EUR/kWh) at a uniform time resolution.
    """

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        resolution: str | float | int = "15min",
        day: str | pd.Timestamp | None = DEFAULT_SIMULATION_DAY,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        houses: list[str] | None = None,
        buy_price_day: float = DEFAULT_DAY_BUY_PRICE_EUR,
        buy_price_night: float = DEFAULT_NIGHT_BUY_PRICE_EUR,
        sell_price: float = DEFAULT_SELL_PRICE_EUR,
        prices_df: pd.DataFrame | None = None,
        use_cache: bool = True,
    ):
        self._cache_dir = CACHE_DIR
        self._index_path = INDEX_PATH
        if source is not None:
            src_path = Path(source)
            if src_path.is_dir():
                self._cache_dir = src_path
            elif src_path.suffix.lower() == ".json":
                self._index_path = src_path

        self._resolution = normalize_resolution(resolution)
        self._time_step_hours = resolution_to_hours(self._resolution)
        self._day = str(pd.Timestamp(day).date()) if day is not None and start is None and end is None else None
        self._start = start
        self._end = end
        self._household_ids = [normalize_house_id(h) for h in (houses or HOUSE_IDS)]
        self._buy_price_day = float(buy_price_day)
        self._buy_price_night = float(buy_price_night)
        self._sell_price = float(sell_price)
        self._prices_df = prices_df
        self._use_cache = use_cache

        self._timestamps, self._data = self._load_data()

    @property
    def num_steps(self) -> int:
        return len(self._timestamps)

    @property
    def time_step_hours(self) -> float:
        return self._time_step_hours

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        return self._timestamps

    @property
    def household_ids(self) -> list[str]:
        return list(self._household_ids)

    def get_data(self, timestamp: Timestamp) -> pd.DataFrame:
        """
        Return consumption (kW), solar_production (kW), ev_consumption (kW),
        buy_price (EUR/kWh), and sell_price (EUR/kWh) per household at `timestamp`.

        `timestamp` can be a 1-based step index (1..num_steps), an interval label
        such as ``"08:30 - 08:45"``, or an ISO timestamp / pd.Timestamp.
        """
        row_index = self._timestamp_to_index(timestamp)
        result = pd.DataFrame(
            {
                name: frame.iloc[row_index].to_numpy()
                for name, frame in self._data.items()
            },
            index=self._household_ids,
        )
        return result[
            ["consumption", "solar_production", "ev_consumption", "buy_price", "sell_price"]
        ].rename_axis("household_id")

    def _determine_window(
        self, raw_houses: dict[str, pd.DataFrame]
    ) -> pd.DatetimeIndex:
        if self._day is not None:
            day_start = pd.Timestamp(self._day)
            day_end = day_start + pd.Timedelta(days=1) - pd.Timedelta(self._resolution)
            return pd.date_range(day_start, day_end, freq=self._resolution)

        global_min = min(df.index.min() for df in raw_houses.values())
        global_max = max(df.index.max() for df in raw_houses.values())
        win_start = pd.Timestamp(self._start) if self._start is not None else global_min
        win_end = pd.Timestamp(self._end) if self._end is not None else global_max
        return pd.date_range(win_start, win_end, freq=self._resolution)

    def _build_price_frames(
        self, index: pd.DatetimeIndex
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self._prices_df is not None:
            pdf = self._prices_df.copy()
            if not isinstance(pdf.index, pd.DatetimeIndex):
                pdf.index = pd.to_datetime(pdf.index)
            pdf = pdf.reindex(index).ffill().bfill()
            buy_series = pdf["buy_price"]
            sell_series = pdf["sell_price"]
        else:
            is_day = (index.hour >= DAY_TARIFF_START_HOUR) & (index.hour < DAY_TARIFF_END_HOUR)
            buy_vals = [
                self._buy_price_day if flag else self._buy_price_night
                for flag in is_day
            ]
            buy_series = pd.Series(buy_vals, index=index, dtype=float)
            sell_series = pd.Series(self._sell_price, index=index, dtype=float)

        buy_frame = pd.DataFrame(
            {hid: buy_series for hid in self._household_ids}, index=index
        )
        sell_frame = pd.DataFrame(
            {hid: sell_series for hid in self._household_ids}, index=index
        )
        return buy_frame, sell_frame

    def _load_data(self) -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
        raw_houses = {
            hid: load_house(
                hid,
                kind="Wh",
                resolution=self._resolution,
                use_cache=self._use_cache,
                cache_dir=self._cache_dir,
                index_path=self._index_path,
            )
            for hid in self._household_ids
        }

        index = self._determine_window(raw_houses)
        if len(index) == 0:
            raise ValueError("Selected StoreNet time window produced zero timestamps")

        # Convert Wh over dt_hours to average power in kW: (Wh / 1000) / dt_hours
        wh_to_kw = 1.0 / (1000.0 * self._time_step_hours)
        consumption = pd.DataFrame(index=index, dtype=float)
        solar = pd.DataFrame(index=index, dtype=float)
        for hid in self._household_ids:
            sliced = raw_houses[hid].reindex(index).fillna(0.0)
            consumption[hid] = sliced["consumption_wh"] * wh_to_kw
            solar[hid] = sliced["production_wh"] * wh_to_kw

        ev = pd.DataFrame(0.0, index=index, columns=self._household_ids)
        buy_price, sell_price = self._build_price_frames(index)

        return index, {
            "consumption": consumption,
            "solar_production": solar,
            "ev_consumption": ev,
            "buy_price": buy_price,
            "sell_price": sell_price,
        }

    def get_battery_specs(self) -> dict[str, dict]:
        """
        Return StoreNet Sonnen battery specs (3.3 kW / 10 kWh) for all 20 households.
        """
        return {hid: dict(STORENET_BATTERY_SPECS) for hid in self._household_ids}

    def get_weather(self) -> pd.DataFrame:
        """Return StoreNet weather data aligned to this CommunityData's timestamps."""
        weather = load_weather(
            resolution=self._resolution,
            use_cache=self._use_cache,
            cache_dir=self._cache_dir,
            index_path=self._index_path,
        )
        return weather.reindex(self._timestamps).ffill().bfill()

    def resample(self, time_step_hours: float) -> CommunityData:
        """
        Return a new CommunityData instance resampled to `time_step_hours` (e.g. 0.5 or 1.0).
        Power (kW) and prices are averaged across intervals.
        """
        target_res = normalize_resolution(time_step_hours)
        if target_res == self._resolution:
            return self

        if pd.Timedelta(target_res) < pd.Timedelta(self._resolution):
            raise ValueError(
                f"Cannot upsample from {self._resolution} to {target_res}"
            )

        new_cd = copy.copy(self)
        new_cd._resolution = target_res
        new_cd._time_step_hours = resolution_to_hours(target_res)
        new_cd._data = {
            name: frame.resample(target_res).mean()
            for name, frame in self._data.items()
        }
        new_cd._timestamps = next(iter(new_cd._data.values())).index
        return new_cd

    def _timestamp_to_index(self, timestamp: Timestamp) -> int:
        if isinstance(timestamp, int):
            if 1 <= timestamp <= self.num_steps:
                return timestamp - 1
            raise IndexError(f"Timestamp must be between 1 and {self.num_steps}")

        if isinstance(timestamp, pd.Timestamp):
            if timestamp in self._timestamps:
                return int(self._timestamps.get_loc(timestamp))
            raise KeyError(f"Timestamp {timestamp} not found in community window")

        if isinstance(timestamp, str):
            text = timestamp.strip()
            labels = self._interval_labels()
            if text in labels:
                idx = labels.index(text)
                if idx < self.num_steps:
                    return idx
            ts = pd.to_datetime(text, errors="coerce")
            if pd.notna(ts) and ts in self._timestamps:
                return int(self._timestamps.get_loc(ts))

        raise ValueError(
            "Timestamp must be a 1-based step index, an interval label such as "
            "'08:30 - 08:45', or an ISO timestamp in the window"
        )

    def _interval_labels(self) -> list[str]:
        step_minutes = max(1, int(round(self._time_step_hours * 60)))
        return [
            f"{minutes // 60:02d}:{minutes % 60:02d} - "
            f"{(minutes + step_minutes) // 60:02d}:{(minutes + step_minutes) % 60:02d}"
            for minutes in range(0, 24 * 60, step_minutes)
        ]
