"""Replayable environment interface for the StoreNet energy community."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.CommunityData import CommunityData
from src.config import (
    CACHE_DIR,
    DEFAULT_DAY_BUY_PRICE_EUR,
    DEFAULT_NIGHT_BUY_PRICE_EUR,
    DEFAULT_SELL_PRICE_EUR,
    DEFAULT_SIMULATION_DAY,
    HOUSE_IDS,
    INDEX_PATH,
    STORENET_BATTERY_SPECS,
)
from src.data_access.data_access import normalize_resolution, resolution_to_hours
from src.model.Battery import Battery

ActionValue = float | tuple[float, float]


class StoreNetEnv:
    """
    Replayable multi-household energy community environment backed by cached StoreNet data.

    Simulates 20 households (each equipped with a 3.3 kW / 10.0 kWh Sonnen battery)
    with a safety layer enforcing power and SoC bounds at every step.
    """

    def __init__(
        self,
        *,
        resolution: str | float | int = "15min",
        use_batteries: bool = True,
        allow_sharing: bool = False,
        min_soc_kwh: float = STORENET_BATTERY_SPECS["min_soc_kwh"],
        max_soc_kwh: float = STORENET_BATTERY_SPECS["max_soc_kwh"],
        houses: list[str] | None = None,
        buy_price_day: float = DEFAULT_DAY_BUY_PRICE_EUR,
        buy_price_night: float = DEFAULT_NIGHT_BUY_PRICE_EUR,
        sell_price: float = DEFAULT_SELL_PRICE_EUR,
        prices_df: pd.DataFrame | None = None,
        cache_dir: Path | str = CACHE_DIR,
        index_path: Path | str = INDEX_PATH,
        community_data: CommunityData | None = None,
    ):
        self.resolution = normalize_resolution(resolution)
        self.time_step_hours = (
            community_data.time_step_hours
            if community_data is not None
            else resolution_to_hours(self.resolution)
        )
        self.use_batteries = use_batteries
        self.allow_sharing = allow_sharing
        self.min_soc_kwh = float(min_soc_kwh)
        self.max_soc_kwh = float(max_soc_kwh)
        if not (0.0 <= self.min_soc_kwh <= self.max_soc_kwh <= STORENET_BATTERY_SPECS["capacity"]):
            raise ValueError(
                f"Invalid SoC bounds [{self.min_soc_kwh}, {self.max_soc_kwh}] for 10 kWh battery"
            )

        self._base_data = community_data or CommunityData(
            source=cache_dir,
            resolution=self.resolution,
            day=None,
            houses=houses or HOUSE_IDS,
            buy_price_day=buy_price_day,
            buy_price_night=buy_price_night,
            sell_price=sell_price,
            prices_df=prices_df,
        )
        self._index_path = Path(index_path)
        self._weather_df = self._base_data.get_weather()

        self._episode_timestamps: pd.DatetimeIndex = self._base_data.timestamps
        self._step_idx: int = 0
        self.batteries: dict[str, Battery] = {}

    @property
    def household_ids(self) -> list[str]:
        return self._base_data.household_ids

    @property
    def num_steps(self) -> int:
        return len(self._episode_timestamps)

    def reset(
        self,
        day: str | pd.Timestamp | None = DEFAULT_SIMULATION_DAY,
        *,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        initial_soc_kwh: float | dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Reset the environment to replay a day, date range, or the full cached year."""
        all_ts = self._base_data.timestamps
        if day is not None and start is None and end is None:
            day_start = pd.Timestamp(pd.Timestamp(day).date())
            day_end = day_start + pd.Timedelta(days=1) - pd.Timedelta(self.resolution)
            mask = (all_ts >= day_start) & (all_ts <= day_end)
            self._episode_timestamps = all_ts[mask]
        elif start is not None or end is not None:
            t_start = pd.Timestamp(start) if start is not None else all_ts.min()
            t_end = pd.Timestamp(end) if end is not None else all_ts.max()
            mask = (all_ts >= t_start) & (all_ts <= t_end)
            self._episode_timestamps = all_ts[mask]
        else:
            self._episode_timestamps = all_ts

        if len(self._episode_timestamps) == 0:
            raise ValueError(f"No timestamps found for day={day!r}, start={start!r}, end={end!r}")

        specs = self._base_data.get_battery_specs()
        self.batteries = {}
        for hid, spec in specs.items():
            bat = Battery.from_dict(spec["model_id"], spec)
            bat.min_soc_kwh = self.min_soc_kwh
            bat.max_soc_kwh = self.max_soc_kwh
            if isinstance(initial_soc_kwh, dict) and hid in initial_soc_kwh:
                init_val = float(initial_soc_kwh[hid])
            elif isinstance(initial_soc_kwh, (int, float)):
                init_val = float(initial_soc_kwh)
            else:
                init_val = bat.initial_charge
            bat.current_charge = min(max(init_val, self.min_soc_kwh), self.max_soc_kwh)
            self.batteries[hid] = bat

        self._step_idx = 0
        return self._build_observation()

    def apply_safety_layer(
        self, hid: str, raw_action: ActionValue
    ) -> tuple[float, float, dict[str, Any]]:
        """
        Enforce StoreNet 3.3 kW power limits and [min_soc_kwh, max_soc_kwh] bounds.

        `raw_action` can be a signed power in kW (>0 charge, <0 discharge)
        or a `(charge_kw, discharge_kw)` tuple.
        """
        if isinstance(raw_action, (tuple, list)):
            req_charge = max(0.0, float(raw_action[0]))
            req_discharge = max(0.0, float(raw_action[1]))
            net = req_charge - req_discharge
            req_charge = max(0.0, net)
            req_discharge = max(0.0, -net)
        else:
            val = float(raw_action)
            req_charge = max(0.0, val)
            req_discharge = max(0.0, -val)

        if not self.use_batteries or hid not in self.batteries:
            clipped = (req_charge > 0.0) or (req_discharge > 0.0)
            return 0.0, 0.0, {"clipped": clipped, "reason": "batteries_disabled"}

        bat = self.batteries[hid]
        dt = self.time_step_hours

        safe_charge = min(req_charge, bat.max_charge)
        headroom_kwh = max(0.0, self.max_soc_kwh - bat.current_charge)
        max_charge_for_soc = headroom_kwh / (bat.efficiency * dt) if dt > 0 else 0.0
        safe_charge = min(safe_charge, max_charge_for_soc)

        safe_discharge = min(req_discharge, bat.max_discharge)
        available_kwh = max(0.0, bat.current_charge - self.min_soc_kwh)
        max_discharge_for_soc = (available_kwh * bat.efficiency) / dt if dt > 0 else 0.0
        safe_discharge = min(safe_discharge, max_discharge_for_soc)

        clipped = (abs(safe_charge - req_charge) > 1e-9) or (
            abs(safe_discharge - req_discharge) > 1e-9
        )
        return safe_charge, safe_discharge, {
            "clipped": clipped,
            "requested_charge_kw": req_charge,
            "requested_discharge_kw": req_discharge,
            "safe_charge_kw": safe_charge,
            "safe_discharge_kw": safe_discharge,
        }

    def step(
        self, actions: dict[str, ActionValue] | None = None
    ) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        """Advance the environment by one time step using per-household battery actions."""
        if self._step_idx >= self.num_steps:
            raise RuntimeError("Episode has already finished; call reset() before step()")

        ts = self._episode_timestamps[self._step_idx]
        step_num = self._step_idx + 1
        dt = self.time_step_hours
        df = self._base_data.get_data(ts)
        actions = actions or {}

        step_solar = 0.0
        step_consumption = 0.0
        step_ev = 0.0
        step_bought = 0.0
        step_sold = 0.0
        step_cost = 0.0
        step_revenue = 0.0
        step_charged = 0.0
        step_discharged = 0.0
        hh_records: list[dict[str, Any]] = []
        safety_clips: dict[str, dict[str, Any]] = {}

        for hid, row in df.iterrows():
            solar_kw = float(row["solar_production"])
            base_kw = float(row["consumption"])
            ev_kw = float(row["ev_consumption"])
            demand_kw = base_kw + ev_kw

            solar_kwh = solar_kw * dt
            demand_kwh = demand_kw * dt

            raw_act = actions.get(hid, 0.0)
            charge_kw, discharge_kw, clip_info = self.apply_safety_layer(hid, raw_act)
            if clip_info["clipped"]:
                safety_clips[hid] = clip_info

            energy_charged = 0.0
            energy_discharged = 0.0
            if self.use_batteries and hid in self.batteries:
                bat = self.batteries[hid]
                if charge_kw > 0.0:
                    bat.charge(charge_kw, duration_hours=dt)
                    energy_charged = bat.last_energy_absorbed
                elif discharge_kw > 0.0:
                    energy_discharged = bat.discharge(discharge_kw, duration_hours=dt)

            net_energy = (solar_kwh + energy_discharged) - (demand_kwh + energy_charged)
            if net_energy >= 0.0:
                sold_kwh = net_energy
                bought_kwh = 0.0
            else:
                bought_kwh = -net_energy
                sold_kwh = 0.0

            step_cost += bought_kwh * float(row["buy_price"])
            step_revenue += sold_kwh * float(row["sell_price"])

            step_solar += solar_kwh
            step_consumption += base_kw * dt
            step_ev += ev_kw * dt
            step_charged += energy_charged
            step_discharged += energy_discharged
            step_bought += bought_kwh
            step_sold += sold_kwh

            soc_kwh = self.batteries[hid].current_charge if hid in self.batteries else 0.0
            hh_records.append({
                "time_step": step_num,
                "timestamp": ts,
                "household_id": hid,
                "solar_kwh": solar_kwh,
                "demand_kwh": demand_kwh,
                "battery_soc_kwh": soc_kwh,
                "grid_bought_kwh": bought_kwh,
                "grid_sold_kwh": sold_kwh,
            })

        shared_kwh = 0.0
        final_bought = step_bought
        final_sold = step_sold

        if self.allow_sharing:
            shared_kwh = min(step_sold, step_bought)
            final_bought = max(0.0, step_bought - step_sold)
            final_sold = max(0.0, step_sold - step_bought)
            if step_bought > 0.0:
                step_cost *= final_bought / step_bought
            if step_sold > 0.0:
                step_revenue *= final_sold / step_sold

        community_record = {
            "time_step": step_num,
            "timestamp": ts,
            "solar_kwh": step_solar,
            "consumption_kwh": step_consumption,
            "ev_kwh": step_ev,
            "total_demand_kwh": step_consumption + step_ev,
            "battery_charged_kwh": step_charged,
            "battery_discharged_kwh": step_discharged,
            "grid_bought_kwh": final_bought,
            "grid_sold_kwh": final_sold,
            "shared_kwh": shared_kwh,
            "cost_eur": step_cost,
            "revenue_eur": step_revenue,
        }

        self._step_idx += 1
        done = self._step_idx >= self.num_steps
        reward = -(step_cost - step_revenue)
        obs = self._build_observation()
        info = {
            "community_record": community_record,
            "household_records": hh_records,
            "safety_clips": safety_clips,
        }
        return obs, reward, done, info

    def _build_observation(self) -> dict[str, Any]:
        done = self._step_idx >= self.num_steps
        if done:
            return {
                "step": self._step_idx,
                "timestamp": None,
                "time_step_hours": self.time_step_hours,
                "houses": pd.DataFrame(),
                "weather": {},
                "soc_kwh": {hid: bat.current_charge for hid, bat in self.batteries.items()},
            }

        ts = self._episode_timestamps[self._step_idx]
        houses_df = self._base_data.get_data(ts).copy()
        houses_df["soc_kwh"] = [
            self.batteries[hid].current_charge if hid in self.batteries else 0.0
            for hid in houses_df.index
        ]
        houses_df["soc_pct"] = [
            self.batteries[hid].soc * 100.0 if hid in self.batteries else 0.0
            for hid in houses_df.index
        ]

        weather_row = (
            self._weather_df.loc[ts].to_dict()
            if ts in self._weather_df.index
            else {}
        )
        return {
            "step": self._step_idx + 1,
            "timestamp": ts,
            "time_step_hours": self.time_step_hours,
            "houses": houses_df,
            "weather": weather_row,
            "soc_kwh": {hid: bat.current_charge for hid, bat in self.batteries.items()},
        }
