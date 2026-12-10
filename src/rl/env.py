from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from src.config import STORENET_BATTERY_SPECS
from src.env import StoreNetEnv


class CentralizedBatteryEnv(gym.Env[np.ndarray, np.ndarray]):

    def __init__(
            self,
            *,
            store_net_env: StoreNetEnv | None = None,
            episode_days: Sequence[str] | None = None,
            terminal_soc_eur_per_kwh: float = 0.0,
            **store_net_kwargs
    ) -> None:
        super().__init__()

        self.store_net_env = store_net_env or StoreNetEnv(**store_net_kwargs)
        self.household_ids = self.store_net_env.household_ids
        if not self.household_ids: raise ValueError("No household ids provided")

        self.episode_days = tuple(episode_days or ())
        # Tells the model what the valid action-space looks like: [3, 3,..., 3], meaning actions 0,1,2
        self.action_space = spaces.Discrete(3)

        # Per household stuff: consumption, solar, EV, buy price, sell price, SoC.
        # Per community: hour-of-day & day-of-year (using sine/cosine)
        self.observation_size = len(self.household_ids) * 6 + 4

        self.observation_space = spaces.Box(
            low=- np.inf, high=np.inf, shape=(self.observation_size,), dtype=np.float32
        )

        self.terminal_soc_eur_per_kwh = float(terminal_soc_eur_per_kwh)
        self.initial_soc_kwh: dict[str, float] = {}

    def reset(
            self,
            *,
            seed: int | None = None,
            options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        day = options.get("day")
        if day is None and self.episode_days:
            day = str(self.np_random.choice(self.episode_days))
        observation = self.store_net_env.reset(day=day)
        self.initial_soc_kwh = {
            hid: battery.current_charge for hid, battery in self.store_net_env.batteries.items()
        }
        return self._encode_observation(observation), {"day": day}

    def step(
            self,
            action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Action array {action!r} not in action space")

        max_charge = float(STORENET_BATTERY_SPECS["max_charge"])
        max_discharge = float(STORENET_BATTERY_SPECS["max_discharge"])
        action_power = {0: max_charge, 1: 0.0, 2: -max_discharge}
        requested_power = action_power[int(np.asarray(action).item())]
        actions = {
            hid: requested_power for hid in self.household_ids
        }
        observation, reward, terminated, info = self.store_net_env.step(actions)

        terminal_adjustment = 0.0
        if terminated:
            final_soc_change_kwh = sum(
                self.store_net_env.batteries[hid].current_charge - self.initial_soc_kwh[hid]
                for hid in self.household_ids
            )
            terminal_adjustment = (
                self.terminal_soc_eur_per_kwh * final_soc_change_kwh
            )
            reward += terminal_adjustment
            info["terminal_soc_adjustment_eur"] = terminal_adjustment

        return (
            self._encode_observation(observation),
            float(reward),
            bool(terminated),
            False,
            info
        )

    def _encode_observation(self, observation: dict[str, Any]) -> np.ndarray:
        houses = observation["houses"]
        if houses.empty:
            return np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype)

        houses = houses.reindex(self.household_ids)
        household_features = np.column_stack(
            (
                houses["consumption"].to_numpy(dtype=np.float32) / 10.0,
                houses["solar_production"].to_numpy(dtype=np.float32) / 10.0,
                houses["ev_consumption"].to_numpy(dtype=np.float32) / 10.0,
                houses["buy_price"].to_numpy(dtype=np.float32),
                houses["sell_price"].to_numpy(dtype=np.float32),
                houses["soc_pct"].to_numpy(dtype=np.float32) / 100.0,
            )
        ).ravel()

        timestamp = pd.Timestamp(observation["timestamp"])
        hour = timestamp.hour + timestamp.minute / 60.0
        day_fraction = (timestamp.dayofyear - 1 + hour / 24.0) / 365.0

        time_features = np.asarray(
            (
                np.sin(2.0 * np.pi * hour / 24.0),
                np.cos(2.0 * np.pi * hour / 24.0),
                np.sin(2.0 * np.pi * day_fraction),
                np.cos(2.0 * np.pi * day_fraction),
            ),
            dtype=np.float32
        )
        encoded = np.concatenate((household_features, time_features)).astype(np.float32, copy=False)
        return encoded

class PerHouseholdBatteryEnv(gym.Env[np.ndarray, np.ndarray]):

    def __init__(
            self,
            *,
            store_net_env: StoreNetEnv | None = None,
            episode_days: Sequence[str] | None = None,
            terminal_soc_eur_per_kwh: float = 0.0,
            **store_net_kwargs
    ) -> None:
        super().__init__()

        self.store_net_env = store_net_env or StoreNetEnv(**store_net_kwargs)
        self.household_ids = self.store_net_env.household_ids
        if not self.household_ids: raise ValueError("No household ids provided")

        self.episode_days = tuple(episode_days or ())
        # Tells the model what the valid action-space looks like: [3, 3,..., 3], meaning actions 0,1,2
        self.action_space = spaces.MultiDiscrete(np.full(len(self.household_ids), 3, dtype=np.int64))

        # Per household stuff: consumption, solar, EV, buy price, sell price, SoC.
        # Per community: hour-of-day & day-of-year (using sine/cosine)
        self.observation_size = len(self.household_ids) * 6 + 4

        self.observation_space = spaces.Box(
            low=- np.inf, high=np.inf, shape=(self.observation_size,), dtype=np.float32
        )

        self.terminal_soc_eur_per_kwh = float(terminal_soc_eur_per_kwh)
        self.initial_soc_kwh: dict[str, float] = {}

    def reset(
            self,
            *,
            seed: int | None = None,
            options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        day = options.get("day")
        if day is None and self.episode_days:
            day = str(self.np_random.choice(self.episode_days))
        observation = self.store_net_env.reset(day=day)
        self.initial_soc_kwh = {
            hid: battery.current_charge for hid, battery in self.store_net_env.batteries.items()
        }
        return self._encode_observation(observation), {"day": day}

    def step(
            self,
            action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Action array {action!r} not in action space")

        max_charge = float(STORENET_BATTERY_SPECS["max_charge"])
        max_discharge = float(STORENET_BATTERY_SPECS["max_discharge"])
        action_power = {0: max_charge, 1: 0.0, 2: -max_discharge}
        requested_power = action_power[int(np.asarray(action).item())]
        actions = {
            hid: requested_power for hid in self.household_ids
        }
        observation, reward, terminated, info = self.store_net_env.step(actions)

        terminal_adjustment = 0.0
        if terminated:
            final_soc_change_kwh = sum(
                self.store_net_env.batteries[hid].current_charge - self.initial_soc_kwh[hid]
                for hid in self.household_ids
            )
            terminal_adjustment = (
                self.terminal_soc_eur_per_kwh * final_soc_change_kwh
            )
            reward += terminal_adjustment
            info["terminal_soc_adjustment_eur"] = terminal_adjustment

        return (
            self._encode_observation(observation),
            float(reward),
            bool(terminated),
            False,
            info
        )

    def _encode_observation(self, observation: dict[str, Any]) -> np.ndarray:
        houses = observation["houses"]
        if houses.empty:
            return np.zeros(self.observation_space.shape, dtype=self.observation_space.dtype)

        houses = houses.reindex(self.household_ids)
        household_features = np.column_stack(
            (
                houses["consumption"].to_numpy(dtype=np.float32) / 10.0,
                houses["solar_production"].to_numpy(dtype=np.float32) / 10.0,
                houses["ev_consumption"].to_numpy(dtype=np.float32) / 10.0,
                houses["buy_price"].to_numpy(dtype=np.float32),
                houses["sell_price"].to_numpy(dtype=np.float32),
                houses["soc_pct"].to_numpy(dtype=np.float32) / 100.0,
            )
        ).ravel()

        timestamp = pd.Timestamp(observation["timestamp"])
        hour = timestamp.hour + timestamp.minute / 60.0
        day_fraction = (timestamp.dayofyear - 1 + hour / 24.0) / 365.0

        time_features = np.asarray(
            (
                np.sin(2.0 * np.pi * hour / 24.0),
                np.cos(2.0 * np.pi * hour / 24.0),
                np.sin(2.0 * np.pi * day_fraction),
                np.cos(2.0 * np.pi * day_fraction),
            ),
            dtype=np.float32
        )
        encoded = np.concatenate((household_features, time_features)).astype(np.float32, copy=False)
        return encoded