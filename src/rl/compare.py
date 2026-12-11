"""Compare shared-action PPO, discrete per-house PPO, continuous PPO, and rules."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import PPO

from src.config import CACHE_DIR, DEFAULT_TERMINAL_SOC_VALUE_EUR_PER_KWH
from src.env import StoreNetEnv
from src.rl.env import (
    CentralizedBatteryEnv,
    ContinuousPerHouseholdBatteryEnv,
    PerHouseholdBatteryEnv,
)
from src.simulation.core.controller import RuleBasedController


def _summarize_episode(
    controller: str,
    day: str,
    records: list[dict[str, Any]],
    initial_soc_kwh: float,
    final_soc_kwh: float,
    terminal_soc_value_eur_per_kwh: float,
) -> dict[str, float | str]:
    results = pd.DataFrame(records)
    energy_balance_error = (
        results["solar_kwh"]
        + results["grid_bought_kwh"]
        + results["battery_discharged_kwh"]
        - results["total_demand_kwh"]
        - results["grid_sold_kwh"]
        - results["battery_charged_kwh"]
    ).abs().max()
    if float(energy_balance_error) > 1e-4:
        raise ValueError(
            f"Energy balance failed for {controller} on {day}: "
            f"{energy_balance_error:.6f} kWh"
        )

    net_cost = float(results["cost_eur"].sum() - results["revenue_eur"].sum())
    soc_change = final_soc_kwh - initial_soc_kwh
    return {
        "day": day,
        "controller": controller,
        "net_cost_eur": net_cost,
        "inventory_adjusted_cost_eur": (
            net_cost - terminal_soc_value_eur_per_kwh * soc_change
        ),
        "grid_bought_kwh": float(results["grid_bought_kwh"].sum()),
        "grid_sold_kwh": float(results["grid_sold_kwh"].sum()),
        "initial_soc_kwh": initial_soc_kwh,
        "final_soc_kwh": final_soc_kwh,
        "soc_change_kwh": soc_change,
        "terminal_soc_value_eur_per_kwh": terminal_soc_value_eur_per_kwh,
    }


def _run_rl_episode(
    model: PPO,
    env: (
        CentralizedBatteryEnv
        | PerHouseholdBatteryEnv
        | ContinuousPerHouseholdBatteryEnv
    ),
    day: str,
    seed: int,
    terminal_soc_value_eur_per_kwh: float,
    controller_name: str,
) -> dict[str, float | str]:
    observation, _ = env.reset(seed=seed, options={"day": day})
    initial_soc_kwh = sum(env.initial_soc_kwh.values())
    records: list[dict[str, Any]] = []
    terminated = False

    while not terminated:
        action, _ = model.predict(observation, deterministic=True)
        observation, _, terminated, _, info = env.step(action)
        records.append(info["community_record"])

    final_soc_kwh = sum(
        battery.current_charge for battery in env.store_net_env.batteries.values()
    )
    return _summarize_episode(
        controller_name,
        day,
        records,
        initial_soc_kwh,
        final_soc_kwh,
        terminal_soc_value_eur_per_kwh,
    )


def _run_rule_episode(
    env: StoreNetEnv,
    day: str,
    terminal_soc_value_eur_per_kwh: float,
) -> dict[str, float | str]:
    observation = env.reset(day=day)
    initial_soc_kwh = sum(battery.current_charge for battery in env.batteries.values())
    records: list[dict[str, Any]] = []
    done = False

    while not done:
        actions = {
            hid: RuleBasedController.decide(
                float(row["solar_production"]),
                float(row["consumption"]) + float(row["ev_consumption"]),
            )
            for hid, row in observation["houses"].iterrows()
        }
        observation, _, done, info = env.step(actions)
        records.append(info["community_record"])

    final_soc_kwh = sum(battery.current_charge for battery in env.batteries.values())
    return _summarize_episode(
        "rule_based",
        day,
        records,
        initial_soc_kwh,
        final_soc_kwh,
        terminal_soc_value_eur_per_kwh,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-model", type=Path, default=Path("models/ppo_100k"))
    parser.add_argument("--per-house-model", type=Path, default=Path("models/ppo_per_house"))
    parser.add_argument("--continuous-model", type=Path, default=Path("models/ppo_per_house_continuous"))
    parser.add_argument("--eval-start", default="2020-10-01")
    parser.add_argument("--eval-end", default="2020-12-10")
    parser.add_argument("--resolution", default="15min")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--terminal-soc-value", type=float, default=DEFAULT_TERMINAL_SOC_VALUE_EUR_PER_KWH)
    parser.add_argument("--results-path", type=Path, default=Path("reports/rl_comparison.csv"))
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()

    eval_days = pd.date_range(args.eval_start, args.eval_end, freq="D")
    if eval_days.empty:
        raise ValueError("Evaluation date range is empty")
    day_strings = [day.strftime("%Y-%m-%d") for day in eval_days]

    core_env = StoreNetEnv(
        resolution=args.resolution,
        use_batteries=True,
        allow_sharing=False,
        cache_dir=args.cache_dir,
    )
    shared_env = CentralizedBatteryEnv(
        store_net_env=core_env,
        episode_days=day_strings,
        terminal_soc_eur_per_kwh=args.terminal_soc_value,
    )

    per_house_env = PerHouseholdBatteryEnv(
        store_net_env=core_env,
        episode_days=day_strings,
        terminal_soc_eur_per_kwh=args.terminal_soc_value,
    )

    continuous_per_house_env = ContinuousPerHouseholdBatteryEnv(
        store_net_env=core_env,
        episode_days=day_strings,
        terminal_soc_eur_per_kwh=args.terminal_soc_value,
    )
    shared_model = PPO.load(args.shared_model, device="cpu")
    per_house_model = PPO.load(args.per_house_model, device="cpu")
    continuous_model = PPO.load(args.continuous_model, device="cpu")

    rows: list[dict[str, float | str]] = []
    for day in day_strings:
        rows.append(
            _run_rule_episode(core_env, day, args.terminal_soc_value)
        )
        rows.append(
            _run_rl_episode(
                shared_model,
                shared_env,
                day,
                args.seed,
                args.terminal_soc_value,
                "shared_ppo",
            )
        )
        rows.append(
            _run_rl_episode(
                per_house_model,
                per_house_env,
                day,
                args.seed,
                args.terminal_soc_value,
                "per_house_ppo",
            )
        )
        rows.append(
            _run_rl_episode(
                continuous_model,
                continuous_per_house_env,
                day,
                args.seed,
                args.terminal_soc_value,
                "continuous_per_house_ppo",
            )
        )

    results = pd.DataFrame(rows)
    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.results_path, index=False)

    summary_columns = [
        "net_cost_eur",
        "inventory_adjusted_cost_eur",
        "grid_bought_kwh",
        "grid_sold_kwh",
        "soc_change_kwh",
    ]
    summary = results.groupby("controller")[summary_columns].agg(["mean", "std"])
    print(summary.to_string())

    paired_costs = results.pivot(
        index="day", columns="controller", values="inventory_adjusted_cost_eur"
    )
    for controller_name in ("shared_ppo", "per_house_ppo", "continuous_per_house_ppo"):
        savings = paired_costs["rule_based"] - paired_costs[controller_name]
        print(
            f"{controller_name} mean adjusted-cost saving vs rule-based: "
            f"{savings.mean():.3f} EUR/day; lower cost on "
            f"{int((savings > 0).sum())}/{len(savings)} evaluation days"
        )
    print(f"Results saved to {args.results_path}")


if __name__ == "__main__":
    main()
