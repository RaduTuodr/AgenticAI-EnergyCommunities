import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

from src.env import StoreNetEnv
from src.config import CACHE_DIR, DEFAULT_TERMINAL_SOC_VALUE_EUR_PER_KWH
from src.rl.env import CentralizedBatteryEnv


def _date_range(start: str, end: str) -> list[str]:
    days = pd.date_range(start=start, end=end, freq="D")
    if days.empty:
        raise ValueError(f"Training date range is empty: {start} through {end}")
    return [day.strftime("%Y-%m-%d") for day in days]


def _evaluate(model: PPO, env: CentralizedBatteryEnv) -> dict[str, float]:
    observation, _ = env.reset(options={"day": None})
    initial_soc_kwh = sum(env.initial_soc_kwh.values())
    total_reward = 0.0
    records: list[dict] = []
    terminated = False
    while not terminated:
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, _, info = env.step(action)
        total_reward += reward
        records.append(info["community_record"])

    results = pd.DataFrame(records)
    final_soc_kwh = sum(
        battery.current_charge for battery in env.store_net_env.batteries.values()
    )
    return {
        "total_reward_eur": total_reward,
        "net_cost_eur": float(results["cost_eur"].sum() - results["revenue_eur"].sum()),
        "grid_bought_kwh": float(results["grid_bought_kwh"].sum()),
        "grid_sold_kwh": float(results["grid_sold_kwh"].sum()),
        "initial_soc_kwh": initial_soc_kwh,
        "final_soc_kwh": final_soc_kwh,
        "soc_change_kwh": final_soc_kwh - initial_soc_kwh,
        "terminal_adjustment_eur": float(info.get("terminal_soc_adjustment_eur", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--resolution", default="15min")
    parser.add_argument("--train-start", default="2020-01-01")
    parser.add_argument("--train-end", default="2020-09-30")
    parser.add_argument("--eval-start", default="2020-10-15")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--terminal-soc-value",
        type=float,
        default=DEFAULT_TERMINAL_SOC_VALUE_EUR_PER_KWH,
    )
    parser.add_argument("--model-path", type=Path, default=Path("models/ppo_100k"))
    parser.add_argument("--results-path", type=Path, default=Path("reports/ppo_100k.csv"))
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()

    train_env = CentralizedBatteryEnv(
        store_net_env=StoreNetEnv(resolution=args.resolution, cache_dir=args.cache_dir),
        episode_days=_date_range(args.train_start, args.train_end),
        terminal_soc_eur_per_kwh=args.terminal_soc_value,
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        seed=args.seed,
        verbose=1,
        n_steps=2048,
        batch_size=64,
        gamma=1.0,
    )

    model.learn(total_timesteps=args.timesteps)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.model_path))

    eval_env = CentralizedBatteryEnv(
        store_net_env=StoreNetEnv(resolution=args.resolution, cache_dir=args.cache_dir),
        episode_days=[args.eval_start],
        terminal_soc_eur_per_kwh=args.terminal_soc_value,
    )

    metrics = _evaluate(model, eval_env)

    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"eval_start": args.eval_start, **metrics}]).to_csv(
        args.results_path, index=False
    )

    print(f"Evaluation on {args.eval_start}: {metrics}")
    print(f"Model saved to {args.model_path}.zip")
    print(f"Metrics saved to {args.results_path}")


if __name__ == "__main__":
    main()
