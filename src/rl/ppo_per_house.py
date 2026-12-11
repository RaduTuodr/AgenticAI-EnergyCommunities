"""Train and evaluate PPO with continuous battery power per household."""

import argparse
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

from src.config import CACHE_DIR, DEFAULT_TERMINAL_SOC_VALUE_EUR_PER_KWH
from src.env import StoreNetEnv
from src.rl.env import ContinuousPerHouseholdBatteryEnv
from src.rl.ppo import _date_range, _evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=500_000)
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
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/ppo_per_house_continuous"),
    )
    parser.add_argument("--results-path", type=Path, default=Path("reports/ppo_per_house.csv"))
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()

    train_env = ContinuousPerHouseholdBatteryEnv(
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
        batch_size=256,
        gamma=1.0,
        policy_kwargs={"log_std_init": -1.5},
    )
    model.learn(total_timesteps=args.timesteps)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.model_path))

    eval_env = ContinuousPerHouseholdBatteryEnv(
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
