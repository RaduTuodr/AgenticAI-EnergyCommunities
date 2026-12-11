from dataclasses import dataclass
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INDEX_PATH = DATA_DIR / "index.json"
CACHE_DIR = DATA_DIR / "cache"
CATALOG_PATH = BASE_DIR / "data_catalog.md"
EV_CACHE_PATH = CACHE_DIR / "ev_15min.parquet"

STORENET_DIR = Path(
    os.environ.get("STORENET_DIR", str(BASE_DIR.parent / "storenet"))
).resolve()

HOUSE_IDS = [f"H{i}" for i in range(1, 21)]

STORENET_MIN_SOC_PCT = 0.1
STORENET_MAX_SOC_PCT = 0.9

# StoreNet household battery specifications (Sonnen 3.3 kW / 10 kWh, 10-90% usable SoC)
STORENET_BATTERY_SPECS = {
    "model_id": 1,
    "name": "SonnenBatterie (StoreNet)",
    "capacity": 10.0,
    "max_charge": 3.3,
    "max_discharge": 3.3,
    "efficiency": 0.95,
    "initial_charge": 5.0,
    "final_charge": 5.0,
    "min_soc_kwh": 10.0 * STORENET_MIN_SOC_PCT,
    "max_soc_kwh": 10.0 * STORENET_MAX_SOC_PCT,
}

EV_SPECS = {
    "H1":  {"charger_kw": 7.4, "battery_kwh": 60.0, "daily_kwh_mean": 11.0, "daily_kwh_std": 3.5},
    "H2":  {"charger_kw": 7.4, "battery_kwh": 62.0, "daily_kwh_mean": 11.5, "daily_kwh_std": 3.5},
    "H3":  {"charger_kw": 3.7, "battery_kwh": 50.0, "daily_kwh_mean": 9.0,  "daily_kwh_std": 3.0},
    "H6":  {"charger_kw": 7.4, "battery_kwh": 75.0, "daily_kwh_mean": 14.0, "daily_kwh_std": 4.5},
    "H7":  {"charger_kw": 7.4, "battery_kwh": 64.0, "daily_kwh_mean": 12.0, "daily_kwh_std": 4.0},
    "H8":  {"charger_kw": 3.7, "battery_kwh": 52.0, "daily_kwh_mean": 10.5, "daily_kwh_std": 3.2},
    "H9":  {"charger_kw": 3.7, "battery_kwh": 54.0, "daily_kwh_mean": 9.5,  "daily_kwh_std": 3.0},
    "H10": {"charger_kw": 7.4, "battery_kwh": 70.0, "daily_kwh_mean": 13.5, "daily_kwh_std": 4.2},
    "H11": {"charger_kw": 7.4, "battery_kwh": 68.0, "daily_kwh_mean": 13.0, "daily_kwh_std": 4.0},
    "H15": {"charger_kw": 3.7, "battery_kwh": 48.0, "daily_kwh_mean": 8.5,  "daily_kwh_std": 2.5},
    "H18": {"charger_kw": 7.4, "battery_kwh": 77.0, "daily_kwh_mean": 15.0, "daily_kwh_std": 4.5},
    "H19": {"charger_kw": 3.7, "battery_kwh": 58.0, "daily_kwh_mean": 10.0, "daily_kwh_std": 3.2},
}

# Irish residential Day/Night tariff defaults (EUR/kWh), since StoreNet has no price data.
# Day rate applies 08:00-23:00; Night rate applies 23:00-08:00.
DEFAULT_DAY_BUY_PRICE_EUR = 0.32
DEFAULT_NIGHT_BUY_PRICE_EUR = 0.16
DEFAULT_SELL_PRICE_EUR = 0.185
DAY_TARIFF_START_HOUR = 8
DAY_TARIFF_END_HOUR = 23
DEFAULT_TERMINAL_SOC_VALUE_EUR_PER_KWH = DEFAULT_NIGHT_BUY_PRICE_EUR

# Default replay day with complete data across all 20 households (sunny summer day)
DEFAULT_SIMULATION_DAY = "2020-06-15"


@dataclass
class SimulationConfig:
    """Simulation control parameters."""

    time_step_hours: float = 0.25
    resolution: str = "15min"
    day: str | None = DEFAULT_SIMULATION_DAY
    storenet_dir: Path = STORENET_DIR
    index_path: Path = INDEX_PATH
    cache_dir: Path = CACHE_DIR
    energy_balance_tolerance: float = 1e-4
    day_buy_price: float = DEFAULT_DAY_BUY_PRICE_EUR
    night_buy_price: float = DEFAULT_NIGHT_BUY_PRICE_EUR
    sell_price: float = DEFAULT_SELL_PRICE_EUR
