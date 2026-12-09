from dataclasses import dataclass
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INDEX_PATH = DATA_DIR / "index.json"
CACHE_DIR = DATA_DIR / "cache"
CATALOG_PATH = BASE_DIR / "data_catalog.md"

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

# Irish residential Day/Night tariff defaults (EUR/kWh), since StoreNet has no price data.
# Day rate applies 08:00-23:00; Night rate applies 23:00-08:00.
DEFAULT_DAY_BUY_PRICE_EUR = 0.32
DEFAULT_NIGHT_BUY_PRICE_EUR = 0.16
DEFAULT_SELL_PRICE_EUR = 0.185
DAY_TARIFF_START_HOUR = 8
DAY_TARIFF_END_HOUR = 23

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
