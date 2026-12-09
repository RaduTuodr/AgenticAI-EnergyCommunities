from pathlib import Path
import matplotlib.pyplot as plt

from src.CommunityData import CommunityData
from src.config import CACHE_DIR, DEFAULT_SIMULATION_DAY
from src.plots.plot_day import plot_community, plot_households
from src.simulation.core.controller import RuleBasedController
from src.simulation.main import run_simulation

HOUSEHOLDS_TO_PLOT = ["H1", "H4", "H6"]
TIME_STEP = 0.25
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "plots" / "plots"

community_data = CommunityData(CACHE_DIR, day=DEFAULT_SIMULATION_DAY)
controller = RuleBasedController()

community_df, household_df = run_simulation(
    community_data=community_data,
    controller=controller,
    time_step_hours=TIME_STEP,
    use_batteries=True,
    allow_sharing=True,
    track_households=True,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fig_comm = plot_community(community_df, time_step_hours=TIME_STEP)
fig_comm.savefig(OUTPUT_DIR / "community_day.png", dpi=150)

fig_hh = plot_households(household_df, HOUSEHOLDS_TO_PLOT, time_step_hours=TIME_STEP)
fig_hh.savefig(OUTPUT_DIR / "households_day.png", dpi=150)

plt.close("all")
