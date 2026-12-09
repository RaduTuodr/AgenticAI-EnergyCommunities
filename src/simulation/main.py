import pandas as pd
from src.CommunityData import CommunityData
from src.PrettyPrint.table_print import table_print
from src.config import CACHE_DIR, DEFAULT_SIMULATION_DAY
from src.env import StoreNetEnv
from src.simulation.core.controller import RuleBasedController


def run_simulation(
        community_data: CommunityData,
        controller: RuleBasedController,
        time_step_hours: float = 0.25,
        use_batteries: bool = True,
        allow_sharing: bool = False,
        track_households: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:

    if abs(community_data.time_step_hours - time_step_hours) > 1e-9:
        community_data = community_data.resample(time_step_hours)

    env = StoreNetEnv(
        resolution=f"{int(round(community_data.time_step_hours * 60))}min"
        if community_data.time_step_hours < 1.0
        else "1h",
        use_batteries=use_batteries,
        allow_sharing=allow_sharing,
        community_data=community_data,
    )

    obs = env.reset(day=None)
    records = []
    hh_records = [] if track_households else None

    done = False
    while not done:
        houses_df = obs["houses"]
        actions = {
            hid: controller.decide(
                float(row["solar_production"]),
                float(row["consumption"]) + float(row["ev_consumption"]),
            )
            for hid, row in houses_df.iterrows()
        }
        obs, _, done, info = env.step(actions)
        records.append(info["community_record"])
        if hh_records is not None:
            hh_records.extend(info["household_records"])

    community_df = pd.DataFrame(records)
    if hh_records is not None:
        return community_df, pd.DataFrame(hh_records)
    return community_df


def compute_results(table: pd.DataFrame, time_step_hours: float = 0.25) -> dict:
    """Compute community cost metrics from record table."""
    total_bought = float(table["grid_bought_kwh"].sum())
    total_sold = float(table["grid_sold_kwh"].sum())
    total_cost = float(table["cost_eur"].sum() - table["revenue_eur"].sum())

    total_solar = float(table["solar_kwh"].sum())
    solar_used_inside = total_solar - total_sold
    self_consumption_ratio = (solar_used_inside / total_solar) * 100 if total_solar > 0 else 0.0

    peak_grid_power = float((table["grid_bought_kwh"] / time_step_hours).max())
    shared_energy = float(table["shared_kwh"].sum()) if "shared_kwh" in table.columns else 0.0

    return {
        "Total Energy Bought": total_bought,
        "Total Energy Sold": total_sold,
        "Total Cost": total_cost,
        "Self-Consumption": self_consumption_ratio,
        "Peak Grid Power (kW)": peak_grid_power,
        "Shared Between Neighbours": shared_energy,
    }


def check_energy_balance(table: pd.DataFrame, tolerance: float = 1e-4) -> bool:
    """Energy In = Energy Out check."""
    energy_in = (
        table["solar_kwh"] + table["grid_bought_kwh"] + table["battery_discharged_kwh"]
    )
    energy_out = (
        table["total_demand_kwh"]
        + table["grid_sold_kwh"]
        + table["battery_charged_kwh"]
    )
    diff = (energy_in - energy_out).abs()
    max_error = float(diff.max())
    if max_error > tolerance:
        bad_idx = diff.idxmax()
        bad_step = int(bad_idx) + 1
        raise ValueError(
            f"Energy Balance failed at step {bad_step}. "
            f"IN={energy_in.loc[bad_idx]:.4f}, OUT={energy_out.loc[bad_idx]:.4f}"
        )
    return True


if __name__ == "__main__":
    # community = CommunityData(CACHE_DIR, day=DEFAULT_SIMULATION_DAY)
    # community = CommunityData(CACHE_DIR, day=None, start="2020-01-01 01:00", end="2020-12-11 23:45")
    community = CommunityData(CACHE_DIR, day=None, start="2020-07-01 01:00", end="2020-08-01 23:45")
    controller = RuleBasedController()

    table_nobat = run_simulation(community, controller, use_batteries=False, allow_sharing=False)
    check_energy_balance(table_nobat)
    res_nobat = compute_results(table_nobat)

    table_ind = run_simulation(community, controller, use_batteries=True, allow_sharing=False)
    check_energy_balance(table_ind)
    res_ind = compute_results(table_ind)

    table_shared = run_simulation(community, controller, use_batteries=True, allow_sharing=True)
    check_energy_balance(table_shared)
    res_shared = compute_results(table_shared)

    table_print([("No Batteries", res_nobat), ("Individual BESS", res_ind), ("BESS + Sharing", res_shared)])
