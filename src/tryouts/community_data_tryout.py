from src.CommunityData import CommunityData
from src.config import CACHE_DIR, DEFAULT_SIMULATION_DAY

if __name__ == "__main__":
    community = CommunityData(CACHE_DIR, day=DEFAULT_SIMULATION_DAY)

    print(community.get_data(1))
    print(community.get_data("00:00 - 00:15"))
    print("H1 consumption at 00:00-00:15 (kW):", community.get_data("00:00 - 00:15").loc["H1", "consumption"])

    battery_specs = community.get_battery_specs()
    print(f"Total households with batteries: {len(battery_specs)} / {len(community.household_ids)}")
    print("Household H1 Battery Spec:", battery_specs.get("H1"))
