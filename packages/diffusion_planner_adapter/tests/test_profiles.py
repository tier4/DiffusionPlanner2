"""Check the bundled T4Scene sampling profiles against what the adapter reads."""

from pathlib import Path

import pytest
import yaml
from diffusion_planner_adapter import window_profile

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
PROFILES = {"window": 80, "online": 0}

# Every field the adapter consumes: ego motion, steering and indicator, tracked
# objects, traffic-light groups and the route. Nothing else is sampled.
ADAPTER_INPUTS = {
    "odometry",
    "steering",
    "indicator",
    "annotations",
    "traffic_lights",
    "route",
}


def load(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())


def test_installed_window_profile_matches_source():
    assert window_profile().read_text() == (CONFIG_DIR / "window.yaml").read_text()


@pytest.mark.parametrize(("name", "future_steps"), PROFILES.items())
def test_profile_samples_exactly_what_the_adapter_reads(name, future_steps):
    profile = load(name)
    grid = profile["grid"]
    # The adapter reads 36 rows of 0.1 s: the 31-row model history plus 0.5 s of context.
    assert grid["interval_ns"] == 100_000_000
    assert grid["history_steps"] == 36
    assert grid["future_steps"] == future_steps
    assert set(profile["inputs"]) == ADAPTER_INPUTS
    assert set(profile["resampling"]) == ADAPTER_INPUTS
    assert profile["resampling"]["annotations"]["timestamp_tolerance_ns"] == 1_000
    assert profile["resampling"]["traffic_lights"] == {
        "method": "previous_per_group",
        "max_age_ns": 300_000_000,
    }
    assert profile["frames"] == {"scene": "map", "body": "base_link"}


def test_profiles_differ_only_in_future_rows_and_observation_order():
    window, online = load("window"), load("online")
    assert window["observations"]["timestamp_order"] == "sorted"
    assert online["observations"]["timestamp_order"] == "received_monotonic"
    for profile in (window, online):
        del profile["grid"]["future_steps"]
        del profile["observations"]["timestamp_order"]
    assert window == online
