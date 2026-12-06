"""Streamlit experiment dashboard for the autonomous Digit Quest robot.

This page deliberately reuses the production simulator, navigation policy, and
classifier.  It does not expose hidden hazards or true digit labels to the
robot; the timeline visualizes only the robot's own observations and choices.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from board import assign_images, generate_board, load_mnist_test
from digit_classifier.classifier import DigitClassifier
from navigation import run_robot
from simulator import Simulator


EXPERIMENTS = {
    "Fewest steps": {"mission": "fewest_steps"},
    "Most copies of digit 1": {"mission": "most_digit", "digit": 1},
    "Exact total of 8": {"mission": "exact_total", "target": 8},
}


@st.cache_data
def mnist_data():
    return load_mnist_test()


@st.cache_resource
def classifier():
    return DigitClassifier()


def cell_name(cell):
    return "—" if cell is None else f"({cell[0]}, {cell[1]})"


def run_experiment(name, goal, seed):
    """Run the existing autonomous pipeline once and retain explainable traces."""
    prohibited = generate_board(seed=seed)
    images, labels = mnist_data()
    sim = Simulator(prohibited, assign_images(prohibited, images, labels, seed=seed), goal)
    model = classifier()
    final_observation, robot = run_robot(
        sim,
        lambda image: model.classify_digit(image)[:2],
        tau=model.threshold,
    )

    decisions = pd.DataFrame(robot.decision_history)
    if not decisions.empty:
        decisions["position"] = decisions["position"].map(cell_name)
        decisions["previous_goal"] = decisions["previous_goal"].map(cell_name)
        decisions["chosen_goal"] = decisions["chosen_goal"].map(cell_name)
        decisions["newly_certified"] = decisions["newly_certified"].map(
            lambda cells: ", ".join(map(cell_name, cells)) or "none"
        )

    observations = pd.DataFrame(robot.observation_history)
    if not observations.empty:
        observations.insert(0, "observation", range(1, len(observations) + 1))
        observations["cell"] = observations["cell"].map(cell_name)
        observations["newly_certified"] = observations["newly_certified"].map(
            lambda cells: ", ".join(map(cell_name, cells)) or "none"
        )

    requested = goal.get("digit")
    requested_collected = (
        final_observation["collected"].count(requested) if requested is not None else None
    )
    return {
        "name": name,
        "goal": goal,
        "status": final_observation["status"],
        "moves": final_observation["moves_used"],
        "score": final_observation["score"],
        "requested_collected": requested_collected,
        "decisions": decisions,
        "observations": observations,
        "revisions": sum(item["goal_changed"] for item in robot.decision_history),
    }


st.set_page_config(page_title="Digit Quest Experiments", layout="wide")
st.title("Autonomous robot evaluation")
st.caption("Three reproducible missions using the same board seed, move budget, robot, simulator, and CNN classifier.")

with st.sidebar:
    seed = st.number_input("Board seed", min_value=0, value=1, step=1)
    run = st.button("Run all three experiments", type="primary")

if run or "evaluation_results" not in st.session_state or st.session_state.get("evaluation_seed") != seed:
    with st.spinner("Running the production robot on all three missions..."):
        st.session_state.evaluation_results = {
            name: run_experiment(name, goal, int(seed))
            for name, goal in EXPERIMENTS.items()
        }
        st.session_state.evaluation_seed = seed

results = st.session_state.evaluation_results
summary = []
for item in results.values():
    summary.append({
        "Mission": item["name"],
        "Result": item["status"],
        "Moves used": item["moves"],
        "Score": item["score"],
        "Requested digits collected": str(item["requested_collected"]) if item["requested_collected"] is not None else "—",
        "Route revisions": item["revisions"],
    })

st.subheader("Mission results")
st.dataframe(pd.DataFrame(summary), width="stretch", hide_index=True)
st.caption("All three rows use the same board seed and the same 40-move budget; only the mission changes.")

selected_name = st.selectbox("Inspect one mission", list(results))
selected = results[selected_name]
first, second, third = st.columns(3)
first.metric("Result", selected["status"])
second.metric("Moves", f"{selected['moves']} / 40")
third.metric("Route revisions", selected["revisions"])

st.subheader("Visible adaptation")
st.caption("The robot updates its candidate hazard layouts after each alarm observation. Certified-safe cells can make a previously chosen route no longer best.")
observations = selected["observations"]
if observations.empty:
    st.info("This run produced no observations.")
else:
    safe_chart, layouts_chart = st.columns(2)
    with safe_chart:
        st.caption("Certified-safe cells")
        st.line_chart(observations.set_index("observation")[["safe_cells"]], width="stretch")
    with layouts_chart:
        st.caption("Candidate hazard layouts")
        st.line_chart(observations.set_index("observation")[["candidate_layouts"]], width="stretch")
    adaptation = observations[observations["newly_certified"] != "none"][
        ["observation", "cell", "alarm", "newly_certified", "safe_cells", "candidate_layouts"]
    ]
    st.dataframe(adaptation, width="stretch", hide_index=True)

decisions = selected["decisions"]
if not decisions.empty:
    st.subheader("Decision trace")
    st.caption("A route revision occurs when the chosen destination changes from the previous decision after new robot-visible evidence.")
    st.dataframe(
        decisions[["move", "position", "newly_certified", "previous_goal", "chosen_goal", "goal_changed", "safe_cells", "candidate_layouts"]],
        width="stretch",
        hide_index=True,
    )

st.subheader("Limitation")
st.info(
    "The robot deliberately refuses to enter cells that are not certified safe. This avoids hazard failures, "
    "but an exact-total mission can end in an early stop when the robot cannot certify a reachable set of confident digits that sums to the target."
)
