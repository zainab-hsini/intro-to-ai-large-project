# Autonomous Streamlit view of the same chatbot → robot pipeline as main.py.

import sys
import time
from pathlib import Path

import streamlit as st

# Add the src directory to sys.path so that the imports below work.
ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Import the modules that implement the chatbot, board generation, 
# simulator, navigation, and digit classifier.
from board import EXIT, MAX_MOVES, SIZE, assign_images, generate_board, load_mnist_test
from chatbot import step_dialogue
from digit_classifier.classifier import DigitClassifier
from navigation import BIT, Robot, all_valid_layouts, direction_between
from simulator import Simulator

TOTAL_VALID_LAYOUTS = len(all_valid_layouts())

# The following functions are cached to avoid reloading the 
# MNIST data and classifier on every rerun.
@st.cache_data
def get_mnist():
    return load_mnist_test()


@st.cache_resource
def get_classifier():
    return DigitClassifier()

# The following functions implement the Streamlit app's logic for 
# adapting the chatbot goal, setting up the state, generating a new board, 
# sending a command to the chatbot, retrying the same board, performing a robot step, 
# and rendering the grid and hypothesis snapshot
def adapt_goal(goal):
    if goal["intent"] == "most_copies":
        return {"mission": "most_digit", "digit": goal["digit"]}
    if goal["intent"] == "exact_total":
        return {"mission": "exact_total", "target": goal["target"]}
    return {"mission": "fewest_steps"}

def setup_state():
    for key, value in {"dialogue": {}, "messages": [], "sim": None, "robot": None,
                       "last_sensor": None, "auto": False, "reveal": False,
                       "belief_history": []}.items():
        st.session_state.setdefault(key, value)


def record_belief(robot, observation):
    """Store only robot-visible inference state for the live display."""
    previous = st.session_state.belief_history[-1] if st.session_state.belief_history else None
    latest = robot.observation_history[-1] if robot.observation_history else {}
    remaining = len(robot.layouts)
    snapshot = {
        "step": observation["moves_used"],
        "position": observation["position"],
        "alarm": latest.get("alarm"),
        "newly_certified": latest.get("newly_certified", []),
        "safe_cells": len(robot.safe),
        "remaining_layouts": remaining,
        "eliminated": (previous["remaining_layouts"] if previous else TOTAL_VALID_LAYOUTS) - remaining,
    }
    st.session_state.belief_history.append(snapshot)
    if snapshot["eliminated"] or snapshot["newly_certified"]:
        newly_safe = ", ".join(map(str, snapshot["newly_certified"])) or "none"
        robot.log.append(
            f"INFERENCE: eliminated {snapshot['eliminated']:,} candidate layout(s); "
            f"new safe: {newly_safe}"
        )


def new_board():
    goal = adapt_goal(st.session_state.dialogue["goal"])
    seed = int(st.session_state.seed)
    prohibited = generate_board(seed)
    mnist_images, mnist_labels = get_mnist()
    sim = Simulator(prohibited, assign_images(prohibited, mnist_images, mnist_labels, seed), goal)
    robot = Robot(goal, get_classifier().threshold)
    first = sim.observe()
    robot.observe(first["position"], first["alarm"], None, 0.0)
    st.session_state.update(sim=sim, robot=robot, last_sensor=None, auto=False, reveal=False,
                            belief_history=[])
    record_belief(robot, first)

# This function sends a command to the chatbot, updates the dialogue 
# state, and generates a new board if a goal is reached.
def send_chat(text):
    if not text.strip():
        return
    st.session_state.messages.append(("You", text))
    state = step_dialogue(st.session_state.dialogue, text)
    st.session_state.dialogue = state
    st.session_state.messages.append(("Digit Quest", state["message"]))
    if state.get("goal"):
        new_board()

# This function resets the game state while intentionally retaining the 
# inferred safety map.
def retry_same_board():
    sim, prior = st.session_state.sim, st.session_state.robot
    safe, layouts = set(prior.safe), prior.layouts.copy()
    sim.reset()
    robot = Robot(sim.goal, get_classifier().threshold)
    robot.safe |= safe
    robot.layouts = layouts
    first = sim.observe()
    robot.observe(first["position"], first["alarm"], None, 0.0)
    robot.log.insert(0, f"RETRY: retained {len(safe)} safe cells and {len(layouts)} possible layouts.")
    st.session_state.update(robot=robot, last_sensor=None, auto=False, reveal=False,
                            belief_history=[])
    record_belief(robot, first)

# This function performs one autonomous decision, movement, observation, 
# and optional collection.
def robot_step():
    sim, robot = st.session_state.sim, st.session_state.robot
    # If the simulation is not running, stop the auto-run and return.
    if sim.status != "running":
        st.session_state.auto = False
        return
    old = sim.observe()
    next_cell = robot.choose_move(old["position"], old["moves_used"])
    
    # If no certified-safe useful move remains, stop the simulation and auto-run.
    if next_cell is None:
        sim.stop()
        robot.log.append("No certified-safe useful move remains; robot stopped.")
        record_belief(robot, sim.observe())
        st.session_state.auto = False
        return
    obs = sim.move(direction_between(old["position"], next_cell))
    sensor = {"position": obs["position"], "image": obs["image"], "digit": None,
              "confidence": None, "decision": "No digit at this cell"}
    
    # If the robot is still running and there is an image, classify it and decide whether to collect it.
    if obs["status"] == "running" and obs["image"] is not None:
        digit, confidence, _ = get_classifier().classify_digit(obs["image"])
        collect = robot.observe(obs["position"], obs["alarm"], digit, confidence)
        sensor.update(digit=digit, confidence=confidence, decision="Collect" if collect else "Skip")
        if collect:
            sim.collect(digit)
    elif obs["status"] == "running":
        robot.observe(obs["position"], obs["alarm"], None, 0.0)
    else:
        sensor["decision"] = f"Run ended: {obs['status']}"
    st.session_state.last_sensor = sensor
    record_belief(robot, obs)
    if sim.status != "running":
        st.session_state.auto = False

# This function renders the game grid based on the simulation and robot states.
def render_grid(sim, robot, reveal):
    rows = []
    for r in range(SIZE):
        row = []
        for c in range(SIZE):
            cell = (r, c)
            if cell == sim.position:
                mark = "🤖"
            elif cell == EXIT:
                mark = "🏁"
            elif reveal and cell in sim._prohibited:
                mark = "💣"
            elif reveal and cell in sim._images:
                mark = f"{sim._images[cell][1]}️⃣"
            elif cell in robot.visited:
                mark = "🟨" if robot.alarm.get(cell) else "🟩"
            elif cell in robot.safe:
                mark = "🟦"
            else:
                mark = "⬜"
            row.append(mark)
        rows.append("&nbsp;".join(row))
    st.markdown("<div style='font-size:32px;line-height:1.3'>" + "<br>".join(rows) + "</div>", unsafe_allow_html=True)
    st.caption("🟩 visited/no alarm · 🟨 visited/alarm · 🟦 certified safe · ⬜ unknown")

def hazard_counts(robot):
    """Count candidate layouts containing each cell as a hazard.

    This calculation reads only ``robot.layouts``, the bitmasks remaining after
    the robot's own alarm observations; it never reads simulator hidden state.
    """
    layouts = [int(layout) for layout in robot.layouts]
    return {
        cell: sum(bool(layout & BIT[cell]) for layout in layouts)
        for cell in BIT
    }


def render_belief_grid(robot):
    """Render the CSP hazard belief state as exact counts and percentages."""
    remaining = len(robot.layouts)
    if not remaining:
        st.warning("No candidate layouts remain consistent with the observations.")
        return
    counts = hazard_counts(robot)
    rows = []
    for r in range(SIZE):
        cells = []
        for c in range(SIZE):
            count = counts[(r, c)]
            percent = 100 * count / remaining
            if count == 0:
                icon = "🟦"
            elif count == remaining:
                icon = "💣"
            else:
                icon = "🟨"
            cells.append(f"{icon}<br><b>{percent:.0f}%</b><br><small>{count}/{remaining}</small>")
        rows.append("<td>" + "</td><td>".join(cells) + "</td>")
    st.markdown(
        "<table style='text-align:center;border-collapse:separate;border-spacing:4px;font-size:13px'>"
        + "".join(f"<tr>{row}</tr>" for row in rows) + "</table>",
        unsafe_allow_html=True,
    )
    st.caption("🟦 0% = certified safe · 💣 100% = deduced hazard · 🟨 1–99% = uncertain")


def render_candidate_gallery(robot, position):
    """Show candidate-board samples, not the simulator's true hazard board."""
    layouts = [int(layout) for layout in robot.layouts]
    if not layouts:
        st.warning("No candidate layouts remain consistent with the observations.")
        return
    selected_indexes = list(dict.fromkeys([
        0,
        min(1, len(layouts) - 1),
        max(0, len(layouts) - 2),
        len(layouts) - 1,
    ]))
    columns = st.columns(len(selected_indexes))
    for column, index in zip(columns, selected_indexes):
        layout = layouts[index]
        rows = []
        for r in range(SIZE):
            row = []
            for c in range(SIZE):
                cell = (r, c)
                if cell == position:
                    mark = "🤖"
                elif layout & BIT[cell]:
                    mark = "💣"
                elif cell in robot.visited:
                    mark = "•"
                else:
                    mark = "▫️"
                row.append(mark)
            rows.append(" ".join(row))
        with column:
            st.caption(f"Candidate {index + 1} of {len(layouts)}")
            st.markdown("<div style='font-size:17px;line-height:1.25'>" + "<br>".join(rows) + "</div>",
                        unsafe_allow_html=True)
    st.caption("🤖 current robot · • visited path · 💣 hazard placement in this candidate only")


def render_live_inference(robot, position):
    """Display Zainab's bitmask inference state without hidden-ground-truth access."""
    remaining = len(robot.layouts)
    eliminated = 100 * (TOTAL_VALID_LAYOUTS - remaining) / TOTAL_VALID_LAYOUTS
    counter, safe_counter, revisions = st.columns(3)
    counter.metric("Remaining Possible Boards", f"{remaining:,} / {TOTAL_VALID_LAYOUTS:,}",
                   f"{eliminated:.1f}% eliminated")
    safe_counter.metric("Certified Safe Cells", f"{len(robot.safe)} / {SIZE * SIZE}")
    revision_count = sum(item["goal_changed"] for item in robot.decision_history)
    revisions.metric("Route Revisions", revision_count)
    if remaining == 1:
        st.success(f"Unique Hazard Layout Identified (1 / {TOTAL_VALID_LAYOUTS:,} remaining)")

    left, right = st.columns([1, 1.15])
    with left:
        st.markdown("**Hazard probability / belief grid**")
        render_belief_grid(robot)
    with right:
        st.markdown("**Current BFS route**")
        route = list(robot.last_path or [])
        if position in route:
            route = route[route.index(position):]
        if route:
            st.code(" → ".join(map(str, route)), language=None)
        else:
            st.caption("The robot will choose its first route on the next autonomous decision.")
        if robot.last_goal is not None:
            st.caption(f"Current destination: {robot.last_goal}")
        if robot.kind == "exact_total" and robot.last_plan:
            st.caption("Current exact-total plan: " + " → ".join(map(str, robot.last_plan)))
        elif robot.kind == "fewest_steps" and not robot.exit_route_known:
            st.caption("Lookahead is selecting a certified-safe cell that is expected to reveal an exit corridor.")

    st.markdown("**Surviving candidate hazard boards**")
    render_candidate_gallery(robot, position)

# Set up the initial state of the application.
setup_state()
st.set_page_config(page_title="Digit Quest", layout="wide")
st.title("Digit Quest: Autonomous AI Robot")
st.caption("Chatbot → simulator → CSP inference/BFS → CNN digit decision")

with st.sidebar:
    st.number_input("Board seed", min_value=0, value=1, step=1, key="seed")
    delay = st.slider("Auto-run delay (seconds)", 0.2, 1.5, 0.6, 0.1)
    if st.session_state.dialogue.get("goal") and st.button("Generate New Board"):
        new_board()
        st.rerun()

# Display the chatbot dialogue, input box, and mission instructions.
st.subheader("Chatbot mission")
for speaker, message in st.session_state.messages[-6:]:
    st.write(f"**{speaker}:** {message}")
label = "Reply to the chatbot" if st.session_state.dialogue.get("pending_intent") else "Tell the robot its mission"
with st.form("chat", clear_on_submit=True):
    command = st.text_input(label, placeholder="Type any mission, e.g. reach the exit with exactly three points")
    submitted = st.form_submit_button("Start autonomous robot")
if submitted:
    send_chat(command)
    st.rerun()
st.caption("The chatbot accepts natural-language missions and asks a follow-up when required information is missing.")

# If the chatbot has a complete valid mission, the robot will start automatically. 
# The robot uses its sensors to detect alarms and classify digits, and it will stop 
# when it has completed its mission or when no safe moves remain.
if st.session_state.sim is None:
    st.info("The robot starts only after the chatbot has a complete valid mission.")
    st.stop()
# If the robot is running, display its knowledge map, execution controls, 
# and sensor readings.
sim, robot = st.session_state.sim, st.session_state.robot
finished = sim.status != "running"
left, middle, right = st.columns([1.4, 1, 1.1])
with left: 
    st.subheader("Robot knowledge map")
    reveal = st.checkbox("Reveal Hidden Ground Truth (Evaluation Only)", disabled=not finished, value=st.session_state.reveal)
    st.session_state.reveal = reveal if finished else False
    render_grid(sim, robot, st.session_state.reveal)
with middle:
    st.subheader("Autonomous execution")
    a, b, c = st.columns(3)
    if a.button("Auto-Run", disabled=finished or st.session_state.auto): st.session_state.auto = True
    if b.button("Step Once", disabled=finished): robot_step(); st.rerun()
    if c.button("Pause", disabled=not st.session_state.auto): st.session_state.auto = False; st.rerun()
    if st.button("Retry Same Board (Keep Robot Memory)"): retry_same_board(); st.rerun()
    st.metric("Status", sim.status)
    st.metric("Moves", f"{sim.moves_used} / {MAX_MOVES}")
    st.metric("Score / target", f"{sim.score} / {sim.goal.get('target', '—')}")
    st.metric("Safe cells / layouts", f"{len(robot.safe)} / {len(robot.layouts)}")
with right:
    st.subheader("Cell sensor & classifier")
    sensor = st.session_state.last_sensor
    if sensor and sensor["image"] is not None:
        st.image(sensor["image"], width=150, caption=f"MNIST image at {sensor['position']}")
        st.write(f"Prediction: **{sensor['digit']}**")
        st.write(f"Confidence: **{sensor['confidence']:.4f}**; τ = {get_classifier().threshold:.4f}")
        st.write(f"Decision: **{sensor['decision']}**")
    else:
        st.info(sensor["decision"] if sensor else "Awaiting first observation.")
st.subheader("Visible adaptation log")
st.code("\n".join(robot.log[-18:]) or "Robot initialized.", language=None)

st.subheader("Live Possible Boards & Hazard Inference")
st.caption("Every value below is computed from the robot's surviving bitmask layouts and its own observations. "
           "It does not read the hidden board during gameplay.")
render_live_inference(robot, sim.position)

# If the robot has made any inferences, display a line chart of the 
# number of certified-safe cells and remaining candidate layouts after each observation.
history = st.session_state.belief_history
if history:
    st.markdown("**Inference progress after each robot observation**")
    safe_progress, layout_progress = st.columns(2)
    with safe_progress:
        st.caption("Certified-safe cells")
        st.line_chart({"Certified safe cells": [item["safe_cells"] for item in history]}, width="stretch")
    with layout_progress:
        st.caption("Remaining possible boards")
        st.line_chart({"Candidate layouts": [item["remaining_layouts"] for item in history]}, width="stretch")
    latest = history[-1]
    if latest["eliminated"] or latest["newly_certified"]:
        new_cells = ", ".join(map(str, latest["newly_certified"])) or "none"
        st.info(f"Latest inference: eliminated {latest['eliminated']:,} candidate board(s); "
                f"newly certified safe cells: {new_cells}.")
if st.session_state.auto and sim.status == "running":
    time.sleep(delay)
    robot_step()
    st.rerun()
