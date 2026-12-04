"""Autonomous Streamlit view of the same chatbot → robot pipeline as main.py."""

import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from board import EXIT, MAX_MOVES, SIZE, assign_images, generate_board, load_mnist_test
from chatbot import step_dialogue
from digit_classifier.classifier import DigitClassifier
from navigation import BIT, Robot, direction_between
from simulator import Simulator


@st.cache_data
def get_mnist():
    return load_mnist_test()


@st.cache_resource
def get_classifier():
    return DigitClassifier()


def adapt_goal(goal):
    if goal["intent"] == "most_copies":
        return {"mission": "most_digit", "digit": goal["digit"]}
    if goal["intent"] == "exact_total":
        return {"mission": "exact_total", "target": goal["target"]}
    return {"mission": "fewest_steps"}


def setup_state():
    for key, value in {"dialogue": {}, "messages": [], "sim": None, "robot": None,
                       "last_sensor": None, "auto": False, "reveal": False}.items():
        st.session_state.setdefault(key, value)


def new_board():
    goal = adapt_goal(st.session_state.dialogue["goal"])
    seed = int(st.session_state.seed)
    prohibited = generate_board(seed)
    mnist_images, mnist_labels = get_mnist()
    sim = Simulator(prohibited, assign_images(prohibited, mnist_images, mnist_labels, seed), goal)
    robot = Robot(goal, get_classifier().threshold)
    first = sim.observe()
    robot.observe(first["position"], first["alarm"], None, 0.0)
    st.session_state.update(sim=sim, robot=robot, last_sensor=None, auto=False, reveal=False)


def send_chat(text):
    if not text.strip():
        return
    st.session_state.messages.append(("You", text))
    state = step_dialogue(st.session_state.dialogue, text)
    st.session_state.dialogue = state
    st.session_state.messages.append(("Digit Quest", state["message"]))
    if state.get("goal"):
        new_board()


def retry_same_board():
    """Reset game state while intentionally retaining the inferred safety map."""
    sim, prior = st.session_state.sim, st.session_state.robot
    safe, layouts = set(prior.safe), prior.layouts.copy()
    sim.reset()
    robot = Robot(sim.goal, get_classifier().threshold)
    robot.safe |= safe
    robot.layouts = layouts
    first = sim.observe()
    robot.observe(first["position"], first["alarm"], None, 0.0)
    robot.log.insert(0, f"RETRY: retained {len(safe)} safe cells and {len(layouts)} possible layouts.")
    st.session_state.update(robot=robot, last_sensor=None, auto=False, reveal=False)


def robot_step():
    """Perform one autonomous decision, movement, observation, and optional collection."""
    sim, robot = st.session_state.sim, st.session_state.robot
    if sim.status != "running":
        st.session_state.auto = False
        return
    old = sim.observe()
    next_cell = robot.choose_move(old["position"], old["moves_used"])
    if next_cell is None:
        sim.stop()
        robot.log.append("No certified-safe useful move remains; robot stopped.")
        st.session_state.auto = False
        return
    obs = sim.move(direction_between(old["position"], next_cell))
    sensor = {"position": obs["position"], "image": obs["image"], "digit": None,
              "confidence": None, "decision": "No digit at this cell"}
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
    if sim.status != "running":
        st.session_state.auto = False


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


def render_hypothesis_snapshot(robot):
    """Show a small, non-leaking sample of the robot's current CSP knowledge."""
    safe = sorted(robot.safe)
    edge_safe = safe[:2] + safe[-2:] if len(safe) > 2 else safe
    st.caption("Certified-safe sample (first two and last two in row/column order): " +
               (", ".join(map(str, edge_safe)) or "none"))

    layouts = [int(layout) for layout in robot.layouts]
    if not layouts:
        st.warning("No candidate layouts remain consistent with the observations.")
        return
    selected_indexes = list(dict.fromkeys([0, 1, max(0, len(layouts) - 2), len(layouts) - 1]))
    columns = st.columns(len(selected_indexes))
    for column, index in zip(columns, selected_indexes):
        layout = layouts[index]
        rows = []
        for r in range(SIZE):
            rows.append(" ".join("💣" if layout & BIT[(r, c)] else "▫️" for c in range(SIZE)))
        with column:
            st.caption(f"Candidate {index + 1} of {len(layouts)}")
            st.markdown("<div style='font-size:17px;line-height:1.25'>" + "<br>".join(rows) + "</div>",
                        unsafe_allow_html=True)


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

if st.session_state.sim is None:
    st.info("The robot starts only after the chatbot has a complete valid mission.")
    st.stop()

sim, robot = st.session_state.sim, st.session_state.robot
finished = sim.status != "running"
left, middle, right = st.columns([1.4, 1, 1.1])
with left:
    st.subheader("Robot knowledge map")
    reveal = st.checkbox("Reveal Hidden Ground Truth (Post-Run Only)", disabled=not finished, value=st.session_state.reveal)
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
with st.expander("Robot hypothesis snapshot (no hidden ground truth)"):
    st.write("Each mini-grid is one still-possible arrangement of the three hazards. "
             "Observations remove candidates; this panel shows the first two and last two remaining.")
    render_hypothesis_snapshot(robot)
if st.session_state.auto and sim.status == "running":
    time.sleep(delay)
    robot_step()
    st.rerun()
