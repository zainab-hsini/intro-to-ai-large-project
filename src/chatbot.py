"""Import-safe interface for the team's rule-based chatbot.

``2_chatbot.py`` is a notebook export with a top-level terminal conversation.
This adapter reuses its definitions without starting that conversation, and
adds a one-turn helper for Streamlit.
"""

import ast
import types
from pathlib import Path


def _rules():
    source = Path(__file__).resolve().parents[1] / "2_chatbot.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    definitions = []
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "chatbot"):
            break
        definitions.append(node)
    tree.body = definitions
    module = types.ModuleType("chatbot_rules")
    exec(compile(tree, str(source), "exec"), module.__dict__)
    return module


_module = _rules()
KB = _module.KB
normalize = _module.normalize


def detect_intent(text):
    """Recognize the documented patterns plus clear deterministic synonyms."""
    cleaned = normalize(text)
    fewest_step_synonyms = {
        "least steps possible",
        "least number of steps",
        "minimum number of steps",
        "minimum amount of steps",
        "fewest number of steps",
    }
    if any(phrase in cleaned for phrase in fewest_step_synonyms):
        return "fewest_steps"
    return _module.detect_intent(text)
validate_parameters = _module.validate_parameters
generate_goal = _module.generate_goal
extract_numbers = _module.extract_numbers


def _validate(intent, command):
    """Apply teammate validation plus the no-parameter fewest-steps rule."""
    if intent == "fewest_steps" and extract_numbers(command):
        return False, None, "The fewest-steps mission does not accept a numeric target."
    return validate_parameters(intent, command)


def process_command(command):
    """Return a complete structured goal, or ``None`` when clarification is needed."""
    intent = detect_intent(command)
    if intent in {"unknown", "ambiguous"}:
        return None
    valid, value, _ = _validate(intent, command)
    return generate_goal(intent, value) if valid else None


def step_dialogue(state, command):
    """Advance a non-blocking chatbot dialogue.

    The returned state contains ``goal``, ``pending_intent``, and ``message``.
    """
    state = dict(state or {})
    state.setdefault("goal", None)
    state.setdefault("pending_intent", None)
    command = (command or "").strip()
    if not command:
        state["message"] = "Please enter a mission."
        return state
    if normalize(command) in {"quit", "bye"}:
        return {"goal": None, "pending_intent": None, "message": "Goodbye!"}

    intent = state["pending_intent"] or detect_intent(command)
    if intent == "unknown":
        state["message"] = "I could not recognize your mission. Please try again."
        return state
    if intent == "ambiguous":
        state["message"] = "Please select only one mission."
        return state
    valid, value, message = _validate(intent, command)
    if not valid:
        state.update(pending_intent=intent, message=message)
        return state
    state.update(goal=generate_goal(intent, value), pending_intent=None,
                 message=f"Mission accepted: {KB[intent]['name']}.")
    return state


def chatbot():
    """Interactive CLI version using the same deterministic rules."""
    print("Bot: Welcome to Digit Quest! What mission would you like to complete?")
    state = {}
    while True:
        state = step_dialogue(state, input("User: "))
        print("Bot:", state["message"])
        if state["goal"] is not None or state["message"] == "Goodbye!":
            return state["goal"]
