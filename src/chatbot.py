"""Import-safe interface for the team's rule-based chatbot.

``2_chatbot.py`` is a notebook export with a top-level terminal conversation.
This adapter reuses its definitions without starting that conversation, and
adds a one-turn helper for Streamlit.
"""

import ast
import types
from pathlib import Path

# This function returns a module containing the chatbot rules and definitions
def _rules():
    source = Path(__file__).resolve().parents[1] / "2_chatbot.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    definitions = []
    # Keep only the rules needed by the application.  The source is a notebook
    # export, so its top-level test cells must not run when this adapter loads.
    for node in tree.body:
        # The extended-evaluation data begins here.  It belongs to the
        # notebook report rather than the runtime rule set.
        if (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name)
                        and target.id == "complete_tests"
                        for target in node.targets)):
            break
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "chatbot"):
            break
        if isinstance(node, (
            ast.Import,
            ast.ImportFrom,
            ast.Assign,
            ast.AnnAssign,
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.ClassDef,
        )):
            definitions.append(node)
    tree.body = definitions
    module = types.ModuleType("chatbot_rules") # Create a new module to hold the chatbot rules
    exec(compile(tree, str(source), "exec"), module.__dict__) 
    return module

# Load the chatbot rules and definitions into a module for use in this file.
_module = _rules()
KB = _module.KB
normalize = _module.normalize # This function normalizes text input for consistent processing.

# This function detects the intent of a given text input, using the chatbot rules and definitions.
def detect_intent(text):
    # Recognize the documented patterns plus clear deterministic synonyms.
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
    # Apply teammate validation plus the no-parameter fewest-steps rule.
    if intent == "fewest_steps" and extract_numbers(command):
        return False, None, "The fewest-steps mission does not accept a numeric target."
    return validate_parameters(intent, command)

# Process a user command and return the corresponding structured goal.
def process_command(command):
    # Return a complete structured goal, or ``None`` when clarification is needed.
    intent = detect_intent(command)
    if intent in {"unknown", "ambiguous"}:
        return None
    valid, value, _ = _validate(intent, command)
    return generate_goal(intent, value) if valid else None


def step_dialogue(state, command):
    # Advance a non-blocking chatbot dialogue.
    # The returned state contains ``goal``, ``pending_intent``, and ``message``.
    state = dict(state or {})
    state.setdefault("goal", None)
    state.setdefault("pending_intent", None)
    command = (command or "").strip()
    # If the user has not entered a command, prompt for one.  
    # If the user wants to quit, return a goodbye message.  Otherwise, 
    # detect the intent of the command and validate it.  
    # If the intent is unknown or ambiguous, ask for clarification.  
    # If the command is valid, generate a structured goal and update the 
    # state accordingly.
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
    # Interactive CLI version using the same deterministic rules.
    print("Bot: Welcome to Digit Quest! What mission would you like to complete?")
    state = {}
    while True:
        state = step_dialogue(state, input("User: "))
        print("Bot:", state["message"])
        if state["goal"] is not None or state["message"] == "Goodbye!":
            return state["goal"]
