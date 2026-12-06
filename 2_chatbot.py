"""Rule-based mission chatbot for Digit Quest.

The exploratory examples and evaluation cells live in ``2_chatbot.ipynb``.
This module contains only the rules used by the application.
"""

import re


KB = {
    "exact_total": {"name": "Exact Total", "example": "Reach the exit with exactly 12 points.", "parameter": "target", "success": "Reach the exit with the requested sum.", "failure": "Exceeding the requested sum.", "scoring": "Fewer moves is better."},
    "fewest_steps": {"name": "Fewest Steps", "example": "Get to the exit in as few steps as possible.", "parameter": None, "success": "Reach the exit safely.", "collection": "No collection is needed.", "scoring": "Fewer moves is better."},
    "most_copies": {"name": "Most Copies of a Digit", "example": "Collect as many ones as possible.", "parameter": "digit", "success": "Reach the exit safely.", "scoring": "More copies is better, with fewer moves breaking ties."},
}

patterns = {
    "exact_total": ["exactly", "exact total", "exact sum", "total of", "sum of", "target sum", "points", "add up to", "score of", "combined value of", "digits totaling"],
    "fewest_steps": ["fewest steps", "as few steps as possible", "minimum steps", "shortest path", "fewest moves", "minimum moves", "as few moves as possible", "quickest route", "minimize the number of moves", "least number of steps", "shortest route", "fastest way out", "least steps"],
    "most_copies": ["as many", "most copies", "maximum copies", "collect as many", "maximize copies", "most occurrences", "pick up every", "maximize the number of", "maximum number of"],
}

number_words = {
    "zero": 0, "zeros": 0, "one": 1, "ones": 1, "two": 2, "twos": 2,
    "three": 3, "threes": 3, "four": 4, "fours": 4, "five": 5, "fives": 5,
    "six": 6, "sixes": 6, "seven": 7, "sevens": 7, "eight": 8, "eights": 8,
    "nine": 9, "nines": 9, "ten": 10, "eleven": 11, "twelve": 12,
}


def normalize(text):
    """Normalize user text while retaining signed and decimal numbers."""
    text = text.lower()
    text = re.sub(r"\b\d{1,3}(?:,\d{3})+\b", lambda match: match.group().replace(",", ""), text)
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)
    text = re.sub(r"[^\w\s.+-]", " ", text)
    text = re.sub(r"\.(?!\d)", " ", text)
    return " ".join(text.split())


def calculate_scores(text):
    """Score each mission's matching words and complete phrases."""
    text = normalize(text)
    words = text.split()
    scores = {}
    for intent, intent_patterns in patterns.items():
        score = 0
        for pattern in intent_patterns:
            score += 0.5 * sum(word in words for word in pattern.split())
            if f" {pattern} " in f" {text} ":
                score += 2
        scores[intent] = score
    return scores


def detect_intent(text):
    """Return one mission intent, ``unknown``, or ``ambiguous``."""
    text = normalize(text)
    scores = calculate_scores(text)
    matched_intents = [
        intent for intent, intent_patterns in patterns.items()
        if any(f" {pattern} " in f" {text} " for pattern in intent_patterns)
    ]
    if not matched_intents:
        return "unknown"
    if len(matched_intents) > 1:
        return "ambiguous"

    highest_score = max(scores.values())
    best_intents = [intent for intent, score in scores.items() if score == highest_score]
    if len(best_intents) != 1:
        return "ambiguous"
    return best_intents[0] if best_intents[0] in matched_intents else "ambiguous"


def extract_numbers(text):
    """Extract numeric literals and supported number words from a command."""
    matches = re.findall(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)|[a-z]+", normalize(text))
    numbers = []
    for token in matches:
        if token in number_words:
            numbers.append(number_words[token])
        elif re.fullmatch(r"[+-]?\d+", token):
            numbers.append(int(token))
        elif re.fullmatch(r"[+-]?(?:\d+\.\d+|\.\d+)", token):
            numbers.append(float(token))
    return numbers


def validate_parameters(intent, text):
    """Validate the parameter required by a recognized mission."""
    if intent == "fewest_steps":
        return True, None, None

    numbers = extract_numbers(text)
    if not numbers:
        if intent == "exact_total":
            return False, None, "What exact total should I reach?"
        if intent == "most_copies":
            return False, None, "Which digit should I collect?"
    if len(numbers) > 1:
        return False, None, "Please provide only one value."

    value = numbers[0]
    if intent == "exact_total":
        if type(value) is not int or value < 0:
            return False, None, "Please enter a nonnegative integer."
        return True, value, None
    if intent == "most_copies":
        if type(value) is not int or not 0 <= value <= 9:
            return False, None, "Please enter a digit from 0 to 9."
        return True, value, None
    return False, None, "Invalid mission."


def generate_goal(intent, value=None):
    """Create the structured goal consumed by the integration layer."""
    if intent == "exact_total" and type(value) is int and value >= 0:
        return {"intent": intent, "target": value}
    if intent == "fewest_steps" and value is None:
        return {"intent": intent}
    if intent == "most_copies" and type(value) is int and 0 <= value <= 9:
        return {"intent": intent, "digit": value}
    return None


def process_command(command):
    """Return a complete goal or ``None`` when the command needs clarification."""
    intent = detect_intent(command)
    if intent in {"unknown", "ambiguous"}:
        return None
    valid, value, _ = validate_parameters(intent, command)
    return generate_goal(intent, value) if valid else None


def chatbot():
    """Run the terminal conversation and return a valid goal or ``None``."""
    print("Bot: Welcome to Digit Quest! What mission would you like to complete?")
    while True:
        command = input("User: ")
        if normalize(command) in {"quit", "bye"}:
            print("Bot: Goodbye!")
            return None

        intent = detect_intent(command)
        if intent == "unknown":
            print("Bot: I could not recognize your mission. Please try another command.")
            continue
        if intent == "ambiguous":
            print("Bot: Please select only one mission.")
            continue

        valid, value, message = validate_parameters(intent, command)
        while not valid:
            print("Bot:", message)
            answer = input("User: ")
            if normalize(answer) in {"quit", "bye"}:
                print("Bot: Goodbye!")
                return None
            valid, value, message = validate_parameters(intent, answer)

        goal = generate_goal(intent, value)
        print(f"Bot: Mission accepted: {KB[intent]['name']}.")
        return goal


if __name__ == "__main__":
    chatbot()
