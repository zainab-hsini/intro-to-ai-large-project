# Digit Quest

**Course:** Introduction to Artificial Intelligence (IDSC-GH 5040), NYU Abu Dhabi
**Team project:** an autonomous robot that interprets a natural-language mission, explores a partially observable grid safely, classifies MNIST digits, and reaches the exit within a 40-move budget.

## What the project demonstrates

- A deterministic, rule-based chatbot that validates missions and asks for missing parameters.
- A CSP-generated 6 × 6 board with three hidden prohibited cells and orthogonal alarm sensors.
- A TensorFlow/Keras MNIST classifier with a confidence threshold.
- CSP-layout elimination and BFS navigation through `Robot` in `src/navigation.py`.
- Three missions: exact total, fewest steps, and most copies of a requested digit.
- An autonomous Streamlit demonstration with a robot-knowledge map and no active-run ground-truth leakage.

## Project structure

```text
main.py                    # Autonomous command-line entry point
2_chatbot.py               # Original rule-based chatbot rules
src/chatbot.py             # Import-safe chatbot adapter used by main.py and Streamlit
src/app.py                 # Autonomous Streamlit interface
src/board.py               # CSP generation, alarms, and MNIST assignment
src/simulator.py           # Partially observable game referee
src/navigation.py          # CSP inference, BFS, and mission policy
src/evaluation.py          # Post-run evaluation helpers
digit_classifier/          # Saved Keras model, threshold config, classifier wrapper
data/mnist.npz             # MNIST test data used by the simulator
```

## Setup

Use Python 3.11+ if possible, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows PowerShell
python -m pip install --upgrade pip
python -m pip install numpy tensorflow streamlit matplotlib
```

The repository includes the MNIST test file and trained model, so no training or external dataset download is required for a normal demo.

## Run the command-line demo

From the repository root:

```bash
python main.py
```

Enter a mission in natural language. For example:

```text
Reach the exit with exactly three points
Get to the exit in the least steps possible
Collect as many ones as possible
```

The CLI connects the chatbot to the board generator, simulator, classifier, navigation robot, and evaluator. It prints the final result and the robot’s reasoning log.

## Run the Streamlit demo

From the repository root:

```bash
streamlit run src/app.py --server.port 8504
```

Then open [http://localhost:8504](http://localhost:8504).

Type a mission in the chatbot input—there is no manual movement or collection control. If information is missing, the chatbot keeps the mission intent and asks for a follow-up. For example, enter `Collect as many as you can`, then answer `three` when asked which digit to collect.

The interface provides:

- **Auto-Run** and **Step Once** execution controls.
- **Retry Same Board** while retaining the robot’s inferred safe map.
- **Generate New Board** with a selected seed.
- A robot-knowledge map, live classifier decision panel, and visible adaptation log.
- A post-run-only ground-truth reveal and a non-leaking sample of candidate CSP layouts.

### Open Streamlit on a phone

Keep Streamlit running, connect the phone and computer to the same Wi-Fi network, and open:

```text
http://<your-computer-LAN-IP>:8504
```

Streamlit prints the Network URL when it starts. If it does not load, temporarily disable VPNs and allow incoming connections for Python/Streamlit in the computer firewall.

## Integration contract

`main.py` and `src/app.py` use the same flow:

```text
Chatbot structured goal
  → adapt goal names (most_copies → most_digit)
  → CSP board + MNIST image assignment
  → Simulator
  → Robot.choose_move / Robot.observe
  → CNN classify → collect or skip
  → final evaluation/log
```

The simulator exposes only position, alarm, image, score, move count, collected values, and status to the robot. Hidden prohibited cells and true labels are used only by the simulator referee and the post-run evaluation/reveal views.
