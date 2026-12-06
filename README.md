# Digit Quest: Autonomous AI Robot

## Problem and goal

Digit Quest is a partially observable grid-world project. A robot begins in the top-left corner of a 6 × 6 board and must reach the exit in the bottom-right corner within 40 moves. Three hidden prohibited cells cannot be entered. The robot receives an alarm when it is adjacent to a prohibited cell, but it never receives the hidden board layout directly.

Before the run begins, a rule-based chatbot interprets a natural-language mission. As the robot moves, it updates the set of hazard layouts consistent with its observations, certifies cells that are safe in every remaining layout, uses BFS to plan safe movement, and uses a saved CNN to classify MNIST digit images on grid cells.

The project supports three missions:

- **Exact total:** collect digits whose sum equals a requested nonnegative integer, then reach the exit.
- **Fewest steps:** reach the exit safely with no digit-collection requirement.
- **Most copies:** collect as many copies as possible of a requested digit, then reach the exit.

## Main system flow

```text
Natural-language mission
        ↓
2_chatbot.py rules + src/chatbot.py Streamlit/CLI adapter
        ↓ structured goal: intent, target or digit
src/app.py or main.py translates the goal for the simulator
        ↓
src/board.py creates a valid board and assigns MNIST images
        ↓
src/simulator.py enforces movement, alarms, collection, and success/failure rules
        ↓
src/navigation.py certifies safe cells, replans, and chooses the next move
        ↓
digit_classifier/classifier.py predicts digits and confidence
        ↓
Robot reaches the exit, or safely records a failure/early stop
```

## Files used by the main autonomous Streamlit demo

| File | Role |
| --- | --- |
| `src/app.py` | Main Streamlit interface. Collects the mission, creates the run, displays the robot's knowledge map, classifier decisions, adaptation log, and autonomous controls. |
| `src/chatbot.py` | Import-safe chatbot adapter. Supports Streamlit's one-message-at-a-time dialogue and the command-line chatbot. |
| `2_chatbot.py` | Production rule-based chatbot rules: mission patterns, number extraction, validation, and structured goal creation. |
| `src/board.py` | Defines board constants, generates valid hidden-hazard layouts, computes alarms, loads MNIST test data, and assigns images to valid cells. |
| `src/simulator.py` | Game referee. Stores hidden hazards and labels, exposes only allowed observations, and applies all mission, movement, and collection rules. |
| `src/navigation.py` | Autonomous robot policy. Uses CSP-style hazard-layout elimination, certified-safe cells, BFS, and digit-aware planning. Records visible adaptation and decision history. |
| `digit_classifier/classifier.py` | Loads the saved Keras digit classifier and confidence threshold; returns a predicted digit and confidence. |
| `data/mnist.npz` | Local MNIST test images and labels used to populate the board. |
| `digit_classifier/digit_classifier.keras` | Saved trained CNN model. |
| `digit_classifier/classifier_config.json` | Classifier confidence threshold configuration. |

## Setup

Run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy tensorflow streamlit pandas
```

On Windows PowerShell, activate the virtual environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The dataset and trained model are already included; normal use does not download or train a model.

## Run the autonomous Streamlit robot

From the repository root, run:

```bash
python -m streamlit run src/app.py --server.port 8504
```

Open the URL printed in the terminal, normally:

```text
http://localhost:8504
```

In the **Chatbot mission** field, try one of these commands:

```text
Reach the exit with exactly 8 points
Get to the exit in the least steps possible
Collect as many ones as possible
```

Click **Start autonomous robot**, then click **Auto-Run**. The robot moves, classifies digit images, collects or skips them according to the selected mission, and stops at success or failure. No manual movement or collection is required.

For a missing mission parameter, the chatbot asks a follow-up. For example:

```text
Collect as many as you can
```

Then reply:

```text
3
```

Useful Streamlit controls:

- **Step Once:** executes one autonomous decision cycle for inspection.
- **Pause:** pauses Auto-Run.
- **Generate New Board:** creates another reproducible board using the selected seed.
- **Retry Same Board (Keep Robot Memory):** restarts the game while retaining the robot's inferred safe map and candidate layouts.
- **Reveal Hidden Ground Truth:** becomes available only once the run finishes.

## Run the command-line version

The command-line route uses the same chatbot, board, simulator, classifier, and robot policy as Streamlit:

```bash
python main.py
```

Type a mission when prompted. The terminal prints the initial environment, final result, robot reasoning log, and post-run evaluation.

## Run the visual evaluation experiments

The evaluation dashboard runs the existing production robot on all three missions with the same selected board seed and 40-move budget. It shows mission results, moves, digit collection, certified-safe cells, remaining candidate hazard layouts, and decision revisions.

```bash
python -m streamlit run src/evaluation_app.py --server.port 8505
```

Open:

```text
http://localhost:8505
```

Use **Run all three experiments** after choosing a board seed.

## Run the larger navigation benchmark

`evaluation_navigation.py` is a terminal benchmark, not the main demo. It runs many reproducible boards for all three missions and writes one row per run to `navigation_results.csv`.

```bash
python evaluation_navigation.py
```

By default it uses the real classifier and 100 seeds, so it can take time. For a faster navigation-only check, edit the settings at the top of the file:

```python
USE_REAL_CLASSIFIER = False
SEEDS = range(10)
```

Set `USE_REAL_CLASSIFIER` back to `True` for whole-system results.

## Supporting and non-main-path files

These files are useful but are **not imported by the main Streamlit robot path**. Keep or remove them only according to your report, testing, and submission needs.

| File | Current purpose | Needed for normal Streamlit run? |
| --- | --- | --- |
| `main.py` | Optional command-line entry point for the full robot pipeline. | No |
| `src/evaluation_app.py` | Optional Streamlit page for the three-mission evaluation and visible adaptation evidence. | No |
| `evaluation_navigation.py` | Optional multi-seed terminal benchmark; produces `navigation_results.csv`. | No |
| `src/evaluation.py` | Post-run benchmark helpers used by `main.py`; it reads hidden truth only after a run. | No, unless using `main.py` |
| `src/demo_board.py` | Standalone board/simulator demonstration and assertions for development. | No |
| `2_chatbot.ipynb` | Original exploratory chatbot notebook with learning material and intermediate demonstrations. | No |
| `digit_classifier/digit_classification.ipynb` | Classifier-development/training notebook. The normal app loads the already saved model instead. | No |
| `CONNECTION_GUIDE.md` | Earlier integration notes. Useful documentation only. | No |

Do not remove the model files, MNIST data, or the production modules listed in **Files used by the main autonomous Streamlit demo** unless you also update the imports and runtime design.

## Notes on safety and limitations

The robot does not use hidden prohibited-cell positions or true digit labels while making decisions. It only uses its position, alarm readings, visible digit images, classifier predictions, and the set of hazard layouts still consistent with those observations.

The policy is deliberately safety-first: it may record an early-stop failure for an exact-total mission if it cannot certify a safe route to enough confident digits that sum to the requested target. This prevents it from guessing into potentially prohibited cells.
