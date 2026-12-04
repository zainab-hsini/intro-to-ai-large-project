"""
evaluate_navigation.py - EVALUATION ONLY.

Runs the robot on many boards for each of the three missions and reports how well its NAVIGATION
does, comparing it with benchmarks that need the hidden board (hazards and true labels). Because it
peeks at hidden information, it must never be imported by the robot.

Put it in the project root (next to main.py) and run:   python evaluate_navigation.py

By default it uses a PERFECT classifier (it reads the true label), so every miss is the navigation's
fault and not the classifier's. Set USE_REAL_CLASSIFIER = True to see the whole system instead.
"""
import csv
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from board import (START, EXIT, MAX_MOVES, neighbors, has_alarm,
                   generate_board, assign_images, load_mnist_test)
from simulator import Simulator
from navigation import run_robot

# ----------------------------------------------------------------------------
# Settings (edit these)
# ----------------------------------------------------------------------------
USE_REAL_CLASSIFIER = True          # False: perfect classifier (measures navigation only)
SEEDS = range(100)                   # one board per seed; same seeds = same boards every run
EXACT_TARGETS = [8, 12, 16, 20, 25]  # targets for the exact-total mission
DIGITS = range(10)                   # digits for the most-copies mission
PERFECT_TAU = 0.5                    # threshold used with the perfect classifier (confidence is 1.0)
CSV_FILE = "navigation_results.csv"  # every single run is saved here (for charts in the report)


# ----------------------------------------------------------------------------
# Benchmarks (use hidden information)
# ----------------------------------------------------------------------------
def optimal_steps(prohibited):
    """Fewest moves from START to EXIT if the whole board were known."""
    dist = {START: 0}
    queue = deque([START])
    while queue:
        cur = queue.popleft()
        if cur == EXIT:
            return dist[cur]
        for nb in neighbors(cur):
            if nb not in dist and nb not in prohibited:
                dist[nb] = dist[cur] + 1
                queue.append(nb)
    return None


def certifiable_region(prohibited):
    """Cells a robot that only steps on certified-safe cells could ever reach: the alarm-free cells
    connected to START plus their neighbours. Cells outside it can only be reached by guessing."""
    comp, queue = {START}, deque([START])
    while queue:
        cur = queue.popleft()
        for nb in neighbors(cur):
            if nb not in comp and nb not in prohibited and not has_alarm(nb, prohibited):
                comp.add(nb)
                queue.append(nb)
    region = set(comp)
    for cell in comp:
        region.update(neighbors(cell))
    return region


def best_copies(prohibited, images, digit, region=None):
    """Most copies of `digit` that can be collected while still reaching the exit within MAX_MOVES,
    knowing the true labels. With `region`, only cells inside it may be used."""
    cells = [c for c, (_, label) in images.items()
             if label == digit and (region is None or c in region)]
    bit = {c: i for i, c in enumerate(cells)}
    dist = {(START, 0): 0}
    queue = deque([(START, 0)])
    best = 0
    while queue:
        cell, mask = queue.popleft()
        d = dist[(cell, mask)]
        if cell == EXIT:
            best = max(best, bin(mask).count("1"))
            continue                                  # entering the exit ends the run
        if d == MAX_MOVES:
            continue
        for nb in neighbors(cell):
            if nb in prohibited or (region is not None and nb not in region):
                continue
            new_mask = (mask | (1 << bit[nb])) if nb in bit else mask
            if (nb, new_mask) not in dist:
                dist[(nb, new_mask)] = d + 1
                queue.append((nb, new_mask))
    return best


def subset_sum_possible(labels, target):
    """Is there ANY set of cells whose digits add up to exactly `target`? (ignores movement)"""
    sums = {0}
    for d in labels:
        sums |= {s + d for s in sums if s + d <= target}
    return target in sums


# ----------------------------------------------------------------------------
# Running the robot
# ----------------------------------------------------------------------------
_real = {}


def make_classifier(sim):
    """Returns (classify, tau). classify(image) -> (digit, confidence)."""
    if USE_REAL_CLASSIFIER:
        if "clf" not in _real:
            from digit_classifier.classifier import DigitClassifier
            _real["clf"] = DigitClassifier()
            _real["cache"] = {}                       # same image -> same prediction
        clf, cache = _real["clf"], _real["cache"]

        def classify(image):
            key = np.asarray(image).tobytes()
            if key not in cache:
                digit, confidence, _ = clf.classify_digit(image)
                cache[key] = (digit, confidence)
            return cache[key]
        return classify, clf.threshold

    by_bytes = {np.asarray(img).tobytes(): label for img, label in sim._images.values()}
    return (lambda image: (by_bytes[np.asarray(image).tobytes()], 1.0)), PERFECT_TAU


def play(goal, seed, mnist):
    prohibited = generate_board(seed)
    images = assign_images(prohibited, mnist[0], mnist[1], seed)
    sim = Simulator(prohibited, images, goal)
    classify, tau = make_classifier(sim)
    start = time.perf_counter()
    obs, _ = run_robot(sim, classify, tau)
    return sim, obs, time.perf_counter() - start


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def short(status):
    return status.replace("failure: ", "")


# ----------------------------------------------------------------------------
# Mission 1: fewest steps
# ----------------------------------------------------------------------------
def eval_fewest_steps(mnist, rows, all_status):
    goal = {"mission": "fewest_steps"}
    status, moves, optimal, extra, secs = Counter(), [], [], [], []
    for seed in SEEDS:
        sim, obs, t = play(goal, seed, mnist)
        opt = optimal_steps(sim._prohibited)
        status[obs["status"]] += 1
        all_status[obs["status"]] += 1
        secs.append(t)
        if obs["status"] == "success":
            moves.append(obs["moves_used"])
            optimal.append(opt)
            extra.append(obs["moves_used"] - opt)
        rows.append({"mission": "fewest_steps", "param": "", "seed": seed, "status": obs["status"],
                     "moves": obs["moves_used"], "optimal_moves": opt, "seconds": round(t, 4)})
    n = len(SEEDS)
    print("\n" + "=" * 70)
    print("MISSION 1: FEWEST STEPS")
    print("=" * 70)
    print(f"boards                         : {n}")
    print(f"reached the exit               : {status['success']}/{n} ({100 * status['success'] / n:.0f}%)")
    print(f"other outcomes                 : { {short(k): v for k, v in status.items() if k != 'success'} }")
    print(f"avg moves                      : {mean(moves):.2f}")
    print(f"avg optimal moves (full map)   : {mean(optimal):.2f}")
    print(f"avg extra moves                : {mean(extra):.2f}   (worst case: {max(extra) if extra else '-'})")
    print(f"exactly optimal                : {sum(e == 0 for e in extra)}/{len(extra)}")
    print(f"within 2 extra moves           : {sum(e <= 2 for e in extra)}/{len(extra)}")
    print(f"within 4 extra moves           : {sum(e <= 4 for e in extra)}/{len(extra)}")
    print(f"extra-moves histogram          : {sorted(Counter(extra).items())}")
    print(f"avg time per run               : {1000 * mean(secs):.0f} ms")


# ----------------------------------------------------------------------------
# Mission 2: most copies of a digit
# ----------------------------------------------------------------------------
def eval_most_copies(mnist, rows, all_status):
    per_digit = {}
    for digit in DIGITS:
        goal = {"mission": "most_digit", "digit": digit}
        status, got, safe_best, full_best, moves, secs = Counter(), [], [], [], [], []
        for seed in SEEDS:
            sim, obs, t = play(goal, seed, mnist)
            region = certifiable_region(sim._prohibited)
            b_full = best_copies(sim._prohibited, sim._images, digit)
            b_safe = best_copies(sim._prohibited, sim._images, digit, region)
            copies = obs["collected"].count(digit)
            status[obs["status"]] += 1
            all_status[obs["status"]] += 1
            secs.append(t)
            if obs["status"] == "success":
                got.append(copies)
                safe_best.append(b_safe)
                full_best.append(b_full)
                moves.append(obs["moves_used"])
            rows.append({"mission": "most_digit", "param": digit, "seed": seed, "status": obs["status"],
                         "moves": obs["moves_used"], "copies": copies, "best_safe_robot": b_safe,
                         "best_full_map": b_full, "seconds": round(t, 4)})
        per_digit[digit] = (status, got, safe_best, full_best, moves, secs)

    n = len(SEEDS)
    print("\n" + "=" * 70)
    print("MISSION 2: MOST COPIES OF A DIGIT")
    print("=" * 70)
    print("'safe-robot best' = most copies a robot could get if it only steps on certified cells")
    print("'full-map best'   = most copies possible if it could step anywhere (needs luck)\n")
    print(f"{'digit':>5} | {'success':>9} | {'avg copies':>10} | {'safe-robot best':>15} | {'full-map best':>13} | "
          f"{'matched safe best':>17} | {'avg moves':>9}")
    all_got, all_safe, all_full, ok_total = [], [], [], 0
    for digit, (status, got, safe_best, full_best, moves, secs) in per_digit.items():
        ok_total += status["success"]
        all_got += got
        all_safe += safe_best
        all_full += full_best
        matched = sum(g >= b for g, b in zip(got, safe_best))
        print(f"{digit:>5} | {status['success']:>4}/{n:<4} | {mean(got):>10.2f} | {mean(safe_best):>15.2f} | "
              f"{mean(full_best):>13.2f} | {matched:>11}/{len(got):<5} | {mean(moves):>9.1f}")
    total_runs = n * len(DIGITS)
    print(f"\nreached the exit       : {ok_total}/{total_runs}")
    print(f"avg copies collected   : {mean(all_got):.2f}")
    print(f"avg safe-robot best    : {mean(all_safe):.2f}   -> robot gets {100 * sum(all_got) / max(1, sum(all_safe)):.0f}% of it")
    print(f"avg full-map best      : {mean(all_full):.2f}   -> robot gets {100 * sum(all_got) / max(1, sum(all_full)):.0f}% of it")
    print(f"matched the safe-robot best in {sum(g >= b for g, b in zip(all_got, all_safe))}/{len(all_got)} runs")


# ----------------------------------------------------------------------------
# Mission 3: exact total
# ----------------------------------------------------------------------------
def eval_exact_total(mnist, rows, all_status):
    n = len(SEEDS)
    print("\n" + "=" * 70)
    print("MISSION 3: EXACT TOTAL")
    print("=" * 70)
    print("'solvable' = some set of the board's digits adds up to the target (movement ignored),")
    print("so the target is at least possible. Unsolvable boards cannot be won by anyone.\n")
    print(f"{'target':>6} | {'success':>9} | {'solvable':>8} | {'success on solvable':>19} | {'early stop':>10} | "
          f"{'other fail':>10} | {'avg moves':>9}")
    for target in EXACT_TARGETS:
        goal = {"mission": "exact_total", "target": target}
        status, moves, solvable_n, ok_solvable = Counter(), [], 0, 0
        for seed in SEEDS:
            sim, obs, t = play(goal, seed, mnist)
            solvable = subset_sum_possible([label for _, label in sim._images.values()], target)
            ok = obs["status"] == "success"
            status[obs["status"]] += 1
            all_status[obs["status"]] += 1
            solvable_n += solvable
            ok_solvable += ok and solvable
            if ok:
                moves.append(obs["moves_used"])
            rows.append({"mission": "exact_total", "param": target, "seed": seed, "status": obs["status"],
                         "moves": obs["moves_used"], "score": obs["score"], "solvable": int(solvable),
                         "seconds": round(t, 4)})
        early = status["failure: early stop"]
        other = n - status["success"] - early
        print(f"{target:>6} | {status['success']:>4}/{n:<4} | {solvable_n:>8} | "
              f"{ok_solvable:>10}/{solvable_n:<8} | {early:>10} | {other:>10} | {mean(moves):>9.1f}")


# ----------------------------------------------------------------------------
def main():
    mnist = load_mnist_test()
    rows, all_status = [], Counter()
    print("classifier :", "REAL (whole system)" if USE_REAL_CLASSIFIER else "PERFECT (navigation only)")
    print("boards     :", len(SEEDS), "per setting (seeds", SEEDS[0], "to", SEEDS[-1], ")")

    eval_fewest_steps(mnist, rows, all_status)
    eval_most_copies(mnist, rows, all_status)
    eval_exact_total(mnist, rows, all_status)

    print("\n" + "=" * 70)
    print("SAFETY CHECK (all runs of all missions)")
    print("=" * 70)
    print("runs                       :", sum(all_status.values()))
    print("entered a prohibited cell  :", all_status["failure: prohibited cell"], "(must be 0)")
    print("wrong digit declared       :", all_status["failure: wrong digit"],
          "(must be 0 with the perfect classifier)")
    print("timeouts                   :", all_status["failure: timeout"])
    print("all outcomes               :", dict(all_status))

    fields = sorted({k for r in rows for k in r})
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nEvery run was saved to {CSV_FILE}")


if __name__ == "__main__":
    main()