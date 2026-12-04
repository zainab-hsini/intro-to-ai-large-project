"""
evaluate.py - EVALUATION ONLY.
Reads hidden information (prohibited cells, true labels) to measure how good a run was.
The robot must never import or use this file.
"""
from collections import deque

from board import START, EXIT, MAX_MOVES, neighbors, has_alarm


def certifiable_region(prohibited):
    """Cells a robot that only steps on certified-safe cells can ever reach: the alarm-free
    cells connected to START, plus their neighbours (those are certified safe too).
    Cells outside this region can only be reached by guessing."""
    comp, queue = {START}, deque([START])
    while queue:
        cur = queue.popleft()
        for nb in neighbors(cur):
            if nb not in comp and nb not in prohibited and not has_alarm(nb, prohibited):
                comp.add(nb)
                queue.append(nb)
    region = set(comp)
    for c in comp:
        region.update(neighbors(c))
    return region


def optimal_steps(prohibited, region=None):
    """Fewest moves from START to EXIT if the whole board were known (alarm cells are allowed,
    they are safe to step on). With `region`, only cells inside it may be used."""
    dist = {START: 0}
    queue = deque([START])
    while queue:
        cur = queue.popleft()
        if cur == EXIT:
            return dist[cur]
        for nb in neighbors(cur):
            if nb not in dist and nb not in prohibited and (region is None or nb in region):
                dist[nb] = dist[cur] + 1
                queue.append(nb)
    return None


def best_copies(prohibited, images, digit, region=None):
    """With the whole board and the true labels known: the most copies of `digit` that can be
    collected and still reach the exit within MAX_MOVES, and the fewest moves needed for that.
    BFS over (cell, which copies were collected so far). Returns ((copies, moves), copies_on_board)."""
    cells = [c for c, (_, label) in images.items()
             if label == digit and (region is None or c in region)]
    bit = {c: i for i, c in enumerate(cells)}
    start = (START, 0)
    dist = {start: 0}
    queue = deque([start])
    best = None
    while queue:
        cell, mask = queue.popleft()
        d = dist[(cell, mask)]
        if cell == EXIT:
            copies = bin(mask).count("1")
            if best is None or copies > best[0] or (copies == best[0] and d < best[1]):
                best = (copies, d)
            continue                                  # entering the exit ends the run
        if d == MAX_MOVES:
            continue
        for nb in neighbors(cell):
            if nb in prohibited or (region is not None and nb not in region):
                continue
            m = mask | (1 << bit[nb]) if nb in bit else mask
            if (nb, m) not in dist:
                dist[(nb, m)] = d + 1
                queue.append((nb, m))
    return best, len(cells)


def evaluate_run(sim, final_obs):
    """Compare one finished run with the best possible run on the same board."""
    goal = sim.goal
    if goal["mission"] == "fewest_steps":
        best = optimal_steps(sim._prohibited)
        best_safe = optimal_steps(sim._prohibited, certifiable_region(sim._prohibited))
        return {"status": final_obs["status"], "moves": final_obs["moves_used"],
                "optimal_moves_full_map": best,
                "optimal_moves_safe_region": best_safe,
                "extra_moves": final_obs["moves_used"] - best_safe}
    if goal["mission"] == "most_digit":
        digit = goal["digit"]
        best_full, on_board = best_copies(sim._prohibited, sim._images, digit)
        region = certifiable_region(sim._prohibited)
        best_safe, _ = best_copies(sim._prohibited, sim._images, digit, region)
        got = final_obs["collected"].count(digit)
        return {"status": final_obs["status"], "moves": final_obs["moves_used"],
                "copies": got,
                "copies_on_board": on_board,
                "best_with_full_map": best_full[0] if best_full else 0,
                "best_for_a_safe_robot": best_safe[0] if best_safe else 0}
    return {"status": final_obs["status"], "moves": final_obs["moves_used"]}