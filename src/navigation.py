import numpy as np
from collections import deque
from functools import lru_cache
from itertools import combinations, permutations

from board import SIZE, START, EXIT, MAX_MOVES, MOVES, neighbors, safe_path_exists

MAX_PLAN_CELLS = 6   # a plan for exact total collects at most this many digits
MAX_SUBSETS = 3000   # cap on how many candidate plans we look at per decision
LOOKAHEAD_DEPTH = 2  # how many exploration steps ahead the robot thinks when searching for the exit
BIG = 99             # cost of a situation where no safe cell is left to explore

# INFERENCE HELPERS (BIT STORAGE FOR QUICKER RESULTS)
ALL_CELLS = [(r, c) for r in range(SIZE) for c in range(SIZE)] # list from (0,0) to (5,5)
PROTECTED = {START, EXIT} | set(neighbors(START)) | set(neighbors(EXIT)) # what cannot be a hazard
BIT = {c: 1 << i for i, c in enumerate(ALL_CELLS)} # gives each cell a bit value for easier management 
NEIGHBOR_BITS = {c: sum(BIT[n] for n in neighbors(c)) for c in ALL_CELLS} # each cell and its neighbors in bits 

# every hazard layout the board generator could have produced
@lru_cache(maxsize=1)
def all_valid_layouts():
    layouts = []
    for combo in combinations(ALL_CELLS, 3): # try every placement of 3 prohibited cells 
        layout = frozenset(combo)
        if not (layout & PROTECTED) and safe_path_exists(layout): # check if pc are not in S,E and that a safe exists 
            layouts.append(sum(BIT[c] for c in combo))
    return np.array(layouts, dtype=np.int64)

# layouts that are still possible after visiting cell and seeing (or not) an alarm there
def keep_layouts(layouts, cell, alarm):
    not_hazard = (layouts & BIT[cell]) == 0 # current cell is not a hazard 
    same_alarm = ((layouts & NEIGHBOR_BITS[cell]) != 0) == alarm # current cell has (or doesn't have) an alarm 
    return layouts[not_hazard & same_alarm] # keep layouts with the same state 

# cells that are safe in EVERY layout that is still possible
def safe_in_all(layouts):
    if len(layouts) == 0:
        return set()
    possible = int(np.bitwise_or.reduce(layouts)) # cells that are a hazard in at least one layout
    return {c for c in ALL_CELLS if not possible & BIT[c]}

# estimates how many moves the robot will still need to reach the exit
def expected_cost(pos, layouts, visited, depth):
    safe = safe_in_all(layouts)
    dist, _ = bfs(pos, safe) # distance to each safe cell using BFS
    if EXIT in dist: # a safe route to the exit is known, just walk it
        return dist[EXIT]
    if depth == 0: # no need to plan anymore, just use manhattan distance 
        return manhattan(pos, EXIT)
    best = BIG 
    for cell in sorted(safe): # consider each cell in the safe cells 
        if cell in visited or cell == EXIT or cell not in dist: # only reachable unexplored cells 
            continue
        best = min(best, dist[cell] + expected_after(cell, layouts, visited, depth - 1))
    return best

# expected cost from cell chosen to exit (weighted by alarm possibilities)
def expected_after(cell, layouts, visited, depth):
    total = 0.0
    for alarm in (True, False):
        remaining = keep_layouts(layouts, cell, alarm)
        if len(remaining): # weight the cost based on possibility of alarm 
            total += len(remaining) / len(layouts) * expected_cost(cell, remaining, visited | {cell}, depth)
    return total

# HELPERS 
# manhattan distance 
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# converts two adjacent cells into the 'N'/'S'/'E'/'W' letter the simulator expects
def direction_between(a, b):
    for name, (dr, dc) in MOVES.items():
        if (a[0] + dr, a[1] + dc) == b:
            return name
    raise ValueError(f"{a} and {b} are not adjacent")

# BFS ALGORITHM 
def bfs(start, safe):
    dist, prev = {start: 0}, {start: None}
    queue = deque([start]) # cells whose neighbors haven't been explored yet
    while queue:
        cur = queue.popleft()
        if cur == EXIT: # exit can be reached but is never expanded
            continue
        for nb in neighbors(cur): 
            if nb in safe and nb not in dist: 
                dist[nb] = dist[cur] + 1
                prev[nb] = cur
                queue.append(nb)
    # distance to each safe cell + cell that was expanded to find each cell 
    return dist, prev

# rebuilds the route by starting at the goal returned by the BFS 
def path_to(prev, goal):
    path = [goal]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return path[::-1]

# ROBOT CLASS 
class Robot:
    def __init__(self, goal, tau):
        self.kind = goal["mission"]
        self.param = goal.get("target", goal.get("digit"))
        self.tau = tau
        self.layouts = all_valid_layouts() 
        self.safe = safe_in_all(self.layouts) # cells that are safe in every possible layout
        self.visited = set()
        self.alarm = {}          
        self.seen = {}          
        self.collected = set()
        self.total = 0
        self.moves_used = 0      
        self.last_path = None
        self.last_goal = None   
        self.last_plan = None    
        self.exit_route_known = False 
        self.log = []            
        self.observation_history = []
        self.decision_history = []
        self._latest_newly_certified = []

    # observation + collection 
    # call on every arrival, returns True if the robot wants to declare prediction
    def observe(self, cell, alarm, prediction, confidence):
        self.visited.add(cell) # add the cell to the visited set
        self.alarm[cell] = alarm # did we trigger an alarm? 
        if not alarm: # no alarm: the neighbors are safe, add them 
            self.safe.update(neighbors(cell))
        # keep only the layouts that match this observation, then certify what is safe in all of them
        remaining = keep_layouts(self.layouts, cell, alarm)
        if len(remaining): # if nothing matches, something is off, fall back on the rule above only
            self.layouts = remaining
        before = set(self.safe)
        self.safe |= safe_in_all(self.layouts) # update the safe cells with the new layouts 
        new = sorted(self.safe - before) # newly certified cells 
        self._latest_newly_certified = new
        status = "ALARM" if alarm else "no alarm"
        self.log.append(f"{cell}: {status}, certified {new}" if new else f"{cell}: {status}, nothing new")
        self.observation_history.append({
            "cell": cell,
            "alarm": alarm,
            "newly_certified": new,
            "safe_cells": len(self.safe),
            "candidate_layouts": len(self.layouts),
        })

        if prediction is None: # start cell has no digit so don't declare the digit            
            return False
        
        self.seen[cell] = (prediction, confidence) # add the prediction to the digits we've seen 
        if cell in self.collected: # revisiting a cell we already collected, nothing to do
            self.log.append(f"{cell}: already collected")
            return False
        if self._wants(cell, prediction, confidence): # if the digit is what we want 
            self.collected.add(cell) # collect it
            self.total += prediction # increment the count 
            self.log.append(f"{cell}: collect {prediction} (conf {confidence:.5f}), total {self.total}") # for debugging 
            return True
        self.log.append(f"{cell}: skip {prediction} (conf {confidence:.5f})") # we're not confident enough
        return False

    # should the robot declare this digit and collect it ? 
    def _wants(self, cell, prediction, confidence):
        # if we're not confident, no need to risk it 
        if confidence < self.tau: 
            return False                     
        if self.kind == "most_digit": # the digit matches what we're supposed to collect
            return prediction == self.param
        if self.kind == "exact_total": 
            remaining = self.param - self.total # points we still need
            if prediction == 0 or prediction > remaining: # don't collect if it would overshoot or if it's 0 (doesn't add anything)
                return False
            plan = self._best_plan(cell, self.moves_used)
            return plan is not None and cell in plan # only collect digits that belong to a plan 
        return False

    # for the mission exact total 
    def _best_plan(self, position, moves_used):
        remaining = self.param - self.total
        if remaining <= 0:
            return None
        
        # seen, confident, not collected yet, and not bigger than what we still need
        cands = [(c, d) for c, (d, conf) in self.seen.items()
                 if c not in self.collected and conf >= self.tau and 0 < d <= remaining]
        if not cands:
            return None

        # distances between the robot and every candidate (through safe cells only)
        dmap = {n: bfs(n, self.safe)[0] for n in {position, *[c for c, _ in cands]}}
        cands.sort(key=lambda cd: (dmap[position].get(cd[0], 99), cd[0])) # nearest first
        # biggest sum still reachable after collecting each candidate (starting by nearest)
        suffix = [0] * (len(cands) + 1)
        for i in range(len(cands) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + cands[i][1]

        # steps to visit the cells in this order, then walk to the exit
        def route_cost(order):
            cost, cur = 0, position
            for s in order:
                cost += dmap[cur].get(s, 99)
                cur = s
            return cost + dmap[cur].get(EXIT, manhattan(cur, EXIT))

        # cheapest visiting order for these cells
        def best_tour(stops):
            if len(stops) <= 4: # small plans: try every order
                return min((route_cost(p), p) for p in permutations(stops))
            order, cur, left = [], position, list(stops) # bigger plans: always go to the nearest one next
            while left:
                nxt = min(left, key=lambda s: (dmap[cur].get(s, 99), s))
                order.append(nxt)
                left.remove(nxt)
                cur = nxt
            return route_cost(order), tuple(order)

        best = [None, None] # [cost, order] of the cheapest plan found so far
        count = [0]

        # try every combination of candidates whose digits add up to exactly "remaining"
        def search(i, chosen, total):
            if count[0] >= MAX_SUBSETS:
                return
            if total == remaining: # this combination adds up to exactly what we need
                count[0] += 1
                cost, order = best_tour(chosen)
                # can we still afford it? moves already spent + visiting the cells + walking to the exit
                if moves_used + cost <= MAX_MOVES and (best[0] is None or (cost, order) < (best[0], best[1])):
                    best[0], best[1] = cost, order
                return
            if i == len(cands) or len(chosen) >= MAX_PLAN_CELLS or total + suffix[i] < remaining:
                return
            cell, digit = cands[i]
            if total + digit <= remaining: # take this candidate
                search(i + 1, chosen + [cell], total + digit)
            search(i + 1, chosen, total) # or leave it

        search(0, [], 0)
        return list(best[1]) if best[1] is not None else None

    # for debugging: write the plan in the log (only when it is a new plan)
    def _log_plan(self, position, plan):
        if self.last_plan and tuple(plan) == self.last_plan[-len(plan):]: # same plan, just shorter because we collected one
            return
        stops = ", ".join(f"{c}={self.seen[c][0]}" for c in plan)
        self.log.append(f"PLAN at {position}: collect {stops} then exit (need {self.param - self.total} more points)")
        self.last_plan = tuple(plan)

    # returns the next adjacent cell the robot should walk to, or None to signal an early stop 
    def choose_move(self, position, moves_used):
        self.moves_used = moves_used
        if moves_used >= MAX_MOVES: # exceeded maximum, we can't move anymore 
            return None
        
        dist, prev = bfs(position, self.safe)
        # first time a safe route to the exit exists, write it in the log 
        if not self.exit_route_known and EXIT in dist:
            self.exit_route_known = True
            self.log.append(f"EXIT ROUTE FOUND at {position}: safe path of {dist[EXIT]} steps exists")
        goal = self._pick_goal(position, moves_used, dist)

        self.decision_history.append({
            "move": moves_used,
            "position": position,
            "previous_goal": self.last_goal,
            "chosen_goal": goal,
            "goal_changed": self.last_goal is not None and goal != self.last_goal,
            "newly_certified": list(self._latest_newly_certified),
            "safe_cells": len(self.safe),
            "candidate_layouts": len(self.layouts),
        })

        # reached target or no reachable target from here 
        if goal is None or goal == position:
            return None
        path = path_to(prev, goal) # build path to target 

        # we dropped a target before reaching it, write it in the log 
        if self.last_goal is not None and goal != self.last_goal and self.last_goal not in self.visited and self.last_goal != EXIT:
            self.log.append(f"GOAL CHANGED at {position}: {self.last_goal} -> {goal}")
        self.last_goal = goal
        self.last_path = path # update last path 
        self.moves_used = moves_used + 1 # the step we are about to take
        return path[1] # next neighboring cell to go to 

    def _pick_goal(self, position, moves_used, dist):
        # can the robot head to the exit cell now? 
        finishing = self.kind == "fewest_steps" or (self.kind == "exact_total" and self.total == self.param)
        if finishing: # if yes, go to EXIT 
            if EXIT in dist:
                return EXIT
            goal = self._explore_for_exit(dist) # no safe route yet, explore the cell that is expected to find one fastest
            if goal is not None:
                return goal
            return self._best_frontier(moves_used, dist, use_budget=False, lean=True)

        # when the robot is exploring (collecting most copies or exact total)
        if self.kind == "exact_total":
            plan = self._best_plan(position, moves_used) # is there an affordable combination of digits we've already seen?
            if plan:
                self._log_plan(position, plan)
                stops = [c for c in plan if c != position]
                if stops: # go to the first cell of the plan
                    return stops[0]
            # no plan yet, explore the nearest known-safe, unvisited cell to see more digits
            # we couldn't find a safe unvisited cell to explore, early stop (returns None)
            return self._best_frontier(moves_used, dist, use_budget=True, lean=False)

        goal = self._best_frontier(moves_used, dist, use_budget=True, lean=False)
        if goal is not None: # pick nearest known-safe, unvisited cell
            return goal
        if EXIT in dist: # we couldn't find a safe unvisited cell, just leave if the mission is most_copies 
            return EXIT
        return self._best_frontier(moves_used, dist, use_budget=False, lean=True) # explore towards exit 

    # no safe route to the exit is known yet: pick the unvisited safe cell that minimizes the expected
    # number of moves to reach the exit (steps to get there + expected cost afterwards, looking
    # LOOKAHEAD_DEPTH exploration steps ahead over all the layouts that are still possible)
    def _explore_for_exit(self, dist):
        best, best_key = None, None
        for cell in self.safe:
            if cell in self.visited or cell == EXIT or cell not in dist:
                continue
            score = dist[cell] + expected_after(cell, self.layouts, frozenset(self.visited), LOOKAHEAD_DEPTH - 1)
            key = (score, manhattan(cell, EXIT), cell) # lowest expected cost, then closer to the exit, then fixed order
            if best_key is None or key < best_key:
                best, best_key = cell, key
        return best

    # picks the next exploration target 
    def _best_frontier(self, moves_used, dist, use_budget, lean):
        best, best_key = None, None
        for cell in self.safe: # loop through every safe unvisited cell 
            if cell in self.visited or cell == EXIT or cell not in dist:
                continue
            if use_budget: # if I go to this cell, can I still get to the exit within 40 moves?
                # distance to EXIT using BFS, or Manhattan distance if no known path exists
                back = bfs(cell, self.safe)[0].get(EXIT,manhattan(cell, EXIT))  
                if moves_used + dist[cell] + back > MAX_MOVES: # already spent + distance to target cell + distance to exit
                    continue
            # lean = False -> explore the nearest cell 
            # lean = True -> explore towards the exit 
            cost = dist[cell] + (manhattan(cell,EXIT) if lean else 0) # estimated cost to nearest unexplored cell and exit after 
            # to compare cells: by cost, then distance to exit, then north first, then west first 
            key = (cost, manhattan(cell, EXIT), cell[0], cell[1])  
            if best_key is None or key < best_key: # update best cell to go to 
                best, best_key = cell, key
        return best

# ROBOT RUN  
def run_robot(sim, classify, tau):
    robot = Robot(sim.goal, tau) 
    obs = sim.observe() # what the robot gets from the board 
    robot.observe(obs["position"], obs["alarm"], None, 0.0) 

    while obs["status"] == "running": 
        nxt = robot.choose_move(obs["position"], obs["moves_used"])
        if nxt is None:
            obs = sim.stop() # early stop (recorded as a failure)
            break
        obs = sim.move(direction_between(obs["position"], nxt))
        if obs["status"] != "running": # reached exit, prohibited cell, or timeout
            break
        if obs["image"] is None: # start cell has no digit (robot may backtrack through it)
            robot.observe(obs["position"], obs["alarm"], None, 0.0)
            continue
        digit, confidence = classify(obs["image"])
        if robot.observe(obs["position"], obs["alarm"], digit, confidence):
            obs = sim.collect(digit) # collecting costs no move
    return obs, robot
