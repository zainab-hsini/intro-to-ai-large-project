from collections import deque
from board import SIZE, START, EXIT, MAX_MOVES, MOVES, neighbors

# manhattan distance 
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# converts two adjacent cells into the 'N'/'S'/'E'/'W' letter the simulator expects
def direction_between(a, b):
    for name, (dr, dc) in MOVES.items():
        if (a[0] + dr, a[1] + dc) == b:
            return name
    raise ValueError(f"{a} and {b} are not adjacent")

# BFS algorithm
def bfs(start, safe):
    dist, prev = {start: 0}, {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == EXIT: # exit can be reached but is never expanded
            continue
        for nb in neighbors(cur):
            if nb in safe and nb not in dist:
                dist[nb] = dist[cur] + 1
                prev[nb] = cur
                queue.append(nb)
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
        self.safe = {START, EXIT} | set(neighbors(START)) | set(neighbors(EXIT)) # safe cells we begin with 
        self.visited = set()
        self.alarm = {}          
        self.seen = {}          
        self.collected = set()
        self.total = 0
        self.last_path = None
        self.log = []            

    # observation + collection 
    # call on every arrival, returns True if the robot wants to declare prediction
    def observe(self, cell, alarm, prediction, confidence):
        self.visited.add(cell) # add the cell to the visited set
        self.alarm[cell] = alarm # did we trigger an alarm? 
        if not alarm:
            new = [n for n in neighbors(cell) if n not in self.safe] 
            self.safe.update(new) # add the neigbors to the safe set 
            # log for debugging 
            self.log.append(f"{cell}: no alarm, certified {sorted(new)}" if new else f"{cell}: no alarm, nothing new")
        else:
            # there's an alarm, don't do anything 
            self.log.append(f"{cell}: ALARM, nothing certified")

        if prediction is None: # start cell has no digit              
            return False
        
        self.seen[cell] = (prediction, confidence) # add the prediction to what we've seen 
        if self._wants(cell, prediction, confidence): # if the digit is what we want 
            self.collected.add(cell) # collect it
            self.total += prediction # increment the count 
            self.log.append(f"{cell}: collect {prediction} (conf {confidence:.2f})") # for debugging 
            return True
        self.log.append(f"{cell}: skip {prediction} (conf {confidence:.2f})") # we're not confident enough
        return False

    # should the robot declare this digit and collect it ? 
    def _wants(self, cell, prediction, confidence):
        # if we're not confident, no need to risk it 
        if cell in self.collected or confidence < self.tau: 
            return False                     
        if self.kind == "most_digit": # the digit matches what we're supposed to collect
            return prediction == self.param
        if self.kind == "exact_total": 
            new_total = self.total + prediction 
            if new_total > self.param: # don't collect if it would overshoot
                return False
            return self._feasible(self.param - new_total)
        return False

    # if the robot collect this digit, can it still hit the exact target afterwards? 
    def _feasible(self, remainder):
        if remainder == 0: 
            return True
        digit_cells = SIZE * SIZE - 2 - 3    # minus start, exit, 3 prohibited
        unseen = digit_cells - len([c for c in self.visited if c != START])
        return unseen > 0 and remainder <= 9 * unseen

    # returns the next adjacent cell the robot should walk to, or None to signal an early stop 
    def choose_move(self, position, moves_used):
        if moves_used >= MAX_MOVES: # exceeded maximum 
            return None
        
        dist, prev = bfs(position, self.safe)
        goal = self._pick_goal(moves_used, dist)

        # reached target or no reachable target from here 
        if goal is None or goal == position:
            return None
        path = path_to(prev, goal) # build path to target 

        if self.last_path and position in self.last_path:
            old = self.last_path[self.last_path.index(position):]
            if len(old) > 1 and old != path:
                self.log.append(f"REPLAN at {position}: goal {old[-1]} -> {goal}, path {path}")
        self.last_path = path
        return path[1]

    def _pick_goal(self, moves_used, dist):
        finishing = self.kind == "fewest_steps" or \
            (self.kind == "exact_total" and self.total == self.param)
        if finishing:
            if EXIT in dist:
                return EXIT
            return self._best_frontier(moves_used, dist, use_budget=False, lean=True)

        # exploring phase: exact_total not yet met, or most_digit
        goal = self._best_frontier(moves_used, dist, use_budget=True, lean=False)
        if goal is not None:
            return goal
        if self.kind == "exact_total":
            return None                      # target unmet and nothing affordable: early stop
        if EXIT in dist:
            return EXIT
        return self._best_frontier(moves_used, dist, use_budget=False, lean=True)

    def _best_frontier(self, moves_used, dist, use_budget, lean):
        """Pick a known-safe, unvisited cell as the target.
        lean=False: nearest first.  lean=True: BFS distance + Manhattan distance to exit."""
        best, best_key = None, None
        for cell in self.safe:
            if cell in self.visited or cell == EXIT or cell not in dist:
                continue
            if use_budget:                   # budget check: can we still reach the exit?
                back = bfs(cell, self.safe)[0].get(EXIT, manhattan(cell, EXIT))
                if moves_used + dist[cell] + back > MAX_MOVES:
                    continue
            cost = dist[cell] + (manhattan(cell, EXIT) if lean else 0)
            key = (cost, manhattan(cell, EXIT), cell[0], cell[1])   # fixed tie-break
            if best_key is None or key < best_key:
                best, best_key = cell, key
        return best


# play one full run on a Simulator
def run_robot(sim, classify, tau):
    """classify(image) -> (digit, confidence). Returns (final observation, robot)."""
    robot = Robot(sim.goal, tau)
    obs = sim.observe()
    robot.observe(obs["position"], obs["alarm"], None, 0.0)

    while obs["status"] == "running":
        nxt = robot.choose_move(obs["position"], obs["moves_used"])
        if nxt is None:
            obs = sim.stop()                 # early stop (recorded as a failure)
            break
        obs = sim.move(direction_between(obs["position"], nxt))
        if obs["status"] != "running":       # reached exit, prohibited cell, or timeout
            break
        if obs["image"] is None:             # start cell has no digit (robot may backtrack through it)
            robot.observe(obs["position"], obs["alarm"], None, 0.0)
            continue
        digit, confidence = classify(obs["image"])
        if robot.observe(obs["position"], obs["alarm"], digit, confidence):
            obs = sim.collect(digit)         # collecting costs no move
    return obs, robot