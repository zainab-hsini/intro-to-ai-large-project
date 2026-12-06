# Imports
import os
import random
from collections import deque

import numpy as np

# Setting up the board dimensions and constants
SIZE = 6
START = (0, 0)
EXIT = (5, 5)
MAX_MOVES = 40
MOVES = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}

# The MNIST file lives in the "data" folder 
MNIST_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "mnist.npz")


# Grid helpers 
# This function returns the neighboring cells of a given cell in the grid, 
# considering only the four cardinal directions (up, down, left, right) 
# and ensuring that the neighbors are within the bounds of the grid.
def neighbors(cell):
    r, c = cell
    result = []
    for dr, dc in MOVES.values():
        if 0 <= r + dr < SIZE and 0 <= c + dc < SIZE:
            result.append((r + dr, c + dc))
    return result

# This function checks if a cell has an alarm based on its neighbors. 
# A cell has an alarm if any of its neighboring cells are prohibited.
def has_alarm(cell, prohibited):
    for n in neighbors(cell):
        if n in prohibited:
            return True
    return False


# This function checks if there is a safe path from the START cell to the 
# EXIT cell, using only cells that are not prohibited and 
# do not have alarms.
def safe_path_exists(prohibited):
    # BFS from START to EXIT using only cells that are safe and have no alarm.
    visited = {START}
    queue = deque([START])
    while queue:
        cell = queue.popleft() # Get the next cell to explore from the queue
        if cell == EXIT:
            return True
        # Explore the neighbors of the current cell
        for n in neighbors(cell):
            if n not in visited and n not in prohibited and not has_alarm(n, prohibited):
                visited.add(n)
                queue.append(n)
    return False

# This function checks for any broken rules in the layout of prohibited cells.
def broken_rules(prohibited):
    # Return a list of the CSP rules this layout breaks (empty list = valid).
    broken = []
    # Rule 1: exactly 3 prohibited cells
    if len(prohibited) != 3:
        broken.append("Rule 1: must have exactly 3 prohibited cells")
    # Rule 2: start, exit, and their neighbors must be safe
    protected = [START, EXIT] + neighbors(START) + neighbors(EXIT)
    for cell in protected:
        if cell in prohibited:
            broken.append("Rule 2: start/exit or a neighbor is prohibited")
            break
    # Rule 3: a safe, alarm-free route from start to exit must exist
    if not safe_path_exists(prohibited):
        broken.append("Rule 3: no safe alarm-free path from start to exit")
    return broken

# This function generates a valid board layout by randomly selecting 
# prohibited cells until a layout that adheres to all rules is found.
def generate_board(seed=None):
    rng = random.Random(seed)   # same seed -> same board
    all_cells = [(r, c) for r in range(SIZE) for c in range(SIZE)]
    while True:
        prohibited = set(rng.sample(all_cells, 3))
        if broken_rules(prohibited) == []: # If the layout adheres to all rules, return the prohibited cells
            return prohibited


# Handwritten digit images 
# This function loads the MNIST test images and their corresponding labels
def load_mnist_test():
    # Load the 10,000 MNIST *test* images (28x28) and their labels. 
    # The classifier trains on the training images
    data = np.load(MNIST_FILE)
    return data["x_test"], data["y_test"]

# This function assigns one random MNIST image to every cell in the grid
def assign_images(prohibited, mnist_images, mnist_labels, seed=None):
    # Give one random MNIST image to every cell except start, exit and prohibited.
    # Returns {cell: (image, label)}. Same seed -> same images.
    rng = random.Random(seed)
    cells = []
    for r in range(SIZE):
        for c in range(SIZE):
            cell = (r, c)
            if cell != START and cell != EXIT and cell not in prohibited:
                cells.append(cell)
    picks = rng.sample(range(len(mnist_labels)), len(cells))   # 31 different images
    images = {}
    for cell, i in zip(cells, picks):
        images[cell] = (mnist_images[i], int(mnist_labels[i]))
    return images


# Printing (demo only) 
# This function prints the board layout to the console, 
# showing the positions of prohibited cells, the start and exit points, 
# and any alarms. 

def print_board(prohibited):
    # Show the full board (for demos only - the robot must not see this).
    for r in range(SIZE):
        row = ""
        for c in range(SIZE):
            cell = (r, c)
            if cell in prohibited:
                row += "X "
            elif cell == START:
                row += "S "
            elif cell == EXIT:
                row += "E "
            elif has_alarm(cell, prohibited):
                row += "! "
            else:
                row += ". "
        print(row)


