# agent.py
from collections import deque
import heapq
import math

class SimpleReflexAgent:
    """A simple reflex agent using purely condition-action rules."""

    def sense_and_act(self, percept: dict) -> str:
        # Example Logic: IF food_here THEN suck; IF wall_ahead THEN turn_left; ELSE move_forward
        if percept['food_here']:
            return 'suck'
        elif percept['wall_ahead']:
            return 'turn_left'
        else:
            return 'move_forward'


class ModelBasedAgent:
    """An agent that maintains an internal state to track history and avoid loops."""

    def __init__(self):
        self.visited_cells = set()
        # Internal relative tracking since the environment is partially observable
        self.rx, self.ry = 0, 0
        self.facing = 'Up'

    def sense_and_act(self, percept: dict) -> str:
        # 1. Update the state (Transition & Sensor Model)
        # Record the current relative position as visited
        self.visited_cells.add((self.rx, self.ry))

        # Calculate what the relative coordinate to our left would be
        left_dx, left_dy = 0, 0
        if self.facing == 'Up': left_dx, left_dy = -1, 0
        elif self.facing == 'Down': left_dx, left_dy = 1, 0
        elif self.facing == 'Left': left_dx, left_dy = 0, -1
        elif self.facing == 'Right': left_dx, left_dy = 0, 1
        
        left_cell = (self.rx + left_dx, self.ry + left_dy)
        left_is_visited = left_cell in self.visited_cells

        # 2. Query memory and execute Condition-Action Rules
        if percept['food_here']:
            action = 'suck'
        elif percept['wall_ahead']:
            if left_is_visited:
                action = 'turn_right'
            else:
                action = 'turn_left'
        else:
            action = 'move_forward'

        # 3. Predict the outcome of our action to update our relative tracker for the next step
        if action == 'move_forward':
            if self.facing == 'Up': self.ry += 1
            elif self.facing == 'Down': self.ry -= 1
            elif self.facing == 'Left': self.rx -= 1
            elif self.facing == 'Right': self.rx += 1
        elif action == 'turn_left':
            directions = ['Up', 'Left', 'Down', 'Right']
            self.facing = directions[(directions.index(self.facing) + 1) % 4]
        elif action == 'turn_right':
            directions = ['Up', 'Right', 'Down', 'Left']
            self.facing = directions[(directions.index(self.facing) + 1) % 4]

        return action

class SearchAgent:
    """An agent that plans its path using BFS, DFS, UCS, or A* Search before taking an action."""
    def __init__(self):
        self.plan = []
        self.active_algo = 'AStar'
        self.current_pos = (0, 0)
        
    def _get_neighbors(self, pos, grid_size, walls):
        x, y = pos
        w, h = grid_size
        neighbors = []
        for action, (dx, dy) in [('Up', (0, 1)), ('Down', (0, -1)), ('Left', (-1, 0)), ('Right', (1, 0))]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in walls:
                neighbors.append((action, (nx, ny)))
        return neighbors

    def manhattan_distance(self, pos, goal):
        """Calculates Manhattan distance h(n) = |x1 - x2| + |y1 - y2|."""
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def euclidean_distance(self, pos, goal):
        """Calculates Euclidean distance h(n) = sqrt((x1 - x2)^2 + (y1 - y2)^2)."""
        return math.sqrt((pos[0] - goal[0]) ** 2 + (pos[1] - goal[1]) ** 2)

    def bfs_search(self, start, goal, grid_size, walls):
        frontier = deque([(start, [])])
        reached = set([start])
        while frontier:
            node, path = frontier.popleft()
            if node == goal:
                return path + ['suck']
            for action, child in self._get_neighbors(node, grid_size, walls):
                if child not in reached:
                    reached.add(child)
                    frontier.append((child, path + [action]))
        return []

    def dfs_search(self, start, goal, grid_size, walls):
        frontier = [(start, [])]
        reached = set([start])
        while frontier:
            node, path = frontier.pop()
            if node == goal:
                return path + ['suck']
            for action, child in self._get_neighbors(node, grid_size, walls):
                if child not in reached:
                    reached.add(child)
                    frontier.append((child, path + [action]))
        return []

    def ucs_search(self, start, goal, grid_size, walls):
        frontier = []
        heapq.heappush(frontier, (0, start, []))
        reached = {start: 0}
        while frontier:
            cost, node, path = heapq.heappop(frontier)
            if node == goal:
                return path + ['suck']
            for action, child in self._get_neighbors(node, grid_size, walls):
                new_cost = cost + 1
                if child not in reached or new_cost < reached[child]:
                    reached[child] = new_cost
                    heapq.heappush(frontier, (new_cost, child, path + [action]))
        return []

    def astar_search(self, start_pos, goal_pos, walls, grid_size, heuristic_type='manhattan'):
        """A* Search algorithm using g(n) + h(n)."""
        def calculate_heuristic(pos):
            if heuristic_type == 'euclidean':
                return self.euclidean_distance(pos, goal_pos)
            return self.manhattan_distance(pos, goal_pos)

        frontier = []
        g_cost = 0
        h_cost = calculate_heuristic(start_pos)
        f_cost = g_cost + h_cost
        
        # Priority Queue element format: (f_cost, g_cost, current_pos, path_taken)
        heapq.heappush(frontier, (f_cost, g_cost, start_pos, []))
        reached_states = {start_pos: g_cost}

        while frontier:
            f_curr, g_curr, current_pos, path_taken = heapq.heappop(frontier)

            if current_pos == goal_pos:
                return path_taken + ['suck']

            for action, neighbor_pos in self._get_neighbors(current_pos, grid_size, walls):
                new_g = g_curr + 1
                if neighbor_pos not in reached_states or new_g < reached_states[neighbor_pos]:
                    reached_states[neighbor_pos] = new_g
                    new_h = calculate_heuristic(neighbor_pos)
                    new_f = new_g + new_h
                    heapq.heappush(frontier, (new_f, new_g, neighbor_pos, path_taken + [action]))

        return []

    def sense_and_act(self, percept: dict) -> str:
        if not self.plan:
            all_food = percept['all_food']
            if not all_food:
                return 'Stay'
            
            start_pos = percept.get('agent_pos', self.current_pos)
            
            # Find closest food using Manhattan distance
            closest_food = min(all_food, key=lambda f: abs(f[0]-start_pos[0]) + abs(f[1]-start_pos[1]))
            
            grid_size = percept['grid_size']
            walls = set(percept['walls'])
            
            if self.active_algo == 'BFS':
                self.plan = self.bfs_search(start_pos, closest_food, grid_size, walls)
            elif self.active_algo == 'DFS':
                self.plan = self.dfs_search(start_pos, closest_food, grid_size, walls)
            elif self.active_algo == 'UCS':
                self.plan = self.ucs_search(start_pos, closest_food, grid_size, walls)
            elif self.active_algo == 'AStar':
                self.plan = self.astar_search(start_pos, closest_food, walls, grid_size, heuristic_type='manhattan')
                
        if self.plan:
            action = self.plan.pop(0)
            if action == 'Up': self.current_pos = (self.current_pos[0], self.current_pos[1] + 1)
            elif action == 'Down': self.current_pos = (self.current_pos[0], self.current_pos[1] - 1)
            elif action == 'Left': self.current_pos = (self.current_pos[0] - 1, self.current_pos[1])
            elif action == 'Right': self.current_pos = (self.current_pos[0] + 1, self.current_pos[1])
            return action
        return 'Stay'
