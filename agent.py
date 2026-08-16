# agent.py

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