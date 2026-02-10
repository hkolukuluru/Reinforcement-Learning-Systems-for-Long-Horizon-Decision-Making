from math import ceil
import random
import matplotlib.pyplot as plt
import numpy as np
from tiles import IHT, tiles


class Environment:
    def __init__(self):
        self.rows = 5
        self.columns = 5
        self.forbidden_states = [] # To be overridden by child classes
        self.food_states = [(4,4)]
        self.actions = ['U','D','L','R']
        self.action_right_map = {'U':'R','L':'U','R':'D','D':'L'}
        self.action_left_map = {'U':'L','L':'D','R':'U','D':'R'}
        self.action_delta_map = {'U':(-1,0),'L':(0,-1),'R':(0,+1),'D':(+1,0)}
        self.arrows = {'U' : "\u2191", 'D': "\u2193", 'R': "\u2192", 'L': "\u2190"}
        self.env_dynamics_probs = None # To be overridden by child classes
        self.parameter_size = self.rows*self.columns*len(self.actions)
        self.state_parameter_size = self.rows*self.columns

    def valid_state(self,state):
        x,y = state
        if x >= self.rows or y >= self.columns or x <0 or y <0: return False
        if (x,y) in self.forbidden_states : return False
        return True

    def get_next_state(self,state,direction):
        x_delta,y_delta = self.action_delta_map[direction]
        x,y = state
        return (x + x_delta, y + y_delta)

    def get_transition_distribution(self,state,action):
        next_states_dist = []
        same_state_prob = self.env_dynamics_probs[-1]

        intended_next_state = self.get_next_state(state,action)
        if self.valid_state(intended_next_state):
            next_states_dist.append((self.env_dynamics_probs[0],intended_next_state))
        else:
            same_state_prob += self.env_dynamics_probs[0]

        intended_next_left_state = self.get_next_state(state,self.action_left_map[action])
        if self.valid_state(intended_next_left_state):
            next_states_dist.append((self.env_dynamics_probs[1],intended_next_left_state))
        else:
            same_state_prob += self.env_dynamics_probs[1]

        intended_next_right_state = self.get_next_state(state,self.action_right_map[action])
        if self.valid_state(intended_next_right_state):
            next_states_dist.append((self.env_dynamics_probs[2],intended_next_right_state))
        else:
            same_state_prob += self.env_dynamics_probs[2]

        next_states_dist.append((same_state_prob,state))
        assert sum([prob for prob,_ in next_states_dist]) == 1.0
        return sorted(next_states_dist, key=lambda x: x[1][0]*self.columns + x[1][1])

    def should_end_episode(self,state):
        return state in self.food_states

    def run_episode_step(self,state,action):
        transition_distribution = self.get_transition_distribution(state,action)
        distribution = []
        next_states = []
        for prob,s in transition_distribution:
                distribution.append(prob)
                next_states.append(s) 
        next_state = random.choices(next_states, weights=distribution)[0]
        return self.get_reward(next_state), next_state

    def get_greedy_policy(self,q_function):
        policy = [[{a:1/len(self.actions) for a in self.actions} for _ in range(self.columns)]for _ in range(self.rows)]
        for i in range(self.rows):
            for j in range(self.columns):
                q_vals = [q_function[i][j][a] for a in self.actions]
                max_q = np.max(q_vals)
                optimal_action_set = [self.actions[index] for index, qv in enumerate(q_vals) if qv == max_q]
                policy[i][j] = optimal_action_set[0]
        return policy

    def print_policy(self,policy):
        print("\nPolicy")
        for i in range(self.rows):
            s = ""
            for j in range(self.columns):
                if (i,j) in self.food_states: s += 'G '
                elif (i,j) in self.forbidden_states: s += '  '
                else: 
                    try:
                        s +=  self.arrows[policy[i][j]] + ' '
                    except:
                        pass
            print(s)

    def print_value_function(self,value_function,iterations=None):
        print("\nValue Function")
        for i in range(self.rows):
            s = ""
            for j in range(self.columns):
                if (i,j) in self.forbidden_states: s += f"   X    "
                else: s += f"{value_function[i][j]:.4f}  "
            print(s)

        print('\nIteration count')
        if iterations is not None:
            print(iterations)

    def get_feature_representation(self,state,action):
        input_vector = np.zeros(self.rows*self.columns*len(self.actions), dtype=float)
        input_vector[(state[0]*self.columns + state[1]) * len(self.actions) + self.actions.index(action)] = 1.0
        return input_vector

    def get_state_feature(self, state):
        feat = np.zeros(self.rows * self.columns, dtype=float)
        feat[state[0]*self.columns + state[1]] = 1.0
        return feat

class Grid687Env(Environment):
    def __init__(self):
        super().__init__()
        self.forbidden_states = [(2,2),(3,2)]
        self.water_states = [(4,2)]
        self.env_dynamics_probs = [0.8,0.05,0.05,0.1]
        self.start_states = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.columns)
            if (r,c) not in self.forbidden_states+self.food_states
        ]
        self.optimal_value_function = data = [
            [5.0801, 5.5748, 6.1133, 6.6981, 7.2186],
            [5.4023, 5.9993, 6.6701, 7.3810, 7.9828],
            [4.9328, 5.4196, 0.0000, 8.1359, 8.8295],
            [4.5014, 4.8983, 0.0000, 8.9171, 9.7677],
            [4.0813, 3.9782, 6.4148, 9.7677, 0.0000]
        ]

    def get_reward(self,state):
        if state in self.water_states: return -10
        if state in self.food_states: return 10
        return 0

    def get_start_states(self):
        return random.choice(self.start_states)

class CatVsMonsterEnv(Environment):
    def __init__(self):
        super().__init__()
        self.forbidden_states = [(2,1),(2,2),(2,3),(3,2)]
        self.monster_states = [(0,3),(4,1)]
        self.start_states = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.columns)
            if (r,c) not in self.forbidden_states+self.food_states
        ]
        self.env_dynamics_probs = [0.7,0.12,0.12,0.06]
        self.optimal_value_function = [
            [2.6638, 2.9969, 2.8117, 3.6671, 4.8497],
            [2.9713, 3.5101, 4.0819, 4.8497, 7.1648],
            [2.5936, 0,   0,   0,   8.4687],
            [2.0992, 1.0849, 0,   8.6097, 9.5269],
            [1.0849, 4.9465, 8.4687, 9.5269, 0.0]
        ]

    def get_reward(self,state):
        if state in self.monster_states: return -8
        if state in self.food_states: return 10
        return -0.05

    def get_start_states(self):
        return random.choice(self.start_states)

class MountainCarEnv():
    def __init__(self):
        MIN_POSITION = -1.2
        MAX_POSITION = 0.5
        MIN_VELOCITY = -0.07
        MAX_VELOCITY = 0.07
        TIMEOUT      = 1000
        self.min_position = MIN_POSITION
        self.max_position = MAX_POSITION
        self.min_velocity = MIN_VELOCITY
        self.max_velocity = MAX_VELOCITY
        self.timeout = TIMEOUT
        self.actions = [-1,0,+1]
        self.size = 4096
        self.iht = IHT(self.size)
        self.parameter_size = self.size
        self.state_parameter_size = 2048
        self.iht_state = IHT(self.state_parameter_size)

    def run_episode_step(self,state,action):
        x_curr = state[0]
        v_curr = state[1]
        reward = 0
    
        v_curr = v_curr + 0.001*action - 0.0025*np.cos(3*x_curr)
        x_curr = x_curr + v_curr
        v_curr = np.clip(v_curr,self.min_velocity,self.max_velocity)
        x_curr = np.clip(x_curr,self.min_position,self.max_position)
        if x_curr == self.min_position or x_curr == self.max_position:
            v_curr = 0
        if x_curr != self.max_position: 
            reward = -1
        
        return reward, (x_curr,v_curr)

    def get_feature_representation(self,state,action):
        indices = tiles(self.iht,8,[8*state[0]/(self.max_position-self.min_position),8*state[1]/(self.max_velocity-self.min_velocity)],[action])
        vector = np.zeros(self.size)
        for index in indices:
            vector[index] = 1.0
        return vector

    def get_start_states(self):
        return (np.random.uniform(-0.6, -0.4),0)

    def should_end_episode(self,state):
        return state[0] == self.max_position

    def get_state_feature(self, state):
        indices = tiles(self.iht_state,8,[8*state[0]/(self.max_position-self.min_position),8*state[1]/(self.max_velocity-self.min_velocity)])
        vector = np.zeros(self.state_parameter_size)
        for index in indices:
            vector[index] = 1.0
        return vector