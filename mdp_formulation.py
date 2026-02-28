import numpy as np
import pandas as pd
from collections import defaultdict, deque
import random

class OlympicMDP:
    """
    Markov Decision Process for Olympic athlete career trajectory modeling
    """
    
    def __init__(self, data):
        self.data = data
        self.states = {}
        self.actions = [0, 1, 2]  # 0: Retire, 1: Continue, 2: Switch Sport
        self.transition_probs = defaultdict(lambda: defaultdict(float))
        self.rewards = defaultdict(lambda: defaultdict(float))
        self.state_mapping = {}
        self.reverse_state_mapping = {}
        
        self._build_mdp()
    
    def _discretize_age(self, age):
        """Discretize age into bins"""
        if age <= 20:
            return 0  # Young
        elif age <= 25:
            return 1  # Prime Young
        elif age <= 30:
            return 2  # Prime
        elif age <= 35:
            return 3  # Veteran
        else:
            return 4  # Senior
    
    def _discretize_performance(self, medals, olympics_attended):
        """Discretize performance level"""
        if olympics_attended == 0:
            return 0  # Rookie
        medal_ratio = medals / olympics_attended
        if medal_ratio >= 0.5:
            return 3  # Elite
        elif medal_ratio >= 0.25:
            return 2  # Good
        elif medal_ratio > 0:
            return 1  # Moderate
        else:
            return 0  # No medals
    
    def _create_state_representation(self, row):
        """Create a state representation from athlete data"""
        age_group = self._discretize_age(row['age'])
        performance = self._discretize_performance(row['total_medals_won'], row['total_olympics_attended'])
        olympics_count = min(row['total_olympics_attended'], 5)  # Cap at 5
        country_strength = min(int(row['country_name_encoded'] / 10), 5)  # Simplified country strength
        
        state = (age_group, performance, olympics_count, country_strength)
        return state
    
    def _build_mdp(self):
        """Build the MDP from historical data"""
        print("Building MDP from historical data...")
        
        # Group data by athlete to track careers
        athlete_careers = self.data.groupby('athlete_id')
        
        state_counts = defaultdict(int)
        transition_counts = defaultdict(lambda: defaultdict(int))
        reward_counts = defaultdict(lambda: defaultdict(float))
        
        for athlete_id, career_data in athlete_careers:
            career_data = career_data.sort_values('year')
            
            for i in range(len(career_data)):
                current_row = career_data.iloc[i]
                current_state = self._create_state_representation(current_row)
                
                # Map state to integer
                if current_state not in self.state_mapping:
                    state_id = len(self.state_mapping)
                    self.state_mapping[current_state] = state_id
                    self.reverse_state_mapping[state_id] = current_state
                
                state_counts[current_state] += 1
                
                # Determine action and next state
                if i < len(career_data) - 1:
                    # Athlete continues
                    action = 1  # Continue
                    next_row = career_data.iloc[i + 1]
                    next_state = self._create_state_representation(next_row)
                    
                    # Calculate reward
                    reward = self._calculate_reward(current_row, next_row)
                else:
                    # Last participation - athlete retires
                    action = 0  # Retire
                    next_state = current_state  # Terminal state
                    reward = self._calculate_terminal_reward(current_row)
                
                # Count transitions and rewards
                transition_counts[current_state][action] += 1
                reward_counts[current_state][action] += reward
                
                if next_state != current_state:
                    transition_counts[(current_state, action)][next_state] += 1
        
        # Calculate transition probabilities and expected rewards
        for state in state_counts:
            total_transitions = sum(transition_counts[state].values())
            if total_transitions > 0:
                for action in self.actions:
                    if transition_counts[state][action] > 0:
                        # Transition probability
                        self.transition_probs[state][action] = transition_counts[state][action] / total_transitions
                        
                        # Expected reward
                        if reward_counts[state][action] > 0:
                            self.rewards[state][action] = reward_counts[state][action] / transition_counts[state][action]
        
        print(f"MDP built with {len(self.state_mapping)} unique states")
        print(f"State space: {self.state_mapping}")
    
    def _calculate_reward(self, current_row, next_row):
        """Calculate reward for transition"""
        reward = 0
        
        # Medal reward
        if next_row['medal'] != 'No Medal':
            if next_row['medal'] == 'Gold':
                reward += 3
            elif next_row['medal'] == 'Silver':
                reward += 2
            elif next_row['medal'] == 'Bronze':
                reward += 1
        
        # Participation reward
        reward += 1
        
        # Career progression bonus
        if next_row['total_olympics_attended'] > current_row['total_olympics_attended']:
            reward += 0.5
        
        # Age penalty (older athletes get less reward for continuing)
        if next_row['age'] > 35:
            reward -= 0.5
        
        return reward
    
    def _calculate_terminal_reward(self, current_row):
        """Calculate reward for terminal state (retirement)"""
        reward = 0
        
        # Career achievement bonus
        if current_row['total_medals_won'] > 0:
            reward += current_row['total_medals_won'] * 0.5
        
        # Retirement at appropriate age bonus
        if 30 <= current_row['age'] <= 40:
            reward += 1
        
        return reward
    
    def get_state_id(self, state):
        """Get integer ID for state"""
        return self.state_mapping.get(state, -1)
    
    def get_state_from_id(self, state_id):
        """Get state tuple from integer ID"""
        return self.reverse_state_mapping.get(state_id, None)
    
    def get_transition_prob(self, state, action):
        """Get transition probability for state-action pair"""
        return self.transition_probs.get(state, {}).get(action, 0.0)
    
    def get_reward(self, state, action):
        """Get expected reward for state-action pair"""
        return self.rewards.get(state, {}).get(action, 0.0)
    
    def get_possible_actions(self, state):
        """Get possible actions from state"""
        return self.actions
    
    def is_terminal(self, state):
        """Check if state is terminal"""
        age_group, performance, olympics_count, country_strength = state
        return age_group >= 4 or olympics_count >= 5
    
    def print_mdp_info(self):
        """Print MDP information"""
        print("\n=== MDP Information ===")
        print(f"Number of states: {len(self.state_mapping)}")
        print(f"Number of actions: {len(self.actions)}")
        print(f"Actions: {self.actions}")
        
        print("\nState mapping:")
        for state, state_id in self.state_mapping.items():
            age_group, performance, olympics_count, country_strength = state
            print(f"State {state_id}: Age={age_group}, Perf={performance}, Olympics={olympics_count}, Country={country_strength}")
        
        print("\nSample transition probabilities:")
        for state in list(self.state_mapping.keys())[:3]:
            print(f"\nState {state}:")
            for action in self.actions:
                prob = self.get_transition_prob(state, action)
                reward = self.get_reward(state, action)
                print(f"  Action {action}: P={prob:.3f}, R={reward:.3f}")

class MDPEnvironment:
    """
    Environment class for RL agent interaction
    """
    
    def __init__(self, mdp):
        self.mdp = mdp
        self.current_state = None
        self.terminal = False
        
    def reset(self, initial_state=None):
        """Reset environment to initial state"""
        if initial_state is None:
            # Random initial state
            state_id = random.choice(list(self.mdp.state_mapping.values()))
            self.current_state = self.mdp.get_state_from_id(state_id)
        else:
            self.current_state = initial_state
        
        self.terminal = False
        return self.current_state
    
    def step(self, action):
        """Take action and return next state, reward, done"""
        if self.terminal:
            return self.current_state, 0, True
        
        # Check if current state is terminal
        if self.mdp.is_terminal(self.current_state):
            self.terminal = True
            reward = self.mdp.get_reward(self.current_state, 0)  # Retirement reward
            return self.current_state, reward, True
        
        # Get transition probability and reward
        prob = self.mdp.get_transition_prob(self.current_state, action)
        reward = self.mdp.get_reward(self.current_state, action)
        
        # For simplicity, deterministic transitions based on highest probability
        if action == 0:  # Retire
            self.terminal = True
            next_state = self.current_state
        elif action == 1:  # Continue
            # Progress to next logical state
            age_group, performance, olympics_count, country_strength = self.current_state
            next_age_group = min(age_group + 1, 4)
            next_olympics_count = min(olympics_count + 1, 5)
            next_state = (next_age_group, performance, next_olympics_count, country_strength)
        else:  # Switch sport
            # Reset performance but keep age
            age_group, _, olympics_count, country_strength = self.current_state
            next_state = (age_group, 0, olympics_count, country_strength)
        
        # Ensure next state exists in MDP
        if next_state not in self.mdp.state_mapping:
            next_state = self.current_state  # Stay in current state if next state doesn't exist
        
        self.current_state = next_state
        
        return self.current_state, reward, self.terminal
    
    def get_state_id(self):
        """Get integer ID of current state"""
        return self.mdp.get_state_id(self.current_state)

if __name__ == "__main__":
    # Load processed data
    data = pd.read_csv("windsurf_processed.csv")
    
    # Build MDP
    mdp = OlympicMDP(data)
    mdp.print_mdp_info()
    
    # Create environment
    env = MDPEnvironment(mdp)
    
    # Test environment
    print("\n=== Testing Environment ===")
    state = env.reset()
    print(f"Initial state: {state}")
    
    for step in range(5):
        action = random.choice(env.mdp.actions)
        next_state, reward, done = env.step(action)
        print(f"Step {step}: Action {action} -> State {next_state}, Reward {reward:.2f}, Done {done}")
        if done:
            break
