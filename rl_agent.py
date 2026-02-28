import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import pickle
from mdp_formulation import OlympicMDP, MDPEnvironment

class QLearningAgent:
    """
    Q-Learning agent for Olympic athlete career trajectory modeling
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table
        self.q_table = np.zeros((state_size, action_size))
        
        # Training history
        self.training_history = []
        self.episode_rewards = []
        
    def get_action(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        else:
            return np.argmax(self.q_table[state])
    
    def update_q_table(self, state, action, reward, next_state, done):
        """Update Q-table using Q-learning update rule"""
        if done:
            target = reward
        else:
            target = reward + self.discount_factor * np.max(self.q_table[next_state])
        
        # Update Q-value
        self.q_table[state, action] = self.q_table[state, action] + self.learning_rate * (target - self.q_table[state, action])
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def train(self, env, num_episodes=1000, max_steps_per_episode=100):
        """Train the agent"""
        print(f"Training Q-Learning agent for {num_episodes} episodes...")
        
        for episode in range(num_episodes):
            state = env.reset()
            state_id = env.get_state_id()
            total_reward = 0
            
            for step in range(max_steps_per_episode):
                # Choose action
                action = self.get_action(state_id)
                
                # Take action
                next_state, reward, done = env.step(action)
                next_state_id = env.get_state_id()
                
                # Update Q-table
                self.update_q_table(state_id, action, reward, next_state_id, done)
                
                state = next_state
                state_id = next_state_id
                total_reward += reward
                
                if done:
                    break
            
            # Decay epsilon
            self.decay_epsilon()
            
            # Record episode statistics
            self.episode_rewards.append(total_reward)
            
            if episode % 100 == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                print(f"Episode {episode}, Average Reward (last 100): {avg_reward:.2f}, Epsilon: {self.epsilon:.3f}")
        
        print("Training completed!")
        return self.episode_rewards
    
    def evaluate(self, env, num_episodes=100):
        """Evaluate the agent"""
        print(f"Evaluating agent for {num_episodes} episodes...")
        
        total_rewards = []
        total_steps = []
        
        for episode in range(num_episodes):
            state = env.reset()
            state_id = env.get_state_id()
            episode_reward = 0
            steps = 0
            
            while not env.terminal and steps < 100:
                action = self.get_action(state_id, training=False)
                next_state, reward, done = env.step(action)
                next_state_id = env.get_state_id()
                
                episode_reward += reward
                steps += 1
                
                state = next_state
                state_id = next_state_id
                
                if done:
                    break
            
            total_rewards.append(episode_reward)
            total_steps.append(steps)
        
        avg_reward = np.mean(total_rewards)
        avg_steps = np.mean(total_steps)
        
        print(f"Evaluation Results:")
        print(f"Average Reward: {avg_reward:.2f}")
        print(f"Average Steps: {avg_steps:.2f}")
        
        return total_rewards, total_steps
    
    def save_model(self, filename):
        """Save the trained model"""
        model_data = {
            'q_table': self.q_table,
            'epsilon': self.epsilon,
            'training_history': self.training_history,
            'episode_rewards': self.episode_rewards
        }
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filename}")
    
    def load_model(self, filename):
        """Load a trained model"""
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        self.q_table = model_data['q_table']
        self.epsilon = model_data['epsilon']
        self.training_history = model_data['training_history']
        self.episode_rewards = model_data['episode_rewards']
        print(f"Model loaded from {filename}")

class DeepQLearningAgent:
    """
    Deep Q-Network agent for more complex Olympic athlete career modeling
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.001, discount_factor=0.95, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Neural network parameters
        self.memory = deque(maxlen=2000)
        self.batch_size = 32
        self.target_update_freq = 100
        
        # Build neural networks
        self._build_model()
        
        # Training history
        self.episode_rewards = []
        self.training_step = 0
        
    def _build_model(self):
        """Build neural network model"""
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
            
            class QNetwork(nn.Module):
                def __init__(self, state_size, action_size):
                    super(QNetwork, self).__init__()
                    self.fc1 = nn.Linear(state_size, 64)
                    self.fc2 = nn.Linear(64, 64)
                    self.fc3 = nn.Linear(64, action_size)
                    self.relu = nn.ReLU()
                
                def forward(self, x):
                    x = self.relu(self.fc1(x))
                    x = self.relu(self.fc2(x))
                    return self.fc3(x)
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.q_network = QNetwork(self.state_size, self.action_size).to(self.device)
            self.target_network = QNetwork(self.state_size, self.action_size).to(self.device)
            self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
            self.loss_fn = nn.MSELoss()
            
            # Copy weights to target network
            self.target_network.load_state_dict(self.q_network.state_dict())
            
            self.torch_available = True
            print("Using PyTorch for Deep Q-Network")
            
        except ImportError:
            print("PyTorch not available, using simple Q-learning instead")
            self.torch_available = False
            # Fallback to simple Q-learning
            self.q_table = np.zeros((self.state_size, self.action_size))
    
    def _state_to_tensor(self, state):
        """Convert state to tensor for neural network"""
        if not self.torch_available:
            return state
        
        import torch
        
        # Convert state tuple to one-hot encoding
        state_vector = np.zeros(self.state_size)
        if isinstance(state, tuple):
            # Simple encoding for tuple states
            state_hash = hash(state) % self.state_size
            state_vector[state_hash] = 1
        else:
            state_vector[state] = 1
        
        return torch.FloatTensor(state_vector).unsqueeze(0).to(self.device)
    
    def get_action(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if not self.torch_available:
            # Fallback to Q-learning
            if training and random.random() <= self.epsilon:
                return random.randrange(self.action_size)
            else:
                return np.argmax(self.q_table[state])
        
        if training and random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        else:
            import torch
            with torch.no_grad():
                state_tensor = self._state_to_tensor(state)
                q_values = self.q_network(state_tensor)
                return q_values.argmax().item()
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    def _replay(self):
        """Train the model on replay memory"""
        if not self.torch_available or len(self.memory) < self.batch_size:
            return
        
        import torch
        
        # Sample batch from memory
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors
        states = torch.cat([self._state_to_tensor(s) for s in states])
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.cat([self._state_to_tensor(s) for s in next_states])
        dones = torch.BoolTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Next Q values from target network
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.discount_factor * next_q_values * ~dones)
        
        # Compute loss and optimize
        loss = self.loss_fn(current_q_values.squeeze(), target_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
    
    def train(self, env, num_episodes=1000, max_steps_per_episode=100):
        """Train the DQN agent"""
        print(f"Training DQN agent for {num_episodes} episodes...")
        
        for episode in range(num_episodes):
            state = env.reset()
            state_id = env.get_state_id()
            total_reward = 0
            
            for step in range(max_steps_per_episode):
                # Choose action
                action = self.get_action(state_id)
                
                # Take action
                next_state, reward, done = env.step(action)
                next_state_id = env.get_state_id()
                
                # Store experience
                self.remember(state_id, action, reward, next_state_id, done)
                
                # Train model
                self._replay()
                
                state = next_state
                state_id = next_state_id
                total_reward += reward
                
                if done:
                    break
            
            # Decay epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
            
            # Record episode statistics
            self.episode_rewards.append(total_reward)
            
            if episode % 100 == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                print(f"Episode {episode}, Average Reward (last 100): {avg_reward:.2f}, Epsilon: {self.epsilon:.3f}")
        
        print("Training completed!")
        return self.episode_rewards

def train_and_compare_agents():
    """Train and compare Q-learning and DQN agents"""
    # Load data and create MDP
    data = pd.read_csv("windsurf_processed.csv")
    mdp = OlympicMDP(data)
    env = MDPEnvironment(mdp)
    
    state_size = len(mdp.state_mapping)
    action_size = len(mdp.actions)
    
    print(f"State size: {state_size}, Action size: {action_size}")
    
    # Train Q-Learning agent
    print("\n=== Training Q-Learning Agent ===")
    q_agent = QLearningAgent(state_size, action_size)
    q_rewards = q_agent.train(env, num_episodes=500)
    q_agent.save_model("q_learning_model.pkl")
    
    # Evaluate Q-Learning agent
    q_eval_rewards, q_eval_steps = q_agent.evaluate(env, num_episodes=50)
    
    # Train DQN agent
    print("\n=== Training DQN Agent ===")
    dqn_agent = DeepQLearningAgent(state_size, action_size)
    dqn_rewards = dqn_agent.train(env, num_episodes=500)
    
    # Compare results
    print("\n=== Comparison Results ===")
    print(f"Q-Learning - Avg Reward: {np.mean(q_eval_rewards):.2f}")
    print(f"Q-Learning - Avg Steps: {np.mean(q_eval_steps):.2f}")
    
    # Plot training curves
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(q_rewards)
    plt.title('Q-Learning Training Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    
    plt.subplot(1, 2, 2)
    plt.plot(dqn_rewards)
    plt.title('DQN Training Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    
    plt.tight_layout()
    plt.savefig('agent_comparison.png')
    plt.show()
    
    return q_agent, dqn_agent, mdp, env

if __name__ == "__main__":
    q_agent, dqn_agent, mdp, env = train_and_compare_agents()
