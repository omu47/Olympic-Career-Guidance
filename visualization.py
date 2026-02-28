import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pickle
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class CareerTrajectoryVisualizer:
    """
    Create visualizations for Olympic athlete career trajectory modeling
    """
    
    def __init__(self):
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def plot_training_progress(self, q_rewards, dqn_rewards=None, save_path='training_progress.png'):
        """Plot training progress for RL agents"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Q-Learning rewards
        axes[0, 0].plot(q_rewards, alpha=0.7)
        axes[0, 0].plot(pd.Series(q_rewards).rolling(window=50).mean(), 'r-', linewidth=2)
        axes[0, 0].set_title('Q-Learning Training Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].legend(['Episode Reward', 'Moving Average (50)'])
        axes[0, 0].grid(True, alpha=0.3)
        
        # Q-Learning reward distribution
        axes[0, 1].hist(q_rewards, bins=30, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Q-Learning Reward Distribution')
        axes[0, 1].set_xlabel('Reward')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        if dqn_rewards is not None:
            # DQN rewards
            axes[1, 0].plot(dqn_rewards, alpha=0.7, color='green')
            axes[1, 0].plot(pd.Series(dqn_rewards).rolling(window=50).mean(), 'r-', linewidth=2)
            axes[1, 0].set_title('DQN Training Rewards')
            axes[1, 0].set_xlabel('Episode')
            axes[1, 0].set_ylabel('Total Reward')
            axes[1, 0].legend(['Episode Reward', 'Moving Average (50)'])
            axes[1, 0].grid(True, alpha=0.3)
            
            # DQN reward distribution
            axes[1, 1].hist(dqn_rewards, bins=30, alpha=0.7, color='green', edgecolor='black')
            axes[1, 1].set_title('DQN Reward Distribution')
            axes[1, 1].set_xlabel('Reward')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            # Remove empty subplot
            axes[1, 0].remove()
            axes[1, 1].remove()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_career_trajectories(self, trajectories, save_path='career_trajectories.png'):
        """Plot simulated career trajectories"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Career length distribution
        career_lengths = [len(t) for t in trajectories]
        axes[0, 0].hist(career_lengths, bins=range(1, max(career_lengths)+2), alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Career Length Distribution')
        axes[0, 0].set_xlabel('Career Length (Years)')
        axes[0, 0].set_ylabel('Number of Athletes')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Action distribution over career years
        action_by_year = defaultdict(lambda: defaultdict(int))
        for traj in trajectories:
            for step in traj:
                year = step['year']
                action = step['action_name']
                action_by_year[year][action] += 1
        
        years = sorted(action_by_year.keys())
        actions = ['Retire', 'Continue', 'Switch Sport']
        colors = ['red', 'green', 'blue']
        
        for i, action in enumerate(actions):
            counts = [action_by_year[year][action] for year in years]
            axes[0, 1].plot(years, counts, marker='o', label=action, color=colors[i], linewidth=2)
        
        axes[0, 1].set_title('Actions by Career Year')
        axes[0, 1].set_xlabel('Career Year')
        axes[0, 1].set_ylabel('Number of Athletes')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Sample individual trajectories
        sample_trajectories = trajectories[:10]
        for i, traj in enumerate(sample_trajectories):
            years = [step['year'] for step in traj]
            actions = [step['action'] for step in traj]
            axes[1, 0].plot(years, actions, marker='o', alpha=0.7, label=f'Athlete {i+1}')
        
        axes[1, 0].set_title('Sample Individual Career Trajectories')
        axes[1, 0].set_xlabel('Career Year')
        axes[1, 0].set_ylabel('Action (0=Retire, 1=Continue, 2=Switch)')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Multi-Olympian vs Single-Olympian comparison
        multi_olympians = sum(1 for length in career_lengths if length > 1)
        single_olympians = len(career_lengths) - multi_olympians
        
        axes[1, 1].pie([single_olympians, multi_olympians], 
                       labels=['Single Olympic', 'Multi-Olympic'],
                       colors=['lightcoral', 'lightblue'],
                       autopct='%1.1f%%',
                       startangle=90)
        axes[1, 1].set_title('Multi-Olympic vs Single-Olympic Athletes')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_policy_heatmap(self, q_table, state_mapping, save_path='policy_heatmap.png'):
        """Plot policy heatmap showing optimal actions for each state"""
        # Create a matrix of optimal actions
        n_states = len(state_mapping)
        action_matrix = np.zeros((n_states, 3))
        
        for state_tuple, state_id in state_mapping.items():
            q_values = q_table[state_id]
            action_matrix[state_id] = q_values
        
        # Create heatmap
        plt.figure(figsize=(12, 8))
        sns.heatmap(action_matrix, 
                   annot=True, 
                   fmt='.2f',
                   cmap='RdYlBu_r',
                   xticklabels=['Retire', 'Continue', 'Switch Sport'],
                   yticklabels=[f'State {i}' for i in range(n_states)])
        
        plt.title('Q-Values Heatmap by State and Action')
        plt.xlabel('Action')
        plt.ylabel('State')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Plot optimal actions
        optimal_actions = np.argmax(action_matrix, axis=1)
        action_names = ['Retire', 'Continue', 'Switch Sport']
        optimal_action_names = [action_names[action] for action in optimal_actions]
        
        plt.figure(figsize=(10, 6))
        colors = ['red', 'green', 'blue']
        action_colors = [colors[action] for action in optimal_actions]
        
        plt.bar(range(n_states), [1]*n_states, color=action_colors, alpha=0.7)
        plt.title('Optimal Policy by State')
        plt.xlabel('State')
        plt.ylabel('Optimal Action')
        
        # Add legend
        for i, (name, color) in enumerate(zip(action_names, colors)):
            plt.bar(0, 0, color=color, label=name, alpha=0.7)
        plt.legend()
        
        plt.xticks(range(n_states), [f'State {i}' for i in range(n_states)])
        plt.tight_layout()
        plt.savefig('optimal_policy.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_age_performance_analysis(self, data, save_path='age_performance_analysis.png'):
        """Plot age vs performance analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Age distribution
        axes[0, 0].hist(data['age'], bins=20, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Age Distribution of Athletes')
        axes[0, 0].set_xlabel('Age')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Age vs Medal Count
        age_medal_data = data.groupby('age')['total_medals_won'].mean().reset_index()
        axes[0, 1].scatter(age_medal_data['age'], age_medal_data['total_medals_won'], alpha=0.7)
        axes[0, 1].set_title('Age vs Average Medal Count')
        axes[0, 1].set_xlabel('Age')
        axes[0, 1].set_ylabel('Average Medal Count')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Age vs Career Length
        age_career_data = data.groupby('age')['total_olympics_attended'].mean().reset_index()
        axes[1, 0].scatter(age_career_data['age'], age_career_data['total_olympics_attended'], alpha=0.7)
        axes[1, 0].set_title('Age vs Average Olympic Participations')
        axes[1, 0].set_xlabel('Age')
        axes[1, 0].set_ylabel('Average Olympic Participations')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Performance by age group
        data['age_group'] = pd.cut(data['age'], bins=[15, 20, 25, 30, 35, 45], labels=['15-20', '21-25', '26-30', '31-35', '36+'])
        age_group_performance = data.groupby('age_group')['total_medals_won'].mean()
        
        axes[1, 1].bar(age_group_performance.index, age_group_performance.values, alpha=0.7)
        axes[1, 1].set_title('Average Medal Count by Age Group')
        axes[1, 1].set_xlabel('Age Group')
        axes[1, 1].set_ylabel('Average Medal Count')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_interactive_career_simulation(self, trajectories, save_path='interactive_career.html'):
        """Create interactive career trajectory visualization"""
        # Prepare data for Plotly
        plot_data = []
        for i, traj in enumerate(trajectories[:20]):  # Limit to 20 for readability
            for step in traj:
                plot_data.append({
                    'Athlete': f'Athlete {i+1}',
                    'Year': step['year'],
                    'Action': step['action_name'],
                    'Action_Code': step['action'],
                    'State_ID': step['state_id']
                })
        
        df = pd.DataFrame(plot_data)
        
        # Create interactive plot
        fig = px.line(df, x='Year', y='Action_Code', color='Athlete',
                     title='Interactive Career Trajectories',
                     labels={'Action_Code': 'Action (0=Retire, 1=Continue, 2=Switch)'},
                     hover_data=['Action'])
        
        fig.update_layout(
            width=1000,
            height=600,
            title_font_size=16,
            showlegend=True
        )
        
        # Save as HTML
        fig.write_html(save_path)
        fig.show()
        
        print(f"Interactive visualization saved to {save_path}")
    
    def plot_state_transition_diagram(self, transition_probs, save_path='state_transitions.png'):
        """Plot state transition diagram"""
        # Create a simplified transition matrix
        states = list(transition_probs.keys())
        n_states = len(states)
        
        # Create transition matrix for action 1 (Continue) only
        transition_matrix = np.zeros((n_states, n_states))
        
        for i, state in enumerate(states):
            for action in [1]:  # Focus on Continue action
                if action in transition_probs[state]:
                    # For simplicity, assume transitions to next state
                    if i < n_states - 1:
                        transition_matrix[i][i+1] = transition_probs[state][action]
                    else:
                        transition_matrix[i][i] = transition_probs[state][action]
        
        # Create heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(transition_matrix, 
                   annot=True, 
                   fmt='.2f',
                   cmap='Blues',
                   xticklabels=[f'State {i}' for i in range(n_states)],
                   yticklabels=[f'State {i}' for i in range(n_states)])
        
        plt.title('State Transition Matrix (Continue Action)')
        plt.xlabel('Next State')
        plt.ylabel('Current State')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_comprehensive_report(self, q_rewards, trajectories, q_table, state_mapping, data, transition_probs):
        """Generate all visualizations for comprehensive report"""
        print("Generating comprehensive visualization report...")
        
        # Create all visualizations
        self.plot_training_progress(q_rewards, save_path='reports/training_progress.png')
        self.plot_career_trajectories(trajectories, save_path='reports/career_trajectories.png')
        self.plot_policy_heatmap(q_table, state_mapping, save_path='reports/policy_heatmap.png')
        self.plot_age_performance_analysis(data, save_path='reports/age_performance_analysis.png')
        self.plot_state_transition_diagram(transition_probs, save_path='reports/state_transitions.png')
        self.create_interactive_career_simulation(trajectories, save_path='reports/interactive_career.html')
        
        print("All visualizations saved to 'reports' directory")

def create_visualization_report():
    """Create complete visualization report"""
    # Load data and results
    data = pd.read_csv("windsurf_processed.csv")
    
    with open("q_learning_model.pkl", 'rb') as f:
        model_data = pickle.load(f)
    
    with open("evaluation_results.pkl", 'rb') as f:
        eval_results = pickle.load(f)
    
    # Create visualizer
    visualizer = CareerTrajectoryVisualizer()
    
    # Extract data
    q_rewards = model_data['episode_rewards']
    q_table = model_data['q_table']
    trajectories = eval_results['trajectories']['trajectories']
    
    # Create MDP for state mapping and transitions
    from mdp_formulation import OlympicMDP
    mdp = OlympicMDP(data)
    
    # Generate all visualizations
    visualizer.generate_comprehensive_report(
        q_rewards, trajectories, q_table, mdp.state_mapping, data, mdp.transition_probs
    )
    
    return visualizer

if __name__ == "__main__":
    import os
    os.makedirs('reports', exist_ok=True)
    
    visualizer = create_visualization_report()
    print("Visualization report completed!")
