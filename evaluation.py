import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle
from rl_agent import QLearningAgent
from mdp_formulation import OlympicMDP, MDPEnvironment

class CareerTrajectoryEvaluator:
    """
    Evaluate RL agent performance on career trajectory prediction
    """
    
    def __init__(self, agent, mdp, env):
        self.agent = agent
        self.mdp = mdp
        self.env = env
        self.evaluation_results = {}
    
    def predict_career_continuation(self, num_episodes=100):
        """Predict whether athletes will continue to next Olympics"""
        print("Evaluating career continuation prediction...")
        
        predictions = []
        actual_continuations = []
        
        for episode in range(num_episodes):
            # Start from random state
            state = self.env.reset()
            state_id = self.env.get_state_id()
            
            # Get agent's action (0=retire, 1=continue, 2=switch)
            action = self.agent.get_action(state_id, training=False)
            
            # Predict continuation (action 1 or 2 means continue)
            predicted_continuation = 1 if action in [1, 2] else 0
            predictions.append(predicted_continuation)
            
            # Get actual continuation from environment
            next_state, reward, done = self.env.step(action)
            actual_continuation = 0 if done else 1
            actual_continuations.append(actual_continuation)
        
        # Calculate metrics
        accuracy = accuracy_score(actual_continuations, predictions)
        precision = precision_score(actual_continuations, predictions, average='binary', zero_division=0)
        recall = recall_score(actual_continuations, predictions, average='binary', zero_division=0)
        f1 = f1_score(actual_continuations, predictions, average='binary', zero_division=0)
        
        self.evaluation_results['continuation'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': predictions,
            'actual': actual_continuations
        }
        
        print(f"Career Continuation Prediction:")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")
        print(f"F1-Score: {f1:.3f}")
        
        return self.evaluation_results['continuation']
    
    def simulate_career_trajectories(self, num_athletes=50, max_career_length=10):
        """Simulate complete career trajectories for multiple athletes"""
        print(f"Simulating {num_athletes} career trajectories...")
        
        trajectories = []
        
        for athlete_id in range(num_athletes):
            trajectory = []
            state = self.env.reset()
            state_id = self.env.get_state_id()
            
            for year in range(max_career_length):
                # Get agent's action
                action = self.agent.get_action(state_id, training=False)
                
                # Record current state and action
                trajectory.append({
                    'athlete_id': athlete_id,
                    'year': year,
                    'state': state,
                    'state_id': state_id,
                    'action': action,
                    'action_name': ['Retire', 'Continue', 'Switch Sport'][action]
                })
                
                # Take action
                next_state, reward, done = self.env.step(action)
                
                if done:
                    break
                
                state = next_state
                state_id = self.env.get_state_id()
            
            trajectories.append(trajectory)
        
        # Analyze trajectories
        career_lengths = [len(t) for t in trajectories]
        multi_olympians = sum(1 for length in career_lengths if length > 1)
        
        print(f"Simulation Results:")
        print(f"Average career length: {np.mean(career_lengths):.2f} years")
        print(f"Multi-Olympic athletes: {multi_olympians}/{num_athletes} ({multi_olympians/num_athletes:.1%})")
        
        self.evaluation_results['trajectories'] = {
            'trajectories': trajectories,
            'career_lengths': career_lengths,
            'multi_olympian_ratio': multi_olympians / num_athletes,
            'avg_career_length': np.mean(career_lengths)
        }
        
        return self.evaluation_results['trajectories']
    
    def compare_with_historical_data(self, historical_data):
        """Compare simulated trajectories with historical data"""
        print("Comparing with historical data...")
        
        # Get historical career statistics
        historical_careers = historical_data.groupby('athlete_id').agg({
            'year': ['min', 'max', 'count'],
            'total_olympics_attended': 'first',
            'total_medals_won': 'first'
        })
        
        historical_careers.columns = ['first_year', 'last_year', 'participations', 'total_olympics', 'total_medals']
        historical_careers['career_length'] = historical_careers['last_year'] - historical_careers['first_year']
        
        # Get simulated career statistics
        if 'trajectories' not in self.evaluation_results:
            self.simulate_career_trajectories()
        
        sim_lengths = self.evaluation_results['trajectories']['career_lengths']
        
        # Compare statistics
        comparison = {
            'historical_avg_career_length': historical_careers['career_length'].mean(),
            'simulated_avg_career_length': np.mean(sim_lengths),
            'historical_multi_olympian_ratio': (historical_careers['total_olympics'] > 1).mean(),
            'simulated_multi_olympian_ratio': self.evaluation_results['trajectories']['multi_olympian_ratio']
        }
        
        print(f"Historical vs Simulated Comparison:")
        print(f"Avg Career Length - Historical: {comparison['historical_avg_career_length']:.2f}, Simulated: {comparison['simulated_avg_career_length']:.2f}")
        print(f"Multi-Olympian Ratio - Historical: {comparison['historical_multi_olympian_ratio']:.3f}, Simulated: {comparison['simulated_multi_olympian_ratio']:.3f}")
        
        self.evaluation_results['comparison'] = comparison
        return comparison
    
    def analyze_policy_patterns(self):
        """Analyze the learned policy patterns"""
        print("Analyzing learned policy patterns...")
        
        # Analyze Q-values for each state
        policy_analysis = {}
        
        for state_tuple, state_id in self.mdp.state_mapping.items():
            q_values = self.agent.q_table[state_id]
            best_action = np.argmax(q_values)
            
            policy_analysis[state_tuple] = {
                'state_id': state_id,
                'q_values': q_values,
                'best_action': best_action,
                'best_action_name': ['Retire', 'Continue', 'Switch Sport'][best_action],
                'confidence': q_values[best_action] - np.max(np.delete(q_values, best_action))
            }
        
        # Summarize policy patterns
        action_counts = {'Retire': 0, 'Continue': 0, 'Switch Sport': 0}
        confidence_scores = []
        
        for state_info in policy_analysis.values():
            action_name = state_info['best_action_name']
            action_counts[action_name] += 1
            confidence_scores.append(state_info['confidence'])
        
        print(f"Policy Summary:")
        for action, count in action_counts.items():
            print(f"{action}: {count}/{len(policy_analysis)} states ({count/len(policy_analysis):.1%})")
        print(f"Average policy confidence: {np.mean(confidence_scores):.3f}")
        
        self.evaluation_results['policy'] = {
            'policy_analysis': policy_analysis,
            'action_counts': action_counts,
            'avg_confidence': np.mean(confidence_scores)
        }
        
        return self.evaluation_results['policy']
    
    def generate_evaluation_report(self):
        """Generate comprehensive evaluation report"""
        print("\n" + "="*50)
        print("COMPREHENSIVE EVALUATION REPORT")
        print("="*50)
        
        if 'continuation' in self.evaluation_results:
            print("\n1. Career Continuation Prediction:")
            cont = self.evaluation_results['continuation']
            print(f"   Accuracy: {cont['accuracy']:.3f}")
            print(f"   Precision: {cont['precision']:.3f}")
            print(f"   Recall: {cont['recall']:.3f}")
            print(f"   F1-Score: {cont['f1_score']:.3f}")
        
        if 'trajectories' in self.evaluation_results:
            print("\n2. Career Trajectory Simulation:")
            traj = self.evaluation_results['trajectories']
            print(f"   Average Career Length: {traj['avg_career_length']:.2f} years")
            print(f"   Multi-Olympian Ratio: {traj['multi_olympian_ratio']:.3f}")
        
        if 'comparison' in self.evaluation_results:
            print("\n3. Historical Comparison:")
            comp = self.evaluation_results['comparison']
            print(f"   Career Length Error: {abs(comp['historical_avg_career_length'] - comp['simulated_avg_career_length']):.2f} years")
            print(f"   Multi-Olympian Error: {abs(comp['historical_multi_olympian_ratio'] - comp['simulated_multi_olympian_ratio']):.3f}")
        
        if 'policy' in self.evaluation_results:
            print("\n4. Policy Analysis:")
            policy = self.evaluation_results['policy']
            print(f"   Average Confidence: {policy['avg_confidence']:.3f}")
            print("   Action Distribution:")
            total_states = sum(policy['action_counts'].values())
            for action, count in policy['action_counts'].items():
                print(f"     {action}: {count/total_states:.1%}")
        
        return self.evaluation_results

def run_comprehensive_evaluation():
    """Run comprehensive evaluation of the trained agent"""
    # Load data and models
    data = pd.read_csv("windsurf_processed.csv")
    
    # Load trained agent
    with open("q_learning_model.pkl", 'rb') as f:
        model_data = pickle.load(f)
    
    # Create MDP and environment
    mdp = OlympicMDP(data)
    env = MDPEnvironment(mdp)
    
    # Create agent with loaded model
    agent = QLearningAgent(len(mdp.state_mapping), len(mdp.actions))
    agent.q_table = model_data['q_table']
    agent.epsilon = 0.0  # No exploration during evaluation
    
    # Create evaluator
    evaluator = CareerTrajectoryEvaluator(agent, mdp, env)
    
    # Run evaluations
    evaluator.predict_career_continuation(num_episodes=100)
    evaluator.simulate_career_trajectories(num_athletes=100, max_career_length=10)
    evaluator.compare_with_historical_data(data)
    evaluator.analyze_policy_patterns()
    
    # Generate report
    report = evaluator.generate_evaluation_report()
    
    # Save evaluation results
    with open("evaluation_results.pkl", 'wb') as f:
        pickle.dump(report, f)
    
    print(f"\nEvaluation results saved to evaluation_results.pkl")
    return evaluator, report

if __name__ == "__main__":
    evaluator, report = run_comprehensive_evaluation()
