#!/usr/bin/env python3
"""
Interactive Career Guidance Agent for Olympic Athletes

This module provides an interactive interface for users to explore athletic career options
and receive personalized recommendations based on the trained reinforcement learning model.
"""

import pandas as pd
import numpy as np
import pickle
import random
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from mdp_formulation import OlympicMDP, MDPEnvironment
from rl_agent import QLearningAgent

class CareerGuidanceAgent:
    """
    Interactive agent for athletic career guidance using trained RL model
    """
    
    def __init__(self):
        self.mdp = None
        self.env = None
        self.agent = None
        self.user_profile = {}
        self.career_history = []
        
        # Load trained model and data
        self._load_models()
        
        # Career advice templates
        self.advice_templates = {
            'young_promising': [
                "🌟 Great potential! At your age with good performance, consider focusing on skill development.",
                "💪 You're in the prime age range for athletic development. Consistent training could lead to Olympic success.",
                "🎯 Your profile suggests strong potential for multi-Olympic participation."
            ],
            'experienced_veteran': [
                "🏅 With your experience, consider mentoring younger athletes while continuing competition.",
                "🎖️ Your veteran status is valuable. Focus on maintaining performance and sharing knowledge.",
                "🌟 Consider transitioning to coaching or sports administration after competition."
            ],
            'retirement_candidate': [
                "🏁 It might be time to consider retirement from competition and explore other opportunities.",
                "📚 Your athletic experience can be valuable in coaching, sports management, or commentary.",
                "🎯 Consider planning your post-athletic career while enjoying your final competitions."
            ],
            'switch_sport': [
                "🔄 Your skills might transfer well to another sport. Consider exploring new athletic challenges.",
                "⚡ A sport switch could rejuvenate your athletic career and bring new opportunities.",
                "🎪 Consider sports that complement your current skill set."
            ]
        }
    
    def _load_models(self):
        """Load trained models and data"""
        try:
            # Load processed data
            self.data = pd.read_csv("windsurf_processed.csv")
            
            # Load trained agent
            with open("q_learning_model.pkl", 'rb') as f:
                model_data = pickle.load(f)
            
            # Create MDP and environment
            self.mdp = OlympicMDP(self.data)
            self.env = MDPEnvironment(self.mdp)
            
            # Create agent with loaded model
            self.agent = QLearningAgent(len(self.mdp.state_mapping), len(self.mdp.actions))
            self.agent.q_table = model_data['q_table']
            self.agent.epsilon = 0.0  # No exploration
            
            print("✅ Models loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            print("Please run the main pipeline first to generate required files.")
    
    def welcome_user(self):
        """Display welcome message and introduction"""
        print("\n" + "="*60)
        print("🏅 OLYMPIC ATHLETE CAREER GUIDANCE SYSTEM")
        print("="*60)
        print("\nWelcome! I'm your AI career guidance assistant for Olympic athletes.")
        print("Based on historical data and machine learning, I can help you:")
        print("• 📊 Analyze your athletic profile")
        print("• 🎯 Predict career trajectory options")
        print("• 💡 Provide personalized recommendations")
        print("• 📈 Simulate different career paths")
        print("\nLet's start by creating your athletic profile!")
        print("-" * 60)
    
    def collect_user_profile(self) -> Dict:
        """Collect user's athletic profile through interactive questions"""
        print("\n📋 ATHLETIC PROFILE QUESTIONNAIRE")
        print("-" * 40)
        
        profile = {}
        
        # Age
        while True:
            try:
                age = int(input("🎂 What is your current age? (15-45): "))
                if 15 <= age <= 45:
                    profile['age'] = age
                    break
                else:
                    print("⚠️  Please enter an age between 15 and 45.")
            except ValueError:
                print("⚠️  Please enter a valid number.")
        
        # Gender
        while True:
            gender = input("⚧️ What is your gender? (M/F/Other): ").upper()
            if gender in ['M', 'F', 'OTHER']:
                profile['gender'] = gender
                break
            else:
                print("⚠️  Please enter M, F, or Other.")
        
        # Olympic participation
        while True:
            try:
                olympics = int(input("🏅 How many Olympic Games have you participated in? (0-10): "))
                if 0 <= olympics <= 10:
                    profile['olympics_attended'] = olympics
                    break
                else:
                    print("⚠️  Please enter a number between 0 and 10.")
            except ValueError:
                print("⚠️  Please enter a valid number.")
        
        # Medals won
        while True:
            try:
                medals = int(input("🥇 How many Olympic medals have you won? (0-10): "))
                if 0 <= medals <= 10:
                    profile['medals_won'] = medals
                    break
                else:
                    print("⚠️  Please enter a number between 0 and 10.")
            except ValueError:
                print("⚠️  Please enter a valid number.")
        
        # Performance level
        print("\n📊 How would you rate your current performance level?")
        print("1. Beginner/Novice")
        print("2. Moderate/Club Level")
        print("3. Good/National Level")
        print("4. Elite/International Level")
        
        while True:
            try:
                performance = int(input("Enter your performance level (1-4): "))
                if 1 <= performance <= 4:
                    profile['performance_level'] = performance
                    break
                else:
                    print("⚠️  Please enter a number between 1 and 4.")
            except ValueError:
                print("⚠️  Please enter a valid number.")
        
        # Country strength (simplified)
        print("\n🌍 How would you rate your country's Olympic program?")
        print("1. Developing program")
        print("2. Moderate program")
        print("3. Strong program")
        print("4. Elite program")
        
        while True:
            try:
                country_strength = int(input("Enter country program strength (1-4): "))
                if 1 <= country_strength <= 4:
                    profile['country_strength'] = country_strength
                    break
                else:
                    print("⚠️  Please enter a number between 1 and 4.")
            except ValueError:
                print("⚠️  Please enter a valid number.")
        
        # Career goals
        print("\n🎯 What are your primary career goals?")
        print("1. Win an Olympic medal")
        print("2. Participate in multiple Olympics")
        print("3. Achieve personal best performance")
        print("4. Build a legacy in the sport")
        
        while True:
            try:
                goals = int(input("Enter your primary goal (1-4): "))
                if 1 <= goals <= 4:
                    profile['career_goals'] = goals
                    break
                else:
                    print("⚠️  Please enter a number between 1 and 4.")
            except ValueError:
                print("⚠️  Please enter a valid number.")
        
        self.user_profile = profile
        return profile
    
    def profile_to_state(self, profile: Dict) -> Tuple:
        """Convert user profile to MDP state"""
        # Discretize age
        age = profile['age']
        if age <= 20:
            age_group = 0  # Young
        elif age <= 25:
            age_group = 1  # Prime Young
        elif age <= 30:
            age_group = 2  # Prime
        elif age <= 35:
            age_group = 3  # Veteran
        else:
            age_group = 4  # Senior
        
        # Performance level (already discretized)
        performance = profile['performance_level'] - 1  # Convert to 0-3 range
        
        # Olympics attended (capped at 5)
        olympics_count = min(profile['olympics_attended'], 5)
        
        # Country strength
        country_strength = profile['country_strength'] - 1  # Convert to 0-3 range
        
        return (age_group, performance, olympics_count, country_strength)
    
    def get_agent_recommendation(self, state: Tuple) -> Dict:
        """Get career recommendation from trained agent"""
        # Find closest state in MDP
        closest_state = None
        min_distance = float('inf')
        
        for mdp_state in self.mdp.state_mapping.keys():
            # Calculate simple distance
            distance = sum(abs(a - b) for a, b in zip(state, mdp_state))
            if distance < min_distance:
                min_distance = distance
                closest_state = mdp_state
        
        if closest_state is None:
            return {"action": "unknown", "confidence": 0.0}
        
        state_id = self.mdp.get_state_id(closest_state)
        q_values = self.agent.q_table[state_id]
        best_action = np.argmax(q_values)
        confidence = q_values[best_action] - np.max(np.delete(q_values, best_action))
        
        action_names = ['Retire', 'Continue', 'Switch Sport']
        
        return {
            "action": action_names[best_action],
            "action_id": best_action,
            "confidence": confidence,
            "q_values": q_values,
            "state": closest_state
        }
    
    def generate_personalized_advice(self, profile: Dict, recommendation: Dict) -> List[str]:
        """Generate personalized career advice"""
        advice = []
        
        # Age-based advice
        if profile['age'] <= 25:
            if profile['performance_level'] >= 3:
                advice.append(random.choice(self.advice_templates['young_promising']))
            else:
                advice.append("📈 Focus on skill development and consistent training to reach your potential.")
        
        elif profile['age'] <= 35:
            if profile['olympics_attended'] >= 2:
                advice.append(random.choice(self.advice_templates['experienced_veteran']))
            else:
                advice.append("⏰ You're in your prime years. Make the most of this window!")
        
        else:
            advice.append(random.choice(self.advice_templates['retirement_candidate']))
        
        # Performance-based advice
        if profile['medals_won'] > 0:
            advice.append("🏅 Your medal success shows you have what it takes to compete at the highest level.")
        
        if profile['performance_level'] == 4:
            advice.append("🌟 As an elite athlete, consider legacy-building activities beyond competition.")
        
        # Goal-based advice
        goal_advice = {
            1: "🥇 To win a medal, focus on technical perfection and strategic competition planning.",
            2: "🔄 For multiple Olympics, prioritize injury prevention and long-term development.",
            3: "📈 Personal bests come from consistent training and smart recovery.",
            4: "🏛️ Building a legacy involves mentoring, sports advocacy, and giving back."
        }
        
        advice.append(goal_advice.get(profile['career_goals'], "🎯 Stay focused on your goals and train smart!"))
        
        # Action-specific advice
        if recommendation['action'] == 'Retire':
            advice.append(random.choice(self.advice_templates['retirement_candidate']))
        elif recommendation['action'] == 'Switch Sport':
            advice.append(random.choice(self.advice_templates['switch_sport']))
        
        return advice
    
    def simulate_career_path(self, profile: Dict, years: int = 5) -> List[Dict]:
        """Simulate career path based on current profile"""
        state = self.profile_to_state(profile)
        simulation = []
        
        current_state = state
        for year in range(years):
            # Get recommendation
            rec = self.get_agent_recommendation(current_state)
            
            # Record year data
            year_data = {
                'year': year + 1,
                'state': current_state,
                'recommendation': rec['action'],
                'confidence': rec['confidence']
            }
            simulation.append(year_data)
            
            # Simulate state transition
            if rec['action_id'] == 0:  # Retire
                break
            elif rec['action_id'] == 1:  # Continue
                # Age progression
                age_group, performance, olympics, country = current_state
                age_group = min(age_group + 1, 4)
                olympics = min(olympics + 1, 5)
                current_state = (age_group, performance, olympics, country)
            else:  # Switch Sport
                # Reset performance but keep age
                age_group, _, olympics, country = current_state
                current_state = (age_group, 0, olympics, country)
        
        return simulation
    
    def display_recommendations(self, profile: Dict, recommendation: Dict, advice: List[str]):
        """Display career recommendations and advice"""
        print("\n" + "="*60)
        print("🎯 YOUR PERSONALIZED CAREER RECOMMENDATIONS")
        print("="*60)
        
        # Profile summary
        print(f"\n📊 Profile Summary:")
        print(f"   Age: {profile['age']} years")
        print(f"   Olympics Attended: {profile['olympics_attended']}")
        print(f"   Medals Won: {profile['medals_won']}")
        print(f"   Performance Level: {profile['performance_level']}/4")
        
        # Agent recommendation
        print(f"\n🤖 AI Recommendation:")
        print(f"   Action: {recommendation['action']}")
        print(f"   Confidence: {recommendation['confidence']:.2f}")
        
        # Personalized advice
        print(f"\n💡 Personalized Advice:")
        for i, tip in enumerate(advice, 1):
            print(f"   {i}. {tip}")
        
        # Q-values breakdown
        print(f"\n📈 Decision Analysis:")
        action_names = ['Retire', 'Continue', 'Switch Sport']
        for i, (name, q_val) in enumerate(zip(action_names, recommendation['q_values'])):
            bar = "█" * int(q_val * 10)
            print(f"   {name}: {bar} ({q_val:.2f})")
    
    def display_career_simulation(self, simulation: List[Dict]):
        """Display career path simulation"""
        print("\n" + "="*60)
        print("📊 CAREER PATH SIMULATION")
        print("="*60)
        
        for year_data in simulation:
            print(f"\nYear {year_data['year']}:")
            print(f"   Recommendation: {year_data['recommendation']}")
            print(f"   Confidence: {year_data['confidence']:.2f}")
            
            if year_data['recommendation'] == 'Retire':
                print("   → Career path ends here")
                break
    
    def interactive_menu(self):
        """Main interactive menu"""
        while True:
            print("\n" + "="*60)
            print("🏅 CAREER GUIDANCE MENU")
            print("="*60)
            print("1. 📋 Create/Update Athletic Profile")
            print("2. 🎯 Get Career Recommendation")
            print("3. 📊 Simulate Career Path")
            print("4. 📈 View Profile Analysis")
            print("5. 🎮 Career Scenario Explorer")
            print("6. ❓ Help & Information")
            print("7. 🚪 Exit")
            print("-" * 60)
            
            choice = input("Enter your choice (1-7): ").strip()
            
            if choice == '1':
                self.collect_user_profile()
                print("✅ Profile updated successfully!")
            
            elif choice == '2':
                if not self.user_profile:
                    print("⚠️  Please create a profile first (Option 1).")
                    continue
                
                state = self.profile_to_state(self.user_profile)
                recommendation = self.get_agent_recommendation(state)
                advice = self.generate_personalized_advice(self.user_profile, recommendation)
                self.display_recommendations(self.user_profile, recommendation, advice)
            
            elif choice == '3':
                if not self.user_profile:
                    print("⚠️  Please create a profile first (Option 1).")
                    continue
                
                print("📊 Simulating your career path for the next 5 years...")
                simulation = self.simulate_career_path(self.user_profile)
                self.display_career_simulation(simulation)
            
            elif choice == '4':
                if not self.user_profile:
                    print("⚠️  Please create a profile first (Option 1).")
                    continue
                
                self.display_profile_analysis()
            
            elif choice == '5':
                self.career_scenario_explorer()
            
            elif choice == '6':
                self.display_help()
            
            elif choice == '7':
                print("\n👋 Thank you for using the Olympic Career Guidance System!")
                print("🏅 Best wishes for your athletic journey!")
                break
            
            else:
                print("⚠️  Invalid choice. Please enter a number between 1 and 7.")
    
    def display_profile_analysis(self):
        """Display detailed profile analysis"""
        profile = self.user_profile
        
        print("\n" + "="*60)
        print("📊 DETAILED PROFILE ANALYSIS")
        print("="*60)
        
        # Age analysis
        age = profile['age']
        if age <= 20:
            age_analysis = "You're in the optimal age for skill development"
            age_potential = "High potential for growth"
        elif age <= 25:
            age_analysis = "You're entering your prime athletic years"
            age_potential = "Peak performance approaching"
        elif age <= 30:
            age_analysis = "You're in your prime athletic years"
            age_potential = "Maintain peak performance"
        elif age <= 35:
            age_analysis = "You're a veteran athlete with valuable experience"
            age_potential = "Experience is your advantage"
        else:
            age_analysis = "You're in the veteran stage of your career"
            age_potential = "Consider legacy and transition"
        
        print(f"\n🎂 Age Analysis:")
        print(f"   {age_analysis}")
        print(f"   Potential: {age_potential}")
        
        # Performance analysis
        performance = profile['performance_level']
        medals = profile['medals_won']
        olympics = profile['olympics_attended']
        
        print(f"\n🏅 Performance Analysis:")
        print(f"   Skill Level: {performance}/4")
        print(f"   Olympic Experience: {olympics} games")
        print(f"   Medal Success: {medals} medals")
        
        if medals > 0 and olympics > 0:
            medal_rate = medals / olympics
            print(f"   Medal Rate: {medal_rate:.2f} medals per Olympics")
            if medal_rate > 0.5:
                print("   🌟 Excellent medal conversion rate!")
        
        # Career potential
        print(f"\n🎯 Career Potential:")
        if age <= 25 and performance >= 3:
            print("   🌟 High potential for multi-Olympic success")
        elif age <= 30 and olympics >= 1:
            print("   💪 Strong foundation for continued success")
        elif medals > 0:
            print("   🏅 Proven ability to win at highest level")
        else:
            print("   📈 Focus on development and consistency")
    
    def career_scenario_explorer(self):
        """Explore different career scenarios"""
        print("\n" + "="*60)
        print("🎮 CAREER SCENARIO EXPLORER")
        print("="*60)
        print("Explore how different factors affect career recommendations!")
        
        scenarios = [
            {"name": "Young Promising Athlete", "age": 18, "performance": 3, "olympics": 0, "medals": 0},
            {"name": "Elite Veteran", "age": 32, "performance": 4, "olympics": 3, "medals": 2},
            {"name": "Late Bloomer", "age": 28, "performance": 2, "olympics": 1, "medals": 0},
            {"name": "Multiple Medalist", "age": 30, "performance": 4, "olympics": 4, "medals": 5},
            {"name": "Developing Athlete", "age": 22, "performance": 2, "olympics": 1, "medals": 0}
        ]
        
        print("\nSelect a scenario to explore:")
        for i, scenario in enumerate(scenarios, 1):
            print(f"{i}. {scenario['name']}")
        
        while True:
            try:
                choice = int(input("Enter scenario number (1-5): "))
                if 1 <= choice <= 5:
                    scenario = scenarios[choice - 1]
                    break
                else:
                    print("⚠️  Please enter a number between 1 and 5.")
            except ValueError:
                print("⚠️  Please enter a valid number.")
        
        # Analyze scenario
        print(f"\n🎭 Scenario: {scenario['name']}")
        print(f"   Age: {scenario['age']}")
        print(f"   Performance: {scenario['performance']}/4")
        print(f"   Olympics: {scenario['olympics']}")
        print(f"   Medals: {scenario['medals']}")
        
        # Get recommendation
        state = self.profile_to_state(scenario)
        recommendation = self.get_agent_recommendation(state)
        
        print(f"\n🤖 AI Recommendation for this scenario:")
        print(f"   Action: {recommendation['action']}")
        print(f"   Confidence: {recommendation['confidence']:.2f}")
        
        # Simulate career
        print(f"\n📊 Career Simulation:")
        simulation = self.simulate_career_path(scenario)
        for year_data in simulation[:3]:  # Show first 3 years
            print(f"   Year {year_data['year']}: {year_data['recommendation']}")
    
    def display_help(self):
        """Display help information"""
        print("\n" + "="*60)
        print("❓ HELP & INFORMATION")
        print("="*60)
        
        print("\n🤖 ABOUT THIS SYSTEM:")
        print("This career guidance system uses machine learning trained on")
        print("historical Olympic data to provide personalized career advice.")
        
        print("\n🎯 HOW IT WORKS:")
        print("1. You provide your athletic profile")
        print("2. The AI analyzes your situation using learned patterns")
        print("3. You receive personalized recommendations")
        print("4. Explore different career scenarios and simulations")
        
        print("\n📊 RECOMMENDATION TYPES:")
        print("• Continue: Keep training and competing")
        print("• Retire: Consider retirement from competition")
        print("• Switch Sport: Explore opportunities in other sports")
        
        print("\n💡 TIPS FOR BEST RESULTS:")
        print("• Be honest and accurate in your profile")
        print("• Consider multiple scenarios before deciding")
        print("• Use the simulations to explore different paths")
        print("• Remember: This is guidance, not a definitive prediction")
        
        print("\n🏅 SPORTS PSYCHOLOGY INSIGHTS:")
        print("• Career decisions should consider physical and mental health")
        print("• Having a post-athletic plan is important")
        print("• Consult with coaches, family, and sports professionals")
        print("• Your personal values and goals matter most")
    
    def start(self):
        """Start the interactive agent"""
        self.welcome_user()
        self.interactive_menu()

def main():
    """Main function to start the interactive agent"""
    try:
        agent = CareerGuidanceAgent()
        agent.start()
    except KeyboardInterrupt:
        print("\n\n👋 Thank you for using the Olympic Career Guidance System!")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        print("Please ensure all required files are generated by running the main pipeline first.")

if __name__ == "__main__":
    main()
