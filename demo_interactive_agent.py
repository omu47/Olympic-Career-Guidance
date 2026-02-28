#!/usr/bin/env python3
"""
Demo script for the Interactive Career Guidance Agent

This script demonstrates the capabilities of the interactive agent
with predefined athlete profiles.
"""

from interactive_agent import CareerGuidanceAgent
import pandas as pd

def demo_agent():
    """Demonstrate the interactive agent with sample profiles"""
    print("🏅 OLYMPIC CAREER GUIDANCE AGENT - DEMO")
    print("=" * 60)
    
    # Initialize agent
    agent = CareerGuidanceAgent()
    
    # Sample athlete profiles
    sample_profiles = [
        {
            "name": "Young Promising Athlete",
            "profile": {
                'age': 19,
                'gender': 'F',
                'olympics_attended': 0,
                'medals_won': 0,
                'performance_level': 3,
                'country_strength': 3,
                'career_goals': 2
            }
        },
        {
            "name": "Experienced Olympic Medalist",
            "profile": {
                'age': 28,
                'gender': 'M',
                'olympics_attended': 2,
                'medals_won': 2,
                'performance_level': 4,
                'country_strength': 4,
                'career_goals': 1
            }
        },
        {
            "name": "Veteran Athlete",
            "profile": {
                'age': 35,
                'gender': 'F',
                'olympics_attended': 3,
                'medals_won': 1,
                'performance_level': 3,
                'country_strength': 2,
                'career_goals': 4
            }
        },
        {
            "name": "Late Bloomer",
            "profile": {
                'age': 26,
                'gender': 'M',
                'olympics_attended': 1,
                'medals_won': 0,
                'performance_level': 2,
                'country_strength': 3,
                'career_goals': 3
            }
        }
    ]
    
    # Analyze each profile
    for sample in sample_profiles:
        print(f"\n🎯 ANALYZING: {sample['name']}")
        print("-" * 40)
        
        profile = sample['profile']
        
        # Get state and recommendation
        state = agent.profile_to_state(profile)
        recommendation = agent.get_agent_recommendation(state)
        advice = agent.generate_personalized_advice(profile, recommendation)
        
        # Display results
        print(f"📊 Profile: Age {profile['age']}, {profile['olympics_attended']} Olympics, {profile['medals_won']} medals")
        print(f"🤖 AI Recommendation: {recommendation['action']} (Confidence: {recommendation['confidence']:.2f})")
        print(f"💡 Key Advice: {advice[0]}")
        
        # Simulate career path
        simulation = agent.simulate_career_path(profile, years=3)
        print(f"📈 Career Outlook: ", end="")
        for i, year in enumerate(simulation):
            if i == 0:
                print(f"Year {year['year']}: {year['recommendation']}", end="")
            else:
                print(f" → Year {year['year']}: {year['recommendation']}", end="")
        print()
    
    print("\n" + "=" * 60)
    print("🎮 INTERACTIVE FEATURES AVAILABLE:")
    print("-" * 40)
    print("1. 📋 Create your personalized athletic profile")
    print("2. 🎯 Get AI-powered career recommendations")
    print("3. 📊 Simulate your career path for next 5 years")
    print("4. 📈 View detailed profile analysis")
    print("5. 🎮 Explore different career scenarios")
    print("6. ❓ Get help and sports psychology insights")
    
    print(f"\n🚀 To start the full interactive experience:")
    print(f"   python interactive_agent.py")
    print(f"   or")
    print(f"   python main.py --step interactive")
    
    print("\n🏅 Demo completed! The agent is ready for personal use.")

if __name__ == "__main__":
    demo_agent()
