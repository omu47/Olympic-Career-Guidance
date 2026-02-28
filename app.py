#!/usr/bin/env python3
"""
Web Application for Olympic Athlete Career Trajectory Modeling

Flask web application that provides an interactive web interface for the
career guidance agent and model visualization.
"""

from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import pickle
import json
import os
import sys
from datetime import datetime
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import seaborn as sns

# Add project modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from interactive_agent import CareerGuidanceAgent
from visualization import CareerTrajectoryVisualizer

app = Flask(__name__)
app.config['SECRET_KEY'] = 'olympic-career-guidance-2026'

# Global variables
agent = None
visualizer = None
model_loaded = False

def load_models():
    """Load trained models and initialize agents"""
    global agent, visualizer, model_loaded
    try:
        agent = CareerGuidanceAgent()
        visualizer = CareerTrajectoryVisualizer()
        model_loaded = True
        print("✅ Models loaded successfully for web app!")
        return True
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return False

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html')

@app.route('/profile')
def profile():
    """Profile creation page"""
    return render_template('profile.html')

@app.route('/recommendation')
def recommendation():
    """Recommendation page"""
    return render_template('recommendation.html')

@app.route('/simulation')
def simulation():
    """Career simulation page"""
    return render_template('simulation.html')

@app.route('/analysis')
def analysis():
    """Analysis page"""
    return render_template('analysis.html')

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/api/create_profile', methods=['POST'])
def api_create_profile():
    """API endpoint to create athlete profile"""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['age', 'gender', 'olympics_attended', 'medals_won', 
                          'performance_level', 'country_strength', 'career_goals']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Store profile in session (in production, use database)
        profile = {
            'age': int(data['age']),
            'gender': data['gender'],
            'olympics_attended': int(data['olympics_attended']),
            'medals_won': int(data['medals_won']),
            'performance_level': int(data['performance_level']),
            'country_strength': int(data['country_strength']),
            'career_goals': int(data['career_goals']),
            'created_at': datetime.now().isoformat()
        }
        
        return jsonify({
            'success': True,
            'profile': profile,
            'message': 'Profile created successfully!'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/get_recommendation', methods=['POST'])
def api_get_recommendation():
    """API endpoint to get career recommendation"""
    try:
        if not model_loaded:
            if not load_models():
                return jsonify({'error': 'Models not available'}), 500
        
        data = request.get_json()
        profile = data['profile']
        
        # Get recommendation from agent
        state = agent.profile_to_state(profile)
        recommendation = agent.get_agent_recommendation(state)
        advice = agent.generate_personalized_advice(profile, recommendation)
        
        return jsonify({
            'success': True,
            'recommendation': {
                'action': recommendation['action'],
                'confidence': round(recommendation['confidence'], 3),
                'q_values': [round(q, 3) for q in recommendation['q_values']],
                'advice': advice
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/simulate_career', methods=['POST'])
def api_simulate_career():
    """API endpoint to simulate career path"""
    try:
        if not model_loaded:
            if not load_models():
                return jsonify({'error': 'Models not available'}), 500
        
        data = request.get_json()
        profile = data['profile']
        years = data.get('years', 5)
        
        # Simulate career path
        simulation = agent.simulate_career_path(profile, years)
        
        # Format for frontend
        formatted_simulation = []
        for year_data in simulation:
            formatted_simulation.append({
                'year': year_data['year'],
                'recommendation': year_data['recommendation'],
                'confidence': round(year_data['confidence'], 3)
            })
        
        return jsonify({
            'success': True,
            'simulation': formatted_simulation
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analyze_profile', methods=['POST'])
def api_analyze_profile():
    """API endpoint for detailed profile analysis"""
    try:
        data = request.get_json()
        profile = data['profile']
        
        analysis = {}
        
        # Age analysis
        age = profile['age']
        if age <= 20:
            analysis['age_category'] = 'Developing'
            analysis['age_potential'] = 'High potential for growth'
        elif age <= 25:
            analysis['age_category'] = 'Prime Young'
            analysis['age_potential'] = 'Peak performance approaching'
        elif age <= 30:
            analysis['age_category'] = 'Prime'
            analysis['age_potential'] = 'Maintain peak performance'
        elif age <= 35:
            analysis['age_category'] = 'Veteran'
            analysis['age_potential'] = 'Experience is your advantage'
        else:
            analysis['age_category'] = 'Senior'
            analysis['age_potential'] = 'Consider legacy and transition'
        
        # Performance analysis
        performance = profile['performance_level']
        medals = profile['medals_won']
        olympics = profile['olympics_attended']
        
        analysis['performance_level'] = f"{performance}/4"
        analysis['olympic_experience'] = f"{olympics} games"
        analysis['medal_success'] = f"{medals} medals"
        
        if medals > 0 and olympics > 0:
            medal_rate = medals / olympics
            analysis['medal_rate'] = f"{medal_rate:.2f} medals per Olympics"
        
        # Career potential
        potential_factors = []
        if age <= 25 and performance >= 3:
            potential_factors.append("High potential for multi-Olympic success")
        if age <= 30 and olympics >= 1:
            potential_factors.append("Strong foundation for continued success")
        if medals > 0:
            potential_factors.append("Proven ability to win at highest level")
        
        analysis['career_potential'] = potential_factors if potential_factors else ["Focus on development and consistency"]
        
        return jsonify({
            'success': True,
            'analysis': analysis
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/explore_scenarios')
def api_explore_scenarios():
    """API endpoint to explore predefined scenarios"""
    try:
        if not model_loaded:
            if not load_models():
                return jsonify({'error': 'Models not available'}), 500
        
        scenarios = [
            {
                "name": "Young Promising Athlete",
                "description": "19-year-old with high potential",
                "profile": {
                    'age': 19, 'gender': 'F', 'olympics_attended': 0, 'medals_won': 0,
                    'performance_level': 3, 'country_strength': 3, 'career_goals': 2
                }
            },
            {
                "name": "Elite Veteran",
                "description": "32-year-old multiple medalist",
                "profile": {
                    'age': 32, 'gender': 'M', 'olympics_attended': 3, 'medals_won': 2,
                    'performance_level': 4, 'country_strength': 4, 'career_goals': 1
                }
            },
            {
                "name": "Late Bloomer",
                "description": "28-year-old finding their stride",
                "profile": {
                    'age': 28, 'gender': 'F', 'olympics_attended': 1, 'medals_won': 0,
                    'performance_level': 2, 'country_strength': 2, 'career_goals': 3
                }
            },
            {
                "name": "Multiple Medalist",
                "description": "30-year-old with extensive success",
                "profile": {
                    'age': 30, 'gender': 'M', 'olympics_attended': 4, 'medals_won': 5,
                    'performance_level': 4, 'country_strength': 3, 'career_goals': 4
                }
            }
        ]
        
        # Analyze each scenario
        for scenario in scenarios:
            state = agent.profile_to_state(scenario['profile'])
            recommendation = agent.get_agent_recommendation(state)
            scenario['recommendation'] = {
                'action': recommendation['action'],
                'confidence': round(recommendation['confidence'], 3)
            }
        
        return jsonify({
            'success': True,
            'scenarios': scenarios
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate_chart', methods=['POST'])
def api_generate_chart():
    """API endpoint to generate charts"""
    try:
        data = request.get_json()
        chart_type = data.get('type', 'career_simulation')
        profile = data.get('profile')
        
        if not model_loaded:
            if not load_models():
                return jsonify({'error': 'Models not available'}), 500
        
        plt.figure(figsize=(10, 6))
        
        if chart_type == 'career_simulation':
            # Generate career simulation chart
            simulation = agent.simulate_career_path(profile, 5)
            
            years = [s['year'] for s in simulation]
            actions = [s['recommendation'] for s in simulation]
            confidences = [s['confidence'] for s in simulation]
            
            # Create bar chart
            colors = {'Retire': 'red', 'Continue': 'green', 'Switch Sport': 'blue'}
            bar_colors = [colors.get(action, 'gray') for action in actions]
            
            plt.bar(years, confidences, color=bar_colors, alpha=0.7)
            plt.xlabel('Career Year')
            plt.ylabel('Confidence')
            plt.title('Career Path Simulation')
            plt.grid(True, alpha=0.3)
            
            # Add legend
            for action, color in colors.items():
                if action in actions:
                    plt.bar(0, 0, color=color, label=action, alpha=0.7)
            plt.legend()
        
        elif chart_type == 'decision_analysis':
            # Generate decision analysis chart
            state = agent.profile_to_state(profile)
            recommendation = agent.get_agent_recommendation(state)
            
            actions = ['Retire', 'Continue', 'Switch Sport']
            q_values = recommendation['q_values']
            
            plt.bar(actions, q_values, color=['red', 'green', 'blue'], alpha=0.7)
            plt.ylabel('Q-Value')
            plt.title('Decision Analysis')
            plt.grid(True, alpha=0.3)
        
        # Save chart to base64
        img_buffer = BytesIO()
        plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
        plt.close()
        
        return jsonify({
            'success': True,
            'chart': f'data:image/png;base64,{img_base64}'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model_info')
def api_model_info():
    """API endpoint to get model information"""
    try:
        # Load evaluation results if available
        eval_results = {}
        try:
            with open('evaluation_results.pkl', 'rb') as f:
                eval_results = pickle.load(f)
        except:
            pass
        
        model_info = {
            'model_type': 'Q-Learning',
            'states': 15,
            'actions': 3,
            'training_episodes': 500,
            'dataset_size': 269,
            'accuracy': eval_results.get('continuation', {}).get('accuracy', 'N/A'),
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return jsonify({
            'success': True,
            'model_info': model_info
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    # Load models on startup
    print("🏅 Starting Olympic Career Guidance Web Application...")
    load_models()
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)
