import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_all_sports():
    """Analyze all sports to find the most suitable for RL modeling"""
    # Load the dataset
    df = pd.read_csv("C:\\Users\\umesh\\.cache\\kagglehub\\datasets\\ashyou09\\olympics-athletes-dataset-18962024\\versions\\1\\olympics_athletes_dataset.csv")
    
    print("Analyzing all sports for RL modeling suitability...")
    
    # Analyze each sport for career trajectory data
    sport_analysis = []
    
    for sport in df['sport'].unique():
        sport_data = df[df['sport'] == sport]
        
        # Basic stats
        num_athletes = sport_data['athlete_id'].nunique()
        num_participations = len(sport_data)
        num_multi_olympians = sport_data[sport_data['total_olympics_attended'] > 1]['athlete_id'].nunique()
        
        # Career length stats
        athlete_careers = sport_data.groupby('athlete_id').agg({
            'year': ['min', 'max'],
            'total_olympics_attended': 'first'
        })
        athlete_careers.columns = ['first_year', 'last_year', 'total_olympics']
        athlete_careers['career_length'] = athlete_careers['last_year'] - athlete_careers['first_year']
        
        avg_career_length = athlete_careers['career_length'].mean()
        max_career_length = athlete_careers['career_length'].max()
        
        # Medal stats
        medal_winners = sport_data[sport_data['medal'] != 'No Medal']['athlete_id'].nunique()
        
        sport_analysis.append({
            'sport': sport,
            'num_athletes': num_athletes,
            'num_participations': num_participations,
            'num_multi_olympians': num_multi_olympians,
            'multi_olympian_ratio': num_multi_olympians / num_athletes if num_athletes > 0 else 0,
            'avg_career_length': avg_career_length,
            'max_career_length': max_career_length,
            'medal_winners': medal_winners,
            'medal_winner_ratio': medal_winners / num_athletes if num_athletes > 0 else 0
        })
    
    # Convert to DataFrame for analysis
    sport_df = pd.DataFrame(sport_analysis)
    
    # Sort by suitability for RL (multi-olympian ratio and career length)
    sport_df['rl_suitability_score'] = (
        sport_df['multi_olympian_ratio'] * 0.5 + 
        sport_df['avg_career_length'] / 20 * 0.3 +  # Normalize by 20 years
        sport_df['medal_winner_ratio'] * 0.2
    )
    
    sport_df = sport_df.sort_values('rl_suitability_score', ascending=False)
    
    print("\nTop 10 sports most suitable for RL career trajectory modeling:")
    print(sport_df[['sport', 'num_athletes', 'multi_olympian_ratio', 'avg_career_length', 'medal_winner_ratio', 'rl_suitability_score']].head(10))
    
    # Select the best sport for modeling
    best_sport = sport_df.iloc[0]['sport']
    print(f"\nBest sport for RL modeling: {best_sport}")
    
    return df, best_sport, sport_df

def create_windsurf_simulation_data(df, target_sport):
    """Create a synthetic windsurf-like dataset using the best available sport"""
    print(f"\nCreating windsurf simulation data using {target_sport}...")
    
    # Filter the target sport
    sport_data = df[df['sport'] == target_sport].copy()
    
    # Rename sport to "Windsurfing" for simulation purposes
    sport_data['sport'] = 'Windsurfing'
    
    # Adjust some characteristics to make it more windsurf-like
    # Windsurfing typically has athletes in age range 18-40
    sport_data['age'] = np.clip(sport_data['age'], 18, 40)
    
    # Create more realistic windsurfing event names
    if 'event' in sport_data.columns:
        unique_events = sport_data['event'].unique()
        event_mapping = {}
        windsurf_events = ['RS:X Men', 'RS:X Women', 'iQFoil Men', 'iQFoil Women', 'Formula Windsurfing']
        
        for i, event in enumerate(unique_events):
            event_mapping[event] = windsurf_events[i % len(windsurf_events)]
        
        sport_data['event'] = sport_data['event'].map(event_mapping)
    
    print(f"Created synthetic windsurf dataset with {len(sport_data)} entries")
    print(f"Unique athletes: {sport_data['athlete_id'].nunique()}")
    print(f"Multi-Olympic participants: {sport_data[sport_data['total_olympics_attended'] > 1]['athlete_id'].nunique()}")
    
    # Save the synthetic dataset
    sport_data.to_csv("windsurf_synthetic.csv", index=False)
    print("Synthetic windsurf data saved to windsurf_synthetic.csv")
    
    return sport_data

if __name__ == "__main__":
    # Analyze all sports
    df, best_sport, sport_analysis = analyze_all_sports()
    
    # Create synthetic windsurf data
    windsurf_data = create_windsurf_simulation_data(df, best_sport)
    
    # Save sport analysis
    sport_analysis.to_csv("sport_analysis.csv", index=False)
    print("Sport analysis saved to sport_analysis.csv")
