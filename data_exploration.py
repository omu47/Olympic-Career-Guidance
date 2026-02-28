import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

def load_and_explore_dataset():
    """Load and explore the Olympics dataset"""
    # Load the dataset
    df = pd.read_csv("C:\\Users\\umesh\\.cache\\kagglehub\\datasets\\ashyou09\\olympics-athletes-dataset-18962024\\versions\\1\\olympics_athletes_dataset.csv")
    
    print("Dataset shape:", df.shape)
    print("\nColumns:", list(df.columns))
    
    # Check for windsurf/sailing related sports
    print("\nUnique sports:")
    sports = df['sport'].unique()
    print(sports)
    
    # Look for windsurf, sailing, or related sports
    windsurf_keywords = ['windsurf', 'sailing', 'surf', 'board']
    relevant_sports = []
    
    for sport in sports:
        sport_lower = str(sport).lower()
        if any(keyword in sport_lower for keyword in windsurf_keywords):
            relevant_sports.append(sport)
    
    print(f"\nSports related to windsurfing: {relevant_sports}")
    
    # Filter for relevant sports
    if relevant_sports:
        windsurf_df = df[df['sport'].isin(relevant_sports)]
    else:
        # If no exact matches, let's check all sports manually
        print("\nAll sports (checking manually):")
        for i, sport in enumerate(sports):
            print(f"{i+1}. {sport}")
        
        # Let's also try a broader search
        windsurf_df = df[df['sport'].str.contains('Sailing|Windsurf', case=False, na=False)]
    
    print(f"\nWindsurf/Sailing athletes: {len(windsurf_df)}")
    
    if len(windsurf_df) > 0:
        print("\nWindsurf/Sailing data sample:")
        print(windsurf_df.head())
        
        print("\nUnique events in windsurfing:")
        events = windsurf_df['event'].unique()
        for event in events:
            print(f"- {event}")
        
        print("\nCountries represented:")
        countries = windsurf_df['country_name'].value_counts()
        print(countries.head(10))
        
        print("\nAge distribution:")
        print(windsurf_df['age'].describe())
        
        print("\nMedal distribution:")
        medal_counts = windsurf_df['medal'].value_counts()
        print(medal_counts)
        
        print("\nParticipation years:")
        years = sorted(windsurf_df['year'].unique())
        print(years)
    
    return df, windsurf_df

def analyze_career_trajectories(windsurf_df):
    """Analyze career trajectories of windsurf athletes"""
    if len(windsurf_df) == 0:
        print("No windsurf data available for analysis")
        return None
    
    # Group by athlete to analyze careers
    athlete_careers = windsurf_df.groupby('athlete_id').agg({
        'athlete_name': 'first',
        'age': ['min', 'max', 'count'],
        'year': ['min', 'max', 'count'],
        'medal': lambda x: sum(x != 'No Medal'),
        'total_olympics_attended': 'first',
        'total_medals_won': 'first',
        'country_name': 'first'
    }).round(2)
    
    # Flatten column names
    athlete_careers.columns = ['name', 'age_first', 'age_last', 'age_entries', 
                              'year_first', 'year_last', 'year_entries',
                              'medals_won', 'total_olympics', 'total_medals', 'country']
    
    # Calculate career length
    athlete_careers['career_length'] = athlete_careers['year_last'] - athlete_careers['year_first']
    
    # Identify multi-Olympic participants
    athlete_careers['multi_olympian'] = athlete_careers['total_olympics'] > 1
    
    print("\nCareer Trajectory Analysis:")
    print(f"Total unique athletes: {len(athlete_careers)}")
    print(f"Multi-Olympic participants: {athlete_careers['multi_olympian'].sum()}")
    print(f"Single-Olympic participants: {(athlete_careers['multi_olympian'] == False).sum()}")
    
    print("\nCareer statistics:")
    print(athlete_careers[['career_length', 'total_olympics', 'total_medals']].describe())
    
    return athlete_careers

if __name__ == "__main__":
    # Load and explore the dataset
    df, windsurf_df = load_and_explore_dataset()
    
    # Analyze career trajectories
    if windsurf_df is not None and len(windsurf_df) > 0:
        careers = analyze_career_trajectories(windsurf_df)
        
        # Save the filtered data
        windsurf_df.to_csv("windsurf_athletes.csv", index=False)
        if careers is not None:
            careers.to_csv("windsurf_careers.csv")
        
        print("\nData saved to windsurf_athletes.csv and windsurf_careers.csv")
    else:
        print("No windsurf data found. Checking for sailing data...")
        # Let's check if there's sailing data under a different name
        sailing_sports = df[df['sport'].str.contains('Sailing', case=False, na=False)]
        if len(sailing_sports) > 0:
            print(f"Found {len(sailing_sports)} sailing entries")
            sailing_sports.to_csv("sailing_athletes.csv", index=False)
        else:
            print("No sailing or windsurf data found in the dataset")
