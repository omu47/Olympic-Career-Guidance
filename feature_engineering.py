import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle

class FeatureEngineer:
    def __init__(self):
        self.encoders = {}
        self.scalers = {}
        
    def load_data(self):
        """Load the synthetic windsurf dataset"""
        df = pd.read_csv("windsurf_synthetic.csv")
        print(f"Loaded dataset with {len(df)} entries")
        return df
    
    def extract_features(self, df):
        """Extract relevant features for RL modeling"""
        print("Extracting features...")
        
        # Basic athlete features
        features = pd.DataFrame()
        
        # Demographic features
        features['age'] = df['age']
        features['gender'] = df['gender']
        features['country_name'] = df['country_name']
        
        # Performance features
        features['medal'] = df['medal']
        features['total_olympics_attended'] = df['total_olympics_attended']
        features['total_medals_won'] = df['total_medals_won']
        
        # Temporal features
        features['year'] = df['year']
        features['career_year'] = df['year'] - df.groupby('athlete_id')['year'].transform('min') + 1
        
        # Physical features (if available)
        if 'height_cm' in df.columns:
            features['height_cm'] = df['height_cm']
        if 'weight_kg' in df.columns:
            features['weight_kg'] = df['weight_kg']
        
        # Calculate derived features
        features['age_at_first_olympics'] = df.groupby('athlete_id')['age'].transform('min')
        features['years_since_first'] = df['year'] - df.groupby('athlete_id')['year'].transform('min')
        
        # Performance ratios
        features['medal_ratio'] = features['total_medals_won'] / features['total_olympics_attended']
        features['medal_ratio'] = features['medal_ratio'].fillna(0)
        
        # Career stage features
        features['is_rookie'] = (features['career_year'] == 1).astype(int)
        features['is_veteran'] = (features['career_year'] >= 3).astype(int)
        
        # Age-based features
        features['age_group'] = pd.cut(features['age'], 
                                      bins=[15, 20, 25, 30, 35, 45], 
                                      labels=['15-20', '21-25', '26-30', '31-35', '36+'])
        
        print(f"Extracted {len(features.columns)} features")
        return features, df
    
    def encode_categorical_features(self, features):
        """Encode categorical variables"""
        print("Encoding categorical features...")
        
        categorical_cols = ['gender', 'country_name', 'age_group']
        
        for col in categorical_cols:
            if col in features.columns:
                le = LabelEncoder()
                features[col + '_encoded'] = le.fit_transform(features[col].astype(str))
                self.encoders[col] = le
                print(f"Encoded {col}: {len(le.classes_)} unique values")
        
        return features
    
    def create_target_variables(self, df):
        """Create target variables for RL"""
        print("Creating target variables...")
        
        targets = pd.DataFrame()
        targets['athlete_id'] = df['athlete_id']
        targets['year'] = df['year']
        
        # Target 1: Will athlete participate in next Olympics? (binary)
        athlete_years = df.groupby('athlete_id')['year'].apply(sorted).reset_index()
        next_olympic_map = {}
        
        for _, row in athlete_years.iterrows():
            years = row['year']
            for i, year in enumerate(years):
                if i < len(years) - 1:
                    next_olympic_map[(row['athlete_id'], year)] = 1
                else:
                    next_olympic_map[(row['athlete_id'], year)] = 0
        
        targets['will_continue'] = targets.apply(
            lambda row: next_olympic_map.get((row['athlete_id'], row['year']), 0), axis=1
        )
        
        # Target 2: Will athlete win medal in next Olympics? (binary)
        medal_map = {}
        for _, row in athlete_years.iterrows():
            years = row['year']
            for i, year in enumerate(years):
                if i < len(years) - 1:
                    next_year = years[i + 1]
                    next_medal = df[(df['athlete_id'] == row['athlete_id']) & 
                                   (df['year'] == next_year)]['medal'].iloc[0]
                    medal_map[(row['athlete_id'], year)] = 1 if next_medal != 'No Medal' else 0
                else:
                    medal_map[(row['athlete_id'], year)] = 0
        
        targets['will_win_medal'] = targets.apply(
            lambda row: medal_map.get((row['athlete_id'], row['year']), 0), axis=1
        )
        
        # Target 3: Career length prediction (regression)
        career_lengths = df.groupby('athlete_id')['year'].agg(['min', 'max'])
        career_lengths['career_length'] = career_lengths['max'] - career_lengths['min']
        targets['career_length'] = targets['athlete_id'].map(career_lengths['career_length'])
        
        print(f"Target variable summary:")
        print(f"Will continue: {targets['will_continue'].mean():.2%} continue")
        print(f"Will win medal: {targets['will_win_medal'].mean():.2%} win medal")
        print(f"Average career length: {targets['career_length'].mean():.1f} years")
        
        return targets
    
    def scale_features(self, features):
        """Scale numerical features"""
        print("Scaling numerical features...")
        
        numerical_cols = ['age', 'total_olympics_attended', 'total_medals_won', 
                         'year', 'career_year', 'age_at_first_olympics', 'years_since_first',
                         'medal_ratio']
        
        # Add physical features if available
        if 'height_cm' in features.columns:
            numerical_cols.append('height_cm')
        if 'weight_kg' in features.columns:
            numerical_cols.append('weight_kg')
        
        # Add encoded categorical features
        encoded_cols = [col for col in features.columns if col.endswith('_encoded')]
        numerical_cols.extend(encoded_cols)
        
        # Filter existing columns
        numerical_cols = [col for col in numerical_cols if col in features.columns]
        
        scaler = StandardScaler()
        features_scaled = features.copy()
        features_scaled[numerical_cols] = scaler.fit_transform(features[numerical_cols])
        
        self.scalers['numerical'] = scaler
        
        print(f"Scaled {len(numerical_cols)} numerical features")
        return features_scaled, numerical_cols
    
    def prepare_final_dataset(self, features_scaled, targets, numerical_cols):
        """Prepare the final dataset for RL modeling"""
        print("Preparing final dataset...")
        
        # Combine features and targets
        final_data = features_scaled.copy()
        
        # Add target variables
        final_data['will_continue'] = targets['will_continue']
        final_data['will_win_medal'] = targets['will_win_medal']
        final_data['career_length'] = targets['career_length']
        
        # Add identifiers
        final_data['athlete_id'] = targets['athlete_id']
        final_data['year'] = targets['year']
        
        # Remove rows with missing values
        final_data = final_data.dropna()
        
        print(f"Final dataset shape: {final_data.shape}")
        print(f"Final features: {[col for col in final_data.columns if col not in ['will_continue', 'will_win_medal', 'career_length', 'athlete_id', 'year']]}")
        
        return final_data
    
    def save_processed_data(self, final_data):
        """Save processed data and encoders"""
        final_data.to_csv("windsurf_processed.csv", index=False)
        
        with open('feature_encoders.pkl', 'wb') as f:
            pickle.dump(self.encoders, f)
        
        with open('feature_scalers.pkl', 'wb') as f:
            pickle.dump(self.scalers, f)
        
        print("Processed data and transformers saved")
    
    def process(self):
        """Main processing pipeline"""
        # Load data
        df = self.load_data()
        
        # Extract features
        features, df = self.extract_features(df)
        
        # Encode categorical features
        features = self.encode_categorical_features(features)
        
        # Create target variables
        targets = self.create_target_variables(df)
        
        # Scale features
        features_scaled, numerical_cols = self.scale_features(features)
        
        # Prepare final dataset
        final_data = self.prepare_final_dataset(features_scaled, targets, numerical_cols)
        
        # Save processed data
        self.save_processed_data(final_data)
        
        return final_data

if __name__ == "__main__":
    fe = FeatureEngineer()
    processed_data = fe.process()
    
    print("\nFeature engineering completed!")
    print(f"Processed dataset saved with {len(processed_data)} rows")
