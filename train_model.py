import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Landmarks as provided by the user
landmarks = {
    'Gaisano Grand Mall': (7.0096, 125.0948),
    'Public Market': (7.0089, 125.0937),
    'Bus Terminal': (7.0056, 125.0903),
    'Kidapawan City Hospital': (7.0050, 125.0925),
    'City Plaza': (7.0083, 125.0944),
    'City Hall': (7.0075, 125.0950),
    'Police Station': (7.0080, 125.0940)
}

def is_near_landmark(lat, lon, landmark_coord, radius=0.005):
    distance = np.sqrt((lat - landmark_coord[0])**2 + (lon - landmark_coord[1])**2)
    return 1 if distance < radius else 0

def train():
    print("Loading data...")
    df = pd.read_csv('Kidapawan_Crime_Data_Merged.csv')
    df = df.dropna(subset=['Latitude', 'Longitude'])
    
    # Feature Engineering: DateTime
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.month
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M:%S').dt.hour
    
    # Encoding
    le_barangay = LabelEncoder()
    df['Barangay_Encoded'] = le_barangay.fit_transform(df['Barangay'])
    
    le_crime = LabelEncoder()
    df['Crime_Type_Encoded'] = le_crime.fit_transform(df['Crime Type'])
    
    # Add Landmark Proximity Features
    print("Calculating landmark proximity features...")
    for name, coord in landmarks.items():
        col_name = f'near_{name.lower().replace(" ", "_")}'
        df[col_name] = df.apply(lambda row: is_near_landmark(row['Latitude'], row['Longitude'], coord), axis=1)
    
    # Prepare Training Data
    # Current features in app.py: [Hour, Month, DayOfWeek, 0, Barangay_Encoded, Latitude, Longitude]
    # We add the 7 landmark features after these.
    
    landmark_cols = [f'near_{name.lower().replace(" ", "_")}' for name in landmarks.keys()]
    feature_cols = ['Hour', 'Month', 'DayOfWeek', 'Crime_Type_Encoded', 'Barangay_Encoded', 'Latitude', 'Longitude'] + landmark_cols
    
    # Target: All rows in the CSV are "Hotspots" (incidents)
    df['is_hotspot'] = 1
    
    # Generate Synthetic Negative Samples (Non-hotspots)
    print("Generating synthetic negative samples...")
    num_negatives = len(df)
    neg_samples = []
    
    # Sample random hours, months, days, barangays, and coords
    for _ in range(num_negatives):
        hour = np.random.randint(0, 24)
        month = np.random.randint(1, 13)
        day = np.random.randint(0, 7)
        barangay_idx = np.random.randint(0, len(le_barangay.classes_))
        
        # Random coord within Kidapawan range (approx)
        lat = np.random.uniform(df['Latitude'].min(), df['Latitude'].max())
        lon = np.random.uniform(df['Longitude'].min(), df['Longitude'].max())
        
        # Proximity for negative samples
        neg_row = [hour, month, day, 0, barangay_idx, lat, lon]
        for name, coord in landmarks.items():
            neg_row.append(is_near_landmark(lat, lon, coord))
        
        neg_samples.append(neg_row + [0]) # target = 0

    neg_df = pd.DataFrame(neg_samples, columns=feature_cols + ['is_hotspot'])
    
    pos_df = df[feature_cols + ['is_hotspot']]
    train_df = pd.concat([pos_df, neg_df]).sample(frac=1).reset_index(drop=True)
    
    X = train_df[feature_cols]
    y = train_df['is_hotspot']
    
    print(f"Training model with {len(X)} samples and {len(feature_cols)} features...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Save model and encoders
    joblib.dump(model, 'crime_hotspot_model_v2.pkl')
    print("Model saved as crime_hotspot_model_v2.pkl")

if __name__ == "__main__":
    train()
