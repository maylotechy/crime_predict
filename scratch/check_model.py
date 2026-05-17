import joblib

model = joblib.load('crime_hotspot_model_with_coords.pkl')
print(f"Number of features: {model.n_features_in_}")
try:
    print(f"Feature names: {model.feature_names_in_}")
except AttributeError:
    print("Feature names not available")
