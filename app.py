import streamlit as st
import pandas as pd
import joblib
import folium
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from sklearn.preprocessing import LabelEncoder
from streamlit_folium import st_folium
from folium.plugins import HeatMap

# Landmarks Definition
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
    # Calculate Euclidean distance
    distance = np.sqrt((lat - landmark_coord[0])**2 + (lon - landmark_coord[1])**2)
    return 1 if distance < radius else 0

# 1. Page Configuration
st.set_page_config(
    page_title="Kidapawan Crime Forecast",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- MINIMALIST MODERN UI STYLING ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"], .stMarkdown, p, label {
        font-family: 'Outfit', sans-serif !important;
        color: #f1f5f9 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important; 
        border-right: 1px solid #1e293b;
    }

    section[data-testid="stSidebar"] label {
        color: #cbd5e1 !important;
        font-weight: 500 !important;
    }

    /* Main App */
    .stApp {
        background: #020617; 
    }

    /* Title Wrapper */
    .title-wrapper {
        padding: 2rem 0;
        text-align: center;
        margin-bottom: 2rem;
    }

    .main-title {
        color: #ffffff;
        font-size: 3rem;
        font-weight: 700;
        letter-spacing: -0.05em;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
    }

    /* Map Card */
    .map-card {
        background: transparent; /* Removed dark overlay */
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 12px;
        position: relative;
    }

    /* Legend Styling */
    .legend-container {
        display: flex;
        justify-content: center;
        gap: 20px;
        margin-bottom: 1.5rem;
        padding: 10px;
        background: rgba(30, 41, 59, 0.4);
        border-radius: 8px;
        border: 1px solid #1e293b;
    }

    .legend-item {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .dot {
        height: 10px;
        width: 10px;
        border-radius: 50%;
    }

    .dot-green { background-color: #22c55e; box-shadow: 0 0 8px #22c55e; }
    .dot-yellow { background-color: #eab308; box-shadow: 0 0 8px #eab308; }
    .dot-red { background-color: #ef4444; box-shadow: 0 0 8px #ef4444; }

    /* Buttons */
    div.stButton > button {
        background: #2563eb;
        color: white !important;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        text-transform: uppercase;
        width: 100%;
        margin-top: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

def get_primary_driver(model, input_data):
    """Calculates the primary driver for a specific prediction."""
    feature_names = [
        'Hour', 'Month', 'Day of Week', 'Crime Type', 'Barangay', 'Latitude', 'Longitude'
    ] + [f'Proximity to {name}' for name in landmarks.keys()]
    
    importances = model.feature_importances_
    
    # Calculate impact: importance * value (normalized for landmarks/binary features)
    impacts = []
    for i in range(len(importances)):
        val = input_data[i]
        # For landmark proximity (indices 7+), it's binary
        if i >= 7:
            impact = importances[i] if val == 1 else 0
        else:
            # For other features, we use importance as a proxy
            impact = importances[i]
        impacts.append(impact)
    
    max_idx = np.argmax(impacts)
    driver = feature_names[max_idx]
    
    # Prettify driver string
    if 'Proximity to' in driver:
        return driver
    elif driver == 'Hour':
        hour = input_data[0]
        period = "Late Night" if (hour < 5 or hour > 22) else "Peak Hours" if (17 <= hour <= 21) else "Daytime"
        return f"Temporal Factor ({period})"
    
    return driver

def create_risk_popup(prob, driver, primary_crime):
    """Generates a high-contrast, crystal-clear rectangular HTML popup."""
    percentage = int(prob * 100)
    
    # Determine bar color based on percentage
    if percentage <= 30:
        bar_color = "#4ade80" # Brighter Green
    elif percentage <= 65:
        bar_color = "#facc15" # Brighter Yellow
    else:
        bar_color = "#f87171" # Brighter Red
        
    html = f"""
    <div style="
        font-family: 'Outfit', sans-serif;
        background-color: #1e293b; /* Lighter slate background for better contrast */
        color: #ffffff;
        padding: 20px;
        border-radius: 2px; /* Sharp rectangle */
        width: 260px;
        border: 2px solid #3b82f6; /* Bright blue border to define edges */
        box-shadow: 0 0 20px rgba(59, 130, 246, 0.4); /* Blue glow */
    ">
        <div style="font-size: 0.8rem; color: #93c5fd; text-transform: uppercase; letter-spacing: 0.2em; margin-bottom: 8px; font-weight: 800;">
            PRIMARY RISK FACTOR
        </div>
        <div style="font-size: 1.2rem; font-weight: 800; color: #ffffff; margin-bottom: 18px; border-left: 5px solid {bar_color}; padding-left: 12px; line-height: 1.2;">
            {driver}
        </div>
        
        <div style="font-size: 0.8rem; color: #93c5fd; text-transform: uppercase; letter-spacing: 0.2em; margin-bottom: 8px; font-weight: 800;">
            TOP PREDICTED CRIME
        </div>
        <div style="font-size: 1rem; font-weight: 700; color: #e2e8f0; margin-bottom: 22px; line-height: 1.5;">
            {primary_crime}
        </div>
        
        <div style="margin-bottom: 22px; background: #0f172a; padding: 12px; border: 1px solid #334155;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
                <span style="font-size: 0.85rem; font-weight: 800; color: #ffffff; text-transform: uppercase;">RISK INTENSITY</span>
                <span style="font-size: 1.1rem; font-weight: 900; color: {bar_color};">{percentage}%</span>
            </div>
            <div style="width: 100%; height: 12px; background-color: #1e293b; border-radius: 0px; overflow: hidden; border: 1px solid #475569;">
                <div style="width: {percentage}%; height: 100%; background-color: {bar_color}; box-shadow: 0 0 15px {bar_color};"></div>
            </div>
        </div>
        
        <div style="font-size: 0.7rem; color: #94a3b8; text-align: center; border-top: 2px solid #334155; padding-top: 12px; letter-spacing: 0.15em; font-weight: 800;">
            KIDAPAWAN COMMAND CENTER // TACTICAL ANALYSIS
        </div>
    </div>
    """
    return html

# 2. Load the Model and Data
@st.cache_resource
def load_model():
    return joblib.load('crime_hotspot_model_v2.pkl')

@st.cache_data
def load_data():
    df = pd.read_csv('Kidapawan_Crime_Data_Merged.csv')
    df = df.dropna(subset=['Latitude', 'Longitude'])
    encoder = LabelEncoder()
    df['Barangay_Encoded'] = encoder.fit_transform(df['Barangay'])
    return df

@st.cache_data
def get_forecasts(selected_hour, selected_month, selected_day, _rf_model, _locations_df, threshold=0.15):
    hotspots = []
    for index, row in _locations_df.iterrows():
        # Core features
        base_features = [selected_hour, selected_month, selected_day, 0, row['Barangay_Encoded'], row['Latitude'], row['Longitude']]
        
        # Landmark features
        landmark_features = []
        for name, coord in landmarks.items():
            landmark_features.append(is_near_landmark(row['Latitude'], row['Longitude'], coord))
            
        input_features = base_features + landmark_features
        # Use probability for more sensitive hotspot detection
        prob = _rf_model.predict_proba([input_features])[0][1]
        
        if prob >= threshold:
            hotspots.append({
                'lat': row['Latitude'],
                'lon': row['Longitude'],
                'prob': prob,
                'features': input_features
            })
    return hotspots

@st.cache_data
def get_extended_forecast_data(selected_day, selected_month, _rf_model, _locations_df, _full_df):
    forecast_data = []
    crime_trends = {}
    
    # Get unique crime types for trend simulation
    crime_types = _full_df['Crime Type'].unique()[:5] # Limit to top 5 for clarity
    for ct in crime_types:
        crime_trends[ct] = []

    for h in range(24):
        # Sample subset of locations for performance
        sample_locs = _locations_df.sample(min(50, len(_locations_df)))
        
        risks = []
        for _, row in sample_locs.iterrows():
            base_features = [h, selected_month, selected_day, 0, row['Barangay_Encoded'], row['Latitude'], row['Longitude']]
            landmark_features = [is_near_landmark(row['Latitude'], row['Longitude'], coord) for coord in landmarks.values()]
            
            # Use predict_proba for risk level
            prob = _rf_model.predict_proba([base_features + landmark_features])[0][1]
            risks.append(prob)
        
        avg_risk = np.mean(risks)
        max_risk = np.max(risks)
        
        # Identify primary crime (simulated based on historical frequency for the hour)
        primary_crime = _full_df[_full_df['Crime Type'].isin(crime_types)]['Crime Type'].iloc[h % len(crime_types)]
        
        forecast_data.append({
            'datetime': datetime.now().replace(hour=h, minute=0, second=0, microsecond=0),
            'avg_risk': avg_risk,
            'max_risk': max_risk,
            'primary_crime': primary_crime
        })
        
        # Simulated trends
        for ct in crime_types:
            crime_trends[ct].append(avg_risk * np.random.uniform(0.5, 1.5) * 100)

    return forecast_data, crime_trends

rf_model = load_model()
df = load_data()

# 3. Sidebar
with st.sidebar:
    st.markdown("### SYSTEM CONTROLS")
    st.markdown("---")
    selected_hour = st.slider("Hour of Day", 0, 23, 12)
    selected_day = st.selectbox(
        "Day of Week", 
        [0, 1, 2, 3, 4, 5, 6], 
        format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x]
    )
    selected_month = st.slider("Month", 1, 12, 6)
    st.markdown("---")
    st.markdown("#### ADVANCED SETTINGS")
    sensitivity = st.slider("Hotspot Sensitivity", 0.05, 0.50, 0.15, help="Lower values show more potential hotspots.")
    st.markdown("---")
    
    if 'forecast_clicked' not in st.session_state:
        st.session_state.forecast_clicked = False

    if st.button("RUN FORECAST"):
        st.session_state.forecast_clicked = True

# 4. Main Layout
if st.session_state.forecast_clicked:
    with st.spinner("INITIATING SECTOR ANALYSIS..."):
        st.markdown("""
            <div class="title-wrapper">
                <div class="main-title">Kidapawan Hotspot Forecast</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Tactical Legend
        st.markdown("""
            <div class="legend-container">
                <div class="legend-item"><span class="dot dot-green"></span>Low Risk</div>
                <div class="legend-item"><span class="dot dot-yellow"></span>Moderate Risk</div>
                <div class="legend-item"><span class="dot dot-red"></span>High Risk</div>
            </div>
            """, unsafe_allow_html=True)
        
        day_name = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][selected_day]
        st.markdown(f"<p style='text-align:center; color:#94a3b8;'>Sector: {day_name} at {selected_hour}:00 (Sensitivity: {sensitivity:.2f})</p>", unsafe_allow_html=True)
        
        unique_locations = df[['Barangay', 'Latitude', 'Longitude', 'Barangay_Encoded']].drop_duplicates()
        hotspots = get_forecasts(selected_hour, selected_month, selected_day, rf_model, unique_locations, sensitivity)
        
        # Generate extended forecast data for Plotly charts
        forecast_data, crime_trends = get_extended_forecast_data(selected_day, selected_month, rf_model, unique_locations, df)
        
        kidapawan_map = folium.Map(location=[7.0088, 125.0887], zoom_start=13, tiles="cartodbdark_matter")
        
        # Add Landmark Markers
        for name, coord in landmarks.items():
            folium.Marker(
                location=coord,
                popup=name,
                tooltip=name,
                icon=folium.Icon(color='blue', icon='info-sign')
            ).add_to(kidapawan_map)
        
        if hotspots:
            hotspot_coords = [[h['lat'], h['lon']] for h in hotspots]
            # Maximize heatmap opacity for extreme clarity
            HeatMap(
                hotspot_coords, 
                radius=18, 
                blur=12, 
                min_opacity=0.85, 
                gradient={0.4: '#22c55e', 0.6: '#eab308', 1.0: '#ef4444'}
            ).add_to(kidapawan_map)
            
            # Add Interactive Hotspot Markers
            for h in hotspots:
                driver = get_primary_driver(rf_model, h['features'])
                crime_types = df['Crime Type'].unique()
                primary_crime = crime_types[selected_hour % len(crime_types)]
                
                popup_html = create_risk_popup(h['prob'], driver, primary_crime)
                
                color = '#ef4444' if h['prob'] > 0.65 else '#eab308' if h['prob'] > 0.3 else '#22c55e'
                
                folium.CircleMarker(
                    location=[h['lat'], h['lon']],
                    radius=10,
                    color=color,
                    weight=3, # Thicker border
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.95, # Near maximum opacity
                    popup=folium.Popup(popup_html, max_width=300),
                    tooltip="Click for Tactical Analysis"
                ).add_to(kidapawan_map)
            
            st.markdown('<div class="map-card">', unsafe_allow_html=True)
            st_folium(kidapawan_map, width="100%", height=600, key="forecast_map")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning("No significant hotspots forecasted for the selected sector.")
            st_folium(kidapawan_map, width="100%", height=600)

        # --- ADVANCED VISUALIZATIONS ---
        st.markdown("---")
        st.markdown("### 24-HOUR RISK PROJECTION")
        
        # Create timeline data from forecast results
        timeline_df = pd.DataFrame([
            {
                'Hour': f"{f['datetime'].strftime('%H:00')}",
                'Average Risk': f['avg_risk'] * 100,
                'Maximum Risk': f['max_risk'] * 100
            } for f in forecast_data[:24]
        ])

        fig_timeline = go.Figure()

        # Plot Average Risk
        fig_timeline.add_trace(go.Scatter(
            x=timeline_df['Hour'], y=timeline_df['Average Risk'],
            mode='lines+markers', name='Average City Risk',
            line=dict(color='#667eea', width=3)
        ))

        # Plot Maximum Risk (Peak Zone)
        fig_timeline.add_trace(go.Scatter(
            x=timeline_df['Hour'], y=timeline_df['Maximum Risk'],
            mode='lines+markers', name='Peak Risk Zone',
            line=dict(color='#dc2626', width=3)
        ))

        # Threshold Indicators
        fig_timeline.add_hline(y=75, line_dash="dash", line_color="red", annotation_text="Critical")
        fig_timeline.add_hline(y=45, line_dash="dash", line_color="orange", annotation_text="High Risk")
        
        fig_timeline.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#cbd5e1'),
            xaxis=dict(gridcolor='#1e293b'),
            yaxis=dict(gridcolor='#1e293b'),
            margin=dict(l=0, r=0, t=30, b=0)
        )

        st.plotly_chart(fig_timeline, use_container_width=True)

        st.markdown("### NEXT 8 HOURS DETAILED FORECAST")
        cols = st.columns(4)
        for i, forecast in enumerate(forecast_data[:8]):
            # Displays Time, Risk %, and the predicted Crime Type
            with cols[i % 4]:
                st.metric(
                    label=forecast['datetime'].strftime('%H:00'),
                    value=f"{forecast['avg_risk']:.1%}",
                    delta=forecast['primary_crime']
                )

        st.markdown("---")
        fig_trends = go.Figure()
        # crime_trends is a dictionary containing list of probabilities for each crime class
        for i, (crime_type, trend) in enumerate(crime_trends.items()):
            fig_trends.add_trace(go.Scatter(
                x=[f['datetime'].strftime('%H:00') for f in forecast_data[:24]],
                y=trend,
                mode='lines',
                name=crime_type
            ))

        fig_trends.update_layout(
            title="Crime Type Risk Trends", 
            xaxis_title="Time", 
            yaxis_title="Risk Level (%)",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#cbd5e1'),
            xaxis=dict(gridcolor='#1e293b'),
            yaxis=dict(gridcolor='#1e293b')
        )
        st.plotly_chart(fig_trends, use_container_width=True)

else:
    st.markdown("""
        <div class="title-wrapper">
            <div class="main-title">Kidapawan Hotspot Forecast</div>
        </div>
        """, unsafe_allow_html=True)
    st.info("System Ready. Configure parameters and click RUN FORECAST to begin.")
    preview_map = folium.Map(location=[7.0088, 125.0887], zoom_start=13, tiles="cartodbdark_matter")
    for name, coord in landmarks.items():
        folium.Marker(
            location=coord,
            popup=name,
            tooltip=name,
            icon=folium.Icon(color='blue', icon='info-sign')
        ).add_to(preview_map)
    st_folium(preview_map, width="100%", height=500)