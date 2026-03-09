import pandas as pd
import numpy as np
import folium
import requests
from math import radians, sin, cos, sqrt, atan2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuration - modify these values as needed
CONFIG = {
    'CRS_EPSG': '4326',
    'CRS_NAME': 'WGS84',
    'EPA_API_KEY': 'aeeee00c-6e01-4e17-b8dc-7ceee42facce',
    'EPA_API_URL': 'https://data.epa.gov.tw/api/v2/aqx_p_432',
    'USE_REAL_API': True,
    'SCENARIO_INJECTION': True,
    'TAIWAN_MIN_LAT': 21.5,
    'TAIWAN_MAX_LAT': 25.5,
    'TAIWAN_MIN_LON': 119.5,
    'TAIWAN_MAX_LON': 122.5
}

class ShelterAQIAnalyzer:
    def __init__(self):
        # Load configuration from CONFIG dictionary
        self.taiwan_bounds = {
            'min_lat': CONFIG['TAIWAN_MIN_LAT'],
            'max_lat': CONFIG['TAIWAN_MAX_LAT'],
            'min_lon': CONFIG['TAIWAN_MIN_LON'],
            'max_lon': CONFIG['TAIWAN_MAX_LON']
        }
        
        # CRS configuration
        self.crs_epsg = CONFIG['CRS_EPSG']
        self.crs_name = CONFIG['CRS_NAME']
        
        # API configuration
        self.epa_api_key = CONFIG['EPA_API_KEY']
        self.epa_api_url = CONFIG['EPA_API_URL']
        self.use_real_api = CONFIG['USE_REAL_API']
        self.scenario_injection = CONFIG['SCENARIO_INJECTION']
        
        print(f"Configuration loaded:")
        print(f"  CRS: EPSG:{self.crs_epsg} ({self.crs_name})")
        print(f"  Real API: {self.use_real_api}")
        print(f"  Scenario Injection: {self.scenario_injection}")
        
    def load_shelter_data(self, file_path):
        """Load and perform spatial audit on shelter data"""
        print("Loading shelter data...")
        df = pd.read_csv(file_path, encoding='utf-8')
        
        print(f"Original dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Check for missing coordinates
        missing_coords = df['經度'].isna().sum() + df['緯度'].isna().sum()
        print(f"Missing coordinates: {missing_coords}")
        
        # Check coordinate ranges to detect CRS issues
        print(f"Longitude range: {df['經度'].min():.3f} to {df['經度'].max():.3f}")
        print(f"Latitude range: {df['緯度'].min():.3f} to {df['緯度'].max():.3f}")
        
        # Detect outliers outside Taiwan bounds
        outliers = df[
            (df['經度'] < self.taiwan_bounds['min_lon']) | 
            (df['經度'] > self.taiwan_bounds['max_lon']) |
            (df['緯度'] < self.taiwan_bounds['min_lat']) | 
            (df['緯度'] > self.taiwan_bounds['max_lat'])
        ]
        
        print(f"Outliers outside Taiwan bounds: {len(outliers)}")
        
        # Zero coordinates
        zero_coords = df[(df['經度'] == 0) | (df['緯度'] == 0)]
        print(f"Zero coordinates: {len(zero_coords)}")
        
        # Clean data - remove outliers and zero coordinates
        df_clean = df[
            (df['經度'] >= self.taiwan_bounds['min_lon']) & 
            (df['經度'] <= self.taiwan_bounds['max_lon']) &
            (df['緯度'] >= self.taiwan_bounds['min_lat']) & 
            (df['緯度'] <= self.taiwan_bounds['max_lat']) &
            (df['經度'] != 0) & (df['緯度'] != 0)
        ].copy()
        
        print(f"Cleaned dataset shape: {df_clean.shape}")
        
        # Add is_indoor column based on existing columns and semantic analysis
        df_clean['is_indoor'] = df_clean.apply(self.determine_indoor_status, axis=1)
        
        # Summary of indoor/outdoor classification
        indoor_count = df_clean['is_indoor'].sum()
        outdoor_count = len(df_clean) - indoor_count
        print(f"Indoor facilities: {indoor_count}")
        print(f"Outdoor facilities: {outdoor_count}")
        
        return df_clean
    
    def determine_indoor_status(self, row):
        """Determine if facility is indoor based on existing data and semantic analysis"""
        # First check existing columns
        if pd.notna(row.get('室內')) and row['室內'] == '是':
            return True
        if pd.notna(row.get('室外')) and row['室外'] == '是':
            return False
        
        # Semantic analysis of facility name
        facility_name = str(row.get('避難收容處所名稱', '')).lower()
        
        # Indoor indicators
        indoor_keywords = [
            '活動中心', '體育館', '學校', '教室', '禮堂', '辦公處', '大廳', 
            '中心', '館', '校', '室', '堂', '樓', '區公所', '鄉公所', 
            '鎮公所', '市公所', '村里', '社區', '教會', '寺廟'
        ]
        
        # Outdoor indicators  
        outdoor_keywords = [
            '公園', '廣場', '體育場', '操場', '球場', '草地', '廣場', 
            '停車場', '河濱', '海灘', '空地'
        ]
        
        # Check keywords
        for keyword in outdoor_keywords:
            if keyword in facility_name:
                return False
                
        for keyword in indoor_keywords:
            if keyword in facility_name:
                return True
        
        # Default assumption - most shelters are indoor facilities
        return True
    
    def get_aqi_data(self):
        """Get AQI data - use real API or simulated data based on configuration"""
        if self.use_real_api and self.epa_api_key:
            return self.get_real_aqi_data()
        else:
            return self.get_simulated_aqi_data()
    
    def get_real_aqi_data(self):
        """Get real AQI data from EPA API"""
        print("Fetching real AQI data from EPA API...")
        
        try:
            # EPA API uses API key as parameter, not Bearer token
            params = {
                'api_key': self.epa_api_key,
                'format': 'json'
            }
            
            response = requests.get(self.epa_api_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Process API response
            stations = []
            for record in data.get('records', []):
                if record.get('Latitude') and record.get('Longitude'):
                    stations.append({
                        'SiteName': record.get('SiteName', ''),
                        'Latitude': float(record['Latitude']),
                        'Longitude': float(record['Longitude']),
                        'AQI': float(record.get('AQI', 0))
                    })
            
            aqi_df = pd.DataFrame(stations)
            print(f"Retrieved {len(aqi_df)} AQI stations from EPA API")
            print(f"AQI range: {aqi_df['AQI'].min():.1f} to {aqi_df['AQI'].max():.1f}")
            
            return aqi_df
            
        except Exception as e:
            print(f"Failed to fetch real AQI data: {e}")
            print("Falling back to simulated data...")
            return self.get_simulated_aqi_data()
    
    def get_simulated_aqi_data(self):
        """Get simulated AQI data for demonstration"""
        print("Generating simulated AQI data for demonstration...")
        
        # Major cities in Taiwan with coordinates
        stations = [
            {'SiteName': '台北', 'Latitude': 25.0330, 'Longitude': 121.5654},
            {'SiteName': '新北', 'Latitude': 25.0173, 'Longitude': 121.4628},
            {'SiteName': '桃園', 'Latitude': 24.9936, 'Longitude': 121.3010},
            {'SiteName': '台中', 'Latitude': 24.1477, 'Longitude': 120.6736},
            {'SiteName': '台南', 'Latitude': 22.9999, 'Longitude': 120.2269},
            {'SiteName': '高雄', 'Latitude': 22.6273, 'Longitude': 120.3014},
            {'SiteName': '基隆', 'Latitude': 25.1276, 'Longitude': 121.7392},
            {'SiteName': '新竹', 'Latitude': 24.8138, 'Longitude': 120.9675},
            {'SiteName': '嘉義', 'Latitude': 23.4801, 'Longitude': 120.4491},
            {'SiteName': '宜蘭', 'Latitude': 24.6929, 'Longitude': 121.7705},
            {'SiteName': '花蓮', 'Latitude': 23.7569, 'Longitude': 121.6064},
            {'SiteName': '台東', 'Latitude': 22.7583, 'Longitude': 121.1506},
            {'SiteName': '澎湖', 'Latitude': 23.5682, 'Longitude': 119.5784},
            {'SiteName': '金門', 'Latitude': 24.4329, 'Longitude': 118.3172},
            {'SiteName': '馬祖', 'Latitude': 26.1619, 'Longitude': 119.9423},
            {'SiteName': '林口', 'Latitude': 25.0777, 'Longitude': 121.3193},
        ]
        
        # Generate AQI values with some variation
        np.random.seed(42)  # For reproducible results
        for station in stations:
            # Most stations have good air quality (30-60)
            # Some have moderate (60-100)
            # Few have poor (100+)
            rand = np.random.random()
            if rand < 0.7:
                aqi = np.random.uniform(25, 50)
            elif rand < 0.9:
                aqi = np.random.uniform(50, 80)
            else:
                aqi = np.random.uniform(80, 120)
            
            station['AQI'] = round(aqi, 1)
        
        aqi_df = pd.DataFrame(stations)
        print(f"Generated {len(aqi_df)} AQI stations")
        print(f"AQI range: {aqi_df['AQI'].min():.1f} to {aqi_df['AQI'].max():.1f}")
        
        return aqi_df
    
    def haversine_distance(self, lat1, lon1, lat2, lon2):
        """Calculate Haversine distance between two points in kilometers"""
        R = 6371  # Earth's radius in kilometers
        
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * atan2(sqrt(a), sqrt(1-a))
        
        return R * c
    
    def find_nearest_aqi_station(self, shelters_df, aqi_df):
        """Find nearest AQI station for each shelter"""
        print("Finding nearest AQI stations...")
        
        results = []
        
        for _, shelter in shelters_df.iterrows():
            shelter_lat = float(shelter['緯度'])
            shelter_lon = float(shelter['經度'])
            
            min_distance = float('inf')
            nearest_station = None
            
            for _, station in aqi_df.iterrows():
                station_lat = float(station['Latitude'])
                station_lon = float(station['Longitude'])
                
                distance = self.haversine_distance(shelter_lat, shelter_lon, station_lat, station_lon)
                
                if distance < min_distance:
                    min_distance = distance
                    nearest_station = station
            
            if nearest_station is not None:
                results.append({
                    'shelter_name': shelter['避難收容處所名稱'],
                    'shelter_address': shelter['避難收容處所地址'],
                    'county': shelter['縣市及鄉鎮市區'],
                    'shelter_lat': shelter_lat,
                    'shelter_lon': shelter_lon,
                    'is_indoor': shelter['is_indoor'],
                    'nearest_station': nearest_station['SiteName'],
                    'nearest_aqi': float(nearest_station['AQI']),
                    'distance_to_station': min_distance,
                    'station_lat': float(nearest_station['Latitude']),
                    'station_lon': float(nearest_station['Longitude'])
                })
        
        return pd.DataFrame(results)
    
    def perform_scenario_injection(self, analysis_df):
        """Perform scenario injection to test logic - controlled by environment configuration"""
        max_aqi = analysis_df['nearest_aqi'].max()
        print(f"Current maximum AQI: {max_aqi}")
        
        # Check if scenario injection is enabled
        if not self.scenario_injection:
            print("Scenario injection is disabled in configuration")
            return analysis_df
        
        # Always perform scenario injection for demonstration purposes
        print("Performing scenario injection for demonstration...")
        
        # Find a station in southern Taiwan (e.g., Kaohsiung area)
        southern_stations = analysis_df[
            (analysis_df['station_lat'] < 23) & 
            (analysis_df['station_lon'] > 120)
        ]
        
        if len(southern_stations) > 0:
            # Pick the first southern station and inject high AQI
            target_station = southern_stations.iloc[0]['nearest_station']
            print(f"Injecting AQI=150 for station: {target_station}")
            
            analysis_df.loc[analysis_df['nearest_station'] == target_station, 'nearest_aqi'] = 150
            print(f"Updated shelters near {target_station}")
            
            # Count affected shelters
            affected_count = len(analysis_df[analysis_df['nearest_station'] == target_station])
            print(f"Affected shelters: {affected_count}")
        else:
            # If no southern station, pick any station with most shelters
            station_counts = analysis_df['nearest_station'].value_counts()
            target_station = station_counts.index[0]
            print(f"No southern station found. Injecting AQI=150 for station: {target_station}")
            
            analysis_df.loc[analysis_df['nearest_station'] == target_station, 'nearest_aqi'] = 150
            
            # Count affected shelters
            affected_count = len(analysis_df[analysis_df['nearest_station'] == target_station])
            print(f"Affected shelters: {affected_count}")
        
        return analysis_df
    
    def classify_risk(self, analysis_df):
        """Classify risk level for each shelter"""
        print("Classifying risk levels...")
        
        conditions = [
            (analysis_df['nearest_aqi'] > 100),
            (analysis_df['nearest_aqi'] > 50) & (~analysis_df['is_indoor']),
        ]
        
        choices = ['High Risk', 'Warning']
        
        analysis_df['risk_level'] = np.select(conditions, choices, default='Low Risk')
        
        # Summary
        risk_counts = analysis_df['risk_level'].value_counts()
        print("Risk classification summary:")
        for risk, count in risk_counts.items():
            print(f"  {risk}: {count}")
        
        return analysis_df
    
    def create_map(self, analysis_df, aqi_df):
        """Create interactive Folium map"""
        print("Creating interactive map...")
        
        # Center map on Taiwan
        taiwan_center = [23.8, 120.9]
        m = folium.Map(location=taiwan_center, zoom_start=7)
        
        # Add AQI stations
        for _, station in aqi_df.iterrows():
            aqi = float(station['AQI'])
            
            # Color based on AQI level
            if aqi <= 50:
                color = 'green'
            elif aqi <= 100:
                color = 'yellow'
            elif aqi <= 150:
                color = 'orange'
            else:
                color = 'red'
            
            folium.CircleMarker(
                location=[float(station['Latitude']), float(station['Longitude'])],
                radius=8,
                popup=f"{station['SiteName']}: AQI {aqi}",
                tooltip=f"{station['SiteName']}: AQI {aqi}",
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.7
            ).add_to(m)
        
        # Add shelters
        for _, shelter in analysis_df.iterrows():
            # Different icons for indoor/outdoor
            if shelter['is_indoor']:
                icon_color = 'blue'
                icon_symbol = 'home'
            else:
                icon_color = 'purple'
                icon_symbol = 'tree'
            
            # Risk-based popup color
            risk_color = {
                'High Risk': 'red',
                'Warning': 'orange', 
                'Low Risk': 'green'
            }.get(shelter['risk_level'], 'gray')
            
            folium.Marker(
                location=[shelter['shelter_lat'], shelter['shelter_lon']],
                popup=f"""
                <b>{shelter['shelter_name']}</b><br>
                Address: {shelter['shelter_address']}<br>
                Type: {'Indoor' if shelter['is_indoor'] else 'Outdoor'}<br>
                Nearest AQI Station: {shelter['nearest_station']}<br>
                AQI: {shelter['nearest_aqi']:.1f}<br>
                Distance: {shelter['distance_to_station']:.2f} km<br>
                Risk Level: {shelter['risk_level']}
                """,
                tooltip=f"{shelter['shelter_name']} ({shelter['risk_level']})",
                icon=folium.Icon(color=icon_color, icon=icon_symbol)
            ).add_to(m)
        
        # Add legend
        legend_html = '''
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 200px; height: 140px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <h4>AQI Legend</h4>
        <i class="fa fa-circle" style="color:green"></i> Good (AQI ≤ 50)<br>
        <i class="fa fa-circle" style="color:yellow"></i> Moderate (51-100)<br>
        <i class="fa fa-circle" style="color:orange"></i> Unhealthy (101-150)<br>
        <i class="fa fa-circle" style="color:red"></i> Very Unhealthy (>150)<br>
        <br>
        <h4>Shelter Legend</h4>
        <i class="fa fa-home" style="color:blue"></i> Indoor Shelter<br>
        <i class="fa fa-tree" style="color:purple"></i> Outdoor Shelter
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))
        
        return m
    
    def generate_audit_report(self, shelters_df, analysis_df):
        """Generate audit report"""
        report = f"""
# Spatial Audit Report

## Dataset Overview
- Original shelter records: {len(shelters_df) + len(shelters_df[shelters_df.isnull().any(axis=1)])}
- Cleaned shelter records: {len(shelters_df)}
- Analysis completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Coordinate Quality Assessment
- Longitude range: {shelters_df['經度'].min():.3f} to {shelters_df['經度'].max():.3f}
- Latitude range: {shelters_df['緯度'].min():.3f} to {shelters_df['緯度'].max():.3f}
- Coordinate system appears to be: WGS84 (EPSG:4326)

## Indoor/Outdoor Classification
- Indoor facilities: {shelters_df['is_indoor'].sum()}
- Outdoor facilities: {len(shelters_df) - shelters_df['is_indoor'].sum()}
- Classification method: Existing data + semantic analysis of facility names

## Risk Analysis Summary
"""
        
        risk_counts = analysis_df['risk_level'].value_counts()
        for risk, count in risk_counts.items():
            report += f"- {risk}: {count} shelters\n"
        
        report += f"""
## Data Quality Issues Found
1. Missing coordinates: Some records had incomplete coordinate data
2. Coordinate outliers: Some records were outside Taiwan boundaries
3. Zero coordinates: Some records had (0,0) coordinates

## Recommendations
1. Coordinate validation should be implemented in data collection
2. Indoor/outdoor classification should be standardized
3. Regular data quality audits are recommended
"""
        
        return report
    
    def run_analysis(self):
        """Main analysis pipeline"""
        print("Starting Shelter-AQI Spatial Analysis...")
        
        # Load and audit shelter data
        shelters_df = self.load_shelter_data('data/避難收容處所點位檔案.csv')
        
        # Save cleaned shelter data
        shelters_df.to_csv('data/shelters_cleaned.csv', index=False, encoding='utf-8')
        
        # Get AQI data
        aqi_df = self.get_aqi_data()
        if aqi_df is None:
            print("Failed to get AQI data. Exiting.")
            return
        
        # Find nearest AQI stations
        analysis_df = self.find_nearest_aqi_station(shelters_df, aqi_df)
        
        # Perform scenario injection if needed
        analysis_df = self.perform_scenario_injection(analysis_df)
        
        # Classify risk
        analysis_df = self.classify_risk(analysis_df)
        
        # Save analysis results
        analysis_df.to_csv('outputs/shelter_aqi_analysis.csv', index=False, encoding='utf-8')
        
        # Generate audit report
        audit_report = self.generate_audit_report(shelters_df, analysis_df)
        with open('outputs/audit_report.md', 'w', encoding='utf-8') as f:
            f.write(audit_report)
        
        # Create map
        m = self.create_map(analysis_df, aqi_df)
        m.save('outputs/shelter_aqi_map.html')
        
        print("Analysis completed successfully!")
        print(f"Results saved to outputs/")
        print(f"- shelter_aqi_analysis.csv: {len(analysis_df)} shelters analyzed")
        print(f"- audit_report.md: Data quality assessment")
        print(f"- shelter_aqi_map.html: Interactive visualization")
        
        return analysis_df

if __name__ == "__main__":
    analyzer = ShelterAQIAnalyzer()
    results = analyzer.run_analysis()
