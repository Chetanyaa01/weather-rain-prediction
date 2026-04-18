import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

class WeatherDataGenerator:
    def __init__(self):
        self.weather_conditions = ['Clear', 'Clouds', 'Rain', 'Thunderstorm', 'Drizzle', 'Mist']
        
    def generate_weather_data(self, n_samples=10000):
        """Generate synthetic weather data for rain prediction"""
        
        data = {
            'temperature': np.random.uniform(-10, 40, n_samples),
            'humidity': np.random.uniform(20, 100, n_samples),
            'pressure': np.random.uniform(980, 1050, n_samples),
            'wind_speed': np.random.uniform(0, 30, n_samples),
            'cloud_cover': np.random.uniform(0, 100, n_samples),
            'visibility': np.random.uniform(0, 20, n_samples),
            'dew_point': np.random.uniform(-15, 25, n_samples),
            'precipitation': np.random.uniform(0, 50, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Generate rain condition based on features
        rain_probability = (
            (df['humidity'] > 70) * 0.3 +
            (df['cloud_cover'] > 60) * 0.2 +
            (df['precipitation'] > 5) * 0.3 +
            (df['pressure'] < 1000) * 0.1 +
            (df['wind_speed'] > 15) * 0.1
        )
        
        # Add some randomness
        rain_probability += np.random.uniform(-0.1, 0.1, n_samples)
        
        # Normalize to [0, 1]
        rain_probability = np.clip(rain_probability, 0, 1)
        
        # Binary classification: will it rain?
        df['rain'] = (rain_probability > 0.5).astype(int)
        
        # Add some non-linear relationships
        df.loc[df['humidity'] > 85, 'rain'] = 1
        df.loc[(df['humidity'] < 40) & (df['cloud_cover'] < 30), 'rain'] = 0
        
        return df
    
    def generate_time_series_data(self, n_days=365):
        """Generate time series weather data"""
        start_date = datetime(2024, 1, 1)
        dates = [start_date + timedelta(days=x) for x in range(n_days)]
        
        data = []
        for date in dates:
            # Seasonal patterns
            day_of_year = date.timetuple().tm_yday
            seasonal_temp = 15 + 10 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            
            daily_data = {
                'date': date,
                'temperature': seasonal_temp + np.random.normal(0, 5),
                'humidity': 60 + 20 * np.sin(2 * np.pi * (day_of_year - 150) / 365) + np.random.normal(0, 10),
                'pressure': 1013 + 15 * np.sin(2 * np.pi * (day_of_year - 200) / 365) + np.random.normal(0, 5),
                'wind_speed': np.random.gamma(2, 2, 1)[0],
                'cloud_cover': np.random.uniform(0, 100),
                'precipitation': max(0, np.random.exponential(2, 1)[0])
            }
            
            # Rain condition
            if daily_data['humidity'] > 75 and daily_data['cloud_cover'] > 60:
                daily_data['rain'] = 1
            elif daily_data['precipitation'] > 2:
                daily_data['rain'] = 1
            else:
                daily_data['rain'] = 0
                
            data.append(daily_data)
        
        return pd.DataFrame(data)
    
    def save_data(self, filename='weather_data.csv'):
        """Generate and save weather data"""
        df = self.generate_weather_data(10000)
        df.to_csv(filename, index=False)
        print(f"Data saved to {filename}")
        return df

if __name__ == "__main__":
    generator = WeatherDataGenerator()
    
    # Generate standard dataset
    df = generator.save_data('weather_data.csv')
    print(f"Generated {len(df)} samples")
    print(f"Rain percentage: {df['rain'].mean() * 100:.2f}%")
    print("\nSample data:")
    print(df.head())
    
    # Generate time series data
    ts_df = generator.generate_time_series_data(365)
    ts_df.to_csv('weather_timeseries.csv', index=False)
    print(f"\nTime series data saved with {len(ts_df)} days")