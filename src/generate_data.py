import numpy as np
import pandas as pd
import os

def generate_synthetic_data(num_samples=20000, num_incidents=100, random_seed=42):
    np.random.seed(random_seed)
    
    print("Generating baseline metrics with seasonality...")
    # Time index - 1 minute frequency
    time_index = pd.date_range(start='2024-01-01', periods=num_samples, freq='1min')
    
    # Baseline normal metrics
    cpu = np.random.normal(loc=40.0, scale=4.0, size=num_samples)
    mem = np.random.normal(loc=50.0, scale=3.0, size=num_samples)
    
    # Seasonality (daily cycle - 1440 mins)
    seasonality = 10 * np.sin(2 * np.pi * np.arange(num_samples) / 1440.0)
    cpu += seasonality
    mem += seasonality
    
    df = pd.DataFrame({'timestamp': time_index, 'cpu_usage': cpu, 'memory_usage': mem, 'incident': 0})
    
    # Ensure realistic bounds
    df['cpu_usage'] = df['cpu_usage'].clip(0, 100)
    df['memory_usage'] = df['memory_usage'].clip(0, 100)
    
    print(f"Injecting {num_incidents} anomalous incidents and warning patterns...")
    # Inject incidents. Keep them somewhat spaced out to avoid overlapping too much.
    # Make sure we don't start too close to beginning or end
    min_spacing = 60
    incident_indices = []
    
    attempts = 0
    while len(incident_indices) < num_incidents and attempts < 10000:
        idx = np.random.randint(min_spacing * 2, num_samples - min_spacing * 2)
        # Check if it's far enough from existing incidents
        if all(abs(idx - existing_idx) > min_spacing for existing_idx in incident_indices):
            incident_indices.append(idx)
        attempts += 1
            
    for idx in incident_indices:
        # 1. The Incident itself (spike in CPU and Mem for a few minutes)
        incident_length = np.random.randint(2, 8)
        df.loc[idx:idx+incident_length, 'cpu_usage'] = np.random.normal(95, 2, incident_length + 1)
        df.loc[idx:idx+incident_length, 'memory_usage'] = np.random.normal(90, 3, incident_length + 1)
        df.loc[idx:idx+incident_length, 'incident'] = 1
        
        # 2. The Warning Pattern leading up to the incident (e.g. resource leak, CPU creeping up)
        # Random warning length between 10 and 30 minutes
        warning_length = np.random.randint(10, 31)
        start_idx = idx - warning_length
        
        # Target CPU right before incident
        target_cpu = 85.0
        current_cpu = df.loc[start_idx, 'cpu_usage']
        
        if current_cpu < target_cpu:
            # Gradually increase CPU leading up to the incident
            step = (target_cpu - current_cpu) / warning_length
            
            # Add some linear trend + noise
            trend = np.arange(1, warning_length + 1) * step
            noise = np.random.normal(0, 1.5, warning_length)
            
            # Apply trend
            df.loc[start_idx:idx-1, 'cpu_usage'] += (trend + noise)
            
            # Memory creeping up a bit as well
            df.loc[start_idx:idx-1, 'memory_usage'] += (trend * 0.4 + np.random.normal(0, 1, warning_length))
            
    df['cpu_usage'] = df['cpu_usage'].clip(0, 100)
    df['memory_usage'] = df['memory_usage'].clip(0, 100)

    os.makedirs('data', exist_ok=True)
    out_path = 'data/synthetic_metrics.csv'
    df.to_csv(out_path, index=False)
    print(f"Dataset saved to {out_path}.")
    print(f"Total samples: {len(df)}, Total incidents: {df['incident'].sum()} (across {len(incident_indices)} events).")

if __name__ == '__main__':
    generate_synthetic_data()
