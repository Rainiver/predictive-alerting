import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def create_sliding_windows(df, window_size=30, horizon=15):
    """
    Given a dataframe with time series metrics, create (X, y) sliding window pairs.
    
    Args:
        df: DataFrame containing 'cpu_usage', 'memory_usage', and 'incident' columns.
        window_size (W): Number of past time steps to look at (e.g., 30 mins).
        horizon (H): Number of future time steps where we predict if an incident occurs (e.g., next 15 mins).
        
    Returns:
        X: Numpy array of shape (num_samples, window_size * num_features)
        y: Numpy array of shape (num_samples,) containing binary labels.
    """
    
    features = df[['cpu_usage', 'memory_usage']].values
    labels = df['incident'].values
    
    num_samples = len(df) - window_size - horizon + 1
    
    X = []
    y = []
    
    print(f"Creating sliding windows (W={window_size}, H={horizon})...")
    for i in range(num_samples):
        # The window of past W steps
        window = features[i:i+window_size]
        # Flatten the window because Random Forest expects 2D array (samples, features)
        X.append(window.flatten())
        
        # The horizon of future H steps
        future_labels = labels[i+window_size:i+window_size+horizon]
        
        # Label is 1 if any incident occurs in the horizon
        y.append(1 if np.any(future_labels == 1) else 0)
        
    X = np.array(X)
    y = np.array(y)
    
    print(f"Generated {len(X)} window samples. Positive class: {y.sum()} ({y.sum()/len(y)*100:.2f}%)")
    return X, y

def load_and_preprocess_data(filepath='data/synthetic_metrics.csv', window_size=30, horizon=15, test_size=0.2):
    """
    Load data, create windows, and perform a time-based train/test split.
    """
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    X, y = create_sliding_windows(df, window_size, horizon)
    
    # Time-based split to avoid data leakage (don't use random shuffle!)
    split_index = int(len(X) * (1 - test_size))
    
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    
    # Important to return the dataframe or at least timestamps for the test set if we want to plot later
    # Keep track of timestamps corresponding to the end of the window for test set
    test_timestamps = df['timestamp'].iloc[split_index + window_size - 1 : split_index + window_size - 1 + len(X_test)].values
    
    return X_train, X_test, y_train, y_test, test_timestamps

if __name__ == '__main__':
    # Test the data preprocessing
    load_and_preprocess_data()
