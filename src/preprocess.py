from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

def handle_missing_values(X, strategy='median'):
    """
    Imputes missing values in the dataset.
    """
    print(f"Handling missing values using {strategy} strategy...")
    imputer = SimpleImputer(strategy=strategy)
    return imputer.fit_transform(X)

def normalize_data(X):
    """
    Normalizes/Scales numeric features.
    """
    print("Normalizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

def split_dataset(X, y, test_size=0.2, random_state=42):
    """
    Splits the dataset into training and testing sets.
    """
    print(f"Splitting dataset (test_size={test_size})...")
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def preprocess_data(df, target_column):
    """
    Combined pipeline for cleaning and scaling.
    Useful for the training script and API.
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    X_imputed = handle_missing_values(X)
    X_scaled, scaler = normalize_data(X_imputed)
    
    return X_scaled, y, scaler

if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame({'a': [1, np.nan, 3], 'target': [1, 2, 3]})
    X_processed, y, scaler = preprocess_data(df, 'target')
    X_train, X_test, y_train, y_test = split_dataset(X_processed, y)
    print(f"X_train shape: {X_train.shape}")
