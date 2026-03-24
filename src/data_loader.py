import pandas as pd
from sklearn.datasets import fetch_california_housing
import os

def load_csv_data(file_path):
    """
    Loads a dataset from a CSV file using pandas.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"CSV file not found at: {file_path}")
    return pd.read_csv(file_path)

def load_california_data():
    """
    Loads the California Housing dataset from sklearn.
    """
    print("Fetching California Housing dataset...")
    data = fetch_california_housing()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['MedHouseVal'] = data.target
    return df

if __name__ == "__main__":
    # Test sklearn loader
    df_cal = load_california_data()
    print("California Data Head:")
    print(df_cal.head())
    
    # Test CSV loader if sample data exists
    sample_path = os.path.join("data", "housing.csv")
    if os.path.exists(sample_path):
        df_csv = load_csv_data(sample_path)
        print("\nCSV Data Head:")
        print(df_csv.head())
