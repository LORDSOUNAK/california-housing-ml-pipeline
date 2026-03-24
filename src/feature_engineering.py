import pandas as pd

def add_rooms_per_household(df):
    """
    Calculates average rooms per household.
    (In California dataset, AveRooms is already this, but we'll ensure the column name for consistency).
    """
    if 'AveRooms' in df.columns:
        df['rooms_per_household'] = df['AveRooms']
    return df

def add_population_per_household(df):
    """
    Calculates average population per household.
    (In California dataset, AveOccup is already this).
    """
    if 'AveOccup' in df.columns:
        df['population_per_household'] = df['AveOccup']
    return df

def add_bedroom_ratio(df):
    """
    Calculates the ratio of bedrooms to total rooms.
    """
    if 'AveBedrms' in df.columns and 'AveRooms' in df.columns:
        df['bedroom_ratio'] = df['AveBedrms'] / df['AveRooms']
    return df

def engineer_features(df):
    """
    Master function to apply all feature engineering steps.
    """
    print("Engineering features...")
    df = df.copy()
    
    df = add_rooms_per_household(df)
    df = add_population_per_household(df)
    df = add_bedroom_ratio(df)
    
    return df

if __name__ == "__main__":
    # Test feature engineering
    data = {
        'AveRooms': [5, 6],
        'AveOccup': [3, 2],
        'AveBedrms': [1, 1.2]
    }
    df = pd.DataFrame(data)
    df_engineered = engineer_features(df)
    print(df_engineered)
