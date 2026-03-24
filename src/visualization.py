import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def plot_feature_importance(model, feature_names, output_path='reports/feature_importance.png', title="Feature Importance"):
    """
    Plots feature importance for tree-based models (Random Forest, Gradient Boosting).
    
    Args:
        model: Trained tree-based model (must have feature_importances_ attribute).
        feature_names (list): List of feature names corresponding to the model inputs.
        output_path (str): Path to save the resulting PNG image.
        title (str): Title of the plot.
    """
    if not hasattr(model, 'feature_importances_'):
        raise ValueError("Model does not have 'feature_importances_' attribute. Ensure it's a tree-based model.")

    # Create DataFrame for easy sorting
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    })

    # Sort descending
    importance_df = importance_df.sort_values(by='Importance', ascending=False)

    # Create plot
    plt.figure(figsize=(10, 6))
    plt.barh(importance_df['Feature'], importance_df['Importance'], color='skyblue')
    plt.xlabel('Importance')
    plt.title(title)
    plt.gca().invert_yaxis()  # Most important at the top
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()

    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save and close
    plt.savefig(output_path)
    plt.close()
    print(f"Feature importance plot saved to {output_path}")


def plot_model_comparison(results_dict, output_path='reports/model_comparison.png', title="Model Performance Comparison (RMSE)"):
    """
    Plots model performance comparison and highlights the best performing model.
    
    Args:
        results_dict (dict): Dictionary of {model_name: rmse_score}.
        output_path (str): Path to save the resulting PNG image.
        title (str): Title of the plot.
    """
    # Create DataFrame
    comparison_df = pd.DataFrame({
        'Model': list(results_dict.keys()),
        'RMSE': list(results_dict.values())
    })

    # Find the best model (min RMSE)
    best_model_idx = comparison_df['RMSE'].idxmin()
    
    # Define colors: highlight best with a distinct color
    colors = ['skyblue'] * len(comparison_df)
    colors[best_model_idx] = 'salmon'  # Highlight color

    # Create plot
    plt.figure(figsize=(10, 6))
    bars = plt.bar(comparison_df['Model'], comparison_df['RMSE'], color=colors)
    plt.ylabel('RMSE (Lower is Better)')
    plt.title(title)
    plt.xticks(rotation=45, ha='right')
    
    # Add values on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, round(yval, 4), ha='center', va='bottom')

    plt.tight_layout()

    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save and close
    plt.savefig(output_path)
    plt.close()
    print(f"Model comparison plot saved to {output_path}")

if __name__ == "__main__":
    # Example usage for testing
    from sklearn.ensemble import RandomForestRegressor
    X = np.random.rand(100, 4)
    y = np.random.rand(100)
    features = ['Feature A', 'Feature B', 'Feature C', 'Feature D']
    
    m = RandomForestRegressor(n_estimators=10)
    m.fit(X, y)
    
    plot_feature_importance(m, features)
    
    # Test model comparison
    results = {
        "Linear Regression": 0.25,
        "Random Forest": 0.18,
        "Gradient Boosting": 0.12
    }
    plot_model_comparison(results)
