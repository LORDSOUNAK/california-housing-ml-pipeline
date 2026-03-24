from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

def evaluate_model(model, X, y):
    """
    Evaluates the model and returns performance metrics.
    """
    predictions = model.predict(X)
    
    mse = mean_squared_error(y, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, predictions)
    
    # We'll avoid printing inside the function to keep it modular for loops
    return {"rmse": rmse, "r2": r2}

if __name__ == "__main__":
    from sklearn.linear_model import LinearRegression
    import numpy as np
    X = np.array([[1], [2], [3]])
    y = np.array([1, 2, 3])
    model = LinearRegression().fit(X, y)
    evaluate_model(model, X, y)
