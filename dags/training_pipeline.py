from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import sys
import os
import pandas as pd
import joblib

# Add project root to path for imports
sys.path.append('/opt/airflow')

# Import our modular functions
from src.data_loader import load_california_data
from src.feature_engineering import engineer_features
from src.preprocess import preprocess_data
from src.train_model import get_models, evaluate_model, train_selected_models
from src.mlflow_utils import get_logger
from src.visualization import plot_feature_importance, plot_model_comparison

# Default arguments for the DAG
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# Modular Task Functions
def load_data_task(**kwargs):
    df = load_california_data()
    path = '/tmp/raw_data.pkl'
    df.to_pickle(path)
    kwargs['ti'].xcom_push(key='raw_data_path', value=path)

def engineering_task(**kwargs):
    path = kwargs['ti'].xcom_pull(key='raw_data_path', task_ids='load_data')
    df = pd.read_pickle(path)
    df = engineer_features(df)
    out_path = '/tmp/engineered_data.pkl'
    df.to_pickle(out_path)
    kwargs['ti'].xcom_push(key='engineered_data_path', value=out_path)

def preprocess_task(**kwargs):
    path = kwargs['ti'].xcom_pull(key='engineered_data_path', task_ids='feature_engineering')
    df = pd.read_pickle(path)
    X_processed, y, scaler = preprocess_data(df, target_column='MedHouseVal')
    
    # Save intermediate components
    x_path = '/tmp/x_processed.pkl'
    y_path = '/tmp/y_processed.pkl'
    s_path = '/tmp/scaler.pkl'
    joblib.dump(X_processed, x_path)
    joblib.dump(y, y_path)
    joblib.dump(scaler, s_path)
    
    kwargs['ti'].xcom_push(key='processed_paths', value={'x': x_path, 'y': y_path, 'scaler': s_path})

def train_evaluate_task(**kwargs):
    paths = kwargs['ti'].xcom_pull(key='processed_paths', task_ids='preprocess_data')
    X = joblib.load(paths['x'])
    y = joblib.load(paths['y'])
    
    # Split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train
    logger = get_logger("Airflow_Housing_Pipeline")
    trained_models, results = train_selected_models(X_train, y_train, X_test, y_test, logger=logger)
    
    # Find winner
    best_model_name = min(results, key=lambda x: results[x]['rmse'])
    
    # Store results for saving
    kwargs['ti'].xcom_push(key='training_results', value={'best_model_name': best_model_name, 'results': results})
    
    # Save best model temporarily
    m_path = f'/tmp/best_model.pkl'
    joblib.dump(trained_models[best_model_name], m_path)
    kwargs['ti'].xcom_push(key='best_model_path', value=m_path)

def save_model_task(**kwargs):
    training_info = kwargs['ti'].xcom_pull(key='training_results', task_ids='train_evaluate')
    model_path = kwargs['ti'].xcom_pull(key='best_model_path', task_ids='train_evaluate')
    best_model_name = training_info['best_model_name']
    
    target_dir = '/opt/airflow/models'
    os.makedirs(target_dir, exist_ok=True)
    
    # Load and save to final location
    model = joblib.load(model_path)
    final_path = os.path.join(target_dir, 'model.pkl')
    joblib.dump(model, final_path)
    
    print(f"Successfully saved {best_model_name} to {final_path}")

# DAG Definition
with DAG(
    'ml_training_pipeline_v2',
    default_args=default_args,
    description='Modular ML training pipeline with granular steps',
    schedule_interval='@daily',
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=['ml', 'modular'],
) as dag:

    t1 = PythonOperator(task_id='load_data', python_callable=load_data_task)
    t2 = PythonOperator(task_id='feature_engineering', python_callable=engineering_task)
    t3 = PythonOperator(task_id='preprocess_data', python_callable=preprocess_task)
    t4 = PythonOperator(task_id='train_evaluate', python_callable=train_evaluate_task)
    t5 = PythonOperator(task_id='save_model', python_callable=save_model_task)

    t1 >> t2 >> t3 >> t4 >> t5
