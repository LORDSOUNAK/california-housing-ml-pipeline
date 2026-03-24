import mlflow
import mlflow.sklearn
import os

class MLflowLogger:
    """
    Utility class for MLflow experiment tracking.
    """
    def __init__(self, experiment_name="Housing_Pipeline_Experiment"):
        self.experiment_name = experiment_name
        mlflow.set_experiment(self.experiment_name)

    def start_run(self, run_name=None):
        """
        Starts an MLflow run.
        """
        return mlflow.start_run(run_name=run_name)

    def log_params(self, params):
        """
        Logs a dictionary of parameters.
        """
        mlflow.log_params(params)

    def log_metrics(self, metrics):
        """
        Logs a dictionary of metrics.
        """
        mlflow.log_metrics(metrics)

    def log_model(self, model, artifact_path="model"):
        """
        Logs a trained sklearn model.
        """
        mlflow.sklearn.log_model(model, artifact_path)
        print(f"Model logged to MLflow as artifact '{artifact_path}'")

def get_logger(experiment_name="Housing_Pipeline_Experiment"):
    return MLflowLogger(experiment_name)
