import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("emotion_drift_prediction")

with mlflow.start_run(run_name="Test Run"):
    mlflow.log_param("a", 1)
    mlflow.log_metric("b", 2.0)

print("Done")