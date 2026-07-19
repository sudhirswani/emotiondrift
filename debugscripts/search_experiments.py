import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

print("Tracking URI:", mlflow.get_tracking_uri())

for exp in mlflow.search_experiments():
    print(exp.name)