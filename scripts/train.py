import json
from pathlib import Path
import pandas as pd
import mlflow
from app.core.config import settings, SUPPORTED_CITIES
from app.forecasting.models import train_city_models

def main():
    data = pd.read_csv(settings.data_path)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)
    output = Path(settings.model_dir)
    all_metrics = {}
    with mlflow.start_run(run_name="multi-city-training"):
        mlflow.log_param("dataset", settings.data_path)
        mlflow.log_param("cities", len(SUPPORTED_CITIES))
        for city in SUPPORTED_CITIES:
            metrics = train_city_models(data, city, output)
            all_metrics[city] = metrics
            for name, value in metrics.items():
                mlflow.log_metric(f"{city.replace(' ', '_')}_{name}", value)
        output.mkdir(parents=True, exist_ok=True)
        metrics_path = Path("artifacts/metrics.json")
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(all_metrics, indent=2))
        mlflow.log_artifacts(str(output), artifact_path="models")
        mlflow.log_artifact(str(metrics_path))
    print(json.dumps(all_metrics, indent=2))

if __name__ == "__main__":
    main()
