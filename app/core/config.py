from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_env: str = "development"
    data_path: str = "data/sample_property_prices.csv"
    model_dir: str = "artifacts/models"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "prophetai-india"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"
    enable_llm: bool = True
    aws_region: str = "ap-south-1"
    s3_bucket: str = ""
    s3_model_prefix: str = "models/"
    log_level: str = "INFO"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()

SUPPORTED_CITIES = [
    "Mumbai", "Pune", "Hyderabad", "Chennai", "Bangalore", "Delhi NCR",
    "Gurgaon", "Noida", "Chandigarh", "Nagpur", "Kolkata", "Ahmedabad", "Jaipur"
]
