from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    MODEL_PATH: str = Field(default="./model", description="Path to local model directory")
    MODEL_NAME: str = Field(default="dmis-lab/biobert-base-cased-v1.2", description="HuggingFace model identifier")
    MAX_LENGTH: int = Field(default=512, ge=64, le=2048)
    CONFIDENCE_THRESHOLD: float = Field(default=0.2, ge=0.0, le=1.0)
    APP_NAME: str = "NutriCheck API"
    DEBUG: bool = False

    # Optional: add these if you plan to scale
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False  # allows lowercase env vars too
    }

settings = Settings()