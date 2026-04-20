from pydantic import BaseModel
from typing import List, Optional

class ReportInput(BaseModel):
    text: str
    patient_id: Optional[str] = None

class NutrientDeficiency(BaseModel):
    nutrient: str          # e.g., "Iron", "Vitamin D"
    status: str            # "deficient" | "borderline" | "normal"
    confidence: float
    evidence: List[str]    # supporting text snippets

class PredictionResponse(BaseModel):
    patient_id: Optional[str]
    deficiencies: List[NutrientDeficiency]
    summary: str
    raw_entities: List[dict]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool