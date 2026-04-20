from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.services.nlp_service import nlp_service

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        model_loaded=nlp_service.is_ready()
    )