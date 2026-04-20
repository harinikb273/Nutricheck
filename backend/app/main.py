from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import predict, health
from app.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    description="NLP-based Nutrient Deficiency Detection from Clinical Reports",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(predict.router, tags=["Prediction"])


@app.get("/")
def root():
    return {"message": "NutriCheck API is running."}