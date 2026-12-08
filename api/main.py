from typing import Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.predictor import MentalHealthPredictor

ALLOWED_ORIGINS = [
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


class TeenInputSchema(BaseModel):
    age: int = Field(..., ge=13, le=19)
    gender: Literal["male", "female"]
    daily_social_media_hours: float = Field(..., ge=1.0, le=8.0)
    platform_usage: Literal["TikTok", "Instagram", "Both"]
    sleep_hours: float = Field(..., ge=4.0, le=9.0)
    screen_time_before_sleep: float = Field(..., ge=0.5, le=3.0)
    academic_performance: float = Field(..., ge=2.0, le=4.0)
    physical_activity: float = Field(..., ge=0.0, le=2.0)
    social_interaction_level: Literal["low", "medium", "high"]
    stress_level: int = Field(..., ge=1, le=10)
    anxiety_level: int = Field(..., ge=1, le=10)
    addiction_level: int = Field(..., ge=1, le=10)
    user_name: str | None = Field(default=None, max_length=60)


app = FastAPI(
    title="MentalQuotient API",
    description="Teen Depression Classification & Personalized Recommendation Service",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

predictor = MentalHealthPredictor()


@app.get("/")
@app.get("/health")
def health_check() -> dict:
    return {"status": "online", "service": "MentalQuotient-v2 API"}


@app.post("/predict")
def predict_mental_health(payload: TeenInputSchema) -> dict:
    user_data = payload.model_dump()
    return predictor.predict(user_data)
