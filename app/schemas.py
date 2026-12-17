from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional

class ForecastRequest(BaseModel):
    city: str
    bhk: int = Field(ge=1, le=10)
    property_type: Literal["apartment", "villa", "independent_house"] = "apartment"
    target_year: int = Field(ge=2025, le=2045)
    area_sqft: float = Field(default=1000, gt=100, le=20000)
    model: Literal["prophet", "xgboost", "ensemble"] = "ensemble"
    locality: Optional[str] = None

    @field_validator("city")
    @classmethod
    def normalize_city(cls, value: str) -> str:
        return value.strip().title()

class NaturalLanguageRequest(BaseModel):
    question: str = Field(min_length=8, max_length=1500)

class ForecastResponse(BaseModel):
    city: str
    target_year: int
    bhk: int
    area_sqft: float
    predicted_price_per_sqft_inr: float
    estimated_total_price_inr: float
    model: str
    lower_total_price_inr: Optional[float] = None
    upper_total_price_inr: Optional[float] = None
    interval_source: Optional[str] = None
    data_notice: str
    assumptions: list[str]
