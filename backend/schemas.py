from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class EmailInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    subject: str = ""
    body: str = ""

    @property
    def text(self):
        return f"{self.subject} {self.body}".strip()

    @model_validator(mode="after")
    def require_text(self):
        if not self.text.strip():
            raise ValueError("Enter a subject or body.")
        return self


class BatchInput(BaseModel):
    emails: list[EmailInput]


class Prediction(BaseModel):
    prediction_id: str
    timestamp: datetime
    predicted_class: Literal["Ham", "Spam"]
    decision_score: float
    processing_ms: float
    char_count: int
    word_count: int
    source: Literal["manual", "CSV", "EML"]
    model_version: str


class EmlPrediction(BaseModel):
    prediction: Prediction
    subject: str
    body: str


class History(BaseModel):
    items: list[Prediction]
    total: int
    page: int
    page_size: int


class DailyActivity(BaseModel):
    day: str
    count: int


class Analytics(BaseModel):
    total: int
    spam: int
    ham: int
    average_latency_ms: float
    activity: list[DailyActivity]
