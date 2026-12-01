from pydantic import BaseModel, Field


class CatMeowFeatures(BaseModel):
    mfcc_1: float
    mfcc_2: float
    mfcc_3: float
    mfcc_4: float
    mfcc_5: float
    mfcc_6: float
    mfcc_7: float
    mfcc_8: float
    mfcc_9: float
    mfcc_10: float
    mfcc_11: float
    mfcc_12: float
    mfcc_13: float
    mfcc_14: float
    mfcc_15: float
    mfcc_16: float
    mfcc_17: float
    mfcc_18: float
    mfcc_19: float
    mfcc_20: float
    zcr: float = Field(..., ge=0.0, description="Zero-crossing rate")
    spectral_centroid: float = Field(..., ge=0.0, description="Spectral centroid")


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    probabilities: dict[str, float]
    model_version: str
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_alias: str
    model_version: str
