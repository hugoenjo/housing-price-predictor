
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from housing_predictor.predict import predict_house


app = FastAPI(
    title="California Housing Price Predictor",
    description="API for predicting California housing prices using a trained Random Forest model.",
    version="1.0.0"
)


class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0)
    HouseAge: float = Field(gt=0)
    AveRooms: float = Field(gt=0)
    AveBedrms: float = Field(gt=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float = Field(ge=32, le=42)
    Longitude: float = Field(ge=-125, le=-114)


class PredictionResponse(BaseModel):
    predicted_value: float
    predicted_price_usd: float
    currency: str = "USD"


@app.get("/")
def home():
    return {
        "message": "California Housing Price Predictor API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures):
    try:
        house = features.model_dump()

        # Recreate engineered features from training.
        house["RoomsPerOccupant"] = (
            house["AveRooms"] / house["AveOccup"]
        )

        house["BedroomsRatio"] = (
            house["AveBedrms"] / house["AveRooms"]
        )

        prediction = predict_house(house)

        return PredictionResponse(
            predicted_value=round(float(prediction), 4),
            predicted_price_usd=round(float(prediction) * 100000, 2)
        )

    except FileNotFoundError as error:
        raise HTTPException(status_code=500, detail=str(error))
