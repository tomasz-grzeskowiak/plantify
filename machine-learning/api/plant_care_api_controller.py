from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from models.house_set.PlantCareModelWithRecommendations import PlantCareModel

router = APIRouter(prefix="/plantcare", tags=["Plant Care & Recommendations"])

care_predictor = PlantCareModel()


class CareRequest(BaseModel):
    climate: str
    ideallight: str
    toleratedlight: str
    watering: str
    tempmax_celsius: float
    tempmin_celsius: float
    n_recommendations: int = 5


@router.post("/recommend")
async def get_plant_recommendations(body: CareRequest):
    try:
        model_input = {
            "climate": body.climate,
            "ideallight": body.ideallight,
            "toleratedlight": body.toleratedlight,
            "watering": body.watering,
            "tempmax_celsius": body.tempmax_celsius,
            "tempmin_celsius": body.tempmin_celsius,
        }

        prediction_result = care_predictor.predict(
            n_recommendations=body.n_recommendations,
            **model_input
        )

        return prediction_result

    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))