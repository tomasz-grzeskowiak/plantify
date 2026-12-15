from fastapi import APIRouter, HTTPException, Query
from grpc import RpcError, StatusCode
from pydantic import BaseModel
from typing import List

from entities.Sensor import Sensor
from models.indoor_dataset.plant_cluster_model import  PlantClusterModel
from grpc_clients.plant_grpc_client import plant_grpc_client

router = APIRouter(prefix="/plantcluster", tags=["Cluster"])

client = plant_grpc_client()
cluster_predictor = PlantClusterModel()

class ClusterRequest(BaseModel):
    height: float
    leaf_count: int
    new_growth_count: int
    watering_amount_ml: float
    watering_frequency: int
    soil_type: str


@router.post("/{username}/{plant_MAC}")
async def get_plant_cluster(username: str, plant_MAC: str, request_body: ClusterRequest):
    try:
        plant_data = await client.get_plant(
            username=username,
            plant_MAC=plant_MAC,
            number_of_readings=10,
            number_of_waterings=1
        )

        formatted_sensor_list = []
        for reading in plant_data.get("previousSensorData", []):
            formatted_sensor_list.append({
                "temperature": reading["Temperature"],
                "humidity": reading["AirHumidity"],
                "soil_moisture": reading["SoilHumidity"],
                "light_intensity": reading["LightIntensity"]
            })

        if not formatted_sensor_list and "sensorData" in plant_data:
            current = plant_data["sensorData"]
            formatted_sensor_list.append({
                "temperature": current["Temperature"],
                "humidity": current["AirHumidity"],
                "soil_moisture": current["SoilHumidity"],
                "light_intensity": current["LightIntensity"]
            })

        model_input = {
            "height": request_body.height,
            "leaf_count": request_body.leaf_count,
            "new_growth_count": request_body.new_growth_count,
            "watering_amount_ml": request_body.watering_amount_ml,
            "watering_frequency": request_body.watering_frequency,
            "soil_type": request_body.soil_type,
            "sensor_readings": formatted_sensor_list
        }

        prediction_result = cluster_predictor.predict(**model_input)

        return prediction_result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))