from contextlib import asynccontextmanager
from dataclasses import asdict

from entities.Plant import Plant
from entities.Sensor import Sensor
from entities.Watering import Watering

from fastapi import FastAPI

from api.plant_api_controller import router as plant_router
from api.pump_time_api_controller import router as pump_router
from api.plant_cluster_api_controller import router as cluster_router
from api.plant_care_api_controller import router as care_router
from api.graph_api import router as graph_router

from models.pump_time.pump_time_model import PumpTimeModel
from models.indoor_dataset.plant_cluster_model import PlantClusterModel
from models.house_set.PlantCareModelWithRecommendations import PlantCareModel


ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading PumpTimeModel Singleton...")
    ml_models["pump_time"] = PumpTimeModel()

    print("Loading PlantClusterModel Singleton...")
    ml_models["plant_cluster"] = PlantClusterModel()

    print("Loading PlantCareModel Singleton...")
    ml_models["plant_care"] = PlantCareModel()

    yield

    ml_models.clear()


app = FastAPI(title="Plantify ML API", lifespan=lifespan)

app.include_router(plant_router)
app.include_router(pump_router)
app.include_router(cluster_router)
app.include_router(care_router)

app.include_router(graph_router)



def dummy():
    plant = Plant(username="John", MAC="124123", name="Patrik", optimal_temperature=20, optimal_air_humidity=20,
                  optimal_soil_humidity=20, optimal_light_intensity=1000)
    sensors = list[Sensor]()
    waterings = list[Watering]()
    for i in range(0, 10):
        sensors.append(Sensor(temperature=i, plant_mac=plant.MAC, soil_humidity=i, air_humidity=i, light_intensity=i))
        waterings.append(Watering(plant_mac=plant.MAC, ))
    plant.sensors = sensors
    plant.waterings = waterings
    return plant


@app.get("/")
async def root():
    return ({"message": "Plantify API is running"})

@app.get("/data")
async def dummy_api():
    return asdict(dummy())

