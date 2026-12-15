from pathlib import Path
import joblib
import numpy as np
import pandas as pd

# Same mappings used during training
LIGHT_MAP = {
    "Diffused": 1,
    "/": 1,
    "Prefers bright, indirect sunlight.": 2,
    "Bright light": 3,
    "Direct sunlight": 4,
    "Direct sunlight.": 4,
    "6 or more hours of direct sunlight per day.": 5,
}

WATERING_MAP = {
    "Keep moist between watering. Must not be dry between watering": 1,
    "Keep moist between watering. Can be a bit dry between watering": 2,
    "Keep moist between watering. Water when soil is half dry.": 2,
    "Keep moist between watering. Can dry between watering": 3,
    "Change water regularly in the vase. Water when soil is half dry.": 2,
    "Water when soil is half dry. Change water in the vase regularly.": 2,
    "Water when soil is half dry. Can be dry between watering.": 3,
    "Can be dry between watering. Water when soil is half dry.": 3,
    "Water only when dry or when soil is half dry.": 4,
    "Water only when the soil is dry. Must be dry between watering": 5,
    "Water only when dry. Must be dry between watering": 5,
    "Must be dry between watering. Water only when dry.": 5,
}

CLIMATE_MAP = {
    "Subtropical arid": 1,
    "Arid Tropical": 2,
    "Subtropical": 3,
    "Tropical to subtropical": 3,
    "Tropical": 4,
    "Tropical humid": 5,
}


class PlantCareModel:
    # Order matches the scaler fit during training
    FEATURE_COLS = [
        "tempmax.celsius",
        "tempmin.celsius",
        "temp_range",
        "temp_mid",
        "ideal_light_score",
        "tolerated_light_score",
        "watering_score",
        "climate_score",
    ]

    def __init__(self):
        # Load all artifacts produced by the training notebook
        self.base_path = Path(__file__).parent

        model_path = self.base_path / "data/plant_care_model.ubj"
        labels_path = self.base_path / "data/group_labels.ubj"
        scaler_path = self.base_path / "data/scaler_optimal.ubj"
        plants_path = self.base_path / "data/plants_with_features.csv"

        # Fail fast if any artifact is missing rather than later mid-request
        for path in (model_path, labels_path, scaler_path, plants_path):
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}")

        self.model = joblib.load(model_path)
        self.group_labels = joblib.load(labels_path)
        self.scaler = joblib.load(scaler_path)

        # Pre-scale the catalog once so recommend() is just a distance calc
        self.plants = pd.read_csv(plants_path)
        self.plants_scaled = self.scaler.transform(self.plants[self.FEATURE_COLS])

    def prepare_input(self, climate, ideallight, toleratedlight, watering,
                      tempmax_celsius, tempmin_celsius):
        # Build the raw-feature DataFrame the classifier expects
        return pd.DataFrame([{
            "climate": climate,
            "ideallight": ideallight,
            "toleratedlight": toleratedlight,
            "watering": watering,
            "tempmax.celsius": tempmax_celsius,
            "tempmin.celsius": tempmin_celsius,
        }])

    def engineer_features(self, climate, ideallight, toleratedlight, watering,
                          tempmax_celsius, tempmin_celsius):
        # Build the 8 engineered features used for similarity ranking
        # Reject unknown categoricals: silent .get() would distort distances
        if ideallight not in LIGHT_MAP:
            raise ValueError(f"Unknown ideallight value: {ideallight!r}")
        if toleratedlight not in LIGHT_MAP:
            raise ValueError(f"Unknown toleratedlight value: {toleratedlight!r}")
        if watering not in WATERING_MAP:
            raise ValueError(f"Unknown watering value: {watering!r}")
        if climate not in CLIMATE_MAP:
            raise ValueError(f"Unknown climate value: {climate!r}")

        return {
            "tempmax.celsius": tempmax_celsius,
            "tempmin.celsius": tempmin_celsius,
            "temp_range": tempmax_celsius - tempmin_celsius,
            "temp_mid": (tempmax_celsius + tempmin_celsius) / 2,
            "ideal_light_score": LIGHT_MAP[ideallight],
            "tolerated_light_score": LIGHT_MAP[toleratedlight],
            "watering_score": WATERING_MAP[watering],
            "climate_score": CLIMATE_MAP[climate],
        }

    def recommend(self, engineered_features, care_group, n=5):
        # Return the N closest plants from the predicted care group
        # Restrict candidate pool to the predicted group
        mask = (self.plants["care_group"] == care_group).values
        candidates_scaled = self.plants_scaled[mask]
        candidate_names = self.plants.loc[mask, "display_name"].values

        if len(candidate_names) == 0:
            return []

        # Scale the user's features into the same space, then rank by L2 distance
        user_vec = self.scaler.transform(
            pd.DataFrame([engineered_features])[self.FEATURE_COLS]
        )
        distances = np.linalg.norm(candidates_scaled - user_vec, axis=1)
        order = np.argsort(distances)[:n]
        return candidate_names[order].tolist()

    def predict(self, n_recommendations=5, **kwargs):
        # Predict care group and return matching plant recommendations
        # Classifier picks the care group from raw inputs
        X = self.prepare_input(**kwargs)
        care_group = int(self.model.predict(X)[0])
        probabilities = self.model.predict_proba(X)[0]

        # Similarity ranking runs in the engineered numeric space
        engineered = self.engineer_features(**kwargs)
        recommended = self.recommend(engineered, care_group, n=n_recommendations)

        result = {
            "care_group": care_group,
            "label": self.group_labels[care_group],
            "probabilities": {
                self.group_labels[i]: float(p)
                for i, p in enumerate(probabilities)
            },
            "recommended_plants": recommended,
        }

        #print(f"Predicted care group: {care_group} — {result['label']}")
        #print(f"Recommended plants: {recommended}")
        return result

if __name__ == "__main__":
    predictor = PlantCareModel()