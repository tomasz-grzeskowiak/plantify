from pathlib import Path
import joblib
import pandas as pd


class PlantCareModel:
    def __init__(self):
        # Load the trained pipeline, cluster labels, and per-group plant lists
        base = Path(__file__).parent
        self.model = joblib.load(base / "data/plant_care_model.ubj")
        self.group_labels = joblib.load(base / "data/group_labels.ubj")
        self.plants_by_group = pd.read_csv(base / "data/plants_by_group.csv")

    def predict(self, climate, ideallight, toleratedlight, watering,
                tempmax_celsius, tempmin_celsius, n_recommendations=5):
        # Build a single row frame matching the training style
        X = pd.DataFrame([{
            "climate": climate,
            "ideallight": ideallight,
            "toleratedlight": toleratedlight,
            "watering": watering,
            "tempmax.celsius": tempmax_celsius,
            "tempmin.celsius": tempmin_celsius,
        }])

        # Predict the care group and pick the first plants from that group
        care_group = int(self.model.predict(X)[0])
        recommended = self.plants_by_group.loc[
            self.plants_by_group["care_group"] == care_group,
            "display_name",
        ].tolist()[:n_recommendations]

        return {
            "care_group": care_group,
            "label": self.group_labels[care_group],
            "recommended_plants": recommended,
        }