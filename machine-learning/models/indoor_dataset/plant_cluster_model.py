from pathlib import Path
import joblib
import pandas as pd

class PlantClusterModel:

    def __init__(self):

        self.base_path = Path(__file__).parent

        # Load saved models
        self.model = joblib.load(
            self.base_path / "cluster_model.ubj"
        )

        self.scaler = joblib.load(
            self.base_path / "scaler.ubj"
        )

        self.pca = joblib.load(
            self.base_path / "pca.ubj"
        )

        self.feature_columns = joblib.load(
            self.base_path / "feature_columns.ubj"
        )

    def prepare_input(
            self,
            height,
            leaf_count,
            new_growth_count,
            watering_amount_ml,
            watering_frequency,
            soil_type,
            sensor_readings
    ):
        """
        sensor_readings should look like:

        [
            {
                "temperature": 24,
                "humidity": 60,
                "soil_moisture": 45,
                "light_intensity": 700
            },
            ...
        ]
        """

        # Convert sensor readings to DataFrame
        sensor_df = pd.DataFrame(sensor_readings)

        # ===== SENSOR AVERAGES =====

        temperature_mean = sensor_df["temperature"].mean()

        humidity_mean = sensor_df["humidity"].mean()

        soil_moisture_mean = sensor_df["soil_moisture"].mean()

        light_intensity_mean = sensor_df["light_intensity"].mean()

        # ===== NUMERICAL FEATURES =====

        numerical_features = {

            # User questionnaire values
            "Height_cm_mean": height,

            "Leaf_Count_mean": leaf_count,

            "New_Growth_Count_mean": new_growth_count,

            "Watering_Amount_ml_mean": watering_amount_ml,

            "Watering_Frequency_days_mean": watering_frequency,

            # Sensor averages
            "Room_Temperature_C_mean": temperature_mean,

            "Humidity_%_mean": humidity_mean,

            "Soil_Moisture_%_mean": soil_moisture_mean,

            "Light_Intensity_mean": light_intensity_mean,
        }

        # ===== ONE-HOT ENCODED SOIL =====

        categorical_features = {

            "Soil_Chalky": 1 if soil_type == "Chalky" else 0,

            "Soil_Clay": 1 if soil_type == "Clay" else 0,

            "Soil_Loamy": 1 if soil_type == "Loamy" else 0,

            "Soil_Peaty": 1 if soil_type == "Peaty" else 0,

            "Soil_Sandy": 1 if soil_type == "Sandy" else 0,

            "Soil_Silty": 1 if soil_type == "Silty" else 0,
        }

        # ===== MERGE FEATURES =====


        features = {
            **numerical_features,
            **categorical_features
        }

        # Convert to DataFrame
        df = pd.DataFrame([features])

        # Scale
        numeric_columns = list(numerical_features.keys())

        df[numeric_columns] = self.scaler.transform(
            df[numeric_columns]
        )

        # Ensure same feature order as training
        df = df[self.feature_columns]

        return df

    def predict(
        self,
        **kwargs
    ):

        # Prepare input
        X = self.prepare_input(**kwargs)

        # Predict cluster
        cluster = self.model.predict(X)[0]

        # PCA coordinates
        pca_coords = self.pca.transform(X)[0]

        print("\n--- Prediction Result ---")

        print(f"Predicted Care Group: {cluster}")

        print(f"PCA X: {pca_coords[0]:.2f}")

        print(f"PCA Y: {pca_coords[1]:.2f}")

        return {
            "care_group": int(cluster),
            "pca_x": float(pca_coords[0]),
            "pca_y": float(pca_coords[1])
        }

    def run_test_case(self):
        test_sensor_readings = [

            {
                "temperature": 24,
                "humidity": 60,
                "soil_moisture": 45,
                "light_intensity": 700
            },

            {
                "temperature": 25,
                "humidity": 58,
                "soil_moisture": 43,
                "light_intensity": 720
            },

            {
                "temperature": 23,
                "humidity": 62,
                "soil_moisture": 44,
                "light_intensity": 710
            }
        ]

        # Run full prediction pipeline
        result = self.predict(

            height=40,

            leaf_count=18,

            new_growth_count=2,

            watering_amount_ml=150,

            watering_frequency=5,

            soil_type="Loamy",

            sensor_readings=test_sensor_readings
        )

        print("\n--- Prepared Input ---")

        print(result)

        return result

# Run test
if __name__ == "__main__":

    predictor = PlantClusterModel()

    predictor.run_test_case()