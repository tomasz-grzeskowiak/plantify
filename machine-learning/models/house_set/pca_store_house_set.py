import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


FEATURES = [
    "tempmax.celsius",
    "tempmin.celsius",
    "temp_range",
    "temp_mid",
    "ideal_light_score",
    "tolerated_light_score",
    "watering_score",
    "climate_score",
]


class PlantPCAStore:
    """
    Accepts plants_with_features.csv — the post-processed export from the
    clustering notebook that already has display_name, care_group, and all
    numeric optimal features.  No re-encoding is done here.
    """

    def __init__(self, csv_path: str):
        data = pd.read_csv(csv_path)

        missing = [f for f in FEATURES if f not in data.columns]
        if missing:
            raise ValueError(
                f"CSV is missing expected feature columns: {missing}\n"
                "Pass plants_with_features.csv, not the raw house_plants.csv."
            )

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data[FEATURES])

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        self.df = pd.DataFrame({
            "display_name": data["display_name"].values,
            "care_group": data["care_group"].values if "care_group" in data.columns else None,
            "pc1": X_pca[:, 0],
            "pc2": X_pca[:, 1],
        })

        self._pca = pca

    def get_dataframe(self) -> pd.DataFrame:
        return self.df

    def get_variance(self) -> tuple[float, float]:
        return tuple(self._pca.explained_variance_ratio_)