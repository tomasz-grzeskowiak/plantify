import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage


# Columns added by the preprocessing module that are not needed for clustering
_DROP_IF_PRESENT = [
    "Optimal_Humidity_%",
    "Optimal_Room_Temperature_C",
    "Optimal_Soil_Moisture_%",
    "Optimal_Light_Intensity_Lux",
    "soil_deficit",
    "temp_deviation",
    "air_hum_deficit",
    "light_deviation",
    "et_approx",
    "Pump_time",
]


class IndoorPlantPCAStore:
    """
    Accepts the raw per-reading sensor CSV (one row per observation).
    Aggregates to one row per plant, encodes, scales, clusters, and runs PCA.
    Stores results needed for both the PCA scatter and the dendrogram plots.
    """

    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path)

        # Drop irrelevant columns — silently skips any already absent
        df = df.drop(columns=[c for c in _DROP_IF_PRESENT if c in df.columns])

        # --- aggregate per plant ---
        numeric_cols = (
            df.select_dtypes(include="number")
            .columns.drop("Plant_ID", errors="ignore")
        )
        categorical_cols = (
            df.select_dtypes(exclude="number")
            .columns.drop("Plant_ID", errors="ignore")
        )

        numeric_profiles = (
            df.groupby("Plant_ID")[numeric_cols]
            .mean()
            .add_suffix("_mean")
        )
        categorical_mode = (
            df.groupby("Plant_ID")[categorical_cols]
            .agg(lambda x: x.mode().iloc[0])
        )
        plant_profiles = numeric_profiles.join(categorical_mode)

        # --- one-hot encode Soil_Type, scale numeric features ---
        soil_encoded = pd.get_dummies(plant_profiles["Soil_Type"], prefix="Soil")
        df_to_scale = plant_profiles.drop(columns=categorical_cols)

        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(df_to_scale),
            columns=df_to_scale.columns,
            index=df_to_scale.index,
        )

        X_final = X_scaled.join(soil_encoded)

        # --- KMeans clustering (K=3, matching notebook) ---
        kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
        plant_profiles["care_group"] = kmeans.fit_predict(X_final)

        # --- PCA (for scatter plot) ---
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_final)

        self.df = pd.DataFrame({
            "plant_id": X_final.index,
            "care_group": plant_profiles["care_group"].values,
            "pc1": X_pca[:, 0],
            "pc2": X_pca[:, 1],
        })

        # --- Ward linkage matrix (for dendrogram) ---
        self._linkage = linkage(X_final, method="ward")
        self._plant_labels = X_final.index.tolist()
        self._pca = pca

    def get_dataframe(self) -> pd.DataFrame:
        return self.df

    def get_variance(self) -> tuple[float, float]:
        return tuple(self._pca.explained_variance_ratio_)

    def get_linkage(self):
        return self._linkage

    def get_plant_labels(self) -> list[str]:
        return self._plant_labels