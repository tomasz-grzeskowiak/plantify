from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
import io

from models.house_set.pca_store_house_set import PlantPCAStore
from models.indoor_dataset.pca_store_indoor import IndoorPlantPCAStore
import os
router = APIRouter(prefix="/graph", tags=["Graph"])

_base = os.path.dirname(os.path.abspath(__file__))

house_store = PlantPCAStore(
    csv_path=os.path.join(_base, "data/plants_with_features.csv"),
)

indoor_store = IndoorPlantPCAStore(
    csv_path=os.path.join(_base, "data/Indoor_Plant_Health_and_Growth_Factors.csv"),
)


@router.get("/plot")
async def get_pca_plot():
    df = house_store.get_dataframe()
    var_pc1, var_pc2 = house_store.get_variance()

    fig, ax = plt.subplots(figsize=(12, 8))

    cmap = plt.get_cmap("Set2")

    for i, g in enumerate(sorted(df["care_group"].dropna().unique())):
        mask = df["care_group"] == g
        ax.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            color=cmap(i),
            s=100,
            label=str(g),
            linewidths=0.5,
            edgecolors="k",
        )

    ax.set_xlabel(f"PC1 ({var_pc1:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var_pc2:.1%} variance)")
    ax.set_title("Care groups in PCA space")
    ax.legend()
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")


@router.get("/indoor/pca")
async def get_indoor_pca_plot():
    df = indoor_store.get_dataframe()
    var_pc1, var_pc2 = indoor_store.get_variance()

    fig, ax = plt.subplots(figsize=(10, 7))

    cmap = plt.get_cmap("Set2")

    for i, g in enumerate(sorted(df["care_group"].unique())):
        mask = df["care_group"] == g
        ax.scatter(
            df.loc[mask, "pc1"],
            df.loc[mask, "pc2"],
            color=cmap(i),
            s=120,
            label=f"Group {g}",
            edgecolors="k",
            linewidths=0.5,
            zorder=3,
        )
        for _, row in df[mask].iterrows():
            ax.text(
                row["pc1"], row["pc2"], row["plant_id"],
                fontsize=7, ha="left", va="bottom",
            )

    ax.set_xlabel(f"PC1 ({var_pc1:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var_pc2:.1%} variance)")
    ax.set_title("K-means Clustering Visualization (PCA)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")


@router.get("/indoor/dendrogram")
async def get_indoor_dendrogram():
    fig, ax = plt.subplots(figsize=(14, 7))

    dendrogram(
        indoor_store.get_linkage(),
        labels=indoor_store.get_plant_labels(),
        leaf_rotation=90,
        ax=ax,
    )

    ax.set_title("Hierarchical Clustering Dendrogram")
    ax.set_xlabel("Plant")
    ax.set_ylabel("Distance")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")