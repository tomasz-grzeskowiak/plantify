import json
import pandas as pd

def json_to_csv():
    # Load the plant data from json file
    with open("data/house_plants.json") as f:
        data = json.load(f)

    # Flatten nested files (eg. tempmax.celsius)
    df = pd.json_normalize(data)

    # Collapse list-valued cells into a single separated string (by "; ")
    def flatten_list(x):
        if isinstance(x, list):
            return "; ".join(str(item) for item in x)
        return x

    df = df.map(flatten_list)

    # Send to CSV and reload
    df.to_csv("data/house_plants.csv", index=False)
    plant_data = pd.read_csv("data/house_plants.csv")
    return plant_data