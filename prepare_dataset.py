"""Download the original UCI data and retain three inputs and the target."""
from pathlib import Path
from urllib.request import urlopen
from io import BytesIO
from zipfile import ZipFile
import pandas as pd

DEST = Path(__file__).resolve().with_name("dataset.csv")
COLS = {"X2 house age": "age_years",
        "X3 distance to the nearest MRT station": "mrt_distance_m",
        "X4 number of convenience stores": "stores",
        "Y house price of unit area": "price_per_ping_10k_twd"}

def prepare():
    if DEST.exists():
        print("Dataset already exists:", DEST)
        return
    try:
        with urlopen("https://archive.ics.uci.edu/static/public/477/data.csv", timeout=30) as response:
            raw = pd.read_csv(BytesIO(response.read()))
        if not set(COLS).issubset(raw.columns):
            raise ValueError("Unexpected source columns")
    except Exception:
        url = "https://archive.ics.uci.edu/static/public/477/real%2Bestate%2Bvaluation%2Bdata%2Bset.zip"
        with urlopen(url, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
            name = next(n for n in archive.namelist() if n.lower().endswith(".xlsx") and not n.startswith("__MACOSX"))
            raw = pd.read_excel(BytesIO(archive.read(name)), engine="openpyxl")
    df = raw[list(COLS)].rename(columns=COLS)
    if len(df) != 414 or df.isna().any().any():
        raise ValueError("Unexpected data: expected 414 complete records")
    df.to_csv(DEST, index=False)
    print("Dataset saved:", DEST, df.shape)

if __name__ == "__main__":
    prepare()
