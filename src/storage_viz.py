"""Unit IV: structured arrays, HDF5 persistence, Numba and visualizations."""
from pathlib import Path
import numpy as np
import h5py
import matplotlib.pyplot as plt
import seaborn as sns

def save_hdf5(data, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype([
        ("date", "S10"), ("region", "S20"),
        ("tv_spend", "f8"), ("search_spend", "f8"),
        ("social_spend", "f8"), ("display_spend", "f8"),
        ("sales", "f8"), ("total_spend", "f8")
    ])
    records = np.empty(len(data), dtype=dtype)
    for field in ["date", "region"]:
        records[field] = data[field].astype(str).to_numpy()
    for field in ["tv_spend", "search_spend", "social_spend", "display_spend", "sales", "total_spend"]:
        records[field] = data[field].to_numpy(dtype=float)

    with h5py.File(output_dir / "marketing_panel.h5", "w") as h5:
        h5.create_dataset("marketing/records", data=records, compression="gzip")
        h5.attrs["description"] = "Marketing spend and regional sales panel"

def create_plots(data, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spend_cols = ["tv_spend", "search_spend", "social_spend", "display_spend"]

    plt.figure(figsize=(10, 5))
    data.groupby("date")[spend_cols].sum().plot(ax=plt.gca())
    plt.title("Advertising Spend by Channel")
    plt.xlabel("Date")
    plt.ylabel("Spend")
    plt.tight_layout()
    plt.savefig(output_dir / "channel_spend.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=data, x="total_spend", y="sales", hue="region")
    plt.title("Marketing Spend vs Sales")
    plt.tight_layout()
    plt.savefig(output_dir / "spend_vs_sales.png", dpi=150)
    plt.close()

    channel_returns = []
    for col in spend_cols:
        channel_returns.append({
            "channel": col.replace("_spend", "").title(),
            "spend": float(data[col].sum())
        })
    chart = __import__("pandas").DataFrame(channel_returns)
    plt.figure(figsize=(8, 5))
    chart.plot(kind="bar", x="channel", y="spend", legend=False, ax=plt.gca())
    plt.title("Total Spend by Channel")
    plt.tight_layout()
    plt.savefig(output_dir / "spend_distribution.png", dpi=150)
    plt.close()
