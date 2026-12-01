"""Unit I: OOP ingestion, validation, exceptions, file I/O and Pandas ETL."""
from abc import ABC, abstractmethod
from pathlib import Path
import json
import pandas as pd

class AttributionWindowError(Exception):
    """Raised when campaign dates cannot be aligned to the sales attribution window."""

class CampaignReader(ABC):
    @abstractmethod
    def read(self, path):
        pass

class CSVSpendReader(CampaignReader):
    def read(self, path):
        return pd.read_csv(path)

class JSONSpendReader(CampaignReader):
    def read(self, path):
        with open(path, "r", encoding="utf-8") as file:
            return pd.DataFrame(json.load(file))

class CampaignDataManager:
    REQUIRED = [
        "date", "region", "tv_spend", "search_spend",
        "social_spend", "display_spend", "sales"
    ]

    def __init__(self, reader):
        self.reader = reader

    def load_and_validate(self, path):
        data = self.reader.read(path)
        missing = [col for col in self.REQUIRED if col not in data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        if data["date"].isna().any():
            raise AttributionWindowError("Some campaign dates are invalid.")

        numeric_cols = ["tv_spend", "search_spend", "social_spend",
                        "display_spend", "sales"]
        for col in numeric_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[numeric_cols].isna().any().any():
            raise ValueError("Spend and sales columns must contain numbers.")
        if (data[numeric_cols] < 0).any().any():
            raise ValueError("Spend and sales values cannot be negative.")

        # Pandas method-chaining ETL: assign, pipe, merge and groupby.
        data = (
            data.assign(total_spend=lambda x: x[
                ["tv_spend", "search_spend", "social_spend", "display_spend"]
            ].sum(axis=1))
            .pipe(lambda x: x.sort_values(["region", "date"]))
        )
        sales_by_region = data.groupby("region", as_index=False)["sales"].mean()
        data = data.merge(
            sales_by_region.rename(columns={"sales": "region_average_sales"}),
            on="region", how="left"
        )
        if data.empty:
            raise AttributionWindowError("No campaign records found.")
        return data
