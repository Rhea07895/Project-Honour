"""Main entry point. Run with: python run_project.py"""
from pathlib import Path
import pandas as pd
from src.ingestion import CampaignDataManager, CSVSpendReader
from src.optimization import build_advanced_features, budget_grid_search
from src.modeling import fit_marketing_models
from src.storage_viz import save_hdf5, create_plots
from src.report import write_report

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "marketing_data.csv"
OUTPUT = ROOT / "outputs"

def main():
    OUTPUT.mkdir(exist_ok=True)
    print("\n[1/6] Reading and validating campaign data...")
    manager = CampaignDataManager(CSVSpendReader())
    data = manager.load_and_validate(DATA)
    print(data.head())

    print("\n[2/6] Creating adstock and saturation features...")
    featured, synergy = build_advanced_features(data)
    featured.to_csv(OUTPUT / "featured_marketing_data.csv", index=False)
    print("Channel synergy matrix:\n", synergy)

    print("\n[3/6] Fitting OLS and Scikit-learn models...")
    ols_model, sklearn_model, metrics = fit_marketing_models(featured)
    print("Validation metrics:", metrics)
    print(ols_model.summary())

    print("\n[4/6] Optimizing a sample advertising budget...")
    # Demonstration response weights; derived from positive OLS coefficients where possible.
    names = ["tv_adstock", "search_adstock", "social_adstock", "display_adstock"]
    coefficients = [max(abs(float(featured[name].corr(featured["sales"]))), 0.01) for name in names]
    allocation, score = budget_grid_search(100000.0, coefficients, 5000.0)
    print("TV, Search, Social, Display:", allocation)

    print("\n[5/6] Saving HDF5 data and charts...")
    save_hdf5(featured, OUTPUT)
    create_plots(featured, OUTPUT)

    print("\n[6/6] Writing final report...")
    write_report(OUTPUT / "project_report.txt", metrics, allocation, score, ols_model.summary())
    print(f"\nDONE! Check the '{OUTPUT}' folder for reports, data and charts.")

if __name__ == "__main__":
    main()
