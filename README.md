# Assignment 13: Omnichannel Marketing Mix Modeling (MMM) & Adstock Budget Optimizer

**Course:** Advanced Python for Machine Learning (25CS03HT0301)  
**Domain:** Marketing Science  
**Rubric:** 30 marks — 6 marks for each of Units I–V.

## Project overview
This project reads advertising spend for TV, Search, Social and Display, aligns it with regional sales, calculates geometric adstock and saturation, fits statistical and machine-learning models, explores a constrained budget allocation, stores records in HDF5, and creates charts.

The included dataset is **synthetic demonstration data**, not real company data.

## Folder structure
```text
assignment13_marketing_mix_optimizer/
├── data/
│   └── marketing_data.csv
├── src/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── modeling.py
│   ├── optimization.py
│   ├── storage_viz.py
│   └── report.py
├── marketing_audit/
│   ├── __init__.py
│   └── audit.py
├── outputs/                 # created when the project runs
├── run_project.py
├── spark_job.py
├── neural_model.py
├── setup.py
├── requirements.txt
└── README.md
```

## Setup on macOS
Open Terminal in this project folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installation of `numba` fails on your Python version, use a supported Python version such as Python 3.11 or 3.12 in a separate virtual environment. The code has a fallback for Numba, but installing it is recommended for the rubric.

## Run the main project
```bash
python run_project.py
```

Expected outputs in `outputs/`:
- `featured_marketing_data.csv`
- `marketing_panel.h5`
- `channel_spend.png`
- `spend_vs_sales.png`
- `spend_distribution.png`
- `project_report.txt`

## Unit-wise mapping
| Unit | Implemented in | Concepts |
|---|---|---|
| I | `src/ingestion.py` | Abstract base class, CSV/JSON readers, custom `AttributionWindowError`, validation, Pandas assign/pipe/merge/groupby |
| II | `src/modeling.py` | Patsy formula through Statsmodels formula API, OLS, Durbin-Watson, sklearn preprocessing Pipeline and RandomForestRegressor |
| III | `src/optimization.py` | Geometric adstock, NumPy accumulate, sliding-window stride view, `np.multiply.outer`, Numba Hill saturation and budget search |
| IV | `src/storage_viz.py` | NumPy structured dtype, compressed HDF5, Matplotlib and Seaborn multi-chart output |
| V | `spark_job.py`, `marketing_audit/`, `neural_model.py` | PySpark DataFrame ETL and Catalyst plan, wheel packaging, PyTorch neural MMM |

## Unit V optional demonstrations
Install PySpark only if you have Java configured:
```bash
pip install pyspark
python spark_job.py
```

Build the reusable audit package wheel:
```bash
pip install build
python -m build --wheel
```
The wheel will be created in `dist/`.

Run the PyTorch neural demonstration after the main project:
```bash
pip install torch
python neural_model.py
```

Run the Keras comparison model (optional):
```bash
pip install tensorflow
python neural_keras.py
```

The assignment brief mentions very large/billion-row data. This student implementation uses a small dataset so it can run on a laptop. The Spark and neural scripts demonstrate the requested architecture on the sample dataset; they do not claim to process billions of records or train a production-scale model.

## Important interpretation
- **Adstock:** current advertising spend plus a decayed portion of previous advertising spend.
- **Saturation:** advertising response generally increases at a decreasing rate as spend grows.
- **Marketing Mix Modeling:** estimates the relationship between marketing channels and sales.
- **Budget optimizer:** searches combinations of channel budgets under a fixed total budget using a simple response-score objective. It is an educational optimizer, not a production causal budget allocator.

## GitHub upload
Create an empty GitHub repository named `assignment13-marketing-mix-optimizer`. Then run:

```bash
git init
git add .
git commit -m "Add Assignment 13 Marketing Mix Modeling project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/assignment13-marketing-mix-optimizer.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. If Git says `remote origin already exists`, use:
```bash
git remote set-url origin https://github.com/YOUR-USERNAME/assignment13-marketing-mix-optimizer.git
git push -u origin main
```
