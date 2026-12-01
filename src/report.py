"""Generate a readable project summary."""
from pathlib import Path

def write_report(path, metrics, budget, score, ols_summary):
    lines = [
        "OMNICHANNEL MARKETING MIX MODELING & ADSTOCK BUDGET OPTIMIZER",
        "=" * 68,
        "",
        "Model validation",
        f"Durbin-Watson statistic: {metrics['durbin_watson']:.4f}",
        f"Scikit-learn MAE: {metrics['mae']:.2f}",
        f"Scikit-learn R-squared: {metrics['r2']:.4f}",
        "",
        "Suggested budget allocation (illustrative demo)",
    ]
    for channel, amount in zip(["TV", "Search", "Social", "Display"], budget):
        lines.append(f"{channel}: {amount:,.0f}")
    lines += [
        f"Optimizer objective score: {score:.4f}",
        "",
        "Important: This is a teaching demonstration using a small synthetic dataset.",
        "Do not use these estimates as real-world financial or advertising advice.",
        "",
        "OLS model summary",
        str(ols_summary)
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
