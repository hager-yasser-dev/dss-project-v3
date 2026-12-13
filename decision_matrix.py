import numpy as np
import pandas as pd


def decision_matrix(scores, weights, integer_only=True):
    # ---------- input checks ----------
    if not isinstance(scores, pd.DataFrame):
        raise ValueError("scores must be a (alternatives x criteria)")
    if scores.shape[0] < 2:
        raise ValueError("Need at least 2 alternatives")
    if scores.shape[1] < 1:
        raise ValueError("Need at least 1 criterion")
    try:
        scores = scores.astype(float)
    except (ValueError, TypeError):
        raise ValueError("Scores table contains non-numeric values")
    if scores.isna().any().any():
        raise ValueError("Scores table has empty cells")
    if (scores < 1).any().any() or (scores > 5).any().any():
        raise ValueError("Scores must be between 1 and 5")

    criteria = list(scores.columns)
    if isinstance(weights, (np.ndarray, pd.Series)):
        weights = list(weights)
    if isinstance(weights, dict):
        missing = [c for c in criteria if c not in weights]
        extra = [c for c in weights if c not in criteria]
        if missing or extra:
            raise ValueError(f"Weights keys must match criteria exactly. Missing: {missing}, Extra: {extra}")
        w_series = pd.Series(weights).reindex(criteria)
    elif isinstance(weights, (list, tuple)):
        if len(weights) != len(criteria):
            raise ValueError(f"Number of weights ({len(weights)}) must equal number of criteria ({len(criteria)})")
        try:
            w_series = pd.Series(weights, index=criteria, dtype=float)
        except (ValueError, TypeError):
            raise ValueError("Weights must be numbers, one per criterion")
    else:
        raise ValueError("weights must be a dict {criterion: weight} or a list")

    try:
        w_series = w_series.astype(float)
    except (ValueError, TypeError):
        raise ValueError("Weights contain non-numeric values")
    if w_series.isna().any():
        raise ValueError("Weights contain empty values")
    if (w_series < 1).any() or (w_series > 5).any():
        raise ValueError("Weights must be between 1 and 5")

    if integer_only:  # course version: whole numbers only (1, 2, 3, 4, 5)
        if not (scores == scores.round()).all().all():
            raise ValueError("Scores must be whole numbers (no decimals), for example 3 not 3.5")
        if not (w_series == w_series.round()).all():
            raise ValueError("Weights must be whole numbers (no decimals), for example 4 not 4.5")
        # float was only needed to catch empty cells; keep true integers from here on
        scores = scores.astype(int)
        w_series = w_series.astype(int)

    # ---------- the method ----------
    weighted = scores.multiply(w_series, axis=1)
    total = pd.Series(np.sum(weighted.values, axis=1), index=weighted.index)
    rank = total.rank(ascending=False, method="min").astype(int)

    result = pd.DataFrame({"Total": total, "Rank": rank})
    result = result.sort_values("Rank", kind="stable")
    best = result.index[result["Rank"] == 1].tolist()

    return weighted, result, best


if __name__ == "__main__":
    scores = pd.DataFrame(
        {
            "Cost":          [3, 5, 2, 4],
            "Quality":       [4, 2, 5, 3],
            "Delivery Time": [4, 2, 5, 3],
            "Risk":          [5, 2, 4, 3],
        },
        index=["Supplier A", "Supplier B", "Supplier C", "Supplier D"],
    )
    weights = {"Cost": 4, "Quality": 5, "Delivery Time": 3, "Risk": 2}

    weighted, result, best = decision_matrix(scores, weights)
    print("=== Score x Weight matrix ===")
    print(weighted, "\n")
    print("=== Weighted totals and ranks ===")
    print(result, "\n")
    print("Best supplier(s) (rank 1):", best)
