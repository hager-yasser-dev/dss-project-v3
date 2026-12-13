"""
topsis.py -- TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)

Input : raw numbers (alternatives x criteria), weights, and the type of each criterion
        ("Benefit" = bigger is better, "Cost" = smaller is better).
Steps : 1. divisor      = sqrt(sum of squares of each column)
        2. Normalized   = x / divisor
        3. Weighted     = Normalized x weight   (the weights must sum to exactly 1)
        4. A+ (ideal)   : Benefit -> column max, Cost -> column min
           A- (worst)   : Benefit -> column min, Cost -> column max
        5. S+ / S-      = distance of every alternative to A+ / A-
        6. C            = S- / (S+ + S-)        (closer to 1 = better)
        7. Rank         = highest C first
No rounding anywhere: round only when DISPLAYING the results.
"""
import numpy as np
import pandas as pd


def topsis(data, weights, types):
    # ---------- input checks ----------
    if not isinstance(data, pd.DataFrame):
        raise ValueError("data must be a pandas DataFrame (alternatives x criteria)")
    if data.shape[0] < 2 or data.shape[1] < 1:
        raise ValueError("Need at least 2 alternatives and 1 criterion")
    try:
        X = data.astype(float)
    except (ValueError, TypeError):
        raise ValueError("Data table contains non-numeric values")
    if X.isna().any().any():
        raise ValueError("Data table has empty cells")
    if (X < 0).any().any():
        raise ValueError("Data values must not be negative")

    criteria = list(X.columns)
    if isinstance(weights, dict):
        if set(weights) != set(criteria):
            raise ValueError("Weights keys must match the criteria names exactly")
        weights = [weights[c] for c in criteria]
    if len(weights) != len(criteria):
        raise ValueError(f"Number of weights ({len(weights)}) must equal number of criteria ({len(criteria)})")
    try:
        w = pd.Series(list(weights), index=criteria, dtype=float)
    except (ValueError, TypeError):
        raise ValueError("Weights must be numbers, one per criterion")
    if w.isna().any() or (w < 0).any():
        raise ValueError("Weights must be non-negative numbers (no empty cells)")
    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(f"TOPSIS weights must sum to exactly 1, but they sum to {w.sum():.6g}")

    types = list(types)
    if len(types) != len(criteria):
        raise ValueError("Number of types must equal number of criteria")
    is_benefit = []
    for t in types:
        t = str(t).strip().lower()
        if t not in ("benefit", "cost"):
            raise ValueError("Each type must be 'Benefit' or 'Cost'")
        is_benefit.append(t == "benefit")
    is_benefit = np.array(is_benefit)

    # ---------- the method ----------
    divisor = np.sqrt((X ** 2).sum(axis=0))
    if (divisor == 0).any():
        raise ValueError("A criterion column is all zeros (cannot divide by zero)")
    normalized = X / divisor

    weighted = normalized * w

    a_plus = pd.Series(np.where(is_benefit, weighted.max(), weighted.min()), index=criteria)
    a_minus = pd.Series(np.where(is_benefit, weighted.min(), weighted.max()), index=criteria)

    s_plus = np.sqrt(((weighted - a_plus) ** 2).sum(axis=1))
    s_minus = np.sqrt(((weighted - a_minus) ** 2).sum(axis=1))
    total = s_plus + s_minus
    c = (s_minus / total).where(total > 0, 0.5)      # all alternatives identical -> 0.5

    rank = c.rank(ascending=False, method="min").astype(int)
    result = pd.DataFrame({"S+": s_plus, "S-": s_minus, "C": c, "Rank": rank})
    result = result.sort_values("Rank", kind="stable")
    best = result.index[result["Rank"] == 1].tolist()

    return {"divisor": divisor, "normalized": normalized, "weights": w, "weighted": weighted,
            "A+": a_plus, "A-": a_minus, "S+": s_plus, "S-": s_minus, "C": c,
            "result": result, "best": best}


def verify_with_pymcdm(data, weights, types):
    """Compare our C with PyMCDM (vector normalization, same as ours). For checking only."""
    from pymcdm.methods import TOPSIS
    from pymcdm.normalizations import vector_normalization
    w = np.asarray(list(weights), dtype=float)
    t = np.array([1 if str(x).strip().lower() == "benefit" else -1 for x in types])
    pref = np.asarray(TOPSIS(normalization_function=vector_normalization)(data.values.astype(float), w, t))
    mine = topsis(data, weights, types)["C"].values
    return {"pymcdm": pd.Series(pref, index=data.index),
            "max_abs_diff": float(np.max(np.abs(pref - mine))),
            "same_ranking": bool((np.argsort(-pref) == np.argsort(-mine)).all())}


def sensitivity_analysis(data, weights, types, criterion, start=0.10, stop=0.50, step=0.05):
    """
    Sensitivity analysis: change the weight of ONE criterion from `start` to `stop`
    (fractions, e.g. 0.10 = 10%), re-run TOPSIS every time, and return the closeness C.
    The other weights keep the same proportions between them, so the total stays 1.

    Returns a DataFrame: rows = the tested weight of `criterion`, columns = alternatives, values = C.
    """
    base = topsis(data, weights, types)            # validates all inputs
    if criterion not in data.columns:
        raise ValueError(f"Unknown criterion: {criterion}")
    if not (0 <= start < stop <= 1) or step <= 0:
        raise ValueError("Weights range must satisfy 0 <= start < stop <= 1 and step > 0")
    w = base["weights"]
    others = [c for c in data.columns if c != criterion]
    if not others or w[others].sum() <= 0:
        raise ValueError("The other criteria must have a total weight above zero")

    points = [start + i * step for i in range(int((stop - start) / step + 1e-9) + 1)]
    rows = []
    for wk in points:
        new_w = w.copy()
        new_w[others] = w[others] / w[others].sum() * (1 - wk)
        new_w[criterion] = wk
        rows.append(topsis(data, list(new_w), types)["C"])
    out = pd.DataFrame(rows, index=points)
    out.index.name = f"Weight of {criterion}"
    return out


if __name__ == "__main__":
    data = pd.DataFrame([[12000, 8, 5, 2], [10500, 6, 9, 5], [13500, 9, 4, 3], [11000, 7, 7, 4]],
                        index=["Supplier A", "Supplier B", "Supplier C", "Supplier D"],
                        columns=["Cost", "Quality", "Delivery Time", "Risk"])
    weights = [0.30, 0.35, 0.20, 0.15]
    types = ["Cost", "Benefit", "Cost", "Cost"]

    out = topsis(data, weights, types)
    print("Divisor:\n", out["divisor"], "\n")
    print("Normalized:\n", out["normalized"].round(4), "\n")
    print("Weighted:\n", out["weighted"].round(4), "\n")
    print("A+ :", out["A+"].round(4).to_dict())
    print("A- :", out["A-"].round(4).to_dict(), "\n")
    print(out["result"].round(4), "\n")
    print("Best supplier(s):", out["best"])
    try:
        print("\nPyMCDM check:", verify_with_pymcdm(data, weights, types))
    except ImportError:
        print("\n(PyMCDM not installed: pip install pymcdm)")
