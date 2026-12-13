"""
app.py -- Decision Support System (Streamlit)
Run:  streamlit run app.py

Order (as required by the course): A. Problem  ->  B. Method  ->  C. Data input
                                   ->  Calculate  ->  D. Results & recommendation
Needs decision_matrix.py and topsis.py in the same folder.
Numbers are NEVER rounded for the calculation; they are rounded only when displayed.
"""
import numpy as np
import pandas as pd
import streamlit as st

from decision_matrix import decision_matrix
from topsis import topsis, verify_with_pymcdm, sensitivity_analysis

DM, TP = "Decision Matrix", "TOPSIS"
KEY = {DM: "dm", TP: "tp"}
DEFAULT_ALTS = ["Supplier A", "Supplier B", "Supplier C", "Supplier D"]
DEFAULT_CRIT = ["Cost", "Quality", "Delivery Time", "Risk"]

# example data (Nile Foods)
TP_RAW = {"Cost": [12000, 10500, 13500, 11000], "Quality": [8, 6, 9, 7],
          "Delivery Time": [5, 9, 4, 7], "Risk": [2, 5, 3, 4]}
TP_TYPE = {"Cost": "Cost", "Quality": "Benefit", "Delivery Time": "Cost", "Risk": "Cost"}
TP_W = {"Cost": 0.30, "Quality": 0.35, "Delivery Time": 0.20, "Risk": 0.15}
DM_SCORE = {"Cost": [3, 5, 2, 4], "Quality": [4, 2, 5, 3],
            "Delivery Time": [4, 2, 5, 3], "Risk": [5, 2, 4, 3]}
DM_W = {"Cost": 4, "Quality": 5, "Delivery Time": 3, "Risk": 2}

st.set_page_config(page_title="Decision Support System", page_icon="📊", layout="wide")


# ------------------------------------------------------------------ helpers
def clean_names(df, col):
    s = df[col].dropna().astype(str).str.strip()
    return s[s != ""].tolist()


def example_table(method):
    """Example data as a table: rows = criteria, columns = [Type], Weight, alternatives."""
    t = pd.DataFrame(index=DEFAULT_CRIT)
    if method == TP:
        t["Type"] = [TP_TYPE[c] for c in DEFAULT_CRIT]
        t["Weight"] = [TP_W[c] for c in DEFAULT_CRIT]
        for i, a in enumerate(DEFAULT_ALTS):
            t[a] = [float(TP_RAW[c][i]) for c in DEFAULT_CRIT]
    else:
        t["Weight"] = [float(DM_W[c]) for c in DEFAULT_CRIT]
        for i, a in enumerate(DEFAULT_ALTS):
            t[a] = [float(DM_SCORE[c][i]) for c in DEFAULT_CRIT]
    return t


def reshape(old, crit, alts, method):
    """New input table for the new names; values are kept by NAME, new cells get a default."""
    default = 3.0 if method == DM else 1.0
    new = pd.DataFrame(index=crit)
    if method == TP:
        new["Type"] = [old["Type"].get(c, "Benefit") if c in old.index else "Benefit" for c in crit]
    new["Weight"] = [float(old["Weight"][c]) if c in old.index else default for c in crit]
    for a in alts:
        new[a] = [float(old.loc[c, a]) if (c in old.index and a in old.columns) else default
                  for c in crit]
    return new


def to_inputs(table, alts, crit, method):
    values = table[alts].T.copy()                 # rows = alternatives, columns = criteria
    values.columns = crit
    weights = pd.to_numeric(table["Weight"], errors="coerce").values
    types = table["Type"].tolist() if method == TP else None
    return values, weights, types


def fmt(df, spec="{:.4f}"):
    """Round for DISPLAY only."""
    return df.style.format(spec)


def explain_dm(totals, best, ranking, max_possible):
    first = ranking.iloc[0]
    txt = (f"**{', '.join(best)}** has the highest total weighted score: **{first['Total']:g}** "
           f"out of a maximum of {max_possible:g} ({100 * first['Total'] / max_possible:.0f}%).")
    if len(best) > 1:
        txt += " There is a tie, so the decision maker must choose using other considerations."
    elif len(ranking) > 1:
        gap = first["Total"] - ranking.iloc[1]["Total"]
        txt += (f" The runner-up is **{ranking.index[1]}**, {gap:g} points behind"
                + (" (a small gap: re-check the scores and weights)." if gap <= 0.05 * max_possible else "."))
    return txt


def explain_tp(out):
    r = out["result"]
    best = out["best"]
    first = r.iloc[0]
    txt = (f"**{', '.join(best)}** is the closest to the ideal solution and the farthest from the "
           f"worst one: C = **{first['C']:.4f}** (S+ = {first['S+']:.4f}, S- = {first['S-']:.4f}).")
    if len(best) > 1:
        txt += " There is a tie, so the decision maker must choose using other considerations."
    elif len(r) > 1:
        txt += f" The runner-up is **{r.index[1]}** (C = {r.iloc[1]['C']:.4f})."
    return txt


# ------------------------------------------------------------------ title + A. Problem
st.title("📊 Decision Support System")
st.caption("From business problems to intelligent decisions  |  Decision Matrix & TOPSIS")

st.header("A. Problem Definition")
c1, c2 = st.columns(2)
company = c1.text_input("Company name", "Nile Foods Co.")
problem = c2.text_area("Business problem", "Which supplier of packaging materials should we "
                       "choose for the next 12 months?", height=100)

st.session_state.setdefault("alts_init", pd.DataFrame({"Alternative": DEFAULT_ALTS}))
st.session_state.setdefault("crit_init", pd.DataFrame({"Criterion": DEFAULT_CRIT}))
ea, ec = st.columns(2)
with ea:
    st.markdown("**Alternatives** (add / delete / rename rows)")
    alts_df = st.data_editor(st.session_state["alts_init"], num_rows="dynamic", hide_index=True,
                             key="alts_editor", use_container_width=True)
with ec:
    st.markdown("**Criteria** (add / delete / rename rows)")
    crit_df = st.data_editor(st.session_state["crit_init"], num_rows="dynamic", hide_index=True,
                             key="crit_editor", use_container_width=True)
alts, crit = clean_names(alts_df, "Alternative"), clean_names(crit_df, "Criterion")

errors = []
if len(alts) < 2:
    errors.append("Enter at least 2 alternatives.")
if len(crit) < 1:
    errors.append("Enter at least 1 criterion.")
if len(set(alts)) != len(alts):
    errors.append("Alternative names must be unique.")
if len(set(crit)) != len(crit):
    errors.append("Criterion names must be unique.")
if {"Weight", "Type"} & set(alts):
    errors.append("An alternative cannot be named 'Weight' or 'Type'.")
if errors:
    for e in errors:
        st.error(e)
    st.stop()

# ------------------------------------------------------------------ B. Method
st.header("B. Choose the Decision Technique")
method = st.radio("Technique", [DM, TP], horizontal=True)
m = KEY[method]
if method == DM:
    st.info("**Decision Matrix:** give every alternative a score from 1 (worst) to 5 (best) on each "
            "criterion (best = 5, so the cheapest supplier gets 5 on Cost). Give every criterion a "
            "weight from 1 to 5. Weighted score = Score x Weight. The highest total wins.")
else:
    st.info("**TOPSIS:** enter the raw numbers, mark each criterion as Benefit (bigger is better) or "
            "Cost (smaller is better), and enter the weights (their sum must be exactly 1). The "
            "best alternative is the closest to the ideal solution and the farthest from the worst.")

# ------------------------------------------------------------------ C. Data input
st.header("C. Data Input")
sig = (tuple(alts), tuple(crit))
if f"{m}_last" not in st.session_state:
    st.session_state[f"{m}_last"] = example_table(method)
if st.session_state.get(f"{m}_sig") != sig:          # names changed -> rebuild the table
    st.session_state[f"{m}_base"] = reshape(st.session_state[f"{m}_last"], crit, alts, method)
    st.session_state[f"{m}_sig"] = sig
    st.session_state[f"{m}_ver"] = st.session_state.get(f"{m}_ver", 0) + 1

st.markdown("Rows = criteria, columns = alternatives.")
if method == DM:
    cfg = {"Weight": st.column_config.NumberColumn("Weight (1-5)", min_value=1, max_value=5, step=1)}
    cfg.update({a: st.column_config.NumberColumn(a, min_value=1, max_value=5, step=1) for a in alts})
else:
    cfg = {"Type": st.column_config.SelectboxColumn("Type", options=["Benefit", "Cost"], required=True),
           "Weight": st.column_config.NumberColumn("Weight", min_value=0.0, max_value=1.0,
                                                    step=0.0001, format="%.4f")}
    cfg.update({a: st.column_config.NumberColumn(a, min_value=0.0) for a in alts})

table = st.data_editor(st.session_state[f"{m}_base"], column_config=cfg, use_container_width=True,
                       key=f"{m}_editor_{st.session_state[f'{m}_ver']}")
st.session_state[f"{m}_last"] = table
if method == TP:
    total_w = pd.to_numeric(table["Weight"], errors="coerce").sum()
    st.caption(f"Sum of weights: {total_w:.6g} (must be exactly 1)")
input_sig = table.to_json() + str(sig)

if st.button("Calculate", type="primary"):
    try:
        values, weights, types = to_inputs(table, alts, crit, method)
        if values.isna().any().any() or np.isnan(weights).any():
            raise ValueError("Please fill every cell of the table.")
        if method == DM:
            if not (np.allclose(values.values, np.round(values.values))
                    and np.allclose(weights, np.round(weights))):
                raise ValueError("Scores and weights must be whole numbers from 1 to 5.")
            weighted, result, best = decision_matrix(values, list(weights))
            out = {"weighted": weighted, "result": result, "best": best}
        else:
            if np.any(weights < 0):
                raise ValueError("TOPSIS weights cannot be negative.")
            if not np.isclose(weights.sum(), 1.0, atol=1e-6):
                raise ValueError(f"TOPSIS weights must sum to exactly 1, but they sum to {weights.sum():.6g}.")
            out = topsis(values, list(weights), types)
        st.session_state[f"{m}_result"] = {"sig": input_sig, "out": out, "values": values,
                                           "weights": weights, "types": types}
    except ValueError as e:
        st.session_state.pop(f"{m}_result", None)
        st.error(f"Input error: {e}")

# ------------------------------------------------------------------ D. Results
st.header("D. Results & Recommendation")
res = st.session_state.get(f"{m}_result")
if res is None:
    st.write("Enter the data and press **Calculate**.")
    st.stop()
if res["sig"] != input_sig:
    st.warning("The inputs changed after the last calculation. Press **Calculate** again to update.")

out, values = res["out"], res["values"]
st.success(f"🏆 Best alternative ({method}): **{', '.join(out['best'])}**   |   {company}")
st.caption(f"Problem: {problem}")

if method == DM:
    ranking = out["result"]
    max_possible = 5 * float(np.sum(res["weights"]))
    st.markdown(explain_dm(out["result"]["Total"], out["best"], ranking, max_possible))
    st.subheader("Score x Weight")
    st.dataframe(fmt(out["weighted"], "{:g}"), use_container_width=True)
    st.subheader("Total and ranking")
    st.dataframe(fmt(ranking, "{:g}"), use_container_width=True)
    st.subheader("Graphs")
    g1, g2 = st.columns(2)
    g1.markdown("**Total weighted score**")
    g1.bar_chart(ranking["Total"])
    g2.markdown("**Score x Weight by criterion**")
    g2.bar_chart(out["weighted"])
else:
    ranking = out["result"]
    st.markdown(explain_tp(out))
    st.subheader("Ranking")
    st.dataframe(fmt(ranking, "{:.4f}").format({"Rank": "{:d}"}), use_container_width=True)
    st.subheader("Graphs")
    g1, g2 = st.columns(2)
    g1.markdown("**Closeness C (higher is better)**")
    g1.bar_chart(ranking["C"])
    g2.markdown("**Distance to the ideal (S+) and to the worst (S-)**")
    g2.bar_chart(ranking[["S+", "S-"]])

    with st.expander("Calculation steps"):
        st.markdown("**1. Divisor** = square root of the sum of squares of each column")
        st.dataframe(fmt(out["divisor"].to_frame("Divisor").T), use_container_width=True)
        st.markdown("**2. Normalized matrix** = x / divisor")
        st.dataframe(fmt(out["normalized"]), use_container_width=True)
        st.markdown("**3. Weighted matrix** = normalized x weight (the weights sum to 1)")
        st.dataframe(fmt(out["weights"].to_frame("Weight").T), use_container_width=True)
        st.dataframe(fmt(out["weighted"]), use_container_width=True)
        st.markdown("**4. Ideal solution A+ and worst solution A-**")
        st.dataframe(fmt(pd.DataFrame({"A+": out["A+"], "A-": out["A-"]}).T), use_container_width=True)
        st.markdown("**5. Distances S+, S- and closeness C = S- / (S+ + S-)**")
        st.dataframe(fmt(pd.DataFrame({"S+": out["S+"], "S-": out["S-"], "C": out["C"]})),
                     use_container_width=True)

    with st.expander("Check the result with PyMCDM"):
        try:
            chk = verify_with_pymcdm(values, list(res["weights"]), res["types"])
            st.dataframe(fmt(pd.DataFrame({"Our C": out["C"], "PyMCDM": chk["pymcdm"]}), "{:.6f}"),
                         use_container_width=True)
            st.write(f"Max absolute difference: **{chk['max_abs_diff']:.2e}**  |  "
                     f"Same ranking: **{chk['same_ranking']}**")
        except ImportError:
            st.warning("PyMCDM is not installed. Run: pip install pymcdm")

    with st.expander("Sensitivity analysis: what if one weight changes?"):
        st.write("Change the weight of one criterion, keep the proportions between the other weights, "
                 "re-run TOPSIS each time, and see whether the best alternative changes.")
        s1, s2, s3 = st.columns(3)
        crit_pick = s1.selectbox("Criterion", crit)
        lo = s2.number_input("From weight", 0.0, 0.95, 0.10, 0.05)
        hi = s3.number_input("To weight", 0.05, 1.0, 0.50, 0.05)
        try:
            sens = sensitivity_analysis(values, list(res["weights"]), res["types"], crit_pick, lo, hi, 0.05)
            sens_show = sens.copy()
            sens_show.index = [f"{x * 100:.0f}%" for x in sens.index]
            st.markdown(f"**Closeness C when the weight of {crit_pick} changes** (higher is better)")
            st.line_chart(sens.set_index(sens.index * 100))
            st.dataframe(fmt(sens_show), use_container_width=True)
            winners = sens.idxmax(axis=1)
            runs, start_w = [], sens.index[0]
            for i in range(1, len(winners) + 1):
                if i == len(winners) or winners.iloc[i] != winners.iloc[i - 1]:
                    runs.append((winners.iloc[i - 1], start_w, sens.index[i - 1]))
                    if i < len(winners):
                        start_w = sens.index[i]
            if len(runs) == 1:
                st.success(f"**{runs[0][0]}** stays first for every tested weight of {crit_pick} "
                           f"({lo * 100:.0f}% to {hi * 100:.0f}%): the decision is robust.")
            else:
                st.warning("The best alternative changes: " + "; ".join(
                    f"**{n}** is first from {a * 100:.0f}% to {b * 100:.0f}%" for n, a, b in runs))
        except ValueError as e:
            st.warning(f"Sensitivity analysis: {e}")

if method == DM:
    with st.expander("Calculation steps"):
        st.markdown("1. Scores (1-5) and weights (1-5) from the table.")
        st.markdown("2. Weighted score = Score x Weight for every cell.")
        st.markdown("3. Total = sum of the weighted scores of each alternative.")
        st.markdown("4. Rank: the highest total is first.")

st.download_button("⬇️ Download ranking (CSV)", ranking.to_csv().encode("utf-8"),
                   file_name=f"ranking_{m}.csv", mime="text/csv")
