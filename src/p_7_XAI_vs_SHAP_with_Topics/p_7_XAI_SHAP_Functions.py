import numpy as np, pandas as pd
import shap
import statsmodels.api as sm
from scipy.stats import spearmanr
from pymongo import MongoClient
from p_1_Configs.p_0_config_logger import print_log, log_calls
from p_1_Configs.config_paths_and_params import DATA_PROCESSED_DIR, RESULTS_DIR, MONGO_URI, DB_NAME

seg = pd.read_parquet(DATA_PROCESSED_DIR / "segments.parquet")


@log_calls()
def tokens_to_aspects():
    print_log('7.2 Tokens to Aspects', 3)

    sample = pd.read_parquet(DATA_PROCESSED_DIR / "sample.parquet")
    saved_pos = np.load(DATA_PROCESSED_DIR / "shap_positive.npz", allow_pickle=True)
    pos = shap.Explanation(
        values=saved_pos["values"],
        data=saved_pos["data"],
        base_values=saved_pos["base_values"]
    )

    seg_by_review = {rid: g for rid, g in seg.groupby("review_id")}

    def token_starts(text, tokens):
        starts, pos = [], 0
        for t in tokens:
            tc = t.strip()
            j = text.find(tc, pos) if tc else -1
            starts.append(j)
            if j >= 0:
                pos = j + len(tc)
        return np.array(starts)

    records = []
    for k, (rid, text) in enumerate(zip(sample["_id"], sample.text)):
        starts, vals = token_starts(text, pos[k].data), pos[k].values
        cons_at = text.find(" Cons: ")
        for _, s in seg_by_review.get(rid, pd.DataFrame()).iterrows():
            offset = cons_at if s.field == "cons" else text.find("Pros: ")
            a = text.find(s.segment, max(offset, 0))
            if a < 0:
                continue
            inside = (starts >= a) & (starts < a + len(s.segment))
            records.append(
                {"review_id": rid, "aspect": s.aspect, "field": s.field,
                 "contrib": float(vals[inside].sum())}
            )
    attr = pd.DataFrame(records)
    total_abs = np.sum([np.abs(pos[k].values).sum() for k in range(len(sample))])
    print_log(
        f"share of |SHAP| explained by aspect segments:"
        f"{attr.contrib.abs().sum() / total_abs}", 1
    )

    shap_by_aspect = (attr[attr.aspect != "Other"]
                      .groupby(["aspect", "field"]).contrib.agg(["mean", "size"]).reset_index())
    print_log(shap_by_aspect.sort_values("mean"), 1)

    return shap_by_aspect


@log_calls()
def topic_impact_vs_shap(shap_by_aspect):
    print_log('7.3 Topic Impact vs SHAP', 3)

    col = MongoClient(MONGO_URI)[DB_NAME]["reviews"]

    docs = list(col.find({"audit.is_dup": False}, {"rating.overall": 1, "topics.aspect": 1, "topics.polarity": 1}))
    ASPECTS = sorted(seg.aspect.unique().tolist())
    ASPECTS.remove("Other")
    X = pd.DataFrame(
        [{f"{a}|{f}": any(t["aspect"] == a and t["polarity"] == p for t in d.get("topics", []))
          for a in ASPECTS for f, p in (("pros", "positive"), ("cons", "negative"))}
         for d in docs]
    ).astype(int)
    y = [d["rating"]["overall"] for d in docs]
    ols = sm.OLS(y, sm.add_constant(X)).fit()
    impact = ols.params.drop("const").rename("ols_coef").reset_index()
    impact[["aspect", "field"]] = impact["index"].str.split("|", expand=True)

    cmp = impact.merge(shap_by_aspect, on=["aspect", "field"])
    rho, p = spearmanr(cmp.ols_coef, cmp["mean"])

    print_log(f"Spearman ρ (topic impact v  s SHAP attribution) = {rho:.2f}, p = {p:.3f}", 1)

    cmp.to_csv(RESULTS_DIR / 'xai_vs_topics.csv', index=False)
    print_log(f"File Saved: {RESULTS_DIR / 'xai_vs_topics.csv'}", 2)

    return impact
