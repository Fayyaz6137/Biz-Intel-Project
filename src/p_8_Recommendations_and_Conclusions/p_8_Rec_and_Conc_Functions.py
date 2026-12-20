import matplotlib.pyplot as plt
import pandas as pd
from pymongo import MongoClient
import pandas as pd, streamlit as st
from p_1_Configs.config_paths_and_params import DATA_PROCESSED_DIR, RESULTS_DIR, MONGO_URI, DB_NAME, PLOTS_DIR
from p_1_Configs.p_0_config_logger import print_log, log_calls

col = MongoClient(MONGO_URI)[DB_NAME]["reviews"]


@log_calls()
def importance_performance_matrix(impact):
    print_log('8.1 Importance Performance Matrix', 3)

    n_reviews = col.count_documents({"audit.is_dup": False})
    summary = pd.DataFrame(
        list(
            col.aggregate(
                [
                    {"$match": {"audit.is_dup": False}},
                    {"$unwind": "$topics"},
                    {"$match": {"topics.aspect": {"$ne": "Other"}}},
                    {"$group": {"_id": {"r": "$_id", "a": "$topics.aspect", "p": "$topics.polarity"}}},  # once per review
                    {"$group": {"_id": {"aspect": "$_id.a", "polarity": "$_id.p"}, "reviews": {"$sum": 1}}},
                ], allowDiskUse=True
            )
        )
    )
    summary = pd.json_normalize(summary.to_dict("records"))
    summary["share"] = summary["reviews"] / n_reviews

    print_log(summary.pivot(index="_id.aspect", columns="_id.polarity", values="share").round(3), 1)

    crit = (summary[summary["_id.polarity"] == "negative"]
    .rename(columns={"_id.aspect": "aspect", "share": "crit_rate"})[["aspect", "crit_rate"]])
    imp = impact[impact.field == "cons"][["aspect", "ols_coef"]].assign(impact=lambda d: -d.ols_coef)
    ipa = crit.merge(imp, on="aspect")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(ipa.crit_rate, ipa.impact, s=90, color="#38bdf8")
    for _, r in ipa.iterrows():
        ax.annotate(r.aspect, (r.crit_rate, r.impact), xytext=(5, 4), textcoords="offset points", fontsize=9)
    ax.axvline(ipa.crit_rate.median(), ls="--", c="grey");
    ax.axhline(ipa.impact.median(), ls="--", c="grey")
    ax.set_xlabel("Criticism rate (share of reviews criticising the aspect)")
    ax.set_ylabel("Impact (stars lost when criticised, OLS)")
    ax.set_title("What to fix first: frequent AND costly criticisms (top-right)")
    plt.tight_layout()

    plt.savefig(f"{PLOTS_DIR / 'ipa_matrix.png'}", dpi=200)
    print_log(f"PLot Saved: {PLOTS_DIR / 'ipa_matrix.png'}", 2)


@log_calls()
def per_company_profile_vs_benchmark():
    print_log('8.2 Per Company Profile vs Benchmark', 3)

    def profile(match):
        n = col.count_documents(match)
        rows = list(
            col.aggregate(
                [
                    {"$match": match}, {"$unwind": "$topics"},
                    {"$match": {"topics.aspect": {"$ne": "Other"}}},
                    {"$group": {"_id": {"r": "$_id", "a": "$topics.aspect", "p": "$topics.polarity"}}},
                    {"$group": {"_id": {"aspect": "$_id.a", "pol": "$_id.p"}, "k": {"$sum": 1}}}],
                allowDiskUse=True
            )
        )
        df = pd.json_normalize(rows)
        df["share"] = df.k / n
        return df.pivot(index="_id.aspect", columns="_id.pol", values="share").fillna(0)

    base = {"audit.is_dup": False}
    big = list(
        col.aggregate(
            [{"$match": base},
             {"$group": {"_id": {"id": "$company.id", "name": "$company.name"},
                         "n": {"$sum": 1}, "avg": {"$avg": "$rating.overall"}}},
             {"$match": {"n": {"$gte": 300}}}, {"$sort": {"n": -1}}]
        )
    )
    print_log([(b["_id"]["name"], b["n"], round(b["avg"], 2)) for b in big[:15]], 1)

    bench = profile(base)
    for b in big[:3]:
        comp = profile({**base, "company.id": b["_id"]["id"]})
        delta = (comp - bench).round(3).sort_values("negative", ascending=False)

        print_log(f"\n{b['_id']['name']}: criticism/praise rate minus benchmark\n {delta}", 1)


@log_calls()
def dashboard():
    print_log('8.3 Dashboard', 3)

    col = MongoClient("mongodb://localhost:27017")["transparent_reviews"]["reviews"]

    st.title("TransparentReviews — what employees praise and criticise")
    firms = [d["_id"] for d in col.aggregate(
        [
            {"$group": {"_id": "$company.name", "n": {"$sum": 1}}},
            {"$match": {"n": {"$gte": 200}}}, {"$sort": {"n": -1}}]
    )]
    firm = st.selectbox("Company", firms)

    rows = list(
        col.aggregate(
            [
                {"$match": {"company.name": firm}}, {"$unwind": "$topics"},
                {"$match": {"topics.aspect": {"$ne": "Other"}}},
                {"$group": {"_id": {"a": "$topics.aspect", "p": "$topics.polarity"}, "n": {"$sum": 1}}}]
        )
    )
    df = pd.json_normalize(rows).pivot(index="_id.a", columns="_id.p", values="n").fillna(0)
    st.subheader("Mentions per aspect");
    st.bar_chart(df)

    aspect = st.selectbox("Read criticisms about", sorted(df.index))
    quotes = col.aggregate(
        [{"$match": {"company.name": firm}}, {"$unwind": "$topics"},
         {"$match": {"topics.aspect": aspect, "topics.polarity": "negative"}},
         {"$sample": {"size": 8}}, {"$project": {"q": "$topics.segment"}}]
    )
    for q in quotes:
        st.write("•", q["q"])
