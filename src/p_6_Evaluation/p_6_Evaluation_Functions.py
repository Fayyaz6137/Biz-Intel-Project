import numpy as np, pandas as pd
import re
from bertopic import BERTopic
from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from pymongo import MongoClient
from sklearn.metrics import cohen_kappa_score, classification_report, f1_score
from scipy.stats import mannwhitneyu
from p_1_Configs.p_0_config_logger import print_log, log_calls
from p_1_Configs.config_paths_and_params import DATA_PROCESSED_DIR, DATA_GOLD_DIR, MODELS_DIR, SEED, MONGO_URI, DB_NAME

col = MongoClient(MONGO_URI)[DB_NAME]["reviews"]
seg = pd.read_parquet(DATA_PROCESSED_DIR / "segments.parquet")


@log_calls()
def intrinsic_coherence_diversity():
    print_log('6.1 Intrinsic: Coherence and Diversity', 3)

    emb = np.load(DATA_PROCESSED_DIR / "seg_emb.npy").astype(np.float32)
    rng = np.random.default_rng(SEED)

    fit_idx = rng.choice(len(seg), size=min(80_000, len(seg)), replace=False)
    docs_fit, emb_fit = seg.segment.iloc[fit_idx].tolist(), emb[fit_idx]
    topic_model = BERTopic.load(MODELS_DIR / "bertopic")
    topics_fit, _ = topic_model.transform(docs_fit, emb_fit)

    tok_docs = [re.findall(r"[a-z]+", d.lower()) for d in docs_fit]
    dictionary = Dictionary(tok_docs)
    topic_words = []

    for t in sorted(set(topics_fit) - {-1}):
        words = [w for w, _ in topic_model.get_topic(t)][:10]
        words = [w for w in words if " " not in w and w in dictionary.token2id]  # unigrams only
        if len(words) >= 3:
            topic_words.append(words)

    cv = CoherenceModel(
        topics=topic_words, texts=tok_docs, dictionary=dictionary,
        coherence="c_v", processes=1
    ).get_coherence()

    diversity = len({w for ws in topic_words for w in ws}) / sum(len(ws) for ws in topic_words)

    print_log(f"C_v coherence = {cv:.3f}   topic diversity = {diversity:.3f}", 1)


@log_calls()
def annotation_and_score():
    print_log('6.2 Creating Annotations and Scoring', 3)

    # Prepare annotation dataset
    gold = seg.sample(400, random_state=SEED)[
        ["review_id", "field", "segment"]
    ].reset_index()

    gold["gold_aspect"] = ""
    gold["gold_polarity"] = ""

    # Annotation files
    file_A = DATA_GOLD_DIR / "dev_annotator_A.csv"
    file_B = DATA_GOLD_DIR / "dev_annotator_B.csv"
    file_test = DATA_GOLD_DIR / "test_to_annotate.csv"

    if not file_A.exists():
        gold.iloc[:100].to_csv(file_A, index=False)

    if not file_B.exists():
        gold.iloc[:100].to_csv(file_B, index=False)

    if not file_test.exists():
        gold.iloc[100:].to_csv(file_test, index=False)

    # annotated manually saved back as CSV
    A = pd.read_csv(DATA_GOLD_DIR / "filled_dev_annotator_A.csv")
    B = pd.read_csv(DATA_GOLD_DIR / "filled_dev_annotator_B.csv")

    print_log(f"κ aspect: {round(cohen_kappa_score(A.gold_aspect, B.gold_aspect), 3)}", 1)
    print_log(f"κ polarity: {round(cohen_kappa_score(A.gold_polarity, B.gold_polarity), 3)}", 1)

    dev = pd.read_csv(DATA_GOLD_DIR / "dev_adjudicated.csv").merge(
        seg[["score", "best_aspect"]],
        left_on="index", right_index=True
    )

    test = pd.read_csv(DATA_GOLD_DIR / "test_annotated.csv").merge(
        seg[["score", "best_aspect"]],
        left_on="index", right_index=True
    )

    predict = lambda df, tau: np.where(df.score >= tau, df.best_aspect, "Other")

    # tune t on DEV only
    taus = np.round(np.arange(0.20, 0.61, 0.05), 2)
    dev_f1 = {t: f1_score(dev.gold_aspect, predict(dev, t), average="macro", zero_division=0) for t in taus}
    TAU = max(dev_f1, key=dev_f1.get)

    print_log(f"best τ: {TAU}", 1)

    # report on TEST
    test["pred_aspect"] = predict(test, TAU)

    print_log(classification_report(test.gold_aspect, test.pred_aspect, zero_division=0), 1)

    majority = test.gold_aspect.value_counts().idxmax()  # trivial baseline

    print_log(
        f"baseline macro-F1: "
        f"{f1_score(test.gold_aspect, [majority] * len(test), average='macro', zero_division=0)}", 1
    )

    # polarity: is 'pros = positive, cons = negative' correct or no ?
    field_pol = test.field.map({"pros": "positive", "cons": "negative"})

    print_log(f"polarity accuracy (field rule): {(field_pol == test.gold_polarity).mean()}", 1)

    print_log(pd.crosstab(test.field, test.gold_polarity), 1)  # where does the rule fail


@log_calls()
def criterion_validity_sub_ratings():
    print_log('6.3 criterion validity against sub-ratings', 3)

    PAIRS = {"Compensation & Benefits": "comp_benefits", "Work-Life Balance": "wlb",
             "Career Progression": "career", "Senior Management": "senior_mgmt",
             "Culture & Values": "culture", "Diversity & Inclusion": "diversity"}

    docs = list(col.find({"audit.is_dup": False}, {"rating": 1, "topics.aspect": 1, "topics.polarity": 1}))

    rows = []

    for aspect, sub in PAIRS.items():
        for d in docs:
            r = d["rating"]
            if r.get(sub) is None or r.get("overall") is None:
                continue
            pols = {t["polarity"] for t in d.get("topics", []) if t["aspect"] == aspect}
            group = ("both" if len(pols) == 2 else "criticised" if "negative" in pols
            else "praised" if "positive" in pols else "not mentioned")
            rows.append({"aspect": aspect, "group": group, "sub": r[sub], "dev": r[sub] - r["overall"]})
    v = pd.DataFrame(rows)

    print_log(v.groupby(["aspect", "group"])["dev"].agg(["mean", "size"]).round(2), 1)

    for aspect in PAIRS:
        x = v[(v.aspect == aspect) & (v.group == "criticised")].dev
        y = v[(v.aspect == aspect) & (v.group == "not mentioned")].dev
        print_log(f"{aspect} criticised vs not mentioned: p = {mannwhitneyu(x, y).pvalue}", 1)
