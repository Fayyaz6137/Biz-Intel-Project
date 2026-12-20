import numpy as np, pandas as pd
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from p_1_Configs.config_paths_and_params import DATA_PROCESSED_DIR, RESULTS_DIR, MODELS_DIR, PLOTS_DIR, MONGO_URI, DB_NAME, SEED
from p_1_Configs.p_0_config_logger import print_log, log_calls
from pymongo import UpdateOne, MongoClient

col = MongoClient(MONGO_URI)[DB_NAME]["reviews"]
st_model = SentenceTransformer("all-MiniLM-L6-v2")
seg = pd.read_parquet(DATA_PROCESSED_DIR / "segments.parquet")
emb = np.load(DATA_PROCESSED_DIR / "seg_emb.npy").astype(np.float32)
rng = np.random.default_rng(SEED)
fit_idx = rng.choice(len(seg), size=min(80_000, len(seg)), replace=False)
docs_fit, emb_fit = seg.segment.iloc[fit_idx].tolist(), emb[fit_idx]

umap_model = UMAP(
    n_neighbors=15, n_components=5, min_dist=0.0,
    metric="cosine", random_state=SEED
)

hdbscan_model = HDBSCAN(
    min_cluster_size=150, min_samples=10, metric="euclidean",
    cluster_selection_method="eom", prediction_data=True
)

vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=10)

topic_model = BERTopic(
    embedding_model=st_model, umap_model=umap_model,
    hdbscan_model=hdbscan_model, vectorizer_model=vectorizer,
    representation_model=KeyBERTInspired(), top_n_words=10, verbose=True
)

topics_fit, _ = topic_model.fit_transform(docs_fit, emb_fit)


@log_calls()
def discover_topics_with_bertopic():
    print_log('Discovering Topics With BERTopic', 3)

    info = topic_model.get_topic_info()
    print_log(f"{len(info) - 1} topics; outlier share: {np.mean(np.array(topics_fit) == -1)}", 1)
    info["aspect"] = ""  # to be manually annotated/filled later

    info[["Topic", "Count", "Name", "Representation", "Representative_Docs", "aspect"]] \
        .to_csv(RESULTS_DIR / "topic_to_aspect.csv", index=False)

    print_log(f"File Saved: {RESULTS_DIR / 'topic_to_aspect.csv'}", 2)

    fig = topic_model.visualize_barchart(top_n_topics=16)

    fig.write_html(str(PLOTS_DIR / "topic_barchart.html"))
    fig.write_image(str(PLOTS_DIR / "topic_barchart.png"))
    print_log(f"Plot Saved: {PLOTS_DIR / 'topic_barchart.html.html'}", 2)
    print_log(f"Plot Saved: {PLOTS_DIR / 'topic_barchart.html.png'}", 2)

    topic_model.save(MODELS_DIR / "bertopic", serialization="safetensors", save_ctfidf=True)
    print_log(f"Model Saved: {MODELS_DIR / 'bertopic'}", 2)


@log_calls()
def prototypes_and_assigments():
    print_log('Prototypes and Assignments', 3)

    mapping = pd.read_csv(RESULTS_DIR / "topic_to_aspect_filled.csv")
    t2a = dict(zip(mapping.Topic, mapping.aspect.fillna("Other").replace("", "Other")))
    fit_aspect = np.array([t2a.get(t, "Other") for t in topics_fit])

    ASPECTS = sorted(set(fit_aspect) - {"Other"})
    proto = np.vstack([emb_fit[fit_aspect == a].mean(axis=0) for a in ASPECTS])
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)

    np.save(DATA_PROCESSED_DIR / "aspect_prototypes.npy", proto)
    print_log(f"File Saved: {DATA_PROCESSED_DIR / 'aspect_prototypes.npy'}", 2)

    best, score = [], []
    for k in range(0, len(emb), 100_000):       # batches - to keep memory low
        sims = emb[k:k + 100_000] @ proto.T     # cosine similarity
        best.append(sims.argmax(1));
        score.append(sims.max(1))
    seg["best_aspect"] = np.array(ASPECTS)[np.concatenate(best)]
    seg["score"] = np.concatenate(score)

    TAU = 0.35  # provisional
    seg["aspect"] = np.where(seg.score >= TAU, seg.best_aspect, "Other")

    print_log(seg.aspect.value_counts(normalize=True).round(3), 1)

    seg.to_parquet(DATA_PROCESSED_DIR / "segments.parquet")
    print_log(f"File Saved: {DATA_PROCESSED_DIR / 'segments.parquet'}", 2)


@log_calls()
def store_topics_in_MongoDB_and_summarise():
    print_log('Storing Topics and Summaries in Mongo DB', 3)

    ops = []
    for rid, g in seg.groupby("review_id"):
        topics = [{"field": f, "polarity": p, "aspect": a, "segment": s, "score": round(float(sc), 3)}
                  for f, p, a, s, sc in zip(g.field, g.polarity, g.aspect, g.segment, g.score)]
        ops.append(UpdateOne({"_id": int(rid)}, {"$set": {"topics": topics}}))
        if len(ops) == 5000:
            col.bulk_write(ops, ordered=False);
            ops = []
    if ops: col.bulk_write(ops, ordered=False)
    col.create_index([("topics.aspect", 1), ("topics.polarity", 1)])

    # How often is each aspect praised vs criticised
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


@log_calls()
def discover_topics_with_bertopic_main():
    print_log('5.3 Topic Discovery with BERTopic', 3)

    discover_topics_with_bertopic()

    if (RESULTS_DIR / "topic_to_aspect_filled.csv").exists():
        prototypes_and_assigments()
        store_topics_in_MongoDB_and_summarise()
    else:
        print_log(f"Fill out aspects in {RESULTS_DIR / 'topic_to_aspect_filled.csv'} first.", 1)
