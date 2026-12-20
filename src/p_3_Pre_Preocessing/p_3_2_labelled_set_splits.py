import numpy as np, pandas as pd
from pymongo import MongoClient, UpdateOne
from sklearn.model_selection import StratifiedGroupKFold
from p_1_Configs.p_0_config_logger import log_calls, print_log
from p_1_Configs.config_paths_and_params import MONGO_URI, DB_NAME, SEED, LABELLED_PER_CLASS, DATA_PROCESSED_DIR

col = MongoClient(MONGO_URI)[DB_NAME]["reviews"]

base_q = {"audit.is_dup": False, "company.id": {"$ne": None},
          "$or": [{"audit.pros_empty": False}, {"audit.cons_empty": False}]}
proj = {"company.id": 1, "rating.overall": 1, "text": 1}


def compose(t):
    """One input string per review. Empty fields become ''."""

    def g(k):
        value = t.get(k)

        if pd.isna(value):
            return ""

        return str(value).strip()

    return f"{g('title')}. Pros: {g('pros')} Cons: {g('cons')}"


def load(q):
    df = pd.json_normalize(list(col.find(q, proj)))
    df["text"] = [compose({"title": a, "pros": b, "cons": c}) for a, b, c in
                  zip(df["text.title"], df["text.pros"], df["text.cons"])]
    return df.rename(columns={"company.id": "cid", "rating.overall": "stars"})


@log_calls()
def split_labelled_sets():
    print_log('3.2 SPLITTING LABELLED SETS', 3)

    # 1. eligible binary reviews
    df = load({**base_q, "rating.overall": {"$in": [1, 2, 4, 5]}})
    df["label"] = (df["stars"] >= 4).astype(int)
    print_log(df["label"].value_counts(normalize=True), 1)  # natural class ratio

    # 2. cap 200 reviews per company but keeping it random
    df = df.sample(frac=1, random_state=SEED).groupby("cid").head(200)

    # 3. balance classes
    lab = (df.groupby("label", group_keys=False)
           .sample(n=LABELLED_PER_CLASS, random_state=SEED)
           .sample(frac=1, random_state=SEED)
           .reset_index(drop=True))

    print_log(f"Labelled columns: {lab.columns.tolist()}", 1)
    print_log(f"Balanced class distribution:\n{lab['label'].value_counts()}", 1)

    # lab = (df.groupby("label", group_keys=False)
    #        .apply(lambda g: g.sample(LABELLED_PER_CLASS, random_state=SEED))
    #        .sample(frac=1, random_state=SEED).reset_index(drop=True))

    # 4. Split: grouped and stratifeidd
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [test_idx for _, test_idx in sgkf.split(lab, lab["label"], groups=lab["cid"])]
    lab["split"] = "train"
    lab.loc[folds[0], "split"] = "test"
    lab.loc[folds[1], "split"] = "val"

    # Sanity checks
    print_log(lab.groupby("split")["label"].agg(["size", "mean"]), 1)
    tr_c = set(lab.loc[lab.split == "train", "cid"])

    print_log(
        "test companies also in train: " +
        str(lab.loc[lab.split == "test", "cid"].isin(tr_c).mean()),
        1
    )  # this should be 0.0 -- acheived

    # 5. 3-star mixed set for the separate analysis
    mixed = load({**base_q, "rating.overall": 3}).sample(3000, random_state=SEED)

    # Update Mongo
    col.bulk_write(
        [UpdateOne({"_id": i}, {"$set": {"ml.label": int(l), "ml.split": s}})
         for i, l, s in zip(lab["_id"], lab["label"], lab["split"])], ordered=False
    )

    # Save in File
    for s in ["train", "val", "test"]:
        lab[lab.split == s][["_id", "cid", "text", "label"]].to_parquet(DATA_PROCESSED_DIR / f"{s}.parquet")
        print_log(f"{s} Parquet File Saved: {DATA_PROCESSED_DIR / s}.parquet", 2)

    mixed[["_id", "cid", "text", "stars"]].to_parquet(DATA_PROCESSED_DIR / "mixed_3star.parquet")
    print_log(f"Mixed 3 Star Parquet File Saved: {DATA_PROCESSED_DIR / 'mixed_3star.parquet'}", 2)
