import re
import numpy as np
import pandas as pd
from pymongo import MongoClient, ASCENDING
from tqdm import tqdm

from p_1_Configs.p_0_config_logger import log_calls, print_log
from p_1_Configs.config_paths_and_params import RAW_CSV, MONGO_URI, DB_NAME, SEED, SAMPLE_SIZE, DATA_PROCESSED_DIR

N_TOTAL = 9_901_889             # Total number of records/rows/reviews
P_KEEP = SAMPLE_SIZE / N_TOTAL  # probab of keeping each row
rng = np.random.default_rng(SEED)

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
col = db["reviews"]

SUB = {"Career Opportunities": "career", "Compensation and Benefits": "comp_benefits",
       "Senior Management": "senior_mgmt", "Work/Life Balance": "wlb",
       "Culture & Values": "culture", "Diversity & Inclusion": "diversity"}
OPINION = {"v": "positive", "r": "mild", "x": "negative", "o": "no_opinion"}
FIRM_RE = re.compile(r"Reviews/(.+?)-Reviews-E(\d+)")


def s(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    x = str(x).strip()
    return x or None


def score(x):
    try:
        v = float(x)
        return v if 1 <= v <= 5 else None
    except (TypeError, ValueError):
        return None


def parse_status(x):
    x = s(x)
    if not x:
        return {"current": None, "tenure": None, "raw_status": None}
    low = x.lower()
    current = True if low.startswith("current") else False if low.startswith("former") else None
    tenure = x.split(",", 1)[1].strip() if "," in x else None
    return {"current": current, "tenure": tenure, "raw_status": x}


def parse_firm(link):
    link = s(link)
    m = FIRM_RE.search(link or "")
    if not m:
        return {"id": None, "name": None, "link": link}
    return {"id": m.group(2), "name": m.group(1).replace("-", " "), "link": link}


def to_doc(idx, r):
    d = pd.to_datetime(s(r.get("date")), errors="coerce", format="mixed")
    return {
        "_id": int(idx),
        "company": parse_firm(r.get("firm_link")),
        "date": None if pd.isna(d) else d.to_pydatetime(),
        "job_title": s(r.get("job")),
        "reviewer": parse_status(r.get("status")),
        "rating": {"overall": score(r.get("rating")),
                   **{short: score(r.get(long)) for long, short in SUB.items()}},
        "opinions": {"recommend": OPINION.get(s(r.get("Recommend"))),
                     "ceo": OPINION.get(s(r.get("CEO Approval"))),
                     "outlook": OPINION.get(s(r.get("Business Outlook")))},
        "text": {"title": s(r.get("title")), "pros": s(r.get("pros")), "cons": s(r.get("cons"))},
    }


@log_calls()
def ingestion_stream():
    print_log('Ingestion Stream Running', 3)
    col.drop()

    inserted = 0
    reader = pd.read_csv(
        RAW_CSV, chunksize=200_000, dtype=str, on_bad_lines="skip",
        encoding="utf-8", encoding_errors="replace"
    )
    for chunk in tqdm(reader, total=N_TOTAL // 200_000 + 1):
        keep = chunk[rng.random(len(chunk)) < P_KEEP]  # Bernoulli Random Sampling
        docs = [to_doc(i, r) for i, r in zip(keep.index, keep.to_dict("records"))]
        docs = [d for d in docs if d["rating"]["overall"] is not None]
        if docs:
            col.insert_many(docs, ordered=False)
            inserted += len(docs)
    print_log(f"inserted: {inserted}", 1)


@log_calls()
def indexing():
    print_log('Indexing', 3)

    col.create_index([("company.id", ASCENDING)])
    col.create_index([("rating.overall", ASCENDING)])
    col.create_index([("date", ASCENDING)])
    print_log(col.index_information().keys(), 1)


@log_calls()
def check_representation():
    print_log('Checking Representation', 3)

    full = pd.read_csv(DATA_PROCESSED_DIR / "full_rating_dist.csv").dropna()
    full["pct_full"] = 100 * full.n / full.n.sum()
    samp = pd.DataFrame(
        col.aggregate(
            [
                {"$group": {"_id": "$rating.overall", "n": {"$sum": 1}}}
            ]
        )
    ).rename(columns={"_id": "rating"})
    samp["pct_sample"] = 100 * samp.n / samp.n.sum()
    print_log(full.merge(samp, on="rating")[["rating", "pct_full", "pct_sample"]].round(2), 1)


@log_calls()
def ingestion_main():
    print_log('2.2 DATA - INGESTION IN MONGO DB', 3)

    # ingestion_stream()
    indexing()
    check_representation()
