import re, hashlib
from pymongo import MongoClient, UpdateOne
import pandas as pd
from sklearn.model_selection import train_test_split
from p_1_Configs.p_0_config_logger import log_calls, print_log
from p_1_Configs.config_paths_and_params import MONGO_URI, DB_NAME

col = MongoClient(MONGO_URI)[DB_NAME]["reviews"]

NULL_RE = re.compile(
    r"^(none|nothing|nil|na|n a|no|no cons|no pros|not applicable|nothing really|"
    r"nothing to say|none that i can think of|can t think of any|cannot think of any|"
    r"no comment|nothing comes to mind|not much|none really)$"
)


def normalization(t):
    """lowercase, keep letters/digits/spaces, collapse whitespace"""
    t = re.sub(r"[^a-z0-9 ]", " ", (t or "").lower())
    return re.sub(r"\s+", " ", t).strip()


@log_calls()
def audit():
    print_log('Normalizing', 3)

    ops = []
    for d in col.find({}, {"text": 1}):
        title, pros, cons = (normalization(d["text"].get(k)) for k in ("title", "pros", "cons"))
        pros_empty = (pros == "") or bool(NULL_RE.match(pros))
        cons_empty = (cons == "") or bool(NULL_RE.match(cons))
        ops.append(
            UpdateOne(
                {"_id": d["_id"]}, {"$set": {"audit": {
                    "text_hash": hashlib.sha1(f"{pros}||{cons}".encode()).hexdigest(),
                    "full_hash": hashlib.sha1(f"{title}||{pros}||{cons}".encode()).hexdigest(),
                    "pros_empty": pros_empty,
                    "cons_empty": cons_empty,
                    "n_words": len(pros.split()) + len(cons.split()),
                }}}
            )
        )
        if len(ops) == 5000:
            col.bulk_write(ops, ordered=False);
            ops = []
    if ops:
        col.bulk_write(ops, ordered=False)

    print_log(f"pros empty: {col.count_documents({'audit.pros_empty': True})}", 1)
    print_log(f"cons empty: {col.count_documents({'audit.cons_empty': True})}", 1)
    print_log(f"very short (<4 words): {col.count_documents({'audit.n_words': {'$lt': 4}})}", 1)

    # print_log(f"pros empty:", col.count_documents({"audit.pros_empty": True}))
    # print_log(f"cons empty:", col.count_documents({"audit.cons_empty": True}))
    # print_log(f"very short (<4 words):", col.count_documents({"audit.n_words": {"$lt": 4}}))


@log_calls()
def duplicate_detection():
    print_log('Detecting Duplicates', 3)

    dups = list(
        col.aggregate(
            [
                {"$group": {"_id": "$audit.text_hash", "n": {"$sum": 1},
                            "ids": {"$push": "$_id"},
                            "companies": {"$addToSet": "$company.id"},
                            "ratings": {"$addToSet": "$rating.overall"}}},
                {"$match": {"n": {"$gt": 1}}},
                {"$sort": {"n": -1}}], allowDiskUse=True
        )
    )

    n_dup_rows = sum(g["n"] - 1 for g in dups)  # rows beyond the first copy
    cross_company = sum(1 for g in dups if len(g["companies"]) > 1)
    conflicting = sum(1 for g in dups if len(g["ratings"]) > 1)

    print_log(f"duplicate groups: {len(dups)}, redundant rows: {n_dup_rows}", 1)
    print_log(f"groups spanning several companies: {cross_company}  (boilerplate)", 1)
    print_log(f"groups with conflicting star ratings: {conflicting}  (same text, different label!)", 1)


    ops = [UpdateOne({"_id": i}, {"$set": {"audit.is_dup": True}})
           for g in dups
           for i in sorted(g["ids"])[1:]] # starting from 1 instead of 0, means not glagging the first row

    col.update_many({}, {"$set": {"audit.is_dup": False}})
    for k in range(0, len(ops), 5000):
        col.bulk_write(ops[k:k + 5000], ordered=False)


@log_calls()
def leakage_check():
    print_log('Checking Leakage', 3)

    RATING_RE = r"(\b[1-5]\s*(/|out of)\s*5\b|\b[1-5]\s*stars?\b|\b10\s*/\s*10\b)"
    n = col.count_documents({"text.title": {"$regex": RATING_RE, "$options": "i"}})
    print_log(f"titles mentioning a score: {n}", 1)


@log_calls()
def overlap_quantification():
    print_log('Overlap Quantification', 3)

    df = pd.DataFrame(list(col.find({"audit.is_dup": False}, {"company.id": 1})))
    df["cid"] = df["company"].map(lambda c: c["id"])
    tr, te = train_test_split(df, test_size=0.15, random_state=42)
    overlap = te["cid"].isin(set(tr["cid"])).mean()

    print_log(f"random split: {overlap:.1%} of test reviews come from companies seen in training", 1)


@log_calls()
def pre_process():
    print_log('3.1 PRE-PROCESS', 3)

    audit()
    duplicate_detection()
    leakage_check()
    overlap_quantification()
