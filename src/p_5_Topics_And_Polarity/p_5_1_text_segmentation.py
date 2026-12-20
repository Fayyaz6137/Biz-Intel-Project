import re, numpy as np, pandas as pd
from pymongo import MongoClient
from p_1_Configs.config_paths_and_params import MONGO_URI, DB_NAME, DATA_PROCESSED_DIR
from src.p_3_Pre_Preocessing.p_3_1_pre_preocessing import normalization, NULL_RE
from p_1_Configs.p_0_config_logger import print_log, log_calls

col = MongoClient(MONGO_URI)[DB_NAME]["reviews"]


@log_calls()
def text_segmentation():
    print_log('5.1 Text Segmentation', 3)

    # split on new lines, sentence ends, semicolons and bullet markers
    SPLIT_RE = re.compile(r"[\n\r]+|(?<=[.!?;])\s+|\s+[-•*]\s+")

    rows = []
    for d in col.find({"audit.is_dup": False}, {"text.pros": 1, "text.cons": 1}):
        for field, pol in (("pros", "positive"), ("cons", "negative")):
            for part in SPLIT_RE.split(d["text"].get(field) or ""):
                part = part.strip(" -•*\t")
                n = normalization(part)
                if len(n) < 3 or NULL_RE.match(n):  # drop 'none', 'n/a', fragments
                    continue
                rows.append(
                    {"review_id": d["_id"], "field": field,
                     "polarity": pol, "segment": part[:300]}
                )

    seg = pd.DataFrame(rows)

    print_log(f"{len(seg)} segments from {seg.review_id.nunique()} reviews", 1)
    print_log(seg.groupby("field").size(), 1)

    seg.to_parquet(DATA_PROCESSED_DIR / "segments.parquet")
    print_log(f"File Saved: {DATA_PROCESSED_DIR / 'segments.parquet'}", 2)
