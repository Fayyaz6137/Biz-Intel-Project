import pandas as pd
from pymongo import MongoClient

from p_1_Configs.p_0_config_logger import print_log, log_calls
from p_1_Configs.config_paths_and_params import MONGO_URI, DB_NAME

col = MongoClient(MONGO_URI)[DB_NAME]["reviews"]
agg = lambda p: pd.DataFrame(list(col.aggregate(p, allowDiskUse=True)))


@log_calls()
def eda():
    print_log('2.3 DATA - EDA', 3)

    # 1. Reviews per year and average rating
    by_year = agg(
        [
            {"$match": {"date": {"$ne": None}}},
            {"$group": {"_id": {"$year": "$date"}, "n": {"$sum": 1},
                        "avg_rating": {"$avg": "$rating.overall"}}},
            {"$sort": {"_id": 1}}]
    )

    # 2. Top companies reviews
    top_firms = agg(
        [
            {"$group": {"_id": "$company.name", "n": {"$sum": 1},
                        "avg": {"$avg": "$rating.overall"}}},
            {"$sort": {"n": -1}}, {"$limit": 20}]
    )

    # 3. Current vs former employees
    by_status = agg(
        [
            {"$group": {"_id": "$reviewer.current", "n": {"$sum": 1},
                        "avg": {"$avg": "$rating.overall"}}}]
    )

    # 4. Categorical opinions relation to the stars
    opinion_vs_rating = agg(
        [
            {"$group": {"_id": {"stars": "$rating.overall", "rec": "$opinions.recommend"},
                        "n": {"$sum": 1}}},
            {"$sort": {"_id.stars": 1}}]
    )

    # 5. Average sub-ratings by overall rating
    sub_by_overall = agg(
        [
            {"$group": {"_id": "$rating.overall",
                        **{k: {"$avg": f"$rating.{k}"} for k in
                           ["career", "comp_benefits", "senior_mgmt", "wlb", "culture", "diversity"]}}},
            {"$sort": {"_id": 1}}]
    )

    # 6. Text length distribution
    lengths = agg(
        [
            {"$project": {"pros_w": {"$size": {"$split": [{"$ifNull": ["$text.pros", ""]}, " "]}},
                          "cons_w": {"$size": {"$split": [{"$ifNull": ["$text.cons", ""]}, " "]}}}},
            {"$group": {"_id": None, "pros_avg": {"$avg": "$pros_w"}, "cons_avg": {"$avg": "$cons_w"},
                        "pros_max": {"$max": "$pros_w"}, "cons_max": {"$max": "$cons_w"}}}]
    )

    for name, df in [("by_year", by_year), ("top_firms", top_firms), ("by_status", by_status),
                     ("sub_by_overall", sub_by_overall), ("lengths", lengths)]:
        print_log(f"\n--- {name} ---\n {df.head(25)}", 1)
