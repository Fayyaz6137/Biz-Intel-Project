from p_1_Configs.config_paths_and_params import MONGO_URI, DB_NAME
from p_1_Configs.p_0_config_logger import print_log, log_calls

print_log('8.3 Dashboard', 3)

import pandas as pd
import streamlit as st

from pymongo import MongoClient

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="TransparentReviews Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("TransparentReviews")
st.subheader("What employees praise and criticise")


# --------------------------------------------------
# 2. CONNECT TO MONGODB
# --------------------------------------------------

@st.cache_resource
def get_collection():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)

    # Check database connection
    client.admin.command("ping")

    return client[DB_NAME]["reviews"]


try:
    col = get_collection()
except Exception as e:
    st.error(f"MongoDB connection failed: {e}")
    st.stop()


# --------------------------------------------------
# 3. GET COMPANIES
# --------------------------------------------------

@st.cache_data(ttl=300)
def get_companies():
    firms = list(
        col.aggregate(
            [
                {
                    "$group": {
                        "_id": "$company.name",
                        "n": {"$sum": 1}
                    }
                },
                {
                    "$match": {
                        "n": {"$gte": 200},
                        "_id": {"$ne": None}
                    }
                },
                {
                    "$sort": {"n": -1}
                }
            ]
        )
    )

    return [d["_id"] for d in firms]


firms = get_companies()

if not firms:
    st.warning("No companies with at least 200 reviews were found.")
    st.stop()

# --------------------------------------------------
# 4. COMPANY SELECTION
# --------------------------------------------------

firm = st.selectbox("Select a company", firms)

st.divider()

# --------------------------------------------------
# 5. ASPECT MENTION COUNTS
# --------------------------------------------------

rows = list(
    col.aggregate(
        [

            {
                "$match": {
                    "company.name": firm
                }
            },

            {
                "$unwind": "$topics"
            },

            {
                "$match": {
                    "topics.aspect": {"$ne": "Other"}
                }
            },

            {
                "$group": {
                    "_id": {
                        "aspect": "$topics.aspect",
                        "polarity": "$topics.polarity"
                    },
                    "count": {"$sum": 1}
                }
            }

        ]
    )
)

if not rows:
    st.info("No aspect mentions found for this company.")
    st.stop()

df = pd.DataFrame(
    [
        {
            "aspect": r["_id"]["aspect"],
            "polarity": r["_id"]["polarity"],
            "count": r["count"]
        }
        for r in rows
    ]
)

df = df.pivot(
    index="aspect",
    columns="polarity",
    values="count"
).fillna(0)

# --------------------------------------------------
# 6. DISPLAY ASPECT CHART
# --------------------------------------------------

st.subheader("Mentions per aspect")

st.bar_chart(df)

st.caption("Number of positive, negative, neutral and mixed mentions.")

# --------------------------------------------------
# 7. READ EMPLOYEE CRITICISMS
# --------------------------------------------------

st.divider()

st.subheader("Read employee criticisms")

aspect = st.selectbox(
    "Select an aspect",
    sorted(df.index.tolist())
)

quotes = list(
    col.aggregate(
        [

            {
                "$match": {
                    "company.name": firm
                }
            },

            {
                "$unwind": "$topics"
            },

            {
                "$match": {
                    "topics.aspect": aspect,
                    "topics.polarity": "negative"
                }
            },

            {
                "$sample": {"size": 8}
            },

            {
                "$project": {
                    "_id": 0,
                    "quote": "$topics.segment"
                }
            }

        ]
    )
)

if quotes:
    for i, q in enumerate(quotes, start=1):
        st.write(f"{i}. {q['quote']}")
else:
    st.info("No negative comments found for this aspect.")
