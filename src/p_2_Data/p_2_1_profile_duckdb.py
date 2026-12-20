import duckdb

from p_1_Configs.p_0_config_logger import log_calls, print_log
from p_1_Configs.config_paths_and_params import RAW_CSV, DATA_PROCESSED_DIR, RESULTS_DIR


@log_calls()
def profiling_duckdb():
    print_log('2.1 DATA - PROFILING DUCK DB', 3)

    con = duckdb.connect()

    # Creating SQL view as 'raw'. It behaves like a table but holds no stored data
    # all_varchar: read every column as text
    # ignore_errors: skip rows that cannot be parsed at all
    con.execute(
        f"""
        CREATE OR REPLACE VIEW raw AS
        SELECT * FROM read_csv('{RAW_CSV}', header = true, all_varchar = true,
                               ignore_errors = true, max_line_size = 10000000)
    """
    )

    # 1. Schema and size
    print(con.sql("DESCRIBE raw"))
    print(con.sql("SELECT COUNT(*) AS n_rows FROM raw"))

    # 2. Rating distribution (the label)
    print(
        con.sql(
            """
            SELECT TRY_CAST(rating AS DOUBLE)                         AS rating,
                   COUNT(*)                                           AS n,
                   ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct
            FROM raw
            GROUP BY 1
            ORDER BY 1
            """
        )
    )

    # 3. Companies and reviews per company ... for company overlap
    print(
        con.sql(
            """
            WITH per_firm AS (SELECT firm_link, COUNT(*) AS n FROM raw GROUP BY firm_link)
            SELECT COUNT(*)                                                  AS n_companies,
                   MEDIAN(n)                                                 AS median_reviews_per_company,
                   MAX(n)                                                    AS max_reviews_one_company,
                   SUM(CASE WHEN n >= 1000 THEN n ELSE 0 END) * 1.0 / SUM(n) AS share_in_big_firms
            FROM per_firm
            """
        )
    )

    # 4. Missingness of every interesting column
    cols = ["title", "pros", "cons", "advice", "Recommend", "CEO Approval", "Business Outlook",
            "Career Opportunities", "Compensation and Benefits", "Senior Management",
            "Work/Life Balance", "Culture & Values", "Diversity & Inclusion", "job", "date"]
    exprs = ", ".join(
        f"""ROUND(100.0 * AVG(CASE WHEN "{c}" IS NULL OR TRIM("{c}") = '' THEN 1 ELSE 0 END), 1) AS "{c}" """
        for c in cols
    )
    print(con.sql(f"SELECT {exprs} FROM raw").df().T)

    # 5. Exact duplicate texts in the FULL file, same pros + cons
    print(
        con.sql(
            """
            SELECT COUNT(*)                                                              AS n_rows,
                   COUNT(DISTINCT md5(COALESCE(pros, '') || '||' || COALESCE(cons, ''))) AS n_distinct_texts
            FROM raw
            """
        )
    )

    # 6. Most frequent texts
    print(
        con.sql(
            """
            SELECT LOWER(TRIM(cons)) AS cons_text, COUNT(*) AS n
            FROM raw
            GROUP BY 1
            ORDER BY n DESC
            LIMIT 25
            """
        )
    )

    con.sql(
        """SELECT TRY_CAST(rating AS DOUBLE) AS rating, COUNT(*) AS n
           FROM raw
           GROUP BY 1"""
    ).df().to_csv(RESULTS_DIR / "full_rating_dist.csv", index=False)

    print_log(f'Full Rating Distribution File Saved: {RESULTS_DIR / "full_rating_dist.csv"}', 2)
