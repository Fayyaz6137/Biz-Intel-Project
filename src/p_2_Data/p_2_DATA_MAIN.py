from p_1_Configs.p_0_config_logger import log_calls, print_log
from src.p_2_Data import p_2_1_profile_duckdb, p_2_2_ingestion_mongo, p_2_3eda


@log_calls()
def data_main():
    print_log('2. DATA', 4)

    # ----- 2.1 Profile DuckDB ------- #
    p_2_1_profile_duckdb.profiling_duckdb()

    # ----- 2.2 Ingestion Mongo ------ #
    p_2_2_ingestion_mongo.ingestion_main()

    # ----- 2.3 EDA ------------------ #
    p_2_3eda.eda()

    print_log('2. DATA', 5)
