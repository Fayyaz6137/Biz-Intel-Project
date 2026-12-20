from p_1_Configs.config_paths_and_params import DEBUG_SWITCH
from p_1_Configs.p_0_config_logger import setup_logging, log_calls


@log_calls()
def main():
    # if DEBUG_SWITCH:
    # ------------------- 1. Setup Directories ----------------------------------------- #
    from p_1_Configs import p_1_config_dirs
    p_1_config_dirs.config_dirs_main()

    # ------------------- 2. Data  ----------------------------------------------------- #
    from src.p_2_Data import p_2_DATA_MAIN
    p_2_DATA_MAIN.data_main()

    # ------------------- 3. Pre-Processing  ------------------------------------------- #
    from src.p_3_Pre_Preocessing import p_3_PRE_PROCESSING_MAIN
    p_3_PRE_PROCESSING_MAIN.pre_processing_main()

    # ------------------- 4. Models Training  ------------------------------------------ #
    from src.p_4_Models_Training import p_4_MODELS_TRAINING_MAIN
    p_4_MODELS_TRAINING_MAIN.models_training_main()

    # ------------------- 5. Topic Modeling and Polarity  ------------------------------ #
    from src.p_5_Topics_And_Polarity import p_5_TOPIC_AND_POLARITY_MAIN
    p_5_TOPIC_AND_POLARITY_MAIN.topic_and_polarity_main()

    # ------------------- 6. Evaluation  ----------------------------------------------- #
    from src.p_6_Evaluation import p_6_EVALUATION_MAIN
    p_6_EVALUATION_MAIN.evaluation_main()

    # ------------------- 7. XAI SHAP and Topics  -------------------------------------- #
    from src.p_7_XAI_vs_SHAP_with_Topics import p_7_XAI_SHAP_TOPICS_MAIN
    impact = p_7_XAI_SHAP_TOPICS_MAIN.xai_shap_topics_main()

    # ------------------- 8. Recommendations and Conclusions  -------------------------- #
    from src.p_8_Recommendations_and_Conclusions import p_8_RECOMMENDATIONS_AND_CONCLUSIONS_MAIN
    p_8_RECOMMENDATIONS_AND_CONCLUSIONS_MAIN.recommendations_and_conclusions_main(impact)


if __name__ == "__main__":
    setup_logging()
    main()
