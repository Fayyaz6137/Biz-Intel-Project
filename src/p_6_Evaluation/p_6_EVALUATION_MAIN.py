from p_1_Configs.p_0_config_logger import log_calls, print_log
from src.p_6_Evaluation.p_6_Evaluation_Functions import intrinsic_coherence_diversity, annotation_and_score, criterion_validity_sub_ratings


@log_calls()
def evaluation_main():
    print_log('6. EVALUATION', 4)

    # ----- 6.1 Intrinsic: Coherence and Diversity ------- #
    intrinsic_coherence_diversity()

    # ----- 6.2 Annotations and Score ------- #
    annotation_and_score()

    # ----- 6.3 criterion validity against sub-ratings ------- #
    criterion_validity_sub_ratings()

    print_log('6. EVALUATION', 5)

