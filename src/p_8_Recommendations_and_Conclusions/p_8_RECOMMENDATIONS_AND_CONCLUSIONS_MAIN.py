from p_1_Configs.p_0_config_logger import log_calls, print_log
from src.p_8_Recommendations_and_Conclusions.p_8_Rec_and_Conc_Functions import importance_performance_matrix, per_company_profile_vs_benchmark, \
    dashboard


@log_calls()
def recommendations_and_conclusions_main(impact):
    print_log('8. Recommendations and Conclusions', 4)

    # ----- 8.1 Importance Performance Matrix ------- #
    importance_performance_matrix(impact)

    # ----- 8.2 Per Company Profile vs Benchmark ------- #
    per_company_profile_vs_benchmark()

    # # ----- 8.3 Dashboard ------- #
    # dashboard()

    print_log('8. Recommendations and Conclusions', 5)
