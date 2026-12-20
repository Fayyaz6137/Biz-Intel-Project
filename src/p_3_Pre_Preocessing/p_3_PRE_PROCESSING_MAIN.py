from p_1_Configs.p_0_config_logger import log_calls, print_log
from src.p_3_Pre_Preocessing import p_3_1_pre_preocessing, p_3_2_labelled_set_splits


@log_calls()
def pre_processing_main():
    print_log('3. PRE-PROCESING', 4)

    # ----- 3.1 Pre-Processing ------- #
    p_3_1_pre_preocessing.pre_process()

    # ----- 3.2 Splitting Sets ------- #
    p_3_2_labelled_set_splits.split_labelled_sets()

    print_log('3. PRE-PROCESING', 5)
