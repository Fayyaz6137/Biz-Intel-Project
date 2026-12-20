import pandas as pd
from p_1_Configs.p_0_config_logger import print_log, log_calls
from p_1_Configs.config_paths_and_params import DATA_PROCESSED_DIR, M3_COLAB_GUIDE, m3_check
from src.p_4_Models_Training.p_4_1_M1_tf_idf_plus_logistic_regression import m1_tf_idf_plus_logistic_regression
from src.p_4_Models_Training.p_4_2_M2_light_gbm_on_tf_idf import m2_LightGBM_on_TF_IDF_4_2
from src.p_4_Models_Training.p_4_4_models_comparison import compared_models

tr, va, te = (pd.read_parquet(DATA_PROCESSED_DIR / f"{s}.parquet") for s in ["train", "val", "test"])


@log_calls()
def models_training_main():
    print_log('4. MODELS TRAINING', 4)

    # ----- 4.1 M1 - TF-IDF + Logistic Regression ------- #
    res_lr, p_lr, res_random = m1_tf_idf_plus_logistic_regression(tr, te, va)

    # ----- 4.2 M2 - LightGBM on TF-IDF------------------ #
    res_lgbm = m2_LightGBM_on_TF_IDF_4_2(tr, te, va)

    # ----- 4.3 M3 - Finetuning Distilroberta COLAB ----- #
    '''
    | =================================================================================================== |
    | ================================ M3 COLAB PROCESSING INSTRUCTIONS ================================= |
    | =================================================================================================== |
    | STEP 1: Create a folder on GDrive Home 'Google_COLABS_Notebooks'.                                   |
    | STEP 2: Create 2 folders inside 'Google_COLABS_Notebooks': 'inputs' and 'outputs'.                  |
    | STEP 3: Upload train,test,val and mixed_3star parquet files in 'inputs' folder.                     |
    | STEP 4: Go to Google COLABS.                                                                        |
    | STEP 5: Upload src/p_4_Models_Training/p_4_3_M3_fine_tuning_DistilRoBERTa_GPU.ipynb on COLABS.      |
    | STEP 6: Change run type tpo T4 GPU.                                                                 |
    | STEP 7: Click on Run all and wait for process to finish.                                            |
    | STEP 8: Copy .npy files from outputs and paste into 'data/processed/' in here.                      |
    | STEP 9: Copy 'distilroberta_best' folder from outputs and paste into 'results/models/' in here.     |
    | STEP 10: Comment out the prior processes and Rerun from 4.4 model comparison function               |
    | =================================================================================================== |
   '''

    # ----- 4.4 Models Comparison-------------------------- #
    compared_models(te, res_lr, res_random, p_lr, res_lgbm) if m3_check() else print_log(M3_COLAB_GUIDE, 1)

    print_log('4. MODELS TRAINING', 5)
