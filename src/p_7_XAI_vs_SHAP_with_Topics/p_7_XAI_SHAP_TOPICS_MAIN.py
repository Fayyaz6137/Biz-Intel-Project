from p_1_Configs.p_0_config_logger import log_calls, print_log
from src.p_6_Evaluation.p_6_Evaluation_Functions import intrinsic_coherence_diversity, annotation_and_score, criterion_validity_sub_ratings
from src.p_7_XAI_vs_SHAP_with_Topics.p_7_XAI_SHAP_Functions import tokens_to_aspects, topic_impact_vs_shap


@log_calls()
def xai_shap_topics_main():
    print_log('7. XAI With SHAP vs Topics', 4)

    # ----- 7.1 XAI With SHAP on COLAB ------- #
    '''
    | =================================================================================================== |
    | ========================== Sentence Embeddings Colab Processing Instructions ====================== |
    | =================================================================================================== |
    | STEP 1: Go to GDrive folder 'Google_COLABS_Notebooks' created earlier for 4.3 M3 Process.           |
    | STEP 2: Upload test.parquet files in 'inputs' folder from data/processed/.                          |
    | STEP 3: Upload distilroberta_best folder in 'inputs' folder from results/models/.                   |
    | STEP 3: Go to Google COLABS.                                                                        |
    | STEP 4: Upload src/p_7_XAI_vs_SHAP_with_Topics/p_7_1_XAI_SHAP_GPU.ipynb on COLABS.                  |
    | STEP 5: Change run type tpo T4 GPU.                                                                 |
    | STEP 6: Click on Run all and wait for process to finish.                                            |
    | STEP 7: Copy seg_emb.npy file from outputs and paste into 'data/processed/' in here.                |
    | STEP 8: Comment out the prior processes and Rerun from 5.3 model comparison function                |
    | =================================================================================================== |
   '''

    # ----- 7.2 Tokens to Aspects ------- #
    shap_by_aspect = tokens_to_aspects()

    # ----- 7.3 Topic Impact vs SHAP ------- #
    impact  = topic_impact_vs_shap(shap_by_aspect)

    return impact

    print_log('7. XAI With SHAP vs Topics', 5)
