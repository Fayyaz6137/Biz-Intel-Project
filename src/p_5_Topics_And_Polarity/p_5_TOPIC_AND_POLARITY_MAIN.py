from p_1_Configs.p_0_config_logger import print_log, log_calls
from p_1_Configs.config_paths_and_params import SENTENCE_EMBEDDINGS_GUIDE, sent_embed_check
from src.p_5_Topics_And_Polarity.p_5_1_text_segmentation import text_segmentation
from src.p_5_Topics_And_Polarity.p_5_3_topic_discovery_bertopic import discover_topics_with_bertopic_main


@log_calls()
def topic_and_polarity_main():
    print_log('5. TOPIC MODELING AND POLARITY', 4)

    # ----- 5.1 Text Segmentation ------- #
    text_segmentation()

    # ----- 5.2 Sentence Embeddings COLAB ----- #
    '''
    | =================================================================================================== |
    | ========================== Sentence Embeddings Colab Processing Instructions ====================== |
    | =================================================================================================== |
    | STEP 1: Go to GDrive folder 'Google_COLABS_Notebooks' created earlier for 4.3 M3 Process.           |
    | STEP 2: Upload segments.parquet files in 'inputs' folder from data/processed/.                      |
    | STEP 3: Go to Google COLABS.                                                                        |
    | STEP 4: Upload src/p_5_Topics_And_Polarity/p_5_2_sentence_embeddings_GPU.ipynb on COLABS.           |
    | STEP 5: Change run type tpo T4 GPU.                                                                 |
    | STEP 6: Click on Run all and wait for process to finish.                                            |
    | STEP 7: Copy seg_emb.npy file from outputs and paste into 'data/processed/' in here.                |
    | STEP 8: Comment out the prior processes and Rerun from 5.3 model comparison function                |
    | =================================================================================================== |
   '''

    # ----- 5.3 Topic Discovery with BERTopic-------------------------- #
    discover_topics_with_bertopic_main() if sent_embed_check() else print_log(SENTENCE_EMBEDDINGS_GUIDE, 1)


print_log('5. TOPIC MODELING AND POLARITY', 5)
