from datetime import datetime
from pathlib import Path

# ---------------------------- SWITCHES ------------------------------- #
DEBUG_SWITCH = 1

# ---------------------------- PATHS ------------------------------- #

ROOT = Path(__file__).resolve().parents[1]

# --- DATA ---
DATA_DIR = ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
RAW_CSV = DATA_RAW_DIR / "all_reviews.csv"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_GOLD_DIR = DATA_DIR / "gold"
DOWNLOADS = Path.home() / "Downloads"

# --- RESULTS ---
RESULTS_DIR = ROOT / "results"

# --- PLOTS ---
PLOTS_DIR = RESULTS_DIR / "plots"

# --- MODELS ---
MODELS_DIR = RESULTS_DIR / "models"

# --- LOGS ---
LOGS_DIR = ROOT / "logs"

LOG_PATH = LOGS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

REMOVE_OLD_DIRS = [DATA_PROCESSED_DIR, RESULTS_DIR]
CREATE_DIRS = [DATA_PROCESSED_DIR, DATA_GOLD_DIR, RESULTS_DIR, PLOTS_DIR, MODELS_DIR]

# ---------------------------- PARAMS ------------------------------- #

# --- EXPERIMENT CONSTANTS ---
SEED = 42                       # one seed everywhere - reproducible numbers
SAMPLE_SIZE = 150_000           # reviews loaded into MongoDB
LABELLED_PER_CLASS = 10_000     # 20k labelledd set

# --- MONGO DB ---
MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "transparent_reviews"

# --- M3 PROCESSING INSTRUCTIONS ---
M3_COLAB_GUIDE = (
        "| =================================================================================================== |\n" +
        "| ================================= M3 PROCESSING INSTRUCTIONS ====================================== |\n" +
        "| =================================================================================================== |\n" +
        "| STEP 1: Create a folder on GDrive Home 'Google_COLABS_Notebooks'.                                   |\n" +
        "| STEP 2: Create 2 folders inside 'Google_COLABS_Notebooks': 'inputs' and 'outputs'.                  |\n" +
        "| STEP 3: Upload train,test,val and mixed_3star parquet files in 'inputs' folder.                     |\n" +
        "| STEP 4: Go to Google COLABS.                                                                        |\n" +
        "| STEP 5: Upload src/p_4_Models_Training/p_4_3_M3_fine_tuning_DistilRoBERTa_GPU.ipynb on COLABS.      |\n" +
        "| STEP 6: Change run type tpo T4 GPU.                                                                 |\n" +
        "| STEP 7: Click on Run all and wait for process to finish.                                            |\n" +
        "| STEP 8: Copy .npy files from outputs and paste into 'data/processed/' in here.                      |\n" +
        "| STEP 9: Copy 'distilroberta_best' folder from outputs and paste into 'results/models/' in here.     |\n" +
        "| STEP 10: Comment out the prior processes and Rerun from 4.4 model comparison function               |\n" +
        "| =================================================================================================== |"
)

SENTENCE_EMBEDDINGS_GUIDE = (
        "| =================================================================================================== |\n" +
        "| ========================== Sentence Embeddings Colab Processing Instructions ====================== |\n" +
        "| =================================================================================================== |\n" +
        "| STEP 1: Go to GDrive folder 'Google_COLABS_Notebooks' created earlier for 4.3 M3.                   |\n" +
        "| STEP 2: Upload segments.parquet files in 'inputs' folder from data / processed /.                   |\n" +
        "| STEP 3: Go to Google COLABS.                                                                        |\n" +
        "| STEP 4: Upload src / p_5_Topics_And_Polarity / p_5_2_sentence_embeddings_GPU.ipynb on COLABS.       |\n" +
        "| STEP 5: Change run type tpo T4 GPU.                                                                 |\n" +
        "| STEP 6: Click on Run all and wait for process to finish.                                            |\n" +
        "| STEP 7: Copy seg_emb.npy file from outputs and paste into 'data/processed/' in here.                |\n" +
        "| STEP 8: Comment out the prior processes and Rerun from 5.3 model comparison function                |\n" +
        "| =================================================================================================== |"

)


def m3_check():
    return True if \
        ((DATA_PROCESSED_DIR / "p_roberta_mixed.npy").exists()
         and
         (DATA_PROCESSED_DIR / "p_roberta_test.npy").exists()) \
        else False


def sent_embed_check():
    return True if (DATA_PROCESSED_DIR / "seg_emb.npy").exists() else False
