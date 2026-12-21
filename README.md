# 📊 Transparent Reviews - What Employees Praise and Criticise

**Business Intelligence and Big Data Analytics · Homework · A.Y. 2026/27**
MSc Data Science · Università degli Studi di Milano-Bicocca

| Name and surname | Student ID | E-mail |
|---|---|---|
| Fayyaz Hussain Shah | 946912 | f.shah5@campus.unimib.it |
| Hussein Shamas | 946916| h.shamas@campus.unimib.it  |
| Khizar Razzaq| 947854| k.razzaq@campus.unimib.it  |

---

## 📌 Overview

This project turns 9.9 million Glassdoor employee reviews into evidence-based advice for employers:

1. **Big data profiling** of the full 3.8 GB CSV with **DuckDB** (out-of-core).
2. **Document store:** a 150,000-review random sample loaded into **MongoDB** as nested documents.
3. **Data audit:** null content, duplicates, target leakage and company overlap.
4. **Sentiment classification** (1-2★ vs 4-5★) with three model families on a company-grouped split: TF-IDF + Logistic Regression, LightGBM, fine-tuned DistilRoBERTa.
5. **Topics and polarity:** pros/cons fragments -> BERTopic -> 15 aspects; polarity from the Pros/Cons field.
6. **Topic evaluation:** coherence, a hand-labelled gold set, agreement with the reviewers' sub-ratings.
7. **Explainability:** SHAP on DistilRoBERTa, compared with the topics.
8. **Recommendations:** importance–performance matrix and company profiles.

### Headline results

| Result | Value |
|---|---|
| Best classifier (unseen companies) | DistilRoBERTa, macro-F1 **0.904** [0.893–0.915], ROC-AUC 0.964 |
| Other classifiers | Logistic Regression 0.867 · LightGBM 0.856 |
| Topic assignment vs human labels (300 fragments) | accuracy 49%, macro-F1 0.41 (majority baseline 0.03) |
| Pros/Cons polarity rule vs human judgement | 85% |
| SHAP vs topic impact (Spearman) | p = **0.91** |
| Fix first | Management & Leadership: criticised in 25.9% of reviews, −0.94 stars |

---

## 🗂 Project Structure

**Note:** `data/processed`, `results` and `logs` are generated when the program runs. `data/` and `results/` are in `.gitignore`, so the raw data, the hand-made files and the outputs are **not** in the repository (see [Step 2](#2-get-the-data-and-the-hand-made-files)).

```python
Biz-Intel-Project/
│
├── README.md
├── requirements.txt
├── main.py                                         #---------------- Starting Point ----------------#
├── dashboard.py                                    # Dashboard
│
├── p_1_Configs/                                    #---------------- Phase 1: Setup ----------------#
│   ├── config_paths_and_params.py                  # paths, seed, MongoDB URI, sample sizes, Colab guides
│   ├── p_0_config_logger.py                        # logger + print_log / log_calls
│   └── p_1_config_dirs.py                          # cleans and creates output folders
│
├── data/
│   ├── raw/all_reviews.csv                         # Glassdoor Job Reviews 2 (3.8 GB, 9.9M rows)
│   ├── processed/                                  # parquet splits, segments, embeddings, predictions, SHAP
│   └── gold/                                       # hand-labelled fragments + annotation guideline
│
├── src/
│   ├── p_2_Data/                                   #---------------- Phase 2: Data ----------------#
│   │   ├── p_2_DATA_MAIN.py
│   │   ├── p_2_1_profile_duckdb.py                 # out-of-core profile of the full CSV
│   │   ├── p_2_2_ingestion_mongo.py                # 150k Bernoulli sample -> MongoDB + indexes
│   │   └── p_2_3eda.py                             # EDA with aggregation pipelines
│   │
│   ├── p_3_Pre_Preocessing/                        #---------------- Phase 3: Audit & Splits ----------------#
│   │   ├── p_3_PRE_PROCESSING_MAIN.py
│   │   ├── p_3_1_pre_preocessing.py                # null content, duplicates, leakage, overlap
│   │   └── p_3_2_labelled_set_splits.py            # 20k labelled set, company-grouped splits
│   │
│   ├── p_4_Models_Training/                        #---------------- Phase 4: Classification ----------------#
│   │   ├── p_4_MODELS_TRAINING_MAIN.py
│   │   ├── evaluation_generic.py
│   │   ├── p_4_1_M1_tf_idf_plus_logistic_regression.py
│   │   ├── p_4_2_M2_light_gbm_on_tf_idf.py
│   │   ├── p_4_3_M3_fine_tuning_DistilRoBERTa_GPU.ipynb   # Colab GPU
│   │   └── p_4_4_models_comparison.py
│   │
│   ├── p_5_Topics_And_Polarity/                    #---------------- Phase 5: Topics & Polarity ----------------#
│   │   ├── p_5_TOPIC_AND_POLARITY_MAIN.py
│   │   ├── p_5_1_text_segmentation.py
│   │   ├── p_5_2_sentence_embeddings_GPU.ipynb     # Colab GPU
│   │   └── p_5_3_topic_discovery_bertopic.py
│   │
│   ├── p_6_Evaluation/                             #---------------- Phase 6: Topic Evaluation ----------------#
│   │   ├── p_6_EVALUATION_MAIN.py
│   │   └── p_6_Evaluation_Functions.py
│   │
│   ├── p_7_XAI_vs_SHAP_with_Topics/                #---------------- Phase 7: Explainability ----------------#
│   │   ├── p_7_XAI_SHAP_TOPICS_MAIN.py
│   │   ├── p_7_1_XAI_SHAP_GPU.ipynb                # Colab GPU
│   │   └── p_7_XAI_SHAP_Functions.py
│   │
│   └── p_8_Recommendations_and_Conclusions/        #---------------- Phase 8: Recommendations ----------------#
│       ├── p_8_RECOMMENDATIONS_AND_CONCLUSIONS_MAIN.py
│       └── p_8_Rec_and_Conc_Functions.py
│
├── results/                                        #---------------- Outputs ----------------#
│   ├── models/  # (bertopic/, distilroberta_best/, lr.joblib)
│   ├── plots/   # (three_star_hist.png, topic_barchart.png, shap_global_tokens.png, shap_review_*.html, ipa_matrix.png)
│   └── *.csv    # (full_rating_dist, model_comparison, topic_to_aspect_filled, aspect_consolidation_map, xai_vs_topics)
│
├── logs/                                           # one log file per run
│
└── Report_and_Presentation/                        # Report & Presentation
    ├── Biz_Intel_Project_Presentation_946912.pdf   
    └── Biz_Intel_Project_Report_946912.pdf         
```

---

## ⚙️ Requirements

| Item | Notes |
|---|---|
| Python | 3.11 (tested on Windows with PyCharm) |
| MongoDB | Community Server 7, running on `mongodb://localhost:27017` (local install or Docker) |
| Disk / RAM | ~10 GB free disk, 16 GB RAM recommended |
| Google account | Google Drive + Colab with a **T4 GPU** for the three `*_GPU.ipynb` notebooks |
| Kaggle account | to download the dataset |
| Optional | MongoDB Compass to browse the documents |

---

## 🚀 How to Reproduce

### 1. Set up the environment

```bash
git clone https://github.com/Fayyaz6137/Biz-Intel-Project.git
cd Biz-Intel-Project

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Start MongoDB, for example with Docker:

```bash
docker run -d --name mongo-treviews -p 27017:27017 -v treviews_data:/data/db mongo:7
```

The database (`transparent_reviews`) and collection (`reviews`) are created automatically.

### 2. Get the data and the hand-made files

**Raw data.** Download *Glassdoor Job Reviews 2* from Kaggle and save the CSV as **`data/raw/all_reviews.csv`** (rename it if needed):
<https://www.kaggle.com/datasets/davidgauthier/glassdoor-job-reviews-2>

```bash
pip install kaggle      # needs ~/.kaggle/kaggle.json (Kaggle → Settings → Create New API Token)
kaggle datasets download -d davidgauthier/glassdoor-job-reviews-2 -p data/raw --unzip
```

**Hand-made files.** These were produced by people, not by the code, and are needed to reproduce the topic results. Download them from [link to shared Google Drive folder]:

| File | Put it in | What it is |
|---|---|---|
| `topic_to_aspect_filled.csv` | `results/` | BERTopic topic -> aspect names (15 aspects) |
| `aspect_consolidation_map.csv` | `results/` | how the 72 first-draft names were merged into 15 (documentation only) |
| `filled_dev_annotator_A.csv`, `filled_dev_annotator_B.csv` | `data/gold/` | 100 dev fragments labelled by two annotators |
| `dev_adjudicated.csv` | `data/gold/` | agreed labels for the 100 dev fragments (used to tune τ) |
| `test_annotated.csv` | `data/gold/` | 300 test fragments labelled by hand (used for the reported scores) |
| `annotation_guideline.md` | `data/gold/` | labelling rules |

> ⚠️ **Stage 1 deletes `data/processed/` and `results/`** (`config_dirs_main()` -> `clean_dirs()`). Keep a copy of `topic_to_aspect_filled.csv` outside `results/` and copy it back before Run 3. `data/gold/` and `data/raw/` are not deleted.

### 3. Run the pipeline

The pipeline runs **locally** with `python main.py`, but three steps need a GPU and run in **Google Colab**. You therefore run `main.py` three times, commenting stages in or out in `main.py` as shown below. Every run writes a log to `logs/`.

```
Run 1 (local)  stages 1–4  ->  Colab A: DistilRoBERTa
Run 2 (local)  stage 4     ->  segmentation (one command)  ->  Colab B: embeddings  ->  Colab C: SHAP
Run 3 (local)  stages 5–8
```

#### Run 1 - data, audit, splits, classic models (local, ~15–25 min)

In `main.py`, **keep stages 1–4** and **comment out stages 5–8**. Then:

```bash
python main.py
```

What it does:
- **Stage 1** cleans and creates the output folders.
- **Stage 2** profiles the full CSV with DuckDB (~1 min) and writes `results/full_rating_dist.csv`. It then streams the CSV, keeps each row with probability 150,000 / 9,901,889 (seed 42), inserts ~149,887 documents into MongoDB and creates indexes. EDA aggregations are written to the log.
- **Stage 3** adds the `audit` fields, flags duplicates, measures company overlap, builds the 20,000 labelled set with company-grouped splits, writes `ml.label` / `ml.split` to MongoDB, and exports `train/val/test.parquet` and `mixed_3star.parquet`.
- **Stage 4** trains Logistic Regression and LightGBM. Because the DistilRoBERTa predictions don't exist yet, it prints the Colab instructions instead of the comparison.

> `check_representation()` reads `data/processed/full_rating_dist.csv`, while the profile writes `results/full_rating_dist.csv`. Copy the file into `data/processed/` (or change the path to `RESULTS_DIR`) before ingestion, or that check fails.

#### Colab A - fine-tune DistilRoBERTa (~15–20 min on a T4)

1. In Google Drive, create `MyDrive/Google_COLABS_Notebooks/` with two subfolders, `inputs/` and `outputs/`.
2. Upload `train.parquet`, `val.parquet`, `test.parquet` and `mixed_3star.parquet` from `data/processed/` to `inputs/`.
3. Open `src/p_4_Models_Training/p_4_3_M3_fine_tuning_DistilRoBERTa_GPU.ipynb` in Colab, set *Runtime → Change runtime type → T4 GPU*, and *Run all*.
4. From `outputs/`, copy `p_roberta_test.npy` and `p_roberta_mixed.npy` to `data/processed/`, and the `distilroberta_best/` folder to `results/models/`.

#### Run 2 - model comparison (local, ~5 min)

In `main.py`, **comment out stages 1–3 and 5–8** (keep stage 4) and run `python main.py`. It retrains the two classic models (deterministic, seed 42) and writes `results/model_comparison.csv` and `results/plots/three_star_hist.png`.

Then create the text fragments for the topic step:

```bash
python -c "from p_1_Configs.p_0_config_logger import setup_logging; setup_logging(); from src.p_5_Topics_And_Polarity.p_5_1_text_segmentation import text_segmentation; text_segmentation()"
```

This writes `data/processed/segments.parquet` (563,342 fragments). It's run on its own because `p_5_3` loads `segments.parquet` and `seg_emb.npy` as soon as it is imported.

#### Colab B - sentence embeddings (~5 min on a T4)

1. Upload `data/processed/segments.parquet` to `inputs/`.
2. Run `src/p_5_Topics_And_Polarity/p_5_2_sentence_embeddings_GPU.ipynb` on a T4 GPU.
3. Copy `outputs/seg_emb.npy` to `data/processed/`.

#### Colab C - SHAP explanations (~30–60 min on a T4)

1. Make sure `inputs/` contains `test.parquet` and the `distilroberta_best/` folder.
2. Run `src/p_7_XAI_vs_SHAP_with_Topics/p_7_1_XAI_SHAP_GPU.ipynb` on a T4 GPU.
3. Copy `sample.parquet`, `shap_positive.npz` and `shap_values.npz` to `data/processed/`, and `shap_global_tokens.png` and `shap_review_*.html` to `results/plots/`.

#### Run 3 - topics, evaluation, SHAP vs topics, recommendations (local, ~8 min)

1. Check that `results/topic_to_aspect_filled.csv` and the `data/gold/` files from Step 2 are in place.
2. In `main.py`, **comment out stages 1–4** and keep **stages 5–8**.
3. Run `python main.py`.

What it does:
- **Stage 5** re-creates the fragments (same result as before), fits BERTopic on 80,000 fragments (115 topics), builds one prototype per aspect, assigns every fragment to its nearest aspect if similarity ≥ τ, stores the `topics[]` array in MongoDB and logs the praise/criticism shares.
- **Stage 6** computes coherence and diversity, the annotator agreement (κ), tunes τ on the dev set, scores the 300 test fragments, checks the Pros/Cons polarity rule and runs the sub-rating validity test.
- **Stage 7** sums SHAP values per aspect segment, runs the OLS regression of stars on aspect mentions, computes Spearman ρ and writes `results/xai_vs_topics.csv`.
- **Stage 8** draws `results/plots/ipa_matrix.png` and logs the profiles of the three largest companies against the benchmark.

### 4. Optional - dashboard

```bash
streamlit run dashboard.py
```

It reads MongoDB directly: choose a company, see praise/criticism per aspect and read sample criticisms.

---

## ✅ Reproducing the exact reported numbers

The report and slides were produced with three settings that differ from the code as committed. To get the same numbers:

| What | File | Change |
|---|---|---|
| Similarity threshold τ | `src/p_5_Topics_And_Polarity/p_5_3_topic_discovery_bertopic.py`, line `TAU = 0.35` | set `TAU = 0.30` (the value stage 6 selects on the dev set), then rerun stages 5–8 |
| Sub-rating check for management | `src/p_6_Evaluation/p_6_Evaluation_Functions.py`, `PAIRS` | rename the key `"Senior Management"` to `"Management & Leadership"` (the aspect name in the 15-aspect mapping) |
| Annotator agreement (κ) | `data/gold/filled_dev_annotator_B.csv` | must be filled by a second person; if it's blank, comment out the two κ lines in `annotation_and_score()`, otherwise that step fails |

The reported results come from the run logged on 13 Dec 2026, with the 15-aspect mapping and τ = 0.30.

### Expected values (check your log)

| Check | Expected |
|---|---|
| Rows in full CSV / companies | 9,901,889 / 35,541 |
| Documents in MongoDB | 149,887 (rating shares within 0.11 pt of the full file) |
| Duplicate rows / conflicting groups | 1,139 / 15 |
| Company overlap, random split | 97.0% (grouped split: 0%) |
| Splits | train 14,286 · val 2,857 · test 2,857 |
| Macro-F1: LR / LightGBM / DistilRoBERTa | 0.867 / 0.856 / 0.904 |
| BERTopic topics / outlier share | 115 / 40.3% |
| Coherence C_v / topic diversity | 0.366 / 0.443 |
| Tuned τ / gold accuracy / gold macro-F1 | 0.30 / 0.49 / 0.41 |
| Polarity rule accuracy | 0.85 |
| Spearman ρ (SHAP vs OLS) | 0.91 |

Small differences are possible for LightGBM (multithreading) and DistilRoBERTa (GPU non-determinism); everything else uses `SEED = 42`.

---

## 📤 Outputs

| File | Content |
|---|---|
| MongoDB `transparent_reviews.reviews` | 149,887 documents with `company`, `reviewer`, `rating`, `opinions`, `text`, plus computed `audit`, `ml` and `topics[]` |
| `data/processed/train/val/test.parquet` | labelled set: `_id`, `cid`, `text`, `label` |
| `data/processed/segments.parquet` | fragments: `review_id`, `field`, `polarity`, `segment`, `best_aspect`, `score`, `aspect` |
| `data/processed/p_*_test.npy` | predicted P(positive) per test review (same order as `test.parquet`) |
| `results/model_comparison.csv` | macro-F1, 95% CI, ROC-AUC, accuracy, confusion matrix per model |
| `results/xai_vs_topics.csv` | per aspect × field: OLS star impact and mean SHAP |
| `results/plots/` | `three_star_hist.png`, `topic_barchart.png`, `shap_global_tokens.png`, `shap_review_*.html`, `ipa_matrix.png` |
| `logs/*.log` | every number printed by the pipeline |

---

## 🛠 Troubleshooting

| Problem | Fix |
|---|---|
| `ServerSelectionTimeoutError` | MongoDB isn't running: `docker start mongo-treviews` or start the MongoDB service |
| `FileNotFoundError: ...all_reviews.csv` | the Kaggle CSV must be saved as `data/raw/all_reviews.csv` |
| `FileNotFoundError: ...full_rating_dist.csv` during ingestion | copy `results/full_rating_dist.csv` to `data/processed/` |
| `FileNotFoundError: segments.parquet` / `seg_emb.npy` when stage 5 starts | run the segmentation command and Colab B first |
| `FileNotFoundError: topic_to_aspect_filled.csv` | stage 1 deleted `results/`: copy the file back |
| `pip install hdbscan` fails (Windows) | `conda install -c conda-forge hdbscan`, or install Microsoft C++ Build Tools |
| Colab: `unexpected keyword 'eval_strategy'` | older `transformers`: rename it to `evaluation_strategy` |
| Colab disconnects | outputs are written to Google Drive; rerun the notebook |
| Re-running ingestion | stage 2 **drops the `reviews` collection** and reloads it, so all audit flags, labels and topics are lost; rerun stages 3–8 afterwards |

---

## 📚 References

- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. arXiv:2203.05794
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT. EMNLP
- Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108
- Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS
- Kaufman, S., Rosset, S., & Perlich, C. (2012). Leakage in data mining. ACM TKDD
