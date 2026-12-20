import lightgbm as lgb
from lightgbm import LGBMClassifier
import pandas as pd, numpy as np, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from p_1_Configs.p_0_config_logger import print_log, log_calls
from p_1_Configs.config_paths_and_params import DATA_PROCESSED_DIR, SEED, MODELS_DIR
from src.p_4_Models_Training.evaluation_generic import evaluate


@log_calls()
def m2_LightGBM_on_TF_IDF_4_2(tr, te, va):
    print_log('4.2 M2 - LightGBM on TF-IDF', 3)

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2), min_df=5, max_features=50_000,
        sublinear_tf=True, dtype=np.float32
    )
    Xtr = tfidf.fit_transform(tr.text)  # fit on TRAIN only - no preprocessing leakage
    Xva, Xte = tfidf.transform(va.text), tfidf.transform(te.text)

    lgbm = LGBMClassifier(
        n_estimators=3000,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=20,
        colsample_bytree=0.3,
        subsample=0.8, subsample_freq=1,
        reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1
    )
    lgbm.fit(
        Xtr, tr.label, eval_set=[(Xva, va.label)], eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)]
    )

    p_lgbm = lgbm.predict_proba(Xte)[:, 1]
    res_lgbm = evaluate(te.label, p_lgbm, "LightGBM")

    print_log(res_lgbm, 1)

    np.save(DATA_PROCESSED_DIR / "p_lgbm_test.npy", p_lgbm)

    print_log(f"File Saved: {DATA_PROCESSED_DIR / 'p_lgbm_test.npy'}", 2)

    return res_lgbm
