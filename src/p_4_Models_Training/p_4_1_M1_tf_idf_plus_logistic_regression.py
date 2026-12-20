import pandas as pd, numpy as np, joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from p_1_Configs.p_0_config_logger import print_log, log_calls
from p_1_Configs.config_paths_and_params import DATA_PROCESSED_DIR, SEED, MODELS_DIR
from src.p_4_Models_Training.evaluation_generic import evaluate


def make_lr(C):
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2), min_df=3, max_df=0.9,
                sublinear_tf=True, strip_accents="unicode"
            )),
            ("clf", LogisticRegression(C=C, max_iter=3000, random_state=SEED)),
        ]
    )


def quantify_company_overlap(best_C, res_lr, tr, te, va):
    allr = pd.concat([tr, va, te])
    r_tr, r_te = train_test_split(allr, test_size=len(te), stratify=allr.label, random_state=SEED)
    m = make_lr(best_C).fit(r_tr.text, r_tr.label)
    res_random = evaluate(r_te.label, m.predict_proba(r_te.text)[:, 1], "LogReg-random-split")

    print_log(
        f"grouped: {res_lr['macro_f1']}, "
        f"random: {res_random['macro_f1']}, "
        f"overlap: {r_te.cid.isin(set(r_tr.cid)).mean()}",
        1
    )

    return res_random


@log_calls()
def m1_tf_idf_plus_logistic_regression(tr, te, va):
    print_log('4.1 M1 - TF-IDF + Logistic Regression', 3)

    # I choose C on VALIDATION only
    scores = {}
    for C in [0.25, 0.5, 1, 2, 4, 8]:
        m = make_lr(C).fit(tr.text, tr.label)
        scores[C] = f1_score(va.label, m.predict(va.text), average="macro")
    best_C = max(scores, key=scores.get)
    print_log(f"val macro-F1 per C: {scores} -> best C =, {best_C}", 1)

    lr = make_lr(best_C).fit(tr.text, tr.label)
    p_lr = lr.predict_proba(te.text)[:, 1]
    res_lr = evaluate(te.label, p_lr, "LogReg")

    joblib.dump(lr, MODELS_DIR / "lr.joblib")
    print_log(f"Model File Saved: {MODELS_DIR / 'lr.joblib'}", 2)

    np.save(DATA_PROCESSED_DIR / "p_lr_test.npy", p_lr)
    print_log(f"File Saved: {DATA_PROCESSED_DIR / 'p_lr_test.npy'}", 2)

    # the most influential n-grams --- a first, global explanation
    vocab = lr.named_steps["tfidf"].get_feature_names_out()
    w = lr.named_steps["clf"].coef_[0]
    print_log(f"-> negative: {list(vocab[np.argsort(w)[:25]])}", 1)
    print_log(f"-> positive: {list(vocab[np.argsort(w)[-25:]])}", 1)

    res_random = quantify_company_overlap(best_C, res_lr, tr, te, va)

    return res_lr, p_lr, res_random
