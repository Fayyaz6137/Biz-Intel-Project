import matplotlib.pyplot as plt
import pandas as pd, numpy as np, joblib
from statsmodels.stats.contingency_tables import mcnemar
from src.p_4_Models_Training.evaluation_generic import evaluate
from p_1_Configs.p_0_config_logger import print_log, log_calls
from p_1_Configs.config_paths_and_params import PLOTS_DIR, DATA_PROCESSED_DIR, RESULTS_DIR


@log_calls()
def compared_models(te, res_lr, res_random, p_lr, res_lgbm):
    print_log('4.4 Comparing Models', 3)

    p_rob = np.load(DATA_PROCESSED_DIR / "p_roberta_test.npy")
    res_rob = evaluate(te.label, p_rob, "DistilRoBERTa")
    table = pd.DataFrame([res_lr, res_lgbm, res_rob, res_random]).set_index("model")

    print_log(table[["macro_f1", "ci95", "roc_auc", "accuracy"]].round(3), 1)

    table.to_csv(RESULTS_DIR / "model_comparison.csv")
    print_log(f"File Saved: {RESULTS_DIR / 'model_comparison.csv'}", 2)

    # McNemar to check if the two best models really different on the SAME test reviews
    y = te.label.values
    a, b = (p_rob >= .5) == y, (p_lr >= .5) == y
    tab = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]

    print_log(mcnemar(tab, exact=False, correction=True), 1)  # p < 0.05 - significantly different

    # 3-star reviews
    p_mixed = np.load(DATA_PROCESSED_DIR / "p_roberta_mixed.npy")

    plt.figure(figsize=(7, 3.5))

    plt.hist(
        p_mixed,
        bins=30,
        color="#142D4E",
        alpha=.85,
        label="3★ reviews"
    )

    plt.hist(
        p_rob,
        bins=30,
        color="#718EAF",
        alpha=.4,
        label="1-2★ / 4-5★ test reviews"
    )

    plt.xlabel("Predicted P(positive)")
    plt.ylabel("Reviews")
    plt.legend()
    plt.title("3-star reviews spread across the scale: mixed, not neutral")
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "three_star_hist.png", dpi=200)
    print_log(f"File Saved: {PLOTS_DIR / 'three_star_hist.png'}", 2)
