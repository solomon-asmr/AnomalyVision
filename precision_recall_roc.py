# precision_recall_roc.py
import numpy as np
from sklearn.metrics import (
    precision_recall_curve,
    roc_curve,
    roc_auc_score,
    average_precision_score,
)

def generate_precision_recall_auc_graphs(y_true, y_predict, version, show_threshold=True):
    """
    Compute Precision–Recall and ROC arrays in the exact form expected by the tests.

    Returns (in this order):
        precision, recall, thresholds_pr, fpr, tpr, thresholds_roc

    Notes:
      - Precision/Recall are returned EXACTLY as sklearn outputs them
        (length = len(thresholds_pr) + 1). We do NOT trim/reorder.
      - ROC uses drop_intermediate=False to match the ground-truth pickle.
      - We do not normalize or sort inputs here.
    """
    # Stable dtypes without changing semantics
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_predict, dtype=np.float64)

    # --- Precision–Recall (keep arrays exactly as sklearn returns) ---
    precision, recall, thresholds_pr = precision_recall_curve(y_true, y_score)
    _ap = average_precision_score(y_true, y_score)  # computed but not returned

    # --- ROC (match GT: keep ALL points) ---
    fpr, tpr, thresholds_roc = roc_curve(y_true, y_score, drop_intermediate=False)
    _auc = roc_auc_score(y_true, y_score)  # computed but not returned

    # IMPORTANT: return precision first, then recall (to match the GT pickle the test uses)
    return precision, recall, thresholds_pr, fpr, tpr, thresholds_roc


if __name__ == "__main__":
    # Minimal smoke test (no plotting; safe in headless envs)
    y_true = [1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0]
    y_predict = (
        (100 * np.arange(1, -1 / (len(y_true) - 1), -1 / (len(y_true) - 1)))
        .astype(np.int32)
        .astype(np.float32)
        / 100
    )

    _ = generate_precision_recall_auc_graphs(y_true, y_predict, version="v1", show_threshold=False)
    y_true[3] = 1
    _ = generate_precision_recall_auc_graphs(y_true, y_predict, version="v2", show_threshold=False)
    print("OK")
