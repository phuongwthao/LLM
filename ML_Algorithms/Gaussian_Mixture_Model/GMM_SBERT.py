import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, log_loss
)
import Utility.utils as utils


# --- Train & evaluate ---------------------------------------------------------
def train_eval_model(X_ai_train, X_hu_train, X_test_docs, y_test, n_components=2, seed=42):
    """
    Fit 2 GMM riêng cho AI/Human trên doc-embeddings, sau đó chấm TEST bằng log-likelihood.
    Trả về metrics (dict) để main.py ghi JSONL.
    """
    gmm_ai = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        reg_covar=1e-6,
        init_params="kmeans",
        max_iter=200,
        tol=1e-3,
        random_state=seed,
        verbose=0,
    ).fit(X_ai_train)

    gmm_hu = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        reg_covar=1e-6,
        init_params="kmeans",
        max_iter=200,
        tol=1e-3,
        random_state=seed,
        verbose=0,
    ).fit(X_hu_train)

    # log-likelihood cho từng doc
    ai_ll = gmm_ai.score_samples(X_test_docs)     # shape (n_test,)
    hu_ll = gmm_hu.score_samples(X_test_docs)     # shape (n_test,)

    # logits = [log p_AI, log p_Human], softmax -> p_AI
    logits = np.vstack([ai_ll, hu_ll]).T
    y_prob = np.apply_along_axis(utils.softmax, 1, logits)[:, 0]  # P(class=AI)
    y_pred = (y_prob >= 0.5).astype(int)

    # chuẩn hoá nhãn test về {0,1}; giả định AI=1, Human=0
    y_test_bin = np.where(y_test == True, 1, 0).astype(int)

    # Giữ cơ chế lưu/in của repo
    utils.save_results(y_test=y_test_bin, y_pred=y_pred, y_prob=y_prob, file_name="GMM_SBERT")
    utils.save_probas(y_test=y_test_bin, y_prob=y_prob, file_name="GMM_SBERT")
    utils.print_pretty_results(index_start=-1, file_name="GMM_SBERT")

    # Tính metrics để main.py ghi JSONL
    acc = accuracy_score(y_test_bin, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test_bin, y_pred, average="binary", zero_division=0
    )
    try:
        auc = roc_auc_score(y_test_bin, y_prob)
    except Exception:
        auc = None
    # log_loss đôi khi không ổn nếu xác suất 0/1 tuyệt đối; bọc try/except cho an toàn
    try:
        ll = log_loss(y_test_bin, np.vstack([1 - y_prob, y_prob]).T, labels=[0, 1])
    except Exception:
        ll = None

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auc": None if auc is None else float(auc),
        "log_loss": None if ll is None else float(ll),
        "threshold": 0.5,
        "n_components": int(n_components),
    }


def run_on_problems(code_data, seed):
    # 1) Split theo "problems" như repo đang làm
    X_train_com, X_test_com = utils._split_on_problems(
        X=code_data, seed=seed, test_size=0.2
    )

    # 2) Lấy code theo nhãn (KHÔNG ép cân bằng)
    ai_code    = X_train_com[X_train_com["label"] == 1]["code"].values
    human_code = X_train_com[X_train_com["label"] == 0]["code"].values
    test_texts = X_test_com["code"].values
    y_test = X_test_com["label"].values

    # 3) SBERT embeddings
    X_ai_train, _ = utils._sbert(ai_code)
    X_hu_train, _ = utils._sbert(human_code)
    X_test_docs, _ = utils._sbert(test_texts)

    # 4) Fit & eval -> return metrics
    metrics = train_eval_model(
        X_ai_train=X_ai_train,
        X_hu_train=X_hu_train,
        X_test_docs=X_test_docs,
        y_test=y_test,
        n_components=2,
        seed=seed,
    )
    return metrics


def run(dataset, seed):
    file_path = f"Datasets/{dataset}_Balanced"
    code_data = utils.load_data(file_path=file_path)
    metrics = run_on_problems(code_data=code_data, seed=seed)
    return metrics

