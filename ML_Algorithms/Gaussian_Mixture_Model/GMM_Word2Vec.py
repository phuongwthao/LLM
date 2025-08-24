import os
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, log_loss
)
import Utility.utils as utils
from gensim.models import Word2Vec


# --- Helper: tokenizer -> doc embedding (mean pooling) ------------------------
def _doc_vector(tokens, w2v, vector_size):
    """Trả về 1 vector/doc bằng trung bình các token-vector có trong vocab.
       Nếu doc không có token hợp lệ -> vector 0."""
    vecs = []
    for t in tokens:
        if t in w2v.wv:
            vecs.append(w2v.wv[t])
    if not vecs:
        return np.zeros(vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0, dtype=np.float32)


def _build_doc_matrix(token_lists, w2v, vector_size, batch=4096):
    """Tạo ma trận (n_docs, vector_size) theo batch để tránh tốn RAM đột biến."""
    n = len(token_lists)
    X = np.zeros((n, vector_size), dtype=np.float32)
    i = 0
    while i < n:
        j = min(i + batch, n)
        for k in range(i, j):
            X[k] = _doc_vector(token_lists[k], w2v, vector_size)
        i = j
    return X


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
    utils.save_results(y_test=y_test_bin, y_pred=y_pred, y_prob=y_prob, file_name="GMM_Word2Vec")
    utils.save_probas(y_test=y_test_bin, y_prob=y_prob, file_name="GMM_Word2Vec")
    utils.print_pretty_results(index_start=-1, file_name="GMM_Word2Vec")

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

    # 3) Tokenize (dùng util sẵn có của repo)
    X_train_ai_tokens    = utils._tokenize(corpus=ai_code)
    X_train_human_tokens = utils._tokenize(corpus=human_code)

    X_test_tokens = utils._tokenize(corpus=X_test_com["code"].values)
    y_test = X_test_com["label"].values

    # 4) Train (hoặc có thể load) Word2Vec nhỏ gọn cho doc embedding
    vector_size = 200     # 200–300 là hợp lý cho Word2Vec doc-emb
    window = 5
    min_count = 2
    epochs = 5
    workers = os.cpu_count() or 4

    sentences = X_train_ai_tokens + X_train_human_tokens
    # Một số phiên bản gensim không có tham số seed; bọc try/except cho chắc
    try:
        w2v = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            epochs=epochs,
            seed=seed,
        )
    except TypeError:
        w2v = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            workers=workers,
            epochs=epochs,
        )

    # 5) Tạo doc-embeddings (n_docs, vector_size)
    X_ai_train_docs = _build_doc_matrix(X_train_ai_tokens,    w2v, vector_size)
    X_hu_train_docs = _build_doc_matrix(X_train_human_tokens, w2v, vector_size)
    X_test_docs     = _build_doc_matrix(X_test_tokens,        w2v, vector_size)

    # 6) Fit & eval -> return metrics
    metrics = train_eval_model(
        X_ai_train=X_ai_train_docs,
        X_hu_train=X_hu_train_docs,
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
