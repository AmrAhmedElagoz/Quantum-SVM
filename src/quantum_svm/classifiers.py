from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC


@dataclass
class Result:
    name: str
    model: Any
    y_pred: np.ndarray
    accuracy: float
    f1_macro: float
    report: str
    best_params: Dict
    cv_best_score: float
    kernel_train: Optional[np.ndarray] = None  # stored for visualisation


def run_quantum_svm(
    name: str,
    kernel_fn: Callable,
    X_train_q: np.ndarray,
    y_train_q: np.ndarray,
    X_test_q: np.ndarray,
    y_test: np.ndarray,
    C_values: List[float] = (0.1, 1.0, 10.0, 100.0),
    K_train_precomputed: Optional[np.ndarray] = None,
) -> Result:
    """Train a quantum-kernel SVM with GridSearchCV over C.

    If ``K_train_precomputed`` is given it is reused directly (avoids
    re-evaluating the expensive training kernel matrix a second time).
    """
    from quantum_svm.kernels import compute_kernel_matrix

    print(f"\n[{name}] Building kernel matrices…")
    if K_train_precomputed is not None:
        K_train = K_train_precomputed
        print(f"  (reusing precomputed {K_train.shape[0]}×{K_train.shape[1]} train matrix)")
    else:
        K_train = compute_kernel_matrix(
            X_train_q, X_train_q, kernel_fn, label="train"
        )
    K_test = compute_kernel_matrix(
        X_test_q, X_train_q, kernel_fn, label="test"
    )

    print(f"[{name}] Tuning C via 5-fold CV…")
    svc = SVC(kernel="precomputed")
    gs = GridSearchCV(
        svc,
        {"C": list(C_values)},
        cv=5,
        scoring="accuracy",
        refit=True,
        n_jobs=-1,
    )
    gs.fit(K_train, y_train_q)

    best = gs.best_estimator_
    y_pred = best.predict(K_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred,
                                   target_names=["Malignant", "Benign"])

    print(f"[{name}] Best C={gs.best_params_['C']:.3g}  "
          f"CV acc={gs.best_score_:.3f}  Test acc={acc:.3f}")

    return Result(
        name=name,
        model=best,
        y_pred=y_pred,
        accuracy=acc,
        f1_macro=f1,
        report=report,
        best_params=gs.best_params_,
        cv_best_score=gs.best_score_,
        kernel_train=K_train,
    )


_CLASSICAL_CONFIGS: Dict[str, Dict] = {
    "RBF": {
        "kernel": "rbf",
        "param_grid": {
            "C": [0.01, 0.1, 1, 10, 100],
            "gamma": ["scale", "auto", 0.01, 0.1],
        },
    },
    "Polynomial": {
        "kernel": "poly",
        "param_grid": {
            "C": [0.01, 0.1, 1, 10, 100],
            "degree": [2, 3, 4],
            "coef0": [0.0, 1.0],
        },
    },
    "Linear": {
        "kernel": "linear",
        "param_grid": {"C": [0.001, 0.01, 0.1, 1, 10, 100]},
    },
}


def run_classical_svm(
    kernel_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Result:
    """Train a classical-kernel SVM with GridSearchCV."""
    cfg = _CLASSICAL_CONFIGS[kernel_name]
    print(f"\n[Classical {kernel_name}] Tuning via 5-fold CV…")

    svc = SVC(kernel=cfg["kernel"], probability=False)
    gs = GridSearchCV(
        svc,
        cfg["param_grid"],
        cv=5,
        scoring="accuracy",
        refit=True,
        n_jobs=-1,
    )
    gs.fit(X_train, y_train)

    best = gs.best_estimator_
    y_pred = best.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred,
                                   target_names=["Malignant", "Benign"])

    print(f"[Classical {kernel_name}] Best {gs.best_params_}  "
          f"CV acc={gs.best_score_:.3f}  Test acc={acc:.3f}")

    return Result(
        name=f"Classical {kernel_name}",
        model=best,
        y_pred=y_pred,
        accuracy=acc,
        f1_macro=f1,
        report=report,
        best_params=gs.best_params_,
        cv_best_score=gs.best_score_,
    )


def run_all_classical(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> List[Result]:
    return [
        run_classical_svm(k, X_train, y_train, X_test, y_test)
        for k in _CLASSICAL_CONFIGS
    ]
