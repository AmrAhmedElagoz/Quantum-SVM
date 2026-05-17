"""Data loading and preprocessing for the Quantum SVM benchmark."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class DataConfig:
    test_size: float = 0.2
    random_state: int = 42
    use_pca: bool = True
    n_pca_components: int = 4
    n_quantum_train_samples: int = 80
    scale_to_pi: bool = True


@dataclass
class Dataset:
    """All splits needed for the quantum/classical benchmark."""
    # Classical SVMs get the full split (standardised, optionally PCA-reduced)
    X_train: np.ndarray = field(default_factory=lambda: np.array([]))
    X_test: np.ndarray = field(default_factory=lambda: np.array([]))
    y_train: np.ndarray = field(default_factory=lambda: np.array([]))
    y_test: np.ndarray = field(default_factory=lambda: np.array([]))
    # Quantum SVMs get a scaled subset of the training data
    X_train_q: np.ndarray = field(default_factory=lambda: np.array([]))
    X_test_q: np.ndarray = field(default_factory=lambda: np.array([]))
    y_train_q: np.ndarray = field(default_factory=lambda: np.array([]))
    feature_names: list = field(default_factory=list)
    n_qubits: int = 4
    pca_explained_variance: Optional[float] = None


def load_and_preprocess(config: DataConfig) -> Dataset:
    """Load Breast Cancer Wisconsin and return all needed data splits."""
    raw = load_breast_cancer()
    X, y = raw.data, raw.target
    feature_names = list(raw.feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size,
        random_state=config.random_state, stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    pca_explained = None
    if config.use_pca:
        pca = PCA(n_components=config.n_pca_components,
                  random_state=config.random_state)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)
        pca_explained = float(pca.explained_variance_ratio_.sum())
        feature_names = [f"PC{i + 1}" for i in range(config.n_pca_components)]
        print(f"  PCA ({config.n_pca_components} components): "
              f"{pca_explained:.1%} variance explained")

    n_qubits = X_train.shape[1]

    # Scale to [0, π] for quantum angle encoding
    q_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train_q_full = q_scaler.fit_transform(X_train)
    X_test_q = q_scaler.transform(X_test)

    # Subsample training set for quantum SVM to keep simulation tractable
    n_q = min(config.n_quantum_train_samples, len(X_train))
    rng = np.random.RandomState(config.random_state)
    idx = rng.choice(len(X_train), n_q, replace=False)
    X_train_q = X_train_q_full[idx]
    y_train_q = y_train[idx]

    print(f"  Dataset  — train: {len(X_train)}, test: {len(X_test)}, "
          f"features: {n_qubits}")
    print(f"  Quantum  — train subset: {len(X_train_q)}, "
          f"test: {len(X_test_q)}, qubits: {n_qubits}")

    return Dataset(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_q=X_train_q,
        X_test_q=X_test_q,
        y_train_q=y_train_q,
        feature_names=feature_names,
        n_qubits=n_qubits,
        pca_explained_variance=pca_explained,
    )
