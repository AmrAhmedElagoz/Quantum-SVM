"""Quantum kernel computation using the overlap (fidelity) test.

Kernel value:  K(x, x') = |<0| U†(x') U(x) |0>|²
             = P(measure all-zeros after U†(x') U(x))
"""

from functools import partial
from typing import Callable, List

import numpy as np
import pennylane as qml
from quantum_svm.feature_maps import (
    basic_feature_map,
    zz_feature_map,
    angle_encoding_map,
)

def _make_kernel_circuit(
    feature_map_fn: Callable,
    n_qubits: int,
    device: str = "lightning.qubit",
) -> Callable:
    """Return a QNode that evaluates K(x1, x2) via the overlap test."""
    dev = qml.device(device, wires=n_qubits)
    wires = list(range(n_qubits))

    @qml.qnode(dev)
    def circuit(x1, x2):
        feature_map_fn(x1, wires=wires)
        qml.adjoint(feature_map_fn)(x2, wires=wires)
        return qml.probs(wires=wires)

    return circuit


def build_kernel(
    feature_map_fn: Callable,
    n_qubits: int,
    device: str = "lightning.qubit",
) -> Callable:
    """Return a scalar kernel function  k(x1, x2) -> float.

    The returned callable is compatible with sklearn's precomputed-kernel API
    and with ``qml.kernels.kernel_matrix``.
    """
    circuit = _make_kernel_circuit(feature_map_fn, n_qubits, device)

    def kernel(x1: np.ndarray, x2: np.ndarray) -> float:
        probs = circuit(x1, x2)
        return float(probs[0])  # probability of the all-zero bitstring

    return kernel


def compute_kernel_matrix(
    X1: np.ndarray,
    X2: np.ndarray,
    kernel_fn: Callable,
    verbose: bool = True,
    label: str = "",
) -> np.ndarray:
    """Compute the (n1 × n2) kernel matrix between X1 and X2.

    Uses the built-in ``qml.kernels.kernel_matrix`` which handles both
    the symmetric train×train and the rectangular test×train cases.
    """
    if verbose:
        sym = X1 is X2 or np.array_equal(X1, X2)
        n_evals = len(X1) * len(X2) if not sym else len(X1) * (len(X1) + 1) // 2
        tag = f"[{label}] " if label else ""
        print(f"  {tag}Computing kernel matrix "
              f"({len(X1)}×{len(X2)}, ~{n_evals} evaluations)…")

    K = qml.kernels.kernel_matrix(X1, X2, kernel_fn)
    return K


def build_all_kernels(
    n_qubits: int,
    device: str = "lightning.qubit",
    use_angle: bool = True,
) -> dict:
    """Return a dict of named kernel functions, one per feature map."""


    kernels = {
        "Basic (Rx/Ry)": build_kernel(basic_feature_map, n_qubits, device),
        "ZZ Entangled": build_kernel(
            partial(zz_feature_map, reps=2), n_qubits, device
        ),
    }
    if use_angle:
        kernels["Angle Encoding"] = build_kernel(
            angle_encoding_map, n_qubits, device
        )
    return kernels
