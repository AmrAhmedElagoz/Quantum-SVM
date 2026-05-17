"""Quantum feature maps for the QSVM benchmark.

Each map has the signature  f(x, wires)  so it can be passed directly
into a QNode or wrapped with qml.adjoint.
"""

from typing import Sequence

import numpy as np
import pennylane as qml


# ---------------------------------------------------------------------------
# Basic feature map: H + Rx(x_i) + Ry(x_i) per qubit
# ---------------------------------------------------------------------------

def basic_feature_map(x: np.ndarray, wires: Sequence) -> None:
    """Superposition + independent Rx/Ry rotations driven by each feature."""
    for i, w in enumerate(wires):
        qml.Hadamard(wires=w)
        if i < len(x):
            qml.RX(float(x[i]), wires=w)
            qml.RY(float(x[i]), wires=w)


# ---------------------------------------------------------------------------
# ZZ feature map (Havlicek et al., Nature 2019)
# ---------------------------------------------------------------------------

def zz_feature_map(x: np.ndarray, wires: Sequence, reps: int = 2) -> None:
    """Entangled ZZ feature map with all-to-all ZZ interactions.

    Structure per repetition:
      1. H on every qubit
      2. Rz(2 x_i) single-qubit data encoding
      3. CNOT – Rz(2 (π-x_i)(π-x_j)) – CNOT for each pair (i,j)
    """
    n = len(wires)
    for _ in range(reps):
        # --- Hadamard layer ---
        for w in wires:
            qml.Hadamard(wires=w)

        # --- Single-qubit data encoding ---
        for i, w in enumerate(wires):
            if i < len(x):
                qml.RZ(2.0 * float(x[i]), wires=w)

        # --- Two-qubit ZZ interactions ---
        for i in range(n):
            for j in range(i + 1, n):
                if i < len(x) and j < len(x):
                    phi = 2.0 * (np.pi - float(x[i])) * (np.pi - float(x[j]))
                    qml.CNOT(wires=[wires[i], wires[j]])
                    qml.RZ(phi, wires=wires[j])
                    qml.CNOT(wires=[wires[i], wires[j]])


# ---------------------------------------------------------------------------
# Angle encoding
# ---------------------------------------------------------------------------

def angle_encoding_map(x: np.ndarray, wires: Sequence) -> None:
    """Simplest encoding: RY(x_i) on each qubit — one feature per qubit."""
    for i, w in enumerate(wires):
        if i < len(x):
            qml.RY(float(x[i]), wires=w)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

FEATURE_MAPS = {
    "basic": basic_feature_map,
    "zz": zz_feature_map,
    "angle": angle_encoding_map,
}
