"""
Quantum SVM Benchmark — Breast Cancer Wisconsin
================================================

Trains quantum-kernel SVMs (Basic Rx/Ry, ZZ, Angle-encoding) and classical
SVMs (RBF, Polynomial, Linear), tunes hyperparameters, and produces:

  figures/
    circuit_basic__rx_ry_.png
    circuit_zz_entangled.png
    circuit_angle_encoding.png
    kernel_heatmaps.png
    report_<name>.png          (one per classifier)
    benchmark_comparison.png

Usage:
  python run.py [options]

Options (edit CONFIG below or override via environment variables):
  USE_PCA              = 1 / 0          (default 1)
  N_PCA_COMPONENTS     = int            (default 4)
  N_QUANTUM_TRAIN      = int            (default 80)
  USE_ANGLE_ENCODING   = 1 / 0          (default 1)
  DEVICE               = lightning.qubit / default.qubit
"""

import os
import sys
import time
from functools import partial

import numpy as np

# ---------------------------------------------------------------------------
# Configuration (edit here or override with environment variables)
# ---------------------------------------------------------------------------

CONFIG = {
    "use_pca": bool(int(os.environ.get("USE_PCA", 1))),
    "n_pca_components": int(os.environ.get("N_PCA_COMPONENTS", 4)),
    "n_quantum_train": int(os.environ.get("N_QUANTUM_TRAIN", 80)),
    "use_angle_encoding": bool(int(os.environ.get("USE_ANGLE_ENCODING", 1))),
    "device": os.environ.get("DEVICE", "lightning.qubit"),
    "random_state": 42,
    "test_size": 0.2,
    "out_dir": "figures",
    "kernel_heatmap_samples": 15,
    "quantum_C_values": [0.01, 0.1, 1.0, 10.0, 100.0],
}


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=" * 68)
    print("  Quantum SVM Benchmark — Breast Cancer Wisconsin")
    print("=" * 68)
    print(f"\nConfig: {CONFIG}\n")

    # --- 1. Data -----------------------------------------------------------
    from quantum_svm.data import DataConfig, load_and_preprocess

    print("[ 1 / 6 ]  Loading & preprocessing data…")
    data_cfg = DataConfig(
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
        use_pca=CONFIG["use_pca"],
        n_pca_components=CONFIG["n_pca_components"],
        n_quantum_train_samples=CONFIG["n_quantum_train"],
        scale_to_pi=True,
    )
    ds = load_and_preprocess(data_cfg)

    # --- 2. Feature maps ---------------------------------------------------
    from quantum_svm.feature_maps import (
        angle_encoding_map,
        basic_feature_map,
        zz_feature_map,
    )

    print("\n[ 2 / 6 ]  Visualising circuits…")
    feature_maps: dict = {
        "Basic (Rx/Ry)": basic_feature_map,
        "ZZ Entangled": partial(zz_feature_map, reps=2),
    }
    if CONFIG["use_angle_encoding"]:
        feature_maps["Angle Encoding"] = angle_encoding_map

    from quantum_svm.visualization import plot_all_circuits

    sample_x = ds.X_train_q[0]
    plot_all_circuits(feature_maps, ds.n_qubits, sample_x,
                      out_dir=CONFIG["out_dir"])

    # --- 3. Quantum kernel matrices ----------------------------------------
    from quantum_svm.kernels import build_all_kernels, compute_kernel_matrix

    print("\n[ 3 / 6 ]  Computing quantum kernel matrices…")
    kernel_fns = build_all_kernels(
        n_qubits=ds.n_qubits,
        device=CONFIG["device"],
        use_angle=CONFIG["use_angle_encoding"],
    )

    # Pre-compute train kernel matrices (needed for heatmaps + SVM fitting)
    kernel_train_matrices: dict = {}
    for name, kfn in kernel_fns.items():
        K = compute_kernel_matrix(
            ds.X_train_q, ds.X_train_q, kfn, label=name
        )
        kernel_train_matrices[name] = K

    from quantum_svm.visualization import plot_all_kernel_heatmaps

    print("\n  Plotting kernel heatmaps…")
    plot_all_kernel_heatmaps(
        kernel_train_matrices,
        n_show=CONFIG["kernel_heatmap_samples"],
        out_dir=CONFIG["out_dir"],
    )

    # --- 4. Quantum SVMs ---------------------------------------------------
    from quantum_svm.classifiers import run_quantum_svm

    print("\n[ 4 / 6 ]  Training quantum SVMs…")
    q_results = []
    for name, kfn in kernel_fns.items():
        res = run_quantum_svm(
            name=f"QSVM — {name}",
            kernel_fn=kfn,
            X_train_q=ds.X_train_q,
            y_train_q=ds.y_train_q,
            X_test_q=ds.X_test_q,
            y_test=ds.y_test,
            C_values=CONFIG["quantum_C_values"],
            K_train_precomputed=kernel_train_matrices[name],
        )
        q_results.append(res)

    # --- 5. Classical SVMs -------------------------------------------------
    from quantum_svm.classifiers import run_all_classical

    print("\n[ 5 / 6 ]  Training classical SVMs…")
    c_results = run_all_classical(
        ds.X_train, ds.y_train, ds.X_test, ds.y_test
    )

    # --- 6. Visualise results ----------------------------------------------
    from quantum_svm.visualization import (
        plot_classification_report_heatmap,
        plot_comparison,
        print_summary_table,
    )

    print("\n[ 6 / 6 ]  Generating result plots…")
    all_results = q_results + c_results

    for r in all_results:
        plot_classification_report_heatmap(r, out_dir=CONFIG["out_dir"])
        print(f"\n  --- {r.name} ---")
        print(r.report)

    plot_comparison(all_results, out_dir=CONFIG["out_dir"])
    print_summary_table(all_results)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s.  Figures saved to '{CONFIG['out_dir']}/'")


if __name__ == "__main__":
    main()
