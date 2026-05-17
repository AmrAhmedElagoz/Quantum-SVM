# Quantum SVM — Breast Cancer Wisconsin Benchmark

A full implementation of Quantum Support Vector Machines (QSVMs) using
[PennyLane](https://pennylane.ai/), benchmarked against classical SVM kernels
on the Breast Cancer Wisconsin dataset. The project covers three quantum
feature maps, quantum kernel construction, hyperparameter tuning, and rich
visualisation of every stage of the pipeline.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Layout](#2-repository-layout)
3. [Installation](#3-installation)
4. [Running the Benchmark](#4-running-the-benchmark)
5. [Background: What Is a Quantum Feature Map?](#5-background-what-is-a-quantum-feature-map)
6. [How the Quantum Kernel Matrix Is Constructed](#6-how-the-quantum-kernel-matrix-is-constructed)
7. [Feature Map Designs — Intuition and Architecture](#7-feature-map-designs--intuition-and-architecture)
   - [7.1 Basic Feature Map (Rx / Ry)](#71-basic-feature-map-rx--ry)
   - [7.2 ZZ Entangled Feature Map](#72-zz-entangled-feature-map)
   - [7.3 Angle Encoding](#73-angle-encoding)
8. [Visualisation Findings](#8-visualisation-findings)
   - [8.1 Circuit Diagrams](#81-circuit-diagrams)
   - [8.2 Kernel Matrix Heatmaps](#82-kernel-matrix-heatmaps)
   - [8.3 Classification Reports](#83-classification-reports)
   - [8.4 Benchmark Comparison](#84-benchmark-comparison)
9. [Discussion](#9-discussion)
10. [Configuration Reference](#10-configuration-reference)
11. [Module Reference](#11-module-reference)
12. [References](#12-references)

---

## 1. Project Overview

Support Vector Machines rely on **kernel functions** to implicitly map data
into a (potentially infinite-dimensional) feature space and find a maximum-
margin separating hyperplane there. The kernel trick means we never need to
compute the high-dimensional representation explicitly — only the pairwise
inner products between data points.

Quantum computers offer an alternative path: encode classical data into quantum
states using a **quantum feature map** circuit and compute kernel values as the
**fidelity** (overlap) between those quantum states. The expressiveness of
quantum states living in an exponentially large Hilbert space is the central
motivation — in principle, a quantum kernel can capture correlations that
classical kernels cannot represent with polynomial overhead.

This project implements that idea end-to-end:

| Stage | What happens |
|---|---|
| Data loading | Breast Cancer Wisconsin (569 samples, 30 features) |
| Preprocessing | StandardScaler → optional PCA → MinMaxScaler to [0, π] |
| Quantum feature maps | Basic Rx/Ry, ZZ Entangled, Angle Encoding |
| Kernel computation | Fidelity overlap circuit on `lightning.qubit` |
| Hyperparameter tuning | GridSearchCV over C for quantum; C + γ / degree for classical |
| Comparison | Classical SVM with RBF, Polynomial, and Linear kernels |
| Visualisation | Circuit diagrams, kernel heatmaps, classification report heatmaps, benchmark bar chart |

---

## 2. Repository Layout

```
Quantum-SVM/
│
├── run.py                      ← Main entry point — runs the full pipeline
├── pyproject.toml              ← Build metadata and dependency declarations
├── setup.py                    ← Minimal setuptools shim (PEP 517)
│
├── src/
│   └── quantum_svm/
│       ├── __init__.py
│       ├── data.py             ← Dataset loading, PCA, scaling, train/test split
│       ├── feature_maps.py     ← Three quantum feature maps (PennyLane ops)
│       ├── kernels.py          ← Overlap kernel circuits + kernel matrix helpers
│       ├── classifiers.py      ← run_quantum_svm(), run_classical_svm()
│       └── visualization.py   ← All plots (circuits, heatmaps, bar chart)
│
└── figures/                    ← PNG outputs written by run.py
    ├── circuit_basic_(rx_ry).png
    ├── circuit_zz_entangled.png
    ├── circuit_angle_encoding.png
    ├── kernel_heatmaps.png
    ├── report_qsvm_—_basic_(rx_ry).png
    ├── report_qsvm_—_zz_entangled.png
    ├── report_qsvm_—_angle_encoding.png
    ├── report_classical_rbf.png
    ├── report_classical_polynomial.png
    ├── report_classical_linear.png
    └── benchmark_comparison.png
```

**Data flow through the modules**

```
data.py  ──►  feature_maps.py
                    │
                    ▼
              kernels.py  (overlap circuit per pair)
                    │
                    ▼
            classifiers.py  (GridSearchCV + SVC)
                    │
                    ▼
          visualization.py  (all figures)
```

---

## 3. Installation

The project uses a virtual environment at `.venv/` and is declared as an
editable package so all source under `src/` is importable without path
manipulation.

```bash
# Create the virtual environment (Python 3.10+)
python3 -m venv .venv

# Activate
source .venv/bin/activate

# Install the project and all dependencies (declared in pyproject.toml)
pip install -e ".[dev]"
```

Core runtime dependencies installed automatically:

| Package | Purpose |
|---|---|
| `pennylane >= 0.40` | Quantum circuits, kernels, drawing |
| `pennylane-lightning >= 0.40` | Fast C++ simulation backend |
| `scikit-learn >= 1.4` | SVM, GridSearchCV, PCA, metrics |
| `numpy >= 1.26` | Numerics |
| `matplotlib >= 3.8` | All plotting |
| `seaborn >= 0.13` | Kernel heatmaps |
| `scipy >= 1.12` | Linear algebra utilities |
| `pandas >= 2.2` | Data handling |

---

## 4. Running the Benchmark

```bash
python run.py
```

Configuration is controlled by environment variables or by editing the
`CONFIG` dictionary at the top of `run.py` — see [Section 10](#10-configuration-reference).

```bash
# Example: 8 qubits, 120 quantum training samples, no angle encoding
N_PCA_COMPONENTS=8 N_QUANTUM_TRAIN=120 USE_ANGLE_ENCODING=0 python run.py

# Use the slower but dependency-free default simulator
DEVICE=default.qubit python run.py
```

The six-stage pipeline prints live progress and writes all figures to
`figures/`. On the default settings (4 PCA components, 80 quantum training
samples, `lightning.qubit`) the full run completes in roughly **70 seconds**
on a modern CPU.

---

## 5. Background: What Is a Quantum Feature Map?

### The classical picture

A classical kernel SVM computes the decision boundary in a high-dimensional
**feature space** implicitly defined by a kernel function
`K(x, x') = ⟨φ(x), φ(x')⟩`. The mapping `φ : ℝᵈ → H` can be to an
infinite-dimensional Hilbert space (e.g. the RBF kernel), but we never
materialise it — we only ever evaluate the inner product.

### Lifting to quantum Hilbert space

A **quantum feature map** is a parameterised quantum circuit
`U(x) : ℝᵈ → SU(2ⁿ)` that takes a classical data vector `x` and prepares a
quantum state:

```
|φ(x)⟩ = U(x) |0⟩^⊗n
```

The "feature space" is the Hilbert space of `n`-qubit quantum states, which
has dimension `2ⁿ`. With just 30 qubits that space has more than a billion
dimensions — far beyond what can be stored classically.

### Why feature maps matter for SVMs

The **quantum kernel** is defined as the squared overlap (fidelity) between
two quantum feature states:

```
K(x, x') = |⟨φ(x')|φ(x)⟩|²  =  |⟨0| U†(x') U(x) |0⟩|²
```

This is a valid positive semi-definite kernel, so every theorem that applies
to classical SVM kernels applies here too. The kernel value ranges from 0
(perfectly orthogonal states — maximally different data) to 1 (identical
states — identical data).

The choice of `U(x)` — the **feature map** — is the central design decision:
it determines what structure in the data the kernel can "see" and what geometry
it induces on the input space. Unlike classical kernel engineering, quantum
feature maps can potentially encode correlations across exponentially many
basis states simultaneously, which is the theoretical advantage motivating
quantum machine learning research.

---

## 6. How the Quantum Kernel Matrix Is Constructed

### The overlap (fidelity) circuit

Computing `K(x, x') = |⟨0| U†(x') U(x) |0⟩|²` can be done with a single
circuit using the **adjoint trick**:

```
 |0⟩ ──[ U(x) ]──[ U†(x') ]──[ measure ]
```

1. Start in the computational zero state `|0⟩^⊗n`.
2. Apply the feature map circuit `U(x)` — this prepares `|φ(x)⟩`.
3. Apply the **inverse** (adjoint/dagger) of the feature map circuit for `x'`
   — this "uncomputes" the encoding of `x'`, so the full unitary is
   `U†(x') U(x)`.
4. Measure the probability of observing the all-zeros bitstring `|00…0⟩`.

The probability of measuring `|00…0⟩` equals exactly
`|⟨0| U†(x') U(x) |0⟩|²`, which is the kernel value.

In PennyLane this is implemented in `kernels.py` using `qml.adjoint`:

```python
@qml.qnode(dev)
def kernel_circuit(x1, x2):
    feature_map_fn(x1, wires=wires)                    # U(x1)
    qml.adjoint(feature_map_fn)(x2, wires=wires)       # U†(x2)
    return qml.probs(wires=wires)

def kernel(x1, x2):
    return float(kernel_circuit(x1, x2)[0])            # P(|00…0⟩)
```

`qml.adjoint` automatically reverses the gate sequence and conjugates all
rotation angles, so no manual inversion is needed.

### Building the full matrix

The kernel matrix `K ∈ ℝ^{n×n}` for a training set of `n` points has entry
`K[i, j] = K(xᵢ, xⱼ)`. By positive semi-definiteness and symmetry
`K[i,j] = K[j,i]`, so a symmetric matrix requires `n(n+1)/2` circuit
evaluations. For `n = 80` training samples that is **3 240 circuit runs** per
feature map.

For the test-time prediction matrix `K_test ∈ ℝ^{m×n}` (m test points
against n training points) we need `m × n = 114 × 80 = 9 120` circuit runs.

`kernels.py` delegates directly to `qml.kernels.kernel_matrix`, which handles
both cases:

```python
K_train = qml.kernels.kernel_matrix(X_train_q, X_train_q, kernel_fn)
K_test  = qml.kernels.kernel_matrix(X_test_q,  X_train_q, kernel_fn)
```

### Using the kernel matrix with sklearn

Once precomputed, the matrices are passed to `sklearn.svm.SVC` with
`kernel='precomputed'`:

```python
svc = SVC(kernel="precomputed")
svc.fit(K_train, y_train)
y_pred = svc.predict(K_test)
```

Hyperparameter tuning over `C` via `GridSearchCV` works correctly even with a
precomputed kernel because sklearn automatically slices the kernel matrix into
the correct train / validation sub-blocks for each fold.

### Data preprocessing pipeline

Before any kernel computation the raw 30-feature data goes through:

```
Raw features (30D)
    │
    ▼  StandardScaler         — zero mean, unit variance
    │
    ▼  PCA (n_components=4)   — captures 79.6% of variance
    │                           reduces qubit count from 30 → 4
    ▼  MinMaxScaler → [0, π]  — rotation angles live in this range
    │
    ▼  Quantum feature map
```

PCA is critical for practicality: 30 qubits would require a 2³⁰ (~1 billion)
dimensional state vector simulation. Four qubits remain tractable on a
classical simulator while still capturing nearly 80% of the dataset variance.

---

## 7. Feature Map Designs — Intuition and Architecture

### 7.1 Basic Feature Map (Rx / Ry)

#### Circuit structure

```
q₀: ──H──RX(x₀)──RY(x₀)──
q₁: ──H──RX(x₁)──RY(x₁)──
q₂: ──H──RX(x₂)──RY(x₂)──
q₃: ──H──RX(x₃)──RY(x₃)──
```

Each qubit is treated **independently**. The three-gate sequence per qubit is:

**Hadamard (H):** Places the qubit in the equal superposition
`|+⟩ = (|0⟩ + |1⟩) / √2`. This is the quantum superposition step — without
it the qubit starts in a definite classical state and Rx/Ry have less
expressive power since they would only sweep one pole of the Bloch sphere.

**RX(xᵢ):** Rotates the Bloch-sphere vector by angle `xᵢ` around the X-axis:

```
RX(θ) = exp(-i θ/2 · X) = [ cos(θ/2)   -i·sin(θ/2) ]
                            [ -i·sin(θ/2)  cos(θ/2)  ]
```

This encodes the magnitude of the feature into a rotation about the X-axis of
the Bloch sphere.

**RY(xᵢ):** Rotates by the same angle around the Y-axis:

```
RY(θ) = exp(-i θ/2 · Y) = [ cos(θ/2)  -sin(θ/2) ]
                            [ sin(θ/2)   cos(θ/2) ]
```

Together, `RX` then `RY` move the Bloch vector along two orthogonal great
circles. The composition `RY(θ)·RX(θ)` traces a nonlinear curve on the Bloch
sphere as `θ` varies — the quantum state is a genuinely nonlinear function of
the input, even though both rotations use the same angle.

#### What kind of entanglement?

**None.** This is a **product state** feature map — each qubit is encoded
independently and the full n-qubit state is a tensor product:

```
|φ(x)⟩ = |φ₀(x₀)⟩ ⊗ |φ₁(x₁)⟩ ⊗ |φ₂(x₂)⟩ ⊗ |φ₃(x₃)⟩
```

The quantum kernel it induces factorises as a product of single-qubit overlaps:

```
K_basic(x, x') = ∏ᵢ |⟨φᵢ(xᵢ')|φᵢ(xᵢ)⟩|²
```

This means the kernel cannot detect any correlation or interaction between
different features — it scores similarity along each PCA axis independently
and multiplies the results.

#### Design intuition

The strength of this map is **smoothness and stability**. Because the Bloch
sphere rotation by angle θ is a continuous, injective function in [0, π],
nearby input values produce nearby quantum states. The kernel is therefore
smooth: `K(x, x')` decays gracefully as `x` and `x'` diverge. Smooth kernels
are well-suited to tasks where the decision boundary is not highly irregular —
exactly the case for the roughly linearly-separable Breast Cancer dataset after
PCA.

The double rotation (RX then RY) is a deliberate choice to increase
**expressibility** relative to a single rotation, without the added complexity
of entanglement. Two rotations on two non-commuting axes move the Bloch vector
to a more expressive locus than a single axis allows, creating richer pairwise
similarity structure in the kernel.

---

### 7.2 ZZ Entangled Feature Map

This implements the quantum feature map from:

> Havlicek et al., *Supervised learning with quantum-enhanced feature spaces*,
> **Nature 567**, 209–212 (2019).

#### Circuit structure (one repetition, 4 qubits)

```
         ┌─────────────────────────────────────────────────────┐
         │  Repeat reps=2 times                                │
         │                                                     │
q₀: ──H──┤─RZ(2x₀)──●─────────────────●──●─────────●──●──────┤──
q₁: ──H──┤─RZ(2x₁)──⊕─RZ(2(π-x₀)(π-x₁))─⊕──●─────────────●──┤──
q₂: ──H──┤─RZ(2x₂)───────────────────────⊕─RZ(2(π-x₁)(π-x₂))─⊕──┤──
q₃: ──H──┤─RZ(2x₃)──────────────────────────────────────────────────┤──
         └─────────────────────────────────────────────────────┘
```

(All-to-all: every pair (i,j) gets a ZZ block, including (0,3), (1,3), (2,3).)

#### Gate-by-gate breakdown

**Step 1 — Hadamard layer:** All qubits start in `|+⟩^⊗n`, creating uniform
superposition over all `2ⁿ` basis states. This is identical to the Basic map —
the exponentially large Hilbert space is "opened up" before data is encoded.

**Step 2 — Single-qubit phase encoding `RZ(2xᵢ)`:**

```
RZ(θ) = exp(-i θ/2 · Z) = diag(e^{-iθ/2}, e^{iθ/2})
```

After Hadamard, each qubit is in `|+⟩`. Applying `RZ(2xᵢ)` gives:

```
|φᵢ⟩ = (e^{-ixᵢ}|0⟩ + e^{+ixᵢ}|1⟩) / √2
```

The relative phase `2xᵢ` encodes the feature into the **phase** of the quantum
state rather than the amplitude. Phase encoding is a natural choice for kernel
methods because phase differences appear directly in the inner-product
(overlap) computation.

**Step 3 — Two-qubit ZZ interactions:**

The entangling block for each qubit pair `(i, j)` is:

```
CNOT(i→j) · RZ(φᵢⱼ) · CNOT(i→j)     where  φᵢⱼ = 2(π - xᵢ)(π - xⱼ)
```

The `CNOT–RZ–CNOT` sequence implements the two-qubit entangling gate:

```
ZZ(φ) = exp(-i φ/2 · Z⊗Z)
```

To see why: a CNOT gate conjugates the target Pauli Z as
`CNOT · Z_target · CNOT = Z_control ⊗ Z_target`. So surrounding an
`RZ(φ)` on the target with two CNOTs maps it to an `exp(-iφ/2 · ZZ)`
rotation — a genuine two-qubit entangling gate implemented purely from
single-qubit RZ and two-qubit CNOT primitives.

#### What kind of entanglement?

The ZZ gate creates **pairwise Ising-type entanglement** between all qubit
pairs simultaneously (all-to-all connectivity for `reps` layers). The
entanglement has several specific properties:

**ZZ Ising-type (phase entanglement):** Only the `Z⊗Z` component of the
two-qubit Hamiltonian is engaged. This creates **phase entanglement** — the
relative phases between computational basis states `|00⟩, |01⟩, |10⟩, |11⟩`
are modified, but the amplitudes remain equal. Unlike a Bell state (which
changes amplitude magnitudes), ZZ entanglement lives entirely in the phase
degree of freedom. The two-qubit state after a ZZ gate on two `|+⟩` qubits is:

```
ZZ(φ)|++⟩ = ½(e^{-iφ/2}|00⟩ + e^{+iφ/2}|01⟩ + e^{+iφ/2}|10⟩ + e^{-iφ/2}|11⟩)
```

This state is entangled whenever `φ ≠ 0, π`: the measurement outcomes on the
two qubits are correlated — knowing one tells you something about the other
through the phase structure.

**Data-dependent entanglement:** The rotation angle
`φᵢⱼ = 2(π - xᵢ)(π - xⱼ)` is a nonlinear function of *two* features
simultaneously. This encodes **cross-feature interactions** — the kernel can
detect correlations between feature `i` and feature `j` that a product-state
kernel cannot represent. When `xᵢ ≈ π` and `xⱼ ≈ π` the angle is near zero
(weak coupling); when both features are small the coupling is strongest,
placing a "hotspot" of high entanglement in the low-feature-value region of
the input space.

**All-to-all topology:** Every pair `(i, j)` is coupled, giving
`C(n, 2) = 6` ZZ interactions for 4 qubits per repetition. This is more
connected than nearest-neighbour architectures (which only couple adjacent
qubits) — it means every feature pair directly influences the entanglement
structure regardless of their ordering.

**Multi-layer depth:** Because the entire structure repeats `reps=2` times,
the entanglement is not just pairwise but propagates through the circuit depth.
After the second Hadamard layer and second round of ZZ interactions, higher-
order correlations among all four qubits are introduced — the effective
interaction kernel goes beyond degree-2 cross terms.

#### Why the quadratic interaction term `(π - xᵢ)(π - xⱼ)`?

After scaling data to [0, π], both `(π - xᵢ)` and `(π - xⱼ)` live in
[0, π]. Their product creates a **degree-2 interaction kernel** in the phase
exponent. Combining phase encoding of individual features (Step 2) with
degree-2 cross terms (Step 3) means the quantum kernel implicitly computes a
kernel involving both linear and quadratic interactions among features —
analogous to a second-order polynomial kernel, but encoded in quantum phase
space rather than the explicit feature vector.

#### Design intuition

The ZZ feature map was designed with two goals: (1) map data into a quantum
Hilbert space that is **hard to simulate classically** while (2) remaining a
valid positive-definite kernel. The combination of superposition (Hadamard),
individual phase encoding (RZ), and pairwise entanglement (ZZ) creates a
feature map whose kernel would require exponential classical resources to
evaluate exactly in general.

The cross-feature interaction terms captured by ZZ entanglement are meant to
expose structure in the data that is invisible to product-state (non-entangled)
kernels. Whether this advantage materialises depends heavily on the specific
dataset — and the benchmark results reveal a cautionary tale about
**expressibility vs. discriminability** (discussed in Section 9).

---

### 7.3 Angle Encoding

#### Circuit structure

```
q₀: ──RY(x₀)──
q₁: ──RY(x₁)──
q₂: ──RY(x₂)──
q₃: ──RY(x₃)──
```

#### Design intuition

Angle encoding is the most direct classical-to-quantum data loading strategy.
Each feature `xᵢ ∈ [0, π]` is mapped to the polar angle of qubit `i`'s
Bloch vector:

```
|φᵢ(xᵢ)⟩ = cos(xᵢ/2)|0⟩ + sin(xᵢ/2)|1⟩
```

There is **no Hadamard** and **no entanglement**. The qubit starts at the
north pole `|0⟩` and the RY rotation sweeps it along a great circle in the
X-Z plane of the Bloch sphere.

The resulting kernel factorises into cosine-squared terms:

```
K_angle(x, x') = ∏ᵢ |⟨φᵢ(xᵢ')|φᵢ(xᵢ)⟩|²  =  ∏ᵢ cos²((xᵢ - xᵢ')/2)
```

This is a product of cosine-squared similarity terms — closely related to a
normalised cosine similarity kernel applied feature-by-feature. It is smooth
and monotonically decreasing with angular distance between corresponding
features.

**Why include it?** Angle encoding represents the simplest possible quantum
encoding baseline. It requires only one gate per qubit, has circuit depth 1,
and introduces no superposition or entanglement beyond what is implicit in the
Bloch-sphere rotation. Its performance sets the minimum bar for "what quantum
can do with minimal circuit complexity" — comparing it against the more
elaborate Basic and ZZ maps reveals whether the additional circuit complexity
of those maps is actually earning its cost.

---

## 8. Visualisation Findings

### 8.1 Circuit Diagrams

#### Basic (Rx/Ry) — `figures/circuit_basic_(rx_ry).png`

![Basic Circuit](figures/circuit_basic_(rx_ry).png)

The circuit shows four independent and **identical in structure** rows. Each
qubit receives the same three-gate sequence (H, RX, RY) with angles driven by
its corresponding PCA component. The angles shown in the diagram (1.23, 1.66,
0.80, 2.57 radians) are the scaled values of the first training sample's four
PCA features — all within [0, π] as expected after MinMaxScaling.

The complete **absence of vertical connections** between qubit lines makes the
product-state nature of this circuit visually explicit. The four qubits are
never coupled; the state prepared is always a tensor product, and the circuit
could in principle be run on four separate single-qubit devices simultaneously.

#### ZZ Entangled — `figures/circuit_zz_entangled.png`

![ZZ Circuit](figures/circuit_zz_entangled.png)

This is by far the most complex circuit in the project. The diagram immediately
makes apparent several structural features:

**Two repetitions** of the full Hadamard + RZ + ZZ-interaction block are
visible, explaining the horizontal width — the circuit is roughly twice as
wide as a single-repetition version.

**CNOT connections** (vertical lines with a filled dot at the control qubit)
between every pair of qubit lines implement the `CNOT–RZ–CNOT` ZZ interaction
sequences. With 4 qubits there are `C(4,2) = 6` such pairs per repetition,
yielding 12 two-qubit entangling gates in total across both reps.

**RZ angles on the ZZ interactions** (visible as the larger values: 5.66, 8.97,
6.92, 2.17, 1.68, 2.66 in the first rep) are all substantially larger than
the single-qubit encoding angles (2.46, 3.33, 1.60, 5.15). This is because
`φᵢⱼ = 2(π - xᵢ)(π - xⱼ)` can reach up to `2π² ≈ 19.7`. These large angles
cause **rapid oscillation** of the quantum phase as inputs vary, which directly
drives the near-orthogonal kernel values observed in the heatmap.

The circuit depth and two-qubit gate count here are far beyond what the Basic
or Angle Encoding maps require — illustrating the computational cost of
introducing entanglement.

#### Angle Encoding — `figures/circuit_angle_encoding.png`

![Angle Circuit](figures/circuit_angle_encoding.png)

The starkest contrast to the ZZ circuit: a single `RY` gate per qubit, circuit
depth 1, no connections between qubits. The angles (1.23, 1.66, 0.80, 2.57)
match the Basic map's values — both use the same scaled PCA features. The
absence of a Hadamard layer means each qubit starts at the north pole `|0⟩`
rather than the equator `|+⟩`; the `RY` sweeps it by the feature angle toward
the south pole `|1⟩`.

---

### 8.2 Kernel Matrix Heatmaps

`figures/kernel_heatmaps.png` shows the first 15 × 15 submatrix of each
quantum training kernel matrix side by side. The diagonal is always
identically 1.0 (bright yellow) because `K(x, x) = |⟨φ(x)|φ(x)⟩|² = 1` —
a state always has perfect overlap with itself.

![Kernel Heatmaps](figures/kernel_heatmaps.png)

#### Basic (Rx/Ry) — smooth and discriminative

The Basic kernel matrix shows **moderate off-diagonal values** spanning roughly
0.3 – 0.9. The colour pattern varies visibly across the 15 × 15 grid — some
sample pairs have high similarity (bright green/yellow) while others are clearly
dissimilar (teal/dark blue). This variety means the kernel is actually
**discriminating** between samples: the SVM can identify a high-contrast
decision boundary in this kernel space.

The smoothness is a direct consequence of the product-state design. The kernel
factorises as a product of single-qubit overlaps, each of which varies
continuously with the input. No single feature drives large oscillations, so
the kernel surface is smooth and well-conditioned.

There is also visible **block structure** — clusters of samples with mutually
high similarity appear as brighter rectangular regions. These correspond to
groups of training points that occupy similar regions of PCA space, suggesting
the kernel is successfully organising the data by class proximity.

#### ZZ Entangled — near-diagonal, concentration of measure

The ZZ kernel matrix is dramatically different: **almost entirely dark purple
(≈ 0) off-diagonal**, with a sharp bright yellow diagonal. The vast majority
of sample pairs are nearly orthogonal in the quantum feature space defined by
this map.

This behaviour is the direct, predictable consequence of the **large ZZ
interaction angles** and the **double repetition**. After two rounds of all-
to-all ZZ entanglement, any two distinct data points `x ≠ x'` are mapped to
quantum states that live in nearly orthogonal subspaces of the 16-dimensional
(2⁴) Hilbert space. This is a manifestation of **concentration of measure**:
with enough entangling layers, a quantum feature map spreads data so uniformly
across the Hilbert sphere that all pairwise overlaps collapse toward zero.

A near-identity kernel matrix has a crucial implication for the SVM. The SVM
objective is to maximise the margin between classes in the kernel-induced
feature space. When all pairwise kernel values are near zero except the
diagonal, the kernel-induced space has no "geometry" shared between training
points — each point is isolated. The SVM must place support vectors around
almost every training point to construct a decision boundary, effectively
memorising the training set. This near-memorisation generalises poorly to
unseen test samples, directly explaining the 71% test accuracy.

Notably, a few **off-diagonal non-zero entries** are visible in the heatmap
(e.g. the cluster around sample indices 3–6). These correspond to samples that
happen to be very close in PCA space — so close that even the highly expressive
ZZ map cannot push them apart completely. These are the only training pairs the
SVM can use for meaningful similarity comparison.

#### Angle Encoding — similar structure to Basic, slightly coarser contrast

The Angle Encoding heatmap closely resembles the Basic map in overall contrast
and off-diagonal variance. This is expected: both are product-state kernels
with no entanglement, and the difference is only in whether a Hadamard
pre-rotation is applied. The angle encoding kernel shows slightly less fine-
grained variation — more entries in the mid-range greens — because without the
Hadamard the RY rotation only sweeps the Bloch vector from pole to pole along
one great circle, while H + RX + RY explores a richer locus on the sphere.

Both product-state kernels give the same final accuracy (92.98%), suggesting
that on this dataset the added Hadamard in the Basic map does not confer a
significant advantage, and the cosine-based angle kernel is equally effective
at capturing the relevant structure.

---

### 8.3 Classification Reports

#### QSVM — Basic (Rx/Ry) — `figures/report_qsvm_—_basic_(rx_ry).png`

![QSVM Basic Report](figures/report_qsvm_—_basic_(rx_ry).png)

The heatmap is uniformly deep green across both classes. Precision for both
Malignant and Benign is 0.93, while recall is slightly asymmetric: 0.88 for
Malignant vs 0.96 for Benign. This asymmetry reflects the **class imbalance**
in the test set — 42 Malignant vs 72 Benign samples. With only 80 training
samples, the SVM sees proportionally fewer malignant examples, so its
decision boundary is slightly biased toward the majority class (Benign),
leading to slightly lower malignant recall. The macro F1 of 0.92 confirms
solid and balanced generalisation.

#### QSVM — ZZ Entangled — `figures/report_qsvm_—_zz_entangled.png`

![QSVM ZZ Report](figures/report_qsvm_—_zz_entangled.png)

A striking contrast: the heatmap shows a clear **performance tier** between
Benign (F1 = 0.78, green) and Malignant (F1 = 0.59, yellow-green). The
Malignant recall drops to 0.57 — the model misses 43% of actual malignant
cases.

This pattern is consistent with both the kernel matrix finding and the
class imbalance. Because the ZZ kernel is near-diagonal, the SVM must
distribute support vectors across almost the entire training set. For the
minority class (Malignant), there are simply fewer memorised points to "own"
regions of the feature space, and test samples that don't land near a
memorised malignant training point are misclassified as Benign. The result
is a classifier that is safe to predict Benign (the majority) but unreliable
for Malignant — precisely the wrong failure mode for a medical screening task.

The macro F1 of 0.68 and accuracy of 0.71 confirm that the ZZ feature map,
at this circuit depth and qubit count, overfits to the structure of quantum
Hilbert space rather than the clinically relevant structure of the data.

#### Classical Linear SVM — `figures/report_classical_linear.png`

![Classical Linear Report](figures/report_classical_linear.png)

The benchmark ceiling: uniformly deep green with precision 0.95–0.97 and
recall 0.95–0.97 across both classes. Notably the Malignant recall is 0.95 —
nearly matching Benign — despite the class imbalance. The linear SVM on
PCA-reduced data finds a well-generalised hyperplane in just 4 dimensions.

This underscores a key point: the Breast Cancer Wisconsin dataset is **nearly
linearly separable** after PCA reduction. Classical linear methods are
exceptionally well-matched to this geometry; nonlinear kernels (quantum or
classical) introduce complexity that is simply not needed here.

---

### 8.4 Benchmark Comparison

`figures/benchmark_comparison.png` summarises all six classifiers.

![Benchmark](figures/benchmark_comparison.png)

| Classifier | Accuracy | Macro F1 | Best params |
|---|---|---|---|
| QSVM — Basic (Rx/Ry) | 92.98% | 92.38% | C = 1.0 |
| QSVM — ZZ Entangled | 71.05% | 68.41% | C = 10.0 |
| QSVM — Angle Encoding | 92.98% | 92.38% | C = 1.0 |
| Classical RBF | 94.74% | 94.35% | C = 100, γ = 0.01 |
| Classical Polynomial | **96.49%** | **96.19%** | C = 10, degree = 2 |
| Classical Linear | **96.49%** | **96.23%** | C = 10 |

Several observations:

**The quantum–classical gap is modest for good quantum kernels.** The best
quantum kernels (Basic, Angle) achieve 92.98% versus the best classical
(Polynomial, Linear) at 96.49%. The gap of ~3.5 percentage points comes
largely from the **training data asymmetry**: classical SVMs use all 455
training samples while quantum SVMs use only 80 — a practical constraint of
kernel matrix computation time on a classical simulator. With a true quantum
computer the full training set could be used, potentially closing or
eliminating this gap.

**Entanglement is not always an advantage.** The ZZ kernel — the most
sophisticated quantum circuit in the project — is the worst performer by a
wide margin. This counterintuitive result illustrates a known challenge in
quantum machine learning: **circuit expressibility does not automatically
translate to useful kernel structure**. A feature map that creates near-
orthogonal states for all input pairs effectively destroys the discriminative
geometry of the data, leaving the SVM without the pairwise similarity signal
it needs to generalise.

**Optimal regularisation C scales with kernel structure.** The ZZ SVM required
`C = 10` (stronger regularisation pressure) compared to `C = 1` for the Basic
map. With a near-identity kernel the SVM margin is small (support vectors are
everywhere), so the solver needs to be pushed harder to find a separating
boundary — at the cost of overfitting. Higher C means less regularisation:
the solver is willing to accept more margin violations to fit the training data,
which in this case means essentially memorising it.

**Classical linear kernel performs on par with classical polynomial.** This is
consistent with the near-linear separability of the data in PCA space. The 4
PCA components retain 79.6% of the variance and the resulting space is smooth
enough that a linear boundary suffices. The quantum kernels, operating in the
same 4-dimensional input space, are introducing nonlinearity that is not needed
— and in the ZZ case, actively harmful.

---

## 9. Discussion

### When do quantum kernels have an advantage?

Theoretical work (notably Liu et al., 2021) shows that quantum kernels can
achieve exponential speedup over classical kernels for certain structured
problem types — specifically those where the kernel function is `#P`-hard to
evaluate classically. The Breast Cancer dataset does not have this structure:
it is a real-world tabular dataset with near-linear separability, for which
classical methods are already near-optimal.

Quantum kernel advantage is more likely to emerge for:

- **Data generated by quantum processes** — quantum chemistry, quantum device
  characterisation, quantum simulation outputs — where the relevant feature
  space is intrinsically quantum mechanical.
- **Tasks with high-order cross-feature interactions** that cannot be captured
  efficiently by classical polynomial or RBF kernels.
- **Problem sizes** where the full quantum Hilbert space (not approximated by
  classical simulation) is genuinely exploited, and the dimension of the
  relevant feature space grows exponentially with the number of qubits.

### The entanglement trade-off

The ZZ results make a concrete empirical point about entanglement in kernel
design:

- **Too little entanglement** (product-state maps like Basic and Angle): the
  kernel is computationally equivalent to a classical product kernel. It could
  be evaluated exactly without a quantum computer. No quantum advantage in
  principle, though the specific functional form may still be useful.

- **Too much entanglement** (over-expressive ZZ with many repetitions): the
  kernel approaches the identity matrix via concentration of measure. The
  feature map loses all discriminative power — it maps every input to a
  near-random point on the Hilbert sphere, so all pairwise distances are equal.

- **The right amount**: a circuit expressive enough to capture useful nonlinear
  cross-feature correlations, without reaching the concentration regime. Finding
  this sweet spot is an active research question. Techniques include kernel
  target alignment (optimising the feature map to maximise alignment between
  the kernel matrix and the label kernel), quantum kernel training, and
  architecture search over circuit ansätze.

### Simulation overhead and hardware implications

Running on `lightning.qubit` (a C++ statevector simulator), each 4-qubit
circuit evaluation takes roughly 2–5 ms. The full benchmark (80 training
samples × 3 kernels × ~3240 + ~9120 evaluations each) completes in ~70
seconds.

On a real quantum device with noise, these numbers change dramatically:

- **Noise accumulates with circuit depth.** The ZZ map (deepest circuit) would
  be most susceptible to gate errors, decoherence, and readout noise. The
  already-poor 71% accuracy would likely degrade further.
- **Error mitigation** techniques (zero-noise extrapolation, probabilistic
  error cancellation) could partially compensate, but at the cost of
  additional circuit shots.
- **Angle Encoding's single-layer depth** makes it the most hardware-friendly
  of the three maps — minimal gate count, minimal exposure to decoherence.

### The classical simulator ceiling

This project uses a classical computer to simulate quantum circuits. This means
there is no computational advantage over classical methods — the simulation
itself takes exponential memory in the qubit count. The value of this setup is
**research and prototyping**: testing whether a quantum kernel can find useful
structure in the data before committing to expensive quantum hardware runs.

The gap between quantum and classical performance here should therefore be
interpreted not as "quantum is worse", but as "on this dataset, with this small
qubit count and limited training data, quantum nonlinearity is unnecessary and
the most expressive quantum kernel actively hurts generalisation".

---

## 10. Configuration Reference

Edit the `CONFIG` dictionary in `run.py` or set environment variables before
running:

| Variable | Default | Description |
|---|---|---|
| `USE_PCA` | `1` | Apply PCA to reduce features before encoding |
| `N_PCA_COMPONENTS` | `4` | Number of PCA components = number of qubits |
| `N_QUANTUM_TRAIN` | `80` | Training samples used for quantum SVM (subset for tractability) |
| `USE_ANGLE_ENCODING` | `1` | Include the Angle Encoding feature map |
| `DEVICE` | `lightning.qubit` | PennyLane backend (`lightning.qubit` or `default.qubit`) |

Increasing `N_PCA_COMPONENTS` adds qubits and therefore exponentially increases
kernel matrix computation time. `N_PCA_COMPONENTS=6` is feasible (adds ~4×
more evaluations for the 6-qubit ZZ map); beyond 10 qubits classical simulation
becomes impractical for any reasonable training set size.

The `quantum_C_values` list inside `CONFIG` controls the grid searched for
the regularisation parameter: `[0.01, 0.1, 1.0, 10.0, 100.0]` by default.

---

## 11. Module Reference

### `src/quantum_svm/data.py`

| Symbol | Description |
|---|---|
| `DataConfig` | Dataclass holding all preprocessing hyperparameters |
| `Dataset` | Dataclass with all train/test splits for quantum and classical SVMs |
| `load_and_preprocess(config)` | Full preprocessing pipeline → `Dataset` |

### `src/quantum_svm/feature_maps.py`

All functions have signature `f(x: ndarray, wires: Sequence) -> None`
and apply PennyLane operations in-place within a QNode context.

| Symbol | Description |
|---|---|
| `basic_feature_map` | H + RX(xᵢ) + RY(xᵢ) per qubit, no entanglement |
| `zz_feature_map` | ZZ entangled map with `reps` repetitions (default 2) |
| `angle_encoding_map` | Single RY(xᵢ) per qubit, no entanglement |
| `FEATURE_MAPS` | Dict registry mapping name → function |

### `src/quantum_svm/kernels.py`

| Symbol | Description |
|---|---|
| `build_kernel(feature_map_fn, n_qubits, device)` | Returns a scalar `kernel(x1, x2) → float` via the overlap circuit |
| `compute_kernel_matrix(X1, X2, kernel_fn, verbose, label)` | Delegates to `qml.kernels.kernel_matrix` with progress reporting |
| `build_all_kernels(n_qubits, device, use_angle)` | Convenience: returns `{name: kernel_fn}` for all configured maps |

### `src/quantum_svm/classifiers.py`

| Symbol | Description |
|---|---|
| `Result` | Dataclass: model, predictions, accuracy, F1, classification report, best params |
| `run_quantum_svm(...)` | Builds test kernel matrix, tunes C via GridSearchCV, returns `Result` |
| `run_classical_svm(kernel_name, ...)` | Tunes classical SVM (RBF/Poly/Linear) via GridSearchCV, returns `Result` |
| `run_all_classical(...)` | Runs all three classical kernels and returns list of `Result` |

### `src/quantum_svm/visualization.py`

| Symbol | Description |
|---|---|
| `plot_circuit(feature_map_fn, n_qubits, sample_x, title, out_path)` | PennyLane `draw_mpl` circuit diagram |
| `plot_all_circuits(feature_maps, n_qubits, sample_x, out_dir)` | One diagram per feature map, saved to disk |
| `plot_kernel_heatmap(K, title, n_show, ax, out_path)` | Seaborn heatmap of first `n_show × n_show` entries |
| `plot_all_kernel_heatmaps(kernel_matrices, n_show, out_dir)` | Side-by-side heatmap panel for all quantum kernels |
| `plot_classification_report_heatmap(result, out_dir)` | Precision / Recall / F1 as a colour-coded grid |
| `plot_comparison(results, out_dir)` | Grouped bar chart: Accuracy + Macro F1 per classifier |
| `print_summary_table(results)` | Formatted console summary table |

---

## 12. References

- Havlicek, V., Córcoles, A. D., Temme, K., et al. (2019). **Supervised learning with quantum-enhanced feature spaces.** *Nature*, 567, 209–212.
- Liu, Y., Arunachalam, S., & Temme, K. (2021). **A rigorous and robust quantum speed-up in supervised machine learning.** *Nature Physics*, 17, 1013–1017.
- Schuld, M., & Killoran, N. (2019). **Quantum machine learning in feature Hilbert spaces.** *Physical Review Letters*, 122(4), 040504.
- Schuld, M. (2021). **Supervised quantum machine learning models are kernel methods.** *arXiv:2101.11020*.
- Bergholm, V., Izaac, J., Schuld, M., et al. (2022). **PennyLane: Automatic differentiation of hybrid quantum-classical computations.** *arXiv:1811.04968*.
