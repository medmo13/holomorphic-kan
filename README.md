<p align="center">
  <img src="docs/assets/holomorphic_kan_banner.svg" alt="CVKAN (HOLOMORPHIC KAN)" width="100%"/>
</p>

<p align="center">
[![Documentation](https://img.shields.io/badge/Docs-MkDocs_Material-indigo?logo=materialformkdocs)](https://medmo13.github.io/holomorphic-kan/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25308799.svg)](https://doi.org/10.5281/zenodo.25308799)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/backend-JAX%20%2B%20Equinox-orange.svg)](https://github.com/google/jax)
</p>

<p align="center"><strong>[Documentation Site](https://medmo13.github.io/holomorphic-kan/) · [GitHub Wiki](https://github.com/medmo13/holomorphic-kan/wiki) · [Installation](#installation) · [Quickstart](#quickstart) · [Verification](#verification) · [Citation](#citation)</strong></p>

---

## Overview

**CVKAN** (`holomorphic-kan`) is a JAX-based library built on **Equinox** and **Optax** for training **Kolmogorov--Arnold Networks (KANs)** natively in $\mathbb{C}$. Every edge parameterises a learnable complex univariate function $\varphi_{i,j}(z_i)$, trained end-to-end via Wirtinger derivatives with full `jax.jit` and `jax.vmap` composability.

Designed for direct complex-domain signal processing, RF modulation, wavefields, and physics-informed complex surrogate modelling, CVKAN supports both **split-complex** ($\mathrm{Re}(z), \mathrm{Im}(z)$) and **holomorphic** analytic-continuation basis expansions across B-spline, Chebyshev, and Fourier bases.

## Key Capabilities

| Module | Components |
|---|---|
| **Basis Functions (`cvkan.basis`)** | `complex_bspline_basis`, `complex_chebyshev_basis`, `complex_fourier_basis` (`'split'` & `'holomorphic'`) |
| **Activations (`cvkan.activations`)** | `ComplexSplineActivation`, `HolomorphicActivation`, `SplitComplexActivation`, `ModReLU`, `zReLU`, `CReLU` |
| **Layers & Networks (`cvkan.layers`, `cvkan.network`)** | `CVKANLayer`, `CVKANDense`, `CVKAN` with L1 and entropy regularisation and flexible `output_mode` (`'complex'`, `'real'`, `'magnitude'`, `'split'`) |
| **Training (`cvkan.trainer`)** | `CVKANTrainer` with Optax optimisers, early stopping, validation metrics (`mse`, `mae`, `r2`), and `.eqx` checkpointing |
| **Utilities (`cvkan.utils`)** | `complex_glorot_uniform`, `complex_kaiming_uniform`, `wirtinger_gradient`, `complex_layer_norm`, `complex_r2` |

## Installation

```bash
git clone https://github.com/medmo13/holomorphic-kan.git
cd holomorphic-kan
pip install -e ".[dev]"

# Optional CUDA 12 JAX GPU support
pip install -e ".[gpu]"
```

Core dependencies: `jax>=0.4.20`, `jaxlib>=0.4.20`, `equinox>=0.11.0`, `optax>=0.1.7`, `numpy>=1.24.0`.

## Quickstart

```python
import jax
import numpy as np
import optax
from cvkan import CVKAN, CVKANTrainer

key = jax.random.PRNGKey(0)
model = CVKAN(
    layer_sizes=[4, 16, 8, 2],
    n_basis=8,
    basis="bspline",         # 'bspline', 'chebyshev', or 'fourier'
    basis_mode="split",      # 'split' or 'holomorphic'
    use_norm=True,
    output_mode="complex",   # 'complex', 'real', 'magnitude', 'split'
    key=key,
)

x = np.random.randn(1000, 4) + 1j * np.random.randn(1000, 4)
y = np.random.randn(1000, 2) + 1j * np.random.randn(1000, 2)

trainer = CVKANTrainer(model, optimizer=optax.adam(1e-3), lambda_l1=1e-4, lambda_entropy=1e-4)
history = trainer.fit(x[:800], y[:800], x_val=x[800:], y_val=y[800:], epochs=50, batch_size=32)
metrics = trainer.evaluate(x[800:], y[800:])
print(f"R2 = {metrics['r2']:.4f} | MAE = {metrics['mae']:.4e}")
```

## Verification & Examples

```bash
pytest -v
python examples/01_complex_function_fitting.py
python examples/02_iq_classification.py
```

## Documentation

- **[Documentation Site](https://medmo13.github.io/holomorphic-kan/)** — Mathematical formulation, API reference, and examples
- **[GitHub Wiki](https://github.com/medmo13/holomorphic-kan/wiki)** — Quick-reference topic pages
- **[Contributing Guide](CONTRIBUTING.md)** — Pull request and test instructions

## Citation

```bibtex
@software{benaissa2024cvkan,
  author  = {Benaissa, Mohammed},
  title   = {{CVKAN}: Complex-Valued Kolmogorov-Arnold Networks in JAX},
  year    = {2024},
  doi     = {10.5281/zenodo.25308799},
  url     = {https://github.com/medmo13/holomorphic-kan},
  license = {MIT}
}
```

## License

Distributed under the **MIT License**. See [LICENSE](LICENSE).
