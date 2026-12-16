<p align="center"><img src="assets/holomorphic_kan_banner.svg" alt="CVKAN" width="100%"/></p>

# CVKAN (`holomorphic-kan`)

**CVKAN** implements Complex-Valued Kolmogorov--Arnold Networks in **JAX** using **Equinox** PyTrees, **Optax** optimisers, and Wirtinger calculus.

## Architecture Highlights

- Learnable univariate edge activations over $\mathbb{C}$ using **B-spline**, **Chebyshev**, and **Fourier** bases.
- Dual **`split`** (real/imaginary independent basis projection) and **`holomorphic`** (analytic continuation) modes.
- Seamless compatibility with `jax.jit`, `jax.vmap`, and `.eqx` serialisation.
