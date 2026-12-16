# Mathematical Formulation

## Kolmogorov--Arnold Representation in $\mathbb{C}$

Each CVKAN layer evaluates learnable univariate edge activations on complex coordinates:

$$
y_j = \sum_{i} \varphi_{i,j}(z_i)
$$

Two activation modes are provided:

- **`split`**: Applies real basis functions separately to $\operatorname{Re}(z)$ and $\operatorname{Im}(z)$ before complex recombination.
- **`holomorphic`**: Evaluates the basis expansion directly under analytic continuation into $\mathbb{C}$.

## Wirtinger Derivatives

Real-valued loss functions $L : \mathbb{C}^n \to \mathbb{R}$ are differentiated with respect to conjugate complex variables $\bar{z}$:

$$
\frac{\partial L}{\partial \bar{z}} = \frac{1}{2}\left(\frac{\partial L}{\partial x} + \mathrm{i}\frac{\partial L}{\partial y}\right)
$$

matching JAX's native complex reverse-mode autodiff convention for steepest descent in $\mathbb{C}$.
