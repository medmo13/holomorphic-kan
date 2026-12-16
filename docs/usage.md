# Usage & API

## Network & Training (`cvkan`)

```python
import jax
import optax
from cvkan import CVKAN, CVKANTrainer

model = CVKAN(
    layer_sizes=[2, 8, 8, 1],
    n_basis=8,
    basis="bspline",
    basis_mode="split",
    use_bias=True,
    use_norm=True,
    residual=False,
    output_mode="complex",
    key=jax.random.PRNGKey(0),
)
trainer = CVKANTrainer(
    model,
    optimizer=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3)),
    lambda_l1=1e-4,
    lambda_entropy=1e-4,
)
```

## Worked Examples

- `examples/01_complex_function_fitting.py`: Approximating $f(z) = z^2 + \sin(z)/(1 + |z|)$
- `examples/02_iq_classification.py`: Complex RF I/Q modulation classification
