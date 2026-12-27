# Changelog

## 0.2.0

- Eigenvalues come from a converged Jacobi solver (`symmetric_eigen` replaces
  `power_eigen`); H0 and H1 are the kernel and cokernel dimensions.
- `synchronize` rejects an unstable `dt` and reports `converged` only when the
  energy reaches the tolerance.
- `add_edge` between stalks of different size is an error (it silently forced
  the target to zero).
- Bad indices, shapes and non-finite values are errors or `None`, not panics.
- Breaking: many signatures now return `Result` or `Option`.
