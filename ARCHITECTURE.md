# Architecture — sheaf-agents

> *Internal design and data flow.*

## Overview

One source file, `src/lib.rs`: a small dense matrix, the sheaf and its
coboundary, the Laplacian with a Jacobi eigen-solver, and diffusion.

## Cross-Repo References

- [ternary-core](https://github.com/SuperInstance/ternary-core) — shared Z₃ traits
- [ternary-types](https://github.com/SuperInstance/ternary-types) — type-level encodings
- [Full SuperInstance fleet](https://github.com/orgs/SuperInstance/repositories?q=ternary)
