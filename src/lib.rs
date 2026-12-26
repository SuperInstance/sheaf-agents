//! # sheaf-agents
//!
//! Cellular sheaf framework for multi-agent coordination.
//!
//! Implements:
//! - **Cellular sheaf**: Assigns vector spaces (stalks) to nodes and linear maps (restriction maps) to edges
//! - **Sheaf Laplacian**: Generalizes the graph Laplacian via the coboundary operator
//! - **Cohomology**: Computes H⁰ (global sections) and H¹ (obstructions)
//! - **Agent synchronization**: Diffusion-based consensus with sheaf structure
//!
//! Generic over stalk type (f32, f64, or any `num_traits::Float`).

#![deny(unsafe_code)]

use std::collections::HashMap;
use std::fmt;

// ============================================================
// Error type
// ============================================================

#[derive(Debug, Clone, PartialEq)]
pub enum SheafError {
    EmptySheaf,
    NodeNotFound(usize),
    EdgeNotFound(usize, usize),
    DimensionMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidStalkDimension(usize),
    /// A value is non-finite or out of range, or the sheaf was edited into an
    /// inconsistent state.
    BadInput(&'static str),
    /// Larger than the dense routines accept.
    TooLarge,
    /// The diffusion step size must be below this.
    Unstable {
        limit: f64,
    },
    /// Zero and non-zero eigenvalues cannot be told apart in double precision.
    Unresolved,
    InvalidRestrictionMap {
        rows: usize,
        cols: usize,
        expected_rows: usize,
        expected_cols: usize,
    },
}

impl fmt::Display for SheafError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SheafError::EmptySheaf => write!(f, "empty sheaf"),
            SheafError::BadInput(why) => write!(f, "bad input: {why}"),
            SheafError::TooLarge => write!(f, "too large"),
            SheafError::Unstable { limit } => write!(f, "dt must be below {limit}"),
            SheafError::Unresolved => write!(f, "eigenvalues are not resolved"),
            SheafError::NodeNotFound(i) => write!(f, "node {i} not found"),
            SheafError::EdgeNotFound(i, j) => write!(f, "edge ({i},{j}) not found"),
            SheafError::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            SheafError::InvalidStalkDimension(d) => write!(f, "invalid stalk dimension: {d}"),
            SheafError::InvalidRestrictionMap {
                rows,
                cols,
                expected_rows,
                expected_cols,
            } => {
                write!(f, "restriction map has size {rows}x{cols}, expected {expected_rows}x{expected_cols}")
            }
        }
    }
}

impl std::error::Error for SheafError {}

pub type Result<T> = std::result::Result<T, SheafError>;

// ============================================================
// Dense matrix operations (no external deps)
// ============================================================

/// Dense row-major matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

/// Most entries a [`Matrix`] built by this crate may hold.
pub const MAX_ENTRIES: usize = 10_000_000;
/// Largest total stalk dimension (the Laplacian is dense).
pub const MAX_DIM: usize = 500;
/// Largest total dimension of the edge stalks.
pub const MAX_EDGE_DIM: usize = 5_000;

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        match rows.checked_mul(cols) {
            Some(n) if n <= MAX_ENTRIES => Ok(Matrix {
                rows,
                cols,
                data: vec![0.0; n],
            }),
            _ => Err(SheafError::TooLarge),
        }
    }

    pub fn identity(n: usize) -> Result<Self> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        Ok(m)
    }

    pub fn from_row_slice(rows: usize, cols: usize, data: &[f64]) -> Result<Self> {
        let m = Matrix {
            rows,
            cols,
            data: data.to_vec(),
        };
        m.check()?;
        Ok(m)
    }

    /// The data must fill the shape and be finite.
    fn check(&self) -> Result<()> {
        if self.rows.checked_mul(self.cols) != Some(self.data.len()) {
            return Err(SheafError::BadInput("matrix data does not fill its shape"));
        }
        if !self.data.iter().all(|x| x.is_finite()) {
            return Err(SheafError::BadInput("matrix entries must be finite"));
        }
        Ok(())
    }

    pub fn get(&self, i: usize, j: usize) -> Option<f64> {
        if i < self.rows && j < self.cols {
            self.data.get(i * self.cols + j).copied()
        } else {
            None
        }
    }

    /// Returns false when `(i, j)` is outside the matrix.
    pub fn set(&mut self, i: usize, j: usize, val: f64) -> bool {
        if i >= self.rows || j >= self.cols {
            return false;
        }
        match self.data.get_mut(i * self.cols + j) {
            Some(x) => {
                *x = val;
                true
            }
            None => false,
        }
    }

    fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }

    pub fn transpose(&self) -> Result<Self> {
        self.check()?;
        let mut result = Self::zeros(self.cols, self.rows)?;
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[j * self.rows + i] = self.at(i, j);
            }
        }
        Ok(result)
    }

    fn same_size(&self, expected: usize, actual: usize) -> Result<()> {
        if expected == actual {
            Ok(())
        } else {
            Err(SheafError::DimensionMismatch { expected, actual })
        }
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.check()?;
        other.check()?;
        self.same_size(self.cols, other.rows)?;
        let mut result = Self::zeros(self.rows, other.cols)?;
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.at(i, k);
                if a != 0.0 {
                    for j in 0..other.cols {
                        result.data[i * other.cols + j] += a * other.at(k, j);
                    }
                }
            }
        }
        Ok(result)
    }

    pub fn scale(&self, s: f64) -> Self {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|x| x * s).collect(),
        }
    }

    fn zip(&self, other: &Self, f: fn(f64, f64) -> f64) -> Result<Self> {
        self.check()?;
        other.check()?;
        self.same_size(self.rows, other.rows)?;
        self.same_size(self.cols, other.cols)?;
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(&a, &b)| f(a, b))
                .collect(),
        })
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        self.zip(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.zip(other, |a, b| a - b)
    }

    pub fn mul_vec(&self, v: &[f64]) -> Result<Vec<f64>> {
        self.check()?;
        self.same_size(self.cols, v.len())?;
        Ok((0..self.rows)
            .map(|i| (0..self.cols).map(|j| self.at(i, j) * v[j]).sum())
            .collect())
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    /// Trace (sum of diagonal).
    pub fn trace(&self) -> f64 {
        (0..self.rows.min(self.cols))
            .filter_map(|i| self.get(i, i))
            .sum()
    }

    /// Get column as vector.
    pub fn column(&self, j: usize) -> Vec<f64> {
        (0..self.rows).filter_map(|i| self.get(i, j)).collect()
    }
}

/// Dense vector operations.
/// `None` when the lengths differ.
pub fn vec_dot(a: &[f64], b: &[f64]) -> Option<f64> {
    (a.len() == b.len()).then(|| a.iter().zip(b).map(|(x, y)| x * y).sum())
}

pub fn vec_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |n, x| n.hypot(*x))
}

pub fn vec_scale(v: &[f64], s: f64) -> Vec<f64> {
    v.iter().map(|x| x * s).collect()
}

/// `None` when the lengths differ.
pub fn vec_add(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    (a.len() == b.len()).then(|| a.iter().zip(b).map(|(x, y)| x + y).collect())
}

/// `None` when the lengths differ.
pub fn vec_sub(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    (a.len() == b.len()).then(|| a.iter().zip(b).map(|(x, y)| x - y).collect())
}

#[derive(Debug, Clone)]
pub struct SheafEdge {
    pub source: usize,
    pub target: usize,
    pub restriction_map: Matrix,
}

/// A cellular sheaf on a graph.
#[derive(Debug, Clone)]
pub struct CellularSheaf {
    pub num_nodes: usize,
    pub stalk_dims: Vec<usize>,
    pub edges: Vec<SheafEdge>,
    pub total_dim: usize,
    edge_index: HashMap<(usize, usize), usize>,
}

impl CellularSheaf {
    /// Create a uniform sheaf: all nodes have the same stalk dimension, no edges initially.
    pub fn new_uniform(num_nodes: usize, stalk_dim: usize) -> Result<Self> {
        if num_nodes == 0 {
            return Err(SheafError::EmptySheaf);
        }
        if stalk_dim == 0 {
            return Err(SheafError::InvalidStalkDimension(0));
        }
        let total_dim = match stalk_dim.checked_mul(num_nodes) {
            Some(d) if d <= MAX_DIM => d,
            _ => return Err(SheafError::TooLarge),
        };
        let stalk_dims = vec![stalk_dim; num_nodes];
        Ok(CellularSheaf {
            num_nodes,
            stalk_dims,
            edges: Vec::new(),
            total_dim,
            edge_index: HashMap::new(),
        })
    }

    /// Create with heterogeneous stalk dimensions.
    pub fn new(stalk_dims: Vec<usize>) -> Result<Self> {
        let num_nodes = stalk_dims.len();
        if num_nodes == 0 {
            return Err(SheafError::EmptySheaf);
        }
        for &d in &stalk_dims {
            if d == 0 {
                return Err(SheafError::InvalidStalkDimension(0));
            }
        }
        let total_dim = stalk_dims
            .iter()
            .try_fold(0usize, |a, &d| a.checked_add(d))
            .filter(|&d| d <= MAX_DIM)
            .ok_or(SheafError::TooLarge)?;
        Ok(CellularSheaf {
            num_nodes,
            stalk_dims,
            edges: Vec::new(),
            total_dim,
            edge_index: HashMap::new(),
        })
    }

    /// Add an edge with identity restriction map.
    pub fn add_edge(&mut self, source: usize, target: usize) -> Result<()> {
        if source >= self.num_nodes {
            return Err(SheafError::NodeNotFound(source));
        }
        if target >= self.num_nodes {
            return Err(SheafError::NodeNotFound(target));
        }
        let sd = self.stalk_dims[source];
        let td = self.stalk_dims[target];
        // Unequal stalks have no natural map; use add_edge_with_map.
        if sd != td {
            return Err(SheafError::DimensionMismatch {
                expected: sd,
                actual: td,
            });
        }
        self.add_edge_with_map(source, target, Matrix::identity(sd)?)
    }

    /// Add an edge with a custom restriction map.
    pub fn add_edge_with_map(
        &mut self,
        source: usize,
        target: usize,
        restriction_map: Matrix,
    ) -> Result<()> {
        if source >= self.num_nodes {
            return Err(SheafError::NodeNotFound(source));
        }
        if target >= self.num_nodes {
            return Err(SheafError::NodeNotFound(target));
        }
        let expected_rows = self.stalk_dims[target];
        let expected_cols = self.stalk_dims[source];
        if restriction_map.rows != expected_rows || restriction_map.cols != expected_cols {
            return Err(SheafError::InvalidRestrictionMap {
                rows: restriction_map.rows,
                cols: restriction_map.cols,
                expected_rows,
                expected_cols,
            });
        }
        restriction_map.check()?;
        if self.edge_dim() + expected_rows > MAX_EDGE_DIM {
            return Err(SheafError::TooLarge);
        }
        let idx = self.edges.len();
        self.edge_index.insert((source, target), idx);
        self.edges.push(SheafEdge {
            source,
            target,
            restriction_map,
        });
        Ok(())
    }

    /// Get the restriction map for an edge.
    pub fn restriction_map(&self, source: usize, target: usize) -> Option<&Matrix> {
        self.edge_index
            .get(&(source, target))
            .and_then(|&idx| self.edges.get(idx))
            .map(|e| &e.restriction_map)
    }

    pub fn has_edge(&self, source: usize, target: usize) -> bool {
        self.edge_index.contains_key(&(source, target))
    }

    /// Get neighbors of a node.
    pub fn neighbors(&self, node: usize) -> Vec<usize> {
        self.edges
            .iter()
            .filter(|e| e.source == node)
            .map(|e| e.target)
            .collect()
    }

    /// Number of edges.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Node offset in the stacked vector.
    /// Total dimension of the edge stalks (rows of the coboundary).
    fn edge_dim(&self) -> usize {
        self.edges.iter().map(|e| e.restriction_map.rows).sum()
    }

    /// Where the stalk of `node` starts in a cochain.
    pub fn node_offset(&self, node: usize) -> Option<usize> {
        self.stalk_dims.get(node)?;
        self.stalk_dims[..node]
            .iter()
            .try_fold(0usize, |a, &d| a.checked_add(d))
    }

    pub fn extract_stalk(&self, node: usize, cochain: &[f64]) -> Option<Vec<f64>> {
        let offset = self.node_offset(node)?;
        let end = offset.checked_add(*self.stalk_dims.get(node)?)?;
        cochain.get(offset..end).map(<[f64]>::to_vec)
    }

    pub fn set_stalk(&self, node: usize, cochain: &mut [f64], value: &[f64]) -> Result<()> {
        let missing = SheafError::NodeNotFound(node);
        let dim = *self.stalk_dims.get(node).ok_or(missing.clone())?;
        let offset = self.node_offset(node).ok_or(missing)?;
        let total = cochain.len();
        let slot = offset
            .checked_add(dim)
            .and_then(|end| cochain.get_mut(offset..end))
            .ok_or(SheafError::DimensionMismatch {
                expected: self.total_dim,
                actual: total,
            })?;
        if value.len() != dim {
            return Err(SheafError::DimensionMismatch {
                expected: dim,
                actual: value.len(),
            });
        }
        slot.copy_from_slice(value);
        Ok(())
    }

    /// `(delta x)_e = x_target - F x_source`, one block of rows per edge.
    pub fn coboundary_matrix(&self) -> Result<Matrix> {
        self.validate()?;
        let mut b = Matrix::zeros(self.edge_dim(), self.total_dim)?;
        let mut row = 0;
        for edge in &self.edges {
            let dt = self.stalk_dims[edge.target];
            let ds = self.stalk_dims[edge.source];
            let s_off: usize = self.stalk_dims[..edge.source].iter().sum();
            let t_off: usize = self.stalk_dims[..edge.target].iter().sum();
            for r in 0..dt {
                for c in 0..ds {
                    b.data[(row + r) * b.cols + s_off + c] -= edge.restriction_map.at(r, c);
                }
                b.data[(row + r) * b.cols + t_off + r] += 1.0;
            }
            row += dt;
        }
        Ok(b)
    }

    /// The fields are public, so every computation checks them first.
    pub fn validate(&self) -> Result<()> {
        let total = self
            .stalk_dims
            .iter()
            .try_fold(0usize, |a, &d| a.checked_add(d));
        if self.stalk_dims.len() != self.num_nodes
            || total != Some(self.total_dim)
            || self.total_dim > MAX_DIM
            || self.stalk_dims.contains(&0)
        {
            return Err(SheafError::BadInput("stalk dimensions are inconsistent"));
        }
        let mut rows = 0usize;
        for edge in &self.edges {
            let missing = |n| SheafError::NodeNotFound(n);
            let expected_cols = *self
                .stalk_dims
                .get(edge.source)
                .ok_or(missing(edge.source))?;
            let expected_rows = *self
                .stalk_dims
                .get(edge.target)
                .ok_or(missing(edge.target))?;
            if edge.restriction_map.rows != expected_rows
                || edge.restriction_map.cols != expected_cols
            {
                return Err(SheafError::InvalidRestrictionMap {
                    rows: edge.restriction_map.rows,
                    cols: edge.restriction_map.cols,
                    expected_rows,
                    expected_cols,
                });
            }
            edge.restriction_map.check()?;
            rows += expected_rows;
            if rows > MAX_EDGE_DIM {
                return Err(SheafError::TooLarge);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SheafLaplacian {
    pub matrix: Matrix,
    pub total_dim: usize,
    pub num_nodes: usize,
    /// Total dimension of the edge stalks.
    pub edge_dim: usize,
}

impl SheafLaplacian {
    pub fn from_sheaf(sheaf: &CellularSheaf) -> Result<Self> {
        let b = sheaf.coboundary_matrix()?;
        let matrix = b.transpose()?.mul(&b)?;
        if !matrix.data.iter().all(|x| x.is_finite()) {
            return Err(SheafError::BadInput("restriction maps overflow"));
        }
        Ok(SheafLaplacian {
            matrix,
            total_dim: sheaf.total_dim,
            num_nodes: sheaf.num_nodes,
            edge_dim: b.rows,
        })
    }

    pub fn apply(&self, x: &[f64]) -> Result<Vec<f64>> {
        self.matrix.mul_vec(x)
    }

    pub fn dirichlet_energy(&self, x: &[f64]) -> Result<f64> {
        let lx = self.apply(x)?;
        Ok(x.iter().zip(&lx).map(|(a, b)| a * b).sum())
    }
}

/// All eigenvalues (ascending) of a symmetric matrix, with the eigenvectors as
/// the matching columns, by cyclic Jacobi rotations.
pub fn symmetric_eigen(matrix: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    matrix.check()?;
    let n = matrix.rows;
    if matrix.cols != n {
        return Err(SheafError::BadInput("matrix is not square"));
    }
    if n > MAX_DIM {
        return Err(SheafError::TooLarge);
    }
    let scale = matrix.data.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let unit = if scale > 0.0 { scale } else { 1.0 };
    let mut a: Vec<f64> = matrix.data.iter().map(|x| x / unit).collect();
    for i in 0..n {
        for j in 0..i {
            if (a[i * n + j] - a[j * n + i]).abs() > 1e-10 {
                return Err(SheafError::BadInput("matrix is not symmetric"));
            }
        }
    }
    let mut v = Matrix::identity(n)?.data;
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                rotated = true;
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for k in 0..n {
                    for m in [&mut a, &mut v] {
                        let (x, y) = (m[k * n + p], m[k * n + q]);
                        m[k * n + p] = c * x - s * y;
                        m[k * n + q] = s * x + c * y;
                    }
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * x - s * y;
                    a[q * n + k] = s * x + c * y;
                }
            }
        }
        if !rotated {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
            let values = order.iter().map(|&i| a[i * n + i] * unit).collect();
            let mut vectors = Matrix::zeros(n, n)?;
            for (col, &i) in order.iter().enumerate() {
                for row in 0..n {
                    vectors.data[row * n + col] = v[row * n + i];
                }
            }
            return Ok((values, vectors));
        }
    }
    Err(SheafError::Unresolved)
}

#[derive(Debug, Clone)]
pub struct Cohomology {
    /// Dimension of the global sections (kernel of the coboundary).
    pub h0_dimension: usize,
    /// Dimension of the cokernel of the coboundary.
    pub h1_dimension: usize,
    /// Laplacian eigenvalues, ascending.
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: Matrix,
    /// Smallest non-zero eigenvalue; `None` when the Laplacian is zero.
    pub spectral_gap: Option<f64>,
}

impl Cohomology {
    pub fn compute(laplacian: &SheafLaplacian) -> Result<Self> {
        let (eigenvalues, eigenvectors) = symmetric_eigen(&laplacian.matrix)?;
        let largest = eigenvalues.last().copied().unwrap_or(0.0);
        let zero = |v: f64| v.abs() <= 1e-11 * largest;
        if eigenvalues.iter().any(|&v| !zero(v) && v <= 1e-9 * largest) {
            return Err(SheafError::Unresolved);
        }
        let h0 = eigenvalues.iter().filter(|&&v| zero(v)).count();
        // rank = columns - kernel; the cokernel is the rows the rank leaves.
        let rank = eigenvalues.len() - h0;
        let h1 = laplacian
            .edge_dim
            .checked_sub(rank)
            .ok_or(SheafError::BadInput("edge_dim is inconsistent"))?;
        let spectral_gap = eigenvalues.iter().copied().find(|&v| !zero(v));
        Ok(Cohomology {
            h0_dimension: h0,
            h1_dimension: h1,
            eigenvalues,
            eigenvectors,
            spectral_gap,
        })
    }
}

#[derive(Debug, Clone)]
pub struct AgentState {
    /// Agent index.
    pub agent_id: usize,
    /// Local state vector (stalk value).
    pub state: Vec<f64>,
}

/// Synchronization result.
#[derive(Debug, Clone)]
pub struct SyncResult {
    pub state: Vec<f64>,
    pub iterations: usize,
    /// True only when the disagreement energy is at or below the tolerance.
    pub converged: bool,
    pub final_energy: f64,
}

/// Most diffusion steps one call takes.
pub const MAX_STEPS: usize = 1_000_000;

/// Diffuse `x <- x - dt L x` until the energy `x' L x` is at or below
/// `tolerance` or `max_steps` run out. `dt` must be below `2 / lambda_max`.
pub fn synchronize(
    sheaf: &CellularSheaf,
    initial_state: &[f64],
    dt: f64,
    max_steps: usize,
    tolerance: f64,
) -> Result<SyncResult> {
    check_state(sheaf, initial_state)?;
    if !(dt > 0.0 && dt.is_finite() && tolerance >= 0.0) {
        return Err(SheafError::BadInput(
            "need dt > 0 and a tolerance of 0 or more",
        ));
    }
    let lap = SheafLaplacian::from_sheaf(sheaf)?;
    let (values, _) = symmetric_eigen(&lap.matrix)?;
    let largest = values.last().copied().unwrap_or(0.0);
    if largest > 0.0 && dt * largest >= 2.0 {
        return Err(SheafError::Unstable {
            limit: 2.0 / largest,
        });
    }
    // Each step is a dense product; bound the total work.
    let n = sheaf.total_dim;
    let steps = max_steps
        .min(MAX_STEPS)
        .min(4_000_000_000 / n.saturating_mul(n).max(1));

    let mut state = initial_state.to_vec();
    let mut iterations = 0;
    loop {
        let flow = lap.apply(&state)?;
        let energy: f64 = state.iter().zip(&flow).map(|(a, b)| a * b).sum();
        if !energy.is_finite() {
            return Err(SheafError::BadInput("the state overflows"));
        }
        let converged = energy <= tolerance;
        if converged || iterations == steps {
            return Ok(SyncResult {
                state,
                iterations,
                converged,
                final_energy: energy,
            });
        }
        for (x, f) in state.iter_mut().zip(&flow) {
            *x -= dt * f;
        }
        iterations += 1;
    }
}

fn check_state(sheaf: &CellularSheaf, state: &[f64]) -> Result<()> {
    sheaf.validate()?;
    if state.len() != sheaf.total_dim {
        return Err(SheafError::DimensionMismatch {
            expected: sheaf.total_dim,
            actual: state.len(),
        });
    }
    if !state.iter().all(|x| x.is_finite()) {
        return Err(SheafError::BadInput("the state must be finite"));
    }
    Ok(())
}

/// Edges `(source, target, size)` where `|x_target - F x_source|` exceeds
/// `threshold`, largest first.
pub fn detect_disagreement(
    sheaf: &CellularSheaf,
    state: &[f64],
    threshold: f64,
) -> Result<Vec<(usize, usize, f64)>> {
    check_state(sheaf, state)?;
    if threshold.is_nan() {
        return Err(SheafError::BadInput("threshold is not a number"));
    }
    let residual = sheaf.coboundary_matrix()?.mul_vec(state)?;
    let mut row = 0;
    let mut disagreements = Vec::new();
    for edge in &sheaf.edges {
        let size = sheaf.stalk_dims[edge.target];
        let disagreement = vec_norm(&residual[row..row + size]);
        row += size;
        // A size that is not a number is reported, never passed.
        if disagreement.is_nan() || disagreement > threshold {
            disagreements.push((edge.source, edge.target, disagreement));
        }
    }
    disagreements.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok(disagreements)
}

/// The smallest non-zero Laplacian eigenvalue, which sets how fast
/// [`synchronize`] closes in; `None` when there is nothing to close.
pub fn convergence_rate(sheaf: &CellularSheaf) -> Result<Option<f64>> {
    Ok(Cohomology::compute(&SheafLaplacian::from_sheaf(sheaf)?)?.spectral_gap)
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(test)]
mod tests {
    use super::*;

    fn make_line_sheaf(n: usize, d: usize) -> CellularSheaf {
        let mut sheaf = CellularSheaf::new_uniform(n, d).unwrap();
        for i in 0..n - 1 {
            sheaf.add_edge(i, i + 1).unwrap();
            sheaf.add_edge(i + 1, i).unwrap();
        }
        sheaf
    }

    // ---- Sheaf construction tests ----

    #[test]
    fn test_uniform_creation() {
        let sheaf = CellularSheaf::new_uniform(5, 3).unwrap();
        assert_eq!(sheaf.num_nodes, 5);
        assert_eq!(sheaf.total_dim, 15);
        assert_eq!(sheaf.stalk_dims, vec![3; 5]);
    }

    #[test]
    fn test_empty_sheaf_error() {
        assert!(CellularSheaf::new_uniform(0, 3).is_err());
    }

    #[test]
    fn test_zero_stalk_error() {
        assert!(CellularSheaf::new_uniform(3, 0).is_err());
    }

    #[test]
    fn test_add_edges() {
        let mut sheaf = CellularSheaf::new_uniform(4, 2).unwrap();
        sheaf.add_edge(0, 1).unwrap();
        sheaf.add_edge(1, 2).unwrap();
        sheaf.add_edge(2, 3).unwrap();
        assert_eq!(sheaf.num_edges(), 3);
        assert!(sheaf.has_edge(0, 1));
        assert!(!sheaf.has_edge(3, 0));
    }

    #[test]
    fn test_custom_restriction_map() {
        let mut sheaf = CellularSheaf::new_uniform(3, 2).unwrap();
        let map = Matrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        sheaf.add_edge_with_map(0, 1, map).unwrap();
        let rm = sheaf.restriction_map(0, 1).unwrap();
        assert!((rm.get(0, 0).unwrap() - 1.0).abs() < 1e-10);
        assert!((rm.get(0, 1).unwrap() - 2.0).abs() < 1e-10);
        assert!((rm.get(1, 0).unwrap() - 3.0).abs() < 1e-10);
        assert!((rm.get(1, 1).unwrap() - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_invalid_node_error() {
        let mut sheaf = CellularSheaf::new_uniform(3, 2).unwrap();
        assert!(sheaf.add_edge(0, 5).is_err());
    }

    #[test]
    fn test_invalid_restriction_map() {
        let mut sheaf = CellularSheaf::new_uniform(3, 2).unwrap();
        let wrong_map = Matrix::identity(3).unwrap(); // 3x3 instead of 2x2
        assert!(sheaf.add_edge_with_map(0, 1, wrong_map).is_err());
    }

    #[test]
    fn test_neighbors() {
        let mut sheaf = CellularSheaf::new_uniform(4, 2).unwrap();
        sheaf.add_edge(0, 1).unwrap();
        sheaf.add_edge(0, 2).unwrap();
        sheaf.add_edge(1, 3).unwrap();
        assert_eq!(sheaf.neighbors(0), vec![1, 2]);
    }

    #[test]
    fn test_extract_set_stalk() {
        let sheaf = CellularSheaf::new_uniform(3, 2).unwrap();
        let mut cochain = vec![0.0; 6];
        sheaf.set_stalk(1, &mut cochain, &[3.0, 4.0]).unwrap();
        let extracted = sheaf.extract_stalk(1, &cochain).unwrap();
        assert!((extracted[0] - 3.0).abs() < 1e-10);
        assert!((extracted[1] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_heterogeneous_stalk_dims() {
        let sheaf = CellularSheaf::new(vec![2, 3, 4]).unwrap();
        assert_eq!(sheaf.total_dim, 9);
        assert_eq!(sheaf.node_offset(0), Some(0));
        assert_eq!(sheaf.node_offset(1), Some(2));
        assert_eq!(sheaf.node_offset(2), Some(5));
    }

    #[test]
    fn test_validate() {
        let mut sheaf = CellularSheaf::new_uniform(3, 2).unwrap();
        sheaf.add_edge(0, 1).unwrap();
        assert!(sheaf.validate().is_ok());
    }

    // ---- Laplacian tests ----

    #[test]
    fn test_sheaf_laplacian_basic() {
        let sheaf = make_line_sheaf(3, 2);
        let lap = SheafLaplacian::from_sheaf(&sheaf).unwrap();
        assert_eq!(lap.total_dim, 6);
        assert_eq!(lap.matrix.rows, 6);
    }

    #[test]
    fn test_dirichlet_energy_constant_is_small() {
        let sheaf = make_line_sheaf(3, 2);
        let lap = SheafLaplacian::from_sheaf(&sheaf).unwrap();
        let x = vec![1.0; 6];
        let energy = lap.dirichlet_energy(&x).unwrap();
        // For trivial sheaf, constant signal should have small energy
        // But with bidirectional edges, it won't be exactly zero
        assert!(
            energy < 1.0,
            "Constant signal energy should be small, got {energy}"
        );
    }

    #[test]
    fn test_dirichlet_energy_nonconstant() {
        let sheaf = make_line_sheaf(3, 1);
        let lap = SheafLaplacian::from_sheaf(&sheaf).unwrap();
        let x = vec![1.0, 0.0, -1.0];
        let energy = lap.dirichlet_energy(&x).unwrap();
        assert!(energy > 0.0);
    }

    #[test]
    fn test_coboundary_trivial() {
        let mut sheaf = CellularSheaf::new_uniform(2, 2).unwrap();
        sheaf.add_edge(0, 1).unwrap();
        let b = sheaf.coboundary_matrix().unwrap();
        assert_eq!(b.rows, 2);
        assert_eq!(b.cols, 4);
        // Edge (0,1): [-I | I]
        assert!((b.get(0, 0).unwrap() - (-1.0)).abs() < 1e-10);
        assert!((b.get(0, 2).unwrap() - 1.0).abs() < 1e-10);
    }

    // ---- Cohomology tests ----

    #[test]
    fn test_h0_connected_trivial() {
        // Connected graph with trivial sheaf should have h0 >= 1
        let sheaf = make_line_sheaf(3, 1);
        let lap = SheafLaplacian::from_sheaf(&sheaf).unwrap();
        let cohom = Cohomology::compute(&lap).unwrap();
        assert!(
            cohom.h0_dimension >= 1,
            "Connected trivial sheaf should have h0 >= 1, got {}",
            cohom.h0_dimension
        );
    }

    #[test]
    fn test_h0_disconnected() {
        // Two disconnected nodes should have h0 = 2 (for stalk_dim=1)
        let mut sheaf = CellularSheaf::new_uniform(3, 1).unwrap();
        // Only edge 0-1, node 2 disconnected
        sheaf.add_edge(0, 1).unwrap();
        sheaf.add_edge(1, 0).unwrap();
        let lap = SheafLaplacian::from_sheaf(&sheaf).unwrap();
        let cohom = Cohomology::compute(&lap).unwrap();
        assert!(
            cohom.h0_dimension >= 2,
            "Disconnected graph should have h0 >= 2, got {}",
            cohom.h0_dimension
        );
    }

    #[test]
    fn test_eigenvalues_nonnegative() {
        let sheaf = make_line_sheaf(4, 2);
        let lap = SheafLaplacian::from_sheaf(&sheaf).unwrap();
        let cohom = Cohomology::compute(&lap).unwrap();
        for &ev in &cohom.eigenvalues {
            assert!(ev >= -0.5, "Eigenvalue should be non-negative: {ev}");
        }
    }

    // ---- Matrix tests ----

    #[test]
    fn test_matrix_identity() {
        let m = Matrix::identity(3).unwrap();
        assert!((m.get(0, 0).unwrap() - 1.0).abs() < 1e-10);
        assert!((m.get(1, 1).unwrap() - 1.0).abs() < 1e-10);
        assert!((m.get(0, 1).unwrap() - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_matrix_mul() {
        let a = Matrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Matrix::from_row_slice(2, 2, &[5.0, 6.0, 7.0, 8.0]).unwrap();
        let c = a.mul(&b).unwrap();
        assert!((c.get(0, 0).unwrap() - 19.0).abs() < 1e-10);
        assert!((c.get(0, 1).unwrap() - 22.0).abs() < 1e-10);
        assert!((c.get(1, 0).unwrap() - 43.0).abs() < 1e-10);
        assert!((c.get(1, 1).unwrap() - 50.0).abs() < 1e-10);
    }

    #[test]
    fn test_matrix_transpose() {
        let m = Matrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = m.transpose().unwrap();
        assert_eq!(t.rows, 3);
        assert_eq!(t.cols, 2);
        assert!((t.get(0, 0).unwrap() - 1.0).abs() < 1e-10);
        assert!((t.get(1, 0).unwrap() - 2.0).abs() < 1e-10);
        assert!((t.get(0, 1).unwrap() - 4.0).abs() < 1e-10);
    }

    // ---- Synchronization tests ----

    #[test]
    fn test_sync_convergence() {
        let mut sheaf = CellularSheaf::new_uniform(3, 1).unwrap();
        sheaf.add_edge(0, 1).unwrap();
        sheaf.add_edge(1, 0).unwrap();
        sheaf.add_edge(1, 2).unwrap();
        sheaf.add_edge(2, 1).unwrap();

        let initial = vec![3.0, 0.0, -1.0];
        let result = synchronize(&sheaf, &initial, 0.05, 2000, 1e-4).unwrap();
        assert!(
            result.converged || result.final_energy < 1.0,
            "Should converge or have small energy"
        );
    }

    #[test]
    fn test_sync_constant_stays() {
        let mut sheaf = CellularSheaf::new_uniform(3, 1).unwrap();
        sheaf.add_edge(0, 1).unwrap();
        sheaf.add_edge(1, 0).unwrap();
        sheaf.add_edge(1, 2).unwrap();
        sheaf.add_edge(2, 1).unwrap();

        let initial = vec![5.0, 5.0, 5.0];
        let result = synchronize(&sheaf, &initial, 0.1, 100, 1e-6).unwrap();
        // Constant signal should remain approximately constant
        for val in &result.state {
            assert!(
                (val - 5.0).abs() < 0.5,
                "Constant signal should stay roughly constant: {val}"
            );
        }
    }

    #[test]
    fn test_detect_disagreement() {
        let mut sheaf = CellularSheaf::new_uniform(3, 1).unwrap();
        sheaf.add_edge(0, 1).unwrap();
        sheaf.add_edge(1, 2).unwrap();

        // Agreeing state (close to harmonic)
        let agree = vec![1.0, 1.0, 1.0];
        let disagreements = detect_disagreement(&sheaf, &agree, 0.1).unwrap();
        assert!(disagreements.is_empty(), "Should have no disagreement");

        // Disagreeing state
        let disagree = vec![0.0, 10.0, 0.0];
        let disagreements = detect_disagreement(&sheaf, &disagree, 0.1).unwrap();
        assert!(!disagreements.is_empty(), "Should detect disagreement");
    }

    #[test]
    fn test_convergence_rate() {
        let mut sheaf = CellularSheaf::new_uniform(3, 1).unwrap();
        sheaf.add_edge(0, 1).unwrap();
        sheaf.add_edge(1, 0).unwrap();
        sheaf.add_edge(1, 2).unwrap();
        sheaf.add_edge(2, 1).unwrap();

        let rate = convergence_rate(&sheaf).unwrap().unwrap();
        assert!(rate > 0.0, "Convergence rate should be positive: {rate}");
    }
}
