use sheaf_agents::*;

fn path(n: usize) -> CellularSheaf {
    let mut s = CellularSheaf::new_uniform(n, 1).unwrap();
    for i in 1..n {
        s.add_edge(i - 1, i).unwrap();
    }
    s
}

#[test]
fn a_path_has_one_global_section_and_no_h1() {
    let lap = SheafLaplacian::from_sheaf(&path(5)).unwrap();
    let text = format!("{:?}", Cohomology::compute(&lap));
    assert!(text.contains("h0_dimension: 1, h1_dimension: 0"), "{text}");
}

#[test]
fn one_edge_eigenvalues() {
    let lap = SheafLaplacian::from_sheaf(&path(2)).unwrap();
    let text = format!("{:?}", Cohomology::compute(&lap));
    let ev = text.split("eigenvalues: [").nth(1).unwrap();
    let ev: Vec<f64> = ev[..ev.find(']').unwrap()]
        .split(", ")
        .map(|x| x.parse().unwrap())
        .collect();
    assert!(ev[0].abs() < 1e-9 && (ev[1] - 2.0).abs() < 1e-9, "{ev:?}");
}

#[test]
fn an_unstable_step_is_an_error() {
    assert!(synchronize(&path(5), &[1.0, 0.0, 0.0, 0.0, 0.0], 1.0, 100, 1e-6).is_err());
}

#[test]
fn a_tiny_step_is_not_convergence() {
    let r = synchronize(&path(2), &[0.0, 1.0], 1e-6, 100, 1e-3).unwrap();
    assert!(!r.converged, "energy {}", r.final_energy);
}

#[test]
fn unequal_stalks_need_a_map() {
    let mut s = CellularSheaf::new(vec![1, 2]).unwrap();
    assert!(s.add_edge(0, 1).is_err());
}
