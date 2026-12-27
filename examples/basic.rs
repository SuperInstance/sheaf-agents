fn main() {
    use sheaf_agents::*;

    // Create a sheaf on 4 agents, each with 2D state
    let mut sheaf = CellularSheaf::new_uniform(4, 2).unwrap();
    sheaf.add_edge(0, 1).unwrap();
    sheaf.add_edge(1, 2).unwrap();
    sheaf.add_edge(2, 3).unwrap();

    // Compute sheaf Laplacian
    let lap = SheafLaplacian::from_sheaf(&sheaf).unwrap();

    // Compute cohomology
    let cohom = Cohomology::compute(&lap).unwrap();
    println!("H⁰ dimension: {}", cohom.h0_dimension);

    // Synchronize agents
    let initial = vec![1.0, 0.0, -1.0, 0.0, 0.5, 0.0, -0.5, 0.0];
    let _result = synchronize(&sheaf, &initial, 0.1, 1000, 1e-4).unwrap();
}
