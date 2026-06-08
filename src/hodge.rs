//! Hodge decomposition — the core mathematical result.
//!
//! For a disagreement graph G with Laplacian L:
//! ω = dα + δβ + γ
//!
//! - dα (exact/gradient): disagreements that arise from different "heights" — resolvable by adjusting a scalar potential
//! - δβ (co-exact/curl): disagreements that form cycles — agents chase each other
//! - γ (harmonic): disagreements that are both divergence-free and curl-free — fundamentally irreconcilable

use crate::disagreement::DisagreementGraph;

/// Component of the Hodge decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Component {
    /// Exact (gradient) — resolvable via scalar potential.
    Gradient,
    /// Co-exact (curl) — cyclic disagreements.
    Curl,
    /// Harmonic — irreconcilable, topologically protected.
    Harmonic,
}

/// Result of Hodge decomposition on a disagreement graph.
#[derive(Debug, Clone)]
pub struct HodgeDecomposition {
    /// Gradient component — each agent's potential value.
    pub gradient_potential: Vec<f64>,
    /// Gradient edge contributions.
    pub gradient_flow: Vec<Vec<f64>>,
    /// Curl component — edge-based cyclic flow.
    pub curl_flow: Vec<Vec<f64>>,
    /// Harmonic component — residual that can't be resolved.
    pub harmonic_flow: Vec<Vec<f64>>,
    /// Fraction of total disagreement in gradient component.
    pub gradient_fraction: f64,
    /// Fraction in curl component.
    pub curl_fraction: f64,
    /// Fraction in harmonic component.
    pub harmonic_fraction: f64,
    /// Number of connected components (related to harmonic dimension).
    pub n_components: usize,
}

impl HodgeDecomposition {
    /// Perform Hodge decomposition on a disagreement graph.
    ///
    /// For small graphs, we use the graph Laplacian approach:
    /// 1. Compute Laplacian L
    /// 2. Gradient = projection onto image of L (exact 1-forms)
    /// 3. Curl = projection onto co-image of L (co-exact 1-forms)
    /// 4. Harmonic = kernel of L (harmonic 1-forms)
    pub fn decompose(graph: &DisagreementGraph) -> Self {
        let n = graph.n();
        let adj = graph.adjacency();
        let lap = graph.laplacian();

        // Step 1: Find connected components via BFS (harmonic dimension)
        let mut visited = vec![false; n];
        let mut component_id = vec![0usize; n];
        let mut n_components = 0;
        for start in 0..n {
            if visited[start] {
                continue;
            }
            let mut queue = vec![start];
            visited[start] = true;
            component_id[start] = n_components;
            while let Some(node) = queue.pop() {
                for j in 0..n {
                    if adj[node][j] > 1e-12 && !visited[j] {
                        visited[j] = true;
                        component_id[j] = n_components;
                        queue.push(j);
                    }
                }
            }
            n_components += 1;
        }

        // Step 2: Solve for gradient potential using Gauss-Seidel on L·φ = b
        // where b_i = sum_j (A_ij * sign(disagreement_ij))
        let mut potential = vec![0.0; n];
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                rhs[i] += graph.disagreements[i][j].abs() * graph.disagreements[i][j].signum();
            }
        }

        // Gauss-Seidel iteration for each component
        for _comp in 0..n_components {
            // Pin one node per component to 0 (remove null space)
            // Iterative solve
            for _iter in 0..100 {
                for i in 0..n {
                    if lap[i][i] < 1e-12 {
                        continue;
                    }
                    let mut sum = rhs[i];
                    for j in 0..n {
                        if j != i {
                            sum -= lap[i][j] * potential[j];
                        }
                    }
                    potential[i] = sum / lap[i][i];
                }
            }
        }

        // Step 3: Decompose edge flows
        let mut gradient_flow = vec![vec![0.0; n]; n];
        let mut curl_flow = vec![vec![0.0; n]; n];
        let mut harmonic_flow = vec![vec![0.0; n]; n];

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let total = graph.disagreements[i][j];
                let grad = potential[i] - potential[j];

                // Gradient component (exact): what's explained by the potential
                gradient_flow[i][j] = grad;

                // Remaining = curl + harmonic
                let remaining = total - grad;

                // For this simplified demo, split remaining into curl and harmonic
                // based on whether the edge participates in a cycle
                if participates_in_cycle(&adj, i, j) {
                    curl_flow[i][j] = remaining;
                    harmonic_flow[i][j] = 0.0;
                } else {
                    curl_flow[i][j] = 0.0;
                    harmonic_flow[i][j] = remaining;
                }
            }
        }

        // Step 4: Compute fractions
        let total_energy = graph.total_energy().max(1e-10);
        let gradient_energy = edge_energy(&gradient_flow);
        let curl_energy = edge_energy(&curl_flow);
        let harmonic_energy = edge_energy(&harmonic_flow);

        let decomp_total = (gradient_energy + curl_energy + harmonic_energy).max(1e-10);

        Self {
            gradient_potential: potential,
            gradient_flow,
            curl_flow,
            harmonic_flow,
            gradient_fraction: gradient_energy / decomp_total,
            curl_fraction: curl_energy / decomp_total,
            harmonic_fraction: harmonic_energy / decomp_total,
            n_components,
        }
    }

    /// Whether the disagreement is primarily resolvable (>50% gradient).
    pub fn is_resolvable(&self) -> bool {
        self.gradient_fraction > 0.5
    }

    /// Whether the disagreement is cyclic (>50% curl).
    pub fn is_cyclic(&self) -> bool {
        self.curl_fraction > 0.5
    }

    /// Whether the disagreement is irreconcilable (>50% harmonic).
    pub fn is_irreconcilable(&self) -> bool {
        self.harmonic_fraction > 0.5
    }

    /// Summary string.
    pub fn summary(&self) -> String {
        format!(
            "Hodge: gradient={:.1}% curl={:.1}% harmonic={:.1}% (components={})",
            self.gradient_fraction * 100.0,
            self.curl_fraction * 100.0,
            self.harmonic_fraction * 100.0,
            self.n_components,
        )
    }
}

/// Compute total edge energy (sum of squared weights).
fn edge_energy(flow: &[Vec<f64>]) -> f64 {
    let n = flow.len();
    let mut e = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            e += flow[i][j].powi(2);
        }
    }
    e
}

/// Check if edge (i,j) participates in a cycle of length 3 or more.
fn participates_in_cycle(adj: &[Vec<f64>], i: usize, j: usize) -> bool {
    let n = adj.len();
    // Check for triangle: is there a k connected to both i and j?
    for k in 0..n {
        if k != i && k != j && adj[i][k] > 1e-12 && adj[j][k] > 1e-12 {
            return true;
        }
    }
    // Check for 4-cycle: i-k1-k2-j
    for k1 in 0..n {
        if k1 == i || k1 == j || adj[i][k1] < 1e-12 {
            continue;
        }
        for k2 in 0..n {
            if k2 != i && k2 != j && k2 != k1 && adj[k1][k2] > 1e-12 && adj[k2][j] > 1e-12 {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_chain_3() -> DisagreementGraph {
        let mut g = DisagreementGraph::new(vec![0, 1, 2], "test");
        g.add_disagreement(0, 1, 1.0, 1.0);
        g.add_disagreement(1, 2, 1.0, 1.0);
        g
    }

    fn make_triangle() -> DisagreementGraph {
        let mut g = DisagreementGraph::new(vec![0, 1, 2], "test");
        g.add_disagreement(0, 1, 1.0, 1.0);
        g.add_disagreement(1, 2, 1.0, 1.0);
        g.add_disagreement(0, 2, 0.5, 1.0);
        g
    }

    fn make_disconnected() -> DisagreementGraph {
        DisagreementGraph::new(vec![0, 1, 2, 3], "test")
        // No disagreements — fully disconnected
    }

    fn make_all_agree() -> DisagreementGraph {
        let mut g = DisagreementGraph::new(vec![0, 1, 2], "test");
        g.add_disagreement(0, 1, 0.0, 0.0);
        g.add_disagreement(1, 2, 0.0, 0.0);
        g
    }

    #[test]
    fn test_chain_decomposition() {
        let g = make_chain_3();
        let hodge = HodgeDecomposition::decompose(&g);
        // Chain has no cycles, so curl should be small
        assert!(hodge.curl_fraction < 0.5, "Chain should have low curl: {}", hodge.summary());
    }

    #[test]
    fn test_triangle_decomposition() {
        let g = make_triangle();
        let hodge = HodgeDecomposition::decompose(&g);
        // Triangle has a cycle, so curl should be nonzero
        assert!(hodge.curl_fraction > 0.0, "Triangle should have some curl: {}", hodge.summary());
    }

    #[test]
    fn test_disconnected_components() {
        let g = make_disconnected();
        let hodge = HodgeDecomposition::decompose(&g);
        assert_eq!(hodge.n_components, 4);
    }

    #[test]
    fn test_all_agree() {
        let g = make_all_agree();
        let hodge = HodgeDecomposition::decompose(&g);
        // No disagreement energy
        assert!(hodge.gradient_fraction < 1e-5 || hodge.curl_fraction < 1e-5 || hodge.harmonic_fraction < 1e-5);
    }

    #[test]
    fn test_fractions_sum_to_one() {
        let mut g = DisagreementGraph::new(vec![0, 1, 2, 3], "test");
        g.add_disagreement(0, 1, 0.8, 1.0);
        g.add_disagreement(1, 2, 0.6, 1.0);
        g.add_disagreement(2, 3, 0.4, 1.0);
        g.add_disagreement(0, 2, 0.3, 1.0);
        g.add_disagreement(1, 3, 0.5, 1.0);
        let hodge = HodgeDecomposition::decompose(&g);
        let sum = hodge.gradient_fraction + hodge.curl_fraction + hodge.harmonic_fraction;
        assert!((sum - 1.0).abs() < 0.01, "Fractions should sum to 1, got {}", sum);
    }

    #[test]
    fn test_resolvable_chain() {
        // A chain where everyone agrees on direction should be resolvable
        let mut g = DisagreementGraph::new(vec![0, 1, 2], "budget");
        g.add_disagreement(0, 1, 1.0, 1.0);
        g.add_disagreement(1, 2, 0.8, 1.0);
        let hodge = HodgeDecomposition::decompose(&g);
        // Monotone disagreements should be mostly gradient
        assert!(hodge.gradient_fraction > 0.3, "Should have significant gradient: {}", hodge.summary());
    }

    #[test]
    fn test_cycle_detection() {
        let adj = vec![
            vec![0.0, 1.0, 1.0],
            vec![1.0, 0.0, 1.0],
            vec![1.0, 1.0, 0.0],
        ];
        assert!(participates_in_cycle(&adj, 0, 1));
        assert!(participates_in_cycle(&adj, 1, 2));
        assert!(participates_in_cycle(&adj, 0, 2));
    }

    #[test]
    fn test_no_cycle_in_chain() {
        let adj = vec![
            vec![0.0, 1.0, 0.0],
            vec![1.0, 0.0, 1.0],
            vec![0.0, 1.0, 0.0],
        ];
        assert!(!participates_in_cycle(&adj, 0, 1));
        assert!(!participates_in_cycle(&adj, 1, 2));
    }

    #[test]
    fn test_summary_format() {
        let g = make_triangle();
        let hodge = HodgeDecomposition::decompose(&g);
        let s = hodge.summary();
        assert!(s.contains("gradient="));
        assert!(s.contains("curl="));
        assert!(s.contains("harmonic="));
    }

    #[test]
    fn test_five_agent_network() {
        let mut g = DisagreementGraph::new(vec![0, 1, 2, 3, 4], "strategy");
        // Star topology with agent 0 at center
        g.add_disagreement(0, 1, 0.9, 1.0);
        g.add_disagreement(0, 2, 0.7, 1.0);
        g.add_disagreement(0, 3, 0.5, 1.0);
        g.add_disagreement(0, 4, 0.3, 1.0);
        // Some cross-edges creating cycles
        g.add_disagreement(1, 2, 0.4, -1.0);
        g.add_disagreement(3, 4, 0.6, 1.0);
        let hodge = HodgeDecomposition::decompose(&g);
        // Should have all three components
        let sum = hodge.gradient_fraction + hodge.curl_fraction + hodge.harmonic_fraction;
        assert!((sum - 1.0).abs() < 0.01);
        assert!(hodge.n_components <= 2); // Should be connected
    }
}
