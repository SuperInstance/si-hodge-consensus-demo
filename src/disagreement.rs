//! Disagreement representation — how agents disagree on a topic.

use crate::graph::AgentId;

/// A single disagreement between two agents on a topic.
#[derive(Debug, Clone)]
pub struct Disagreement {
    /// Agent holding position A.
    pub agent_a: AgentId,
    /// Agent holding position B.
    pub agent_b: AgentId,
    /// Topic identifier.
    pub topic: String,
    /// Magnitude of disagreement (0 = agree, 1 = maximum).
    pub magnitude: f64,
    /// Direction: positive means A > B, negative means B > A.
    pub direction: f64,
}

impl Disagreement {
    pub fn new(agent_a: AgentId, agent_b: AgentId, topic: &str, magnitude: f64, direction: f64) -> Self {
        Self { agent_a, agent_b, topic: topic.to_string(), magnitude: magnitude.abs(), direction }
    }

    pub fn agree(agent_a: AgentId, agent_b: AgentId, topic: &str) -> Self {
        Self { agent_a, agent_b, topic: topic.to_string(), magnitude: 0.0, direction: 0.0 }
    }

    pub fn is_agreement(&self) -> bool {
        self.magnitude < 1e-10
    }
}

/// A graph of disagreements among agents.
#[derive(Debug, Clone)]
pub struct DisagreementGraph {
    /// All agents in the graph.
    pub agents: Vec<AgentId>,
    /// Weighted adjacency matrix: disagreements[i][j] = magnitude of disagreement between agent i and j.
    /// Signed: positive = i wants more, j wants less.
    pub disagreements: Vec<Vec<f64>>,
    /// Topic label.
    pub topic: String,
}

impl DisagreementGraph {
    pub fn new(agents: Vec<AgentId>, topic: &str) -> Self {
        let n = agents.len();
        Self {
            agents,
            disagreements: vec![vec![0.0; n]; n],
            topic: topic.to_string(),
        }
    }

    pub fn add_disagreement(&mut self, a: AgentId, b: AgentId, magnitude: f64, direction: f64) {
        let i = self.agents.iter().position(|x| x == &a).expect("agent not found");
        let j = self.agents.iter().position(|x| x == &b).expect("agent not found");
        self.disagreements[i][j] = magnitude * direction;
        self.disagreements[j][i] = -magnitude * direction;
    }

    pub fn n(&self) -> usize {
        self.agents.len()
    }

    /// Get the Laplacian matrix L = D - A where D is degree, A is adjacency.
    pub fn laplacian(&self) -> Vec<Vec<f64>> {
        let n = self.n();
        let mut l = vec![vec![0.0; n]; n];
        for i in 0..n {
            let mut degree = 0.0;
            for j in 0..n {
                if i != j {
                    let w = self.disagreements[i][j].abs();
                    l[i][j] = -w;
                    degree += w;
                }
            }
            l[i][i] = degree;
        }
        l
    }

    /// Get the unsigned adjacency matrix.
    pub fn adjacency(&self) -> Vec<Vec<f64>> {
        let n = self.n();
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                a[i][j] = self.disagreements[i][j].abs();
            }
        }
        a
    }

    /// Total disagreement energy (sum of squared magnitudes).
    pub fn total_energy(&self) -> f64 {
        let mut e = 0.0;
        for i in 0..self.n() {
            for j in (i + 1)..self.n() {
                e += self.disagreements[i][j].powi(2);
            }
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disagreement_creation() {
        let d = Disagreement::new(0, 1, "budget", 0.8, 1.0);
        assert_eq!(d.agent_a, 0);
        assert_eq!(d.agent_b, 1);
        assert!((d.magnitude - 0.8).abs() < 1e-10);
    }

    #[test]
    fn test_agreement() {
        let d = Disagreement::agree(0, 1, "budget");
        assert!(d.is_agreement());
    }

    #[test]
    fn test_graph_creation() {
        let g = DisagreementGraph::new(vec![0, 1, 2], "budget");
        assert_eq!(g.n(), 3);
        assert_eq!(g.topic, "budget");
    }

    #[test]
    fn test_graph_add_disagreement() {
        let mut g = DisagreementGraph::new(vec![0, 1, 2], "budget");
        g.add_disagreement(0, 1, 0.5, 1.0);
        assert!((g.disagreements[0][1] - 0.5).abs() < 1e-10);
        assert!((g.disagreements[1][0] - (-0.5)).abs() < 1e-10);
    }

    #[test]
    fn test_laplacian() {
        let mut g = DisagreementGraph::new(vec![0, 1, 2], "test");
        g.add_disagreement(0, 1, 1.0, 1.0);
        g.add_disagreement(1, 2, 1.0, 1.0);
        let l = g.laplacian();
        // Row sums should be 0
        for i in 0..3 {
            let row_sum: f64 = l[i].iter().sum();
            assert!(row_sum.abs() < 1e-10, "Row {} sum = {}", i, row_sum);
        }
        // Diagonal should be positive
        assert!(l[0][0] > 0.0);
        assert!(l[1][1] > 0.0);
    }

    #[test]
    fn test_total_energy() {
        let mut g = DisagreementGraph::new(vec![0, 1], "test");
        g.add_disagreement(0, 1, 0.5, 1.0);
        let e = g.total_energy();
        assert!((e - 0.25).abs() < 1e-10);
    }
}
