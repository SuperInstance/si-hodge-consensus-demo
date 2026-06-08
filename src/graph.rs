//! Agent graph — simple undirected graph of agents.

pub type AgentId = usize;

/// Simple graph structure for agent relationships.
#[derive(Debug, Clone)]
pub struct AgentGraph {
    pub n: usize,
    /// Adjacency list: edges[i] = list of (neighbor, weight).
    pub edges: Vec<Vec<(usize, f64)>>,
}

impl AgentGraph {
    pub fn new(n: usize) -> Self {
        Self { n, edges: vec![Vec::new(); n] }
    }

    pub fn add_edge(&mut self, a: usize, b: usize, weight: f64) {
        self.edges[a].push((b, weight));
        self.edges[b].push((a, weight));
    }

    /// Build from a disagreement graph's adjacency matrix.
    pub fn from_adjacency(adj: &[Vec<f64>]) -> Self {
        let n = adj.len();
        let mut g = Self::new(n);
        for i in 0..n {
            for j in (i + 1)..n {
                if adj[i][j].abs() > 1e-12 {
                    g.add_edge(i, j, adj[i][j]);
                }
            }
        }
        g
    }

    /// Number of edges.
    pub fn edge_count(&self) -> usize {
        self.edges.iter().map(|e| e.len()).sum::<usize>() / 2
    }

    /// Degree of node i.
    pub fn degree(&self, i: usize) -> usize {
        self.edges[i].len()
    }

    /// Check if edge exists between a and b.
    pub fn has_edge(&self, a: usize, b: usize) -> bool {
        self.edges[a].iter().any(|(n, _)| *n == b)
    }

    /// Get neighbors of node i.
    pub fn neighbors(&self, i: usize) -> Vec<usize> {
        self.edges[i].iter().map(|(n, _)| *n).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_creation() {
        let g = AgentGraph::new(3);
        assert_eq!(g.n, 3);
        assert_eq!(g.edge_count(), 0);
    }

    #[test]
    fn test_add_edge() {
        let mut g = AgentGraph::new(3);
        g.add_edge(0, 1, 1.0);
        assert!(g.has_edge(0, 1));
        assert!(g.has_edge(1, 0));
        assert_eq!(g.edge_count(), 1);
    }

    #[test]
    fn test_from_adjacency() {
        let adj = vec![
            vec![0.0, 1.0, 0.0],
            vec![1.0, 0.0, 1.0],
            vec![0.0, 1.0, 0.0],
        ];
        let g = AgentGraph::from_adjacency(&adj);
        assert_eq!(g.edge_count(), 2);
        assert_eq!(g.degree(0), 1);
        assert_eq!(g.degree(1), 2);
    }

    #[test]
    fn test_neighbors() {
        let mut g = AgentGraph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(0, 2, 1.0);
        let nbrs = g.neighbors(0);
        assert_eq!(nbrs.len(), 2);
        assert!(nbrs.contains(&1));
        assert!(nbrs.contains(&2));
    }
}
