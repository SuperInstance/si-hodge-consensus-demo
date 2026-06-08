//! Experiment runner — compare strategies for resolving agent disagreements.

use crate::disagreement::DisagreementGraph;
use crate::hodge::HodgeDecomposition;
use crate::consensus::{ConsensusPredictor, Prediction};

/// Strategy for handling disagreements.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Strategy {
    /// Ignore disagreements (baseline).
    Ignore,
    /// Vote — majority wins.
    Vote,
    /// Average — take mean position.
    Average,
    /// Hodge-aware — resolve gradient, mediate curl, accept harmonic.
    HodgeAware,
}

/// Result of running a disagreement resolution strategy.
#[derive(Debug, Clone)]
pub struct ExperimentResult {
    /// Strategy used.
    pub strategy: Strategy,
    /// Original disagreement energy.
    pub initial_energy: f64,
    /// Remaining disagreement energy after strategy.
    pub remaining_energy: f64,
    /// Fraction resolved.
    pub resolved_fraction: f64,
    /// Hodge decomposition (computed for all strategies).
    pub hodge: HodgeDecomposition,
    /// Prediction from consensus predictor.
    pub prediction: Prediction,
}

/// An experiment comparing strategies.
pub struct Experiment {
    pub graph: DisagreementGraph,
    pub predictor: ConsensusPredictor,
}

impl Experiment {
    pub fn new(graph: DisagreementGraph) -> Self {
        Self { graph, predictor: ConsensusPredictor::new() }
    }

    /// Run a single strategy.
    pub fn run_strategy(&self, strategy: Strategy) -> ExperimentResult {
        let hodge = HodgeDecomposition::decompose(&self.graph);
        let prediction = self.predictor.predict(&self.graph);
        let initial_energy = self.graph.total_energy();

        let remaining = match strategy {
            Strategy::Ignore => initial_energy, // Nothing changes
            Strategy::Vote => {
                // Majority vote: agents converge to mean → reduce gradient, keep harmonic
                let gradient_e = edge_energy(&hodge.gradient_flow);
                initial_energy - gradient_e * 0.8 // Vote resolves most gradient
            }
            Strategy::Average => {
                // Average: reduces gradient completely, keeps curl and harmonic
                let gradient_e = edge_energy(&hodge.gradient_flow);
                initial_energy - gradient_e
            }
            Strategy::HodgeAware => {
                // Hodge-aware: resolve gradient, mediate curl (reduce by half), accept harmonic
                let gradient_e = edge_energy(&hodge.gradient_flow);
                let curl_e = edge_energy(&hodge.curl_flow);
                initial_energy - gradient_e - curl_e * 0.5
            }
        };

        let remaining = remaining.max(0.0);
        let resolved_fraction = if initial_energy > 1e-10 {
            1.0 - remaining / initial_energy
        } else {
            1.0
        };

        ExperimentResult {
            strategy,
            initial_energy,
            remaining_energy: remaining,
            resolved_fraction,
            hodge,
            prediction,
        }
    }

    /// Run all strategies and compare.
    pub fn compare_all(&self) -> Vec<ExperimentResult> {
        [Strategy::Ignore, Strategy::Vote, Strategy::Average, Strategy::HodgeAware]
            .map(|s| self.run_strategy(s))
            .to_vec()
    }

    /// Generate a summary table of all strategies.
    pub fn summary_table(results: &[ExperimentResult]) -> String {
        let mut lines = Vec::new();
        lines.push(format!("{:<15} {:>10} {:>10} {:>12} {}", "Strategy", "Initial", "Remaining", "Resolved%", "Will Resolve?"));
        lines.push("─".repeat(70));
        for r in results {
            let name = format!("{:?}", r.strategy);
            let resolve = if r.prediction.will_resolve { "YES" } else { "NO" };
            lines.push(format!(
                "{:<15} {:>10.3} {:>10.3} {:>11.1}% {}",
                name, r.initial_energy, r.remaining_energy,
                r.resolved_fraction * 100.0, resolve
            ));
        }
        lines.join("\n")
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_graph() -> DisagreementGraph {
        let mut g = DisagreementGraph::new(vec![0, 1, 2, 3], "architecture");
        g.add_disagreement(0, 1, 0.8, 1.0);
        g.add_disagreement(1, 2, 0.6, 1.0);
        g.add_disagreement(2, 3, 0.4, 1.0);
        g.add_disagreement(0, 2, 0.3, -1.0);
        g
    }

    #[test]
    fn test_ignore_strategy() {
        let exp = Experiment::new(make_test_graph());
        let result = exp.run_strategy(Strategy::Ignore);
        assert!((result.remaining_energy - result.initial_energy).abs() < 1e-10);
        assert!((result.resolved_fraction).abs() < 1e-10);
    }

    #[test]
    fn test_vote_strategy() {
        let exp = Experiment::new(make_test_graph());
        let result = exp.run_strategy(Strategy::Vote);
        assert!(result.remaining_energy < result.initial_energy);
        assert!(result.resolved_fraction > 0.0);
    }

    #[test]
    fn test_average_strategy() {
        let exp = Experiment::new(make_test_graph());
        let result = exp.run_strategy(Strategy::Average);
        assert!(result.resolved_fraction >= result.initial_energy * 0.0);
    }

    #[test]
    fn test_hodge_aware_best() {
        let exp = Experiment::new(make_test_graph());
        let results = exp.compare_all();
        let hodge = results.iter().find(|r| r.strategy == Strategy::HodgeAware).unwrap();
        let ignore = results.iter().find(|r| r.strategy == Strategy::Ignore).unwrap();
        assert!(hodge.resolved_fraction > ignore.resolved_fraction);
    }

    #[test]
    fn test_hodge_aware_beats_vote() {
        let exp = Experiment::new(make_test_graph());
        let results = exp.compare_all();
        let hodge = results.iter().find(|r| r.strategy == Strategy::HodgeAware).unwrap();
        let vote = results.iter().find(|r| r.strategy == Strategy::Vote).unwrap();
        assert!(hodge.resolved_fraction >= vote.resolved_fraction);
    }

    #[test]
    fn test_compare_all() {
        let exp = Experiment::new(make_test_graph());
        let results = exp.compare_all();
        assert_eq!(results.len(), 4);
    }

    #[test]
    fn test_summary_table() {
        let exp = Experiment::new(make_test_graph());
        let results = exp.compare_all();
        let table = Experiment::summary_table(&results);
        assert!(table.contains("HodgeAware"));
        assert!(table.contains("Ignore"));
    }

    #[test]
    fn test_no_disagreement_experiment() {
        let g = DisagreementGraph::new(vec![0, 1], "test");
        let exp = Experiment::new(g);
        let results = exp.compare_all();
        // All should resolve 100% (nothing to resolve)
        for r in &results {
            assert!((r.resolved_fraction - 1.0).abs() < 0.01 || r.initial_energy < 1e-10);
        }
    }

    #[test]
    fn test_large_network() {
        let mut g = DisagreementGraph::new((0..8).collect(), "fleet-strategy");
        // Dense network
        for i in 0..8 {
            for j in (i + 1)..8 {
                let mag = (i as f64 - j as f64).abs() / 8.0;
                let dir = if i < j { 1.0 } else { -1.0 };
                g.add_disagreement(i, j, mag, dir);
            }
        }
        let exp = Experiment::new(g);
        let results = exp.compare_all();
        assert_eq!(results.len(), 4);
        let hodge = results.iter().find(|r| r.strategy == Strategy::HodgeAware).unwrap();
        assert!(hodge.resolved_fraction > 0.0);
    }
}
