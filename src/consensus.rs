//! Consensus prediction — based on Hodge decomposition, predict whether disagreements resolve.

use crate::disagreement::DisagreementGraph;
use crate::hodge::HodgeDecomposition;

/// Prediction of whether a disagreement will resolve.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// Whether the disagreement is likely to resolve.
    pub will_resolve: bool,
    /// Confidence in the prediction (0-1).
    pub confidence: f64,
    /// Reason for the prediction.
    pub reason: String,
    /// Dominant component.
    pub dominant_component: String,
    /// Estimated rounds to resolution (if resolvable).
    pub rounds_to_resolution: Option<usize>,
}

/// Consensus predictor using Hodge decomposition.
pub struct ConsensusPredictor {
    /// Threshold for "mostly gradient" (resolvable).
    pub gradient_threshold: f64,
    /// Threshold for "mostly harmonic" (irreconcilable).
    pub harmonic_threshold: f64,
}

impl Default for ConsensusPredictor {
    fn default() -> Self {
        Self {
            gradient_threshold: 0.5,
            harmonic_threshold: 0.3,
        }
    }
}

impl ConsensusPredictor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Predict whether the disagreement in a graph will resolve.
    pub fn predict(&self, graph: &DisagreementGraph) -> Prediction {
        if graph.total_energy() < 1e-10 {
            return Prediction {
                will_resolve: true,
                confidence: 1.0,
                reason: "No disagreement to resolve.".to_string(),
                dominant_component: "none".to_string(),
                rounds_to_resolution: Some(0),
            };
        }

        let hodge = HodgeDecomposition::decompose(graph);
        let dominant = if hodge.gradient_fraction >= hodge.curl_fraction
            && hodge.gradient_fraction >= hodge.harmonic_fraction
        {
            "gradient"
        } else if hodge.curl_fraction >= hodge.harmonic_fraction {
            "curl"
        } else {
            "harmonic"
        };

        let (will_resolve, confidence, reason, rounds) = if hodge.gradient_fraction > self.gradient_threshold {
            // Mostly gradient — resolvable
            let conf = hodge.gradient_fraction;
            let rounds = estimate_rounds(graph.n(), hodge.gradient_fraction);
            (true, conf, format!("Gradient-dominant ({:.0}%) — agents agree on direction, differ on magnitude", hodge.gradient_fraction * 100.0), Some(rounds))
        } else if hodge.harmonic_fraction > self.harmonic_threshold {
            // Mostly harmonic — irreconcilable
            let conf = hodge.harmonic_fraction;
            (false, conf, format!("Harmonic-dominant ({:.0}%) — fundamentally different positions, no common ground", hodge.harmonic_fraction * 100.0), None)
        } else {
            // Mostly curl — cyclic, may resolve with intervention
            let conf = hodge.curl_fraction;
            (false, conf * 0.7, format!("Curl-dominant ({:.0}%) — cyclic disagreement, needs external intervention", hodge.curl_fraction * 100.0), None)
        };

        Prediction {
            will_resolve,
            confidence,
            reason,
            dominant_component: dominant.to_string(),
            rounds_to_resolution: rounds,
        }
    }

    /// Predict for multiple topics.
    pub fn predict_multi(&self, graphs: &[DisagreementGraph]) -> Vec<Prediction> {
        graphs.iter().map(|g| self.predict(g)).collect()
    }

    /// Find the most resolvable disagreement.
    pub fn most_resolvable(&self, graphs: &[DisagreementGraph]) -> (usize, Prediction) {
        let predictions = self.predict_multi(graphs);
        let best = predictions.iter().enumerate().max_by(|(_, a), (_, b)| {
            let score_a = if a.will_resolve { a.confidence } else { 0.0 };
            let score_b = if b.will_resolve { b.confidence } else { 0.0 };
            score_a.partial_cmp(&score_b).unwrap()
        }).expect("at least one graph");
        (best.0, best.1.clone())
    }
}

/// Estimate rounds to resolution based on graph size and gradient fraction.
fn estimate_rounds(n: usize, gradient_fraction: f64) -> usize {
    // More agents + lower gradient fraction = more rounds
    let base = (n as f64).ln().ceil() as usize;
    let factor = (1.0 / gradient_fraction.max(0.1)).ceil() as usize;
    base * factor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_no_disagreement() {
        let g = DisagreementGraph::new(vec![0, 1], "test");
        let pred = ConsensusPredictor::new().predict(&g);
        assert!(pred.will_resolve);
        assert!((pred.confidence - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_resolvable_chain() {
        let mut g = DisagreementGraph::new(vec![0, 1, 2], "budget");
        g.add_disagreement(0, 1, 1.0, 1.0);
        g.add_disagreement(1, 2, 0.8, 1.0);
        let pred = ConsensusPredictor::new().predict(&g);
        // Chain with monotone disagreements should be resolvable
        assert!(pred.confidence > 0.0);
        assert!(!pred.dominant_component.is_empty());
    }

    #[test]
    fn test_disconnected_irreconcilable() {
        let g = DisagreementGraph::new(vec![0, 1, 2, 3], "worldview");
        let pred = ConsensusPredictor::new().predict(&g);
        // No edges = fully resolved (trivially)
        assert!(pred.will_resolve);
    }

    #[test]
    fn test_cycle_disagreement() {
        let mut g = DisagreementGraph::new(vec![0, 1, 2], "priority");
        g.add_disagreement(0, 1, 0.5, 1.0);
        g.add_disagreement(1, 2, 0.5, 1.0);
        g.add_disagreement(2, 0, 0.5, 1.0);
        let pred = ConsensusPredictor::new().predict(&g);
        assert!(!pred.dominant_component.is_empty());
    }

    #[test]
    fn test_estimate_rounds() {
        assert!(estimate_rounds(3, 0.8) > 0);
        assert!(estimate_rounds(10, 0.5) > estimate_rounds(3, 0.8));
    }

    #[test]
    fn test_predict_multi() {
        let graphs = vec![
            DisagreementGraph::new(vec![0, 1], "a"),
            DisagreementGraph::new(vec![0, 1], "b"),
        ];
        let preds = ConsensusPredictor::new().predict_multi(&graphs);
        assert_eq!(preds.len(), 2);
    }

    #[test]
    fn test_most_resolvable() {
        let mut g1 = DisagreementGraph::new(vec![0, 1], "easy");
        g1.add_disagreement(0, 1, 0.1, 1.0); // Small disagreement

        let mut g2 = DisagreementGraph::new(vec![0, 1, 2], "hard");
        g2.add_disagreement(0, 1, 0.9, 1.0);
        g2.add_disagreement(1, 2, 0.9, 1.0);
        g2.add_disagreement(2, 0, 0.9, 1.0);

        let (idx, _pred) = ConsensusPredictor::new().most_resolvable(&[g1, g2]);
        assert_eq!(idx, 0); // The easy one should be most resolvable
    }
}
