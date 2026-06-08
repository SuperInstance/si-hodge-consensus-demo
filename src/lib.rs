//! # si-hodge-consensus-demo
//!
//! Proof of concept: Hodge decomposition for agent disagreements.
//!
//! **The key insight:** Agent disagreements decompose into three orthogonal components:
//! - **Gradient (exact):** Resolvable disagreements — agents agree on direction, differ on magnitude
//! - **Curl (co-exact):** Cyclic disagreements — agents chase each other in circles
//! - **Harmonic (harmonic):** Irreconcilable disagreements — fundamentally different worldviews
//!
//! This is the Hodge decomposition: ω = dα + δβ + γ
//! where dα is exact (gradient), δβ is co-exact (curl), and γ is harmonic (divergence-free + curl-free).

mod disagreement;
mod graph;
mod hodge;
mod consensus;
mod experiment;

pub use disagreement::{Disagreement, DisagreementGraph};
pub use graph::{AgentGraph, AgentId};
pub use hodge::{HodgeDecomposition, Component};
pub use consensus::{ConsensusPredictor, Prediction};
pub use experiment::{Experiment, Strategy, ExperimentResult};
