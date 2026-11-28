//! Compute engine of Semantic Atlas.
pub mod consensus;
pub mod detmath;
pub mod graph;
pub mod leiden;
pub mod partition;
pub mod physics;
pub mod physics3d;
pub mod projection;
pub mod quality;
pub mod rng;

// Graph and vector measures (see docs/METRICS.md).
pub mod centrality;
pub mod connected;
pub mod hubness;
pub mod knn;
pub mod measure;
pub mod roles;
pub mod silhouette;
pub mod similarity;
pub mod structure;
