//! The Gemma 4 model family (groundhog-1, docs/GROUNDHOG.md, docs/G0.md), selected by `config.json`'s
//! `model_type: gemma4`:
//! - [`config`]: the checkpoint's config (refuses what G0 does not implement) and its profile;
//! - [`weights`]: device weights (bf16 attention/router/norms, NVFP4 dense MLP and experts, tied embedding);
//! - [`forward`]: the packed-tree forward as a [`StepGraph`](crate::engine::graph::StepGraph) of [`ops::G4Op`]s and
//!   the shared GEMM ops; [`kernels`]: their launches (`crate::kernels::gemma4`) and the MoE;
//! - [`engine`]: the [`DecisionEngine`](crate::contract::DecisionEngine);
//! - [`cpu_ref`]: an f32 CPU reference for tests; [`testmodel`]: a tiny random checkpoint writer for tests.

pub mod config;
pub mod cpu_ref;
pub mod engine;
pub mod forward;
pub mod kernels;
pub mod ops;
pub mod testmodel;
pub mod weights;
