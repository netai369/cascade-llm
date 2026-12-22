//! cascade-llm — unified AI gateway with dynamic multi-node routing.
//!
//! Library target so integration tests can exercise the router, registry and
//! state machinery directly; the binary in `main.rs` is a thin bootstrap.

pub mod compliance;
pub mod skill_scanner;
pub mod mcp_gateway;
pub mod mcp_server;
pub mod firewall;
pub mod access;
pub mod anthropic;
pub mod audio;
pub mod audio_bridge;
pub mod auth;
pub mod cascade_features;
pub mod cloaking;
pub mod config;
pub mod crypto;
pub mod db;
pub mod embeddings;
pub mod engine;
pub mod governance;

pub mod guard_handlers;
pub mod guardrails;
pub mod handlers;
pub mod hardware;
pub mod hf;
pub mod intent_routing;
pub mod language;
pub mod local_runtime;
pub mod media;
pub mod notebooks;
pub mod pii;
pub mod provisioner;
pub mod realtime;
pub mod registry;
pub mod router;
pub mod services;
pub mod state;
pub mod tenant_limit;
pub mod types;
pub mod usage;
