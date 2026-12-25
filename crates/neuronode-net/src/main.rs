//! Minimal CLI runner for the `neuronode-net` P2P networking daemon.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use libp2p::Multiaddr;
use neuronode_net::{InMemoryTensorStore, MockWorkerBridge, NodeConfig, identity, spawn_node};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    name = "neuronode-net",
    version,
    about = "NeuroNode decentralized DiLoCo P2P networking daemon"
)]
struct Cli {
    /// Optional path to a TOML configuration file.
    #[arg(short, long)]
    config: Option<PathBuf>,

    /// UDP/TCP port to listen on (overrides default/config listen_addrs when passed).
    #[arg(short, long)]
    port: Option<u16>,

    /// Bootstrap peer multiaddress (must include /p2p/<peer_id>). Can be repeated.
    #[arg(short, long)]
    bootstrap: Vec<Multiaddr>,

    /// Maximum upload bandwidth for tensor transfers in Mbps (0 = unlimited).
    #[arg(long)]
    max_upload_mbps: Option<f64>,

    /// Maximum download bandwidth for tensor transfers in Mbps (0 = unlimited).
    #[arg(long)]
    max_download_mbps: Option<f64>,

    /// Path to persistent Ed25519 identity keypair file.
    #[arg(long)]
    identity: Option<PathBuf>,

    /// Swarm namespace used for GossipSub topics and Kademlia DHT protocol.
    #[arg(long)]
    network_id: Option<String>,

    /// Enable Circuit Relay v2 server mode (for publicly reachable relay nodes).
    #[arg(long)]
    relay_server: bool,

    /// Allow multiple connections/peers from loopback (127.0.0.0/8, ::1) for local testing.
    #[arg(long)]
    allow_loopback_bypass: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("neuronode_net=info,libp2p=warn"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cli = Cli::parse();

    let mut config = match cli.config {
        Some(path) => NodeConfig::from_toml_file(path)?,
        None => NodeConfig::with_port(cli.port.unwrap_or(neuronode_net::config::DEFAULT_PORT)),
    };

    if let Some(port) = cli.port {
        config.listen_addrs = NodeConfig::with_port(port).listen_addrs;
    }
    if !cli.bootstrap.is_empty() {
        config.bootstrap_peers.extend(cli.bootstrap);
    }
    if let Some(up) = cli.max_upload_mbps {
        config.bandwidth.max_upload_mbps = up;
    }
    if let Some(down) = cli.max_download_mbps {
        config.bandwidth.max_download_mbps = down;
    }
    if let Some(identity_path) = cli.identity {
        config.identity_path = identity_path;
    }
    if let Some(network_id) = cli.network_id {
        config.network_id = network_id;
    }
    if cli.relay_server {
        config.enable_relay_server = true;
    }
    if cli.allow_loopback_bypass {
        config.security.allow_loopback_subnet_bypass = true;
    }

    config.validate()?;

    let keypair = identity::load_or_generate(&config.identity_path)?;
    let worker = Arc::new(MockWorkerBridge::new());
    let store = Arc::new(InMemoryTensorStore::new());
    let node = spawn_node(keypair, config, worker, store)?;

    tracing::info!(
        peer_id = %node.handle.local_peer_id(),
        "neuronode-net daemon running; press Ctrl+C to stop"
    );

    tokio::signal::ctrl_c().await?;
    tracing::info!("received Ctrl+C, shutting down");
    let _ = node.handle.shutdown().await;
    let _ = node.task.await;
    Ok(())
}
