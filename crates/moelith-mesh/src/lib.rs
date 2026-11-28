//! Asymmetric split-role mesh protocol (RFC-0006: discrete GPU coordinator + Apple Silicon peer).

pub mod rpc;

use moelith_core::TileId;
pub use rpc::{
    ExpertExecutor, MAX_MESH_PAYLOAD_BYTES, MESH_FRAME_HEADER_SIZE, MESH_WIRE_MAGIC, MeshClient,
    MeshFrameHeader, MeshOpcode, MeshWorkerServer,
};

/// Role assigned to a node inside an asymmetric Moelith cluster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshRole {
    /// Discrete GPU node: owns dense attention, draft tree, vision/flow heads, and hot experts.
    CoordinatorGpu,
    /// High-RAM / Apple Silicon unified-memory node: owns warm routed expert banks.
    WarmExpertBank,
}

/// Wire frame header for pipelined remote expert execution over 10GbE / Thunderbolt / RDMA.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertRpcHeader {
    pub request_id: u64,
    pub tile: TileId,
    pub token_batch_k: u32,
    pub hidden_dim: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_header_has_stable_fixed_size() {
        assert_eq!(core::mem::size_of::<ExpertRpcHeader>(), 24);
    }
}
