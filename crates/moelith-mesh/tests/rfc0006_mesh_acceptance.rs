//! Independent zero-mock acceptance tests for RFC-0006 Asymmetric Split-Role Mesh TCP/RPC
//! (`AGENTS.md` §3 & §4).

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::Duration;

use moelith_core::{MoelithError, Result, SliceKind, TileId};
use moelith_mesh::{
    ExpertExecutor, ExpertRpcHeader, MAX_MESH_PAYLOAD_BYTES, MESH_FRAME_HEADER_SIZE,
    MESH_WIRE_MAGIC, MeshClient, MeshFrameHeader, MeshOpcode, MeshWorkerServer,
};

#[derive(Debug)]
struct DeterministicAffineSiluExecutor;

impl ExpertExecutor for DeterministicAffineSiluExecutor {
    fn execute_expert(
        &self,
        tile: TileId,
        batch_k: usize,
        hidden_dim: usize,
        activations: &[f32],
    ) -> Result<Vec<f32>> {
        if batch_k == 0 || hidden_dim == 0 || activations.len() != batch_k * hidden_dim {
            return Err(MoelithError::InvalidArg(
                "executor activation length mismatch".into(),
            ));
        }
        let tile_bias = f32::from(tile.layer_id) * 0.125 - f32::from(tile.expert_id) * 0.0625
            + f32::from(tile.slice_kind) * 0.03125;

        let mut out = Vec::with_capacity(activations.len());
        for t in 0..batch_k {
            let row = &activations[t * hidden_dim..(t + 1) * hidden_dim];
            for (d, &x) in row.iter().enumerate() {
                let scale = 0.75 + 0.015 * ((d % 17) as f32);
                let prev = row[(d + hidden_dim - 1) % hidden_dim];
                let z = x * scale + 0.1 * prev + tile_bias;
                let silu = z / (1.0 + (-z).exp());
                out.push(silu);
            }
        }
        Ok(out)
    }
}

#[test]
fn mesh_frame_header_roundtrip_and_adversarial_rejection() {
    let cases = [
        (
            MeshOpcode::Ping,
            0u16,
            0u32,
            TileId::new(0, 0, SliceKind::Base),
            0u32,
            0u32,
        ),
        (
            MeshOpcode::ExecExpertReq,
            0u16,
            8 * 64 * 4,
            TileId::new(3, 12, SliceKind::Delta),
            8u32,
            64u32,
        ),
        (
            MeshOpcode::ExecExpertResp,
            1u16,
            MAX_MESH_PAYLOAD_BYTES as u32,
            TileId::new(15, 127, SliceKind::Base),
            16u32,
            1024u32,
        ),
    ];

    for (idx, (opcode, flags, payload_len, tile, token_batch_k, hidden_dim)) in
        cases.into_iter().enumerate()
    {
        let hdr = MeshFrameHeader {
            opcode,
            flags,
            payload_len,
            rpc: ExpertRpcHeader {
                request_id: (idx as u64) + 42,
                tile,
                token_batch_k,
                hidden_dim,
            },
        };
        let bytes = hdr.to_bytes();
        assert_eq!(bytes.len(), MESH_FRAME_HEADER_SIZE);
        assert_eq!(&bytes[0..8], &MESH_WIRE_MAGIC);
        let decoded = MeshFrameHeader::from_bytes(&bytes).expect("valid header must round-trip");
        assert_eq!(decoded, hdr);
    }

    let valid_bytes = MeshFrameHeader {
        opcode: MeshOpcode::ExecExpertReq,
        flags: 0,
        payload_len: 256,
        rpc: ExpertRpcHeader {
            request_id: 99,
            tile: TileId::new(1, 2, SliceKind::Base),
            token_batch_k: 1,
            hidden_dim: 64,
        },
    }
    .to_bytes();

    // 1. Bad magic
    let mut bad_magic = valid_bytes;
    bad_magic[0..8].copy_from_slice(b"BADMAGIC");
    assert!(
        matches!(
            MeshFrameHeader::from_bytes(&bad_magic),
            Err(MoelithError::InvalidFormat(_))
        ),
        "bad magic must be rejected with InvalidFormat"
    );

    // 2. Unknown opcode
    let mut bad_opcode = valid_bytes;
    bad_opcode[8..10].copy_from_slice(&99u16.to_le_bytes());
    assert!(
        matches!(
            MeshFrameHeader::from_bytes(&bad_opcode),
            Err(MoelithError::InvalidFormat(_))
        ),
        "unknown opcode must be rejected with InvalidFormat"
    );

    // 3. payload_len > MAX_MESH_PAYLOAD_BYTES
    let mut oversized = valid_bytes;
    let over = (MAX_MESH_PAYLOAD_BYTES as u32) + 1;
    oversized[12..16].copy_from_slice(&over.to_le_bytes());
    assert!(
        matches!(
            MeshFrameHeader::from_bytes(&oversized),
            Err(MoelithError::InvalidFormat(_))
        ),
        "oversized payload_len must be rejected with InvalidFormat"
    );
}

#[test]
fn loopback_tcp_mesh_bit_exact_parity_and_malformed_wire_handling() {
    let executor = Arc::new(DeterministicAffineSiluExecutor);
    let mut server = MeshWorkerServer::bind("127.0.0.1:0", Arc::clone(&executor))
        .expect("bind MeshWorkerServer on loopback");
    let addr = server.local_addr();

    let mut client = MeshClient::connect(addr).expect("connect MeshClient to loopback server");
    client.ping().expect("client.ping() must succeed");

    let hidden_dim = 64usize;
    let batches = [
        (1usize, TileId::new(0, 0, SliceKind::Base)),
        (4usize, TileId::new(0, 3, SliceKind::Delta)),
        (8usize, TileId::new(1, 5, SliceKind::Base)),
        (4usize, TileId::new(1, 2, SliceKind::Delta)),
        (8usize, TileId::new(2, 7, SliceKind::Base)),
    ];

    for (batch_idx, (batch_k, tile)) in batches.into_iter().enumerate() {
        let len = batch_k * hidden_dim;
        let activations: Vec<f32> = (0..len)
            .map(|i| {
                let raw = ((i * 19 + batch_idx * 37) % 101) as f32;
                (raw - 50.0) * 0.05
            })
            .collect();

        let local = executor
            .execute_expert(tile, batch_k, hidden_dim, &activations)
            .expect("local execution must succeed");
        let remote = client
            .execute_expert_remote(tile, batch_k, hidden_dim, &activations)
            .expect("remote TCP execution must succeed");

        assert_eq!(remote.len(), local.len());
        let max_abs_err = remote
            .iter()
            .zip(&local)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_abs_err, 0.0,
            "batch {batch_idx} (k={batch_k}) max_abs_err={max_abs_err} != 0.0"
        );
        for (i, (r, l)) in remote.iter().zip(&local).enumerate() {
            assert_eq!(
                r.to_bits(),
                l.to_bits(),
                "batch {batch_idx} elem {i}: remote bits 0x{:08x} != local bits 0x{:08x}",
                r.to_bits(),
                l.to_bits()
            );
        }
    }

    assert!(
        server.requests_served() >= 6,
        "expected requests_served >= 6 (1 ping + 5 exec), got {}",
        server.requests_served()
    );

    // Adversarial wire test: raw TcpStream sending garbage magic 40-byte frame.
    {
        let mut raw = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
            .expect("connect raw TcpStream");
        raw.set_read_timeout(Some(Duration::from_secs(5)))
            .expect("set read timeout");
        raw.set_write_timeout(Some(Duration::from_secs(5)))
            .expect("set write timeout");

        let mut garbage = [0u8; MESH_FRAME_HEADER_SIZE];
        garbage[0..8].copy_from_slice(b"BAD_WIRE");
        garbage[8..10].copy_from_slice(&3u16.to_le_bytes());
        raw.write_all(&garbage).expect("write garbage 40B frame");
        raw.flush().expect("flush garbage frame");

        let mut resp_hdr_buf = [0u8; MESH_FRAME_HEADER_SIZE];
        raw.read_exact(&mut resp_hdr_buf)
            .expect("server must respond with 40B MeshOpcode::Error header");
        let resp_hdr = MeshFrameHeader::from_bytes(&resp_hdr_buf)
            .expect("error response header must have valid MLTMESH1 framing");
        assert_eq!(resp_hdr.opcode, MeshOpcode::Error);
        let mut err_payload = vec![0u8; resp_hdr.payload_len as usize];
        if !err_payload.is_empty() {
            raw.read_exact(&mut err_payload)
                .expect("read error message payload");
        }
        assert!(
            !err_payload.is_empty(),
            "expected non-empty error description payload"
        );
    }

    // Confirm server remains healthy after adversarial peer disconnected.
    let mut healthy_client =
        MeshClient::connect(addr).expect("server must keep accepting clients after bad frame");
    healthy_client
        .ping()
        .expect("server must answer ping after adversarial frame");

    server.shutdown();
}
