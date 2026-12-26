//! Time of the ZK block proof (pearl-gateway's step) for a V4 job with a given K and lottery tile.
//! Usage: cargo run --release --example zk_prove_time -- [K] [H] [W]
use std::time::Instant;

use pearl_blake3::MerkleTree;
use zk_pow::{
    v2::ffi::plain_proof::MatrixMerkleProof,
    v4::api::{
        plain_proof::PlainProofV4,
        prequant::BLOCK_SIZE,
        primitives::{BlockHeader, Hash256, IncompleteBlockHeader, Sides},
        public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant},
        verify::verify_plain_proof,
        zk::Fp8Prover,
    },
};

const HASH: HashId = HashId::Blake3Chunk1024;

fn plane(bytes: &[u8], rows: usize, key: Hash256) -> anyhow::Result<MatrixMerkleProof> {
    let tree = MerkleTree::with_chunk_len(&HASH.pad(bytes), key, HASH.chunk_len())?;
    let leaves: Vec<usize> = (0..HASH.padded_len(bytes.len()) / HASH.chunk_len()).collect();
    Ok(MatrixMerkleProof { proof: tree.get_multileaf_proof(&leaves), row_indices: (0..rows).collect() })
}

fn main() -> anyhow::Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse()).collect::<Result<_, _>>()?;
    let get = |i: usize, default| args.get(i).copied().unwrap_or(default);
    let (k, h, w) = (get(0, 1024), get(1, 16), get(2, 32));
    let parent = BlockHeader::default();
    let header = IncompleteBlockHeader { prev_block: parent.block_hash(), nbits: 0x2100_ffff, ..Default::default() };
    let labelled = |label: &[u8], bytes: &[u8]| *blake3::keyed_hash(blake3::hash(label).as_bytes(), bytes).as_bytes();
    let keys = Sides {
        a: labelled(b"pearl/v4/FP8/key-A", &header.to_bytes()),
        b: labelled(b"pearl/v4/FP8/key-B", &parent.to_bytes()),
    };
    let operand = |rows: usize| OperandParams { num_rows: rows as u32, hash_id: HASH, tile_size: rows as u32 };
    let job = JobParams {
        ancestor_header: parent,
        common: CommonParams { k: k as u32, r: 32, quant: Quant::Fp8E4M3Prequant, device: Device::B200 },
        operands: Sides { a: operand(h), b: operand(w) },
        moe: None,
    };
    let scales = |rows: usize| -> Vec<u8> { (0..rows * k / BLOCK_SIZE).flat_map(|_| 0x3f80u16.to_le_bytes()).collect() };
    let samples: usize = std::env::var("SAMPLES").map_or(Ok(0), |v| v.parse())?;
    let values = |rows: usize, sample: usize| -> Vec<u8> {
        let mut bytes = vec![0; 2 * rows * k];
        blake3::Hasher::new().update(&rows.to_le_bytes()).update(&sample.to_le_bytes()).finalize_xof().fill(&mut bytes);
        bytes.chunks_exact(2).map(|p| ((p[0] & 127) as i16 + (p[1] & 127) as i16 - 127) as i8 as u8).collect()
    };
    let build = |sample: usize| -> anyhow::Result<PlainProofV4> {
        Ok(PlainProofV4 {
            job: job.clone(),
            ancestor_chain: vec![],
            values: Sides { a: plane(&values(h, sample), h, keys.a)?, b: plane(&values(w, sample), w, keys.b)? },
            scales: Sides { a: plane(&scales(h), h, keys.a)?, b: plane(&scales(w), w, keys.b)? },
            moe_witness: None,
        })
    };
    if samples > 0 {
        let mut admitted = 0;
        for sample in 0..samples {
            match verify_plain_proof(&header, &build(sample)?, None) {
                Ok(()) => admitted += 1,
                Err(e) if e.to_string() == "The jackpot is not admissible" => {}
                Err(e) => return Err(e),
            }
        }
        println!("k={k} tile={h}x{w}: admissible {admitted}/{samples}");
        return Ok(());
    }
    let proof = build(0)?;
    let t = Instant::now();
    verify_plain_proof(&header, &proof, None)?;
    println!("k={k} tile={h}x{w}: plain proof {} bytes, verify {:.2} s", proof.to_bytes()?.len(), t.elapsed().as_secs_f64());
    let t = Instant::now();
    let mut prover = Fp8Prover::setup(Device::B200)?;
    println!("prover setup: {:.1} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let (public, zk) = prover.prove(&header, &proof)?;
    println!("zk prove: {:.1} s ({} + {} bytes)", t.elapsed().as_secs_f64(), public.len(), zk.len());
    Ok(())
}
