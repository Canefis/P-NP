//! V4 (FP8) miner for Pearl Gateway.
//!
//! The work of one attempt is M*N*K MACs. B (N rows) changes only with the parent block. A keeps its codes and
//! gets a fresh nonce in its first 16 codes per attempt: that changes its Merkle root, hence seed A, all of
//! E_A and the whole noisy A', while rehashing one BLAKE3 chunk path. E_A, A' and B' are computed on the
//! GPU (kernels/v4prep.cu, byte-identical to zk-pow) and two attempts are kept in flight, so the GPU does not
//! wait for the CPU. Every hit is verified with zk-pow before it is sent.
use crate::{
    cuda::{self, DevBuf, Event, HostBuf, Stream},
    fp8test,
    kernels::{self, Kernels},
    protocol::{compact_floor, compact_value, PoolJob},
};
use anyhow::{ensure, Result};
use pearl_blake3::{Blake3Hasher, MerkleTree};
use zk_pow::{
    v2::ffi::plain_proof::MatrixMerkleProof,
    v4::api::{
        compute::{bf16_div, bf16_fma, bf16_mul},
        cpu_b::{noise_lines, prepare_rows, BRows, DeviceArithmetic, RANK},
        dtype::{bf16_to_f32, f32_to_bf16, f32_to_fp8_e4m3},
        plain_proof::PlainProofV4,
        prequant::{exact_norms, BLOCK_SIZE},
        primitives::{BlockHeader, Hash256, IncompleteBlockHeader, Sides},
        proof_utils::operand_digest_fp10,
        public_params::{CommonParams, Device, HashId, JobParams, OperandParams, Quant},
        quantization::{MAX_E4M3, NOISE_TARGET_NORM, NORM_FLOOR},
        verify::verify_plain_proof,
    },
};

const H: usize = 16;
const W: usize = 32;
const DEVICE: Device = Device::B200;
const HASH: HashId = HashId::Blake3Chunk1024;
const UNIT_SCALE: u16 = 0x3f80;
const NONCE_CODES: usize = 16;
const HIT_CAPACITY: usize = 4096;
/// Hits read back with the count in the attempt's own stream; more are fetched afterwards.
const HIT_PREFETCH: usize = 63;
/// f780 CTA tile.
const BM: usize = 160;
const BN: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

impl Shape {
    /// `BPM_FP8_SHAPE=M,N,K`, else 10 row blocks and about 70k columns in whole waves of the SMs.
    pub fn for_gpu(sms: usize) -> Result<Self> {
        let shape = match std::env::var("BPM_FP8_SHAPE") {
            Ok(v) => {
                let x = v.split(',').map(|x| x.trim().parse()).collect::<Result<Vec<usize>, _>>()?;
                ensure!(x.len() == 3, "BPM_FP8_SHAPE must be M,N,K");
                Shape { m: x[0], n: x[1], k: x[2] }
            }
            Err(_) => {
                let m = 1600;
                let per_wave = sms / gcd(sms, m / BM);
                Shape { m, n: 272usize.div_ceil(per_wave) * per_wave * BN, k: 4096 }
            }
        };
        ensure!(
            shape.m > 0 && shape.n > 0 && shape.m % BM == 0 && shape.n % BN == 0 && shape.k % 1024 == 0 && (1024..=65536).contains(&shape.k),
            "FP8 shape needs M % {BM} == 0, N % {BN} == 0 and K % 1024 == 0 in 1024..=65536, got {shape:?}"
        );
        ensure!(shape.m / H <= 65536 && shape.n / W <= 65536, "FP8 shape has too many tiles");
        Ok(shape)
    }

    pub fn macs(&self) -> f64 {
        self.m as f64 * self.n as f64 * self.k as f64
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

// Dense transcript, matching zk-pow v4/api/transcript.rs. The upstream
// transcript encoders are crate-private. The verifier derives them independently.
fn labelled(label: &[u8], parts: &[&[u8]]) -> Hash256 {
    let mut h = blake3::Hasher::new_keyed(blake3::hash(label).as_bytes());
    for bytes in parts {
        h.update(bytes);
    }
    *h.finalize().as_bytes()
}

fn params(shape: Shape, parent: BlockHeader) -> JobParams {
    let operand = |rows, size| OperandParams { num_rows: rows as u32, hash_id: HASH, tile_size: size as u32 };
    JobParams {
        ancestor_header: parent,
        common: CommonParams { k: shape.k as u32, r: RANK as u16, quant: Quant::Fp8E4M3Prequant, device: DEVICE },
        operands: Sides { a: operand(shape.m, H), b: operand(shape.n, W) },
        moe: None,
    }
}

/// seed B (`b_seed` = None) or seed A of an operand with the given values and scales roots.
fn operand_seed(shape: Shape, operand: &OperandParams, key: Hash256, b_seed: Option<Hash256>, values_root: Hash256, scales_root: Hash256) -> Hash256 {
    let digest = operand_digest_fp10(&values_root, &scales_root, &key);
    let mut wire = Vec::new();
    if b_seed.is_none() {
        wire.extend((shape.k as u32).to_le_bytes());
        wire.extend((RANK as u16).to_le_bytes());
        wire.extend([Quant::Fp8E4M3Prequant as u8, DEVICE as u8]);
    }
    wire.extend(operand.num_rows.to_le_bytes());
    wire.push(HASH as u8);
    wire.extend(operand.tile_size.to_le_bytes());
    match b_seed {
        Some(b) => labelled(b"pearl/v4/FP8/seed-A", &[&digest, &b, &key, &wire]),
        None => labelled(b"pearl/v4/FP8/seed-B", &[&digest, &key, &wire, &[0, 0]]),
    }
}

/// The E lines of `side` under its own seed, and the F lines of `side` under seed B (column c = line c).
fn e_lines(seed: &Hash256, side: u8, rows: usize) -> Result<Vec<u8>> {
    let mut e = vec![0; rows * RANK];
    noise_lines(&line_key(seed), side, 0, &mut e)?;
    Ok(e)
}

fn f_lines(b_seed: &Hash256, side: u8, k: usize) -> Result<Vec<u8>> {
    let mut f = vec![0; k * RANK];
    noise_lines(&line_key(b_seed), side, 1, &mut f)?;
    Ok(f)
}

/// The normalization of zk-pow's `sample_line` as a table: for each BF16 value the line norm can round to,
/// the E4M3 entry of every raw XOF byte.
struct LineTable {
    base: u16,
    entries: Vec<u8>,
}

impl LineTable {
    fn new() -> Result<Self> {
        // isqrt(32 * 1024) and isqrt(32 * 128^2 * 1024): the range of 32 magnitudes in 1..=128.
        let (lo, hi) = (f32_to_bf16(181.0)?, f32_to_bf16(23170.0)?);
        let numer = f32_to_bf16((NOISE_TARGET_NORM * 32.0) as f32)?;
        let mut entries = Vec::with_capacity((usize::from(hi - lo) + 1) * 256);
        for norm in lo..=hi {
            let scale = bf16_div(numer, norm)?;
            for byte in 0..=255u8 {
                let x = (i32::from(byte & 0x7F) + 1) * if byte >= 128 { -1 } else { 1 };
                entries.push(f32_to_fp8_e4m3(bf16_to_f32(bf16_mul(f32_to_bf16(x as f32)?, scale)?))?);
            }
        }
        Ok(Self { base: lo, entries })
    }
}

fn line_key(seed: &Hash256) -> Hash256 {
    *blake3::keyed_hash(seed, b"pearl/v4/FP8/noise-line").as_bytes()
}

/// Per-row quantization constants: alpha, beta and the strip rewrite's `bound | code << 8`.
#[derive(Clone, Default)]
struct RowParams {
    alpha: Vec<u16>,
    beta: Vec<u16>,
    l2: Vec<u16>,
    strip: Vec<u32>,
}

fn row_params(codes: &[u8], rows: usize, k: usize) -> Result<RowParams> {
    let delta = DEVICE.delta() * (RANK as f64).sqrt();
    let delta_r = f32_to_bf16(delta as f32)?;
    let ratio = f32_to_bf16((delta / NOISE_TARGET_NORM.powi(2)) as f32)?;
    let floor = f32_to_bf16(NORM_FLOOR)?;
    let (g, g_small) = DEVICE.downscale_g();
    let scales = vec![UNIT_SCALE; rows * k / BLOCK_SIZE];
    let mut out = RowParams::default();
    for (rms, peak) in exact_norms(as_i8(codes), &scales, rows, k, BLOCK_SIZE)? {
        let l2 = rms.max(floor);
        let alpha = bf16_div(f32_to_bf16(MAX_E4M3)?, bf16_fma(delta_r, l2, peak.max(floor))?)?;
        let s = bf16_to_f32(alpha) * bf16_to_f32(l2);
        let bound = u32::from(f32_to_fp8_e4m3(if s < 8.0 { g_small } else { g } * s)? & 0x7F);
        let field = ((s.to_bits() >> 23) & 0xFF).wrapping_sub(127 + 9 - 7);
        out.alpha.push(alpha);
        out.beta.push(bf16_mul(bf16_mul(alpha, l2)?, ratio)?);
        out.l2.push(l2);
        out.strip.push(bound | ((((field & 0xF) << 3) | 1) << 8));
    }
    Ok(out)
}

fn row_params_parallel(codes: &[u8], rows: usize, k: usize) -> Result<RowParams> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = rows.div_ceil(threads).max(1);
    let parts: Vec<Result<RowParams>> = std::thread::scope(|s| {
        let handles: Vec<_> = codes.chunks(per * k).map(|c| s.spawn(move || row_params(c, c.len() / k, k))).collect();
        handles.into_iter().map(|h| h.join().expect("norm thread panicked")).collect()
    });
    let mut out = RowParams::default();
    for part in parts {
        let part = part?;
        out.alpha.extend(part.alpha);
        out.beta.extend(part.beta);
        out.l2.extend(part.l2);
        out.strip.extend(part.strip);
    }
    Ok(out)
}

fn as_i8(bytes: &[u8]) -> &[i8] {
    // SAFETY: i8 and u8 have the same size and alignment.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len()) }
}

fn unit_scale_bytes(rows: usize, k: usize) -> Vec<u8> {
    UNIT_SCALE.to_le_bytes().repeat(rows * k / BLOCK_SIZE)
}

fn tree(bytes: &[u8], key: Hash256) -> Result<MerkleTree> {
    MerkleTree::with_chunk_len(&HASH.pad(bytes), key, HASH.chunk_len())
}

/// Random centered triangular int8 codes (the fixtures' distribution).
fn random_codes(len: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0; 2 * len];
    getrandom::getrandom(&mut bytes).map_err(|e| anyhow::anyhow!("FP8 randomness: {e}"))?;
    Ok(bytes.chunks_exact(2).map(|p| (((p[0] & 127) as i16 + (p[1] & 127) as i16 - 127) as i8) as u8).collect())
}

/// Nonce as 16 small codes (-8..=7), so the nonce row keeps the other rows' statistics.
fn nonce_codes(nonce: u64) -> [u8; NONCE_CODES] {
    std::array::from_fn(|i| ((((nonce >> (4 * i)) & 15) as i8) - 8) as u8)
}

/// The values tree of an operand, updatable one chunk at a time.
struct ChunkTree {
    hasher: Blake3Hasher,
    layers: Vec<Vec<Hash256>>,
}

impl ChunkTree {
    const CHUNK: usize = 1024;

    fn new(data: &[u8], key: Hash256) -> Result<Self> {
        ensure!(data.len() > Self::CHUNK && data.len() % Self::CHUNK == 0, "operand must hold several whole chunks");
        let hasher = Blake3Hasher::with_key(key);
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let chunks = data.len() / Self::CHUNK;
        let per = chunks.div_ceil(threads);
        let mut leaves = vec![[0; 32]; chunks];
        std::thread::scope(|s| {
            for (t, (out, part)) in leaves.chunks_mut(per).zip(data.chunks(per * Self::CHUNK)).enumerate() {
                let hasher = &hasher;
                s.spawn(move || {
                    for (i, (cv, chunk)) in out.iter_mut().zip(part.chunks(Self::CHUNK)).enumerate() {
                        *cv = hasher.chunk_cv(chunk, (t * per + i) as u64);
                    }
                });
            }
        });
        let mut layers = vec![leaves];
        while layers.last().unwrap().len() > 2 {
            let next = layers.last().unwrap().chunks(2).map(|p| if p.len() == 2 { hasher.parent_cv(&p[0], &p[1]) } else { p[0] }).collect();
            layers.push(next);
        }
        let last = layers.last().unwrap();
        let root = hasher.root_cv(&last[0], &last[1]);
        layers.push(vec![root]);
        Ok(Self { hasher, layers })
    }

    fn update(&mut self, data: &[u8], chunk: usize) {
        let at = chunk * Self::CHUNK;
        self.layers[0][chunk] = self.hasher.chunk_cv(&data[at..at + Self::CHUNK], chunk as u64);
        let top = self.layers.len() - 1;
        let mut i = chunk;
        for level in 0..top - 1 {
            i /= 2;
            let below = &self.layers[level];
            let cv = if 2 * i + 1 < below.len() { self.hasher.parent_cv(&below[2 * i], &below[2 * i + 1]) } else { below[2 * i] };
            self.layers[level + 1][i] = cv;
        }
        let last = &self.layers[top - 1];
        self.layers[top][0] = self.hasher.root_cv(&last[0], &last[1]);
    }

    fn root(&self) -> Hash256 {
        self.layers.last().unwrap()[0]
    }
}

fn open(tree: &MerkleTree, row_bytes: usize, tile: usize, size: usize) -> MatrixMerkleProof {
    let start = tile * size;
    let leaves: Vec<_> = (start * row_bytes / HASH.chunk_len()..((start + size) * row_bytes).div_ceil(HASH.chunk_len())).collect();
    MatrixMerkleProof { proof: tree.get_multileaf_proof(&leaves), row_indices: (start..start + size).collect() }
}

/// Device buffers of one operand's quantization inputs.
struct PrepInput {
    rows: usize,
    codes: DevBuf,
    e: DevBuf,
    f: DevBuf,
    alpha: DevBuf,
    beta: DevBuf,
    strip: DevBuf,
}

fn f32_bytes(x: &[u16]) -> Vec<u8> {
    x.iter().flat_map(|&v| bf16_to_f32(v).to_le_bytes()).collect()
}

fn u32_bytes(x: &[u32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl PrepInput {
    fn new(codes: &[u8], params: &RowParams, rows: usize, k: usize) -> Result<Self> {
        let p = PrepInput {
            rows,
            codes: DevBuf::new(rows * k)?,
            e: DevBuf::new(rows * RANK)?,
            f: DevBuf::new(k * RANK)?,
            alpha: DevBuf::new(rows * 4)?,
            beta: DevBuf::new(rows * 4)?,
            strip: DevBuf::new(rows * 4)?,
        };
        p.codes.upload(codes)?;
        p.alpha.upload(&f32_bytes(&params.alpha))?;
        p.beta.upload(&f32_bytes(&params.beta))?;
        p.strip.upload(&u32_bytes(&params.strip))?;
        Ok(p)
    }

    /// Quantizes into `out` (rows x K E4M3, row-major).
    fn run(&self, f: &Kernels, k: usize, out: &DevBuf, s: &Stream) -> Result<()> {
        let rc = unsafe {
            (f.v4_prep)(self.codes.p(), self.e.p(), self.f.p(), self.alpha.p(), self.beta.p(), self.strip.p(), out.p(), self.rows as i32, k as i32, s.raw())
        };
        cuda::check_kernel(rc, "kernel v4prep")
    }
}

fn pack(f: &Kernels, src: &DevBuf, dst: &DevBuf, rows: usize, k: usize, is_b: bool, s: &Stream) -> Result<()> {
    let rc = unsafe { (f.f780_pack)(src.p(), dst.p(), rows as i32, k as i32, is_b as i32, s.raw()) };
    cuda::check_kernel(rc, "kernel f780 pack")
}

/// The B side of one parent block.
struct ParentState {
    parent: BlockHeader,
    values: MerkleTree,
    scales: MerkleTree,
    seed: Hash256,
}

struct JobState {
    header: IncompleteBlockHeader,
    params: JobParams,
    bits: u32,
    key_a: Hash256,
    tree: ChunkTree,
    scales: MerkleTree,
}

/// The E lines of an operand, drawn on the GPU.
#[allow(clippy::too_many_arguments)]
fn draw_lines(f: &Kernels, table: &DevBuf, base: u16, seed: &Hash256, side: u8, rows: usize, out: &DevBuf, s: &Stream) -> Result<()> {
    let key = line_key(seed);
    let rc = unsafe { (f.v4_lines)(key.as_ptr().cast(), side.into(), 0, table.p(), base.into(), out.p(), rows as i32, s.raw()) };
    cuda::check_kernel(rc, "kernel v4lines")
}

/// One attempt's device inputs and results; two alternate so the next is queued while one runs.
struct Slot {
    input: PrepInput,
    key: DevBuf,
    hits: DevBuf,
    result: HostBuf,
    done: Event,
    /// Nonce of the attempt in flight.
    pending: Option<u64>,
}

impl Slot {
    fn new(codes: &[u8], params: &RowParams, m: usize, k: usize) -> Result<Self> {
        Ok(Slot {
            input: PrepInput::new(codes, params, m, k)?,
            key: DevBuf::new(32)?,
            hits: DevBuf::filled(4 * (1 + HIT_CAPACITY), 0)?,
            result: HostBuf::new(4 * (1 + HIT_PREFETCH))?,
            done: Event::new()?,
            pending: None,
        })
    }
}

pub struct Miner {
    shape: Shape,
    stream: Stream,
    a_codes: Vec<u8>,
    b_codes: Vec<u8>,
    b: PrepInput,
    slots: [Slot; 2],
    /// The slot whose result is collected next.
    next: usize,
    table: DevBuf,
    table_base: u16,
    quantized: DevBuf,
    pa: DevBuf,
    pb: DevBuf,
    bound: DevBuf,
    nonce: u64,
    parent: Option<ParentState>,
    job: Option<JobState>,
}

impl Miner {
    pub fn new(shape: Shape) -> Result<Self> {
        let Shape { m, n, k } = shape;
        let a_codes = random_codes(m * k)?;
        let b_codes = random_codes(n * k)?;
        let a_params = row_params_parallel(&a_codes, m, k)?;
        let b_params = row_params_parallel(&b_codes, n, k)?;
        let lines = LineTable::new()?;
        let table = DevBuf::new(lines.entries.len())?;
        table.upload(&lines.entries)?;
        let mut nonce = [0u8; 8];
        getrandom::getrandom(&mut nonce).map_err(|e| anyhow::anyhow!("FP8 randomness: {e}"))?;
        Ok(Miner {
            shape,
            stream: Stream::new()?,
            b: PrepInput::new(&b_codes, &b_params, n, k)?,
            slots: [Slot::new(&a_codes, &a_params, m, k)?, Slot::new(&a_codes, &a_params, m, k)?],
            next: 0,
            table,
            table_base: lines.base,
            a_codes,
            b_codes,
            quantized: DevBuf::new(m.max(n) * k)?,
            pa: DevBuf::new(m * k)?,
            pb: DevBuf::new(n * k)?,
            bound: DevBuf::new(32)?,
            nonce: u64::from_le_bytes(nonce),
            parent: None,
            job: None,
        })
    }

    /// Waits for the queued attempts and forgets them.
    fn drain(&mut self) -> Result<()> {
        self.stream.sync()?;
        self.slots.iter_mut().for_each(|s| s.pending = None);
        Ok(())
    }

    fn set_parent(&mut self, parent: BlockHeader) -> Result<()> {
        if self.parent.as_ref().is_some_and(|p| p.parent == parent) {
            return Ok(());
        }
        let Shape { n, k, .. } = self.shape;
        let key = labelled(b"pearl/v4/FP8/key-B", &[&parent.to_bytes()]);
        let values = tree(&self.b_codes, key)?;
        let scales = tree(&unit_scale_bytes(n, k), key)?;
        let operand = params(self.shape, parent).operands.b;
        let seed = operand_seed(self.shape, &operand, key, None, values.root(), scales.root());
        let f = kernels::get()?;
        self.b.f.upload(&f_lines(&seed, 1, k)?)?;
        let f_a = f_lines(&seed, 0, k)?;
        for slot in &self.slots {
            slot.input.f.upload(&f_a)?;
        }
        draw_lines(f, &self.table, self.table_base, &seed, 1, n, &self.b.e, &self.stream)?;
        self.b.run(f, k, &self.quantized, &self.stream)?;
        pack(f, &self.quantized, &self.pb, n, k, true, &self.stream)?;
        self.stream.sync()?;
        self.parent = Some(ParentState { parent, values, scales, seed });
        Ok(())
    }

    /// Prepares a gateway job and returns the compact target its shares are verified against.
    pub fn set_job(&mut self, pool: &PoolJob) -> Result<u32> {
        let header = IncompleteBlockHeader::from_bytes(&pool.header)?;
        let parent = pool.parent.ok_or_else(|| anyhow::anyhow!("missing FP8 parent"))?;
        let params = params(self.shape, parent);
        params.check_ancestry(&header, &[])?;
        self.drain()?;
        self.set_parent(parent)?;
        let bits = compact_floor(pool.raw_target)?;
        let mut bound = [0; 32];
        compact_value(bits).saturating_mul((H * W * self.shape.k).into()).to_little_endian(&mut bound);
        self.bound.upload(&bound)?;
        let key_a = labelled(b"pearl/v4/FP8/key-A", &[&header.to_bytes()]);
        let tree_a = ChunkTree::new(&self.a_codes, key_a)?;
        let scales = tree(&unit_scale_bytes(self.shape.m, self.shape.k), key_a)?;
        self.job = Some(JobState { header, params, bits, key_a, tree: tree_a, scales });
        Ok(bits)
    }

    /// Commits the next nonce into A and queues its E_A, A', ticket search and result copy.
    fn launch(&mut self, slot: usize) -> Result<()> {
        let Shape { m, n, k } = self.shape;
        let (job, parent) = (self.job.as_mut(), self.parent.as_ref());
        let (job, parent) = (job.ok_or_else(|| anyhow::anyhow!("no FP8 job"))?, parent.ok_or_else(|| anyhow::anyhow!("no FP8 parent"))?);
        self.nonce = self.nonce.wrapping_add(1);
        let codes = nonce_codes(self.nonce);
        self.a_codes[..NONCE_CODES].copy_from_slice(&codes);
        job.tree.update(&self.a_codes, 0);
        let seed = operand_seed(self.shape, &job.params.operands.a, job.key_a, Some(parent.seed), job.tree.root(), job.scales.root());
        let row0 = row_params(&self.a_codes[..k], 1, k)?;
        let slot = &mut self.slots[slot];
        slot.input.codes.upload(&codes)?;
        slot.input.alpha.upload(&f32_bytes(&row0.alpha))?;
        slot.input.beta.upload(&f32_bytes(&row0.beta))?;
        slot.input.strip.upload(&u32_bytes(&row0.strip))?;
        slot.key.upload(blake3::keyed_hash(&seed, b"pearl/v4/FP8/jackpot").as_bytes())?;
        let (f, s) = (kernels::get()?, &self.stream);
        draw_lines(f, &self.table, self.table_base, &seed, 0, m, &slot.input.e, s)?;
        slot.input.run(f, k, &self.quantized, s)?;
        pack(f, &self.quantized, &self.pa, m, k, false, s)?;
        s.memset(slot.hits.ptr, 0, 4)?;
        let rc = unsafe {
            (f.f780)(self.pa.p(), self.pb.p(), m as i32, n as i32, k as i32, slot.key.p(), self.bound.p(), slot.hits.p(),
                (slot.hits.ptr + 4) as *mut std::ffi::c_void, HIT_CAPACITY as i32, std::ptr::null_mut(), 0, s.raw(), std::ptr::null_mut())
        };
        cuda::check_kernel(rc, "kernel f780")?;
        s.copy_d2h(slot.result.ptr, slot.hits.ptr, slot.result.bytes)?;
        slot.done.record(s)?;
        slot.pending = Some(self.nonce);
        Ok(())
    }

    /// Waits for the slot's attempt and returns its nonce and hit tiles.
    fn collect(&mut self, slot: usize) -> Result<(u64, Vec<u32>)> {
        let slot = &mut self.slots[slot];
        let nonce = slot.pending.take().ok_or_else(|| anyhow::anyhow!("no FP8 attempt in flight"))?;
        slot.done.sync()?;
        let words = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect() };
        let mut head = words(slot.result.slice());
        let count = head.remove(0) as usize;
        if count <= HIT_PREFETCH {
            head.truncate(count);
            return Ok((nonce, head));
        }
        if count > HIT_CAPACITY {
            eprintln!("fp8: {count} hits in one attempt, only {HIT_CAPACITY} are checked (share target too easy)");
        }
        let mut bytes = vec![0; 4 * (1 + count.min(HIT_CAPACITY))];
        slot.hits.download(&mut bytes)?;
        Ok((nonce, words(&bytes[4..])))
    }

    /// Finishes one attempt of M*N*K MACs and queues the next. `submit(tile, proof, verification_ms)` returns
    /// false to stop.
    pub fn round(&mut self, submit: impl FnMut(u32, Vec<u8>, f64) -> Result<bool>) -> Result<()> {
        let slot = self.next;
        for s in [slot, slot ^ 1] {
            if self.slots[s].pending.is_none() {
                self.launch(s)?;
            }
        }
        let (nonce, hits) = self.collect(slot)?;
        self.launch(slot)?;
        self.next = slot ^ 1;
        if hits.is_empty() {
            return Ok(());
        }
        let current: [u8; NONCE_CODES] = self.a_codes[..NONCE_CODES].try_into().unwrap();
        self.a_codes[..NONCE_CODES].copy_from_slice(&nonce_codes(nonce));
        let result = self.prove(&hits, submit);
        self.a_codes[..NONCE_CODES].copy_from_slice(&current);
        result
    }

    /// Builds and verifies the proofs of the hit tiles of the attempt now in `a_codes`.
    fn prove(&self, hits: &[u32], mut submit: impl FnMut(u32, Vec<u8>, f64) -> Result<bool>) -> Result<()> {
        let Shape { m, n, k } = self.shape;
        let job = self.job.as_ref().unwrap();
        let parent = self.parent.as_ref().unwrap();
        let a_values = tree(&self.a_codes, job.key_a)?;
        let scale_row = 2 * k / BLOCK_SIZE;
        for &hit in hits {
            let (i, j) = ((hit >> 16) as usize, (hit & 65535) as usize);
            ensure!(i < m / H && j < n / W, "invalid FP8 tile");
            let proof = PlainProofV4 {
                job: job.params.clone(),
                ancestor_chain: vec![],
                values: Sides { a: open(&a_values, k, i, H), b: open(&parent.values, k, j, W) },
                scales: Sides { a: open(&job.scales, scale_row, i, H), b: open(&parent.scales, scale_row, j, W) },
                moe_witness: None,
            };
            let start = std::time::Instant::now();
            if let Err(e) = verify_plain_proof(&job.header, &proof, Some(job.bits)) {
                if e.to_string() == "The jackpot is not admissible" {
                    continue;
                }
                return Err(e.context(format!("FP8 GPU hit {i},{j} failed verification")));
            }
            if !submit(hit, proof.to_bytes()?, start.elapsed().as_secs_f64() * 1000.0)? {
                break;
            }
        }
        Ok(())
    }
}

/// zk-pow's B' for the same codes and lines, the reference for the GPU kernel.
fn reference_quantize(codes: &[u8], rows: usize, k: usize, e: &[u8], f: &[u8]) -> Result<Vec<u8>> {
    let p = row_params(codes, rows, k)?;
    let mut ranked = vec![0; f.len()];
    for (i, &x) in f.iter().enumerate() {
        ranked[i % RANK * k + i / RANK] = x;
    }
    let scales = vec![UNIT_SCALE; rows * k / BLOCK_SIZE];
    let input = BRows { codes: as_i8(codes), scales: &scales, alpha: &p.alpha, beta: &p.beta, l2: &p.l2, e_b: e, f_a: &ranked, f_b: &ranked };
    let arithmetic = DeviceArithmetic { window_bits: (DEVICE.fp8_window_bits() + 1) as u16, strip_g: DEVICE.downscale_g() };
    let mut out = vec![0; rows * k];
    prepare_rows(&input, arithmetic, &mut out, &mut vec![0; rows * RANK])?;
    Ok(out)
}

/// Compares the GPU quantizer with zk-pow byte for byte on rows of every magnitude, including zero rows,
/// full-scale codes and all-equal rows. Returns the number of codes checked.
pub fn selftest() -> Result<usize> {
    let (rows, k) = (64, 4096);
    let mut codes = random_codes(rows * k)?;
    codes[..k].fill(0);
    codes[k..2 * k].fill(0x7F);
    codes[2 * k..3 * k].fill(0x80);
    codes[3 * k..4 * k].fill(1);
    codes[4 * k..5 * k].iter_mut().skip(1).for_each(|c| *c = 0);
    for (i, c) in codes[5 * k..6 * k].iter_mut().enumerate() {
        *c = i as u8;
    }
    let mut seed = [0u8; 32];
    getrandom::getrandom(&mut seed).map_err(|e| anyhow::anyhow!("FP8 randomness: {e}"))?;
    let (e, f) = (e_lines(&seed, 0, rows)?, f_lines(&seed, 0, k)?);
    let expected = reference_quantize(&codes, rows, k, &e, &f)?;
    let input = PrepInput::new(&codes, &row_params(&codes, rows, k)?, rows, k)?;
    input.e.upload(&e)?;
    input.f.upload(&f)?;
    let out = DevBuf::new(rows * k)?;
    let stream = Stream::new()?;
    input.run(kernels::get()?, k, &out, &stream)?;
    stream.sync()?;
    let mut got = vec![0; rows * k];
    out.download(&mut got)?;
    let bad = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
    ensure!(bad == 0, "GPU FP8 quantization differs from zk-pow on {bad} of {} codes", rows * k);
    Ok(rows * k)
}

/// Compares the GPU noise lines with zk-pow's for one seed per side.
fn check_lines() -> Result<()> {
    let rows = 4096;
    let lines = LineTable::new()?;
    let table = DevBuf::new(lines.entries.len())?;
    table.upload(&lines.entries)?;
    let out = DevBuf::new(rows * RANK)?;
    let stream = Stream::new()?;
    for side in 0..2 {
        let mut seed = [0u8; 32];
        getrandom::getrandom(&mut seed).map_err(|e| anyhow::anyhow!("FP8 randomness: {e}"))?;
        draw_lines(kernels::get()?, &table, lines.base, &seed, side, rows, &out, &stream)?;
        stream.sync()?;
        let mut got = vec![0; rows * RANK];
        out.download(&mut got)?;
        ensure!(got == e_lines(&seed, side, rows)?, "GPU FP8 noise lines differ from zk-pow");
    }
    Ok(())
}

/// Bit-exact checks of the FP8 kernels on this GPU; run before mining.
pub fn check_gpu() -> Result<()> {
    check_lines()?;
    selftest()?;
    fp8test::verify(kernels::get()?, &Stream::new()?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const M: usize = 160;
    const N: usize = 256;
    const K: usize = 1024;

    #[test]
    fn dense_operands_match_upstream_and_proof_round_trips() -> Result<()> {
        let shape = Shape { m: M, n: N, k: K };
        let parent = BlockHeader::default();
        let header = IncompleteBlockHeader { prev_block: parent.block_hash(), merkle_root: [7; 32], nbits: 0x2100ffff, ..Default::default() };
        let params = params(shape, parent);
        // Recreate the deterministic triangular int8 input of testdata/fp8.
        let mut state = 0x1234_5678_9abc_def1u64 ^ K as u64;
        let mut codes = |rows: usize| -> Vec<u8> {
            (0..rows * K)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (((state & 127) as i16 + ((state >> 16) & 127) as i16 - 127) as i8) as u8
                })
                .collect()
        };
        let a_codes = codes(M);
        let b_codes = codes(N);
        let key_b = labelled(b"pearl/v4/FP8/key-B", &[&parent.to_bytes()]);
        let key_a = labelled(b"pearl/v4/FP8/key-A", &[&header.to_bytes()]);
        let b_values = tree(&b_codes, key_b)?;
        let b_scales = tree(&unit_scale_bytes(N, K), key_b)?;
        let seed_b = operand_seed(shape, &params.operands.b, key_b, None, b_values.root(), b_scales.root());
        let a_values = tree(&a_codes, key_a)?;
        let a_scales = tree(&unit_scale_bytes(M, K), key_a)?;
        let a_tree = ChunkTree::new(&a_codes, key_a)?;
        assert_eq!(a_tree.root(), a_values.root());
        let seed_a = operand_seed(shape, &params.operands.a, key_a, Some(seed_b), a_tree.root(), a_scales.root());
        let a = reference_quantize(&a_codes, M, K, &e_lines(&seed_a, 0, M)?, &f_lines(&seed_b, 0, K)?)?;
        let b = reference_quantize(&b_codes, N, K, &e_lines(&seed_b, 1, N)?, &f_lines(&seed_b, 1, K)?)?;
        assert!(a == include_bytes!("../testdata/fp8/a.bin"));
        assert!(b == include_bytes!("../testdata/fp8/b.e4m3.bin"));
        assert_eq!(blake3::keyed_hash(&seed_a, b"pearl/v4/FP8/jackpot").as_bytes(), include_bytes!("../testdata/fp8/jkey.bin"));
        let proof = PlainProofV4 {
            job: params,
            ancestor_chain: vec![],
            values: Sides { a: open(&a_values, K, 0, H), b: open(&b_values, K, 0, W) },
            scales: Sides { a: open(&a_scales, 2 * K / BLOCK_SIZE, 0, H), b: open(&b_scales, 2 * K / BLOCK_SIZE, 0, W) },
            moe_witness: None,
        };
        let decoded = PlainProofV4::from_bytes(&proof.to_bytes()?)?;
        verify_plain_proof(&header, &decoded, None)?;
        assert!(verify_plain_proof(&header, &decoded, Some(0x1d00ffff)).is_err());
        Ok(())
    }

    #[test]
    fn line_table_matches_zk_pow_noise_lines() -> Result<()> {
        let table = LineTable::new()?;
        for (side, seed) in [(0u8, [5u8; 32]), (1, [9; 32])] {
            let rows = 20_000;
            let expected = e_lines(&seed, side, rows)?;
            for (row, line) in expected.chunks(RANK).enumerate() {
                let mut material = [0u8; 64];
                material[0] = side;
                material[2..6].copy_from_slice(&(row as u32).to_le_bytes());
                let mut x = [0u8; RANK];
                blake3::Hasher::new_keyed(&line_key(&seed)).update(&material).finalize_xof().fill(&mut x);
                let sumsq: u64 = x.iter().map(|&b| u64::from((b & 0x7F) + 1).pow(2)).sum();
                let norm = f32_to_bf16((sumsq * 1024).isqrt() as f32)?;
                let entries = &table.entries[usize::from(norm - table.base) * 256..][..256];
                assert!(x.iter().zip(line).all(|(&b, &e)| entries[usize::from(b)] == e), "line {row}");
            }
        }
        Ok(())
    }

    #[test]
    fn chunk_tree_updates_match_a_full_rebuild() -> Result<()> {
        let key = [3; 32];
        for chunks in [2usize, 3, 5, 8, 13, 1600] {
            let mut data = random_codes(chunks * 1024)?;
            let mut t = ChunkTree::new(&data, key)?;
            assert_eq!(t.root(), tree(&data, key)?.root());
            for chunk in [0, chunks / 2, chunks - 1] {
                data[chunk * 1024 + 7] ^= 0x5a;
                t.update(&data, chunk);
                assert_eq!(t.root(), tree(&data, key)?.root(), "{chunks} chunks, chunk {chunk}");
            }
        }
        Ok(())
    }
}
