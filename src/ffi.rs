//! FFI bindings to the CUDA native library (feature = "cuda").

use crate::{Chunk, FastCdcError, FastCdcParams, Normalization};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CChunk {
    pub hash: u64,
    pub offset: u64,
    pub length: u64,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CParams {
    pub min_size: u32,
    pub avg_size: u32,
    pub max_size: u32,
    pub norm_level: u32,
    pub seed: u64,
}

impl From<FastCdcParams> for CParams {
    fn from(p: FastCdcParams) -> Self {
        Self {
            min_size: p.min_size,
            avg_size: p.avg_size,
            max_size: p.max_size,
            norm_level: p.level.bits(),
            seed: p.seed,
        }
    }
}

extern "C" {
    fn fastcdc_cuda_available() -> i32;
    fn fastcdc_cuda_chunk(
        data: *const u8,
        len: usize,
        params: CParams,
        out: *mut CChunk,
        out_cap: usize,
        out_len: *mut usize,
    ) -> i32;
    fn fastcdc_cuda_chunk_many(
        data: *const u8,
        offsets: *const u64,
        lengths: *const u64,
        n_buffers: usize,
        params: CParams,
        out: *mut CChunk,
        out_cap: usize,
        out_len: *mut usize,
        out_offsets: *mut u64,
        out_counts: *mut u64,
    ) -> i32;
    fn fastcdc_cuda_cut_serial(
        data: *const u8,
        len: usize,
        params: CParams,
        out_hash: *mut u64,
        out_length: *mut u64,
    ) -> i32;
    fn fastcdc_cuda_cut_parallel(
        data: *const u8,
        len: usize,
        params: CParams,
        out_hash: *mut u64,
        out_length: *mut u64,
    ) -> i32;
}

fn map_err(code: i32) -> Result<(), FastCdcError> {
    match code {
        0 => Ok(()),
        1 => Err(FastCdcError::InvalidArg),
        2 => Err(FastCdcError::Cuda),
        3 => Err(FastCdcError::Overflow),
        4 => Err(FastCdcError::NoDevice),
        _ => Err(FastCdcError::Cuda),
    }
}

pub fn available() -> bool {
    unsafe { fastcdc_cuda_available() != 0 }
}

pub fn chunk_cuda(data: &[u8], params: FastCdcParams) -> Result<Vec<Chunk>, FastCdcError> {
    let cparams = CParams::from(params);
    // Worst case: every min_size bytes is a chunk (+1)
    let mut cap = data.len() / (params.min_size.max(1) as usize) + 2;
    if cap < 4 {
        cap = 4;
    }
    loop {
        let mut buf = vec![
            CChunk {
                hash: 0,
                offset: 0,
                length: 0
            };
            cap
        ];
        let mut out_len = 0usize;
        let rc = unsafe {
            fastcdc_cuda_chunk(
                data.as_ptr(),
                data.len(),
                cparams,
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len,
            )
        };
        if rc == 3 {
            cap = out_len.max(cap.saturating_mul(2));
            continue;
        }
        map_err(rc)?;
        return Ok(buf
            .into_iter()
            .take(out_len)
            .map(|c| Chunk {
                hash: c.hash,
                offset: c.offset as usize,
                length: c.length as usize,
            })
            .collect());
    }
}

pub fn chunk_many_cuda(
    buffers: &[&[u8]],
    params: FastCdcParams,
) -> Result<Vec<Vec<Chunk>>, FastCdcError> {
    if buffers.is_empty() {
        return Ok(Vec::new());
    }
    let mut flat = Vec::new();
    let mut offsets = Vec::with_capacity(buffers.len());
    let mut lengths = Vec::with_capacity(buffers.len());
    for b in buffers {
        offsets.push(flat.len() as u64);
        lengths.push(b.len() as u64);
        flat.extend_from_slice(b);
    }

    let cparams = CParams::from(params);
    let mut cap: usize = buffers
        .iter()
        .map(|b| b.len() / (params.min_size.max(1) as usize) + 2)
        .sum();
    if cap < 8 {
        cap = 8;
    }

    loop {
        let mut buf = vec![
            CChunk {
                hash: 0,
                offset: 0,
                length: 0
            };
            cap
        ];
        let mut out_len = 0usize;
        let mut out_offsets = vec![0u64; buffers.len()];
        let mut out_counts = vec![0u64; buffers.len()];
        let rc = unsafe {
            fastcdc_cuda_chunk_many(
                flat.as_ptr(),
                offsets.as_ptr(),
                lengths.as_ptr(),
                buffers.len(),
                cparams,
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len,
                out_offsets.as_mut_ptr(),
                out_counts.as_mut_ptr(),
            )
        };
        if rc == 3 {
            cap = out_len.max(cap.saturating_mul(2));
            continue;
        }
        map_err(rc)?;

        let mut result = Vec::with_capacity(buffers.len());
        for i in 0..buffers.len() {
            let start = out_offsets[i] as usize;
            let n = out_counts[i] as usize;
            let chunks = buf[start..start + n]
                .iter()
                .map(|c| Chunk {
                    hash: c.hash,
                    offset: c.offset as usize,
                    length: c.length as usize,
                })
                .collect();
            result.push(chunks);
        }
        return Ok(result);
    }
}

pub fn cut_serial(data: &[u8], params: FastCdcParams) -> Result<(u64, u64), FastCdcError> {
    let mut hash = 0u64;
    let mut length = 0u64;
    let rc = unsafe {
        fastcdc_cuda_cut_serial(
            data.as_ptr(),
            data.len(),
            CParams::from(params),
            &mut hash,
            &mut length,
        )
    };
    map_err(rc)?;
    Ok((hash, length))
}

pub fn cut_parallel(data: &[u8], params: FastCdcParams) -> Result<(u64, u64), FastCdcError> {
    let mut hash = 0u64;
    let mut length = 0u64;
    let rc = unsafe {
        fastcdc_cuda_cut_parallel(
            data.as_ptr(),
            data.len(),
            CParams::from(params),
            &mut hash,
            &mut length,
        )
    };
    map_err(rc)?;
    Ok((hash, length))
}

#[allow(dead_code)]
pub fn level_bits(level: Normalization) -> u32 {
    level.bits()
}
