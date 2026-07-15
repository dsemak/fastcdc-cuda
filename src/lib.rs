//! FastCDC v2020 with optional CUDA acceleration.
//!
//! Without the `cuda` feature this crate exposes a CPU reference that is
//! bit-exact with [`fastcdc::v2020`](https://docs.rs/fastcdc). With `cuda`
//! enabled (and a CUDA Toolkit + GPU available), chunking runs on the device
//! via speculative multi-cut and a parallel single-cut kernel.

mod cpu;
mod parallel;
mod tables;

#[cfg(feature = "cuda")]
mod ffi;

pub use cpu::{chunk_cpu, cut_gear};
pub use parallel::cut_gear_parallel;

/// Normalization level for FastCDC (matches fastcdc-rs v2020).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Normalization {
    Level0,
    Level1,
    Level2,
    Level3,
}

impl Normalization {
    pub fn bits(self) -> u32 {
        match self {
            Normalization::Level0 => 0,
            Normalization::Level1 => 1,
            Normalization::Level2 => 2,
            Normalization::Level3 => 3,
        }
    }

    pub fn from_bits(bits: u32) -> Option<Self> {
        match bits {
            0 => Some(Normalization::Level0),
            1 => Some(Normalization::Level1),
            2 => Some(Normalization::Level2),
            3 => Some(Normalization::Level3),
            _ => None,
        }
    }
}

/// A content-defined chunk.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub struct Chunk {
    pub hash: u64,
    pub offset: usize,
    pub length: usize,
}

/// Chunker parameters shared by CPU and CUDA backends.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct FastCdcParams {
    pub min_size: u32,
    pub avg_size: u32,
    pub max_size: u32,
    pub level: Normalization,
    pub seed: u64,
}

impl FastCdcParams {
    pub fn new(min_size: u32, avg_size: u32, max_size: u32) -> Self {
        Self::with_level(min_size, avg_size, max_size, Normalization::Level1)
    }

    pub fn with_level(min_size: u32, avg_size: u32, max_size: u32, level: Normalization) -> Self {
        Self::with_level_and_seed(min_size, avg_size, max_size, level, 0)
    }

    pub fn with_level_and_seed(
        min_size: u32,
        avg_size: u32,
        max_size: u32,
        level: Normalization,
        seed: u64,
    ) -> Self {
        Self {
            min_size,
            avg_size,
            max_size,
            level,
            seed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FastCdcError {
    InvalidArg,
    Cuda,
    Overflow,
    NoDevice,
}

impl std::fmt::Display for FastCdcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FastCdcError::InvalidArg => write!(f, "invalid argument"),
            FastCdcError::Cuda => write!(f, "CUDA runtime error"),
            FastCdcError::Overflow => write!(f, "output buffer overflow"),
            FastCdcError::NoDevice => write!(f, "no CUDA device available"),
        }
    }
}

impl std::error::Error for FastCdcError {}

/// FastCDC chunker. Uses CUDA when built with `--features cuda` and a device
/// is present; otherwise falls back to the CPU reference.
#[derive(Debug, Clone)]
pub struct FastCdc {
    params: FastCdcParams,
}

impl FastCdc {
    pub fn new(min_size: u32, avg_size: u32, max_size: u32) -> Self {
        Self {
            params: FastCdcParams::new(min_size, avg_size, max_size),
        }
    }

    pub fn with_level(min_size: u32, avg_size: u32, max_size: u32, level: Normalization) -> Self {
        Self {
            params: FastCdcParams::with_level(min_size, avg_size, max_size, level),
        }
    }

    pub fn with_level_and_seed(
        min_size: u32,
        avg_size: u32,
        max_size: u32,
        level: Normalization,
        seed: u64,
    ) -> Self {
        Self {
            params: FastCdcParams::with_level_and_seed(min_size, avg_size, max_size, level, seed),
        }
    }

    pub fn params(&self) -> FastCdcParams {
        self.params
    }

    /// Chunk on CPU (always available, bit-exact with fastcdc-rs).
    pub fn chunk_cpu(&self, data: &[u8]) -> Vec<Chunk> {
        chunk_cpu(
            data,
            self.params.min_size,
            self.params.avg_size,
            self.params.max_size,
            self.params.level,
            self.params.seed,
        )
    }

    /// Prefer CUDA when compiled with the feature and a device is available.
    pub fn chunk(&self, data: &[u8]) -> Result<Vec<Chunk>, FastCdcError> {
        #[cfg(feature = "cuda")]
        {
            if ffi::available() {
                return ffi::chunk_cuda(data, self.params);
            }
        }
        Ok(self.chunk_cpu(data))
    }

    /// Explicit CUDA path (errors if feature/device missing).
    #[cfg(feature = "cuda")]
    pub fn chunk_cuda(&self, data: &[u8]) -> Result<Vec<Chunk>, FastCdcError> {
        if !ffi::available() {
            return Err(FastCdcError::NoDevice);
        }
        ffi::chunk_cuda(data, self.params)
    }

    /// Batch-chunk many independent buffers (CUDA when available).
    pub fn chunk_many(&self, buffers: &[&[u8]]) -> Result<Vec<Vec<Chunk>>, FastCdcError> {
        #[cfg(feature = "cuda")]
        {
            if ffi::available() {
                return ffi::chunk_many_cuda(buffers, self.params);
            }
        }
        Ok(buffers.iter().map(|b| self.chunk_cpu(b)).collect())
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_available() -> bool {
        ffi::available()
    }

    #[cfg(not(feature = "cuda"))]
    pub fn cuda_available() -> bool {
        false
    }

    /// Single cut via the serial device kernel (CUDA feature).
    #[cfg(feature = "cuda")]
    pub fn cut_cuda_serial(&self, data: &[u8]) -> Result<(u64, u64), FastCdcError> {
        ffi::cut_serial(data, self.params)
    }

    /// Single cut via the parallel affine-scan kernel (CUDA feature).
    #[cfg(feature = "cuda")]
    pub fn cut_cuda_parallel(&self, data: &[u8]) -> Result<(u64, u64), FastCdcError> {
        ffi::cut_parallel(data, self.params)
    }
}

#[cfg(test)]
mod smoke {
    use super::*;

    #[test]
    fn empty_and_tiny() {
        let c = FastCdc::new(4096, 16384, 65535);
        assert!(c.chunk_cpu(&[]).is_empty());
        let tiny = vec![1u8; 100];
        let chunks = c.chunk_cpu(&tiny);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].length, 100);
        assert_eq!(chunks[0].hash, 0);
    }
}
