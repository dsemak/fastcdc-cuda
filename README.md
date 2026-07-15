# fastcdc-cuda

FastCDC **v2020** content-defined chunking with an optional **CUDA** backend.

Cut points are **bit-exact** with [`fastcdc-rs`](https://github.com/nlfiedler/fastcdc-rs) `v2020` (same GEAR tables, masks, normalized chunking, and 2-byte gear steps).

## Why GPU?

The rolling gear hash is a latency chain, so a single sequential cut does not map to “one thread per byte.” This crate uses:

1. **Parallel single-cut** — affine transform monoid + block scan + find-first inside each cut window  
2. **Multi-cut** — one cooperative block walks the buffer sequentially; each cut uses the parallel scan (bit-exact chain)  
3. **Batch API** — many independent buffers in one session (`chunk_many`)

PCIe H2D often dominates for small inputs; use ≥256 MiB buffers or batch many files for meaningful speedups.
On a single host buffer the cut chain is sequential (bit-exact), so GPU thrpt may still trail a fast CPU core; `chunk_many` can use one block per buffer and scale better.

## Requirements

### CPU-only (default)

- Rust 1.70+  
- Network access to fetch the `fastcdc` crate (dev-dependency for exactness tests)

```powershell
cd c:\Users\sema7\Documents\Projects\fastcdc-cuda
cargo test
cargo run --example v2020 -- --size 16384 path\to\file.bin
```

### CUDA backend

- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) with `nvcc`  
- NVIDIA GPU + driver  
- Windows: Visual Studio Build Tools (`lib.exe` on `PATH` or discoverable via `vswhere`)  
- Set `CUDA_PATH` if `nvcc` is not on `PATH`, e.g.  
  `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6`

```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
cargo test --features cuda
cargo run --features cuda --example v2020 -- --cuda --size 16384 path\to\file.bin
cargo bench --features cuda
```

On Windows, `build.rs` auto-discovers `cl.exe` via `vswhere` and passes `-ccbin` to `nvcc` — you do **not** need a Developer Command Prompt for `cargo build` / `bench`. You still need Visual Studio Build Tools with the C++ workload installed.

Without a toolkit, `--features cuda` fails at build time with a clear message. Without a GPU, the library falls back to the CPU path for `chunk()` / `chunk_many()`, while `chunk_cuda()` returns `NoDevice`.

## Rust API

```rust
use fastcdc_cuda::{FastCdc, Normalization};

let data = std::fs::read("file.bin")?;
let chunker = FastCdc::with_level(4096, 16384, 65535, Normalization::Level1);

// Always-available CPU reference (matches fastcdc-rs)
for c in chunker.chunk_cpu(&data) {
    println!("{} {} {}", c.offset, c.length, c.hash);
}

// CUDA if built with --features cuda and a device is present; else CPU
let chunks = chunker.chunk(&data)?;

// Batch (best GPU occupancy)
let parts: Vec<&[u8]> = vec![&data[..1<<20], &data[1<<20..]];
let many = chunker.chunk_many(&parts)?;
```

## C ABI (`cuda/include/fastcdc.h`)

```c
int fastcdc_cuda_chunk(
    const uint8_t* data, size_t len,
    FastCdcParams params,
    FastCdcChunk* out, size_t out_cap, size_t* out_len);

int fastcdc_cuda_chunk_many(...);
int fastcdc_cuda_cut_serial(...);
int fastcdc_cuda_cut_parallel(...);
int fastcdc_cuda_available(void);
```

## Layout

```
src/           Rust API, CPU reference, affine parallel reference
cuda/include/  C ABI + GEAR/MASK tables
cuda/src/      cut_serial / cut_parallel (single + multi-cut) / api
scripts/       gen_gear_tables.py (regen from fastcdc-rs)
tests/         bit-exact vs fastcdc crate
benches/       criterion throughput
```

Regenerate tables after upstream GEAR/MASK changes:

```powershell
python scripts/gen_gear_tables.py path\to\fastcdc-rs\src\v2020\mod.rs
```

## Verifying against fastcdc-rs

```powershell
cargo test
# with GPU:
cargo test --features cuda
```

Tests cover zeros, random, mixed, text-like data, NC levels 0–3, and non-zero GEAR seeds.

## License

MIT (GEAR/mask tables originate from the FastCDC papers / fastcdc-rs).
