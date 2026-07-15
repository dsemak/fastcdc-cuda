#pragma once

#include "cut_common.cuh"

/*
 * Parallel single-cut via affine gear-hash monoid + find-first.
 *
 * Each thread owns BPT consecutive bytes: compose locally, block-scan the
 * per-thread aggregates, then walk the winning thread's bytes for the exact
 * cut. This cuts __syncthreads traffic vs 1-byte-per-thread tiling.
 *
 * Cooperative: all threads in the block must call together.
 * `smem` must have room for `blockDim.x` Affine entries.
 */

#ifndef FASTCDC_BPT
#define FASTCDC_BPT 32
#endif

struct Affine {
    uint32_t s;
    uint64_t c;
};

__device__ __forceinline__ uint64_t affine_safe_shl(uint64_t x, uint32_t s) {
    return (s >= 64) ? 0ull : (x << s);
}

__device__ __forceinline__ Affine affine_id() {
    return Affine{0, 0};
}

__device__ __forceinline__ Affine affine_compose(Affine a, Affine b) {
    Affine r;
    r.s = a.s + b.s;
    r.c = affine_safe_shl(a.c, b.s) + b.c;
    return r;
}

__device__ __forceinline__ Affine affine_from_byte(
    size_t abs_pos,
    uint8_t b,
    const uint64_t* gear,
    const uint64_t* gear_ls) {
    if ((abs_pos & 1ull) == 0) {
        return Affine{2, gear_ls[b]};
    }
    return Affine{0, gear[b]};
}

__device__ __forceinline__ int mask_match(uint64_t hash, size_t abs_pos, size_t center_pos, Masks masks) {
    if (abs_pos < center_pos) {
        return ((abs_pos & 1ull) == 0) ? ((hash & masks.mask_s_ls) == 0) : ((hash & masks.mask_s) == 0);
    }
    return ((abs_pos & 1ull) == 0) ? ((hash & masks.mask_l_ls) == 0) : ((hash & masks.mask_l) == 0);
}

/* Hillis-Steele inclusive scan (power-of-two padded). */
__device__ __forceinline__ void affine_inclusive_scan(Affine* smem, int n, int tid) {
    for (int offset = 1; offset < n; offset <<= 1) {
        Affine val = affine_id();
        if (tid >= offset && tid < n) {
            val = affine_compose(smem[tid - offset], smem[tid]);
        }
        __syncthreads();
        if (tid >= offset && tid < n) {
            smem[tid] = val;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void load_gear_shared(
    const uint64_t* gear,
    const uint64_t* gear_ls,
    uint64_t* sh_gear,
    uint64_t* sh_gear_ls) {
    int tid = (int)threadIdx.x;
    int step = (int)blockDim.x;
    for (int i = tid; i < 256; i += step) {
        sh_gear[i] = gear[i];
        sh_gear_ls[i] = gear_ls[i];
    }
    __syncthreads();
}

/*
 * Find first cut in `src[0..src_len)`. Thread 0 writes out_hash/out_length
 * when non-null. All threads must participate (block-wide sync).
 *
 * gear/gear_ls should already be in fast memory (shared/constant).
 */
__device__ __forceinline__ void cut_gear_parallel_coop(
    const uint8_t* src,
    size_t src_len,
    uint32_t min_size,
    uint32_t avg_size,
    uint32_t max_size,
    Masks masks,
    const uint64_t* gear,
    const uint64_t* gear_ls,
    Affine* smem,
    uint64_t* out_hash,
    uint64_t* out_length) {
    constexpr int BPT = FASTCDC_BPT;
    const int threads = (int)blockDim.x;
    const int tid = (int)threadIdx.x;
    const size_t tile_bytes = (size_t)threads * (size_t)BPT;

    size_t remaining = src_len;
    if (remaining <= min_size) {
        if (tid == 0) {
            if (out_hash) {
                *out_hash = 0;
            }
            if (out_length) {
                *out_length = remaining;
            }
        }
        __syncthreads();
        return;
    }

    size_t center = avg_size;
    if (remaining > max_size) {
        remaining = max_size;
    } else if (remaining < center) {
        center = remaining;
    }

    /* Serial cut_gear only hashes complete 2-byte steps (index < remaining/2). */
    const size_t start = ((size_t)min_size / 2) * 2;
    const size_t end = (remaining / 2) * 2;
    const size_t n = end > start ? end - start : 0;
    const size_t center_pos = (center / 2) * 2;

    __shared__ int cut_found;
    __shared__ uint64_t cut_hash;
    __shared__ uint64_t cut_len;
    __shared__ Affine cut_prefix;
    __shared__ unsigned int best_packed; /* (tid << 8) | byte_in_thread */

    if (tid == 0) {
        cut_found = 0;
        cut_hash = 0;
        cut_len = remaining;
        cut_prefix = affine_id();
    }
    __syncthreads();

    for (size_t tile_base = 0; tile_base < n; tile_base += tile_bytes) {
        if (cut_found) {
            break;
        }

        size_t bytes_left = n - tile_base;
        size_t bytes_here = bytes_left > tile_bytes ? tile_bytes : bytes_left;
        int active = (int)((bytes_here + (size_t)BPT - 1) / (size_t)BPT);

        /* Per-thread aggregate of up to BPT bytes. */
        Affine mine = affine_id();
        if (tid < active) {
            size_t local_base = start + tile_base + (size_t)tid * (size_t)BPT;
            int nb = BPT;
            size_t end_pos = start + tile_base + bytes_here;
            if (local_base + (size_t)nb > end_pos) {
                nb = (int)(end_pos - local_base);
            }
            for (int i = 0; i < nb; ++i) {
                size_t abs_pos = local_base + (size_t)i;
                mine = affine_compose(mine, affine_from_byte(abs_pos, src[abs_pos], gear, gear_ls));
            }
        }
        smem[tid] = mine;
        __syncthreads();

        affine_inclusive_scan(smem, threads, tid);

        if (tid == 0) {
            best_packed = 0xffffffffu;
        }
        __syncthreads();

        /* Walk each thread's bytes with the correct prefix hash; find local first match. */
        if (tid < active) {
            Affine before = cut_prefix;
            if (tid > 0) {
                before = affine_compose(cut_prefix, smem[tid - 1]);
            }
            size_t local_base = start + tile_base + (size_t)tid * (size_t)BPT;
            int nb = BPT;
            size_t end_pos = start + tile_base + bytes_here;
            if (local_base + (size_t)nb > end_pos) {
                nb = (int)(end_pos - local_base);
            }
            Affine cur = before;
            for (int i = 0; i < nb; ++i) {
                size_t abs_pos = local_base + (size_t)i;
                cur = affine_compose(cur, affine_from_byte(abs_pos, src[abs_pos], gear, gear_ls));
                if (mask_match(cur.c, abs_pos, center_pos, masks)) {
                    unsigned packed = ((unsigned)tid << 8) | (unsigned)i;
                    atomicMin(&best_packed, packed);
                    break;
                }
            }
        }
        __syncthreads();

        if (best_packed != 0xffffffffu) {
            if (tid == 0) {
                unsigned win_tid = best_packed >> 8;
                unsigned win_rel = best_packed & 0xffu;
                Affine before = cut_prefix;
                if (win_tid > 0) {
                    before = affine_compose(cut_prefix, smem[win_tid - 1]);
                }
                size_t local_base = start + tile_base + (size_t)win_tid * (size_t)BPT;
                Affine cur = before;
                for (unsigned i = 0; i <= win_rel; ++i) {
                    size_t abs_pos = local_base + (size_t)i;
                    cur = affine_compose(cur, affine_from_byte(abs_pos, src[abs_pos], gear, gear_ls));
                }
                cut_hash = cur.c;
                cut_len = local_base + (size_t)win_rel;
                cut_found = 1;
            }
            __syncthreads();
            break;
        }

        if (tid == 0) {
            /* Inclusive scan of active threads: last active index = active-1 */
            cut_prefix = affine_compose(cut_prefix, smem[active - 1]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint64_t h = cut_found ? cut_hash : cut_prefix.c;
        uint64_t L = cut_found ? cut_len : remaining;
        if (out_hash) {
            *out_hash = h;
        }
        if (out_length) {
            *out_length = L;
        }
    }
    __syncthreads();
}
