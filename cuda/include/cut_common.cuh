#pragma once

#include "gear_tables.h"
#include "fastcdc.h"

#include <cuda_runtime.h>
#include <math.h>

struct GearTables {
    const uint64_t* gear;
    const uint64_t* gear_ls;
};

struct Masks {
    uint64_t mask_s;
    uint64_t mask_l;
    uint64_t mask_s_ls;
    uint64_t mask_l_ls;
};

/* Host-only: GEAR/MASK tables live in host static storage (gear_tables.h). */
__host__ inline int logarithm2_round(uint32_t value) {
    /* Match fastcdc-rs: (value as f64).log2().round() as u32 */
    if (value == 0) {
        return 0;
    }
    double v = (double)value;
    double lg = log(v) / log(2.0);
    return (int)(lg + 0.5);
}

__host__ inline int compute_masks(uint32_t avg_size, uint32_t norm_level, Masks* out) {
    if (norm_level > 3) {
        return FASTCDC_ERR_INVALID_ARG;
    }
    int bits = logarithm2_round(avg_size);
    int hi = bits + (int)norm_level;
    int lo = bits - (int)norm_level;
    if (hi < 0 || hi >= 26 || lo < 0 || lo >= 26) {
        return FASTCDC_ERR_INVALID_ARG;
    }
    out->mask_s = FASTCDC_MASKS[hi];
    out->mask_l = FASTCDC_MASKS[lo];
    out->mask_s_ls = out->mask_s << 1;
    out->mask_l_ls = out->mask_l << 1;
    return FASTCDC_OK;
}

__host__ inline void apply_seed(uint64_t seed, uint64_t* gear, uint64_t* gear_ls) {
    for (int i = 0; i < 256; ++i) {
        gear[i] = FASTCDC_GEAR[i];
        gear_ls[i] = FASTCDC_GEAR_LS[i];
    }
    if (seed != 0) {
        uint64_t seed_ls = seed << 1;
        for (int i = 0; i < 256; ++i) {
            gear[i] ^= seed;
            gear_ls[i] ^= seed_ls;
        }
    }
}

/*
 * Device/host serial cut — bit-exact with fastcdc-rs v2020::cut_gear_arr.
 * Returns (hash, length) where length is the cut offset within `src`.
 */
__host__ __device__ inline void cut_gear_serial(
    const uint8_t* src,
    size_t src_len,
    uint32_t min_size,
    uint32_t avg_size,
    uint32_t max_size,
    Masks masks,
    const uint64_t* gear,
    const uint64_t* gear_ls,
    uint64_t* out_hash,
    uint64_t* out_length) {
    size_t remaining = src_len;
    if (remaining <= min_size) {
        *out_hash = 0;
        *out_length = remaining;
        return;
    }
    size_t center = avg_size;
    if (remaining > max_size) {
        remaining = max_size;
    } else if (remaining < center) {
        center = remaining;
    }

    size_t limit1 = center / 2;
    size_t limit2 = remaining / 2;
    size_t index = min_size / 2;
    uint64_t hash = 0;

    while (index < limit1) {
        size_t a = index * 2;
        hash = (hash << 2) + gear_ls[src[a]];
        if ((hash & masks.mask_s_ls) == 0) {
            *out_hash = hash;
            *out_length = a;
            return;
        }
        hash = hash + gear[src[a + 1]];
        if ((hash & masks.mask_s) == 0) {
            *out_hash = hash;
            *out_length = a + 1;
            return;
        }
        index += 1;
    }
    while (index < limit2) {
        size_t a = index * 2;
        hash = (hash << 2) + gear_ls[src[a]];
        if ((hash & masks.mask_l_ls) == 0) {
            *out_hash = hash;
            *out_length = a;
            return;
        }
        hash = hash + gear[src[a + 1]];
        if ((hash & masks.mask_l) == 0) {
            *out_hash = hash;
            *out_length = a + 1;
            return;
        }
        index += 1;
    }
    *out_hash = hash;
    *out_length = remaining;
}

#ifndef CUDA_CHECK
#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t _err = (call);                                                \
        if (_err != cudaSuccess) {                                                \
            return FASTCDC_ERR_CUDA;                                              \
        }                                                                         \
    } while (0)
#endif
