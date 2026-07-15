#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FastCdcChunk {
    uint64_t hash;
    uint64_t offset;
    uint64_t length;
} FastCdcChunk;

typedef struct FastCdcParams {
    uint32_t min_size;
    uint32_t avg_size;
    uint32_t max_size;
    uint32_t norm_level; /* 0..3 */
    uint64_t seed;
} FastCdcParams;

/* Error codes */
enum {
    FASTCDC_OK = 0,
    FASTCDC_ERR_INVALID_ARG = 1,
    FASTCDC_ERR_CUDA = 2,
    FASTCDC_ERR_OVERFLOW = 3,
    FASTCDC_ERR_NO_DEVICE = 4
};

/*
 * Chunk an entire host buffer on the GPU.
 * Cuts are resolved sequentially in one cooperative block via parallel
 * affine-scan single-cut (bit-exact with fastcdc-rs v2020).
 *
 * out_cap is the capacity of `out` in number of FastCdcChunk entries.
 * On success *out_len is the number of chunks written.
 * Returns FASTCDC_ERR_OVERFLOW if out_cap is too small (*out_len set to needed).
 */
int fastcdc_cuda_chunk(
    const uint8_t* data,
    size_t len,
    FastCdcParams params,
    FastCdcChunk* out,
    size_t out_cap,
    size_t* out_len);

/*
 * Chunk many independent buffers in one device session (batch API).
 * `offsets[i]` / `lengths[i]` describe buffer i inside the concatenated `data`.
 * `out_offsets[i]` is the starting index in `out` for buffer i's chunks;
 * `out_counts[i]` is the number of chunks for buffer i.
 */
int fastcdc_cuda_chunk_many(
    const uint8_t* data,
    const uint64_t* offsets,
    const uint64_t* lengths,
    size_t n_buffers,
    FastCdcParams params,
    FastCdcChunk* out,
    size_t out_cap,
    size_t* out_len,
    uint64_t* out_offsets,
    uint64_t* out_counts);

/* Find a single cut starting at byte 0 of `data` (length `len`). */
int fastcdc_cuda_cut_serial(
    const uint8_t* data,
    size_t len,
    FastCdcParams params,
    uint64_t* out_hash,
    uint64_t* out_length);

int fastcdc_cuda_cut_parallel(
    const uint8_t* data,
    size_t len,
    FastCdcParams params,
    uint64_t* out_hash,
    uint64_t* out_length);

/* 1 if a CUDA device is available, 0 otherwise. */
int fastcdc_cuda_available(void);

#ifdef __cplusplus
}
#endif
