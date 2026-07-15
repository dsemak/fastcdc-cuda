#include "cut_common.cuh"

#include <mutex>
#include <stdlib.h>

extern "C" int fastcdc_cuda_speculate_chunk(
    const uint8_t* d_data,
    size_t len,
    FastCdcParams params,
    const uint64_t* d_gear,
    const uint64_t* d_gear_ls,
    Masks masks,
    FastCdcChunk* d_out,
    size_t out_cap,
    size_t* d_out_len);

extern "C" int fastcdc_cuda_chunk_many_device(
    const uint8_t* d_data,
    const uint64_t* d_offsets,
    const uint64_t* d_lengths,
    size_t n_buffers,
    FastCdcParams params,
    const uint64_t* d_gear,
    const uint64_t* d_gear_ls,
    Masks masks,
    FastCdcChunk* d_out,
    const uint64_t* d_out_bases,
    const uint64_t* d_out_caps,
    uint64_t* d_out_counts);

extern "C" int fastcdc_cuda_available(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        return 0;
    }
    return count > 0 ? 1 : 0;
}

/* Grow-only device scratch pool (mutex-guarded). */
struct DevicePool {
    uint8_t* data = nullptr;
    size_t data_cap = 0;
    FastCdcChunk* out = nullptr;
    size_t out_cap = 0;
    size_t* out_len = nullptr;
    uint64_t* gear = nullptr;
    uint64_t* gear_ls = nullptr;
    uint64_t gear_seed = 0;
    bool gear_valid = false;
    uint64_t* offsets = nullptr;
    uint64_t* lengths = nullptr;
    uint64_t* out_bases = nullptr;
    uint64_t* out_caps = nullptr;
    uint64_t* out_counts = nullptr;
    size_t meta_cap = 0;
};

static DevicePool g_pool;
static std::mutex g_pool_mu;

static int pool_ensure_data(size_t n) {
    if (n <= g_pool.data_cap) {
        return FASTCDC_OK;
    }
    if (g_pool.data) {
        cudaFree(g_pool.data);
        g_pool.data = nullptr;
        g_pool.data_cap = 0;
    }
    CUDA_CHECK(cudaMalloc(&g_pool.data, n));
    g_pool.data_cap = n;
    return FASTCDC_OK;
}

static int pool_ensure_out(size_t n) {
    if (n <= g_pool.out_cap) {
        return FASTCDC_OK;
    }
    if (g_pool.out) {
        cudaFree(g_pool.out);
        g_pool.out = nullptr;
        g_pool.out_cap = 0;
    }
    CUDA_CHECK(cudaMalloc(&g_pool.out, n * sizeof(FastCdcChunk)));
    g_pool.out_cap = n;
    return FASTCDC_OK;
}

static int pool_ensure_out_len() {
    if (g_pool.out_len) {
        return FASTCDC_OK;
    }
    CUDA_CHECK(cudaMalloc(&g_pool.out_len, sizeof(size_t)));
    return FASTCDC_OK;
}

static int pool_ensure_gear(uint64_t seed) {
    if (g_pool.gear_valid && g_pool.gear_seed == seed && g_pool.gear && g_pool.gear_ls) {
        return FASTCDC_OK;
    }
    if (!g_pool.gear) {
        CUDA_CHECK(cudaMalloc(&g_pool.gear, 256 * sizeof(uint64_t)));
    }
    if (!g_pool.gear_ls) {
        CUDA_CHECK(cudaMalloc(&g_pool.gear_ls, 256 * sizeof(uint64_t)));
    }
    uint64_t h_gear[256];
    uint64_t h_gear_ls[256];
    apply_seed(seed, h_gear, h_gear_ls);
    CUDA_CHECK(cudaMemcpy(g_pool.gear, h_gear, 256 * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_pool.gear_ls, h_gear_ls, 256 * sizeof(uint64_t), cudaMemcpyHostToDevice));
    g_pool.gear_seed = seed;
    g_pool.gear_valid = true;
    return FASTCDC_OK;
}

static int pool_ensure_meta(size_t n) {
    if (n <= g_pool.meta_cap) {
        return FASTCDC_OK;
    }
    if (g_pool.offsets) {
        cudaFree(g_pool.offsets);
        cudaFree(g_pool.lengths);
        cudaFree(g_pool.out_bases);
        cudaFree(g_pool.out_caps);
        cudaFree(g_pool.out_counts);
        g_pool.offsets = nullptr;
        g_pool.lengths = nullptr;
        g_pool.out_bases = nullptr;
        g_pool.out_caps = nullptr;
        g_pool.out_counts = nullptr;
        g_pool.meta_cap = 0;
    }
    CUDA_CHECK(cudaMalloc(&g_pool.offsets, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&g_pool.lengths, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&g_pool.out_bases, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&g_pool.out_caps, n * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&g_pool.out_counts, n * sizeof(uint64_t)));
    g_pool.meta_cap = n;
    return FASTCDC_OK;
}

extern "C" int fastcdc_cuda_chunk(
    const uint8_t* data,
    size_t len,
    FastCdcParams params,
    FastCdcChunk* out,
    size_t out_cap,
    size_t* out_len) {
    if (!out_len) {
        return FASTCDC_ERR_INVALID_ARG;
    }
    if (!data && len != 0) {
        return FASTCDC_ERR_INVALID_ARG;
    }
    if (params.min_size == 0 || params.avg_size == 0 || params.max_size == 0) {
        return FASTCDC_ERR_INVALID_ARG;
    }
    if (!fastcdc_cuda_available()) {
        return FASTCDC_ERR_NO_DEVICE;
    }

    Masks masks{};
    int rc = compute_masks(params.avg_size, params.norm_level, &masks);
    if (rc != FASTCDC_OK) {
        return rc;
    }

    std::lock_guard<std::mutex> lock(g_pool_mu);

    size_t alloc_len = len > 0 ? len : 1;
    size_t alloc_cap = out_cap > 0 ? out_cap : 1;

    rc = pool_ensure_data(alloc_len);
    if (rc != FASTCDC_OK) {
        return rc;
    }
    if (len > 0) {
        CUDA_CHECK(cudaMemcpy(g_pool.data, data, len, cudaMemcpyHostToDevice));
    }
    rc = pool_ensure_gear(params.seed);
    if (rc != FASTCDC_OK) {
        return rc;
    }
    rc = pool_ensure_out(alloc_cap);
    if (rc != FASTCDC_OK) {
        return rc;
    }
    rc = pool_ensure_out_len();
    if (rc != FASTCDC_OK) {
        return rc;
    }

    rc = fastcdc_cuda_speculate_chunk(
        g_pool.data,
        len,
        params,
        g_pool.gear,
        g_pool.gear_ls,
        masks,
        g_pool.out,
        out_cap,
        g_pool.out_len);
    if (rc != FASTCDC_OK) {
        return rc;
    }

    size_t h_len = 0;
    CUDA_CHECK(cudaMemcpy(&h_len, g_pool.out_len, sizeof(size_t), cudaMemcpyDeviceToHost));
    *out_len = h_len;
    if (h_len > out_cap) {
        return FASTCDC_ERR_OVERFLOW;
    }
    if (out && h_len > 0) {
        CUDA_CHECK(cudaMemcpy(out, g_pool.out, h_len * sizeof(FastCdcChunk), cudaMemcpyDeviceToHost));
    }
    return FASTCDC_OK;
}

extern "C" int fastcdc_cuda_chunk_many(
    const uint8_t* data,
    const uint64_t* offsets,
    const uint64_t* lengths,
    size_t n_buffers,
    FastCdcParams params,
    FastCdcChunk* out,
    size_t out_cap,
    size_t* out_len,
    uint64_t* out_offsets,
    uint64_t* out_counts) {
    if (!out_len || !offsets || !lengths || (n_buffers > 0 && !data)) {
        return FASTCDC_ERR_INVALID_ARG;
    }
    if (!fastcdc_cuda_available()) {
        return FASTCDC_ERR_NO_DEVICE;
    }
    if (n_buffers == 0) {
        *out_len = 0;
        return FASTCDC_OK;
    }
    if (params.min_size == 0 || params.avg_size == 0 || params.max_size == 0) {
        return FASTCDC_ERR_INVALID_ARG;
    }

    Masks masks{};
    int rc = compute_masks(params.avg_size, params.norm_level, &masks);
    if (rc != FASTCDC_OK) {
        return rc;
    }

    std::lock_guard<std::mutex> lock(g_pool_mu);

    size_t total_bytes = 0;
    for (size_t i = 0; i < n_buffers; ++i) {
        size_t end = (size_t)offsets[i] + (size_t)lengths[i];
        if (end > total_bytes) {
            total_bytes = end;
        }
    }

    size_t needed = 0;

    uint64_t* h_bases = (uint64_t*)malloc(n_buffers * sizeof(uint64_t));
    uint64_t* h_caps = (uint64_t*)malloc(n_buffers * sizeof(uint64_t));
    uint64_t* h_counts = (uint64_t*)malloc(n_buffers * sizeof(uint64_t));
    if (!h_bases || !h_caps || !h_counts) {
        free(h_bases);
        free(h_caps);
        free(h_counts);
        return FASTCDC_ERR_CUDA;
    }

    for (size_t i = 0; i < n_buffers; ++i) {
        size_t cap_i = (size_t)lengths[i] / (size_t)params.min_size + 2;
        if (cap_i < 1) {
            cap_i = 1;
        }
        h_bases[i] = (uint64_t)needed;
        h_caps[i] = (uint64_t)cap_i;
        needed += cap_i;
    }

    rc = pool_ensure_data(total_bytes > 0 ? total_bytes : 1);
    if (rc != FASTCDC_OK) {
        free(h_bases);
        free(h_caps);
        free(h_counts);
        return rc;
    }
    if (total_bytes > 0) {
        CUDA_CHECK(cudaMemcpy(g_pool.data, data, total_bytes, cudaMemcpyHostToDevice));
    }
    rc = pool_ensure_gear(params.seed);
    if (rc != FASTCDC_OK) {
        free(h_bases);
        free(h_caps);
        free(h_counts);
        return rc;
    }
    rc = pool_ensure_out(needed > 0 ? needed : 1);
    if (rc != FASTCDC_OK) {
        free(h_bases);
        free(h_caps);
        free(h_counts);
        return rc;
    }
    rc = pool_ensure_meta(n_buffers);
    if (rc != FASTCDC_OK) {
        free(h_bases);
        free(h_caps);
        free(h_counts);
        return rc;
    }

    CUDA_CHECK(cudaMemcpy(g_pool.offsets, offsets, n_buffers * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_pool.lengths, lengths, n_buffers * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_pool.out_bases, h_bases, n_buffers * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_pool.out_caps, h_caps, n_buffers * sizeof(uint64_t), cudaMemcpyHostToDevice));

    rc = fastcdc_cuda_chunk_many_device(
        g_pool.data,
        g_pool.offsets,
        g_pool.lengths,
        n_buffers,
        params,
        g_pool.gear,
        g_pool.gear_ls,
        masks,
        g_pool.out,
        g_pool.out_bases,
        g_pool.out_caps,
        g_pool.out_counts);
    if (rc != FASTCDC_OK) {
        free(h_bases);
        free(h_caps);
        free(h_counts);
        return rc;
    }

    if (cudaMemcpy(h_counts, g_pool.out_counts, n_buffers * sizeof(uint64_t), cudaMemcpyDeviceToHost)
        != cudaSuccess) {
        free(h_bases);
        free(h_caps);
        free(h_counts);
        return FASTCDC_ERR_CUDA;
    }

    size_t total_written = 0;
    bool overflow = false;
    for (size_t i = 0; i < n_buffers; ++i) {
        size_t n = (size_t)h_counts[i];
        if (n > (size_t)h_caps[i]) {
            overflow = true;
        }
        if (out_offsets) {
            out_offsets[i] = total_written;
        }
        if (out_counts) {
            out_counts[i] = n;
        }
        if (!overflow && out && n > 0 && total_written + n <= out_cap) {
            if (cudaMemcpy(
                    out + total_written,
                    g_pool.out + h_bases[i],
                    n * sizeof(FastCdcChunk),
                    cudaMemcpyDeviceToHost)
                != cudaSuccess) {
                free(h_bases);
                free(h_caps);
                free(h_counts);
                return FASTCDC_ERR_CUDA;
            }
        } else if (total_written + n > out_cap) {
            overflow = true;
        }
        total_written += n;
    }

    free(h_bases);
    free(h_caps);
    free(h_counts);

    *out_len = total_written;
    if (overflow || total_written > out_cap) {
        return FASTCDC_ERR_OVERFLOW;
    }
    return FASTCDC_OK;
}
