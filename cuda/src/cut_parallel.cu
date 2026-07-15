#include "cut_parallel.cuh"

static constexpr int kThreads = 256;

__global__ void k_cut_parallel(
    const uint8_t* data,
    size_t len,
    uint32_t min_size,
    uint32_t avg_size,
    uint32_t max_size,
    Masks masks,
    const uint64_t* gear,
    const uint64_t* gear_ls,
    uint64_t* out_hash,
    uint64_t* out_length) {
    extern __shared__ Affine smem[];
    __shared__ uint64_t sh_gear[256];
    __shared__ uint64_t sh_gear_ls[256];
    load_gear_shared(gear, gear_ls, sh_gear, sh_gear_ls);
    cut_gear_parallel_coop(
        data,
        len,
        min_size,
        avg_size,
        max_size,
        masks,
        sh_gear,
        sh_gear_ls,
        smem,
        out_hash,
        out_length);
}

/*
 * Full-buffer chunking on one cooperative block: sequential cuts, each
 * resolved with the parallel affine-scan cut.
 */
__global__ void k_chunk_parallel(
    const uint8_t* data,
    size_t len,
    uint32_t min_size,
    uint32_t avg_size,
    uint32_t max_size,
    Masks masks,
    const uint64_t* gear,
    const uint64_t* gear_ls,
    FastCdcChunk* out,
    size_t out_cap,
    size_t* out_len) {
    extern __shared__ Affine smem[];
    __shared__ uint64_t sh_gear[256];
    __shared__ uint64_t sh_gear_ls[256];
    __shared__ uint64_t s_hash;
    __shared__ uint64_t s_cut;
    __shared__ size_t s_offset;
    __shared__ size_t s_count;

    load_gear_shared(gear, gear_ls, sh_gear, sh_gear_ls);

    if (threadIdx.x == 0) {
        s_offset = 0;
        s_count = 0;
    }
    __syncthreads();

    while (s_offset < len) {
        size_t offset = s_offset;
        size_t rem = len - offset;

        cut_gear_parallel_coop(
            data + offset,
            rem,
            min_size,
            avg_size,
            max_size,
            masks,
            sh_gear,
            sh_gear_ls,
            smem,
            &s_hash,
            &s_cut);

        if (threadIdx.x == 0) {
            if (s_cut == 0) {
                s_cut = rem;
            }
            if (s_count < out_cap) {
                out[s_count].hash = s_hash;
                out[s_count].offset = offset;
                out[s_count].length = s_cut;
            }
            s_count += 1;
            s_offset = offset + (size_t)s_cut;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        *out_len = s_count;
    }
}

/* One block per independent buffer; writes into a pre-reserved out region. */
__global__ void k_chunk_many_parallel(
    const uint8_t* data,
    const uint64_t* offsets,
    const uint64_t* lengths,
    size_t n_buffers,
    uint32_t min_size,
    uint32_t avg_size,
    uint32_t max_size,
    Masks masks,
    const uint64_t* gear,
    const uint64_t* gear_ls,
    FastCdcChunk* out,
    const uint64_t* out_bases,
    const uint64_t* out_caps,
    uint64_t* out_counts) {
    size_t buf = blockIdx.x;
    if (buf >= n_buffers) {
        return;
    }

    extern __shared__ Affine smem[];
    __shared__ uint64_t sh_gear[256];
    __shared__ uint64_t sh_gear_ls[256];
    __shared__ uint64_t s_hash;
    __shared__ uint64_t s_cut;
    __shared__ size_t s_offset;
    __shared__ size_t s_count;

    load_gear_shared(gear, gear_ls, sh_gear, sh_gear_ls);

    const uint8_t* src = data + offsets[buf];
    size_t len = (size_t)lengths[buf];
    FastCdcChunk* dest = out + out_bases[buf];
    size_t out_cap = (size_t)out_caps[buf];

    if (threadIdx.x == 0) {
        s_offset = 0;
        s_count = 0;
    }
    __syncthreads();

    while (s_offset < len) {
        size_t offset = s_offset;
        size_t rem = len - offset;

        cut_gear_parallel_coop(
            src + offset,
            rem,
            min_size,
            avg_size,
            max_size,
            masks,
            sh_gear,
            sh_gear_ls,
            smem,
            &s_hash,
            &s_cut);

        if (threadIdx.x == 0) {
            if (s_cut == 0) {
                s_cut = rem;
            }
            if (s_count < out_cap) {
                dest[s_count].hash = s_hash;
                dest[s_count].offset = offset;
                dest[s_count].length = s_cut;
            }
            s_count += 1;
            s_offset = offset + (size_t)s_cut;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out_counts[buf] = (uint64_t)s_count;
    }
}

extern "C" int fastcdc_cuda_cut_parallel(
    const uint8_t* data,
    size_t len,
    FastCdcParams params,
    uint64_t* out_hash,
    uint64_t* out_length) {
    if (!data || !out_hash || !out_length || params.min_size == 0) {
        return FASTCDC_ERR_INVALID_ARG;
    }

    Masks masks{};
    int rc = compute_masks(params.avg_size, params.norm_level, &masks);
    if (rc != FASTCDC_OK) {
        return rc;
    }

    uint64_t h_gear[256];
    uint64_t h_gear_ls[256];
    apply_seed(params.seed, h_gear, h_gear_ls);

    uint8_t* d_data = nullptr;
    uint64_t* d_gear = nullptr;
    uint64_t* d_gear_ls = nullptr;
    uint64_t* d_hash = nullptr;
    uint64_t* d_len = nullptr;

    CUDA_CHECK(cudaMalloc(&d_data, len > 0 ? len : 1));
    CUDA_CHECK(cudaMalloc(&d_gear, 256 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_gear_ls, 256 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_hash, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_len, sizeof(uint64_t)));

    if (len > 0) {
        CUDA_CHECK(cudaMemcpy(d_data, data, len, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(d_gear, h_gear, 256 * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gear_ls, h_gear_ls, 256 * sizeof(uint64_t), cudaMemcpyHostToDevice));

    size_t shmem = sizeof(Affine) * (size_t)kThreads;
    k_cut_parallel<<<1, kThreads, shmem>>>(
        d_data,
        len,
        params.min_size,
        params.avg_size,
        params.max_size,
        masks,
        d_gear,
        d_gear_ls,
        d_hash,
        d_len);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(out_hash, d_hash, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_length, d_len, sizeof(uint64_t), cudaMemcpyDeviceToHost));

    cudaFree(d_data);
    cudaFree(d_gear);
    cudaFree(d_gear_ls);
    cudaFree(d_hash);
    cudaFree(d_len);
    return FASTCDC_OK;
}

extern "C" int fastcdc_cuda_speculate_chunk(
    const uint8_t* d_data,
    size_t len,
    FastCdcParams params,
    const uint64_t* d_gear,
    const uint64_t* d_gear_ls,
    Masks masks,
    FastCdcChunk* d_out,
    size_t out_cap,
    size_t* d_out_len) {
    if (len == 0) {
        CUDA_CHECK(cudaMemset(d_out_len, 0, sizeof(size_t)));
        return FASTCDC_OK;
    }

    size_t shmem = sizeof(Affine) * (size_t)kThreads;
    k_chunk_parallel<<<1, kThreads, shmem>>>(
        d_data,
        len,
        params.min_size,
        params.avg_size,
        params.max_size,
        masks,
        d_gear,
        d_gear_ls,
        d_out,
        out_cap,
        d_out_len);
    CUDA_CHECK(cudaDeviceSynchronize());
    return FASTCDC_OK;
}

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
    uint64_t* d_out_counts) {
    if (n_buffers == 0) {
        return FASTCDC_OK;
    }
    size_t shmem = sizeof(Affine) * (size_t)kThreads;
    k_chunk_many_parallel<<<(unsigned)n_buffers, kThreads, shmem>>>(
        d_data,
        d_offsets,
        d_lengths,
        n_buffers,
        params.min_size,
        params.avg_size,
        params.max_size,
        masks,
        d_gear,
        d_gear_ls,
        d_out,
        d_out_bases,
        d_out_caps,
        d_out_counts);
    CUDA_CHECK(cudaDeviceSynchronize());
    return FASTCDC_OK;
}
