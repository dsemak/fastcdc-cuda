#include "cut_common.cuh"

__global__ void k_cut_serial(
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
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    cut_gear_serial(
        data, len, min_size, avg_size, max_size, masks, gear, gear_ls, out_hash, out_length);
}

extern "C" int fastcdc_cuda_cut_serial(
    const uint8_t* data,
    size_t len,
    FastCdcParams params,
    uint64_t* out_hash,
    uint64_t* out_length) {
    if (!data || !out_hash || !out_length || params.min_size == 0 || params.avg_size == 0
        || params.max_size == 0) {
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

    CUDA_CHECK(cudaMalloc(&d_data, len));
    CUDA_CHECK(cudaMalloc(&d_gear, 256 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_gear_ls, 256 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_hash, sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_len, sizeof(uint64_t)));

    CUDA_CHECK(cudaMemcpy(d_data, data, len, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gear, h_gear, 256 * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gear_ls, h_gear_ls, 256 * sizeof(uint64_t), cudaMemcpyHostToDevice));

    k_cut_serial<<<1, 1>>>(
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
