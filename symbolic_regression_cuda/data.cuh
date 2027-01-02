// The table of data, on the host and in GPU memory.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define SR_CUDA(call)                                                                                   \
    do {                                                                                                \
        const cudaError_t sr_error = (call);                                                            \
        if (sr_error != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "error: %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(sr_error)); \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

namespace sr {

struct HostData {
    int rows = 0, features = 0;
    std::vector<float> x;  // column-major: x[feature * rows + row]
    std::vector<float> y;
};

constexpr int ROW_PADDING = 256;

// The kernels that evaluate formulas keep the whole table in the shared memory of every block.
template <class Kernel> void reserve_shared_memory(Kernel* kernel, size_t bytes) {
    int most;
    SR_CUDA(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    if (bytes > size_t(most)) {
        std::fprintf(stderr,
                     "error: the table is too large for this GPU: it needs %zu bytes of shared memory, %d are there.\n",
                     bytes, most);
        std::exit(1);
    }
    SR_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
}

struct DeviceData {
    int rows, features;
    int stride;      // rows rounded up to a multiple of ROW_PADDING; the padding is zero and never scored
    const float* x;  // x[feature * stride + row]
    const float* y;  // y[row]
};

inline DeviceData upload(const HostData& host) {
    const int stride = (host.rows + ROW_PADDING - 1) / ROW_PADDING * ROW_PADDING;
    DeviceData data{host.rows, host.features, stride, nullptr, nullptr};
    std::vector<float> x(size_t(data.features) * data.stride), y(data.stride);
    for (int f = 0; f < data.features; ++f)
        std::copy_n(host.x.begin() + size_t(f) * host.rows, host.rows, x.begin() + size_t(f) * data.stride);
    std::copy(host.y.begin(), host.y.end(), y.begin());
    float *device_x, *device_y;
    SR_CUDA(cudaMalloc(&device_x, x.size() * sizeof(float)));
    SR_CUDA(cudaMalloc(&device_y, y.size() * sizeof(float)));
    SR_CUDA(cudaMemcpy(device_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    SR_CUDA(cudaMemcpy(device_y, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice));
    data.x = device_x;
    data.y = device_y;
    return data;
}

template <class T> std::vector<T> download(const T* array, size_t n) {
    std::vector<T> host(n);
    SR_CUDA(cudaMemcpy(host.data(), array, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

}  // namespace sr
