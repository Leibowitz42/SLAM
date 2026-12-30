#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include "gpu_preprocess.h"
#include <iostream>
#include <algorithm>
#include <cstring>

/**
 * Fused CUDA kernel: Resize(bilinear) + LetterBox + BGR->RGB + Normalize + HWC->CHW
 */
__global__ void preprocessKernel(
    const uint8_t* __restrict__ src,
    float*         __restrict__ dst,
    int src_width, int src_height, int src_step,
    int dst_width, int dst_height,
    float ratio,
    float pad_w,
    float pad_h
)
{
    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x >= dst_width || dst_y >= dst_height)
        return;

    const int dst_area = dst_width * dst_height;

    float src_xf = ((float)dst_x - pad_w) / ratio;
    float src_yf = ((float)dst_y - pad_h) / ratio;

    if (src_xf < -0.5f || src_xf >= (float)src_width - 0.5f ||
        src_yf < -0.5f || src_yf >= (float)src_height - 0.5f)
    {
        const float pad_val = 114.0f / 255.0f;
        dst[0 * dst_area + dst_y * dst_width + dst_x] = pad_val;
        dst[1 * dst_area + dst_y * dst_width + dst_x] = pad_val;
        dst[2 * dst_area + dst_y * dst_width + dst_x] = pad_val;
        return;
    }

    int x0 = (int)floorf(src_xf);
    int y0 = (int)floorf(src_yf);
    int x1 = x0 + 1;
    int y1 = y0 + 1;

    x0 = max(0, min(x0, src_width - 1));
    y0 = max(0, min(y0, src_height - 1));
    x1 = max(0, min(x1, src_width - 1));
    y1 = max(0, min(y1, src_height - 1));

    float dx = src_xf - floorf(src_xf);
    float dy = src_yf - floorf(src_yf);

    float w00 = (1.0f - dx) * (1.0f - dy);
    float w01 = dx * (1.0f - dy);
    float w10 = (1.0f - dx) * dy;
    float w11 = dx * dy;

    const uint8_t* p00 = src + y0 * src_step + x0 * 3;
    const uint8_t* p01 = src + y0 * src_step + x1 * 3;
    const uint8_t* p10 = src + y1 * src_step + x0 * 3;
    const uint8_t* p11 = src + y1 * src_step + x1 * 3;

    float b = (w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0]) / 255.0f;
    float g = (w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1]) / 255.0f;
    float r = (w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2]) / 255.0f;

    int pixel_idx = dst_y * dst_width + dst_x;
    dst[0 * dst_area + pixel_idx] = r;
    dst[1 * dst_area + pixel_idx] = g;
    dst[2 * dst_area + pixel_idx] = b;
}

/**
 * Stage 1 (160x160 proto space): coalesced single-tap decode + priority composite.
 * Matches YOLOv8 GetMask2 cropping geometry with 48x fewer global loads than
 * full-resolution 640x480 4-tap bilinear sampling.
 */
__global__ void protoDecodeKernel(
    const float* __restrict__ d_protos,
    int seg_c, int seg_h, int seg_w,
    int dst_width, int dst_height,
    float ratio, float pad_w, float pad_h,
    float logit_th,
    const GpuMaskInstance* __restrict__ d_instances,
    int num_instances,
    uint8_t* __restrict__ d_proto_mask
)
{
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= seg_w || py >= seg_h)
        return;

    const float sx = (float)seg_w / (float)dst_width;
    const float sy = (float)seg_h / (float)dst_height;

    bool any_cover = false;
    for (int k = 0; k < num_instances; ++k) {
        const GpuMaskInstance& inst = d_instances[k];
        int rx1 = (int)floorf(((float)inst.x1 * ratio + pad_w) * sx);
        int ry1 = (int)floorf(((float)inst.y1 * ratio + pad_h) * sy);
        int rx2 = (int)ceilf(((float)inst.x2 * ratio + pad_w) * sx);
        int ry2 = (int)ceilf(((float)inst.y2 * ratio + pad_h) * sy);
        rx1 = max(0, min(rx1, seg_w - 1));
        ry1 = max(0, min(ry1, seg_h - 1));
        rx2 = max(rx1 + 1, min(rx2, seg_w));
        ry2 = max(ry1 + 1, min(ry2, seg_h));
        if (px >= rx1 && px < rx2 && py >= ry1 && py < ry2) {
            any_cover = true;
            break;
        }
    }

    const int p_idx = py * seg_w + px;
    if (!any_cover) {
        d_proto_mask[p_idx] = 0;
        return;
    }

    const int plane = seg_h * seg_w;
    float pv[32];
    const int c_lim = (seg_c < 32) ? seg_c : 32;
    #pragma unroll
    for (int c = 0; c < 32; ++c) {
        pv[c] = (c < c_lim) ? d_protos[c * plane + p_idx] : 0.0f;
    }

    uint8_t out_label = 0;
    for (int k = 0; k < num_instances; ++k) {
        const GpuMaskInstance& inst = d_instances[k];
        if (out_label == 255 && inst.label != 255)
            continue;
        int rx1 = (int)floorf(((float)inst.x1 * ratio + pad_w) * sx);
        int ry1 = (int)floorf(((float)inst.y1 * ratio + pad_h) * sy);
        int rx2 = (int)ceilf(((float)inst.x2 * ratio + pad_w) * sx);
        int ry2 = (int)ceilf(((float)inst.y2 * ratio + pad_h) * sy);
        rx1 = max(0, min(rx1, seg_w - 1));
        ry1 = max(0, min(ry1, seg_h - 1));
        rx2 = max(rx1 + 1, min(rx2, seg_w));
        ry2 = max(ry1 + 1, min(ry2, seg_h));
        if (px < rx1 || px >= rx2 || py < ry1 || py >= ry2)
            continue;

        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            dot = fmaf(inst.coeffs[c], pv[c], dot);
        }
        if (dot > logit_th) {
            out_label = (uint8_t)inst.label;
            if (out_label == 255)
                break; // Absolute dynamic overrides candidate IDs
        }
    }

    d_proto_mask[p_idx] = out_label;
}

/**
 * Stage 2 (640x480 full res): fused nearest upsample + 5x5 MORPH_RECT erosion
 * reading ONLY the 25.6 KB L1/L2-resident uint8 prototype mask.
 */
__global__ void upsampleAndErode5x5Kernel(
    const uint8_t* __restrict__ d_proto_mask,
    int seg_h, int seg_w,
    int src_width, int src_height,
    int dst_width, int dst_height,
    float ratio, float pad_w, float pad_h,
    int do_erode_5x5,
    uint8_t* __restrict__ d_out_mask
)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ix >= src_width || iy >= src_height)
        return;

    const float sx = (float)seg_w / (float)dst_width;
    const float sy = (float)seg_h / (float)dst_height;

    if (!do_erode_5x5) {
        int px = (int)floorf(((float)ix * ratio + pad_w) * sx);
        int py = (int)floorf(((float)iy * ratio + pad_h) * sy);
        px = max(0, min(px, seg_w - 1));
        py = max(0, min(py, seg_h - 1));
        d_out_mask[iy * src_width + ix] = d_proto_mask[py * seg_w + px];
        return;
    }

    const int ix0 = max(0, ix - 2);
    const int ix1 = min(src_width - 1, ix + 2);
    const int iy0 = max(0, iy - 2);
    const int iy1 = min(src_height - 1, iy + 2);

    int px0 = max(0, min((int)floorf(((float)ix0 * ratio + pad_w) * sx), seg_w - 1));
    int px1 = max(0, min((int)floorf(((float)ix1 * ratio + pad_w) * sx), seg_w - 1));
    int py0 = max(0, min((int)floorf(((float)iy0 * ratio + pad_h) * sy), seg_h - 1));
    int py1 = max(0, min((int)floorf(((float)iy1 * ratio + pad_h) * sy), seg_h - 1));

    uint8_t min_v = 255;
    for (int py = py0; py <= py1; ++py) {
        const uint8_t* row = d_proto_mask + py * seg_w;
        for (int px = px0; px <= px1; ++px) {
            uint8_t v = row[px];
            if (v < min_v) min_v = v;
        }
    }
    d_out_mask[iy * src_width + ix] = min_v;
}

void gpuPreprocessInit(GpuPreprocessContext& ctx,
                       int max_width, int max_height,
                       int net_width, int net_height)
{
    ctx.dst_width = net_width;
    ctx.dst_height = net_height;
    ctx.max_src_bytes = (size_t)max_width * max_height * 3;

    uint8_t* d_src_ptr = nullptr;
    cudaMalloc(&d_src_ptr, ctx.max_src_bytes);
    ctx.d_src = d_src_ptr;

    size_t dst_bytes = (size_t)3 * net_width * net_height * sizeof(float);
    float* d_dst_ptr = nullptr;
    cudaMalloc(&d_dst_ptr, dst_bytes);
    ctx.d_dst = d_dst_ptr;

    cudaStream_t cuda_stream;
    cudaStreamCreate(&cuda_stream);
    ctx.stream = cuda_stream;

    std::cout << "[GPU Preprocess] Initialized: max_src=" << max_width << "x" << max_height
              << ", net=" << net_width << "x" << net_height
              << ", src_buf=" << ctx.max_src_bytes / 1024 << "KB"
              << ", dst_buf=" << dst_bytes / 1024 << "KB" << std::endl;
}

void gpuPreprocessExecuteDirect(GpuPreprocessContext& ctx,
                                const uint8_t* src_data,
                                int src_width, int src_height, int src_step,
                                float* external_dst_ptr,
                                void* external_stream)
{
    ctx.src_width = src_width;
    ctx.src_height = src_height;

    cudaStream_t cuda_stream = external_stream
        ? (cudaStream_t)external_stream
        : (cudaStream_t)ctx.stream;

    float r_w = (float)ctx.dst_width / (float)src_width;
    float r_h = (float)ctx.dst_height / (float)src_height;
    ctx.ratio = std::min(r_w, r_h);

    int new_unpad_w = (int)(src_width * ctx.ratio + 0.5f);
    int new_unpad_h = (int)(src_height * ctx.ratio + 0.5f);

    ctx.pad_w = (ctx.dst_width - new_unpad_w) / 2.0f;
    ctx.pad_h = (ctx.dst_height - new_unpad_h) / 2.0f;

    size_t src_bytes = (size_t)src_step * src_height;

    static bool sForceZeroCopy = []() {
        if (const char* env_zc = std::getenv("SLAM_FORCE_ZERO_COPY_KERNEL")) {
            return std::atoi(env_zc) != 0;
        }
        return false;
    }();
    static bool sZeroCopyLogged = false;
    if (!sZeroCopyLogged) {
        std::cout << "[Config] Force Zero-Copy Kernel: " << (sForceZeroCopy ? "ENABLED" : "DISABLED") << std::endl;
        sZeroCopyLogged = true;
    }

    bool is_device_accessible = false;
    const uint8_t* kernel_src = src_data;
    cudaPointerAttributes attributes;
    if (cudaPointerGetAttributes(&attributes, src_data) == cudaSuccess) {
        if (attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged) {
            is_device_accessible = true;
        } else if (sForceZeroCopy && attributes.type == cudaMemoryTypeHost) {
            void* dev_ptr = nullptr;
            if (cudaHostGetDevicePointer(&dev_ptr, (void*)src_data, 0) == cudaSuccess && dev_ptr != nullptr) {
                kernel_src = (const uint8_t*)dev_ptr;
                is_device_accessible = true;
            } else {
                cudaGetLastError();
                std::cerr << "[GPU Preprocess] WARN: cudaHostGetDevicePointer failed, falling back to H2D DMA." << std::endl;
            }
        }
    } else {
        cudaGetLastError();
    }

    if (!is_device_accessible) {
        if (src_bytes > ctx.max_src_bytes) {
            std::cerr << "[GPU Preprocess] WARNING: Reallocating src buffer from "
                      << ctx.max_src_bytes << " to " << src_bytes << " bytes" << std::endl;
            cudaFree(ctx.d_src);
            ctx.max_src_bytes = src_bytes;
            uint8_t* d_src_ptr = nullptr;
            cudaMalloc(&d_src_ptr, ctx.max_src_bytes);
            ctx.d_src = d_src_ptr;
        }

        cudaMemcpyAsync(ctx.d_src, src_data, src_bytes,
                        cudaMemcpyHostToDevice, cuda_stream);
        kernel_src = (const uint8_t*)ctx.d_src;
    }

    dim3 block(16, 16);
    dim3 grid((ctx.dst_width + block.x - 1) / block.x,
              (ctx.dst_height + block.y - 1) / block.y);

    preprocessKernel<<<grid, block, 0, cuda_stream>>>(
        kernel_src, external_dst_ptr,
        src_width, src_height, src_step,
        ctx.dst_width, ctx.dst_height,
        ctx.ratio, ctx.pad_w, ctx.pad_h
    );
}

void gpuPreprocessExecute(GpuPreprocessContext& ctx,
                          const uint8_t* src_data,
                          int src_width, int src_height, int src_step)
{
    ctx.src_width = src_width;
    ctx.src_height = src_height;

    cudaStream_t cuda_stream = (cudaStream_t)ctx.stream;

    float r_w = (float)ctx.dst_width / (float)src_width;
    float r_h = (float)ctx.dst_height / (float)src_height;
    ctx.ratio = std::min(r_w, r_h);

    int new_unpad_w = (int)(src_width * ctx.ratio + 0.5f);
    int new_unpad_h = (int)(src_height * ctx.ratio + 0.5f);

    ctx.pad_w = (ctx.dst_width - new_unpad_w) / 2.0f;
    ctx.pad_h = (ctx.dst_height - new_unpad_h) / 2.0f;

    size_t src_bytes = (size_t)src_step * src_height;
    if (src_bytes > ctx.max_src_bytes) {
        std::cerr << "[GPU Preprocess] WARNING: Reallocating src buffer from "
                  << ctx.max_src_bytes << " to " << src_bytes << " bytes" << std::endl;
        cudaFree(ctx.d_src);
        ctx.max_src_bytes = src_bytes;
        uint8_t* d_src_ptr = nullptr;
        cudaMalloc(&d_src_ptr, ctx.max_src_bytes);
        ctx.d_src = d_src_ptr;
    }

    cudaMemcpyAsync(ctx.d_src, src_data, src_bytes,
                    cudaMemcpyHostToDevice, cuda_stream);

    dim3 block(16, 16);
    dim3 grid((ctx.dst_width + block.x - 1) / block.x,
              (ctx.dst_height + block.y - 1) / block.y);

    preprocessKernel<<<grid, block, 0, cuda_stream>>>(
        (const uint8_t*)ctx.d_src, ctx.d_dst,
        src_width, src_height, src_step,
        ctx.dst_width, ctx.dst_height,
        ctx.ratio, ctx.pad_w, ctx.pad_h
    );

    cudaStreamSynchronize(cuda_stream);
}

bool gpuPostprocessCompositeAndErode(GpuPreprocessContext& ctx,
                                     const float* d_protos,
                                     int seg_c, int seg_h, int seg_w,
                                     int src_width, int src_height,
                                     float mask_threshold,
                                     const GpuMaskInstance* h_instances,
                                     int num_instances,
                                     bool do_erode_5x5,
                                     uint8_t* dst_host_mask,
                                     int dst_step,
                                     void* external_stream)
{
    if (!dst_host_mask || src_width <= 0 || src_height <= 0)
        return false;

    if (num_instances <= 0 || !h_instances || !d_protos || seg_c <= 0 || seg_h <= 0 || seg_w <= 0) {
        if (dst_step == src_width) {
            std::memset(dst_host_mask, 0, (size_t)src_width * src_height);
        } else {
            for (int y = 0; y < src_height; ++y)
                std::memset(dst_host_mask + (size_t)y * dst_step, 0, (size_t)src_width);
        }
        return true;
    }

    const size_t proto_pixels = (size_t)seg_w * seg_h;
    if (proto_pixels > ctx.max_proto_pixels) {
        if (ctx.d_proto_mask) { cudaFree(ctx.d_proto_mask); ctx.d_proto_mask = nullptr; }
        if (cudaMalloc(&ctx.d_proto_mask, proto_pixels) != cudaSuccess) {
            std::cerr << "[GPU Postprocess] Failed to allocate proto mask buffer ("
                      << proto_pixels << " bytes)." << std::endl;
            return false;
        }
        ctx.max_proto_pixels = proto_pixels;
    }

    const size_t mask_pixels = (size_t)src_width * src_height;
    if (mask_pixels > ctx.max_mask_pixels) {
        if (ctx.d_eroded_mask) { cudaFree(ctx.d_eroded_mask);     ctx.d_eroded_mask = nullptr; }
        if (ctx.h_pinned_mask) { cudaFreeHost(ctx.h_pinned_mask); ctx.h_pinned_mask = nullptr; }
        if (cudaMalloc(&ctx.d_eroded_mask, mask_pixels) != cudaSuccess ||
            cudaMallocHost(&ctx.h_pinned_mask, mask_pixels) != cudaSuccess) {
            std::cerr << "[GPU Postprocess] Failed to allocate mask buffers ("
                      << mask_pixels << " bytes)." << std::endl;
            return false;
        }
        ctx.max_mask_pixels = mask_pixels;
    }

    const int needed_instances = std::max(64, num_instances);
    if (needed_instances > ctx.max_instances) {
        if (ctx.d_instances) { cudaFree(ctx.d_instances); ctx.d_instances = nullptr; }
        if (cudaMalloc(&ctx.d_instances, (size_t)needed_instances * sizeof(GpuMaskInstance)) != cudaSuccess) {
            std::cerr << "[GPU Postprocess] Failed to allocate instance buffer." << std::endl;
            return false;
        }
        ctx.max_instances = needed_instances;
    }

    cudaStream_t cuda_stream = external_stream
        ? (cudaStream_t)external_stream
        : (cudaStream_t)ctx.stream;

    if (cudaMemcpyAsync(ctx.d_instances, h_instances,
                        (size_t)num_instances * sizeof(GpuMaskInstance),
                        cudaMemcpyHostToDevice, cuda_stream) != cudaSuccess) {
        return false;
    }

    float th = std::max(1e-5f, std::min(1.0f - 1e-5f, mask_threshold));
    float logit_th = std::log(th / (1.0f - th));

    dim3 block(16, 16);
    dim3 pgrid((seg_w + block.x - 1) / block.x,
               (seg_h + block.y - 1) / block.y);
    protoDecodeKernel<<<pgrid, block, 0, cuda_stream>>>(
        d_protos, seg_c, seg_h, seg_w,
        ctx.dst_width, ctx.dst_height,
        ctx.ratio, ctx.pad_w, ctx.pad_h,
        logit_th,
        static_cast<const GpuMaskInstance*>(ctx.d_instances),
        num_instances,
        ctx.d_proto_mask
    );

    dim3 grid((src_width + block.x - 1) / block.x,
              (src_height + block.y - 1) / block.y);
    upsampleAndErode5x5Kernel<<<grid, block, 0, cuda_stream>>>(
        ctx.d_proto_mask, seg_h, seg_w,
        src_width, src_height,
        ctx.dst_width, ctx.dst_height,
        ctx.ratio, ctx.pad_w, ctx.pad_h,
        do_erode_5x5 ? 1 : 0,
        ctx.d_eroded_mask
    );

    if (cudaMemcpyAsync(ctx.h_pinned_mask, ctx.d_eroded_mask, mask_pixels,
                        cudaMemcpyDeviceToHost, cuda_stream) != cudaSuccess) {
        return false;
    }

    if (cudaStreamSynchronize(cuda_stream) != cudaSuccess) {
        return false;
    }

    if (dst_step == src_width) {
        std::memcpy(dst_host_mask, ctx.h_pinned_mask, mask_pixels);
    } else {
        for (int y = 0; y < src_height; ++y) {
            std::memcpy(dst_host_mask + (size_t)y * dst_step,
                        ctx.h_pinned_mask + (size_t)y * src_width,
                        (size_t)src_width);
        }
    }
    return true;
}

void gpuPreprocessDestroy(GpuPreprocessContext& ctx)
{
    if (ctx.d_instances) {
        cudaFree(ctx.d_instances);
        ctx.d_instances = nullptr;
    }
    if (ctx.d_proto_mask) {
        cudaFree(ctx.d_proto_mask);
        ctx.d_proto_mask = nullptr;
    }
    ctx.max_proto_pixels = 0;
    if (ctx.d_raw_mask) {
        cudaFree(ctx.d_raw_mask);
        ctx.d_raw_mask = nullptr;
    }
    if (ctx.d_eroded_mask) {
        cudaFree(ctx.d_eroded_mask);
        ctx.d_eroded_mask = nullptr;
    }
    if (ctx.h_pinned_mask) {
        cudaFreeHost(ctx.h_pinned_mask);
        ctx.h_pinned_mask = nullptr;
    }
    ctx.max_mask_pixels = 0;
    ctx.max_instances = 0;

    if (ctx.d_src) {
        cudaFree(ctx.d_src);
        ctx.d_src = nullptr;
    }
    if (ctx.d_dst) {
        cudaFree(ctx.d_dst);
        ctx.d_dst = nullptr;
    }
    if (ctx.stream) {
        cudaStreamDestroy((cudaStream_t)ctx.stream);
        ctx.stream = nullptr;
    }
    std::cout << "[GPU Preprocess] Destroyed." << std::endl;
}
