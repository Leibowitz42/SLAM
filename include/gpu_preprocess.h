#pragma once

#include <cstdint>
#include <cstddef>

/**
 * GPU Preprocessing & Semantic Post-Processing Pipeline for YOLO inference
 * on Jetson / x86 CUDA.
 *
 * Preprocessing (single fused kernel launch):
 *   1. Bilinear resize
 *   2. LetterBox padding (gray 114/255)
 *   3. BGR -> RGB color conversion
 *   4. Normalize to [0, 1] (divide by 255)
 *   5. HWC -> CHW layout transformation
 *
 * Post-processing (single fused decode+composite kernel + optional 5x5 erode):
 *   1. Bilinear prototype sampling strictly inside detection boxes
 *   2. Dot-product logit test (thresholded without sigmoid exp)
 *   3. Priority compositing (255 dynamic overrides 1..249 candidate IDs)
 *   4. Optional 5x5 MORPH_RECT erosion in VRAM before compact uint8 D2H copy
 *
 * NOTE: This header is intentionally free of any CUDA headers so it can be
 *       safely included by regular .cpp files compiled with g++.
 */

struct GpuMaskInstance {
    int x1;
    int y1;
    int x2;
    int y2;
    int label;        // 255 = absolute dynamic, 1..249 = candidate instance ID
    float coeffs[32]; // Mask prototype coefficients
};

struct GpuPreprocessContext {
    // Device memory pointers (allocated once, reused every frame)
    // Declared as void* to avoid requiring cuda_runtime.h in user code.
    void* d_src = nullptr;            // Source image on GPU (BGR, HWC, uint8)
    float* d_dst = nullptr;           // Output tensor on GPU (RGB, CHW, normalized)

    // GPU semantic post-processing buffers (lazy-allocated)
    void* d_instances = nullptr;      // GpuMaskInstance[max_instances]
    uint8_t* d_proto_mask = nullptr;  // 160x160 prototype-space instance map (CV_8UC1)
    uint8_t* d_raw_mask = nullptr;    // Legacy/unused raw mask slot
    uint8_t* d_eroded_mask = nullptr; // Output full-res instance map (CV_8UC1)
    uint8_t* h_pinned_mask = nullptr; // Pinned host staging buffer for D2H mask copy
    size_t max_proto_pixels = 0;
    size_t max_mask_pixels = 0;
    int max_instances = 0;

    // Source image dimensions (updated per frame)
    int src_width = 0;
    int src_height = 0;

    // Network input dimensions (fixed)
    int dst_width = 640;
    int dst_height = 640;

    // Maximum source buffer size (to avoid reallocation)
    size_t max_src_bytes = 0;

    // CUDA stream (opaque handle, actually cudaStream_t)
    void* stream = nullptr;

    // Letterbox params (output, computed by preprocess)
    float ratio = 1.0f;       // scale ratio
    float pad_w = 0.0f;       // left padding in pixels
    float pad_h = 0.0f;       // top padding in pixels
};

void gpuPreprocessInit(GpuPreprocessContext& ctx,
                       int max_width, int max_height,
                       int net_width = 640, int net_height = 640);

void gpuPreprocessExecute(GpuPreprocessContext& ctx,
                          const uint8_t* src_data,
                          int src_width, int src_height, int src_step);

void gpuPreprocessExecuteDirect(GpuPreprocessContext& ctx,
                                const unsigned char* src_data,
                                int src_width, int src_height, int src_step,
                                float* external_dst_ptr,
                                void* external_stream = nullptr);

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
                                     void* external_stream = nullptr);

void gpuPreprocessDestroy(GpuPreprocessContext& ctx);
