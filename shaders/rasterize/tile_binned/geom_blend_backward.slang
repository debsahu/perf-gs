// Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

// Tile-binned reverse-bucket blend backward for the geometry composite (aux_image = (N, S) and alpha A).
// Chains per-pixel dL/d(N, S) and dL/dA to both the per-splat geometry seeds (grad_geom_*) and
// the coverage gradients (grad_mean2d_*, grad_conic_*, grad_amplitude, grad_opacity) by reconstructing
// T_i front-to-back per bucket from forward checkpoints.

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../primitives/gaussian/eval.slang"
#include "../../primitives/gaussian/blend.slang"
#include "../../core/compositor.slang"
#include "../../common/geom_priors.slang"
#include "checkpoint.slang"

#include "common/execution.slang"

static const float ALPHA_MAX = 0.99;
static const float ALPHA_MIN_TRACK = 1.0 / 255.0;
static const uint GEOM_MAX_WARPS = TILE_AREA / 16u;

#ifndef BACKWARD_PIXEL_STRIDE
#define BACKWARD_PIXEL_STRIDE 1u
#endif

groupshared uint gs_max_processed;
groupshared uint gs_gid[RASTER_BUCKET_SIZE];
groupshared BlendData gs_blend[RASTER_BUCKET_SIZE];
groupshared float4 gs_geom[RASTER_BUCKET_SIZE];
groupshared float gs_warp[GEOM_MAX_WARPS][RASTER_BUCKET_SIZE][11];

[shader("compute")]
[numthreads(TILE_WIDTH, TILE_HEIGHT, 1)]
void geomBlendBackward(
    uint3 gid: SV_GroupID,
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<BlendData> blend_data,
    StructuredBuffer<float4> geom_data,
    StructuredBuffer<uint> tile_start,
    StructuredBuffer<uint> tile_end,
    StructuredBuffer<uint> sorted_gaussian_ids,
    StructuredBuffer<uint> bucket_offsets,
    StructuredBuffer<uint2> raster_checkpoints[CHECKPOINT_CHUNKS],
    StructuredBuffer<CameraData> camera,
    RWTexture2D<uint> gaussian_count_per_pixel,
    RWTexture2D<float4> dL_dAux,
    RWTexture2D<float> dL_dA,
    RWStructuredBuffer<I64Atomic> grad_mean2d_x,
    RWStructuredBuffer<I64Atomic> grad_mean2d_y,
    RWStructuredBuffer<I64Atomic> grad_conic_a,
    RWStructuredBuffer<I64Atomic> grad_conic_b,
    RWStructuredBuffer<I64Atomic> grad_conic_c,
    RWStructuredBuffer<I64Atomic> grad_amplitude,
    RWStructuredBuffer<I64Atomic> grad_opacity,
    RWStructuredBuffer<uint2> grad_geom_nx,
    RWStructuredBuffer<uint2> grad_geom_ny,
    RWStructuredBuffer<uint2> grad_geom_nz,
    RWStructuredBuffer<uint2> grad_geom_s,
    uniform uint pixel_phase,
    uniform float extinction_hardness)
{
    uint2 frame_dim_px = uint2(camera[0].image_size);
    uint2 tile_dim = uint2(TILE_WIDTH, TILE_HEIGHT);
    uint2 num_tiles = (frame_dim_px + tile_dim - 1u) / tile_dim;
    if (gid.x >= num_tiles.x || gid.y >= num_tiles.y) return;

    uint2 pixel = gid.xy * tile_dim + gtid.xy;
    float2 pixel_center = float2(pixel) + 0.5;
    uint tid = gtid.y * TILE_WIDTH + gtid.x;

    uint tile_idx = gid.y * num_tiles.x + gid.x;
    uint t_start = tile_start[tile_idx];
    uint t_end = tile_end[tile_idx];
    uint tile_count = (t_end > t_start) ? (t_end - t_start) : 0u;
    uint tile_bucket_base = bucket_offsets[tile_idx];

    bool valid_pixel = (pixel.x < frame_dim_px.x && pixel.y < frame_dim_px.y);
    uint processed = valid_pixel ? min(gaussian_count_per_pixel[pixel], tile_count) : 0u;
    bool pixel_selected = valid_pixel && (BACKWARD_PIXEL_STRIDE == 1u ||
        (tid % BACKWARD_PIXEL_STRIDE) == (pixel_phase % BACKWARD_PIXEL_STRIDE));

    float4 dLdAux = pixel_selected ? dL_dAux[pixel] : float4(0.0);
    float dLdA = pixel_selected ? dL_dA[pixel] : 0.0;
    bool has_grad = pixel_selected && (processed > 0u) && (any(dLdAux != float4(0.0)) || dLdA != 0.0);

    if (tid == 0u) gs_max_processed = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (has_grad)
        InterlockedMax(gs_max_processed, processed);
    GroupMemoryBarrierWithGroupSync();

    uint max_processed = gs_max_processed;
    if (max_processed == 0u) return;

    uint wave_size = WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();
    uint warp_idx = tid / wave_size;
    uint num_warps = (TILE_AREA + wave_size - 1u) / wave_size;

    Compositor comp;
    comp.hardness = extinction_hardness;

    uint num_buckets = (max_processed + RASTER_BUCKET_SIZE - 1u) / RASTER_BUCKET_SIZE;
    float dLdAux_behind = 0.0;
    float T_final = 1.0;

    [loop]
    for (int b = int(num_buckets) - 1; b >= 0; --b)
    {
        uint bucket = uint(b);
        uint bucket_first = bucket * RASTER_BUCKET_SIZE;
        uint batch_len = min(RASTER_BUCKET_SIZE, tile_count - bucket_first);

        if (tid < batch_len)
        {
            uint gid_s = sorted_gaussian_ids[t_start + bucket_first + tid];
            gs_gid[tid] = gid_s;
            gs_blend[tid] = blend_data[gid_s];
            gs_geom[tid] = geom_data[gid_s];
        }
        GroupMemoryBarrierWithGroupSync();

        bool px_in_bucket = has_grad && (processed > bucket_first);
        uint limit = px_in_bucket ? min(batch_len, processed - bucket_first) : 0u;

        // Pass 1: reconstruct front-to-back bucket transmittance, exact T_final on the pixel's last active bucket,
        // and the scalar dot(dLdAux, Aux) accumulated across this bucket.
        float T_cp = 1.0;
        float bucket_dot = 0.0;
        if (px_in_bucket)
        {
            float3 C_cp;
            unpackCheckpoint(loadCheckpoint(raster_checkpoints, tile_bucket_base + bucket, tid), T_cp, C_cp);
            float T_cur = T_cp;
            [loop]
            for (uint s = 0u; s < limit; ++s)
            {
                GaussianPrimitive prim = GaussianPrimitive.make(gs_blend[s]);
                float alpha = min(prim.coverage(pixel_center), ALPHA_MAX);
                if (alpha >= ALPHA_MIN_TRACK)
                {
                    float alpha_T = comp.weight(alpha) * T_cur;
                    bucket_dot += dot(dLdAux, gs_geom[s]) * alpha_T;
                    T_cur *= comp.transmittance(alpha);
                }
            }
            if (processed <= bucket_first + batch_len)
                T_final = T_cur;
        }

        // Pass 2: replay front-to-back with wave reduction per splat into gs_warp.
        float T_cur = T_cp;
        float bucket_rem = bucket_dot;
        [loop]
        for (uint s = 0u; s < batch_len; ++s)
        {
            BlendData bd = gs_blend[s];
            float4 geom = gs_geom[s];

            float4 grad_aux_s = float4(0.0);
            float2 grad_mean2d_s = float2(0.0);
            float3 grad_conic_s = float3(0.0);
            float grad_amp_s = 0.0;
            float grad_opa_s = 0.0;

            if (px_in_bucket && s < limit)
            {
                GaussianPrimitive prim = GaussianPrimitive.make(bd);
                float alpha_raw = prim.coverage(pixel_center);
                float alpha = min(alpha_raw, ALPHA_MAX);
                bool alpha_unclamped = (alpha_raw <= ALPHA_MAX);
                if (alpha >= ALPHA_MIN_TRACK)
                {
                    float alpha_T = comp.weight(alpha) * T_cur;
                    grad_aux_s = dLdAux * alpha_T;

                    float dLdc = dot(dLdAux, geom);
                    float contrib = dLdc * alpha_T;
                    bucket_rem -= contrib;
                    float dLdAux_behind_i = dLdAux_behind + bucket_rem;

                    if (alpha_unclamped)
                    {
                        float dL_dalpha = comp.coverageGrad(alpha, dLdc, T_cur,
                                                            dLdAux_behind_i, dLdA, T_final);
                        var dp_prim = diffPair(prim);
                        bwd_diff(primitiveCoverage<GaussianPrimitive>)(dp_prim, pixel_center, dL_dalpha);
                        grad_mean2d_s = dp_prim.d.mean;
                        grad_conic_s = dp_prim.d.conic;
                        grad_amp_s = dp_prim.d.amplitude;
                        grad_opa_s = dp_prim.d.opacity;
                    }
                    T_cur *= comp.transmittance(alpha);
                }
            }

            float w0  = WaveActiveSum(grad_mean2d_s.x);
            float w1  = WaveActiveSum(grad_mean2d_s.y);
            float w2  = WaveActiveSum(grad_conic_s.x);
            float w3  = WaveActiveSum(grad_conic_s.y);
            float w4  = WaveActiveSum(grad_conic_s.z);
            float w5  = WaveActiveSum(grad_amp_s);
            float w6  = WaveActiveSum(grad_opa_s);
            float w7  = WaveActiveSum(grad_aux_s.x);
            float w8  = WaveActiveSum(grad_aux_s.y);
            float w9  = WaveActiveSum(grad_aux_s.z);
            float w10 = WaveActiveSum(grad_aux_s.w);
            if (lane == 0u)
            {
                gs_warp[warp_idx][s][0]  = w0;
                gs_warp[warp_idx][s][1]  = w1;
                gs_warp[warp_idx][s][2]  = w2;
                gs_warp[warp_idx][s][3]  = w3;
                gs_warp[warp_idx][s][4]  = w4;
                gs_warp[warp_idx][s][5]  = w5;
                gs_warp[warp_idx][s][6]  = w6;
                gs_warp[warp_idx][s][7]  = w7;
                gs_warp[warp_idx][s][8]  = w8;
                gs_warp[warp_idx][s][9]  = w9;
                gs_warp[warp_idx][s][10] = w10;
            }
        }
        if (px_in_bucket)
            dLdAux_behind += bucket_dot;

        GroupMemoryBarrierWithGroupSync();
        if (tid < batch_len)
        {
            uint gid_s = gs_gid[tid];
            float sum[11];
            [unroll]
            for (int c = 0; c < 11; ++c)
            {
                float acc = 0.0;
                for (uint w = 0u; w < num_warps; ++w)
                    acc += gs_warp[w][tid][c];
                if (BACKWARD_PIXEL_STRIDE > 1u)
                    acc *= float(BACKWARD_PIXEL_STRIDE);
                sum[c] = acc;
            }
            if (sum[0] != 0.0) atomicAdd64(grad_mean2d_x, gid_s, toFixed(sum[0]));
            if (sum[1] != 0.0) atomicAdd64(grad_mean2d_y, gid_s, toFixed(sum[1]));
            if (sum[2] != 0.0) atomicAdd64(grad_conic_a, gid_s, toFixed(sum[2]));
            if (sum[3] != 0.0) atomicAdd64(grad_conic_b, gid_s, toFixed(sum[3]));
            if (sum[4] != 0.0) atomicAdd64(grad_conic_c, gid_s, toFixed(sum[4]));
            if (sum[5] != 0.0) atomicAdd64(grad_amplitude, gid_s, toFixed(sum[5]));
#if SPLAT_KERNEL == 3
            if (sum[6] != 0.0) atomicAdd64(grad_opacity, gid_s, toFixed(sum[6]));
#endif
            if (sum[7]  != 0.0) geomAtomicAdd(grad_geom_nx, gid_s, geomToFixed(sum[7]));
            if (sum[8]  != 0.0) geomAtomicAdd(grad_geom_ny, gid_s, geomToFixed(sum[8]));
            if (sum[9]  != 0.0) geomAtomicAdd(grad_geom_nz, gid_s, geomToFixed(sum[9]));
            if (sum[10] != 0.0) geomAtomicAdd(grad_geom_s,  gid_s, geomToFixed(sum[10]));
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
