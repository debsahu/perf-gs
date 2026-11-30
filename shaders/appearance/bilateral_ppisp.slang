// Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

// Per-frame 9-channel 3D PPISP bilateral grid photometric appearance model:
//   Each voxel stores 9 parameters (init 0 -> exact identity):
//     p[0]    = exposure EV delta e (clamped to [-8, 8], scale = exp2(e))
//     p[1..8] = traceless 3x3 linear white-balance delta M = I + deltaM
//               deltaM[2,2] = -(p[1] + p[5])
//   Pixel pipeline: c_raw -> sRGB-to-linear -> exposure -> WB -> linear-to-sRGB
//   Guarantees c_raw == 0 maps strictly to c_adj == 0 (no additive black-level drift).
//
// Coordinates:
//   uv = uv_rect.xy + ((float2(p) + 0.5) / float2(frame_dim)) * uv_rect.zw
//   g  = clamp(dot(c_raw, float3(0.299, 0.587, 0.114)), 0.0, 1.0)
//   (x, y, z) = (clamp(uv.x, 0, 1) * (W - 1), clamp(uv.y, 0, 1) * (H - 1), g * (L - 1))
//
// Backward uses groupshared per-tile hash accumulation followed by lock-free 32-bit FP32 CAS
// (`InterlockedCompareExchange` on `RWStructuredBuffer<uint>`) for MoltenVK safety.

#include "../common/loss_mask.slang"

static const uint VOXEL_FLOATS = 9u;
static const float3 LUMA_WEIGHTS = float3(0.299, 0.587, 0.114);
static const float LN2 = 0.6931471805599453;
static const float EXP_CLAMP = 8.0;

static const float ADAM_BETA1 = 0.9;
static const float ADAM_BETA2 = 0.999;
static const float ADAM_EPSILON = 1e-8;

static const uint TILE_DIM = 16u;
static const uint GS_SLOTS = 256u;
static const uint EMPTY_KEY = 0xffffffffu;

// ------------------------------------------------------------------ transfer helpers

float srgbToLinearScalar(float x, out float d_dx)
{
    float x_pos = max(x, 0.0);
    float base = (x_pos + 0.055) / 1.055;
    bool low = (x <= 0.04045);
    float lin = x / 12.92;
    float pwr = pow(base, 2.4);
    float d_lin = 1.0 / 12.92;
    float d_pwr = (x > 0.04045) ? ((2.4 / 1.055) * pow(base, 1.4)) : 0.0;
    d_dx = low ? d_lin : d_pwr;
    return low ? lin : pwr;
}

float linearToSrgbScalar(float c, out float d_dc)
{
    float c_safe = max(c, 0.0);
    bool pos = (c > 0.0);
    bool low = (c_safe <= 0.0031308);
    float lin = 12.92 * c_safe;
    float base = max(c_safe, 0.0031308);
    float pwr = 1.055 * pow(base, 1.0 / 2.4) - 0.055;
    float d_lin = pos ? 12.92 : 0.0;
    float d_pwr = (1.055 / 2.4) * pow(base, (1.0 / 2.4) - 1.0);
    d_dc = low ? d_lin : d_pwr;
    return low ? lin : pwr;
}

// ------------------------------------------------------------------ grid indexing & atomics

uint voxelIndex(uint ix, uint iy, uint iz, uint3 grid_dim)
{
    return (iz * grid_dim.y + iy) * grid_dim.x + ix;
}

uint slotFloatBase(uint slot_idx, uint3 grid_dim)
{
    return slot_idx * (grid_dim.x * grid_dim.y * grid_dim.z) * VOXEL_FLOATS;
}

groupshared uint gs_keys[GS_SLOTS];
groupshared uint gs_vals[GS_SLOTS * VOXEL_FLOATS];

void atomicAddGroupFloat(uint slot, uint comp, float val)
{
    if (!isfinite(val) || val == 0.0) return;
    uint idx = slot * VOXEL_FLOATS + comp;
    uint expected = gs_vals[idx];
    while (true)
    {
        uint next = asuint(asfloat(expected) + val);
        uint prev;
        InterlockedCompareExchange(gs_vals[idx], expected, next, prev);
        if (prev == expected)
            break;
        expected = prev;
    }
}

void atomicAddGlobalFloat(RWStructuredBuffer<uint> buf, uint idx, float val)
{
    if (!isfinite(val) || val == 0.0) return;
    uint expected = buf[idx];
    while (true)
    {
        uint next = asuint(asfloat(expected) + val);
        uint prev;
        InterlockedCompareExchange(buf[idx], expected, next, prev);
        if (prev == expected)
            break;
        expected = prev;
    }
}

void accumulateCorner(uint slot_voxel, float weight, float g_vec[VOXEL_FLOATS],
                      RWStructuredBuffer<uint> grad_buf)
{
    if (weight <= 0.0) return;
    uint bucket = ((slot_voxel * 0x9e3779b1u) >> 24) & (GS_SLOTS - 1u);
    uint prev_key;
    InterlockedCompareExchange(gs_keys[bucket], EMPTY_KEY, slot_voxel, prev_key);
    if (prev_key == EMPTY_KEY || prev_key == slot_voxel)
    {
        [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
            atomicAddGroupFloat(bucket, k, weight * g_vec[k]);
    }
    else
    {
        uint gbase = slot_voxel * VOXEL_FLOATS;
        [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
            atomicAddGlobalFloat(grad_buf, gbase + k, weight * g_vec[k]);
    }
}

float3x3 makeWbMatrix(float p[VOXEL_FLOATS])
{
    return float3x3(
        1.0 + p[1], p[2],       p[3],
        p[4],       1.0 + p[5], p[6],
        p[7],       p[8],       1.0 - p[1] - p[5]
    );
}

// ------------------------------------------------------------------ reset / clear

[shader("compute")]
[numthreads(256, 1, 1)]
void bilateralPpispResetSlots(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<float> grids,
    RWStructuredBuffer<float> adam_m,
    RWStructuredBuffer<float> adam_v,
    uniform uint3 grid_dim,
    uniform uint start_slot,
    uniform uint slot_count,
    uniform uint dispatch_threads)
{
    uint voxels_per_slot = grid_dim.x * grid_dim.y * grid_dim.z;
    uint total_voxels = slot_count * voxels_per_slot;
    uint base_offset = start_slot * voxels_per_slot;
    for (uint i = dtid.x; i < total_voxels; i += dispatch_threads)
    {
        uint fbase = (base_offset + i) * VOXEL_FLOATS;
        [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
        {
            grids[fbase + k] = 0.0;
            adam_m[fbase + k] = 0.0;
            adam_v[fbase + k] = 0.0;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bilateralPpispClearGrad(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> grad_buf,
    uniform uint total_floats)
{
    uint i = dtid.x;
    if (i >= total_floats) return;
    grad_buf[i] = 0u;
}

// ------------------------------------------------------------------ forward

[shader("compute")]
[numthreads(16, 16, 1)]
void bilateralPpispForward(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float4> raw_image,
    RWTexture2D<float4> adjusted_image,
    StructuredBuffer<float> grids,
    uniform uint2 frame_dim,
    uniform uint3 grid_dim,
    uniform uint slot_idx,
    uniform float4 uv_rect)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;

    float4 raw = raw_image[p];
    float3 c_raw = raw.rgb;
    if (!all(isfinite(c_raw)))
    {
        adjusted_image[p] = raw;
        return;
    }

    float g_raw = dot(c_raw, LUMA_WEIGHTS);
    float g = clamp(g_raw, 0.0, 1.0);

    float2 uv = uv_rect.xy + ((float2(p) + 0.5) / float2(frame_dim)) * uv_rect.zw;
    float x = clamp(uv.x, 0.0, 1.0) * float(grid_dim.x - 1u);
    float y = clamp(uv.y, 0.0, 1.0) * float(grid_dim.y - 1u);
    float z = g * float(grid_dim.z - 1u);

    uint x0 = min(uint(floor(x)), grid_dim.x - 2u);
    uint y0 = min(uint(floor(y)), grid_dim.y - 2u);
    uint z0 = min(uint(floor(z)), grid_dim.z - 2u);
    uint x1 = x0 + 1u;
    uint y1 = y0 + 1u;
    uint z1 = z0 + 1u;

    float wx = x - float(x0);
    float wy = y - float(y0);
    float wz = z - float(z0);
    float wx0 = 1.0 - wx;
    float wy0 = 1.0 - wy;
    float wz0 = 1.0 - wz;

    float w000 = wx0 * wy0 * wz0;
    float w100 = wx  * wy0 * wz0;
    float w010 = wx0 * wy  * wz0;
    float w110 = wx  * wy  * wz0;
    float w001 = wx0 * wy0 * wz;
    float w101 = wx  * wy0 * wz;
    float w011 = wx0 * wy  * wz;
    float w111 = wx  * wy  * wz;

    uint sbase = slotFloatBase(slot_idx, grid_dim);
    uint b000 = sbase + voxelIndex(x0, y0, z0, grid_dim) * VOXEL_FLOATS;
    uint b100 = sbase + voxelIndex(x1, y0, z0, grid_dim) * VOXEL_FLOATS;
    uint b010 = sbase + voxelIndex(x0, y1, z0, grid_dim) * VOXEL_FLOATS;
    uint b110 = sbase + voxelIndex(x1, y1, z0, grid_dim) * VOXEL_FLOATS;
    uint b001 = sbase + voxelIndex(x0, y0, z1, grid_dim) * VOXEL_FLOATS;
    uint b101 = sbase + voxelIndex(x1, y0, z1, grid_dim) * VOXEL_FLOATS;
    uint b011 = sbase + voxelIndex(x0, y1, z1, grid_dim) * VOXEL_FLOATS;
    uint b111 = sbase + voxelIndex(x1, y1, z1, grid_dim) * VOXEL_FLOATS;

    float P[VOXEL_FLOATS];
    [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
    {
        P[k] = w000 * grids[b000 + k] + w100 * grids[b100 + k]
             + w010 * grids[b010 + k] + w110 * grids[b110 + k]
             + w001 * grids[b001 + k] + w101 * grids[b101 + k]
             + w011 * grids[b011 + k] + w111 * grids[b111 + k];
    }

    float d_unused;
    float3 c_lin = float3(
        srgbToLinearScalar(c_raw.r, d_unused),
        srgbToLinearScalar(c_raw.g, d_unused),
        srgbToLinearScalar(c_raw.b, d_unused)
    );
    float e = clamp(P[0], -EXP_CLAMP, EXP_CLAMP);
    float3 c_exp = c_lin * exp2(e);
    float3x3 M = makeWbMatrix(P);
    float3 c_wb = mul(M, c_exp);
    float3 c_adj = float3(
        linearToSrgbScalar(c_wb.r, d_unused),
        linearToSrgbScalar(c_wb.g, d_unused),
        linearToSrgbScalar(c_wb.b, d_unused)
    );
    adjusted_image[p] = float4(c_adj, raw.a);
}

// ------------------------------------------------------------------ backward

[shader("compute")]
[numthreads(16, 16, 1)]
void bilateralPpispBackward(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gtid: SV_GroupThreadID,
    Texture2D<float4> raw_image,
    RWTexture2D<float4> image_gradient,
#if LOSS_MASK
    Texture2D<float4> target_image,
#endif
    StructuredBuffer<float> grids,
    RWStructuredBuffer<uint> grad_buf,
    uniform uint2 frame_dim,
    uniform uint3 grid_dim,
    uniform uint slot_idx,
    uniform float4 uv_rect)
{
    uint t = gtid.y * TILE_DIM + gtid.x;
    gs_keys[t] = EMPTY_KEY;
    [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
        gs_vals[t * VOXEL_FLOATS + k] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint2 p = dtid.xy;
    bool active = (p.x < frame_dim.x) && (p.y < frame_dim.y);

    if (active)
    {
        float4 grad_in = image_gradient[p];
        float3 dL_dc_adj = grad_in.rgb;
#if LOSS_MASK
        bool keep = target_image[p].a > 0.0;
        if (!keep)
        {
            image_gradient[p] = float4(0.0, 0.0, 0.0, grad_in.a);
            active = false;
        }
#endif
        if (active)
        {
            float3 c_raw = raw_image[p].rgb;
            if (!all(isfinite(c_raw)) || !all(isfinite(dL_dc_adj)))
            {
                image_gradient[p] = float4(0.0, 0.0, 0.0, grad_in.a);
                active = false;
            }
            else
            {
                float g_raw = dot(c_raw, LUMA_WEIGHTS);
                float g = clamp(g_raw, 0.0, 1.0);
                float2 uv = uv_rect.xy + ((float2(p) + 0.5) / float2(frame_dim)) * uv_rect.zw;
                float x = clamp(uv.x, 0.0, 1.0) * float(grid_dim.x - 1u);
                float y = clamp(uv.y, 0.0, 1.0) * float(grid_dim.y - 1u);
                float z = g * float(grid_dim.z - 1u);

                uint x0 = min(uint(floor(x)), grid_dim.x - 2u);
                uint y0 = min(uint(floor(y)), grid_dim.y - 2u);
                uint z0 = min(uint(floor(z)), grid_dim.z - 2u);
                uint x1 = x0 + 1u;
                uint y1 = y0 + 1u;
                uint z1 = z0 + 1u;

                float wx = x - float(x0);
                float wy = y - float(y0);
                float wz = z - float(z0);
                float wx0 = 1.0 - wx;
                float wy0 = 1.0 - wy;
                float wz0 = 1.0 - wz;

                float wxy00 = wx0 * wy0;
                float wxy10 = wx  * wy0;
                float wxy01 = wx0 * wy;
                float wxy11 = wx  * wy;

                uint v000 = voxelIndex(x0, y0, z0, grid_dim);
                uint v100 = voxelIndex(x1, y0, z0, grid_dim);
                uint v010 = voxelIndex(x0, y1, z0, grid_dim);
                uint v110 = voxelIndex(x1, y1, z0, grid_dim);
                uint v001 = voxelIndex(x0, y0, z1, grid_dim);
                uint v101 = voxelIndex(x1, y0, z1, grid_dim);
                uint v011 = voxelIndex(x0, y1, z1, grid_dim);
                uint v111 = voxelIndex(x1, y1, z1, grid_dim);

                uint sbase = slotFloatBase(slot_idx, grid_dim);
                uint b000 = sbase + v000 * VOXEL_FLOATS;
                uint b100 = sbase + v100 * VOXEL_FLOATS;
                uint b010 = sbase + v010 * VOXEL_FLOATS;
                uint b110 = sbase + v110 * VOXEL_FLOATS;
                uint b001 = sbase + v001 * VOXEL_FLOATS;
                uint b101 = sbase + v101 * VOXEL_FLOATS;
                uint b011 = sbase + v011 * VOXEL_FLOATS;
                uint b111 = sbase + v111 * VOXEL_FLOATS;

                float Pz0[VOXEL_FLOATS];
                float Pz1[VOXEL_FLOATS];
                float P[VOXEL_FLOATS];
                [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
                {
                    float z0v = wxy00 * grids[b000 + k] + wxy10 * grids[b100 + k]
                              + wxy01 * grids[b010 + k] + wxy11 * grids[b110 + k];
                    float z1v = wxy00 * grids[b001 + k] + wxy10 * grids[b101 + k]
                              + wxy01 * grids[b011 + k] + wxy11 * grids[b111 + k];
                    Pz0[k] = z0v;
                    Pz1[k] = z1v;
                    P[k] = wz0 * z0v + wz * z1v;
                }

                float3 ds_dc;
                float3 c_lin = float3(
                    srgbToLinearScalar(c_raw.r, ds_dc.r),
                    srgbToLinearScalar(c_raw.g, ds_dc.g),
                    srgbToLinearScalar(c_raw.b, ds_dc.b)
                );
                float e_raw = P[0];
                float e = clamp(e_raw, -EXP_CLAMP, EXP_CLAMP);
                float exp_scale = exp2(e);
                float3 c_exp = c_lin * exp_scale;
                float3x3 M = makeWbMatrix(P);
                float3 c_wb = mul(M, c_exp);

                float3 dt_dc;
                linearToSrgbScalar(c_wb.r, dt_dc.r);
                linearToSrgbScalar(c_wb.g, dt_dc.g);
                linearToSrgbScalar(c_wb.b, dt_dc.b);

                float3 g_wb = dL_dc_adj * dt_dc;
                float3 g_exp = mul(transpose(M), g_wb);

                float g_vec[VOXEL_FLOATS];
                g_vec[0] = (e_raw > -EXP_CLAMP && e_raw < EXP_CLAMP) ? (LN2 * dot(g_exp, c_exp)) : 0.0;
                g_vec[1] = g_wb.x * c_exp.x - g_wb.z * c_exp.z;
                g_vec[2] = g_wb.x * c_exp.y;
                g_vec[3] = g_wb.x * c_exp.z;
                g_vec[4] = g_wb.y * c_exp.x;
                g_vec[5] = g_wb.y * c_exp.y - g_wb.z * c_exp.z;
                g_vec[6] = g_wb.y * c_exp.z;
                g_vec[7] = g_wb.z * c_exp.x;
                g_vec[8] = g_wb.z * c_exp.y;

                float3 dL_dc_raw = (g_exp * exp_scale) * ds_dc;
                if (g_raw > 0.0 && g_raw < 1.0)
                {
                    float dL_dz = 0.0;
                    [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
                        dL_dz += g_vec[k] * (Pz1[k] - Pz0[k]);
                    dL_dc_raw += (dL_dz * float(grid_dim.z - 1u)) * LUMA_WEIGHTS;
                }

                bool finite_grad = all(isfinite(dL_dc_raw));
                [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
                    finite_grad = finite_grad && isfinite(g_vec[k]);

                image_gradient[p] = float4(finite_grad ? dL_dc_raw : float3(0.0), grad_in.a);

                if (finite_grad)
                {
                    accumulateCorner(v000, wxy00 * wz0, g_vec, grad_buf);
                    accumulateCorner(v100, wxy10 * wz0, g_vec, grad_buf);
                    accumulateCorner(v010, wxy01 * wz0, g_vec, grad_buf);
                    accumulateCorner(v110, wxy11 * wz0, g_vec, grad_buf);
                    accumulateCorner(v001, wxy00 * wz,  g_vec, grad_buf);
                    accumulateCorner(v101, wxy10 * wz,  g_vec, grad_buf);
                    accumulateCorner(v011, wxy01 * wz,  g_vec, grad_buf);
                    accumulateCorner(v111, wxy11 * wz,  g_vec, grad_buf);
                }
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint flushed_voxel = gs_keys[t];
    if (flushed_voxel != EMPTY_KEY)
    {
        uint gbase = flushed_voxel * VOXEL_FLOATS;
        [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
        {
            uint bits = gs_vals[t * VOXEL_FLOATS + k];
            if (bits != 0u)
                atomicAddGlobalFloat(grad_buf, gbase + k, asfloat(bits));
        }
    }
}

// ------------------------------------------------------------------ regularization + Adam step

[shader("compute")]
[numthreads(256, 1, 1)]
void bilateralPpispStepGrad(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<float> grids,
    RWStructuredBuffer<uint> grad_buf,
    RWStructuredBuffer<float> step_grad_buf,
    uniform uint3 grid_dim,
    uniform uint slot_idx,
    uniform float inv_pixels,
    uniform float tv_weight,
    uniform float id_weight)
{
    uint v = dtid.x;
    uint voxels_per_slot = grid_dim.x * grid_dim.y * grid_dim.z;
    if (v >= voxels_per_slot) return;

    uint xy_stride = grid_dim.x * grid_dim.y;
    uint iz = v / xy_stride;
    uint rem = v - iz * xy_stride;
    uint iy = rem / grid_dim.x;
    uint ix = rem - iy * grid_dim.x;

    uint sbase = slotFloatBase(slot_idx, grid_dim);
    uint vbase = v * VOXEL_FLOATS;
    uint pbase = sbase + vbase;

    [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
    {
        float g_data = asfloat(grad_buf[vbase + k]) * inv_pixels;
        grad_buf[vbase + k] = 0u;

        float val = grids[pbase + k];
        float g_tv = 0.0;
        if (tv_weight > 0.0)
        {
            if (ix > 0u)               g_tv += (val - grids[sbase + voxelIndex(ix - 1u, iy, iz, grid_dim) * VOXEL_FLOATS + k]);
            if (ix + 1u < grid_dim.x)  g_tv += (val - grids[sbase + voxelIndex(ix + 1u, iy, iz, grid_dim) * VOXEL_FLOATS + k]);
            if (iy > 0u)               g_tv += (val - grids[sbase + voxelIndex(ix, iy - 1u, iz, grid_dim) * VOXEL_FLOATS + k]);
            if (iy + 1u < grid_dim.y)  g_tv += (val - grids[sbase + voxelIndex(ix, iy + 1u, iz, grid_dim) * VOXEL_FLOATS + k]);
            if (iz > 0u)               g_tv += (val - grids[sbase + voxelIndex(ix, iy, iz - 1u, grid_dim) * VOXEL_FLOATS + k]);
            if (iz + 1u < grid_dim.z)  g_tv += (val - grids[sbase + voxelIndex(ix, iy, iz + 1u, grid_dim) * VOXEL_FLOATS + k]);
        }

        float g_id = id_weight * val;
        step_grad_buf[vbase + k] = g_data + tv_weight * g_tv + g_id;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bilateralPpispStepAdam(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<float> grids,
    RWStructuredBuffer<float> adam_m,
    RWStructuredBuffer<float> adam_v,
    StructuredBuffer<float> step_grad_buf,
    uniform uint3 grid_dim,
    uniform uint slot_idx,
    uniform float lr,
    uniform float bc1,
    uniform float bc2)
{
    uint v = dtid.x;
    uint voxels_per_slot = grid_dim.x * grid_dim.y * grid_dim.z;
    if (v >= voxels_per_slot) return;

    uint vbase = v * VOXEL_FLOATS;
    uint pbase = slotFloatBase(slot_idx, grid_dim) + vbase;

    [unroll] for (uint k = 0u; k < VOXEL_FLOATS; ++k)
    {
        float g = step_grad_buf[vbase + k];
        if (!isfinite(g)) continue;

        float m = ADAM_BETA1 * adam_m[pbase + k] + (1.0 - ADAM_BETA1) * g;
        float vel = ADAM_BETA2 * adam_v[pbase + k] + (1.0 - ADAM_BETA2) * g * g;
        adam_m[pbase + k] = m;
        adam_v[pbase + k] = vel;

        float m_hat = m / bc1;
        float v_hat = vel / bc2;
        grids[pbase + k] -= lr * m_hat / (sqrt(v_hat) + ADAM_EPSILON);
    }
}
