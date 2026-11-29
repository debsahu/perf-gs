// Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

// Per-frame 3D bilateral grid photometric appearance model (3x4 RGB affine per voxel).
//
// Coordinates:
//   uv = uv_rect.xy + ((float2(p) + 0.5) / float2(frame_dim)) * uv_rect.zw
//   g  = clamp(dot(c_raw, float3(0.299, 0.587, 0.114)), 0.0, 1.0)
//   (x, y, z) = (clamp(uv.x, 0, 1) * (W - 1), clamp(uv.y, 0, 1) * (H - 1), g * (L - 1))
//
// Backward uses groupshared per-tile hash accumulation followed by lock-free 32-bit FP32 CAS
// (`InterlockedCompareExchange` on `RWStructuredBuffer<uint>`) for MoltenVK safety.

#include "../common/loss_mask.slang"

static const float3 LUMA_WEIGHTS = float3(0.299, 0.587, 0.114);
static const float ADAM_BETA1 = 0.9;
static const float ADAM_BETA2 = 0.999;
static const float ADAM_EPSILON = 1e-8;

static const uint TILE_DIM = 16u;
static const uint GS_SLOTS = 256u;
static const uint EMPTY_KEY = 0xffffffffu;

uint voxelIndex(uint ix, uint iy, uint iz, uint3 grid_dim)
{
    return (iz * grid_dim.y + iy) * grid_dim.x + ix;
}

uint slotFloatBase(uint slot_idx, uint3 grid_dim)
{
    return slot_idx * (grid_dim.x * grid_dim.y * grid_dim.z) * 12u;
}

void loadVoxelRows(StructuredBuffer<float> grids, uint base,
                   out float4 row0, out float4 row1, out float4 row2)
{
    row0 = float4(grids[base + 0u], grids[base + 1u], grids[base + 2u], grids[base + 3u]);
    row1 = float4(grids[base + 4u], grids[base + 5u], grids[base + 6u], grids[base + 7u]);
    row2 = float4(grids[base + 8u], grids[base + 9u], grids[base + 10u], grids[base + 11u]);
}

float identityEntry(uint k)
{
    return (k == 0u || k == 5u || k == 10u) ? 1.0 : 0.0;
}

groupshared uint gs_keys[GS_SLOTS];
groupshared uint gs_vals[GS_SLOTS * 12u];

void atomicAddGroupFloat(uint slot, uint comp, float val)
{
    if (!isfinite(val) || val == 0.0) return;
    uint idx = slot * 12u + comp;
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

void accumulateCorner(uint slot_voxel, float weight, float g_mat[12],
                      RWStructuredBuffer<uint> grad_buf)
{
    if (weight <= 0.0) return;
    uint bucket = ((slot_voxel * 0x9e3779b1u) >> 24) & (GS_SLOTS - 1u);
    uint prev_key;
    InterlockedCompareExchange(gs_keys[bucket], EMPTY_KEY, slot_voxel, prev_key);
    if (prev_key == EMPTY_KEY || prev_key == slot_voxel)
    {
        [unroll] for (uint k = 0u; k < 12u; ++k)
            atomicAddGroupFloat(bucket, k, weight * g_mat[k]);
    }
    else
    {
        uint gbase = slot_voxel * 12u;
        [unroll] for (uint k = 0u; k < 12u; ++k)
            atomicAddGlobalFloat(grad_buf, gbase + k, weight * g_mat[k]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bilateralResetSlots(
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
        uint fbase = (base_offset + i) * 12u;
        [unroll] for (uint k = 0u; k < 12u; ++k)
        {
            grids[fbase + k] = identityEntry(k);
            adam_m[fbase + k] = 0.0;
            adam_v[fbase + k] = 0.0;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bilateralClearGrad(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> grad_buf,
    uniform uint total_floats)
{
    uint i = dtid.x;
    if (i >= total_floats) return;
    grad_buf[i] = 0u;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void bilateralForward(
    uint3 dtid: SV_DispatchThreadID,
    RWTexture2D<float4> raw_image,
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
    float g_raw = dot(c_raw, LUMA_WEIGHTS);
    float g = isfinite(g_raw) ? clamp(g_raw, 0.0, 1.0) : 0.0;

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
    float4 acc0 = float4(0.0);
    float4 acc1 = float4(0.0);
    float4 acc2 = float4(0.0);

    float4 r0, r1, r2;
    loadVoxelRows(grids, sbase + voxelIndex(x0, y0, z0, grid_dim) * 12u, r0, r1, r2);
    acc0 += w000 * r0; acc1 += w000 * r1; acc2 += w000 * r2;
    loadVoxelRows(grids, sbase + voxelIndex(x1, y0, z0, grid_dim) * 12u, r0, r1, r2);
    acc0 += w100 * r0; acc1 += w100 * r1; acc2 += w100 * r2;
    loadVoxelRows(grids, sbase + voxelIndex(x0, y1, z0, grid_dim) * 12u, r0, r1, r2);
    acc0 += w010 * r0; acc1 += w010 * r1; acc2 += w010 * r2;
    loadVoxelRows(grids, sbase + voxelIndex(x1, y1, z0, grid_dim) * 12u, r0, r1, r2);
    acc0 += w110 * r0; acc1 += w110 * r1; acc2 += w110 * r2;
    loadVoxelRows(grids, sbase + voxelIndex(x0, y0, z1, grid_dim) * 12u, r0, r1, r2);
    acc0 += w001 * r0; acc1 += w001 * r1; acc2 += w001 * r2;
    loadVoxelRows(grids, sbase + voxelIndex(x1, y0, z1, grid_dim) * 12u, r0, r1, r2);
    acc0 += w101 * r0; acc1 += w101 * r1; acc2 += w101 * r2;
    loadVoxelRows(grids, sbase + voxelIndex(x0, y1, z1, grid_dim) * 12u, r0, r1, r2);
    acc0 += w011 * r0; acc1 += w011 * r1; acc2 += w011 * r2;
    loadVoxelRows(grids, sbase + voxelIndex(x1, y1, z1, grid_dim) * 12u, r0, r1, r2);
    acc0 += w111 * r0; acc1 += w111 * r1; acc2 += w111 * r2;

    float4 c4 = float4(c_raw, 1.0);
    float3 c_adj = float3(dot(acc0, c4), dot(acc1, c4), dot(acc2, c4));
    adjusted_image[p] = float4(c_adj, raw.a);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void bilateralBackward(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gtid: SV_GroupThreadID,
    RWTexture2D<float4> raw_image,
    RWTexture2D<float4> image_gradient,
#if LOSS_MASK
    RWTexture2D<float4> target_image,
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
    [unroll] for (uint k = 0u; k < 12u; ++k)
        gs_vals[t * 12u + k] = 0u;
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
                float4 r0_a, r1_a, r2_a;
                float4 r0_b, r1_b, r2_b;

                // Accumulate z0 plane, z1 plane, and z-difference simultaneously.
                float4 az0_0 = float4(0.0), az0_1 = float4(0.0), az0_2 = float4(0.0);
                float4 az1_0 = float4(0.0), az1_1 = float4(0.0), az1_2 = float4(0.0);

                loadVoxelRows(grids, sbase + v000 * 12u, r0_a, r1_a, r2_a);
                loadVoxelRows(grids, sbase + v001 * 12u, r0_b, r1_b, r2_b);
                az0_0 += wxy00 * r0_a; az0_1 += wxy00 * r1_a; az0_2 += wxy00 * r2_a;
                az1_0 += wxy00 * r0_b; az1_1 += wxy00 * r1_b; az1_2 += wxy00 * r2_b;

                loadVoxelRows(grids, sbase + v100 * 12u, r0_a, r1_a, r2_a);
                loadVoxelRows(grids, sbase + v101 * 12u, r0_b, r1_b, r2_b);
                az0_0 += wxy10 * r0_a; az0_1 += wxy10 * r1_a; az0_2 += wxy10 * r2_a;
                az1_0 += wxy10 * r0_b; az1_1 += wxy10 * r1_b; az1_2 += wxy10 * r2_b;

                loadVoxelRows(grids, sbase + v010 * 12u, r0_a, r1_a, r2_a);
                loadVoxelRows(grids, sbase + v011 * 12u, r0_b, r1_b, r2_b);
                az0_0 += wxy01 * r0_a; az0_1 += wxy01 * r1_a; az0_2 += wxy01 * r2_a;
                az1_0 += wxy01 * r0_b; az1_1 += wxy01 * r1_b; az1_2 += wxy01 * r2_b;

                loadVoxelRows(grids, sbase + v110 * 12u, r0_a, r1_a, r2_a);
                loadVoxelRows(grids, sbase + v111 * 12u, r0_b, r1_b, r2_b);
                az0_0 += wxy11 * r0_a; az0_1 += wxy11 * r1_a; az0_2 += wxy11 * r2_a;
                az1_0 += wxy11 * r0_b; az1_1 += wxy11 * r1_b; az1_2 += wxy11 * r2_b;

                float4 A0 = wz0 * az0_0 + wz * az1_0;
                float4 A1 = wz0 * az0_1 + wz * az1_1;
                float4 A2 = wz0 * az0_2 + wz * az1_2;

                float4 c4 = float4(c_raw, 1.0);
                float3 dL_dc_raw =
                    A0.xyz * dL_dc_adj.x +
                    A1.xyz * dL_dc_adj.y +
                    A2.xyz * dL_dc_adj.z;

                if (g_raw > 0.0 && g_raw < 1.0)
                {
                    float3 dA_dz_c4 = float3(
                        dot(az1_0 - az0_0, c4),
                        dot(az1_1 - az0_1, c4),
                        dot(az1_2 - az0_2, c4));
                    float dL_dg = dot(dL_dc_adj, dA_dz_c4) * float(grid_dim.z - 1u);
                    dL_dc_raw += dL_dg * LUMA_WEIGHTS;
                }

                // Select-style finite guard: never propagate NaN/Inf.
                bool finite_grad = all(isfinite(dL_dc_raw));
                image_gradient[p] = float4(finite_grad ? dL_dc_raw : float3(0.0), grad_in.a);

                if (finite_grad)
                {
                    float g_mat[12] = {
                        dL_dc_adj.x * c4.x, dL_dc_adj.x * c4.y, dL_dc_adj.x * c4.z, dL_dc_adj.x,
                        dL_dc_adj.y * c4.x, dL_dc_adj.y * c4.y, dL_dc_adj.y * c4.z, dL_dc_adj.y,
                        dL_dc_adj.z * c4.x, dL_dc_adj.z * c4.y, dL_dc_adj.z * c4.z, dL_dc_adj.z,
                    };
                    accumulateCorner(v000, wxy00 * wz0, g_mat, grad_buf);
                    accumulateCorner(v100, wxy10 * wz0, g_mat, grad_buf);
                    accumulateCorner(v010, wxy01 * wz0, g_mat, grad_buf);
                    accumulateCorner(v110, wxy11 * wz0, g_mat, grad_buf);
                    accumulateCorner(v001, wxy00 * wz,  g_mat, grad_buf);
                    accumulateCorner(v101, wxy10 * wz,  g_mat, grad_buf);
                    accumulateCorner(v011, wxy01 * wz,  g_mat, grad_buf);
                    accumulateCorner(v111, wxy11 * wz,  g_mat, grad_buf);
                }
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint flushed_voxel = gs_keys[t];
    if (flushed_voxel != EMPTY_KEY)
    {
        uint gbase = flushed_voxel * 12u;
        [unroll] for (uint k = 0u; k < 12u; ++k)
        {
            uint bits = gs_vals[t * 12u + k];
            if (bits != 0u)
                atomicAddGlobalFloat(grad_buf, gbase + k, asfloat(bits));
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bilateralStepGrad(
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
    uint vbase = v * 12u;
    uint pbase = sbase + vbase;

    [unroll] for (uint k = 0u; k < 12u; ++k)
    {
        float g_data = asfloat(grad_buf[vbase + k]) * inv_pixels;
        grad_buf[vbase + k] = 0u;

        float val = grids[pbase + k];
        float g_tv = 0.0;
        if (tv_weight > 0.0)
        {
            if (ix > 0u)               g_tv += (val - grids[sbase + voxelIndex(ix - 1u, iy, iz, grid_dim) * 12u + k]);
            if (ix + 1u < grid_dim.x)  g_tv += (val - grids[sbase + voxelIndex(ix + 1u, iy, iz, grid_dim) * 12u + k]);
            if (iy > 0u)               g_tv += (val - grids[sbase + voxelIndex(ix, iy - 1u, iz, grid_dim) * 12u + k]);
            if (iy + 1u < grid_dim.y)  g_tv += (val - grids[sbase + voxelIndex(ix, iy + 1u, iz, grid_dim) * 12u + k]);
            if (iz > 0u)               g_tv += (val - grids[sbase + voxelIndex(ix, iy, iz - 1u, grid_dim) * 12u + k]);
            if (iz + 1u < grid_dim.z)  g_tv += (val - grids[sbase + voxelIndex(ix, iy, iz + 1u, grid_dim) * 12u + k]);
        }

        float g_id = id_weight * (val - identityEntry(k));
        step_grad_buf[vbase + k] = g_data + tv_weight * g_tv + g_id;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void bilateralStepAdam(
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

    uint vbase = v * 12u;
    uint pbase = slotFloatBase(slot_idx, grid_dim) + vbase;

    [unroll] for (uint k = 0u; k < 12u; ++k)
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
