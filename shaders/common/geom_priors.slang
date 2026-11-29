// Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

#ifndef TRAINER_GEOM_PRIORS_SLANG
#define TRAINER_GEOM_PRIORS_SLANG

// GEOM_PRIORS = 1 when the run has a depth, normal or depth-normal loss. The forward then
// composites two more per-splat quantities beside color, with the same blend weights:
//   n_i  the splat's unit normal in the camera frame (its smallest-scale axis, facing the camera)
//   s_i  its depth: the camera-frame z of the mean ("center"), or the plane offset dot(n_i, mean)
// into aux_image = (N, S) = (sum_i w_i n_i, sum_i w_i s_i). A dedicated reverse-bucket blend
// backward chains dL/d(N, S, A) through both the per-splat features and the blend weights.
// Off by default, and then every shader compiles exactly as without this header.
#ifndef GEOM_PRIORS
#define GEOM_PRIORS 0
#endif

#include "camera.slang"
#include "math.slang"

// 64-bit fixed-point add from two 32-bit atomics: add the low word, carry into the high word.
// Exact and order-independent modulo 2^64. Used for the geometry seeds on every backend,
// so this code never needs a native 64-bit atomic.
void geomAtomicAdd(RWStructuredBuffer<uint2> b, uint i, int64_t v)
{
    uint64_t u = uint64_t(v);
    uint lo = uint(u & 0xffffffffull);
    uint hi = uint(u >> 32);
    uint old;
    InterlockedAdd(b[i].x, lo, old);
    uint carry = ((old + lo) < old) ? 1u : 0u;
    InterlockedAdd(b[i].y, hi + carry);
}

int64_t geomLoad(uint2 v)
{
    return int64_t((uint64_t(v.y) << 32) | uint64_t(v.x));
}

static const float GEOM_FIXED_SCALE = 65536.0;
int64_t geomToFixed(float value) { return int64_t(value * GEOM_FIXED_SCALE); }
float geomFromFixed(int64_t value) { return float(value) * (1.0 / GEOM_FIXED_SCALE); }

// Index of the smallest of the three log scales; ties go to the lowest index.
uint geomMinAxis(float3 log_scale)
{
    uint k = 0u;
    if (log_scale.y < log_scale.x) k = 1u;
    if (log_scale.z < ((k == 0u) ? log_scale.x : log_scale.y)) k = 2u;
    return k;
}

float3 geomUnitAxis(uint k)
{
    return float3(k == 0u ? 1.0 : 0.0, k == 1u ? 1.0 : 0.0, k == 2u ? 1.0 : 0.0);
}

// Per-splat geometry feature (n.xyz, s). k (the smallest-scale axis) and sgn (the facing sign)
// are detached: they are chosen outside and passed in, so no gradient flows through the choice.
// plane = 0: s = camera-frame z of the mean (or ||mean_cam|| for fisheye). plane = 1: s = dot(n, mean_cam).
[Differentiable]
float4 geomFeature(float3 mean, float4 rot_quat, no_diff float4x4 world_to_view,
                   no_diff uint k, no_diff float sgn, no_diff uint plane, no_diff uint is_fisheye)
{
    float3 mean_cam = mul(world_to_view, float4(mean, 1.0)).xyz;
    float3 axis_world = mul(matrixFromQuaternion(rot_quat), geomUnitAxis(k));
    float3 n = sgn * mul(float3x3(world_to_view), axis_world);
    float center_d = (is_fisheye != 0u) ? sqrt(max(dot(mean_cam, mean_cam), 1e-12)) : mean_cam.z;
    float s = (plane != 0u) ? dot(n, mean_cam) : center_d;
    return float4(n, s);
}

// The facing sign of the splat's axis: the normal must point back along the splat's own view ray,
// dot(n, mean_cam) < 0. The ray through the mean is the test, never the optical axis.
float geomFacingSign(float3 mean, float4 rot_quat, float4x4 world_to_view, uint k)
{
    float3 mean_cam = mul(world_to_view, float4(mean, 1.0)).xyz;
    float3 n = mul(float3x3(world_to_view), mul(matrixFromQuaternion(rot_quat), geomUnitAxis(k)));
    return (dot(n, mean_cam) <= 0.0) ? 1.0 : -1.0;
}

// View ray through pixel-space point uv (pinhole: z = 1; fisheye: unit ray in camera frame, (0,0,0) if invalid).
float3 geomPixelRay(float2 uv, CameraData cam)
{
    float2 center = (1.0 + float2(cam.proj_matrix[0][2], cam.proj_matrix[1][2])) * (0.5 * cam.image_size);
    float2 focal = float2(cam.proj_matrix[0][0], cam.proj_matrix[1][1]) * (0.5 * cam.image_size);
    if (cam.camera_model == CAMERA_MODEL_PINHOLE)
        return float3((uv - center) / focal, 1.0);

    float2 xd = (uv - center) / focal;
    float k1 = cam.fisheye_k.x, k2 = cam.fisheye_k.y, k3 = cam.fisheye_k.z, k4 = cam.fisheye_k.w;
    float p1 = cam.fisheye_tp.x, p2 = cam.fisheye_tp.y, sx1 = cam.fisheye_tp.z, sy1 = cam.fisheye_tp.w;
    float ux = xd.x, uy = xd.y;
    [unroll]
    for (int it = 0; it < 6; ++it)
    {
        float r2 = ux * ux + uy * uy;
        float radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
        float drad = k1 + r2 * (2.0 * k2 + r2 * (3.0 * k3 + r2 * 4.0 * k4));
        float fx_val = ux * radial + 2.0 * p1 * ux * uy + p2 * (r2 + 2.0 * ux * ux) + sx1 * r2 - xd.x;
        float fy_val = uy * radial + 2.0 * p2 * ux * uy + p1 * (r2 + 2.0 * uy * uy) + sy1 * r2 - xd.y;
        float j00 = radial + 2.0 * ux * ux * drad + 2.0 * p1 * uy + 6.0 * p2 * ux + 2.0 * sx1 * ux;
        float j01 = 2.0 * ux * uy * drad + 2.0 * p1 * ux + 2.0 * p2 * uy + 2.0 * sx1 * uy;
        float j10 = 2.0 * ux * uy * drad + 2.0 * p2 * uy + 2.0 * p1 * ux + 2.0 * sy1 * ux;
        float j11 = radial + 2.0 * uy * uy * drad + 2.0 * p2 * ux + 6.0 * p1 * uy + 2.0 * sy1 * uy;
        float det = j00 * j11 - j01 * j10;
        if (abs(det) <= 1e-12) break;
        float inv_det = 1.0 / det;
        ux -= (j11 * fx_val - j01 * fy_val) * inv_det;
        uy -= (-j10 * fx_val + j00 * fy_val) * inv_det;
    }
    float theta = sqrt(ux * ux + uy * uy);
    if (theta > cam.max_theta)
        return float3(0.0);
    float sinc = (theta > 1e-4) ? (sin(theta) / theta) : (1.0 - theta * theta / 6.0);
    return normalize(float3(ux * sinc, uy * sinc, cos(theta)));
}

// Prior normal codes (uint8 per component) to a unit vector. Code 128 decodes to exactly 0, so
// (128, 128, 128) is the invalid sentinel (0, 0, 0). The loader converts every encoding to this one.
float3 geomDecodeNormal(uint3 code)
{
    float3 n = float3(code) * (2.0 / 255.0) - 1.0;
    return float3(code.x == 128u ? 0.0 : n.x, code.y == 128u ? 0.0 : n.y, code.z == 128u ? 0.0 : n.z);
}

#endif // TRAINER_GEOM_PRIORS_SLANG
