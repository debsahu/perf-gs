// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#include "../common/types.slang"
#include "../common/math.slang"
#include "../primitives/gaussian/project.slang"
#include "../common/loss_mask.slang"

static const float ETA_HIGH = 1.0;    // eta > this ⟹ under-resolved (split vote)
static const float ETA_LOW  = 0.1;    // eta < this ⟹ over-resolved (prune vote)
static const float EPS = 1e-8;
static const float COV_DILATION = 1e-8;

// Wang-hash uniform[0,1), as in split_and_clone.slang, so sampling is deterministic per (gaussian, view).
uint _wang_hash(uint x)
{
    x = (x ^ 61u) ^ (x >> 16u);
    x *= 9u;
    x = x ^ (x >> 4u);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15u);
    return x;
}
float _rand01(uint seed) { return float(_wang_hash(seed)) / 4294967295.0; }

float2 _randn2(uint seed)
{
    float u1 = max(_rand01(seed), 1e-7);
    float u2 = _rand01(seed + 1u);
    float r = sqrt(-2.0 * log(u1));
    float a = 6.28318530718 * u2;
    return float2(r * cos(a), r * sin(a));
}

float3 _sample_structure_bilinear(Texture2D<float4> tex, float2 p, uint2 dim)
{
    float2 pf = floor(p);
    int2 i0 = int2(pf);
    float2 f = p - pf;                 // bilinear weights in [0,1)
    int W = int(dim.x), H = int(dim.y);

    float3 acc = float3(0.0, 0.0, 0.0);
    // 4 taps; each out-of-bounds tap contributes 0 (zero padding).
    [unroll]
    for (int dy = 0; dy < 2; ++dy)
    {
        [unroll]
        for (int dx = 0; dx < 2; ++dx)
        {
            int tx = i0.x + dx;
            int ty = i0.y + dy;
            if (tx < 0 || tx >= W || ty < 0 || ty >= H) continue;
            float wx = (dx == 0) ? (1.0 - f.x) : f.x;
            float wy = (dy == 0) ? (1.0 - f.y) : f.y;
            acc += (wx * wy) * tex[int2(tx, ty)].xyz;
        }
    }
    return acc;
}

// Bilinear keep fraction at p from the field's .w (the target's keep mask under LOSS_MASK), over the taps inside
// the image only: a sample in the last pixel of a dropped border is dropped, whatever lies past the edge. A sample
// with no tap inside counts as kept: there is no mask there, and the unmasked rule then applies.
float _sample_keep_bilinear(Texture2D<float4> tex, float2 p, uint2 dim)
{
    float2 pf = floor(p);
    int2 i0 = int2(pf);
    float2 f = p - pf;
    int W = int(dim.x), H = int(dim.y);
    float keep = 0.0;
    float inside_weight = 0.0;
    [unroll]
    for (int dy = 0; dy < 2; ++dy)
    {
        [unroll]
        for (int dx = 0; dx < 2; ++dx)
        {
            int tx = i0.x + dx;
            int ty = i0.y + dy;
            if (tx < 0 || tx >= W || ty < 0 || ty >= H) continue;
            float w = ((dx == 0) ? (1.0 - f.x) : f.x) * ((dy == 0) ? (1.0 - f.y) : f.y);
            keep += w * tex[int2(tx, ty)].w;
            inside_weight += w;
        }
    }
    return inside_weight > 0.0 ? keep / inside_weight : 1.0;
}

// Top eigenvalue of the packed symmetric 2x2 tensor (Sxx, Sxy, Syy).
float _principal_eigenvalue(float3 s)
{
    float a = s.x, b = s.y, c = s.z;
    float mid = 0.5 * (a + c);
    float disc = sqrt(max((0.5 * (a - c)) * (0.5 * (a - c)) + b * b, 0.0));
    return mid + disc;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void scoreStructureAware(
    uint3 dtid: SV_DispatchThreadID,
    StructuredBuffer<Gaussian3D> gaussians,
    StructuredBuffer<uint> num_gaussians_counter,
    StructuredBuffer<CameraData> camera,
    Texture2D<float4> structure_tensor,
    StructuredBuffer<uint> tile_count_per_gaussian,
    StructuredBuffer<int64_t> grad_2d_x_iter,
    StructuredBuffer<int64_t> grad_2d_y_iter,
    RWStructuredBuffer<uint> eta_n_high, RWStructuredBuffer<uint> eta_n_low,
    RWStructuredBuffer<uint> eta_max_x, RWStructuredBuffer<uint> eta_max_y, RWStructuredBuffer<uint> eta_max_z,
    // Count of views in which this gaussian was on-screen / valid.
    RWStructuredBuffer<uint> eta_n_total,
    uniform float opacity_threshold,  // SADGS active-visibility test: sigmoid(opacity) > this (0.05)
    uniform float per_view_grad_thresh,
    uniform uint pass_idx,       // view index, for jitter decorrelation across views
    uniform uint max_splats)
{
    uint gaussian_idx = dtid.x;
    if (gaussian_idx >= max_splats) return;
    if (gaussian_idx >= num_gaussians_counter[0]) return;

    if (tile_count_per_gaussian[gaussian_idx] == 0u) return;

    Gaussian3D g = gaussians[gaussian_idx];
    if (1.0 / (1.0 + exp(-g.opacity)) <= opacity_threshold) return;

    CameraData cam = camera[0];
    float2 frame_dim = cam.image_size;

    if (per_view_grad_thresh > 0.0)
    {
        float gx = fromFixed(grad_2d_x_iter[gaussian_idx]) * (frame_dim.x * 0.5);
        float gy = fromFixed(grad_2d_y_iter[gaussian_idx]) * (frame_dim.y * 0.5);
        if (sqrt(gx * gx + gy * gy) < per_view_grad_thresh) return;
    }

    float3 mean_vs;
    float2 mean_px;
    float len_vx, len_vy, len_vz;
    float cov_xx, cov_xy, cov_yy;
    float3x3 W = float3x3(cam.view_matrix);
    float3x3 R = matrixFromQuaternion(g.rot_quat);
    float3 scale = exp(g.log_scale);

    if (cam.camera_model == CAMERA_MODEL_PINHOLE)
    {
        float clip_w;
        projectMeanToPixel(g.mean, cam.view_matrix, cam.proj_matrix, frame_dim, mean_vs, mean_px, clip_w);
        if (mean_vs.z <= 0.0) return;   // behind camera; no observation this view
        if (clip_w <= 0.0) return;      // behind clip plane

        float3x3 J = projectionJacobian(mean_vs, cam.proj_matrix, frame_dim);
        // A = J W R diag(scale). Its columns are the projected axis vectors v_k.
        float3x3 RS = float3x3(
            R[0][0] * scale.x, R[0][1] * scale.y, R[0][2] * scale.z,
            R[1][0] * scale.x, R[1][1] * scale.y, R[1][2] * scale.z,
            R[2][0] * scale.x, R[2][1] * scale.y, R[2][2] * scale.z
        );
        float3x3 A = mul(J, mul(W, RS));

        len_vx = sqrt(A[0][0] * A[0][0] + A[1][0] * A[1][0] + COV_DILATION);
        len_vy = sqrt(A[0][1] * A[0][1] + A[1][1] * A[1][1] + COV_DILATION);
        len_vz = sqrt(A[0][2] * A[0][2] + A[1][2] * A[1][2] + COV_DILATION);

        cov_xx = A[0][0] * A[0][0] + A[0][1] * A[0][1] + A[0][2] * A[0][2] + 0.3;
        cov_xy = A[0][0] * A[1][0] + A[0][1] * A[1][1] + A[0][2] * A[1][2];
        cov_yy = A[1][0] * A[1][0] + A[1][1] * A[1][1] + A[1][2] * A[1][2] + 0.3;
    }
    else
    {
        float depth_vs;
        projectMeanToPixelCam(g.mean, cam, mean_vs, mean_px, depth_vs);
        if (depth_vs <= 0.0) return;
        float3x3 WR = mul(W, R);
        float3 ax0 = float3(WR[0][0], WR[1][0], WR[2][0]) * scale.x;
        float3 ax1 = float3(WR[0][1], WR[1][1], WR[2][1]) * scale.y;
        float3 ax2 = float3(WR[0][2], WR[1][2], WR[2][2]) * scale.z;
        float theta_cap = min(cam.max_theta + 0.15, 3.05);
        float s0 = _safeSigmaStep(mean_vs, ax0, theta_cap);
        float s1 = _safeSigmaStep(mean_vs, ax1, theta_cap);
        float s2 = _safeSigmaStep(mean_vs, ax2, theta_cap);
        float4 intrins = cameraIntrinsics(cam);
        float2 v0 = (fisheyeThinPrismProject(mean_vs + s0 * ax0, intrins, cam.fisheye_k, cam.fisheye_tp)
                   - fisheyeThinPrismProject(mean_vs - s0 * ax0, intrins, cam.fisheye_k, cam.fisheye_tp)) * (0.5 / s0);
        float2 v1 = (fisheyeThinPrismProject(mean_vs + s1 * ax1, intrins, cam.fisheye_k, cam.fisheye_tp)
                   - fisheyeThinPrismProject(mean_vs - s1 * ax1, intrins, cam.fisheye_k, cam.fisheye_tp)) * (0.5 / s1);
        float2 v2 = (fisheyeThinPrismProject(mean_vs + s2 * ax2, intrins, cam.fisheye_k, cam.fisheye_tp)
                   - fisheyeThinPrismProject(mean_vs - s2 * ax2, intrins, cam.fisheye_k, cam.fisheye_tp)) * (0.5 / s2);
        len_vx = sqrt(dot(v0, v0) + COV_DILATION);
        len_vy = sqrt(dot(v1, v1) + COV_DILATION);
        len_vz = sqrt(dot(v2, v2) + COV_DILATION);
        cov_xx = v0.x * v0.x + v1.x * v1.x + v2.x * v2.x + 0.3;
        cov_xy = v0.x * v0.y + v1.x * v1.y + v2.x * v2.y;
        cov_yy = v0.y * v0.y + v1.y * v1.y + v2.y * v2.y + 0.3;
    }

    // Cholesky of the 2D covariance (as in SADGS).
    float L11 = sqrt(max(cov_xx, 1e-6));
    float L21 = cov_xy / L11;
    float L22 = sqrt(max(cov_yy - L21 * L21, 1e-6));

    uint seed = gaussian_idx * 2654435761u + pass_idx * 40503u;
    float2 eps = _randn2(seed);
    float2 sample_px = mean_px + float2(L11 * eps.x, L21 * eps.x + L22 * eps.y);

    uint2 dim;
    structure_tensor.GetDimensions(dim.x, dim.y);
#if LOSS_MASK
    // A sample landing on dropped pixels is no observation: it neither votes to split nor to
    // prune, and is not counted in eta_n_total. The field itself is built from the whole target,
    // so near a mask edge its blur (up to ~10 px) still mixes in dropped content.
    if (_sample_keep_bilinear(structure_tensor, sample_px, dim) < 0.5) return;
#endif
    float3 sbar = _sample_structure_bilinear(structure_tensor, sample_px, dim);

    float lambda1 = _principal_eigenvalue(sbar);
    float inv_lambda_min = sqrt(max(lambda1, 0.0)) + EPS;  // 1 / Lambda_min

    float eta_x = len_vx * inv_lambda_min;
    float eta_y = len_vy * inv_lambda_min;
    float eta_z = len_vz * inv_lambda_min;
    float eta_max_scalar = max(eta_x, max(eta_y, eta_z));

    record_observations(
        gaussian_idx, eta_x, eta_y, eta_z, eta_max_scalar,
        eta_n_high, eta_n_low, eta_max_x, eta_max_y, eta_max_z, eta_n_total
    );
    
}

void record_observations(uint gaussian_idx, float eta_x, float eta_y, float eta_z, float eta_max_scalar,
    RWStructuredBuffer<uint> eta_n_high, RWStructuredBuffer<uint> eta_n_low,
    RWStructuredBuffer<uint> eta_max_x, RWStructuredBuffer<uint> eta_max_y, RWStructuredBuffer<uint> eta_max_z,
    RWStructuredBuffer<uint> eta_n_total
)
{
    InterlockedAdd(eta_n_total[gaussian_idx], 1u);

    if (eta_max_scalar > ETA_HIGH) InterlockedAdd(eta_n_high[gaussian_idx], 1u);
    else if (eta_max_scalar <= ETA_LOW) InterlockedAdd(eta_n_low[gaussian_idx], 1u);

    // Per-axis max over views feeds the anisotropic split decision.
    InterlockedMax(eta_max_x[gaussian_idx], uint(max(eta_x, 0.0) * FIXED_SCALE));
    InterlockedMax(eta_max_y[gaussian_idx], uint(max(eta_y, 0.0) * FIXED_SCALE));
    InterlockedMax(eta_max_z[gaussian_idx], uint(max(eta_z, 0.0) * FIXED_SCALE));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void clearStructureScores(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<uint> eta_n_high, RWStructuredBuffer<uint> eta_n_low,
    RWStructuredBuffer<uint> eta_max_x, RWStructuredBuffer<uint> eta_max_y, RWStructuredBuffer<uint> eta_max_z,
    RWStructuredBuffer<uint> eta_n_total,
    uniform uint max_splats)
{
    uint i = dtid.x;
    if (i >= max_splats) return;
    eta_n_high[i] = 0u; eta_n_low[i] = 0u;
    eta_max_x[i] = 0u; eta_max_y[i] = 0u; eta_max_z[i] = 0u;
    eta_n_total[i] = 0u;
}
