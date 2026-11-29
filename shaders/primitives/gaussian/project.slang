// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_GAUSSIAN_PROJECT_SLANG
#define TRAINER_GAUSSIAN_PROJECT_SLANG

#include "../../common/types.slang"
#include "../../common/math.slang"
#include "../../core/interfaces.slang"

// Mean world -> view -> clip -> ndc -> pixel; single source of truth shared with mip/compute_3d_filter.slang.
[Differentiable]
void projectMeanToPixel(
    float3 mean,
    no_diff float4x4 world_to_view,
    no_diff float4x4 view_to_clip,
    no_diff float2 frame_dim,
    out float3 mean_vs,
    out float2 mean_2d,
    out float clip_w)     // clip-space w; callers cull on clip_w <= 0
{
    mean_vs = mul(world_to_view, float4(mean, 1.0)).xyz;
    float4 mean_clip = mul(view_to_clip, float4(mean_vs, 1.0));
    clip_w = mean_clip.w;
    float inv_w = 1.0 / clip_w;
    float2 ndc = mean_clip.xy * inv_w;
    mean_2d = (ndc * 0.5 + 0.5) * frame_dim;
}

// Perspective Jacobian J = d(pixel)/d(view) at the mean with the standard 1.3*tan_fov clamp;
// shared with structure-aware densification (densify/score_structure_aware.slang).
[Differentiable]
float3x3 projectionJacobian(
    float3 mean_vs,
    no_diff float4x4 view_to_clip,
    no_diff float2 frame_dim)
{
    float fx = view_to_clip[0][0] * frame_dim.x * 0.5;
    float fy = view_to_clip[1][1] * frame_dim.y * 0.5;

    float tan_fovx = 0.5 * frame_dim.x / abs(fx);
    float tan_fovy = 0.5 * frame_dim.y / abs(fy);

    float limx = 1.3 * tan_fovx;
    float limy = 1.3 * tan_fovy;
    float cx_tan = -view_to_clip[0][2] / view_to_clip[0][0];
    float cy_tan = -view_to_clip[1][2] / view_to_clip[1][1];
    float txtz = clamp(mean_vs.x / mean_vs.z, cx_tan - limx, cx_tan + limx);
    float tytz = clamp(mean_vs.y / mean_vs.z, cy_tan - limy, cy_tan + limy);

    return float3x3(
        fx / mean_vs.z, 0.0, -fx * txtz / mean_vs.z,
        0.0, fy / mean_vs.z, -fy * tytz / mean_vs.z,
        0.0, 0.0, 0.0
    );
}

[Differentiable]
void projectGaussian3DTo2D(
    float3 mean,
    float3 log_scale,
    float4 rot_quat,
    no_diff float4x4 world_to_view,
    no_diff float4x4 view_to_clip,
    no_diff float2 frame_dim,
    no_diff float filter_3D,     // Mip-Splatting 3D smoothing size (0 = off)
    no_diff float kernel_size,   // 2D low-pass dilation (0.3 vanilla / 0.1 mip)
    no_diff uint mip_enabled,    // gate the (differentiable) compensation
    out float2 mean_2d,
    out float3 cov2d,
    out float depth_vs,
    out float cov2d_det,
    out float opacity_compensation)   // Mip coef3d*coef2d (1.0 when off)
{
    float3 mean_vs;
    float clip_w;
    projectMeanToPixel(mean, world_to_view, view_to_clip, frame_dim, mean_vs, mean_2d, clip_w);
    depth_vs = mean_vs.z;

    // Mip-Splatting 3D smoothing filter: isotropic add of the world-space low-pass size in squared-scale space.
    float3 scale0 = exp(log_scale);
    float3 scale = sqrt(scale0 * scale0 + filter_3D * filter_3D);
    float3x3 Sigma3D = buildCovariance3D(scale, rot_quat);
    float3x3 W = float3x3(world_to_view);
    float3x3 Sigma_view = mul(W, mul(Sigma3D, transpose(W)));

    float3x3 J = projectionJacobian(mean_vs, view_to_clip, frame_dim);

    float3x3 cov2d_full = mul(J, mul(Sigma_view, transpose(J)));

    float a = cov2d_full[0][0] + kernel_size;
    float b = cov2d_full[0][1];
    float c = cov2d_full[1][1] + kernel_size;

    float max_radius = min(frame_dim.x, frame_dim.y);
    float max_lambda = max_radius * max_radius * 0.5;
    float mid = 0.5 * (a + c);
    float disc = sqrt(max((mid - a) * (mid - a) + b * b, 1e-12));
    float lambda1 = mid + disc;

    if (lambda1 > max_lambda)
    {
        float scale_factor = max_lambda / lambda1;
        a = (a - kernel_size) * scale_factor + kernel_size;
        b = b * scale_factor;
        c = (c - kernel_size) * scale_factor + kernel_size;
    }

    cov2d = float3(a, b, c);
    cov2d_det = a * c - b * b;

    // Differentiable Mip-Splatting compensation; the gate keeps vanilla exactly 1.0 with no spurious gradient.
    if (mip_enabled != 0u)
    {
        float3 s2 = scale0 * scale0;                 // pre-filter squared scale
        float3 s2f = s2 + filter_3D * filter_3D;
        float coef3d = sqrt((s2.x * s2.y * s2.z) / (s2f.x * s2f.y * s2f.z));
        // 2D compensation as in SADGS (the mip-splatting original differs slightly).
        float det1 = max(1e-6, cov2d_det);           // post-dilation det
        float det0 = max(1e-6, (a - kernel_size) * (c - kernel_size) - b * b);
        float coef2d = sqrt(det0 / (det1 + 1e-6));
        opacity_compensation = coef3d * coef2d;
    }
    else
    {
        opacity_compensation = 1.0;
    }
}

// Normalized intrinsics (fx, fy, cx, cy) in pixels stored inside proj_matrix.
float4 cameraIntrinsics(CameraData cam)
{
    return float4(
        cam.proj_matrix[0][0] * cam.image_size.x * 0.5,
        cam.proj_matrix[1][1] * cam.image_size.y * 0.5,
        (1.0 + cam.proj_matrix[0][2]) * cam.image_size.x * 0.5,
        (1.0 + cam.proj_matrix[1][2]) * cam.image_size.y * 0.5
    );
}

bool fisheyePointValid(float3 p_view, float max_theta)
{
    float r = length(p_view.xy);
    float dist = length(p_view);
    float theta = atan2(r, p_view.z);
    return dist > 1e-4 && theta <= max_theta;
}

// Equidistant fisheye mapping (x, y) -> (theta / r) * (x, y), pure value return (Slang #11160).
[Differentiable]
float2 fisheyeEquidistant(float3 p_view)
{
    float r2 = dot(p_view.xy, p_view.xy);
    if (r2 > 1e-8)
    {
        float r = sqrt(r2);
        float theta = atan2(r, p_view.z);
        return p_view.xy * (theta / r);
    }
    float z_safe = (p_view.z >= 0.0) ? max(p_view.z, 1e-6) : min(p_view.z, -1e-6);
    return p_view.xy / z_safe;
}

// COLMAP THIN_PRISM_FISHEYE distortion: k=(k1,k2,k3,k4), tp=(p1,p2,sx1,sy1).
[Differentiable]
float2 fisheyeThinPrismDistort(float2 uv, no_diff float4 k, no_diff float4 tp)
{
    float r2 = dot(uv, uv);
    float radial = 1.0 + r2 * (k.x + r2 * (k.y + r2 * (k.z + r2 * k.w)));
    float2 tan_prism = float2(
        2.0 * tp.x * uv.x * uv.y + tp.y * (r2 + 2.0 * uv.x * uv.x) + tp.z * r2,
        2.0 * tp.y * uv.x * uv.y + tp.x * (r2 + 2.0 * uv.y * uv.y) + tp.w * r2
    );
    return uv * radial + tan_prism;
}

[Differentiable]
float2 fisheyeThinPrismProject(float3 p_view, no_diff float4 intrins, no_diff float4 k, no_diff float4 tp)
{
    float2 uv = fisheyeThinPrismDistort(fisheyeEquidistant(p_view), k, tp);
    return float2(intrins.x * uv.x + intrins.z, intrins.y * uv.y + intrins.w);
}

// Camera-aware center projection used by mip/compute_3d_filter and structure scoring.
void projectMeanToPixelCam(
    float3 mean,
    no_diff CameraData cam,
    out float3 mean_vs,
    out float2 mean_2d,
    out float depth_out)
{
    if (cam.camera_model == CAMERA_MODEL_PINHOLE)
    {
        float clip_w;
        projectMeanToPixel(mean, cam.view_matrix, cam.proj_matrix, cam.image_size, mean_vs, mean_2d, clip_w);
        depth_out = (clip_w > 0.0) ? mean_vs.z : -1.0;
        return;
    }
    mean_vs = mul(cam.view_matrix, float4(mean, 1.0)).xyz;
    if (!fisheyePointValid(mean_vs, cam.max_theta))
    {
        mean_2d = float2(-1e6, -1e6);
        depth_out = -1.0;
        return;
    }
    mean_2d = fisheyeThinPrismProject(mean_vs, cameraIntrinsics(cam), cam.fisheye_k, cam.fisheye_tp);
    depth_out = length(mean_vs);
}

float _safeSigmaStep(float3 mean_vs, float3 step_vec, float theta_cap)
{
    float s = 1.0;
    [unroll]
    for (int it = 0; it < 3; ++it)
    {
        float3 pp = mean_vs + s * step_vec;
        float3 pm = mean_vs - s * step_vec;
        bool ok_p = length(pp) > 1e-4 && atan2(length(pp.xy), pp.z) <= theta_cap;
        bool ok_m = length(pm) > 1e-4 && atan2(length(pm.xy), pm.z) <= theta_cap;
        if (ok_p && ok_m)
            return s;
        s *= 0.5;
    }
    return 0.125;
}

[Differentiable]
void projectGaussian3DTo2DFisheye3DGUT(
    float3 mean,
    float3 log_scale,
    float4 rot_quat,
    no_diff CameraData cam,
    no_diff float filter_3D,
    no_diff float kernel_size,
    no_diff uint mip_enabled,
    out float2 mean_2d,
    out float3 cov2d,
    out float depth_vs,
    out float cov2d_det,
    out float opacity_compensation)
{
    float3 mean_vs = mul(cam.view_matrix, float4(mean, 1.0)).xyz;
    if (!no_diff(fisheyePointValid(mean_vs, cam.max_theta)))
    {
        mean_2d = float2(-1e6, -1e6);
        cov2d = float3(1.0, 0.0, 1.0);
        depth_vs = -1.0;
        cov2d_det = 1.0;
        opacity_compensation = 1.0;
        return;
    }

    float dist = length(mean_vs);
    depth_vs = dist;

    float3 scale0 = exp(log_scale);
    float3 scale = sqrt(scale0 * scale0 + filter_3D * filter_3D);
    float3x3 W = float3x3(cam.view_matrix);
    float3x3 R = matrixFromQuaternion(rot_quat);
    float3x3 WR = mul(W, R);

    float delta = 1.7320508075688772; // sqrt(3.0) for 3DGUT (alpha=1, beta=2, kappa=0)
    float3 step0 = float3(WR[0][0], WR[1][0], WR[2][0]) * (scale.x * delta);
    float3 step1 = float3(WR[0][1], WR[1][1], WR[2][1]) * (scale.y * delta);
    float3 step2 = float3(WR[0][2], WR[1][2], WR[2][2]) * (scale.z * delta);

    float theta_cap = min(cam.max_theta + 0.15, 3.05);
    float s0 = no_diff(_safeSigmaStep(mean_vs, step0, theta_cap));
    float s1 = no_diff(_safeSigmaStep(mean_vs, step1, theta_cap));
    float s2 = no_diff(_safeSigmaStep(mean_vs, step2, theta_cap));

    float4 intrins = no_diff(cameraIntrinsics(cam));
    float4 fk = cam.fisheye_k;
    float4 ftp = cam.fisheye_tp;

    float2 y0 = fisheyeThinPrismProject(mean_vs, intrins, fk, ftp);
    float2 y1 = fisheyeThinPrismProject(mean_vs + s0 * step0, intrins, fk, ftp);
    float2 y2 = fisheyeThinPrismProject(mean_vs - s0 * step0, intrins, fk, ftp);
    float2 y3 = fisheyeThinPrismProject(mean_vs + s1 * step1, intrins, fk, ftp);
    float2 y4 = fisheyeThinPrismProject(mean_vs - s1 * step1, intrins, fk, ftp);
    float2 y5 = fisheyeThinPrismProject(mean_vs + s2 * step2, intrins, fk, ftp);
    float2 y6 = fisheyeThinPrismProject(mean_vs - s2 * step2, intrins, fk, ftp);

    float w0 = 1.0 / (6.0 * s0 * s0);
    float w1 = 1.0 / (6.0 * s1 * s1);
    float w2 = 1.0 / (6.0 * s2 * s2);

    float2 d1p = y1 - y0, d1m = y2 - y0;
    float2 d2p = y3 - y0, d2m = y4 - y0;
    float2 d3p = y5 - y0, d3m = y6 - y0;

    float2 dm = w0 * (d1p + d1m) + w1 * (d2p + d2m) + w2 * (d3p + d3m);
    mean_2d = y0 + dm;

    float a = dm.x * dm.x + w0 * (d1p.x * d1p.x + d1m.x * d1m.x) + w1 * (d2p.x * d2p.x + d2m.x * d2m.x)
            + w2 * (d3p.x * d3p.x + d3m.x * d3m.x) + kernel_size;
    float b = dm.x * dm.y + w0 * (d1p.x * d1p.y + d1m.x * d1m.y) + w1 * (d2p.x * d2p.y + d2m.x * d2m.y)
            + w2 * (d3p.x * d3p.y + d3m.x * d3m.y);
    float c = dm.y * dm.y + w0 * (d1p.y * d1p.y + d1m.y * d1m.y) + w1 * (d2p.y * d2p.y + d2m.y * d2m.y)
            + w2 * (d3p.y * d3p.y + d3m.y * d3m.y) + kernel_size;

    float max_radius = min(cam.image_size.x, cam.image_size.y);
    float max_lambda = max_radius * max_radius * 0.5;
    float mid = 0.5 * (a + c);
    float disc = sqrt(max((mid - a) * (mid - a) + b * b, 1e-12));
    float lambda1 = mid + disc;
    if (lambda1 > max_lambda)
    {
        float scale_factor = max_lambda / lambda1;
        a = (a - kernel_size) * scale_factor + kernel_size;
        b = b * scale_factor;
        c = (c - kernel_size) * scale_factor + kernel_size;
    }

    cov2d = float3(a, b, c);
    cov2d_det = a * c - b * b;

    if (mip_enabled != 0u)
    {
        float3 s2_sq = scale0 * scale0;
        float3 s2f = s2_sq + filter_3D * filter_3D;
        float coef3d = sqrt((s2_sq.x * s2_sq.y * s2_sq.z) / (s2f.x * s2f.y * s2f.z));
        float det1 = max(1e-6, cov2d_det);
        float det0 = max(1e-6, (a - kernel_size) * (c - kernel_size) - b * b);
        float coef2d = sqrt(det0 / (det1 + 1e-6));
        opacity_compensation = coef3d * coef2d;
    }
    else
    {
        opacity_compensation = 1.0;
    }
}

// The Gaussian's geometry as an IProjectableModel (opacity/sh0 don't affect projection).
struct GaussianModel : IProjectableModel
{
    float3 mean;
    float3 log_scale;
    float4 rot_quat;

    [Differentiable]
    void projectInto(no_diff CameraData cam,
                     no_diff float filter_3D, no_diff float kernel_size, no_diff uint mip_enabled,
                     out float2 mean2d, out float3 cov2d, out float depth_vs,
                     out float cov2d_det, out float opacity_compensation)
    {
        if (cam.camera_model == CAMERA_MODEL_PINHOLE)
        {
            projectGaussian3DTo2D(mean, log_scale, rot_quat,
                cam.view_matrix, cam.proj_matrix, cam.image_size,
                filter_3D, kernel_size, mip_enabled,
                mean2d, cov2d, depth_vs, cov2d_det, opacity_compensation);
        }
        else
        {
            projectGaussian3DTo2DFisheye3DGUT(mean, log_scale, rot_quat,
                cam, filter_3D, kernel_size, mip_enabled,
                mean2d, cov2d, depth_vs, cov2d_det, opacity_compensation);
        }
    }
}

#endif // TRAINER_GAUSSIAN_PROJECT_SLANG