// Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

#ifndef TRAINER_CAMERA_SLANG
#define TRAINER_CAMERA_SLANG

static const uint CAMERA_MODEL_PINHOLE = 0u;
static const uint CAMERA_MODEL_FISHEYE_THIN_PRISM = 1u;

struct CameraData
{
    float4x4 view_matrix;   // world -> view
    float4x4 proj_matrix;   // view  -> clip (also stores fx/fy/cx/cy for fisheye)
    float2 image_size;      // width, height in pixels
    float lens_exponent;
    uint camera_model;      // 0 = pinhole, 1 = fisheye_thin_prism
    float4 fisheye_k;       // (k1, k2, k3, k4) radial-first
    float4 fisheye_tp;      // (p1, p2, sx1, sy1) tangential + thin-prism
    float max_theta;        // maximum valid off-axis angle in radians
    float3 _pad;

    // Ideal cos^4 falloff in gamma-2.2 RGB. For learned per-camera vignetting see Deutsch et al., PPISP (2026), sec. 4.2, https://arxiv.org/abs/2601.18336.
    float lensGain(uint2 pixel)
    {
        if (lens_exponent == 0.0 || camera_model != CAMERA_MODEL_PINHOLE) return 1.0;
        float2 center = (1.0 + float2(proj_matrix[0][2], proj_matrix[1][2])) * (0.5 * image_size);
        float2 inv_focal = 2.0 / (float2(proj_matrix[0][0], proj_matrix[1][1]) * image_size);
        float2 ray = (float2(pixel) + 0.5 - center) * inv_focal;
        return max(1e-30, pow(1.0 + dot(ray, ray), lens_exponent));  // Keep backward RGB division finite.
    }
};

#endif // TRAINER_CAMERA_SLANG
