// Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

// Physically-Plausible ISP (PPISP, Deutsch et al. 2026) photometric appearance module:
//   1. Sensor UV from full-frame uv_rect
//   2. Smooth sRGB -> linear
//   3. Per-frame exposure (1 param: e, init 0 -> exp2(0) = 1)
//   4. Per-lens radial vignetting (11 params: dcx, dcy + RGB a1,a2,a3, init 0 -> scale 1)
//   5. Per-frame white-balance / 3x3 chromaticity matrix M = I + deltaM (8 params, traceless deltaM, init 0 -> I)
//   6. Per-lens smooth monotonic rational toe-shoulder + gamma CRF (12 params: 4/ch tau, eta, gamma_raw, alpha, init 0 -> identity)
//   7. Smooth linear -> sRGB
//
// Backward uses zero-atomic 2-pass FP32 workgroup reduction (groupshared -> partial_grads -> active_grad)
// so it runs deterministically on MoltenVK, Vulkan, and D3D12 without 64-bit or float atomics.

#include "../common/loss_mask.slang"

static const uint PPISP_FRAME_PARAMS = 9u;
static const uint PPISP_LENS_PARAMS = 23u;
static const uint PPISP_TOTAL_GRADS = 32u;

static const float PPISP_LN2 = 0.6931471805599453;
static const float PPISP_VIG_FLOOR = 0.05;
static const float PPISP_CRF_LOG_BOUND = 4.0;

static const float PPISP_ADAM_BETA1 = 0.9;
static const float PPISP_ADAM_BETA2 = 0.999;
static const float PPISP_ADAM_EPS = 1e-8;

// ------------------------------------------------------------------ math helpers

float tanhSafe(float z)
{
    float e2 = exp(-2.0 * abs(z));
    return sign(z) * (1.0 - e2) / (1.0 + e2);
}

float sigmoidSafe(float z)
{
    float ez = exp(-abs(z));
    return (z >= 0.0) ? (1.0 / (1.0 + ez)) : (ez / (1.0 + ez));
}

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

float crfExpParam(float raw, out float d_param_draw)
{
    float t = tanhSafe(raw * 0.25);
    float val = exp(PPISP_CRF_LOG_BOUND * t);
    d_param_draw = val * (1.0 - t * t);
    return val;
}

// Smooth C1 monotonic CRF on (-inf, +inf) with exact identity f(x) = x at (0, 0, 0, 0).
float crfEvalScalar(
    float x,
    float tau, float eta, float gamma_raw, float alpha,
    out float df_dx, out float df_dtau, out float df_deta,
    out float df_dgamma, out float df_dalpha)
{
    float da_dtau, ds_deta, dg_dgamma;
    float a = crfExpParam(tau, da_dtau);
    float s = crfExpParam(eta, ds_deta);
    float g = crfExpParam(gamma_raw, dg_dgamma);

    float sig_a = sigmoidSafe(alpha);
    float b = 0.05 + 0.9 * sig_a;
    float db_dalpha = 0.9 * sig_a * (1.0 - sig_a);
    float om_b = 1.0 - b;

    float denom = s * b + a * om_b;
    float denom2 = denom * denom;
    float y_b = (s * b) / denom;
    float om_yb = (a * om_b) / denom;

    float dyb_da = -(s * b * om_b) / denom2;
    float dyb_ds = (a * b * om_b) / denom2;
    float dyb_db = (a * s) / denom2;

    float h, dh_dx, dh_da, dh_ds, dh_db;
    if (x < 0.0)
    {
        float d0 = a * denom;
        float d02 = d0 * d0;
        float slope0 = s / d0;
        h = x * slope0;
        dh_dx = slope0;
        dh_da = x * (-s * (denom + a * om_b) / d02);
        dh_ds = x * (om_b / denom2);
        dh_db = x * (-s * (s - a) / (a * denom2));
    }
    else if (x <= b)
    {
        float u = x / b;
        float q = a + (1.0 - a) * u;
        float q2 = q * q;
        float R = u / q;
        float dR_du = a / q2;
        float dR_da = -u * (1.0 - u) / q2;
        h = y_b * R;
        dh_dx = (y_b / b) * dR_du;
        dh_da = dyb_da * R + y_b * dR_da;
        dh_ds = dyb_ds * R;
        dh_db = dyb_db * R - dh_dx * u;
    }
    else if (x <= 1.0)
    {
        float v = (1.0 - x) / om_b;
        float q = s + (1.0 - s) * v;
        float q2 = q * q;
        float R = v / q;
        float dR_dv = s / q2;
        float dR_ds = -v * (1.0 - v) / q2;
        h = 1.0 - om_yb * R;
        dh_dx = (om_yb / om_b) * dR_dv;
        dh_da = dyb_da * R;
        dh_ds = dyb_ds * R - om_yb * dR_ds;
        dh_db = dyb_db * R - dh_dx * v;
    }
    else
    {
        float d1 = s * denom;
        float d12 = d1 * d1;
        float slope1 = a / d1;
        float xm1 = x - 1.0;
        h = 1.0 + xm1 * slope1;
        dh_dx = slope1;
        dh_da = xm1 * (b / denom2);
        dh_ds = xm1 * (-a * (denom + s * b) / d12);
        dh_db = xm1 * (-a * (s - a) / (s * denom2));
    }

    float f, df_dh, df_dg;
    if (h < 0.0)
    {
        f = h / g;
        df_dh = 1.0 / g;
        df_dg = -h / (g * g);
    }
    else if (h <= 1.0)
    {
        float qg = g + (1.0 - g) * h;
        float qg2 = qg * qg;
        f = h / qg;
        df_dh = g / qg2;
        df_dg = -h * (1.0 - h) / qg2;
    }
    else
    {
        f = 1.0 + g * (h - 1.0);
        df_dh = g;
        df_dg = h - 1.0;
    }

    df_dx = df_dh * dh_dx;
    df_dtau = df_dh * dh_da * da_dtau;
    df_deta = df_dh * dh_ds * ds_deta;
    df_dgamma = df_dg * dg_dgamma;
    df_dalpha = df_dh * dh_db * db_dalpha;
    return f;
}

float3x3 loadWbMatrix(StructuredBuffer<float> frame_params, uint f_base)
{
    float w0 = frame_params[f_base + 1u];
    float w1 = frame_params[f_base + 2u];
    float w2 = frame_params[f_base + 3u];
    float w3 = frame_params[f_base + 4u];
    float w4 = frame_params[f_base + 5u];
    float w5 = frame_params[f_base + 6u];
    float w6 = frame_params[f_base + 7u];
    float w7 = frame_params[f_base + 8u];
    return float3x3(
        1.0 + w0,  w1,             w2,
        w3,        1.0 - w0 - w7,  w4,
        w5,        w6,             1.0 + w7
    );
}

// ------------------------------------------------------------------ forward

[shader("compute")]
[numthreads(16, 16, 1)]
void ppispForward(
    uint3 dtid: SV_DispatchThreadID,
    Texture2D<float4> raw_image,
    RWTexture2D<float4> adjusted_image,
    StructuredBuffer<float> frame_params,
    StructuredBuffer<float> lens_params,
    uniform uint2 frame_dim,
    uniform uint frame_slot,
    uniform uint lens_slot,
    uniform float4 uv_rect,
    uniform float2 principal_uv)
{
    uint2 p = dtid.xy;
    if (p.x >= frame_dim.x || p.y >= frame_dim.y) return;

    float4 raw = raw_image[p];
    if (!all(isfinite(raw.rgb)))
    {
        adjusted_image[p] = raw;
        return;
    }

    uint f_base = frame_slot * PPISP_FRAME_PARAMS;
    uint l_base = lens_slot * PPISP_LENS_PARAMS;

    // 1. Sensor UV
    float2 uv = uv_rect.xy + ((float2(p) + 0.5) / float2(frame_dim)) * uv_rect.zw;

    // 2. Smooth sRGB -> linear
    float d_unused;
    float3 c0 = float3(
        srgbToLinearScalar(raw.r, d_unused),
        srgbToLinearScalar(raw.g, d_unused),
        srgbToLinearScalar(raw.b, d_unused)
    );

    // 3. Per-frame exposure
    float exp_scale = exp2(frame_params[f_base + 0u]);
    float3 c1 = c0 * exp_scale;

    // 4. Per-lens radial vignetting
    float2 vig_center = principal_uv + float2(lens_params[l_base + 0u], lens_params[l_base + 1u]);
    float2 delta = uv - vig_center;
    float r2 = dot(delta, delta) * 4.0;
    float r4 = r2 * r2;
    float r6 = r4 * r2;
    float3 vig;
    [unroll]
    for (uint c = 0u; c < 3u; ++c)
    {
        uint v_base = l_base + 2u + c * 3u;
        float raw_v = 1.0 + lens_params[v_base + 0u] * r2
                          + lens_params[v_base + 1u] * r4
                          + lens_params[v_base + 2u] * r6;
        vig[c] = max(raw_v, PPISP_VIG_FLOOR);
    }
    float3 c2 = vig * c1;

    // 5. Per-frame WB / 3x3 chromaticity
    float3x3 M = loadWbMatrix(frame_params, f_base);
    float3 c3 = mul(M, c2);

    // 6. Per-lens smooth monotonic CRF
    float3 c4;
    [unroll]
    for (uint c = 0u; c < 3u; ++c)
    {
        uint c_base = l_base + 11u + c * 4u;
        float df_dx, df_dtau, df_deta, df_dgamma, df_dalpha;
        c4[c] = crfEvalScalar(
            c3[c],
            lens_params[c_base + 0u],
            lens_params[c_base + 1u],
            lens_params[c_base + 2u],
            lens_params[c_base + 3u],
            df_dx, df_dtau, df_deta, df_dgamma, df_dalpha
        );
    }

    // 7. Smooth linear -> sRGB
    float3 out_rgb = float3(
        linearToSrgbScalar(c4.r, d_unused),
        linearToSrgbScalar(c4.g, d_unused),
        linearToSrgbScalar(c4.b, d_unused)
    );
    adjusted_image[p] = float4(out_rgb, raw.a);
}

// ------------------------------------------------------------------ backward

// 16 KiB shared memory (well within Metal's 32 KiB threadgroup memory limit).
groupshared float gs_reduce[16][256];

[shader("compute")]
[numthreads(16, 16, 1)]
void ppispBackward(
    uint3 dtid: SV_DispatchThreadID,
    uint3 gtid: SV_GroupThreadID,
    uint3 gid: SV_GroupID,
    Texture2D<float4> raw_image,
    RWTexture2D<float4> image_gradient,
    Texture2D<float4> target_image,
    StructuredBuffer<float> frame_params,
    StructuredBuffer<float> lens_params,
    RWStructuredBuffer<float> partial_grads,
    uniform uint2 frame_dim,
    uniform uint num_groups_x,
    uniform uint frame_slot,
    uniform uint lens_slot,
    uniform float4 uv_rect,
    uniform float2 principal_uv,
    uniform uint use_loss_mask)
{
    uint2 p = dtid.xy;
    uint tid = gtid.y * 16u + gtid.x;
    bool inside = (p.x < frame_dim.x) && (p.y < frame_dim.y);

    float4 raw = inside ? raw_image[p] : float4(0.0);
    float4 grad_in = inside ? image_gradient[p] : float4(0.0);

    bool keep = inside;
#if LOSS_MASK
    if (inside && use_loss_mask != 0u)
        keep = (target_image[p].a > 0.0);
#else
    if (inside && use_loss_mask != 0u)
        keep = (target_image[p].a > 0.0);
#endif

    bool active_px = keep && all(isfinite(raw.rgb)) && all(isfinite(grad_in.rgb));

    float local_grads[PPISP_TOTAL_GRADS];
    [unroll]
    for (uint k = 0u; k < PPISP_TOTAL_GRADS; ++k)
        local_grads[k] = 0.0;

    float3 out_grad_rgb = float3(0.0);

    if (active_px)
    {
        uint f_base = frame_slot * PPISP_FRAME_PARAMS;
        uint l_base = lens_slot * PPISP_LENS_PARAMS;

        // Forward values + local Jacobians
        float2 uv = uv_rect.xy + ((float2(p) + 0.5) / float2(frame_dim)) * uv_rect.zw;

        float3 dsrgb_draw;
        float3 c0 = float3(
            srgbToLinearScalar(raw.r, dsrgb_draw.r),
            srgbToLinearScalar(raw.g, dsrgb_draw.g),
            srgbToLinearScalar(raw.b, dsrgb_draw.b)
        );

        float exp_scale = exp2(frame_params[f_base + 0u]);
        float3 c1 = c0 * exp_scale;

        float2 vig_center = principal_uv + float2(lens_params[l_base + 0u], lens_params[l_base + 1u]);
        float2 delta = uv - vig_center;
        float r2 = dot(delta, delta) * 4.0;
        float r4 = r2 * r2;
        float r6 = r4 * r2;

        float3 raw_vig;
        float3 vig;
        [unroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            uint v_base = l_base + 2u + c * 3u;
            raw_vig[c] = 1.0 + lens_params[v_base + 0u] * r2
                             + lens_params[v_base + 1u] * r4
                             + lens_params[v_base + 2u] * r6;
            vig[c] = max(raw_vig[c], PPISP_VIG_FLOOR);
        }
        float3 c2 = vig * c1;

        float3x3 M = loadWbMatrix(frame_params, f_base);
        float3 c3 = mul(M, c2);

        float3 c4;
        float3 dcrf_dx, dcrf_dtau, dcrf_deta, dcrf_dgamma, dcrf_dalpha;
        [unroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            uint c_base = l_base + 11u + c * 4u;
            c4[c] = crfEvalScalar(
                c3[c],
                lens_params[c_base + 0u],
                lens_params[c_base + 1u],
                lens_params[c_base + 2u],
                lens_params[c_base + 3u],
                dcrf_dx[c], dcrf_dtau[c], dcrf_deta[c], dcrf_dgamma[c], dcrf_dalpha[c]
            );
        }

        float3 dls_dc4;
        float3 unused_out = float3(
            linearToSrgbScalar(c4.r, dls_dc4.r),
            linearToSrgbScalar(c4.g, dls_dc4.g),
            linearToSrgbScalar(c4.b, dls_dc4.b)
        );

        // Backward chain
        float3 g_c4 = grad_in.rgb * dls_dc4;
        float3 g_c3 = g_c4 * dcrf_dx;

        // CRF params -> lens grads [11..22] => global grad slots [20..31]
        [unroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            uint g_off = 9u + 11u + c * 4u;
            local_grads[g_off + 0u] = g_c4[c] * dcrf_dtau[c];
            local_grads[g_off + 1u] = g_c4[c] * dcrf_deta[c];
            local_grads[g_off + 2u] = g_c4[c] * dcrf_dgamma[c];
            local_grads[g_off + 3u] = g_c4[c] * dcrf_dalpha[c];
        }

        // WB M = I + deltaM(w0..w7) -> frame grads [1..8]
        local_grads[1] = g_c3.x * c2.x - g_c3.y * c2.y;
        local_grads[2] = g_c3.x * c2.y;
        local_grads[3] = g_c3.x * c2.z;
        local_grads[4] = g_c3.y * c2.x;
        local_grads[5] = g_c3.y * c2.z;
        local_grads[6] = g_c3.z * c2.x;
        local_grads[7] = g_c3.z * c2.y;
        local_grads[8] = -g_c3.y * c2.y + g_c3.z * c2.z;

        float3 g_c2 = mul(transpose(M), g_c3);

        // Vignetting -> lens grads [0..10] => global grad slots [9..19]
        float3 g_vig = g_c2 * c1;
        float g_r2 = 0.0;
        [unroll]
        for (uint c = 0u; c < 3u; ++c)
        {
            if (raw_vig[c] > PPISP_VIG_FLOOR)
            {
                float gv = g_vig[c];
                uint v_base = l_base + 2u + c * 3u;
                uint g_off = 9u + 2u + c * 3u;
                local_grads[g_off + 0u] = gv * r2;
                local_grads[g_off + 1u] = gv * r4;
                local_grads[g_off + 2u] = gv * r6;
                g_r2 += gv * (lens_params[v_base + 0u]
                              + 2.0 * lens_params[v_base + 1u] * r2
                              + 3.0 * lens_params[v_base + 2u] * r4);
            }
        }
        local_grads[9]  = g_r2 * (-8.0 * delta.x);
        local_grads[10] = g_r2 * (-8.0 * delta.y);

        float3 g_c1 = g_c2 * vig;

        // Exposure -> frame grad [0]
        local_grads[0] = dot(g_c1, c1) * PPISP_LN2;

        float3 g_c0 = g_c1 * exp_scale;
        float3 g_raw = g_c0 * dsrgb_draw;

        bool finite_out = all(isfinite(g_raw));
        [unroll]
        for (uint k = 0u; k < PPISP_TOTAL_GRADS; ++k)
            finite_out = finite_out && isfinite(local_grads[k]);

        if (finite_out)
        {
            out_grad_rgb = g_raw;
        }
        else
        {
            [unroll]
            for (uint k = 0u; k < PPISP_TOTAL_GRADS; ++k)
                local_grads[k] = 0.0;
        }
    }

    if (inside)
    {
        // Select-gated writeback: dropped/non-finite pixels get 0 RGB, preserving .a.
        float3 final_rgb = active_px ? out_grad_rgb : float3(0.0);
        image_gradient[p] = float4(final_rgb, grad_in.a);
    }

    // Two-chunk workgroup reduction (16 scalars per chunk) -> partial_grads (zero atomics).
    [unroll]
    for (uint chunk = 0u; chunk < 2u; ++chunk)
    {
        uint base = chunk * 16u;
        [unroll]
        for (uint k = 0u; k < 16u; ++k)
            gs_reduce[k][tid] = local_grads[base + k];
        GroupMemoryBarrierWithGroupSync();

        for (uint stride = 128u; stride > 0u; stride >>= 1u)
        {
            if (tid < stride)
            {
                [unroll]
                for (uint k = 0u; k < 16u; ++k)
                    gs_reduce[k][tid] += gs_reduce[k][tid + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (tid == 0u)
        {
            uint wg_idx = gid.y * num_groups_x + gid.x;
            uint out_base = wg_idx * PPISP_TOTAL_GRADS + base;
            [unroll]
            for (uint k = 0u; k < 16u; ++k)
                partial_grads[out_base + k] = gs_reduce[k][0];
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// ------------------------------------------------------------------ pass 2 reduction

groupshared float gs_sum[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void ppispReducePartial(
    uint3 gtid: SV_GroupThreadID,
    uint3 gid: SV_GroupID,
    StructuredBuffer<float> partial_grads,
    RWStructuredBuffer<float> active_frame_grad,
    RWStructuredBuffer<float> active_lens_grad,
    uniform uint num_groups)
{
    uint param_idx = gid.x;
    if (param_idx >= PPISP_TOTAL_GRADS) return;

    uint tid = gtid.x;
    float acc = 0.0;
    for (uint i = tid; i < num_groups; i += 256u)
        acc += partial_grads[i * PPISP_TOTAL_GRADS + param_idx];

    gs_sum[tid] = isfinite(acc) ? acc : 0.0;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
            gs_sum[tid] += gs_sum[tid + stride];
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
    {
        float total = isfinite(gs_sum[0]) ? gs_sum[0] : 0.0;
        if (param_idx < PPISP_FRAME_PARAMS)
            active_frame_grad[param_idx] += total;
        else
            active_lens_grad[param_idx - PPISP_FRAME_PARAMS] += total;
    }
}

// ------------------------------------------------------------------ Adam step & reset

groupshared uint gs_tf;
groupshared uint gs_tl;

[shader("compute")]
[numthreads(32, 1, 1)]
void ppispStep(
    uint3 gtid: SV_GroupThreadID,
    RWStructuredBuffer<float> frame_params,
    RWStructuredBuffer<float> frame_adam_m,
    RWStructuredBuffer<float> frame_adam_v,
    RWStructuredBuffer<uint> frame_step_count,
    RWStructuredBuffer<float> lens_params,
    RWStructuredBuffer<float> lens_adam_m,
    RWStructuredBuffer<float> lens_adam_v,
    RWStructuredBuffer<uint> lens_step_count,
    RWStructuredBuffer<float> active_frame_grad,
    RWStructuredBuffer<float> active_lens_grad,
    uniform uint frame_slot,
    uniform uint lens_slot,
    uniform uint update_lens,
    uniform float lr,
    uniform float inv_pixels,
    uniform float reg_weight)
{
    uint tid = gtid.x;
    if (tid == 0u)
    {
        uint tf = frame_step_count[frame_slot] + 1u;
        frame_step_count[frame_slot] = tf;
        gs_tf = tf;
        if (update_lens != 0u)
        {
            uint tl = lens_step_count[lens_slot] + 1u;
            lens_step_count[lens_slot] = tl;
            gs_tl = tl;
        }
        else
        {
            gs_tl = 1u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid < PPISP_FRAME_PARAMS)
    {
        float g_raw = active_frame_grad[tid];
        active_frame_grad[tid] = 0.0;
        if (isfinite(g_raw))
        {
            uint idx = frame_slot * PPISP_FRAME_PARAMS + tid;
            float p = frame_params[idx];
            float g = g_raw * inv_pixels + reg_weight * p;
            float m = PPISP_ADAM_BETA1 * frame_adam_m[idx] + (1.0 - PPISP_ADAM_BETA1) * g;
            float v = PPISP_ADAM_BETA2 * frame_adam_v[idx] + (1.0 - PPISP_ADAM_BETA2) * g * g;
            float bc1 = max(1.0 - pow(PPISP_ADAM_BETA1, float(gs_tf)), 1e-12);
            float bc2 = max(1.0 - pow(PPISP_ADAM_BETA2, float(gs_tf)), 1e-12);
            frame_adam_m[idx] = m;
            frame_adam_v[idx] = v;
            frame_params[idx] = p - lr * (m / bc1) / (sqrt(v / bc2) + PPISP_ADAM_EPS);
        }
    }
    else if (tid < PPISP_TOTAL_GRADS)
    {
        uint lk = tid - PPISP_FRAME_PARAMS;
        float g_raw = active_lens_grad[lk];
        active_lens_grad[lk] = 0.0;
        if (update_lens != 0u && isfinite(g_raw))
        {
            uint idx = lens_slot * PPISP_LENS_PARAMS + lk;
            float p = lens_params[idx];
            float g = g_raw * inv_pixels + reg_weight * p;
            float m = PPISP_ADAM_BETA1 * lens_adam_m[idx] + (1.0 - PPISP_ADAM_BETA1) * g;
            float v = PPISP_ADAM_BETA2 * lens_adam_v[idx] + (1.0 - PPISP_ADAM_BETA2) * g * g;
            float bc1 = max(1.0 - pow(PPISP_ADAM_BETA1, float(gs_tl)), 1e-12);
            float bc2 = max(1.0 - pow(PPISP_ADAM_BETA2, float(gs_tl)), 1e-12);
            lens_adam_m[idx] = m;
            lens_adam_v[idx] = v;
            lens_params[idx] = p - lr * (m / bc1) / (sqrt(v / bc2) + PPISP_ADAM_EPS);
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void ppispResetScratch(
    uint3 gtid: SV_GroupThreadID,
    RWStructuredBuffer<float> frame_params,
    RWStructuredBuffer<float> frame_adam_m,
    RWStructuredBuffer<float> frame_adam_v,
    RWStructuredBuffer<uint> frame_step_count,
    RWStructuredBuffer<float> active_frame_grad,
    RWStructuredBuffer<float> active_lens_grad,
    uniform uint scratch_slot)
{
    uint tid = gtid.x;
    if (tid == 0u)
        frame_step_count[scratch_slot] = 0u;
    if (tid < PPISP_FRAME_PARAMS)
    {
        uint idx = scratch_slot * PPISP_FRAME_PARAMS + tid;
        frame_params[idx] = 0.0;
        frame_adam_m[idx] = 0.0;
        frame_adam_v[idx] = 0.0;
        active_frame_grad[tid] = 0.0;
    }
    else if (tid < PPISP_TOTAL_GRADS)
    {
        active_lens_grad[tid - PPISP_FRAME_PARAMS] = 0.0;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ppispResetAll(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<float> frame_params,
    RWStructuredBuffer<float> frame_adam_m,
    RWStructuredBuffer<float> frame_adam_v,
    RWStructuredBuffer<uint> frame_step_count,
    RWStructuredBuffer<float> lens_params,
    RWStructuredBuffer<float> lens_adam_m,
    RWStructuredBuffer<float> lens_adam_v,
    RWStructuredBuffer<uint> lens_step_count,
    RWStructuredBuffer<float> active_frame_grad,
    RWStructuredBuffer<float> active_lens_grad,
    uniform uint frame_slots,
    uniform uint num_lenses)
{
    uint i = dtid.x;
    if (i < frame_slots)
        frame_step_count[i] = 0u;
    if (i < frame_slots * PPISP_FRAME_PARAMS)
    {
        frame_params[i] = 0.0;
        frame_adam_m[i] = 0.0;
        frame_adam_v[i] = 0.0;
    }
    if (i < num_lenses)
        lens_step_count[i] = 0u;
    if (i < num_lenses * PPISP_LENS_PARAMS)
    {
        lens_params[i] = 0.0;
        lens_adam_m[i] = 0.0;
        lens_adam_v[i] = 0.0;
    }
    if (i < PPISP_FRAME_PARAMS)
        active_frame_grad[i] = 0.0;
    if (i < PPISP_LENS_PARAMS)
        active_lens_grad[i] = 0.0;
}

// ------------------------------------------------------------------ anchoring

groupshared float gs_anchor[PPISP_FRAME_PARAMS][256];
groupshared uint gs_anchor_cnt[256];
groupshared uint gs_anchor_any_step;

[shader("compute")]
[numthreads(256, 1, 1)]
void ppispAnchorComputeMean(
    uint3 gtid: SV_GroupThreadID,
    StructuredBuffer<float> frame_params,
    StructuredBuffer<uint> frame_step_count,
    StructuredBuffer<uint> anchor_mask,
    RWStructuredBuffer<float> anchor_mean,
    uniform uint num_frames,
    uniform uint use_mask)
{
    uint tid = gtid.x;

    uint local_any = 0u;
    if (use_mask == 0u)
    {
        for (uint i = tid; i < num_frames; i += 256u)
            if (frame_step_count[i] > 0u)
                local_any = 1u;
    }
    gs_anchor_cnt[tid] = local_any;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
            gs_anchor_cnt[tid] += gs_anchor_cnt[tid + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
        gs_anchor_any_step = (gs_anchor_cnt[0] > 0u) ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();

    uint cnt = 0u;
    float acc[PPISP_FRAME_PARAMS];
    [unroll]
    for (uint k = 0u; k < PPISP_FRAME_PARAMS; ++k)
        acc[k] = 0.0;

    for (uint i = tid; i < num_frames; i += 256u)
    {
        bool sel = (use_mask != 0u)
            ? (anchor_mask[i] != 0u)
            : ((gs_anchor_any_step != 0u) ? (frame_step_count[i] > 0u) : true);
        if (sel)
        {
            cnt += 1u;
            uint base = i * PPISP_FRAME_PARAMS;
            [unroll]
            for (uint k = 0u; k < PPISP_FRAME_PARAMS; ++k)
                acc[k] += frame_params[base + k];
        }
    }

    gs_anchor_cnt[tid] = cnt;
    [unroll]
    for (uint k = 0u; k < PPISP_FRAME_PARAMS; ++k)
        gs_anchor[k][tid] = acc[k];
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (tid < stride)
        {
            gs_anchor_cnt[tid] += gs_anchor_cnt[tid + stride];
            [unroll]
            for (uint k = 0u; k < PPISP_FRAME_PARAMS; ++k)
                gs_anchor[k][tid] += gs_anchor[k][tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0u)
    {
        uint total_cnt = gs_anchor_cnt[0];
        uint mode = (total_cnt == 0u) ? 0u
                  : ((use_mask != 0u) ? 1u : ((gs_anchor_any_step != 0u) ? 1u : 2u));
        float inv = (total_cnt > 0u) ? (1.0 / float(total_cnt)) : 0.0;
        [unroll]
        for (uint k = 0u; k < PPISP_FRAME_PARAMS; ++k)
            anchor_mean[k] = gs_anchor[k][0] * inv;
        anchor_mean[PPISP_FRAME_PARAMS] = asfloat(mode);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ppispAnchorSubtractMean(
    uint3 dtid: SV_DispatchThreadID,
    RWStructuredBuffer<float> frame_params,
    StructuredBuffer<uint> frame_step_count,
    StructuredBuffer<uint> anchor_mask,
    StructuredBuffer<float> anchor_mean,
    uniform uint num_frames,
    uniform uint use_mask)
{
    uint i = dtid.x;
    if (i >= num_frames) return;

    uint mode = asuint(anchor_mean[PPISP_FRAME_PARAMS]);
    if (mode == 0u) return;

    bool sel = (use_mask != 0u)
        ? (anchor_mask[i] != 0u)
        : ((mode == 2u) || (frame_step_count[i] > 0u));
    if (!sel) return;

    uint base = i * PPISP_FRAME_PARAMS;
    [unroll]
    for (uint k = 0u; k < PPISP_FRAME_PARAMS; ++k)
        frame_params[base + k] -= anchor_mean[k];
}
