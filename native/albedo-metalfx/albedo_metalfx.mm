#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <simd/simd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <errno.h>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace albedo_metalfx {

static constexpr char kShmMagic[8] = {'A', 'L', 'B', 'E', 'D', 'O', '0', '1'};
static constexpr size_t kShmHeaderSize = 32;
static constexpr uint32_t kShmDtypeF32 = 1;
static constexpr uint32_t kShmDtypeU8 = 2;
static constexpr uint32_t kMaxShmDimension = 65536;
static constexpr uint64_t kMaxShmPayloadBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;

#if defined(__aarch64__)
using half_t = float16_t;
#else
using half_t = _Float16;
#endif

static_assert(sizeof(half_t) == 2, "half_t must be 16-bit IEEE 754 half precision");

// -----------------------------------------------------------------------------
// Embedded Metal Compute Shaders (self-contained, compiled once & binary-cached)
// -----------------------------------------------------------------------------

static const char* const kAlbedoMetalShaders = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct TonemapParams {
    uint width;
    uint height;
    uint flip_y;
    uint use_agx;
    uint force_opaque;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static inline float3 srgb_oetf(float3 c) {
    c = clamp(c, float3(0.0f), float3(1.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, c <= float3(0.0031308f));
}

// Blender 5.2 AgX Base (Rec.1886 -> sRGB display):
// Linear Rec.709 -> AgX inset -> log2 [min_ev=-10.0, max_ev=+6.5] ->
// 6th-order monotonic AgX Base sigmoid -> Rec.1886 decode -> AgX outset -> sRGB OETF.
static inline float3 agx_base_tonemap(float3 rgb) {
    rgb = max(rgb, float3(0.0f));

    // Row-major inset matrix (rows sum to 1.0, exact fit to Blender 5.2 AgX Base sRGB)
    float3 v;
    v.x = 0.5677736f * rgb.x + 0.3307276f * rgb.y + 0.1014988f * rgb.z;
    v.y = 0.1241972f * rgb.x + 0.7478902f * rgb.y + 0.1279126f * rgb.z;
    v.z = 0.1022390f * rgb.x + 0.2032165f * rgb.y + 0.6945445f * rgb.z;

    // AgX log2 encoding: min_ev = -10.0, max_ev = +6.5 around middle gray 0.18
    // log2(0.18 * 2^-10) = -12.4739311883, span = 16.5 stops
    constexpr float kMinLog2 = -12.4739311883f;
    constexpr float kInvRange = 1.0f / 16.5f;
    float3 t = clamp((log2(max(v, float3(1e-10f))) - kMinLog2) * kInvRange,
                     float3(0.0f), float3(1.0f));

    // 6th-order monotonic Blender AgX Base sigmoid via Horner's method (y(0)=0, y(1)=1)
    float3 y = fma(t, float3(37.1900821f), float3(-102.8057132f));
    y = fma(y, t, float3(98.3744238f));
    y = fma(y, t, float3(-37.6192177f));
    y = fma(y, t, float3(5.8620933f));
    y = fma(y, t, float3(-0.0016683f));
    y = clamp(y * t, float3(0.0f), float3(1.0f));

    // Rec.1886 power-2.4 linear decode + AgX outset matrix (rows sum to 1.0)
    float3 y_lin = pow(y, float3(2.4f));
    float3 out_lin;
    out_lin.x =  1.8918198f * y_lin.x - 0.7111592f * y_lin.y - 0.1806606f * y_lin.z;
    out_lin.y = -0.2370931f * y_lin.x + 1.3216722f * y_lin.y - 0.0845791f * y_lin.z;
    out_lin.z = -0.2287299f * y_lin.x - 0.3141957f * y_lin.y + 1.5429256f * y_lin.z;

    return srgb_oetf(out_lin);
}

kernel void agx_tonemap_rgba16f_to_rgba8(
    texture2d<half, access::read> src_tex [[texture(0)]],
    texture2d<half, access::write> dst_tex [[texture(1)]],
    constant TonemapParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    uint src_y = params.flip_y ? (params.height - 1u - gid.y) : gid.y;
    float4 c = float4(src_tex.read(uint2(gid.x, src_y)));
    float3 rgb = select(float3(0.0f), c.rgb, isfinite(c.rgb));
    float3 out_rgb = params.use_agx ? agx_base_tonemap(rgb) : srgb_oetf(rgb);
    float alpha = params.force_opaque
                      ? 1.0f
                      : (isfinite(c.a) ? clamp(c.a, 0.0f, 1.0f) : 1.0f);
    dst_tex.write(half4(half(out_rgb.x), half(out_rgb.y), half(out_rgb.z), half(alpha)), gid);
}

kernel void ocio_lut_tonemap_rgba16f_to_rgba8(
    texture2d<half, access::read> src_tex [[texture(0)]],
    texture2d<half, access::write> dst_tex [[texture(1)]],
    texture3d<half, access::sample> lut_tex [[texture(2)]],
    constant TonemapParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    constexpr sampler kLutSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr float kMinLog2 = -12.4739311883f;
    constexpr float kInvRange = 1.0f / 16.5f;

    uint src_y = params.flip_y ? (params.height - 1u - gid.y) : gid.y;
    float4 c = float4(src_tex.read(uint2(gid.x, src_y)));
    float3 rgb = max(select(float3(0.0f), c.rgb, isfinite(c.rgb)), float3(0.0f));
    float3 t = clamp((log2(max(rgb, float3(1e-10f))) - kMinLog2) * kInvRange,
                     float3(0.0f), float3(1.0f));
    float lut_n = float(lut_tex.get_width());
    float3 uvw = (t * (lut_n - 1.0f) + 0.5f) / lut_n;
    float3 out_rgb = clamp(float3(lut_tex.sample(kLutSampler, uvw).rgb),
                           float3(0.0f), float3(1.0f));
    float alpha = params.force_opaque
                      ? 1.0f
                      : (isfinite(c.a) ? clamp(c.a, 0.0f, 1.0f) : 1.0f);
    dst_tex.write(half4(half(out_rgb.x), half(out_rgb.y), half(out_rgb.z), half(alpha)), gid);
}

struct MotionParams {
    float4x4 curr_inv_view_proj;
    float4x4 prev_view_proj;
    uint width;
    uint height;
    uint depth_reversed;
    uint _pad;
};

kernel void compute_analytical_motion(
    texture2d<float, access::read> depth_tex [[texture(0)]],
    texture2d<half, access::write> motion_tex [[texture(1)]],
    constant MotionParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    float d = depth_tex.read(gid).x;
    bool is_sky = !isfinite(d) || (params.depth_reversed ? (d <= 0.0f) : (d >= 1.0f));
    if (is_sky) {
        motion_tex.write(half4(0.0h), gid);
        return;
    }

    float2 curr_px = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
    float ndc_x = (curr_px.x / float(params.width)) * 2.0f - 1.0f;
    float ndc_y = 1.0f - (curr_px.y / float(params.height)) * 2.0f;

    float4 world_h = params.curr_inv_view_proj * float4(ndc_x, ndc_y, d, 1.0f);
    if (!isfinite(world_h.w) || fabs(world_h.w) < 1e-7f) {
        motion_tex.write(half4(0.0h), gid);
        return;
    }
    float4 world_pos = float4(world_h.xyz / world_h.w, 1.0f);

    float4 prev_clip = params.prev_view_proj * world_pos;
    if (!isfinite(prev_clip.w) || prev_clip.w <= 1e-6f) {
        motion_tex.write(half4(0.0h), gid);
        return;
    }
    float2 prev_ndc = prev_clip.xy / prev_clip.w;
    float prev_px_x = (prev_ndc.x * 0.5f + 0.5f) * float(params.width);
    float prev_px_y = (0.5f - prev_ndc.y * 0.5f) * float(params.height);

    // MetalFX convention (motionVectorScale = 1.0): prev_pixel - curr_pixel
    float2 delta = float2(prev_px_x - curr_px.x, prev_px_y - curr_px.y);
    if (!isfinite(delta.x) || !isfinite(delta.y)) {
        delta = float2(0.0f);
    }
    delta = clamp(delta, float2(-65504.0f), float2(65504.0f));
    motion_tex.write(half4(half(delta.x), half(delta.y), 0.0h, 0.0h), gid);
}

struct RevealDetectParams {
    float4x4 inv_curr_view_to_clip;
    float4x4 prev_view_from_curr_view;
    float4x4 prev_clip_from_curr_view;
    uint width;
    uint height;
    uint depth_reversed;
    uint should_reset;
    uint has_camera_matrices;
    uint has_prev_camera;
    float motion_scale_x;
    float motion_scale_y;
};

struct RevealDilateParams {
    uint width;
    uint height;
    uint should_reset;
    uint _pad0;
};

static inline float3 reveal_perceptual_tm(float3 c) {
    float3 pos = max(select(float3(0.0f), c, isfinite(c)), float3(0.0f));
    float lum = dot(pos, float3(0.2126f, 0.7152f, 0.0722f));
    return pos / (1.0f + lum);
}

static inline float reveal_decode_linear_z(
    float d,
    uint2 gid,
    uint width,
    uint height,
    uint depth_reversed,
    uint has_camera_matrices,
    float4x4 inv_v2c,
    thread bool& out_is_sky,
    thread float3& out_view_pos) {
    // Match _cycles_depth_to_ndc(): exact 1.0 (or <= 0.0 when depth_reversed) is reserved
    // for sky while valid distant geometry is clamped strictly below 1.0 (nextafter(1.0f, 0.0f)).
    out_is_sky = !isfinite(d) || (depth_reversed != 0u ? (d <= 0.0f) : (d >= 1.0f));
    out_view_pos = float3(0.0f);
    if (out_is_sky) {
        return 0.0f;
    }
    if (has_camera_matrices != 0u) {
        float ndc_x = ((float(gid.x) + 0.5f) / float(width)) * 2.0f - 1.0f;
        float ndc_y = 1.0f - ((float(gid.y) + 0.5f) / float(height)) * 2.0f;
        float4 vh = inv_v2c * float4(ndc_x, ndc_y, d, 1.0f);
        if (isfinite(vh.w) && fabs(vh.w) > 1e-7f) {
            float3 vp = vh.xyz / vh.w;
            if (all(isfinite(vp)) && (-vp.z) > 1e-5f) {
                out_view_pos = vp;
                return -vp.z;
            }
        }
    }
    float inv_z = depth_reversed != 0u ? d : (1.0f - d);
    return 1.0f / max(inv_z, 1e-7f);
}

// Stage 1: Independent input-history G-buffer disocclusion + moving-boundary reactive detector.
// Checks linear view-space depth (camera-motion compensated), world normal, total albedo,
// roughness class, 3x3 motion gradients (moving silhouettes), and 3x3 depth/normal-guided
// perceptual radiance changes (moving reflections / shadows / animated lights).
kernel void reveal_mask_detect(
    texture2d<float, access::read> depth [[texture(0)]],
    texture2d<half, access::read> color [[texture(1)]],
    texture2d<half, access::read> motion [[texture(2)]],
    texture2d<half, access::read> diffuse_alb [[texture(3)]],
    texture2d<half, access::read> specular_alb [[texture(4)]],
    texture2d<half, access::read> normal_tex [[texture(5)]],
    texture2d<half, access::read> roughness_tex [[texture(6)]],
    texture2d<float, access::read> prev_depth_nrm [[texture(7)]],
    texture2d<half, access::read> prev_alb_rough [[texture(8)]],
    texture2d<half, access::read> prev_tm_col [[texture(9)]],
    texture2d<float, access::write> curr_depth_nrm [[texture(10)]],
    texture2d<half, access::write> curr_alb_rough [[texture(11)]],
    texture2d<half, access::write> curr_tm_col [[texture(12)]],
    texture2d<float, access::write> raw_mask [[texture(13)]],
    constant RevealDetectParams& params [[buffer(0)]],
    device atomic_uint* disocc_counter [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    const bool in_bounds = (gid.x < params.width && gid.y < params.height);
    uint hard_disocc_flag = 0u;

    if (in_bounds) {
        bool is_sky = false;
        float3 curr_view_pos = float3(0.0f);
        float curr_z = reveal_decode_linear_z(
            depth.read(gid).r,
            gid,
            params.width,
            params.height,
            params.depth_reversed,
            params.has_camera_matrices,
            params.inv_curr_view_to_clip,
            is_sky,
            curr_view_pos);

        float3 curr_nrm = select(float3(0.0f), float3(normal_tex.read(gid).rgb),
                                 isfinite(float3(normal_tex.read(gid).rgb)));
        float nrm_len_sq = dot(curr_nrm, curr_nrm);
        bool has_curr_nrm = (!is_sky && nrm_len_sq > 1e-6f);
        curr_nrm = has_curr_nrm ? (curr_nrm * rsqrt(nrm_len_sq)) : float3(0.0f);

        float3 curr_diff = max(select(float3(0.0f), float3(diffuse_alb.read(gid).rgb),
                                      isfinite(float3(diffuse_alb.read(gid).rgb))),
                               float3(0.0f));
        float3 curr_spec = max(select(float3(0.0f), float3(specular_alb.read(gid).rgb),
                                      isfinite(float3(specular_alb.read(gid).rgb))),
                               float3(0.0f));
        float3 curr_alb = clamp(curr_diff + curr_spec, float3(0.0f), float3(2.0f));
        float curr_rough_raw = float(roughness_tex.read(gid).r);
        float curr_rough = isfinite(curr_rough_raw) ? clamp(curr_rough_raw, 0.0f, 1.0f) : 0.5f;

        float3 curr_tm_px = reveal_perceptual_tm(float3(color.read(gid).rgb));
        float3 tm_sum = curr_tm_px;
        float tm_w_sum = 1.0f;
        float tm_max_luma = dot(curr_tm_px, float3(0.2126f, 0.7152f, 0.0722f));

        float2 mv_scale = float2(params.motion_scale_x, params.motion_scale_y);
        float2 mv_raw = float2(motion.read(gid).xy);
        bool mv_finite = all(isfinite(mv_raw));
        float2 mv = mv_finite ? (mv_raw * mv_scale) : float2(0.0f);
        float max_mv_diff = 0.0f;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int nx = clamp(int(gid.x) + dx, 0, int(params.width) - 1);
                int ny = clamp(int(gid.y) + dy, 0, int(params.height) - 1);
                uint2 nb = uint2(uint(nx), uint(ny));

                float2 nb_mv_raw = float2(motion.read(nb).xy);
                if (all(isfinite(nb_mv_raw))) {
                    max_mv_diff = max(max_mv_diff, length(nb_mv_raw * mv_scale - mv));
                }

                bool nb_sky = false;
                float3 nb_vp = float3(0.0f);
                float nb_z = reveal_decode_linear_z(
                    depth.read(nb).r,
                    nb,
                    params.width,
                    params.height,
                    params.depth_reversed,
                    params.has_camera_matrices,
                    params.inv_curr_view_to_clip,
                    nb_sky,
                    nb_vp);
                if (nb_sky != is_sky) continue;
                if (!is_sky) {
                    if (fabs(nb_z - curr_z) > 0.08f * max(nb_z, curr_z)) continue;
                    if (has_curr_nrm) {
                        float3 nb_n = select(float3(0.0f), float3(normal_tex.read(nb).rgb),
                                             isfinite(float3(normal_tex.read(nb).rgb)));
                        float nl2 = dot(nb_n, nb_n);
                        if (nl2 > 1e-6f && dot(curr_nrm, nb_n * rsqrt(nl2)) < 0.70f) continue;
                    }
                }
                float3 nb_tm = reveal_perceptual_tm(float3(color.read(nb).rgb));
                tm_sum += nb_tm;
                tm_w_sum += 1.0f;
                tm_max_luma = max(tm_max_luma, dot(nb_tm, float3(0.2126f, 0.7152f, 0.0722f)));
            }
        }
        float3 curr_tm_mean = tm_sum / tm_w_sum;

        curr_depth_nrm.write(float4(curr_nrm.x, curr_nrm.y, curr_nrm.z, curr_z), gid);
        curr_alb_rough.write(
            half4(half(curr_alb.x), half(curr_alb.y), half(curr_alb.z), half(curr_rough)), gid);
        curr_tm_col.write(
            half4(half(curr_tm_mean.x), half(curr_tm_mean.y), half(curr_tm_mean.z), half(tm_max_luma)),
            gid);

        if (params.should_reset != 0u) {
            raw_mask.write(float4(1.0f, 0.0f, 0.0f, 0.0f), gid);
        } else {
            bool hard_disocc = !mv_finite;
            bool is_motion_boundary = (max_mv_diff > 1.25f);
            float soft_reactive = 0.0f;

            float2 p = float2(gid) + mv;
            if (!all(isfinite(p)) || p.x < -0.5f || p.y < -0.5f ||
                p.x > float(params.width) - 0.5f || p.y > float(params.height) - 0.5f) {
                hard_disocc = true;
            }

            if (!hard_disocc) {
                float expected_prev_z = curr_z;
                float depth_tol = 0.06f;
                if (!is_sky && params.has_camera_matrices != 0u && params.has_prev_camera != 0u) {
                    float4 prev_view = params.prev_view_from_curr_view * float4(curr_view_pos, 1.0f);
                    if (isfinite(prev_view.z) && (-prev_view.z) > 1e-5f) {
                        expected_prev_z = -prev_view.z;
                    }
                    float4 prev_clip = params.prev_clip_from_curr_view * float4(curr_view_pos, 1.0f);
                    if (isfinite(prev_clip.w) && prev_clip.w > 1e-6f) {
                        float2 prev_ndc = prev_clip.xy / prev_clip.w;
                        float2 curr_px = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
                        float2 cam_mv = float2(
                            (prev_ndc.x * 0.5f + 0.5f) * float(params.width) - curr_px.x,
                            (0.5f - prev_ndc.y * 0.5f) * float(params.height) - curr_px.y);
                        float dyn_mag = length(mv - cam_mv);
                        depth_tol = (dyn_mag > 0.75f)
                                        ? clamp(0.08f + 0.006f * dyn_mag, 0.08f, 0.20f)
                                        : 0.045f;
                    }
                }

                float2 p_clamped = clamp(
                    p, float2(0.0f), float2(float(params.width - 1u), float(params.height - 1u)));
                float2 pf = floor(p_clamped);
                float2 frac = p_clamped - pf;
                int2 base = int2(pf);
                float bw[4] = {
                    (1.0f - frac.x) * (1.0f - frac.y),
                    frac.x * (1.0f - frac.y),
                    (1.0f - frac.x) * frac.y,
                    frac.x * frac.y,
                };

                float3 prev_tm_acc = float3(0.0f);
                float prev_tm_max_luma = 0.0f;
                float prev_tm_w = 0.0f;

                for (uint i = 0u; i < 4u; ++i) {
                    if (bw[i] <= 0.05f) continue;
                    int2 tq = clamp(
                        base + int2(int(i & 1u), int(i >> 1u)),
                        int2(0),
                        int2(int(params.width) - 1, int(params.height) - 1));
                    float4 old_dn = prev_depth_nrm.read(uint2(tq));
                    float4 old_ar = float4(prev_alb_rough.read(uint2(tq)));
                    float4 old_tm = float4(prev_tm_col.read(uint2(tq)));
                    if (!all(isfinite(old_dn)) || !all(isfinite(old_ar)) || !all(isfinite(old_tm))) {
                        hard_disocc = true;
                        break;
                    }
                    float old_z = old_dn.w;
                    bool old_is_sky = (old_z <= 0.0f);
                    if (old_is_sky != is_sky) {
                        hard_disocc = true;
                        break;
                    }
                    if (!is_sky) {
                        float rel_dz = fabs(old_z - expected_prev_z) / max(old_z, expected_prev_z);
                        if (rel_dz > depth_tol) {
                            hard_disocc = true;
                            break;
                        }
                        float3 old_n = old_dn.xyz;
                        float old_n_len_sq = dot(old_n, old_n);
                        if (has_curr_nrm && old_n_len_sq > 1e-4f) {
                            if (dot(curr_nrm, old_n * rsqrt(old_n_len_sq)) < 0.80f) {
                                hard_disocc = true;
                                break;
                            }
                        }
                        float3 old_alb = old_ar.rgb;
                        float dalb = length(curr_alb - old_alb);
                        float alb_tol = 0.14f + 0.20f * max(length(curr_alb), length(old_alb));
                        if (dalb > alb_tol) {
                            hard_disocc = true;
                            break;
                        }
                        if (fabs(curr_rough - old_ar.a) > 0.35f) {
                            hard_disocc = true;
                            break;
                        }
                    }
                    prev_tm_acc += old_tm.rgb * bw[i];
                    prev_tm_max_luma = max(prev_tm_max_luma, old_tm.a);
                    prev_tm_w += bw[i];
                }

                if (!hard_disocc && prev_tm_w > 1e-4f) {
                    float3 prev_tm_mean = prev_tm_acc / prev_tm_w;
                    float3 tm_diff = fabs(curr_tm_mean - prev_tm_mean);
                    float max_tm_diff = max(tm_diff.x, max(tm_diff.y, tm_diff.z));
                    bool is_glossy =
                        (curr_rough < 0.25f) ||
                        (max(curr_spec.x, max(curr_spec.y, curr_spec.z)) > 0.15f);
                    soft_reactive = is_glossy ? smoothstep(0.06f, 0.16f, max_tm_diff)
                                              : smoothstep(0.11f, 0.26f, max_tm_diff);
                    float curr_px_luma = dot(curr_tm_px, float3(0.2126f, 0.7152f, 0.0722f));
                    if (curr_px_luma > 0.55f && fabs(curr_px_luma - prev_tm_max_luma) > 0.25f) {
                        soft_reactive = 1.0f;
                    }
                }
            }

            hard_disocc_flag = hard_disocc ? 1u : 0u;
            bool structural = hard_disocc || is_motion_boundary;
            float total_r = structural ? 1.0f : soft_reactive;
            raw_mask.write(float4(total_r, structural ? 1.0f : 0.0f, 0.0f, 0.0f), gid);
        }
    }

    uint sg_disocc = simd_sum(hard_disocc_flag);
    if (simd_is_first() && sg_disocc > 0u) {
        atomic_fetch_add_explicit(disocc_counter, sg_disocc, memory_order_relaxed);
    }
}

// Stage 2: 5x5 rounded-disk dilation of structural disocclusions & moving silhouettes
// (plus 3x3 dilation of soft reflection/shadow reactivity) and >60% scene-cut promotion.
kernel void reveal_mask_dilate(
    texture2d<float, access::read> raw_mask [[texture(0)]],
    texture2d<float, access::write> reactive_mask [[texture(1)]],
    device const uint* disocc_counter [[buffer(0)]],
    constant RevealDilateParams& params [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) return;
    uint total_px = params.width * params.height;
    if (params.should_reset != 0u ||
        (total_px > 0u && float(disocc_counter[0]) > 0.60f * float(total_px))) {
        reactive_mask.write(float4(1.0f, 0.0f, 0.0f, 0.0f), gid);
        return;
    }

    float out_r = raw_mask.read(gid).x;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            int d2 = dx * dx + dy * dy;
            if (d2 > 5) continue;
            int nx = clamp(int(gid.x) + dx, 0, int(params.width) - 1);
            int ny = clamp(int(gid.y) + dy, 0, int(params.height) - 1);
            float2 raw = raw_mask.read(uint2(uint(nx), uint(ny))).xy;
            if (raw.y > 0.5f) {
                out_r = 1.0f;
                break;
            }
            if (d2 <= 2) {
                out_r = max(out_r, raw.x * ((d2 == 0) ? 1.0f : 0.85f));
            }
        }
        if (out_r >= 1.0f) break;
    }
    reactive_mask.write(float4(clamp(out_r, 0.0f, 1.0f), 0.0f, 0.0f, 0.0f), gid);
}

kernel void clear_motion_zero(
    texture2d<half, access::write> motion_tex [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= motion_tex.get_width() || gid.y >= motion_tex.get_height()) {
        return;
    }
    motion_tex.write(half4(0.0h), gid);
}

// -----------------------------------------------------------------------------
// High-precision double-float (Knuth TwoSum + fma TwoProd) GPU Gram reduction
// Compiled with MTLMathModeSafe so error-free transformations remain exact.
// -----------------------------------------------------------------------------

static inline float2 df_add(float2 a, float b) {
    float s = a.x + b;
    float v = s - a.x;
    float e = (a.x - (s - v)) + (b - v);
    float lo = a.y + e;
    float hi = s + lo;
    return float2(hi, lo - (hi - s));
}

static inline float2 df_add_df(float2 a, float2 b) {
    float s = a.x + b.x;
    float v = s - a.x;
    float e = (a.x - (s - v)) + (b.x - v);
    float lo = a.y + b.y + e;
    float hi = s + lo;
    return float2(hi, lo - (hi - s));
}

static inline float2 df_mul(float a, float b) {
    float p = a * b;
    return float2(p, fma(a, b, -p));
}

static inline float2 df_mul_df(float2 a, float2 b) {
    float p = a.x * b.x;
    float e = fma(a.x, b.x, -p) + a.x * b.y + a.y * b.x;
    float hi = p + e;
    return float2(hi, e - (hi - p));
}

static inline float2 df_fma(float2 acc, float a, float b) {
    return df_add_df(acc, df_mul(a, b));
}

static inline float2 df_fma_weighted(float2 acc, float a, float b, float2 w) {
    return df_add_df(acc, df_mul_df(df_mul(a, b), w));
}

struct GramMaxParams {
    uint num_pixels;
    uint num_lights;
    uint has_b0;
    uint _pad;
};

kernel void gram_compute_max_rgb(
    device const float* basis_buf [[buffer(0)]],
    device const float* b0_buf [[buffer(1)]],
    device float2* max_rgb_out [[buffer(2)]],
    constant GramMaxParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= params.num_pixels) {
        return;
    }
    const ulong stride = ulong(params.num_pixels) * 3ul;
    const ulong off = ulong(gid) * 3ul;

    float2 sr = float2(0.0f);
    float2 sg = float2(0.0f);
    float2 sb = float2(0.0f);
    if (params.has_b0 != 0u) {
        sr = float2(b0_buf[off + 0ul], 0.0f);
        sg = float2(b0_buf[off + 1ul], 0.0f);
        sb = float2(b0_buf[off + 2ul], 0.0f);
    }
    for (uint k = 0u; k < params.num_lights; ++k) {
        ulong base = ulong(k) * stride + off;
        sr = df_add(sr, basis_buf[base + 0ul]);
        sg = df_add(sg, basis_buf[base + 1ul]);
        sb = df_add(sb, basis_buf[base + 2ul]);
    }
    float2 best = sr;
    if ((sg.x > best.x) || (sg.x == best.x && sg.y > best.y)) {
        best = sg;
    }
    if ((sb.x > best.x) || (sb.x == best.x && sb.y > best.y)) {
        best = sb;
    }
    max_rgb_out[gid] = best;
}

struct GramWeightParams {
    uint num_pixels;
    float inv_tau_hi;
    float inv_tau_lo;
    uint _pad;
};

// Exact double-float reciprocal 1 / d (one Newton-Raphson refinement step from float32 rcp)
static inline float2 df_rcp(float2 d) {
    float q0 = 1.0f / d.x;
    float2 prod = df_mul_df(d, float2(q0, 0.0f));
    float2 rem = df_add_df(float2(1.0f, 0.0f), float2(-prod.x, -prod.y));
    float q1 = (rem.x + rem.y) * q0;
    float hi = q0 + q1;
    return float2(hi, q1 - (hi - q0));
}

kernel void gram_compute_glint_weights(
    device const float2* max_rgb [[buffer(0)]],
    device float2* weights_out [[buffer(1)]],
    constant GramWeightParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= params.num_pixels) {
        return;
    }
    float2 inv_tau = float2(params.inv_tau_hi, params.inv_tau_lo);
    float2 r = df_mul_df(max_rgb[gid], inv_tau);
    float2 r2 = df_mul_df(r, r);
    float2 r4 = df_mul_df(r2, r2);
    float2 denom = df_add_df(float2(1.0f, 0.0f), r4);
    weights_out[gid] = df_rcp(denom);
}

struct GramReduceParams {
    uint num_pixels;
    uint num_rows;    // K + 1 (rows 0..K-1 are basis frames, row K is target - b0 hi)
    uint num_blocks;
    uint use_weights;
};

kernel void gram_reduce_tiled_4x4(
    device const float* mat_a [[buffer(0)]],
    device const float* mat_b [[buffer(1)]],
    device const float2* weights [[buffer(2)]],
    device float2* partials [[buffer(3)]],
    constant GramReduceParams& params [[buffer(4)]],
    device const float* t_lo_a [[buffer(5)]],
    device const float* t_lo_b [[buffer(6)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sg_count [[simdgroups_per_threadgroup]]) {
    const uint block_id = tg_id.x;
    const uint r0 = tg_id.y * 4u;
    const uint c0 = tg_id.z * 4u;
    const uint R = params.num_rows;
    const uint K = R - 1u;
    const uint N = params.num_pixels;
    const ulong row_stride = ulong(N) * 3ul;

    const uint r_cnt = (r0 < R) ? min(4u, R - r0) : 0u;
    const uint c_cnt = (c0 < R) ? min(4u, R - c0) : 0u;
    if (r_cnt == 0u || c_cnt == 0u) {
        return;
    }

    const bool tile_has_ta = (r0 + r_cnt == R);
    const bool tile_has_tb = (c0 + c_cnt == R);

    // Partition N pixels cleanly across num_blocks threadgroups
    const uint pixels_per_block = (N + params.num_blocks - 1u) / params.num_blocks;
    const uint p_start = block_id * pixels_per_block;
    const uint p_end = min(p_start + pixels_per_block, N);

    float2 acc[16];
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = float2(0.0f);
    }

    const bool weighted = (params.use_weights != 0u);

    for (uint p = p_start + tid; p < p_end; p += 256u) {
        const ulong off = ulong(p) * 3ul;
        float3 a_vec[4];
        float3 b_vec[4];
        for (uint ri = 0u; ri < r_cnt; ++ri) {
            ulong base = ulong(r0 + ri) * row_stride + off;
            a_vec[ri] = float3(mat_a[base], mat_a[base + 1ul], mat_a[base + 2ul]);
        }
        for (uint ci = 0u; ci < c_cnt; ++ci) {
            ulong base = ulong(c0 + ci) * row_stride + off;
            b_vec[ci] = float3(mat_b[base], mat_b[base + 1ul], mat_b[base + 2ul]);
        }

        float3 ta_lo = tile_has_ta ? float3(t_lo_a[off], t_lo_a[off + 1ul], t_lo_a[off + 2ul]) : float3(0.0f);
        float3 tb_lo = tile_has_tb ? float3(t_lo_b[off], t_lo_b[off + 1ul], t_lo_b[off + 2ul]) : float3(0.0f);

        if (!weighted) {
            for (uint ri = 0u; ri < r_cnt; ++ri) {
                float3 av = a_vec[ri];
                const bool is_ta = (r0 + ri == K);
                for (uint ci = 0u; ci < c_cnt; ++ci) {
                    float3 bv = b_vec[ci];
                    const bool is_tb = (c0 + ci == K);
                    uint idx = ri * 4u + ci;
                    if (!is_ta && !is_tb) {
                        acc[idx] = df_fma(acc[idx], av.x, bv.x);
                        acc[idx] = df_fma(acc[idx], av.y, bv.y);
                        acc[idx] = df_fma(acc[idx], av.z, bv.z);
                    } else {
                        float2 ax = float2(av.x, is_ta ? ta_lo.x : 0.0f);
                        float2 ay = float2(av.y, is_ta ? ta_lo.y : 0.0f);
                        float2 az = float2(av.z, is_ta ? ta_lo.z : 0.0f);
                        float2 bx = float2(bv.x, is_tb ? tb_lo.x : 0.0f);
                        float2 by = float2(bv.y, is_tb ? tb_lo.y : 0.0f);
                        float2 bz = float2(bv.z, is_tb ? tb_lo.z : 0.0f);
                        acc[idx] = df_add_df(acc[idx], df_mul_df(ax, bx));
                        acc[idx] = df_add_df(acc[idx], df_mul_df(ay, by));
                        acc[idx] = df_add_df(acc[idx], df_mul_df(az, bz));
                    }
                }
            }
        } else {
            float2 w = weights[p];
            for (uint ri = 0u; ri < r_cnt; ++ri) {
                float3 av = a_vec[ri];
                const bool is_ta = (r0 + ri == K);
                for (uint ci = 0u; ci < c_cnt; ++ci) {
                    float3 bv = b_vec[ci];
                    const bool is_tb = (c0 + ci == K);
                    uint idx = ri * 4u + ci;
                    if (!is_ta && !is_tb) {
                        acc[idx] = df_fma_weighted(acc[idx], av.x, bv.x, w);
                        acc[idx] = df_fma_weighted(acc[idx], av.y, bv.y, w);
                        acc[idx] = df_fma_weighted(acc[idx], av.z, bv.z, w);
                    } else {
                        float2 ax = float2(av.x, is_ta ? ta_lo.x : 0.0f);
                        float2 ay = float2(av.y, is_ta ? ta_lo.y : 0.0f);
                        float2 az = float2(av.z, is_ta ? ta_lo.z : 0.0f);
                        float2 bx = float2(bv.x, is_tb ? tb_lo.x : 0.0f);
                        float2 by = float2(bv.y, is_tb ? tb_lo.y : 0.0f);
                        float2 bz = float2(bv.z, is_tb ? tb_lo.z : 0.0f);
                        acc[idx] = df_add_df(acc[idx], df_mul_df(df_mul_df(ax, bx), w));
                        acc[idx] = df_add_df(acc[idx], df_mul_df(df_mul_df(ay, by), w));
                        acc[idx] = df_add_df(acc[idx], df_mul_df(df_mul_df(az, bz), w));
                    }
                }
            }
        }
    }

    threadgroup float2 smem[32];

    for (uint ri = 0u; ri < r_cnt; ++ri) {
        for (uint ci = 0u; ci < c_cnt; ++ci) {
            float2 val = acc[ri * 4u + ci];
            // Warp-level double-float reduction across 32-lane SIMD group
            for (ushort delta = 16u; delta > 0u; delta >>= 1u) {
                float2 other = float2(simd_shuffle_down(val.x, delta),
                                      simd_shuffle_down(val.y, delta));
                val = df_add_df(val, other);
            }
            if (lane == 0u) {
                smem[sg_id] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float2 total = float2(0.0f);
                for (uint s = 0u; s < sg_count; ++s) {
                    total = df_add_df(total, smem[s]);
                }
                const ulong out_idx =
                    (ulong(block_id) * ulong(R) + ulong(r0 + ri)) * ulong(R) + ulong(c0 + ci);
                partials[out_idx] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
)MSL";

// -----------------------------------------------------------------------------
// Minimal JSON formatting helpers (guaranteed valid single-line JSON output)
// -----------------------------------------------------------------------------

static std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

static void print_error_json(const std::string& msg) {
    std::printf("{\"ok\": false, \"error\": \"%s\"}\n", json_escape(msg).c_str());
    std::fflush(stdout);
}

static double elapsed_ms(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// -----------------------------------------------------------------------------
// IEEE 754 f32 <-> f16 conversion (ARM64 NEON SIMD with scalar fallback)
// -----------------------------------------------------------------------------

static inline half_t float_to_f16_scalar(float v) {
    if (!std::isfinite(v)) {
        return static_cast<half_t>(0.0f);
    }
    if (v > 65504.0f) {
        v = 65504.0f;
    } else if (v < -65504.0f) {
        v = -65504.0f;
    }
    return static_cast<half_t>(v);
}

static inline float f16_to_float_scalar(half_t h) {
    float v = static_cast<float>(h);
    return std::isfinite(v) ? v : 0.0f;
}

static inline float sanitize_f32_scalar(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

#if defined(__aarch64__)
static inline float32x4_t neon_sanitize_f32(float32x4_t v) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t finite = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask);
    return vbslq_f32(finite, v, vdupq_n_f32(0.0f));
}

static inline float16x4_t neon_f32_to_f16(float32x4_t v) {
    v = neon_sanitize_f32(v);
    v = vminq_f32(v, vdupq_n_f32(65504.0f));
    v = vmaxq_f32(v, vdupq_n_f32(-65504.0f));
    return vcvt_f16_f32(v);
}
#endif

static void f32_to_f16_row(const float* src, half_t* dst, size_t count) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const float32x4_t vmax = vdupq_n_f32(65504.0f);
    const float32x4_t vmin = vdupq_n_f32(-65504.0f);
    for (; i + 8 <= count; i += 8) {
        float32x4_t v0 = vld1q_f32(src + i);
        float32x4_t v1 = vld1q_f32(src + i + 4);
        uint32x4_t m0 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask);
        uint32x4_t m1 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask);
        v0 = vmaxq_f32(vminq_f32(vbslq_f32(m0, v0, vzero), vmax), vmin);
        v1 = vmaxq_f32(vminq_f32(vbslq_f32(m1, v1, vzero), vmax), vmin);
        float16x8_t h = vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1));
        vst1q_f16(dst + i, h);
    }
    for (; i + 4 <= count; i += 4) {
        vst1_f16(dst + i, neon_f32_to_f16(vld1q_f32(src + i)));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = float_to_f16_scalar(src[i]);
    }
}

static void f16_to_f32_row(
    const half_t* src,
    float* dst,
    size_t count,
    bool force_opaque_rgba) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    if (force_opaque_rgba) {
        for (; i + 8 <= count; i += 8) {
            float16x8_t h = vld1q_f16(src + i);
            float32x4_t v0 = vcvt_f32_f16(vget_low_f16(h));
            float32x4_t v1 = vcvt_f32_f16(vget_high_f16(h));
            uint32x4_t m0 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask);
            uint32x4_t m1 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask);
            v0 = vsetq_lane_f32(1.0f, vbslq_f32(m0, v0, vzero), 3);
            v1 = vsetq_lane_f32(1.0f, vbslq_f32(m1, v1, vzero), 3);
            vst1q_f32(dst + i, v0);
            vst1q_f32(dst + i + 4, v1);
        }
        for (; i + 4 <= count; i += 4) {
            float32x4_t v = neon_sanitize_f32(vcvt_f32_f16(vld1_f16(src + i)));
            vst1q_f32(dst + i, vsetq_lane_f32(1.0f, v, 3));
        }
    } else {
        for (; i + 8 <= count; i += 8) {
            float16x8_t h = vld1q_f16(src + i);
            float32x4_t v0 = vcvt_f32_f16(vget_low_f16(h));
            float32x4_t v1 = vcvt_f32_f16(vget_high_f16(h));
            uint32x4_t m0 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask);
            uint32x4_t m1 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask);
            vst1q_f32(dst + i, vbslq_f32(m0, v0, vzero));
            vst1q_f32(dst + i + 4, vbslq_f32(m1, v1, vzero));
        }
        for (; i + 4 <= count; i += 4) {
            vst1q_f32(dst + i, neon_sanitize_f32(vcvt_f32_f16(vld1_f16(src + i))));
        }
    }
#endif
    if (force_opaque_rgba) {
        for (; i + 4 <= count; i += 4) {
            dst[i + 0] = f16_to_float_scalar(src[i + 0]);
            dst[i + 1] = f16_to_float_scalar(src[i + 1]);
            dst[i + 2] = f16_to_float_scalar(src[i + 2]);
            dst[i + 3] = 1.0f;
        }
    }
    for (; i < count; ++i) {
        dst[i] = f16_to_float_scalar(src[i]);
    }
}

static void sanitize_f32_row(const float* src, float* dst, size_t count) {
    size_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    for (; i + 8 <= count; i += 8) {
        float32x4_t v0 = vld1q_f32(src + i);
        float32x4_t v1 = vld1q_f32(src + i + 4);
        uint32x4_t m0 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask);
        uint32x4_t m1 = vcltq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask);
        vst1q_f32(dst + i, vbslq_f32(m0, v0, vzero));
        vst1q_f32(dst + i + 4, vbslq_f32(m1, v1, vzero));
    }
    for (; i + 4 <= count; i += 4) {
        vst1q_f32(dst + i, neon_sanitize_f32(vld1q_f32(src + i)));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = sanitize_f32_scalar(src[i]);
    }
}

static void f32_rgb3_to_rgba16f_row(
    const float* src,
    half_t* dst,
    uint32_t width,
    half_t alpha_h) {
    uint32_t x = 0;
#if defined(__aarch64__)
    const float16x4_t valpha = vdup_n_f16(alpha_h);
    for (; x + 4 <= width; x += 4) {
        float32x4x3_t rgb = vld3q_f32(src + static_cast<size_t>(x) * 3);
        float16x4x4_t out_px;
        out_px.val[0] = neon_f32_to_f16(rgb.val[0]);
        out_px.val[1] = neon_f32_to_f16(rgb.val[1]);
        out_px.val[2] = neon_f32_to_f16(rgb.val[2]);
        out_px.val[3] = valpha;
        vst4_f16(dst + static_cast<size_t>(x) * 4, out_px);
    }
#endif
    for (; x < width; ++x) {
        const size_t s = static_cast<size_t>(x) * 3;
        const size_t d = static_cast<size_t>(x) * 4;
        dst[d + 0] = float_to_f16_scalar(src[s + 0]);
        dst[d + 1] = float_to_f16_scalar(src[s + 1]);
        dst[d + 2] = float_to_f16_scalar(src[s + 2]);
        dst[d + 3] = alpha_h;
    }
}

static void f32_rgba4_to_rgb3_sanitized(const float* src, float* dst, size_t num_pixels) {
    size_t p = 0;
#if defined(__aarch64__)
    for (; p + 4 <= num_pixels; p += 4) {
        float32x4x4_t rgba = vld4q_f32(src + p * 4);
        float32x4x3_t rgb;
        rgb.val[0] = neon_sanitize_f32(rgba.val[0]);
        rgb.val[1] = neon_sanitize_f32(rgba.val[1]);
        rgb.val[2] = neon_sanitize_f32(rgba.val[2]);
        vst3q_f32(dst + p * 3, rgb);
    }
#endif
    for (; p < num_pixels; ++p) {
        dst[p * 3 + 0] = sanitize_f32_scalar(src[p * 4 + 0]);
        dst[p * 3 + 1] = sanitize_f32_scalar(src[p * 4 + 1]);
        dst[p * 3 + 2] = sanitize_f32_scalar(src[p * 4 + 2]);
    }
}

static void f32_sub_df_row(const float* a, const float* b, float* dst_hi, float* dst_lo, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        if (std::isfinite(d)) {
            const float hi = static_cast<float>(d);
            dst_hi[i] = hi;
            dst_lo[i] = static_cast<float>(d - static_cast<double>(hi));
        } else {
            dst_hi[i] = 0.0f;
            dst_lo[i] = 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// ALBEDO01 Binary SHM Frame (zero-copy mmap read + zero-copy mmap atomic write)
// -----------------------------------------------------------------------------

static inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

static inline uint64_t read_u64_le(const uint8_t* p) {
    return static_cast<uint64_t>(read_u32_le(p)) |
           (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

static inline void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static inline void write_u64_le(uint8_t* p, uint64_t v) {
    write_u32_le(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    write_u32_le(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFULL));
}

struct MmapShmFrame {
    void* mapped = nullptr;
    size_t file_size = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    uint32_t dtype = 0;
    uint64_t byte_len = 0;

    MmapShmFrame() = default;
    MmapShmFrame(const MmapShmFrame&) = delete;
    MmapShmFrame& operator=(const MmapShmFrame&) = delete;

    MmapShmFrame(MmapShmFrame&& other) noexcept
        : mapped(other.mapped),
          file_size(other.file_size),
          width(other.width),
          height(other.height),
          channels(other.channels),
          dtype(other.dtype),
          byte_len(other.byte_len) {
        other.mapped = nullptr;
        other.file_size = 0;
    }

    MmapShmFrame& operator=(MmapShmFrame&& other) noexcept {
        if (this != &other) {
            close_mapping();
            mapped = other.mapped;
            file_size = other.file_size;
            width = other.width;
            height = other.height;
            channels = other.channels;
            dtype = other.dtype;
            byte_len = other.byte_len;
            other.mapped = nullptr;
            other.file_size = 0;
        }
        return *this;
    }

    ~MmapShmFrame() {
        close_mapping();
    }

    void close_mapping() {
        if (mapped != nullptr && mapped != MAP_FAILED) {
            ::munmap(mapped, file_size);
        }
        mapped = nullptr;
        file_size = 0;
    }

    const uint8_t* payload_bytes() const {
        return static_cast<const uint8_t*>(mapped) + kShmHeaderSize;
    }

    const float* payload_f32() const {
        return reinterpret_cast<const float*>(payload_bytes());
    }

    const uint8_t* payload_u8() const {
        return payload_bytes();
    }

    bool open_file(const std::string& path, std::string& err) {
        close_mapping();

        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "Failed to open SHM file '" + path + "': " + std::strerror(errno);
            return false;
        }

        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            err = "Failed to stat SHM file '" + path + "': " + std::strerror(errno);
            ::close(fd);
            return false;
        }

        if (st.st_size < static_cast<off_t>(kShmHeaderSize)) {
            err = "SHM file '" + path + "' too small for 32-byte ALBEDO01 header";
            ::close(fd);
            return false;
        }

        const size_t total_size = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, total_size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);

        if (ptr == MAP_FAILED) {
            err = "Failed to mmap SHM file '" + path + "': " + std::strerror(errno);
            return false;
        }

        const uint8_t* hdr = static_cast<const uint8_t*>(ptr);
        if (std::memcmp(hdr, kShmMagic, 8) != 0) {
            ::munmap(ptr, total_size);
            err = "Invalid ALBEDO01 magic in '" + path + "'";
            return false;
        }

        const uint32_t w = read_u32_le(hdr + 8);
        const uint32_t h = read_u32_le(hdr + 12);
        const uint32_t c = read_u32_le(hdr + 16);
        const uint32_t dt = read_u32_le(hdr + 20);
        const uint64_t blen = read_u64_le(hdr + 24);

        if (w == 0 || h == 0 || w > kMaxShmDimension || h > kMaxShmDimension) {
            ::munmap(ptr, total_size);
            err = "Invalid SHM dimensions in '" + path + "'";
            return false;
        }
        if (c < 1 || c > 4) {
            ::munmap(ptr, total_size);
            err = "Unsupported SHM channel count (" + std::to_string(c) + ") in '" + path + "'";
            return false;
        }

        uint64_t elem_size = 0;
        if (dt == kShmDtypeF32) {
            elem_size = 4;
        } else if (dt == kShmDtypeU8) {
            elem_size = 1;
        } else {
            ::munmap(ptr, total_size);
            err = "Unsupported SHM dtype (" + std::to_string(dt) + ") in '" + path + "'";
            return false;
        }

        const uint64_t expected_len =
            static_cast<uint64_t>(w) * static_cast<uint64_t>(h) *
            static_cast<uint64_t>(c) * elem_size;
        if (expected_len > kMaxShmPayloadBytes || blen != expected_len) {
            ::munmap(ptr, total_size);
            err = "SHM byte_len mismatch in '" + path + "'";
            return false;
        }
        if (static_cast<uint64_t>(total_size) != kShmHeaderSize + expected_len) {
            ::munmap(ptr, total_size);
            err = "SHM file size mismatch in '" + path + "'";
            return false;
        }

        mapped = ptr;
        file_size = total_size;
        width = w;
        height = h;
        channels = c;
        dtype = dt;
        byte_len = blen;
        return true;
    }
};

static bool ensure_parent_dir(const std::string& path, std::string& err) {
    NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
    NSString* parent_dir = [ns_path stringByDeletingLastPathComponent];
    if (parent_dir && [parent_dir length] > 0) {
        NSError* dir_err = nil;
        if (![[NSFileManager defaultManager] createDirectoryAtPath:parent_dir
                                       withIntermediateDirectories:YES
                                                        attributes:nil
                                                             error:&dir_err]) {
            err = "Failed to create output directory '" +
                  std::string([parent_dir UTF8String]) + "': " +
                  (dir_err ? std::string([[dir_err localizedDescription] UTF8String]) : "unknown");
            return false;
        }
    }
    return true;
}

static std::string make_temp_sibling_path(const std::string& out_path) {
    static uint64_t tmp_seq = 0;
    return out_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(++tmp_seq);
}

// Zero-copy mmap SHM output: streams GPU shared RGBA16F MTLBuffer directly through
// NEON f16->f32 into the ftruncate+mmap'd ALBEDO01 temp file and atomically renames it.
static bool write_shm_rgba16f_buf_atomic(
    const std::string& out_path,
    id<MTLBuffer> readback_buf,
    uint32_t width,
    uint32_t height,
    bool flip_y,
    bool force_opaque_alpha,
    std::string& err) {
    if (!ensure_parent_dir(out_path, err)) {
        return false;
    }

    const uint64_t payload_bytes =
        static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ULL * sizeof(float);
    const uint64_t total_size = kShmHeaderSize + payload_bytes;

    const std::string tmp_path = make_temp_sibling_path(out_path);
    int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_TRUNC, 0644);
    if (fd < 0) {
        err = "Failed to create temp SHM file '" + tmp_path + "': " + std::strerror(errno);
        return false;
    }

    if (::ftruncate(fd, static_cast<off_t>(total_size)) != 0) {
        err = "Failed to ftruncate temp SHM file '" + tmp_path + "': " + std::strerror(errno);
        ::close(fd);
        ::unlink(tmp_path.c_str());
        return false;
    }

    void* ptr = ::mmap(
        nullptr,
        static_cast<size_t>(total_size),
        PROT_READ | PROT_WRITE,
        MAP_SHARED,
        fd,
        0);
    ::close(fd);

    if (ptr == MAP_FAILED) {
        err = "Failed to mmap temp SHM file '" + tmp_path + "': " + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        return false;
    }

    ::madvise(ptr, static_cast<size_t>(total_size), MADV_SEQUENTIAL);

    uint8_t* hdr = static_cast<uint8_t*>(ptr);
    std::memcpy(hdr, kShmMagic, 8);
    write_u32_le(hdr + 8, width);
    write_u32_le(hdr + 12, height);
    write_u32_le(hdr + 16, 4);
    write_u32_le(hdr + 20, kShmDtypeF32);
    write_u64_le(hdr + 24, payload_bytes);

    const half_t* src_base = static_cast<const half_t*>([readback_buf contents]);
    float* dst_base = reinterpret_cast<float*>(hdr + kShmHeaderSize);
    const size_t row_elems = static_cast<size_t>(width) * 4;

    // Always write forward through destination mmap pages so macOS APFS VM clusters page faults.
    for (uint32_t dst_y = 0; dst_y < height; ++dst_y) {
        const uint32_t src_y = flip_y ? (height - 1 - dst_y) : dst_y;
        const half_t* src_row = src_base + static_cast<size_t>(src_y) * row_elems;
        float* dst_row = dst_base + static_cast<size_t>(dst_y) * row_elems;
        f16_to_f32_row(src_row, dst_row, row_elems, force_opaque_alpha);
    }

    if (::munmap(ptr, static_cast<size_t>(total_size)) != 0) {
        err = std::string("munmap failed on temp SHM file: ") + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        return false;
    }

    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        err = "Failed to atomically rename '" + tmp_path + "' to '" + out_path +
              "': " + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

// Native Apple CoreGraphics + ImageIO zero-copy PNG / JPEG encoder with atomic rename
static bool write_image_rgba8_buf_atomic(
    const std::string& out_path,
    id<MTLBuffer> rgba8_buf,
    uint32_t width,
    uint32_t height,
    std::string& err) {
    if (!ensure_parent_dir(out_path, err)) {
        return false;
    }

    std::string ext;
    const size_t dot = out_path.find_last_of('.');
    if (dot != std::string::npos) {
        ext = out_path.substr(dot);
        for (char& ch : ext) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
    }
    const bool is_jpeg = (ext == ".jpg" || ext == ".jpeg");

    const std::string tmp_path = make_temp_sibling_path(out_path);
    const size_t bytes_per_row = static_cast<size_t>(width) * 4;
    const size_t total_bytes = bytes_per_row * static_cast<size_t>(height);

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) {
        err = "Failed to create sRGB CGColorSpace";
        return false;
    }

    CGDataProviderRef provider = CGDataProviderCreateWithData(
        nullptr,
        [rgba8_buf contents],
        total_bytes,
        nullptr);
    if (!provider) {
        CGColorSpaceRelease(cs);
        err = "Failed to create CGDataProvider for ImageIO encode";
        return false;
    }

    const CGBitmapInfo bitmap_info =
        static_cast<CGBitmapInfo>(kCGBitmapByteOrderDefault) |
        static_cast<CGBitmapInfo>(is_jpeg ? kCGImageAlphaNoneSkipLast : kCGImageAlphaLast);

    CGImageRef cg_img = CGImageCreate(
        width,
        height,
        8,
        32,
        bytes_per_row,
        cs,
        bitmap_info,
        provider,
        nullptr,
        false,
        kCGRenderingIntentDefault);
    CGDataProviderRelease(provider);
    CGColorSpaceRelease(cs);

    if (!cg_img) {
        err = "CGImageCreate failed for ImageIO encode";
        return false;
    }

    CFURLRef url = CFURLCreateFromFileSystemRepresentation(
        nullptr,
        reinterpret_cast<const UInt8*>(tmp_path.c_str()),
        static_cast<CFIndex>(tmp_path.size()),
        false);
    if (!url) {
        CGImageRelease(cg_img);
        err = "CFURLCreateFromFileSystemRepresentation failed for '" + tmp_path + "'";
        return false;
    }

    CFStringRef uti = is_jpeg ? CFSTR("public.jpeg") : CFSTR("public.png");
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, uti, 1, nullptr);
    CFRelease(url);

    if (!dst) {
        CGImageRelease(cg_img);
        err = "CGImageDestinationCreateWithURL failed for '" + tmp_path + "'";
        return false;
    }

    NSDictionary* props = nil;
    if (is_jpeg) {
        props = @{
            (__bridge NSString*)kCGImageDestinationLossyCompressionQuality: @(0.92),
        };
    } else {
        props = @{
            (__bridge NSString*)kCGImagePropertyPNGDictionary: @{
                (__bridge NSString*)kCGImagePropertyPNGCompressionFilter: @(IMAGEIO_PNG_FILTER_NONE),
            },
        };
    }

    CGImageDestinationAddImage(dst, cg_img, (__bridge CFDictionaryRef)props);
    const bool finalized = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(cg_img);

    if (!finalized) {
        ::unlink(tmp_path.c_str());
        err = "CGImageDestinationFinalize failed writing '" + out_path + "'";
        return false;
    }

    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        err = "Failed to atomically rename '" + tmp_path + "' to '" + out_path +
              "': " + std::strerror(errno);
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// SHM -> Metal texture upload helpers (NEON vectorized)
// -----------------------------------------------------------------------------

static inline float sample_channel(const MmapShmFrame& frame, size_t pixel_index, uint32_t ch) {
    const size_t idx = pixel_index * frame.channels + ch;
    if (frame.dtype == kShmDtypeF32) {
        return frame.payload_f32()[idx];
    }
    return static_cast<float>(frame.payload_u8()[idx]) * (1.0f / 255.0f);
}

static bool upload_rgba16f(
    const MmapShmFrame& frame,
    id<MTLTexture> tex,
    bool flip_y,
    float default_alpha,
    std::vector<half_t>& scratch,
    std::string& err) {
    if (frame.channels != 4 && frame.channels != 3) {
        err = "Expected 3 or 4 channels for RGBA16Float texture, got " +
              std::to_string(frame.channels);
        return false;
    }
    const uint32_t w = frame.width;
    const uint32_t h = frame.height;
    scratch.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 4);

    if (frame.dtype == kShmDtypeF32 && frame.channels == 4) {
        const float* src = frame.payload_f32();
        const size_t row_elems = static_cast<size_t>(w) * 4;
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            f32_to_f16_row(
                src + static_cast<size_t>(src_y) * row_elems,
                scratch.data() + static_cast<size_t>(y) * row_elems,
                row_elems);
        }
    } else if (frame.dtype == kShmDtypeF32 && frame.channels == 3) {
        const float* src = frame.payload_f32();
        const half_t alpha_h = float_to_f16_scalar(default_alpha);
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            f32_rgb3_to_rgba16f_row(
                src + static_cast<size_t>(src_y) * w * 3,
                scratch.data() + static_cast<size_t>(y) * w * 4,
                w,
                alpha_h);
        }
    } else {
        const half_t alpha_h = float_to_f16_scalar(default_alpha);
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const size_t row_px = static_cast<size_t>(src_y) * w;
            half_t* dst_row = scratch.data() + static_cast<size_t>(y) * w * 4;
            for (uint32_t x = 0; x < w; ++x) {
                const size_t px = row_px + x;
                dst_row[x * 4 + 0] = float_to_f16_scalar(sample_channel(frame, px, 0));
                dst_row[x * 4 + 1] = float_to_f16_scalar(sample_channel(frame, px, 1));
                dst_row[x * 4 + 2] = float_to_f16_scalar(sample_channel(frame, px, 2));
                dst_row[x * 4 + 3] = (frame.channels == 4)
                                         ? float_to_f16_scalar(sample_channel(frame, px, 3))
                                         : alpha_h;
            }
        }
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    [tex replaceRegion:region
           mipmapLevel:0
             withBytes:scratch.data()
           bytesPerRow:static_cast<NSUInteger>(w) * 4 * sizeof(half_t)];
    return true;
}

static bool upload_r32f(
    const MmapShmFrame& frame,
    id<MTLTexture> tex,
    bool flip_y,
    std::vector<float>& scratch,
    std::string& err) {
    if (frame.channels < 1 || frame.channels > 4) {
        err = "Expected 1..4 channels for R32Float texture, got " +
              std::to_string(frame.channels);
        return false;
    }
    const uint32_t w = frame.width;
    const uint32_t h = frame.height;
    scratch.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

    if (frame.dtype == kShmDtypeF32 && frame.channels == 1) {
        const float* src = frame.payload_f32();
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            sanitize_f32_row(
                src + static_cast<size_t>(src_y) * w,
                scratch.data() + static_cast<size_t>(y) * w,
                w);
        }
    } else if (frame.dtype == kShmDtypeF32) {
        const float* src = frame.payload_f32();
        const uint32_t stride = frame.channels;
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const float* src_row = src + static_cast<size_t>(src_y) * w * stride;
            float* dst_row = scratch.data() + static_cast<size_t>(y) * w;
            for (uint32_t x = 0; x < w; ++x) {
                dst_row[x] = sanitize_f32_scalar(src_row[static_cast<size_t>(x) * stride]);
            }
        }
    } else {
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const size_t row_px = static_cast<size_t>(src_y) * w;
            float* dst_row = scratch.data() + static_cast<size_t>(y) * w;
            for (uint32_t x = 0; x < w; ++x) {
                dst_row[x] = sanitize_f32_scalar(sample_channel(frame, row_px + x, 0));
            }
        }
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    [tex replaceRegion:region
           mipmapLevel:0
             withBytes:scratch.data()
           bytesPerRow:static_cast<NSUInteger>(w) * sizeof(float)];
    return true;
}

static bool upload_rg16f(
    const MmapShmFrame& frame,
    id<MTLTexture> tex,
    bool flip_y,
    std::vector<half_t>& scratch,
    std::string& err) {
    if (frame.channels < 2 || frame.channels > 4) {
        err = "Expected 2..4 channels for RG16Float texture, got " +
              std::to_string(frame.channels);
        return false;
    }
    const uint32_t w = frame.width;
    const uint32_t h = frame.height;
    scratch.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 2);

    if (frame.dtype == kShmDtypeF32 && frame.channels == 2) {
        const float* src = frame.payload_f32();
        const size_t row_elems = static_cast<size_t>(w) * 2;
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            f32_to_f16_row(
                src + static_cast<size_t>(src_y) * row_elems,
                scratch.data() + static_cast<size_t>(y) * row_elems,
                row_elems);
        }
    } else if (frame.dtype == kShmDtypeF32) {
        const float* src = frame.payload_f32();
        const uint32_t stride = frame.channels;
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const float* src_row = src + static_cast<size_t>(src_y) * w * stride;
            half_t* dst_row = scratch.data() + static_cast<size_t>(y) * w * 2;
            for (uint32_t x = 0; x < w; ++x) {
                const size_t sidx = static_cast<size_t>(x) * stride;
                dst_row[x * 2 + 0] = float_to_f16_scalar(src_row[sidx + 0]);
                dst_row[x * 2 + 1] = float_to_f16_scalar(src_row[sidx + 1]);
            }
        }
    } else {
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const size_t row_px = static_cast<size_t>(src_y) * w;
            half_t* dst_row = scratch.data() + static_cast<size_t>(y) * w * 2;
            for (uint32_t x = 0; x < w; ++x) {
                const size_t px = row_px + x;
                dst_row[x * 2 + 0] = float_to_f16_scalar(sample_channel(frame, px, 0));
                dst_row[x * 2 + 1] = float_to_f16_scalar(sample_channel(frame, px, 1));
            }
        }
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    [tex replaceRegion:region
           mipmapLevel:0
             withBytes:scratch.data()
           bytesPerRow:static_cast<NSUInteger>(w) * 2 * sizeof(half_t)];
    return true;
}

static bool upload_r16f(
    const MmapShmFrame& frame,
    id<MTLTexture> tex,
    bool flip_y,
    std::vector<half_t>& scratch,
    std::string& err) {
    if (frame.channels < 1 || frame.channels > 4) {
        err = "Expected 1..4 channels for R16Float texture, got " +
              std::to_string(frame.channels);
        return false;
    }
    const uint32_t w = frame.width;
    const uint32_t h = frame.height;
    scratch.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

    if (frame.dtype == kShmDtypeF32 && frame.channels == 1) {
        const float* src = frame.payload_f32();
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            f32_to_f16_row(
                src + static_cast<size_t>(src_y) * w,
                scratch.data() + static_cast<size_t>(y) * w,
                w);
        }
    } else if (frame.dtype == kShmDtypeF32) {
        const float* src = frame.payload_f32();
        const uint32_t stride = frame.channels;
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const float* src_row = src + static_cast<size_t>(src_y) * w * stride;
            half_t* dst_row = scratch.data() + static_cast<size_t>(y) * w;
            for (uint32_t x = 0; x < w; ++x) {
                dst_row[x] = float_to_f16_scalar(src_row[static_cast<size_t>(x) * stride]);
            }
        }
    } else {
        for (uint32_t y = 0; y < h; ++y) {
            const uint32_t src_y = flip_y ? (h - 1 - y) : y;
            const size_t row_px = static_cast<size_t>(src_y) * w;
            half_t* dst_row = scratch.data() + static_cast<size_t>(y) * w;
            for (uint32_t x = 0; x < w; ++x) {
                dst_row[x] = float_to_f16_scalar(sample_channel(frame, row_px + x, 0));
            }
        }
    }

    MTLRegion region = MTLRegionMake2D(0, 0, w, h);
    [tex replaceRegion:region
           mipmapLevel:0
             withBytes:scratch.data()
           bytesPerRow:static_cast<NSUInteger>(w) * sizeof(half_t)];
    return true;
}

static id<MTLTexture> make_texture_2d(
    id<MTLDevice> dev,
    MTLPixelFormat fmt,
    uint32_t width,
    uint32_t height,
    MTLStorageMode storage,
    MTLTextureUsage usage) {
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.storageMode = storage;
    desc.usage = usage;
    return [dev newTextureWithDescriptor:desc];
}

static id<MTLBuffer> ensure_shared_buffer(
    id<MTLDevice> dev,
    __strong id<MTLBuffer>& buf,
    size_t min_bytes) {
    const size_t alloc_bytes = std::max<size_t>(min_bytes, 64);
    if (buf && buf.length >= alloc_bytes) {
        return buf;
    }
    buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
    return buf;
}

static double command_buffer_gpu_ms(
    id<MTLCommandBuffer> cb,
    double fallback_wall_ms) {
    const double start_s = cb.GPUStartTime;
    const double end_s = cb.GPUEndTime;
    if (start_s > 0.0 && end_s >= start_s) {
        return (end_s - start_s) * 1000.0;
    }
    return fallback_wall_ms;
}

// -----------------------------------------------------------------------------
// GPU Shader Parameter Structs (must match MSL layout exactly)
// -----------------------------------------------------------------------------

struct TonemapParamsHost {
    uint32_t width;
    uint32_t height;
    uint32_t flip_y;
    uint32_t use_agx;
    uint32_t force_opaque;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

struct MotionParamsHost {
    simd_float4x4 curr_inv_view_proj;
    simd_float4x4 prev_view_proj;
    uint32_t width;
    uint32_t height;
    uint32_t depth_reversed;
    uint32_t _pad;
};

struct RevealDetectParamsHost {
    simd_float4x4 inv_curr_view_to_clip;
    simd_float4x4 prev_view_from_curr_view;
    simd_float4x4 prev_clip_from_curr_view;
    uint32_t width;
    uint32_t height;
    uint32_t depth_reversed;
    uint32_t should_reset;
    uint32_t has_camera_matrices;
    uint32_t has_prev_camera;
    float motion_scale_x;
    float motion_scale_y;
};
static_assert(sizeof(RevealDetectParamsHost) == 224,
              "RevealDetectParamsHost must match MSL layout (224 bytes)");

struct RevealDilateParamsHost {
    uint32_t width;
    uint32_t height;
    uint32_t should_reset;
    uint32_t _pad0;
};
static_assert(sizeof(RevealDilateParamsHost) == 16,
              "RevealDilateParamsHost must match MSL layout (16 bytes)");

static simd_double4x4 mat4d_identity_fx() {
    return simd_matrix(
        simd_make_double4(1.0, 0.0, 0.0, 0.0),
        simd_make_double4(0.0, 1.0, 0.0, 0.0),
        simd_make_double4(0.0, 0.0, 1.0, 0.0),
        simd_make_double4(0.0, 0.0, 0.0, 1.0));
}

static simd_double4x4 mat4d_from_float4x4(const simd_float4x4& m) {
    return simd_matrix(
        simd_make_double4(m.columns[0][0], m.columns[0][1], m.columns[0][2], m.columns[0][3]),
        simd_make_double4(m.columns[1][0], m.columns[1][1], m.columns[1][2], m.columns[1][3]),
        simd_make_double4(m.columns[2][0], m.columns[2][1], m.columns[2][2], m.columns[2][3]),
        simd_make_double4(m.columns[3][0], m.columns[3][1], m.columns[3][2], m.columns[3][3]));
}

static simd_float4x4 mat4f_from_double4x4(const simd_double4x4& m) {
    return simd_matrix(
        simd_make_float4(static_cast<float>(m.columns[0][0]), static_cast<float>(m.columns[0][1]),
                         static_cast<float>(m.columns[0][2]), static_cast<float>(m.columns[0][3])),
        simd_make_float4(static_cast<float>(m.columns[1][0]), static_cast<float>(m.columns[1][1]),
                         static_cast<float>(m.columns[1][2]), static_cast<float>(m.columns[1][3])),
        simd_make_float4(static_cast<float>(m.columns[2][0]), static_cast<float>(m.columns[2][1]),
                         static_cast<float>(m.columns[2][2]), static_cast<float>(m.columns[2][3])),
        simd_make_float4(static_cast<float>(m.columns[3][0]), static_cast<float>(m.columns[3][1]),
                         static_cast<float>(m.columns[3][2]), static_cast<float>(m.columns[3][3])));
}

static bool mat4d_all_finite(const simd_double4x4& m) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            if (!std::isfinite(m.columns[c][r])) {
                return false;
            }
        }
    }
    return true;
}

struct GramMaxParamsHost {
    uint32_t num_pixels;
    uint32_t num_lights;
    uint32_t has_b0;
    uint32_t _pad;
};

struct GramWeightParamsHost {
    uint32_t num_pixels;
    float inv_tau_hi;
    float inv_tau_lo;
    uint32_t _pad;
};

struct GramReduceParamsHost {
    uint32_t num_pixels;
    uint32_t num_rows;
    uint32_t num_blocks;
    uint32_t use_weights;
};

// -----------------------------------------------------------------------------
// Persistent MetalFX device, compute pipelines, and bounded scaler cache
// -----------------------------------------------------------------------------

static constexpr size_t kMaxCachedScalers = 4;

struct SpatialCacheKey {
    uint32_t in_w = 0;
    uint32_t in_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;
    MTLFXSpatialScalerColorProcessingMode color_mode = MTLFXSpatialScalerColorProcessingModeHDR;

    bool operator==(const SpatialCacheKey& o) const {
        return in_w == o.in_w && in_h == o.in_h && out_w == o.out_w && out_h == o.out_h &&
               color_mode == o.color_mode;
    }
};

struct SpatialCacheEntry {
    SpatialCacheKey key;
    id<MTLFXSpatialScaler> scaler = nil;
    id<MTLTexture> in_tex = nil;
    id<MTLTexture> out_tex = nil;
    id<MTLBuffer> readback_buf = nil;
    id<MTLTexture> tonemap_tex = nil;
    id<MTLBuffer> png_readback_buf = nil;
};

struct DenoisedCacheKey {
    std::string session_id = "default";
    uint32_t in_w = 0;
    uint32_t in_h = 0;
    uint32_t out_w = 0;
    uint32_t out_h = 0;

    bool reactive = false;

    bool operator==(const DenoisedCacheKey& o) const {
        return reactive == o.reactive && session_id == o.session_id &&
               in_w == o.in_w && in_h == o.in_h &&
               out_w == o.out_w && out_h == o.out_h;
    }
};

struct DenoisedCacheEntry {
    DenoisedCacheKey key;
    id<MTLTexture> color_tex = nil;
    id<MTLTexture> depth_tex = nil;
    id<MTLTexture> motion_tex = nil;
    id<MTLTexture> reactive_tex = nil;
    id<MTLTexture> raw_reactive_tex = nil;
    id<MTLTexture> prev_depth_nrm_tex = nil;
    id<MTLTexture> curr_depth_nrm_tex = nil;
    id<MTLTexture> prev_alb_rough_tex = nil;
    id<MTLTexture> curr_alb_rough_tex = nil;
    id<MTLTexture> prev_tm_col_tex = nil;
    id<MTLTexture> curr_tm_col_tex = nil;
    id<MTLBuffer> disocc_counter_buf = nil;
    bool valid_history = false;
    bool has_prev_camera = false;
    simd_double4x4 prev_world_to_view = mat4d_identity_fx();
    simd_double4x4 prev_view_to_clip = mat4d_identity_fx();
    simd_double4x4 prev_view_proj = mat4d_identity_fx();
    id<MTLTexture> diffuse_tex = nil;
    id<MTLTexture> specular_tex = nil;
    id<MTLTexture> normal_tex = nil;
    id<MTLTexture> roughness_tex = nil;
    id<MTLTexture> out_tex = nil;
    id<MTLBuffer> readback_buf = nil;
    id<MTLTexture> tonemap_tex = nil;
    id<MTLBuffer> png_readback_buf = nil;
    id scaler_obj = nil;  // holds id<MTLFXTemporalDenoisedScaler> under macOS 26+
};

struct MetalFXContext {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> shader_lib = nil;
    id<MTLComputePipelineState> pso_agx_tonemap = nil;
    id<MTLComputePipelineState> pso_ocio_lut_tonemap = nil;
    id<MTLComputePipelineState> pso_analytical_motion = nil;
    id<MTLComputePipelineState> pso_clear_motion = nil;
    id<MTLComputePipelineState> pso_reveal_detect = nil;
    id<MTLComputePipelineState> pso_reveal_dilate = nil;
    id<MTLComputePipelineState> pso_gram_max = nil;
    id<MTLComputePipelineState> pso_gram_weights = nil;
    id<MTLComputePipelineState> pso_gram_reduce = nil;

    std::string dev_name = "unknown";
    std::deque<SpatialCacheEntry> spatial_cache;
    std::deque<DenoisedCacheEntry> denoised_cache;
    std::string cached_lut_path;
    int64_t cached_lut_mtime = 0;
    int64_t cached_lut_size = 0;
    id<MTLTexture> cached_lut_tex = nil;
    std::vector<half_t> scratch_f16;
    std::vector<float> scratch_f32;

    // Reusable shared Metal buffers for solve_gram
    id<MTLBuffer> gram_buf_a = nil;
    id<MTLBuffer> gram_buf_b = nil;
    id<MTLBuffer> gram_buf_c = nil;
    id<MTLBuffer> gram_b0_a = nil;
    id<MTLBuffer> gram_b0_b = nil;
    id<MTLBuffer> gram_b0_c = nil;
    id<MTLBuffer> gram_tlo_a = nil;
    id<MTLBuffer> gram_tlo_b = nil;
    id<MTLBuffer> gram_tlo_c = nil;
    id<MTLBuffer> gram_max_a = nil;
    id<MTLBuffer> gram_max_b = nil;
    id<MTLBuffer> gram_max_c = nil;
    id<MTLBuffer> gram_w_a = nil;
    id<MTLBuffer> gram_w_b = nil;
    id<MTLBuffer> gram_w_c = nil;
    id<MTLBuffer> gram_partials_ab = nil;
    id<MTLBuffer> gram_partials_bc = nil;
    id<MTLBuffer> gram_partials_ca = nil;
    id<MTLBuffer> gram_dummy = nil;

    bool init(std::string& err) {
        if (dev && queue && pso_agx_tonemap) {
            return true;
        }
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            err = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        queue = [dev newCommandQueue];
        if (!queue) {
            err = "Failed to create MTLCommandQueue";
            return false;
        }
        dev_name = dev.name ? std::string([dev.name UTF8String]) : "unknown";

        NSError* ns_err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
        }
        NSString* src = [NSString stringWithUTF8String:kAlbedoMetalShaders];
        shader_lib = [dev newLibraryWithSource:src options:opts error:&ns_err];
        if (!shader_lib) {
            err = "Failed to compile embedded Metal shaders: " +
                  (ns_err ? std::string([[ns_err localizedDescription] UTF8String]) : "unknown");
            return false;
        }

        auto make_pso = [&](NSString* fn_name, __strong id<MTLComputePipelineState>& out_pso) -> bool {
            id<MTLFunction> fn = [shader_lib newFunctionWithName:fn_name];
            if (!fn) {
                err = std::string("Missing Metal kernel function '") + [fn_name UTF8String] + "'";
                return false;
            }
            NSError* p_err = nil;
            out_pso = [dev newComputePipelineStateWithFunction:fn error:&p_err];
            if (!out_pso) {
                err = std::string("Failed to build compute pipeline '") + [fn_name UTF8String] +
                      "': " +
                      (p_err ? std::string([[p_err localizedDescription] UTF8String]) : "unknown");
                return false;
            }
            return true;
        };

        if (!make_pso(@"agx_tonemap_rgba16f_to_rgba8", pso_agx_tonemap) ||
            !make_pso(@"ocio_lut_tonemap_rgba16f_to_rgba8", pso_ocio_lut_tonemap) ||
            !make_pso(@"compute_analytical_motion", pso_analytical_motion) ||
            !make_pso(@"clear_motion_zero", pso_clear_motion) ||
            !make_pso(@"gram_compute_max_rgb", pso_gram_max) ||
            !make_pso(@"gram_compute_glint_weights", pso_gram_weights) ||
            !make_pso(@"gram_reduce_tiled_4x4", pso_gram_reduce)) {
            return false;
        }

        return true;
    }

    bool ensure_output_targets(
        __strong id<MTLBuffer>& readback_buf,
        __strong id<MTLTexture>& tonemap_tex,
        __strong id<MTLBuffer>& png_readback_buf,
        uint32_t out_w,
        uint32_t out_h,
        bool need_shm,
        bool need_png,
        std::string& err) {
        if (need_shm) {
            const size_t f16_bytes =
                static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4 * sizeof(half_t);
            if (!ensure_shared_buffer(dev, readback_buf, f16_bytes)) {
                err = "Failed to allocate Metal RGBA16F readback buffer";
                return false;
            }
        }
        if (need_png) {
            if (!tonemap_tex) {
                tonemap_tex = make_texture_2d(
                    dev,
                    MTLPixelFormatRGBA8Unorm,
                    out_w,
                    out_h,
                    MTLStorageModePrivate,
                    MTLTextureUsageShaderWrite);
                if (!tonemap_tex) {
                    err = "Failed to allocate Metal RGBA8Unorm tonemap texture";
                    return false;
                }
            }
            const size_t u8_bytes =
                static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4;
            if (!ensure_shared_buffer(dev, png_readback_buf, u8_bytes)) {
                err = "Failed to allocate Metal RGBA8 PNG readback buffer";
                return false;
            }
        }
        return true;
    }

    id<MTLTexture> get_or_load_lut3d(const std::string& lut_path, std::string& err) {
        if (lut_path.empty()) {
            return nil;
        }
        struct stat st {};
        if (::stat(lut_path.c_str(), &st) != 0) {
            err = "Failed to stat OCIO LUT SHM '" + lut_path + "': " + std::strerror(errno);
            return nil;
        }
        const int64_t mtime = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL +
                              static_cast<int64_t>(st.st_mtimespec.tv_nsec);
        const int64_t fsize = static_cast<int64_t>(st.st_size);
        if (cached_lut_tex && cached_lut_path == lut_path && cached_lut_mtime == mtime &&
            cached_lut_size == fsize) {
            return cached_lut_tex;
        }

        MmapShmFrame lut_frame;
        if (!lut_frame.open_file(lut_path, err)) {
            return nil;
        }
        const uint32_t n = lut_frame.width;
        if (n < 2 || n > 65 || lut_frame.height != n * n || lut_frame.channels != 4 ||
            lut_frame.dtype != kShmDtypeF32) {
            err = "Invalid 3D LUT SHM layout (expected Nx(N*N)x4 f32 with 2<=N<=65)";
            return nil;
        }

        MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
        desc.textureType = MTLTextureType3D;
        desc.pixelFormat = MTLPixelFormatRGBA16Float;
        desc.width = n;
        desc.height = n;
        desc.depth = n;
        desc.mipmapLevelCount = 1;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;

        id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
        if (!tex) {
            err = "Failed to allocate 3D OCIO LUT Metal texture";
            return nil;
        }

        const size_t total_elems = static_cast<size_t>(n) * n * n * 4;
        scratch_f16.resize(total_elems);
        f32_to_f16_row(lut_frame.payload_f32(), scratch_f16.data(), total_elems);

        MTLRegion region = MTLRegionMake3D(0, 0, 0, n, n, n);
        [tex replaceRegion:region
               mipmapLevel:0
                     slice:0
                 withBytes:scratch_f16.data()
               bytesPerRow:static_cast<NSUInteger>(n) * 4 * sizeof(half_t)
             bytesPerImage:static_cast<NSUInteger>(n) * n * 4 * sizeof(half_t)];

        cached_lut_path = lut_path;
        cached_lut_mtime = mtime;
        cached_lut_size = fsize;
        cached_lut_tex = tex;
        return tex;
    }

    void encode_tonemap_and_readback(
        id<MTLCommandBuffer> cb,
        id<MTLTexture> out_tex,
        id<MTLBuffer> readback_buf,
        id<MTLTexture> tonemap_tex,
        id<MTLBuffer> png_readback_buf,
        uint32_t out_w,
        uint32_t out_h,
        bool need_shm,
        bool need_png,
        bool png_flip_y,
        bool use_agx,
        bool force_opaque,
        id<MTLTexture> lut_tex = nil) {
        if (need_png) {
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            if (lut_tex != nil) {
                [ce setComputePipelineState:pso_ocio_lut_tonemap];
                [ce setTexture:out_tex atIndex:0];
                [ce setTexture:tonemap_tex atIndex:1];
                [ce setTexture:lut_tex atIndex:2];
            } else {
                [ce setComputePipelineState:pso_agx_tonemap];
                [ce setTexture:out_tex atIndex:0];
                [ce setTexture:tonemap_tex atIndex:1];
            }
            TonemapParamsHost params{
                out_w,
                out_h,
                png_flip_y ? 1u : 0u,
                use_agx ? 1u : 0u,
                force_opaque ? 1u : 0u,
                0u,
                0u,
                0u,
            };
            [ce setBytes:&params length:sizeof(params) atIndex:0];
            MTLSize tg = MTLSizeMake(16, 16, 1);
            MTLSize grid = MTLSizeMake(out_w, out_h, 1);
            [ce dispatchThreads:grid threadsPerThreadgroup:tg];
            [ce endEncoding];
        }

        if (need_shm || need_png) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (need_shm) {
                const NSUInteger bpr = static_cast<NSUInteger>(out_w) * 4 * sizeof(half_t);
                const NSUInteger bpi = bpr * static_cast<NSUInteger>(out_h);
                [blit copyFromTexture:out_tex
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(out_w, out_h, 1)
                             toBuffer:readback_buf
                    destinationOffset:0
               destinationBytesPerRow:bpr
             destinationBytesPerImage:bpi];
            }
            if (need_png) {
                const NSUInteger bpr = static_cast<NSUInteger>(out_w) * 4;
                const NSUInteger bpi = bpr * static_cast<NSUInteger>(out_h);
                [blit copyFromTexture:tonemap_tex
                          sourceSlice:0
                          sourceLevel:0
                         sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(out_w, out_h, 1)
                             toBuffer:png_readback_buf
                    destinationOffset:0
               destinationBytesPerRow:bpr
             destinationBytesPerImage:bpi];
            }
            [blit endEncoding];
        }
    }

    SpatialCacheEntry* get_or_create_spatial(
        const SpatialCacheKey& key,
        bool& cache_hit,
        std::string& err) {
        for (auto& entry : spatial_cache) {
            if (entry.key == key) {
                cache_hit = true;
                return &entry;
            }
        }
        cache_hit = false;

        if (![MTLFXSpatialScalerDescriptor supportsDevice:dev]) {
            err = "MTLFXSpatialScaler is not supported on this Metal device";
            return nullptr;
        }

        MTLFXSpatialScalerDescriptor* desc = [[MTLFXSpatialScalerDescriptor alloc] init];
        desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
        desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
        desc.inputWidth = key.in_w;
        desc.inputHeight = key.in_h;
        desc.outputWidth = key.out_w;
        desc.outputHeight = key.out_h;
        desc.colorProcessingMode = key.color_mode;

        id<MTLFXSpatialScaler> scaler = [desc newSpatialScalerWithDevice:dev];
        if (!scaler) {
            err = "Failed to create MTLFXSpatialScaler (check dimensions/scale factor)";
            return nullptr;
        }

        SpatialCacheEntry entry;
        entry.key = key;
        entry.scaler = scaler;
        entry.in_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.colorTextureUsage | MTLTextureUsageShaderRead);
        entry.out_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.out_w,
            key.out_h,
            MTLStorageModePrivate,
            scaler.outputTextureUsage | MTLTextureUsageRenderTarget |
                MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead);

        if (!entry.in_tex || !entry.out_tex) {
            err = "Failed to allocate Metal textures for spatial scaling";
            return nullptr;
        }

        if (spatial_cache.size() >= kMaxCachedScalers) {
            spatial_cache.pop_front();
        }
        spatial_cache.push_back(std::move(entry));
        return &spatial_cache.back();
    }

    API_AVAILABLE(macos(26.0))
    DenoisedCacheEntry* get_or_create_denoised(
        const DenoisedCacheKey& key,
        bool& cache_hit,
        std::string& err) {
        for (auto& entry : denoised_cache) {
            if (entry.key == key) {
                cache_hit = true;
                return &entry;
            }
        }
        cache_hit = false;

        if (![MTLFXTemporalDenoisedScalerDescriptor supportsDevice:dev]) {
            err = "MTLFXTemporalDenoisedScaler is not supported on this Metal device";
            return nullptr;
        }

        MTLFXTemporalDenoisedScalerDescriptor* desc =
            [[MTLFXTemporalDenoisedScalerDescriptor alloc] init];
        desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
        desc.depthTextureFormat = MTLPixelFormatR32Float;
        desc.motionTextureFormat = MTLPixelFormatRG16Float;
        if (key.reactive) {
            // Defer motion-only pipeline compilation until explicitly requested.
            auto ensure_reveal_pso = [&](NSString* fn_name,
                                         __strong id<MTLComputePipelineState>& pso_slot) -> bool {
                if (pso_slot) return true;
                id<MTLFunction> fn = [shader_lib newFunctionWithName:fn_name];
                NSError* p_err = nil;
                if (fn) {
                    pso_slot = [dev newComputePipelineStateWithFunction:fn error:&p_err];
                }
                if (!pso_slot) {
                    err = p_err ? [[p_err localizedDescription] UTF8String]
                                : (std::string("Missing ") + [fn_name UTF8String]);
                    return false;
                }
                return true;
            };
            if (!ensure_reveal_pso(@"reveal_mask_detect", pso_reveal_detect) ||
                !ensure_reveal_pso(@"reveal_mask_dilate", pso_reveal_dilate)) {
                return nullptr;
            }
            desc.reactiveMaskTextureEnabled = YES;
            desc.reactiveMaskTextureFormat = MTLPixelFormatR8Unorm;
        }
        desc.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
        desc.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
        desc.normalTextureFormat = MTLPixelFormatRGBA16Float;
        desc.roughnessTextureFormat = MTLPixelFormatR16Float;
        desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
        desc.inputWidth = key.in_w;
        desc.inputHeight = key.in_h;
        desc.outputWidth = key.out_w;
        desc.outputHeight = key.out_h;
        desc.autoExposureEnabled = NO;
        desc.requiresSynchronousInitialization = YES;

        id<MTLFXTemporalDenoisedScaler> scaler = [desc newTemporalDenoisedScalerWithDevice:dev];
        if (!scaler) {
            const float min_scale =
                [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMinScaleForDevice:dev];
            const float max_scale =
                [MTLFXTemporalDenoisedScalerDescriptor supportedInputContentMaxScaleForDevice:dev];
            char msg_buf[256];
            std::snprintf(
                msg_buf,
                sizeof(msg_buf),
                "Failed to create MTLFXTemporalDenoisedScaler for %ux%u -> %ux%u "
                "(device supported scale range: %.2fx..%.2fx)",
                key.in_w,
                key.in_h,
                key.out_w,
                key.out_h,
                min_scale,
                max_scale);
            err = msg_buf;
            return nullptr;
        }

        DenoisedCacheEntry entry;
        entry.key = key;
        entry.scaler_obj = scaler;
        entry.color_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.colorTextureUsage | MTLTextureUsageShaderRead);
        entry.depth_tex = make_texture_2d(
            dev,
            MTLPixelFormatR32Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.depthTextureUsage | MTLTextureUsageShaderRead);
        entry.motion_tex = make_texture_2d(
            dev,
            MTLPixelFormatRG16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.motionTextureUsage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        if (key.reactive) {
            entry.reactive_tex = make_texture_2d(
                dev, MTLPixelFormatR8Unorm, key.in_w, key.in_h, MTLStorageModePrivate,
                scaler.reactiveTextureUsage | MTLTextureUsageShaderWrite);
            const auto usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            entry.raw_reactive_tex = make_texture_2d(
                dev, MTLPixelFormatRG8Unorm, key.in_w, key.in_h, MTLStorageModePrivate, usage);
            entry.prev_depth_nrm_tex = make_texture_2d(
                dev, MTLPixelFormatRGBA32Float, key.in_w, key.in_h, MTLStorageModePrivate, usage);
            entry.curr_depth_nrm_tex = make_texture_2d(
                dev, MTLPixelFormatRGBA32Float, key.in_w, key.in_h, MTLStorageModePrivate, usage);
            entry.prev_alb_rough_tex = make_texture_2d(
                dev, MTLPixelFormatRGBA16Float, key.in_w, key.in_h, MTLStorageModePrivate, usage);
            entry.curr_alb_rough_tex = make_texture_2d(
                dev, MTLPixelFormatRGBA16Float, key.in_w, key.in_h, MTLStorageModePrivate, usage);
            entry.prev_tm_col_tex = make_texture_2d(
                dev, MTLPixelFormatRGBA16Float, key.in_w, key.in_h, MTLStorageModePrivate, usage);
            entry.curr_tm_col_tex = make_texture_2d(
                dev, MTLPixelFormatRGBA16Float, key.in_w, key.in_h, MTLStorageModePrivate, usage);
            entry.disocc_counter_buf =
                [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
            if (!entry.reactive_tex || !entry.raw_reactive_tex ||
                !entry.prev_depth_nrm_tex || !entry.curr_depth_nrm_tex ||
                !entry.prev_alb_rough_tex || !entry.curr_alb_rough_tex ||
                !entry.prev_tm_col_tex || !entry.curr_tm_col_tex ||
                !entry.disocc_counter_buf) {
                err = "Failed to allocate temporal reveal textures";
                return nullptr;
            }
        }
        entry.diffuse_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.diffuseAlbedoTextureUsage | MTLTextureUsageShaderRead);
        entry.specular_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.specularAlbedoTextureUsage | MTLTextureUsageShaderRead);
        entry.normal_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.normalTextureUsage | MTLTextureUsageShaderRead);
        entry.roughness_tex = make_texture_2d(
            dev,
            MTLPixelFormatR16Float,
            key.in_w,
            key.in_h,
            MTLStorageModeShared,
            scaler.roughnessTextureUsage | MTLTextureUsageShaderRead);
        entry.out_tex = make_texture_2d(
            dev,
            MTLPixelFormatRGBA16Float,
            key.out_w,
            key.out_h,
            MTLStorageModePrivate,
            scaler.outputTextureUsage | MTLTextureUsageRenderTarget |
                MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead);

        if (!entry.color_tex || !entry.depth_tex || !entry.motion_tex || !entry.diffuse_tex ||
            !entry.specular_tex || !entry.normal_tex || !entry.roughness_tex || !entry.out_tex) {
            err = "Failed to allocate Metal textures for temporal denoised scaler";
            return nullptr;
        }

        if (denoised_cache.size() >= kMaxCachedScalers) {
            denoised_cache.pop_front();
        }
        denoised_cache.push_back(std::move(entry));
        return &denoised_cache.back();
    }
};

// -----------------------------------------------------------------------------
// JSON extraction helpers
// -----------------------------------------------------------------------------

static bool extract_required_string(
    NSDictionary* dict,
    NSString* key,
    std::string& out,
    std::string& err) {
    id val = dict[key];
    if (![val isKindOfClass:[NSString class]] || [(NSString*)val length] == 0) {
        err = std::string("Missing or invalid string field '") + [key UTF8String] + "'";
        return false;
    }
    out = std::string([(NSString*)val UTF8String]);
    return true;
}

static bool extract_optional_string(
    NSDictionary* dict,
    NSString* key,
    const std::string& default_val,
    std::string& out,
    std::string& err) {
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        out = default_val;
        return true;
    }
    if (![val isKindOfClass:[NSString class]]) {
        err = std::string("Field '") + [key UTF8String] + "' must be a string";
        return false;
    }
    out = std::string([(NSString*)val UTF8String]);
    return true;
}

static bool extract_optional_double(
    NSDictionary* dict,
    NSString* key,
    double default_val,
    double& out,
    std::string& err) {
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        out = default_val;
        return true;
    }
    if (![val isKindOfClass:[NSNumber class]]) {
        err = std::string("Field '") + [key UTF8String] + "' must be numeric";
        return false;
    }
    double d = [(NSNumber*)val doubleValue];
    if (!std::isfinite(d)) {
        err = std::string("Field '") + [key UTF8String] + "' must be finite";
        return false;
    }
    out = d;
    return true;
}

static bool extract_optional_float(
    NSDictionary* dict,
    NSString* key,
    float default_val,
    float& out,
    std::string& err) {
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        out = default_val;
        return true;
    }
    if (![val isKindOfClass:[NSNumber class]]) {
        err = std::string("Field '") + [key UTF8String] + "' must be numeric";
        return false;
    }
    float f = [(NSNumber*)val floatValue];
    if (!std::isfinite(f)) {
        err = std::string("Field '") + [key UTF8String] + "' must be finite";
        return false;
    }
    out = f;
    return true;
}

static bool extract_optional_bool(
    NSDictionary* dict,
    NSString* key,
    bool default_val,
    bool& out,
    std::string& err) {
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        out = default_val;
        return true;
    }
    if (![val isKindOfClass:[NSNumber class]]) {
        err = std::string("Field '") + [key UTF8String] + "' must be boolean";
        return false;
    }
    out = [(NSNumber*)val boolValue] ? true : false;
    return true;
}

static bool extract_optional_mat4(
    NSDictionary* dict,
    NSString* key,
    simd_float4x4& out,
    bool& present,
    std::string& err) {
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        out = matrix_identity_float4x4;
        present = false;
        return true;
    }
    if (![val isKindOfClass:[NSArray class]]) {
        err = std::string("Matrix field '") + [key UTF8String] + "' must be an array of 16 floats";
        return false;
    }
    NSArray* arr = (NSArray*)val;
    if ([arr count] != 16) {
        err = std::string("Matrix field '") + [key UTF8String] + "' must contain exactly 16 elements";
        return false;
    }
    float m[16];
    for (NSUInteger idx = 0; idx < 16; ++idx) {
        id elem = arr[idx];
        if (![elem isKindOfClass:[NSNumber class]]) {
            err = std::string("Matrix field '") + [key UTF8String] + "' contains non-numeric value";
            return false;
        }
        float f = [(NSNumber*)elem floatValue];
        if (!std::isfinite(f)) {
            err = std::string("Matrix field '") + [key UTF8String] + "' contains non-finite value";
            return false;
        }
        m[idx] = f;
    }
    out.columns[0] = simd_make_float4(m[0], m[1], m[2], m[3]);
    out.columns[1] = simd_make_float4(m[4], m[5], m[6], m[7]);
    out.columns[2] = simd_make_float4(m[8], m[9], m[10], m[11]);
    out.columns[3] = simd_make_float4(m[12], m[13], m[14], m[15]);
    present = true;
    return true;
}

static bool extract_string_array(
    NSDictionary* dict,
    NSString* key,
    bool required,
    std::vector<std::string>& out,
    std::string& err) {
    out.clear();
    id val = dict[key];
    if (!val || val == [NSNull null]) {
        if (required) {
            err = std::string("Missing required string array '") + [key UTF8String] + "'";
            return false;
        }
        return true;
    }
    if (![val isKindOfClass:[NSArray class]]) {
        err = std::string("Field '") + [key UTF8String] + "' must be an array of strings";
        return false;
    }
    NSArray* arr = (NSArray*)val;
    out.reserve([arr count]);
    for (NSUInteger i = 0; i < [arr count]; ++i) {
        id item = arr[i];
        if (![item isKindOfClass:[NSString class]] || [(NSString*)item length] == 0) {
            err = std::string("Field '") + [key UTF8String] + "[" + std::to_string(i) +
                  "]' must be a non-empty string";
            return false;
        }
        out.emplace_back([(NSString*)item UTF8String]);
    }
    if (required && out.empty()) {
        err = std::string("Field '") + [key UTF8String] + "' must be non-empty";
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Subcommand: info
// -----------------------------------------------------------------------------

static int run_info(MetalFXContext& ctx) {
    std::string err;
    if (!ctx.init(err)) {
        print_error_json(err);
        return 1;
    }

    const BOOL spatial_supported = [MTLFXSpatialScalerDescriptor supportsDevice:ctx.dev];
    BOOL temporal_denoised_supported = NO;
    BOOL metal4_fx_supported = NO;

    if (@available(macOS 26.0, *)) {
        temporal_denoised_supported = [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:ctx.dev];
        metal4_fx_supported = [MTLFXSpatialScalerDescriptor supportsMetal4FX:ctx.dev] ||
                              [MTLFXTemporalDenoisedScalerDescriptor supportsMetal4FX:ctx.dev];
    }

    const uint64_t working_set = static_cast<uint64_t>(ctx.dev.recommendedMaxWorkingSetSize);

    std::printf(
        "{\"ok\": true, \"device\": \"%s\", \"spatial_supported\": %s, "
        "\"temporal_denoised_supported\": %s, \"metal4_fx_supported\": %s, \"reveal_mask\": true, "
        "\"recommended_max_working_set_bytes\": %llu}\n",
        json_escape(ctx.dev_name).c_str(),
        spatial_supported ? "true" : "false",
        temporal_denoised_supported ? "true" : "false",
        metal4_fx_supported ? "true" : "false",
        static_cast<unsigned long long>(working_set));
    std::fflush(stdout);
    return 0;
}

static int cmd_info() {
    MetalFXContext ctx;
    return run_info(ctx);
}

// -----------------------------------------------------------------------------
// Subcommand: spatial
// -----------------------------------------------------------------------------

static bool parse_u32_arg(const char* s, uint32_t& out) {
    if (!s || *s == '\0') {
        return false;
    }
    char* end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (end == s || *end != '\0' || v == 0 || v > kMaxShmDimension) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

static int run_spatial(
    MetalFXContext& ctx,
    const std::string& in_path,
    const std::string& out_path,
    const std::string& png_out_path,
    uint32_t out_width,
    uint32_t out_height,
    const std::string& color_mode_str,
    bool flip_y,
    bool agx,
    bool png_flip_y,
    const std::string& lut_path = "") {
    const auto t_total_start = std::chrono::steady_clock::now();

    if (out_path.empty() && png_out_path.empty()) {
        print_error_json("Spatial request requires at least one of 'out' or 'png_out'");
        return 1;
    }

    MTLFXSpatialScalerColorProcessingMode color_mode = MTLFXSpatialScalerColorProcessingModeHDR;
    if (color_mode_str == "hdr") {
        color_mode = MTLFXSpatialScalerColorProcessingModeHDR;
    } else if (color_mode_str == "linear") {
        color_mode = MTLFXSpatialScalerColorProcessingModeLinear;
    } else if (color_mode_str == "perceptual") {
        color_mode = MTLFXSpatialScalerColorProcessingModePerceptual;
    } else {
        print_error_json("Invalid --color-mode '" + color_mode_str +
                         "' (expected hdr, linear, or perceptual)");
        return 1;
    }

    std::string err;
    MmapShmFrame in_frame;
    if (!in_frame.open_file(in_path, err)) {
        print_error_json(err);
        return 1;
    }

    const uint32_t in_width = in_frame.width;
    const uint32_t in_height = in_frame.height;
    const bool need_shm = !out_path.empty();
    const bool need_png = !png_out_path.empty();

    const auto t_init_start = std::chrono::steady_clock::now();
    if (!ctx.init(err)) {
        print_error_json(err);
        return 1;
    }

    bool cache_hit = false;
    const SpatialCacheKey key{in_width, in_height, out_width, out_height, color_mode};
    SpatialCacheEntry* entry = ctx.get_or_create_spatial(key, cache_hit, err);
    if (!entry) {
        print_error_json(err);
        return 1;
    }
    if (!ctx.ensure_output_targets(
            entry->readback_buf,
            entry->tonemap_tex,
            entry->png_readback_buf,
            out_width,
            out_height,
            need_shm,
            need_png,
            err)) {
        print_error_json(err);
        return 1;
    }
    const auto t_init_end = std::chrono::steady_clock::now();

    if (!upload_rgba16f(in_frame, entry->in_tex, flip_y, 1.0f, ctx.scratch_f16, err)) {
        print_error_json(err);
        return 1;
    }

    const bool force_opaque = (in_frame.channels == 3);

    entry->scaler.colorTexture = entry->in_tex;
    entry->scaler.outputTexture = entry->out_tex;
    entry->scaler.inputContentWidth = in_width;
    entry->scaler.inputContentHeight = in_height;

    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    if (!cb) {
        print_error_json("Failed to create MTLCommandBuffer");
        return 1;
    }

    id<MTLTexture> lut_tex = nil;
    if (need_png && !lut_path.empty()) {
        lut_tex = ctx.get_or_load_lut3d(lut_path, err);
        if (!lut_tex) {
            print_error_json(err);
            return 1;
        }
    }

    [entry->scaler encodeToCommandBuffer:cb];
    ctx.encode_tonemap_and_readback(
        cb,
        entry->out_tex,
        entry->readback_buf,
        entry->tonemap_tex,
        entry->png_readback_buf,
        out_width,
        out_height,
        need_shm,
        need_png,
        png_flip_y,
        agx,
        force_opaque,
        lut_tex);

    const auto t_gpu_wall_start = std::chrono::steady_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    const auto t_gpu_wall_end = std::chrono::steady_clock::now();

    if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
        std::string gpu_err = cb.error
                                  ? std::string([[cb.error localizedDescription] UTF8String])
                                  : "command buffer did not complete";
        print_error_json("Metal spatial execution failed: " + gpu_err);
        return 1;
    }

    const double gpu_ms =
        command_buffer_gpu_ms(cb, elapsed_ms(t_gpu_wall_start, t_gpu_wall_end));

    if (need_shm) {
        if (!write_shm_rgba16f_buf_atomic(
                out_path,
                entry->readback_buf,
                out_width,
                out_height,
                flip_y,
                force_opaque,
                err)) {
            print_error_json(err);
            return 1;
        }
    }

    double encode_ms = 0.0;
    if (need_png) {
        const auto t_enc_start = std::chrono::steady_clock::now();
        if (!write_image_rgba8_buf_atomic(
                png_out_path, entry->png_readback_buf, out_width, out_height, err)) {
            print_error_json(err);
            return 1;
        }
        encode_ms = elapsed_ms(t_enc_start, std::chrono::steady_clock::now());
    }

    const auto t_total_end = std::chrono::steady_clock::now();

    std::printf(
        "{\"ok\": true, \"mode\": \"spatial\", \"cached\": %s, \"device\": \"%s\", "
        "\"in_res\": [%u, %u], \"out_res\": [%u, %u], "
        "\"init_ms\": %.3f, \"gpu_ms\": %.3f, \"encode_ms\": %.3f, \"total_ms\": %.3f, "
        "\"out_path\": \"%s\", \"png_out\": \"%s\"}\n",
        cache_hit ? "true" : "false",
        json_escape(ctx.dev_name).c_str(),
        in_width,
        in_height,
        out_width,
        out_height,
        elapsed_ms(t_init_start, t_init_end),
        gpu_ms,
        encode_ms,
        elapsed_ms(t_total_start, t_total_end),
        json_escape(out_path).c_str(),
        json_escape(png_out_path).c_str());
    std::fflush(stdout);
    return 0;
}

static int cmd_spatial(int argc, const char* argv[]) {
    std::string in_path;
    std::string out_path;
    std::string png_out_path;
    uint32_t out_width = 0;
    uint32_t out_height = 0;
    std::string color_mode_str = "hdr";
    bool flip_y = false;
    bool agx = true;
    bool png_flip_y = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                print_error_json(std::string("Missing value for ") + flag);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--in") {
            const char* v = require_next("--in");
            if (!v) return 1;
            in_path = v;
        } else if (arg == "--out") {
            const char* v = require_next("--out");
            if (!v) return 1;
            out_path = v;
        } else if (arg == "--png-out") {
            const char* v = require_next("--png-out");
            if (!v) return 1;
            png_out_path = v;
        } else if (arg == "--no-agx") {
            agx = false;
        } else if (arg == "--png-flip-y") {
            png_flip_y = true;
        } else if (arg == "--out-width") {
            const char* v = require_next("--out-width");
            if (!v || !parse_u32_arg(v, out_width)) {
                print_error_json("Invalid --out-width value");
                return 1;
            }
        } else if (arg == "--out-height") {
            const char* v = require_next("--out-height");
            if (!v || !parse_u32_arg(v, out_height)) {
                print_error_json("Invalid --out-height value");
                return 1;
            }
        } else if (arg == "--color-mode") {
            const char* v = require_next("--color-mode");
            if (!v) return 1;
            color_mode_str = v;
        } else if (arg == "--flip-y") {
            flip_y = true;
        } else {
            print_error_json("Unknown argument for spatial: " + arg);
            return 1;
        }
    }

    if (in_path.empty() || (out_path.empty() && png_out_path.empty()) ||
        out_width == 0 || out_height == 0) {
        print_error_json(
            "Usage: albedo-metalfx spatial --in <color.shm> [--out <out.shm>] "
            "[--png-out <out.png|jpg>] [--no-agx] [--png-flip-y] "
            "--out-width W --out-height H [--color-mode hdr|linear|perceptual] [--flip-y]");
        return 1;
    }

    MetalFXContext ctx;
    return run_spatial(
        ctx,
        in_path,
        out_path,
        png_out_path,
        out_width,
        out_height,
        color_mode_str,
        flip_y,
        agx,
        png_flip_y);
}

// -----------------------------------------------------------------------------
// Subcommand: denoised (MTLFXTemporalDenoisedScaler + Analytical Motion + AgX)
// -----------------------------------------------------------------------------

struct DenoisedFrameSpec {
    std::string color_path;
    std::string depth_path;
    std::string motion_path;
    std::string motion_mode = "shm";
    std::string diffuse_albedo_path;
    std::string specular_albedo_path;
    std::string normal_path;
    std::string roughness_path;
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    float motion_scale_x = 1.0f;
    float motion_scale_y = 1.0f;
    bool has_reset_override = false;
    bool reset_override = false;
    bool has_camera_matrices = false;
    simd_float4x4 world_to_view = matrix_identity_float4x4;
    simd_float4x4 view_to_clip = matrix_identity_float4x4;
    bool has_prev_view_proj = false;
    bool has_curr_inv_view_proj = false;
    simd_float4x4 prev_view_proj = matrix_identity_float4x4;
    simd_float4x4 curr_inv_view_proj = matrix_identity_float4x4;
};

static bool check_frame_dims(
    const MmapShmFrame& frame,
    const char* name,
    uint32_t expected_w,
    uint32_t expected_h,
    std::string& err) {
    if (frame.width != expected_w || frame.height != expected_h) {
        err = std::string("Frame buffer '") + name + "' resolution mismatch: got " +
              std::to_string(frame.width) + "x" + std::to_string(frame.height) + ", expected " +
              std::to_string(expected_w) + "x" + std::to_string(expected_h);
        return false;
    }
    return true;
}

static int run_denoised(
    MetalFXContext& ctx,
    const std::string& manifest_path,
    const std::string& out_path,
    const std::string& png_out_path,
    const std::string& session_id_override,
    bool agx,
    bool png_flip_y,
    const std::string& lut_path = "") {
    const auto t_total_start = std::chrono::steady_clock::now();

    if (out_path.empty() && png_out_path.empty()) {
        print_error_json("Denoised request requires at least one of 'out' or 'png_out'");
        return 1;
    }

    if (@available(macOS 26.0, *)) {
        NSError* ns_err = nil;
        NSString* ns_manifest_path = [NSString stringWithUTF8String:manifest_path.c_str()];
        NSData* json_data = [NSData dataWithContentsOfFile:ns_manifest_path
                                                   options:0
                                                     error:&ns_err];
        if (!json_data) {
            std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                     : "failed to read manifest";
            print_error_json("Failed to read manifest '" + manifest_path + "': " + msg);
            return 1;
        }

        id root_obj = [NSJSONSerialization JSONObjectWithData:json_data options:0 error:&ns_err];
        if (!root_obj || ![root_obj isKindOfClass:[NSDictionary class]]) {
            std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                     : "manifest root must be a JSON object";
            print_error_json("Invalid manifest JSON: " + msg);
            return 1;
        }
        NSDictionary* root = (NSDictionary*)root_obj;

        id out_w_obj = root[@"out_width"];
        id out_h_obj = root[@"out_height"];
        if (![out_w_obj isKindOfClass:[NSNumber class]] ||
            ![out_h_obj isKindOfClass:[NSNumber class]]) {
            print_error_json("Manifest must specify numeric 'out_width' and 'out_height'");
            return 1;
        }
        const long long out_w_ll = [(NSNumber*)out_w_obj longLongValue];
        const long long out_h_ll = [(NSNumber*)out_h_obj longLongValue];
        if (out_w_ll <= 0 || out_w_ll > kMaxShmDimension ||
            out_h_ll <= 0 || out_h_ll > kMaxShmDimension) {
            print_error_json("Manifest 'out_width'/'out_height' out of valid range");
            return 1;
        }
        const uint32_t out_width = static_cast<uint32_t>(out_w_ll);
        const uint32_t out_height = static_cast<uint32_t>(out_h_ll);

        std::string err;
        bool flip_y = true;
        bool depth_reversed = false;
        bool reactive = false;
        float default_motion_scale_x = 1.0f;
        float default_motion_scale_y = 1.0f;
        std::string manifest_session_id = "default";
        if (!extract_optional_bool(root, @"flip_y", true, flip_y, err) ||
            !extract_optional_bool(root, @"depth_reversed", false, depth_reversed, err) ||
            !extract_optional_bool(root, @"reveal_mask", false, reactive, err) ||
            !extract_optional_float(root, @"motion_vector_scale_x", 1.0f, default_motion_scale_x, err) ||
            !extract_optional_float(root, @"motion_vector_scale_y", 1.0f, default_motion_scale_y, err) ||
            !extract_optional_string(root, @"session_id", "default", manifest_session_id, err)) {
            print_error_json(err);
            return 1;
        }
        const std::string effective_session_id =
            !session_id_override.empty()
                ? session_id_override
                : (manifest_session_id.empty() ? std::string("default") : manifest_session_id);

        id frames_obj = root[@"frames"];
        if (![frames_obj isKindOfClass:[NSArray class]] || [(NSArray*)frames_obj count] == 0) {
            print_error_json("Manifest 'frames' must be a non-empty array");
            return 1;
        }
        NSArray* frames_arr = (NSArray*)frames_obj;

        std::vector<DenoisedFrameSpec> frames;
        frames.reserve([frames_arr count]);
        for (NSUInteger i = 0; i < [frames_arr count]; ++i) {
            id entry_obj = frames_arr[i];
            if (![entry_obj isKindOfClass:[NSDictionary class]]) {
                print_error_json("Manifest frames[" + std::to_string(i) + "] must be an object");
                return 1;
            }
            NSDictionary* entry = (NSDictionary*)entry_obj;
            DenoisedFrameSpec spec;
            bool dummy_w2v = false;
            bool dummy_v2c = false;
            if (!extract_required_string(entry, @"color", spec.color_path, err) ||
                !extract_required_string(entry, @"depth", spec.depth_path, err) ||
                !extract_optional_string(entry, @"motion_mode", "shm", spec.motion_mode, err) ||
                !extract_optional_string(entry, @"motion", "", spec.motion_path, err) ||
                !extract_required_string(entry, @"diffuse_albedo", spec.diffuse_albedo_path, err) ||
                !extract_required_string(entry, @"specular_albedo", spec.specular_albedo_path, err) ||
                !extract_required_string(entry, @"normal", spec.normal_path, err) ||
                !extract_required_string(entry, @"roughness", spec.roughness_path, err) ||
                !extract_optional_float(entry, @"jitter_x", 0.0f, spec.jitter_x, err) ||
                !extract_optional_float(entry, @"jitter_y", 0.0f, spec.jitter_y, err) ||
                !extract_optional_float(entry, @"motion_vector_scale_x", default_motion_scale_x, spec.motion_scale_x, err) ||
                !extract_optional_float(entry, @"motion_vector_scale_y", default_motion_scale_y, spec.motion_scale_y, err) ||
                !extract_optional_mat4(entry, @"world_to_view", spec.world_to_view, dummy_w2v, err) ||
                !extract_optional_mat4(entry, @"view_to_clip", spec.view_to_clip, dummy_v2c, err) ||
                !extract_optional_mat4(entry, @"prev_view_proj", spec.prev_view_proj, spec.has_prev_view_proj, err) ||
                !extract_optional_mat4(entry, @"curr_inv_view_proj", spec.curr_inv_view_proj, spec.has_curr_inv_view_proj, err)) {
                print_error_json("frames[" + std::to_string(i) + "]: " + err);
                return 1;
            }
            spec.has_camera_matrices = dummy_w2v && dummy_v2c;
            if (spec.motion_mode != "shm" && spec.motion_mode != "analytical") {
                print_error_json("frames[" + std::to_string(i) + "]: invalid motion_mode '" +
                                 spec.motion_mode + "' (expected 'shm' or 'analytical')");
                return 1;
            }
            if (spec.motion_mode == "shm" && spec.motion_path.empty()) {
                print_error_json("frames[" + std::to_string(i) +
                                 "]: missing required string field 'motion' for shm motion_mode");
                return 1;
            }
            id reset_val = entry[@"reset_history"];
            if (reset_val && reset_val != [NSNull null]) {
                if (![reset_val isKindOfClass:[NSNumber class]]) {
                    print_error_json("frames[" + std::to_string(i) + "]: 'reset_history' must be boolean");
                    return 1;
                }
                spec.has_reset_override = true;
                spec.reset_override = [(NSNumber*)reset_val boolValue] ? true : false;
            }
            frames.push_back(std::move(spec));
        }

        // Probe input dimensions from frames[0].color
        MmapShmFrame probe_color;
        if (!probe_color.open_file(frames[0].color_path, err)) {
            print_error_json(err);
            return 1;
        }
        const uint32_t in_width = probe_color.width;
        const uint32_t in_height = probe_color.height;
        probe_color.close_mapping();

        const bool need_shm = !out_path.empty();
        const bool need_png = !png_out_path.empty();

        const auto t_init_start = std::chrono::steady_clock::now();
        if (!ctx.init(err)) {
            print_error_json(err);
            return 1;
        }

        bool cache_hit = false;
        const DenoisedCacheKey key{
            effective_session_id, in_width, in_height, out_width, out_height, reactive};
        DenoisedCacheEntry* entry = ctx.get_or_create_denoised(key, cache_hit, err);
        if (!entry) {
            print_error_json(err);
            return 1;
        }
        if (!ctx.ensure_output_targets(
                entry->readback_buf,
                entry->tonemap_tex,
                entry->png_readback_buf,
                out_width,
                out_height,
                need_shm,
                need_png,
                err)) {
            print_error_json(err);
            return 1;
        }
        id<MTLFXTemporalDenoisedScaler> scaler =
            static_cast<id<MTLFXTemporalDenoisedScaler>>(entry->scaler_obj);
        const auto t_init_end = std::chrono::steady_clock::now();

        double total_gpu_ms = 0.0;
        bool history_preserved = false;
        float last_disocclusion_ratio = 0.0f;

        for (size_t i = 0; i < frames.size(); ++i) {
            @autoreleasepool {
                const DenoisedFrameSpec& f = frames[i];
                const bool use_analytical = (f.motion_mode == "analytical");

                MmapShmFrame color_f, depth_f, motion_f, diff_f, spec_f, norm_f, rough_f;
                if (!color_f.open_file(f.color_path, err) ||
                    !depth_f.open_file(f.depth_path, err) ||
                    (!use_analytical && !motion_f.open_file(f.motion_path, err)) ||
                    !diff_f.open_file(f.diffuse_albedo_path, err) ||
                    !spec_f.open_file(f.specular_albedo_path, err) ||
                    !norm_f.open_file(f.normal_path, err) ||
                    !rough_f.open_file(f.roughness_path, err)) {
                    print_error_json("frames[" + std::to_string(i) + "]: " + err);
                    return 1;
                }

                if (!check_frame_dims(color_f, "color", in_width, in_height, err) ||
                    !check_frame_dims(depth_f, "depth", in_width, in_height, err) ||
                    (!use_analytical && !check_frame_dims(motion_f, "motion", in_width, in_height, err)) ||
                    !check_frame_dims(diff_f, "diffuse_albedo", in_width, in_height, err) ||
                    !check_frame_dims(spec_f, "specular_albedo", in_width, in_height, err) ||
                    !check_frame_dims(norm_f, "normal", in_width, in_height, err) ||
                    !check_frame_dims(rough_f, "roughness", in_width, in_height, err)) {
                    print_error_json("frames[" + std::to_string(i) + "]: " + err);
                    return 1;
                }

                if (!upload_rgba16f(color_f, entry->color_tex, flip_y, 1.0f, ctx.scratch_f16, err) ||
                    !upload_r32f(depth_f, entry->depth_tex, flip_y, ctx.scratch_f32, err) ||
                    (!use_analytical && !upload_rg16f(motion_f, entry->motion_tex, flip_y, ctx.scratch_f16, err)) ||
                    !upload_rgba16f(diff_f, entry->diffuse_tex, flip_y, 1.0f, ctx.scratch_f16, err) ||
                    !upload_rgba16f(spec_f, entry->specular_tex, flip_y, 1.0f, ctx.scratch_f16, err) ||
                    !upload_rgba16f(norm_f, entry->normal_tex, flip_y, 0.0f, ctx.scratch_f16, err) ||
                    !upload_r16f(rough_f, entry->roughness_tex, flip_y, ctx.scratch_f16, err)) {
                    print_error_json("frames[" + std::to_string(i) + "]: " + err);
                    return 1;
                }

                // Determine temporal history reset behavior:
                // - Brand-new scaler (!cache_hit) on frame 0 always resets to initialize history.
                // - Cached scaler on frame 0 with explicit reset_history=false preserves live history.
                // - Omitted reset_history defaults to (i == 0 ? YES : NO) for backward compatibility.
                BOOL should_reset = NO;
                if (i == 0) {
                    if (!cache_hit || (reactive && !entry->valid_history)) {
                        should_reset = YES;
                    } else if (f.has_reset_override) {
                        should_reset = f.reset_override ? YES : NO;
                        if (!should_reset) {
                            history_preserved = true;
                        }
                    } else {
                        should_reset = YES;
                    }
                } else {
                    should_reset = f.has_reset_override ? (f.reset_override ? YES : NO) : NO;
                }

                if (use_analytical && (!f.has_prev_view_proj || !f.has_curr_inv_view_proj) &&
                    !should_reset) {
                    print_error_json(
                        "frames[" + std::to_string(i) +
                        "]: analytical motion_mode requires 'prev_view_proj' and 'curr_inv_view_proj'");
                    return 1;
                }

                scaler.colorTexture = entry->color_tex;
                scaler.depthTexture = entry->depth_tex;
                scaler.motionTexture = entry->motion_tex;
                scaler.diffuseAlbedoTexture = entry->diffuse_tex;
                scaler.specularAlbedoTexture = entry->specular_tex;
                scaler.normalTexture = entry->normal_tex;
                scaler.roughnessTexture = entry->roughness_tex;
                scaler.outputTexture = entry->out_tex;

                scaler.shouldResetHistory = should_reset;
                scaler.depthReversed = depth_reversed ? YES : NO;
                scaler.jitterOffsetX = f.jitter_x;
                scaler.jitterOffsetY = f.jitter_y;
                scaler.motionVectorScaleX = f.motion_scale_x;
                scaler.motionVectorScaleY = f.motion_scale_y;
                scaler.worldToViewMatrix = f.world_to_view;
                scaler.viewToClipMatrix = f.view_to_clip;

                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                if (!cb) {
                    print_error_json("Failed to create MTLCommandBuffer");
                    return 1;
                }

                if (use_analytical) {
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    MTLSize tg = MTLSizeMake(16, 16, 1);
                    MTLSize grid = MTLSizeMake(in_width, in_height, 1);
                    if (f.has_prev_view_proj && f.has_curr_inv_view_proj) {
                        [ce setComputePipelineState:ctx.pso_analytical_motion];
                        [ce setTexture:entry->depth_tex atIndex:0];
                        [ce setTexture:entry->motion_tex atIndex:1];
                        MotionParamsHost mparams{
                            f.curr_inv_view_proj,
                            f.prev_view_proj,
                            in_width,
                            in_height,
                            depth_reversed ? 1u : 0u,
                            0u,
                        };
                        [ce setBytes:&mparams length:sizeof(mparams) atIndex:0];
                    } else {
                        [ce setComputePipelineState:ctx.pso_clear_motion];
                        [ce setTexture:entry->motion_tex atIndex:0];
                    }
                    [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                    [ce endEncoding];
                }

                const simd_double4x4 curr_w2v_d = f.has_camera_matrices
                                                      ? mat4d_from_float4x4(f.world_to_view)
                                                      : mat4d_identity_fx();
                const simd_double4x4 curr_v2c_d = f.has_camera_matrices
                                                      ? mat4d_from_float4x4(f.view_to_clip)
                                                      : mat4d_identity_fx();
                const simd_double4x4 curr_vp_d = f.has_camera_matrices
                                                     ? simd_mul(curr_v2c_d, curr_w2v_d)
                                                     : mat4d_identity_fx();

                if (reactive) {
                    scaler.reactiveMaskTexture = entry->reactive_tex;
                    std::memset([entry->disocc_counter_buf contents], 0, 16);

                    simd_float4x4 inv_curr_v2c_f = matrix_identity_float4x4;
                    simd_float4x4 prev_v_from_curr_v_f = matrix_identity_float4x4;
                    simd_float4x4 prev_c_from_curr_v_f = matrix_identity_float4x4;
                    bool has_inv_v2c = false;
                    bool has_prev_reproj = false;
                    if (f.has_camera_matrices) {
                        const simd_double4x4 inv_v2c_d = simd_inverse(curr_v2c_d);
                        if (mat4d_all_finite(inv_v2c_d)) {
                            inv_curr_v2c_f = mat4f_from_double4x4(inv_v2c_d);
                            has_inv_v2c = true;
                        }
                        if (!should_reset && entry->has_prev_camera) {
                            const simd_double4x4 curr_v2w_d = simd_inverse(curr_w2v_d);
                            const simd_double4x4 pv_cv_d = simd_mul(entry->prev_world_to_view, curr_v2w_d);
                            const simd_double4x4 pc_cv_d = simd_mul(entry->prev_view_proj, curr_v2w_d);
                            if (mat4d_all_finite(curr_v2w_d) && mat4d_all_finite(pv_cv_d) &&
                                mat4d_all_finite(pc_cv_d)) {
                                prev_v_from_curr_v_f = mat4f_from_double4x4(pv_cv_d);
                                prev_c_from_curr_v_f = mat4f_from_double4x4(pc_cv_d);
                                has_prev_reproj = true;
                            }
                        }
                    }

                    const MTLSize tg = MTLSizeMake(16, 16, 1);
                    const MTLSize tg_grid = MTLSizeMake((in_width + 15u) / 16u,
                                                        (in_height + 15u) / 16u,
                                                        1u);

                    RevealDetectParamsHost dparams{
                        inv_curr_v2c_f,
                        prev_v_from_curr_v_f,
                        prev_c_from_curr_v_f,
                        in_width,
                        in_height,
                        depth_reversed ? 1u : 0u,
                        should_reset ? 1u : 0u,
                        has_inv_v2c ? 1u : 0u,
                        has_prev_reproj ? 1u : 0u,
                        f.motion_scale_x,
                        f.motion_scale_y,
                    };
                    {
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        if (!ce) {
                            print_error_json("Failed to create reveal detect encoder");
                            return 1;
                        }
                        [ce setComputePipelineState:ctx.pso_reveal_detect];
                        [ce setTexture:entry->depth_tex atIndex:0];
                        [ce setTexture:entry->color_tex atIndex:1];
                        [ce setTexture:entry->motion_tex atIndex:2];
                        [ce setTexture:entry->diffuse_tex atIndex:3];
                        [ce setTexture:entry->specular_tex atIndex:4];
                        [ce setTexture:entry->normal_tex atIndex:5];
                        [ce setTexture:entry->roughness_tex atIndex:6];
                        [ce setTexture:entry->prev_depth_nrm_tex atIndex:7];
                        [ce setTexture:entry->prev_alb_rough_tex atIndex:8];
                        [ce setTexture:entry->prev_tm_col_tex atIndex:9];
                        [ce setTexture:entry->curr_depth_nrm_tex atIndex:10];
                        [ce setTexture:entry->curr_alb_rough_tex atIndex:11];
                        [ce setTexture:entry->curr_tm_col_tex atIndex:12];
                        [ce setTexture:entry->raw_reactive_tex atIndex:13];
                        [ce setBytes:&dparams length:sizeof(dparams) atIndex:0];
                        [ce setBuffer:entry->disocc_counter_buf offset:0 atIndex:1];
                        [ce dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg];
                        [ce endEncoding];
                    }

                    RevealDilateParamsHost dil_params{
                        in_width,
                        in_height,
                        should_reset ? 1u : 0u,
                        0u,
                    };
                    {
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        if (!ce) {
                            print_error_json("Failed to create reveal dilate encoder");
                            return 1;
                        }
                        [ce setComputePipelineState:ctx.pso_reveal_dilate];
                        [ce setTexture:entry->raw_reactive_tex atIndex:0];
                        [ce setTexture:entry->reactive_tex atIndex:1];
                        [ce setBuffer:entry->disocc_counter_buf offset:0 atIndex:0];
                        [ce setBytes:&dil_params length:sizeof(dil_params) atIndex:1];
                        [ce dispatchThreadgroups:tg_grid threadsPerThreadgroup:tg];
                        [ce endEncoding];
                    }
                    entry->valid_history = false;
                }
                [scaler encodeToCommandBuffer:cb];

                if (i + 1 == frames.size()) {
                    id<MTLTexture> lut_tex = nil;
                    if (need_png && !lut_path.empty()) {
                        lut_tex = ctx.get_or_load_lut3d(lut_path, err);
                        if (!lut_tex) {
                            print_error_json(err);
                            return 1;
                        }
                    }
                    ctx.encode_tonemap_and_readback(
                        cb,
                        entry->out_tex,
                        entry->readback_buf,
                        entry->tonemap_tex,
                        entry->png_readback_buf,
                        out_width,
                        out_height,
                        need_shm,
                        need_png,
                        png_flip_y,
                        agx,
                        true,
                        lut_tex);
                }

                const auto t_gpu_wall_start = std::chrono::steady_clock::now();
                [cb commit];
                [cb waitUntilCompleted];
                const auto t_gpu_wall_end = std::chrono::steady_clock::now();

                if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
                    std::string gpu_err =
                        cb.error ? std::string([[cb.error localizedDescription] UTF8String])
                                 : "command buffer did not complete";
                    print_error_json("Metal denoised execution failed on frame " +
                                     std::to_string(i) + ": " + gpu_err);
                    return 1;
                }

                if (reactive) {
                    // Advance within this batch, keeping the cache invalid for
                    // subsequent requests until every requested output succeeds.
                    std::swap(entry->prev_depth_nrm_tex, entry->curr_depth_nrm_tex);
                    std::swap(entry->prev_alb_rough_tex, entry->curr_alb_rough_tex);
                    std::swap(entry->prev_tm_col_tex, entry->curr_tm_col_tex);
                    if (f.has_camera_matrices) {
                        entry->has_prev_camera = true;
                        entry->prev_world_to_view = curr_w2v_d;
                        entry->prev_view_to_clip = curr_v2c_d;
                        entry->prev_view_proj = curr_vp_d;
                    } else {
                        entry->has_prev_camera = false;
                    }
                    const uint32_t disocc_px =
                        *static_cast<const uint32_t*>([entry->disocc_counter_buf contents]);
                    const uint64_t total_px = static_cast<uint64_t>(in_width) * in_height;
                    last_disocclusion_ratio =
                        total_px > 0u
                            ? static_cast<float>(disocc_px) / static_cast<float>(total_px)
                            : 0.0f;
                }
                total_gpu_ms +=
                    command_buffer_gpu_ms(cb, elapsed_ms(t_gpu_wall_start, t_gpu_wall_end));
            }
        }

        if (need_shm) {
            if (!write_shm_rgba16f_buf_atomic(
                    out_path,
                    entry->readback_buf,
                    out_width,
                    out_height,
                    flip_y,
                    true,
                    err)) {
                print_error_json(err);
                return 1;
            }
        }

        double encode_ms = 0.0;
        if (need_png) {
            const auto t_enc_start = std::chrono::steady_clock::now();
            if (!write_image_rgba8_buf_atomic(
                    png_out_path, entry->png_readback_buf, out_width, out_height, err)) {
                print_error_json(err);
                return 1;
            }
            encode_ms = elapsed_ms(t_enc_start, std::chrono::steady_clock::now());
        }

        if (reactive) {
            entry->valid_history = true;
        }
        const auto t_total_end = std::chrono::steady_clock::now();

        std::printf(
            "{\"ok\": true, \"mode\": \"denoised\", \"cached\": %s, \"history_preserved\": %s, "
            "\"disocclusion_ratio\": %.5f, "
            "\"session_id\": \"%s\", \"frames\": %zu, \"device\": \"%s\", "
            "\"in_res\": [%u, %u], \"out_res\": [%u, %u], "
            "\"init_ms\": %.3f, \"gpu_ms\": %.3f, \"encode_ms\": %.3f, \"total_ms\": %.3f, "
            "\"out_path\": \"%s\", \"png_out\": \"%s\"}\n",
            cache_hit ? "true" : "false",
            history_preserved ? "true" : "false",
            static_cast<double>(last_disocclusion_ratio),
            json_escape(effective_session_id).c_str(),
            frames.size(),
            json_escape(ctx.dev_name).c_str(),
            in_width,
            in_height,
            out_width,
            out_height,
            elapsed_ms(t_init_start, t_init_end),
            total_gpu_ms,
            encode_ms,
            elapsed_ms(t_total_start, t_total_end),
            json_escape(out_path).c_str(),
            json_escape(png_out_path).c_str());
        std::fflush(stdout);
        return 0;
    } else {
        print_error_json("MTLFXTemporalDenoisedScaler requires macOS 26.0 or newer");
        return 1;
    }
}

static int cmd_denoised(int argc, const char* argv[]) {
    std::string manifest_path;
    std::string out_path;
    std::string png_out_path;
    std::string session_id;
    bool agx = true;
    bool png_flip_y = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                print_error_json(std::string("Missing value for ") + flag);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--manifest") {
            const char* v = require_next("--manifest");
            if (!v) return 1;
            manifest_path = v;
        } else if (arg == "--out") {
            const char* v = require_next("--out");
            if (!v) return 1;
            out_path = v;
        } else if (arg == "--png-out") {
            const char* v = require_next("--png-out");
            if (!v) return 1;
            png_out_path = v;
        } else if (arg == "--session-id") {
            const char* v = require_next("--session-id");
            if (!v) return 1;
            session_id = v;
        } else if (arg == "--no-agx") {
            agx = false;
        } else if (arg == "--png-flip-y") {
            png_flip_y = true;
        } else {
            print_error_json("Unknown argument for denoised: " + arg);
            return 1;
        }
    }

    if (manifest_path.empty() || (out_path.empty() && png_out_path.empty())) {
        print_error_json(
            "Usage: albedo-metalfx denoised --manifest <manifest.json> "
            "[--out <out.shm>] [--png-out <out.png|jpg>] [--no-agx] [--png-flip-y] [--session-id <id>]");
        return 1;
    }

    MetalFXContext ctx;
    return run_denoised(ctx, manifest_path, out_path, png_out_path, session_id, agx, png_flip_y);
}

// -----------------------------------------------------------------------------
// Subcommand: solve_gram (GPU Metal Inverse-Lighting Cross-Gram Accelerator)
// -----------------------------------------------------------------------------

static bool pack_shm_to_rgb3_f32(
    const MmapShmFrame& frame,
    uint32_t expected_w,
    uint32_t expected_h,
    float* dst,
    const char* label,
    std::string& err) {
    if (frame.dtype != kShmDtypeF32) {
        err = std::string("solve_gram '") + label + "' must be float32 ALBEDO01 SHM";
        return false;
    }
    if (frame.width != expected_w || frame.height != expected_h) {
        err = std::string("solve_gram '") + label + "' resolution mismatch";
        return false;
    }
    const size_t n_px = static_cast<size_t>(expected_w) * static_cast<size_t>(expected_h);
    const float* src = frame.payload_f32();
    if (frame.channels == 3) {
        sanitize_f32_row(src, dst, n_px * 3);
    } else if (frame.channels == 4) {
        f32_rgba4_to_rgb3_sanitized(src, dst, n_px);
    } else if (frame.channels == 1) {
        for (size_t p = 0; p < n_px; ++p) {
            dst[p * 3 + 0] = sanitize_f32_scalar(src[p]);
            dst[p * 3 + 1] = 0.0f;
            dst[p * 3 + 2] = 0.0f;
        }
    } else {
        err = std::string("solve_gram '") + label + "' unsupported channel count (" +
              std::to_string(frame.channels) + ")";
        return false;
    }
    return true;
}

static double compute_glint_tau(const simd_float2* max_rgb, size_t n_px, double quantile) {
    std::vector<double> pos;
    pos.reserve(n_px);
    for (size_t i = 0; i < n_px; ++i) {
        const double v = static_cast<double>(max_rgb[i].x) + static_cast<double>(max_rgb[i].y);
        if (std::isfinite(v) && v > 1e-4) {
            pos.push_back(v);
        }
    }
    if (pos.empty()) {
        return 4.0;
    }
    const double q = std::clamp(quantile, 0.0, 1.0);
    const double idx_f = q * static_cast<double>(pos.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx_f));
    const size_t hi = static_cast<size_t>(std::ceil(idx_f));
    const double frac = idx_f - static_cast<double>(lo);

    std::nth_element(pos.begin(), pos.begin() + static_cast<std::ptrdiff_t>(lo), pos.end());
    const double v_lo = pos[lo];
    double pct = v_lo;
    if (hi > lo) {
        const double v_hi = *std::min_element(
            pos.begin() + static_cast<std::ptrdiff_t>(lo + 1), pos.end());
        pct = v_lo + frac * (v_hi - v_lo);
    }
    return std::max(pct, 1.0);
}

static int run_solve_gram_dict(MetalFXContext& ctx, NSDictionary* req) {
    const auto t_total_start = std::chrono::steady_clock::now();

    std::string err;
    std::vector<std::string> basis_a_paths, basis_b_paths, basis_c_paths;
    std::string target_path, b0_a_path, b0_b_path, b0_c_path;
    double glint_pct_raw = 0.99;

    if (!extract_string_array(req, @"basis_a", true, basis_a_paths, err) ||
        !extract_string_array(req, @"basis_b", true, basis_b_paths, err) ||
        !extract_string_array(req, @"basis_c", false, basis_c_paths, err) ||
        !extract_required_string(req, @"target", target_path, err) ||
        !extract_optional_string(req, @"b0_a", "", b0_a_path, err) ||
        !extract_optional_string(req, @"b0_b", "", b0_b_path, err) ||
        !extract_optional_string(req, @"b0_c", "", b0_c_path, err) ||
        !extract_optional_double(req, @"glint_percentile", 0.99, glint_pct_raw, err)) {
        print_error_json(err);
        return 1;
    }

    const size_t K = basis_a_paths.size();
    if (basis_b_paths.size() != K) {
        print_error_json("solve_gram: basis_a and basis_b must have equal length");
        return 1;
    }
    const bool three_way = !basis_c_paths.empty();
    if (three_way && basis_c_paths.size() != K) {
        print_error_json("solve_gram: basis_c must have the same length as basis_a");
        return 1;
    }

    double glint_q = static_cast<double>(glint_pct_raw);
    if (glint_q > 1.0) {
        glint_q *= 0.01;
    }
    glint_q = std::clamp(glint_q, 0.0, 1.0);

    MmapShmFrame target_frame;
    if (!target_frame.open_file(target_path, err)) {
        print_error_json(err);
        return 1;
    }
    const uint32_t width = target_frame.width;
    const uint32_t height = target_frame.height;
    const size_t n_px = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t frame_floats = n_px * 3;
    const size_t R = K + 1;
    const size_t mat_bytes = R * frame_floats * sizeof(float);

    if (!ctx.init(err)) {
        print_error_json(err);
        return 1;
    }

    if (!ensure_shared_buffer(ctx.dev, ctx.gram_buf_a, mat_bytes) ||
        !ensure_shared_buffer(ctx.dev, ctx.gram_buf_b, mat_bytes) ||
        !ensure_shared_buffer(ctx.dev, ctx.gram_tlo_a, frame_floats * sizeof(float)) ||
        !ensure_shared_buffer(ctx.dev, ctx.gram_tlo_b, frame_floats * sizeof(float)) ||
        (three_way &&
         (!ensure_shared_buffer(ctx.dev, ctx.gram_buf_c, mat_bytes) ||
          !ensure_shared_buffer(ctx.dev, ctx.gram_tlo_c, frame_floats * sizeof(float)))) ||
        !ensure_shared_buffer(ctx.dev, ctx.gram_dummy, 64)) {
        print_error_json("solve_gram: failed to allocate Metal shared buffers");
        return 1;
    }

    // Pack target RGB once into scratch_f32
    ctx.scratch_f32.resize(frame_floats);
    if (!pack_shm_to_rgb3_f32(target_frame, width, height, ctx.scratch_f32.data(), "target", err)) {
        print_error_json(err);
        return 1;
    }
    target_frame.close_mapping();

    auto load_pass = [&](const std::vector<std::string>& basis_paths,
                         const std::string& b0_path,
                         id<MTLBuffer> mat_buf,
                         id<MTLBuffer> tlo_buf,
                         __strong id<MTLBuffer>& b0_buf,
                         bool& has_b0,
                         const char* tag) -> bool {
        float* mat_ptr = static_cast<float*>([mat_buf contents]);
        for (size_t k = 0; k < K; ++k) {
            MmapShmFrame bf;
            if (!bf.open_file(basis_paths[k], err)) {
                return false;
            }
            if (!pack_shm_to_rgb3_f32(bf, width, height, mat_ptr + k * frame_floats, tag, err)) {
                return false;
            }
        }
        float* t_row = mat_ptr + K * frame_floats;
        float* tlo_ptr = static_cast<float*>([tlo_buf contents]);
        if (!b0_path.empty()) {
            has_b0 = true;
            MmapShmFrame b0f;
            if (!b0f.open_file(b0_path, err)) {
                return false;
            }
            if (!ensure_shared_buffer(ctx.dev, b0_buf, frame_floats * sizeof(float))) {
                err = "solve_gram: failed to allocate b0 Metal buffer";
                return false;
            }
            float* b0_ptr = static_cast<float*>([b0_buf contents]);
            if (!pack_shm_to_rgb3_f32(b0f, width, height, b0_ptr, "b0", err)) {
                return false;
            }
            f32_sub_df_row(ctx.scratch_f32.data(), b0_ptr, t_row, tlo_ptr, frame_floats);
        } else {
            has_b0 = false;
            std::memcpy(t_row, ctx.scratch_f32.data(), frame_floats * sizeof(float));
            std::memset(tlo_ptr, 0, frame_floats * sizeof(float));
        }
        return true;
    };

    bool has_b0_a = false, has_b0_b = false, has_b0_c = false;
    if (!load_pass(basis_a_paths, b0_a_path, ctx.gram_buf_a, ctx.gram_tlo_a, ctx.gram_b0_a, has_b0_a, "basis_a") ||
        !load_pass(basis_b_paths, b0_b_path, ctx.gram_buf_b, ctx.gram_tlo_b, ctx.gram_b0_b, has_b0_b, "basis_b") ||
        (three_way &&
         !load_pass(basis_c_paths, b0_c_path, ctx.gram_buf_c, ctx.gram_tlo_c, ctx.gram_b0_c, has_b0_c, "basis_c"))) {
        print_error_json(err);
        return 1;
    }

    const uint32_t num_blocks =
        static_cast<uint32_t>(std::min<size_t>(128, (n_px + 255) / 256));
    const size_t partials_bytes =
        static_cast<size_t>(num_blocks) * R * R * sizeof(simd_float2);

    if (!ensure_shared_buffer(ctx.dev, ctx.gram_partials_ab, partials_bytes)) {
        print_error_json("solve_gram: failed to allocate partials buffer");
        return 1;
    }

    double total_gpu_ms = 0.0;
    const uint32_t num_tiles = static_cast<uint32_t>((R + 3) / 4);

    if (!three_way) {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        if (!cb) {
            print_error_json("solve_gram: failed to create MTLCommandBuffer");
            return 1;
        }
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:ctx.pso_gram_reduce];
        [ce setBuffer:ctx.gram_buf_a offset:0 atIndex:0];
        [ce setBuffer:ctx.gram_buf_b offset:0 atIndex:1];
        [ce setBuffer:ctx.gram_dummy offset:0 atIndex:2];
        [ce setBuffer:ctx.gram_partials_ab offset:0 atIndex:3];
        GramReduceParamsHost rparams{
            static_cast<uint32_t>(n_px),
            static_cast<uint32_t>(R),
            num_blocks,
            0u,
        };
        [ce setBytes:&rparams length:sizeof(rparams) atIndex:4];
        [ce setBuffer:ctx.gram_tlo_a offset:0 atIndex:5];
        [ce setBuffer:ctx.gram_tlo_b offset:0 atIndex:6];
        [ce dispatchThreadgroups:MTLSizeMake(num_blocks, num_tiles, num_tiles)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding];

        const auto t_g0 = std::chrono::steady_clock::now();
        [cb commit];
        [cb waitUntilCompleted];
        const auto t_g1 = std::chrono::steady_clock::now();
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error != nil) {
            std::string gpu_err = cb.error
                                      ? std::string([[cb.error localizedDescription] UTF8String])
                                      : "command buffer did not complete";
            print_error_json("solve_gram GPU execution failed: " + gpu_err);
            return 1;
        }
        total_gpu_ms = command_buffer_gpu_ms(cb, elapsed_ms(t_g0, t_g1));
    } else {
        if (!ensure_shared_buffer(ctx.dev, ctx.gram_partials_bc, partials_bytes) ||
            !ensure_shared_buffer(ctx.dev, ctx.gram_partials_ca, partials_bytes) ||
            !ensure_shared_buffer(ctx.dev, ctx.gram_max_a, n_px * sizeof(simd_float2)) ||
            !ensure_shared_buffer(ctx.dev, ctx.gram_max_b, n_px * sizeof(simd_float2)) ||
            !ensure_shared_buffer(ctx.dev, ctx.gram_max_c, n_px * sizeof(simd_float2)) ||
            !ensure_shared_buffer(ctx.dev, ctx.gram_w_a, n_px * sizeof(simd_float2)) ||
            !ensure_shared_buffer(ctx.dev, ctx.gram_w_b, n_px * sizeof(simd_float2)) ||
            !ensure_shared_buffer(ctx.dev, ctx.gram_w_c, n_px * sizeof(simd_float2))) {
            print_error_json("solve_gram: failed to allocate 3-way glint buffers");
            return 1;
        }

        // Pass 1: Compute per-pixel max(R, G, B) of comb_a, comb_b, comb_c on GPU
        id<MTLCommandBuffer> cb1 = [ctx.queue commandBuffer];
        if (!cb1) {
            print_error_json("solve_gram: failed to create MTLCommandBuffer (glint max)");
            return 1;
        }
        id<MTLComputeCommandEncoder> ce1 = [cb1 computeCommandEncoder];
        [ce1 setComputePipelineState:ctx.pso_gram_max];
        auto dispatch_max = [&](id<MTLBuffer> basis_buf,
                                id<MTLBuffer> b0_buf,
                                bool has_b0,
                                id<MTLBuffer> max_out) {
            [ce1 setBuffer:basis_buf offset:0 atIndex:0];
            [ce1 setBuffer:(has_b0 ? b0_buf : ctx.gram_dummy) offset:0 atIndex:1];
            [ce1 setBuffer:max_out offset:0 atIndex:2];
            GramMaxParamsHost mparams{
                static_cast<uint32_t>(n_px),
                static_cast<uint32_t>(K),
                has_b0 ? 1u : 0u,
                0u,
            };
            [ce1 setBytes:&mparams length:sizeof(mparams) atIndex:3];
            [ce1 dispatchThreads:MTLSizeMake(n_px, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        dispatch_max(ctx.gram_buf_a, ctx.gram_b0_a, has_b0_a, ctx.gram_max_a);
        dispatch_max(ctx.gram_buf_b, ctx.gram_b0_b, has_b0_b, ctx.gram_max_b);
        dispatch_max(ctx.gram_buf_c, ctx.gram_b0_c, has_b0_c, ctx.gram_max_c);
        [ce1 endEncoding];

        const auto t_g10 = std::chrono::steady_clock::now();
        [cb1 commit];
        [cb1 waitUntilCompleted];
        const auto t_g11 = std::chrono::steady_clock::now();
        if (cb1.status != MTLCommandBufferStatusCompleted || cb1.error != nil) {
            std::string gpu_err = cb1.error
                                      ? std::string([[cb1.error localizedDescription] UTF8String])
                                      : "command buffer did not complete";
            print_error_json("solve_gram GPU glint-max failed: " + gpu_err);
            return 1;
        }
        total_gpu_ms += command_buffer_gpu_ms(cb1, elapsed_ms(t_g10, t_g11));

        // Exact percentile tau_a, tau_b, tau_c matching NumPy linear percentile
        const double tau_a = compute_glint_tau(
            static_cast<const simd_float2*>([ctx.gram_max_a contents]), n_px, glint_q);
        const double tau_b = compute_glint_tau(
            static_cast<const simd_float2*>([ctx.gram_max_b contents]), n_px, glint_q);
        const double tau_c = compute_glint_tau(
            static_cast<const simd_float2*>([ctx.gram_max_c contents]), n_px, glint_q);

        // Pass 2: Compute double-float smooth glint weights & all 3 cyclic Gram reductions
        id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
        if (!cb2) {
            print_error_json("solve_gram: failed to create MTLCommandBuffer (3-way reduce)");
            return 1;
        }
        id<MTLComputeCommandEncoder> ce2 = [cb2 computeCommandEncoder];

        [ce2 setComputePipelineState:ctx.pso_gram_weights];
        auto dispatch_weights = [&](id<MTLBuffer> max_buf, id<MTLBuffer> w_buf, double tau) {
            const double inv_tau = 1.0 / tau;
            const float inv_hi = static_cast<float>(inv_tau);
            const float inv_lo = static_cast<float>(inv_tau - static_cast<double>(inv_hi));
            [ce2 setBuffer:max_buf offset:0 atIndex:0];
            [ce2 setBuffer:w_buf offset:0 atIndex:1];
            GramWeightParamsHost wparams{
                static_cast<uint32_t>(n_px),
                inv_hi,
                inv_lo,
                0u,
            };
            [ce2 setBytes:&wparams length:sizeof(wparams) atIndex:2];
            [ce2 dispatchThreads:MTLSizeMake(n_px, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        dispatch_weights(ctx.gram_max_a, ctx.gram_w_a, tau_a);
        dispatch_weights(ctx.gram_max_b, ctx.gram_w_b, tau_b);
        dispatch_weights(ctx.gram_max_c, ctx.gram_w_c, tau_c);

        [ce2 setComputePipelineState:ctx.pso_gram_reduce];
        GramReduceParamsHost rparams{
            static_cast<uint32_t>(n_px),
            static_cast<uint32_t>(R),
            num_blocks,
            1u,
        };
        auto dispatch_pair = [&](id<MTLBuffer> ma,
                                 id<MTLBuffer> mb,
                                 id<MTLBuffer> tlo_a,
                                 id<MTLBuffer> tlo_b,
                                 id<MTLBuffer> wk,
                                 id<MTLBuffer> partials_buf) {
            [ce2 setBuffer:ma offset:0 atIndex:0];
            [ce2 setBuffer:mb offset:0 atIndex:1];
            [ce2 setBuffer:wk offset:0 atIndex:2];
            [ce2 setBuffer:partials_buf offset:0 atIndex:3];
            [ce2 setBytes:&rparams length:sizeof(rparams) atIndex:4];
            [ce2 setBuffer:tlo_a offset:0 atIndex:5];
            [ce2 setBuffer:tlo_b offset:0 atIndex:6];
            [ce2 dispatchThreadgroups:MTLSizeMake(num_blocks, num_tiles, num_tiles)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        dispatch_pair(ctx.gram_buf_a, ctx.gram_buf_b, ctx.gram_tlo_a, ctx.gram_tlo_b, ctx.gram_w_c, ctx.gram_partials_ab);
        dispatch_pair(ctx.gram_buf_b, ctx.gram_buf_c, ctx.gram_tlo_b, ctx.gram_tlo_c, ctx.gram_w_a, ctx.gram_partials_bc);
        dispatch_pair(ctx.gram_buf_c, ctx.gram_buf_a, ctx.gram_tlo_c, ctx.gram_tlo_a, ctx.gram_w_b, ctx.gram_partials_ca);
        [ce2 endEncoding];

        const auto t_g20 = std::chrono::steady_clock::now();
        [cb2 commit];
        [cb2 waitUntilCompleted];
        const auto t_g21 = std::chrono::steady_clock::now();
        if (cb2.status != MTLCommandBufferStatusCompleted || cb2.error != nil) {
            std::string gpu_err = cb2.error
                                      ? std::string([[cb2.error localizedDescription] UTF8String])
                                      : "command buffer did not complete";
            print_error_json("solve_gram GPU 3-way reduce failed: " + gpu_err);
            return 1;
        }
        total_gpu_ms += command_buffer_gpu_ms(cb2, elapsed_ms(t_g20, t_g21));
    }

    // Exact float64 CPU block summation
    auto reduce_partials_f64 = [&](id<MTLBuffer> partials_buf) -> std::vector<double> {
        std::vector<double> P(R * R, 0.0);
        const simd_float2* ptr = static_cast<const simd_float2*>([partials_buf contents]);
        for (uint32_t b = 0; b < num_blocks; ++b) {
            const simd_float2* blk = ptr + static_cast<size_t>(b) * R * R;
            for (size_t idx = 0; idx < R * R; ++idx) {
                P[idx] += static_cast<double>(blk[idx].x) + static_cast<double>(blk[idx].y);
            }
        }
        return P;
    };

    std::vector<double> G(K * K, 0.0);
    std::vector<double> rhs(K, 0.0);
    double target_energy = 0.0;

    auto accum_pair = [&](const std::vector<double>& P, double scale) {
        for (size_t r = 0; r < K; ++r) {
            for (size_t c = 0; c < K; ++c) {
                G[r * K + c] += scale * 0.5 * (P[r * R + c] + P[c * R + r]);
            }
            rhs[r] += scale * 0.5 * (P[r * R + K] + P[K * R + r]);
        }
        target_energy += scale * P[K * R + K];
    };

    if (!three_way) {
        accum_pair(reduce_partials_f64(ctx.gram_partials_ab), 1.0);
    } else {
        const double inv3 = 1.0 / 3.0;
        accum_pair(reduce_partials_f64(ctx.gram_partials_ab), inv3);
        accum_pair(reduce_partials_f64(ctx.gram_partials_bc), inv3);
        accum_pair(reduce_partials_f64(ctx.gram_partials_ca), inv3);
    }

    const double total_ms = elapsed_ms(t_total_start, std::chrono::steady_clock::now());

    // Emit valid high-precision JSON
    std::string out = "{\"ok\": true, \"mode\": \"solve_gram\", \"three_way\": ";
    out += three_way ? "true" : "false";
    out += ", \"G\": [";
    char num_buf[256];
    for (size_t r = 0; r < K; ++r) {
        if (r > 0) out += ", ";
        out += "[";
        for (size_t c = 0; c < K; ++c) {
            if (c > 0) out += ", ";
            std::snprintf(num_buf, sizeof(num_buf), "%.15g", G[r * K + c]);
            out += num_buf;
        }
        out += "]";
    }
    out += "], \"rhs\": [";
    for (size_t r = 0; r < K; ++r) {
        if (r > 0) out += ", ";
        std::snprintf(num_buf, sizeof(num_buf), "%.15g", rhs[r]);
        out += num_buf;
    }
    std::snprintf(
        num_buf,
        sizeof(num_buf),
        "], \"target_energy\": %.15g, \"c0\": %.15g, \"gpu_ms\": %.3f, \"total_ms\": %.3f}\n",
        target_energy,
        0.5 * target_energy,
        total_gpu_ms,
        total_ms);
    out += num_buf;
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fflush(stdout);
    return 0;
}

static int cmd_solve_gram(int argc, const char* argv[]) {
    std::string manifest_path;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--manifest") {
            if (i + 1 >= argc) {
                print_error_json("Missing value for --manifest");
                return 1;
            }
            manifest_path = argv[++i];
        } else {
            print_error_json("Unknown argument for solve_gram: " + arg);
            return 1;
        }
    }
    if (manifest_path.empty()) {
        print_error_json("Usage: albedo-metalfx solve_gram --manifest <manifest.json>");
        return 1;
    }

    NSError* ns_err = nil;
    NSString* ns_path = [NSString stringWithUTF8String:manifest_path.c_str()];
    NSData* json_data = [NSData dataWithContentsOfFile:ns_path options:0 error:&ns_err];
    if (!json_data) {
        std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                 : "failed to read manifest";
        print_error_json("Failed to read solve_gram manifest '" + manifest_path + "': " + msg);
        return 1;
    }
    id root_obj = [NSJSONSerialization JSONObjectWithData:json_data options:0 error:&ns_err];
    if (!root_obj || ![root_obj isKindOfClass:[NSDictionary class]]) {
        std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                 : "manifest root must be a JSON object";
        print_error_json("Invalid solve_gram manifest JSON: " + msg);
        return 1;
    }

    MetalFXContext ctx;
    return run_solve_gram_dict(ctx, (NSDictionary*)root_obj);
}

// -----------------------------------------------------------------------------
// Subcommand: serve (persistent NDJSON worker keeping MetalFX pipelines warm)
// -----------------------------------------------------------------------------

static int cmd_serve() {
    MetalFXContext ctx;
    std::string init_err;
    if (!ctx.init(init_err)) {
        print_error_json(init_err);
        return 1;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        @autoreleasepool {
            NSError* ns_err = nil;
            NSData* data = [NSData dataWithBytes:line.data() length:line.size()];
            id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&ns_err];
            if (!obj || ![obj isKindOfClass:[NSDictionary class]]) {
                std::string msg = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                         : "request must be a JSON object";
                print_error_json("Invalid JSON request: " + msg);
                continue;
            }
            NSDictionary* req = (NSDictionary*)obj;
            std::string cmd;
            std::string err;
            if (!extract_required_string(req, @"cmd", cmd, err)) {
                print_error_json(err);
                continue;
            }

            if (cmd == "quit") {
                std::printf("{\"ok\": true, \"quit\": true}\n");
                std::fflush(stdout);
                return 0;
            } else if (cmd == "info") {
                run_info(ctx);
            } else if (cmd == "spatial") {
                std::string in_path, out_path, png_out_path, lut_path;
                std::string color_mode_str = "hdr";
                bool flip_y = false;
                bool agx = true;
                bool png_flip_y = false;
                if (!extract_required_string(req, @"in", in_path, err) ||
                    !extract_optional_string(req, @"out", "", out_path, err) ||
                    !extract_optional_string(req, @"png_out", "", png_out_path, err) ||
                    !extract_optional_string(req, @"lut_path", "", lut_path, err) ||
                    !extract_optional_bool(req, @"flip_y", false, flip_y, err) ||
                    !extract_optional_bool(req, @"agx", true, agx, err) ||
                    !extract_optional_bool(req, @"png_flip_y", false, png_flip_y, err) ||
                    !extract_optional_string(req, @"color_mode", "hdr", color_mode_str, err)) {
                    print_error_json(err);
                    continue;
                }
                if (out_path.empty() && png_out_path.empty()) {
                    print_error_json("Spatial request requires at least one of 'out' or 'png_out'");
                    continue;
                }
                id ow_obj = req[@"out_width"];
                id oh_obj = req[@"out_height"];
                if (![ow_obj isKindOfClass:[NSNumber class]] ||
                    ![oh_obj isKindOfClass:[NSNumber class]]) {
                    print_error_json("Spatial request requires numeric 'out_width' and 'out_height'");
                    continue;
                }
                const long long ow_ll = [(NSNumber*)ow_obj longLongValue];
                const long long oh_ll = [(NSNumber*)oh_obj longLongValue];
                if (ow_ll <= 0 || ow_ll > kMaxShmDimension ||
                    oh_ll <= 0 || oh_ll > kMaxShmDimension) {
                    print_error_json("Spatial 'out_width'/'out_height' out of valid range");
                    continue;
                }
                run_spatial(
                    ctx,
                    in_path,
                    out_path,
                    png_out_path,
                    static_cast<uint32_t>(ow_ll),
                    static_cast<uint32_t>(oh_ll),
                    color_mode_str,
                    flip_y,
                    agx,
                    png_flip_y,
                    lut_path);
            } else if (cmd == "denoised") {
                std::string manifest_path, out_path, png_out_path, session_id, lut_path;
                bool agx = true;
                bool png_flip_y = false;
                if (!extract_required_string(req, @"manifest", manifest_path, err) ||
                    !extract_optional_string(req, @"out", "", out_path, err) ||
                    !extract_optional_string(req, @"png_out", "", png_out_path, err) ||
                    !extract_optional_string(req, @"session_id", "", session_id, err) ||
                    !extract_optional_string(req, @"lut_path", "", lut_path, err) ||
                    !extract_optional_bool(req, @"agx", true, agx, err) ||
                    !extract_optional_bool(req, @"png_flip_y", false, png_flip_y, err)) {
                    print_error_json(err);
                    continue;
                }
                if (out_path.empty() && png_out_path.empty()) {
                    print_error_json("Denoised request requires at least one of 'out' or 'png_out'");
                    continue;
                }
                run_denoised(
                    ctx,
                    manifest_path,
                    out_path,
                    png_out_path,
                    session_id,
                    agx,
                    png_flip_y,
                    lut_path);
            } else if (cmd == "solve_gram" || cmd == "solve-gram") {
                run_solve_gram_dict(ctx, req);
            } else {
                print_error_json("Unknown serve cmd '" + cmd + "'");
            }
        }
    }
    return 0;
}

}  // namespace albedo_metalfx

int main(int argc, const char* argv[]) {
    @autoreleasepool {
        if (argc < 2) {
            albedo_metalfx::print_error_json(
                "Usage: albedo-metalfx <info|spatial|denoised|solve_gram|serve> [options]");
            return 1;
        }

        const std::string cmd = argv[1];
        if (cmd == "info") {
            return albedo_metalfx::cmd_info();
        }
        if (cmd == "spatial") {
            return albedo_metalfx::cmd_spatial(argc, argv);
        }
        if (cmd == "denoised") {
            return albedo_metalfx::cmd_denoised(argc, argv);
        }
        if (cmd == "solve_gram" || cmd == "solve-gram") {
            return albedo_metalfx::cmd_solve_gram(argc, argv);
        }
        if (cmd == "serve") {
            return albedo_metalfx::cmd_serve();
        }

        albedo_metalfx::print_error_json(
            "Unknown subcommand '" + cmd +
            "' (expected info, spatial, denoised, solve_gram, or serve)");
        return 1;
    }
}
