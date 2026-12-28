#include <metal_stdlib>
using namespace metal;

struct FaceRetouchParams {
    float smoothOpacity;         // 0.0 (Off), ~0.28 (Subtle), ~0.52 (Smooth)
    float poreRetentionFloor;    // Minimum fraction of real high-frequency pores always kept (~0.58)
    float underEyeLift;          // Luminance-only under-eye shadow lift (~0.10 - 0.15)
    float eyeBrowClarity;        // Local clarity sharpening strictly on eyes & brows (~0.11 - 0.14)
    float edgeSigma;             // Surface blur edge threshold
    int blurRadius;              // High-pass separation blur radius (clamped 2..14)
    uint tileOriginX;            // Full-image X origin of this padded tile
    uint tileOriginY;            // Full-image Y origin of this padded tile
    uint fullWidth;              // Full image width for exact mask UV mapping
    uint fullHeight;             // Full image height for exact mask UV mapping
    uint tileValidWidth;         // Active width written inside padded tile buffer
    uint tileValidHeight;        // Active height written inside padded tile buffer
};

inline uint2 clampRetouchCoord(int2 p, uint w, uint h) {
    return uint2(clamp(p.x, 0, int(w) - 1), clamp(p.y, 0, int(h) - 1));
}

inline float safeRetouchFinite(float v, float fallback = 0.0f) {
    return isfinite(v) ? v : fallback;
}

kernel void retouch_surface_blur_h(
    texture2d<half, access::read> srcRGB [[texture(0)]],
    texture2d<half, access::write> tmpRGB [[texture(1)]],
    constant FaceRetouchParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = min(params.tileValidWidth, tmpRGB.get_width());
    const uint h = min(params.tileValidHeight, tmpRGB.get_height());
    if (gid.x >= w || gid.y >= h) { return; }

    int radius = clamp(params.blurRadius, 2, 14);
    float sigmaR = max(params.edgeSigma, 0.01f);
    float sigmaS = max(float(radius) * 0.55f, 1.0f);

    float3 center = float3(srcRGB.read(gid).rgb);
    float3 accum = float3(0.0f);
    float wSum = 0.0f;
    int2 p = int2(gid);

    for (int dx = -radius; dx <= radius; ++dx) {
        float3 sample = float3(srcRGB.read(clampRetouchCoord(p + int2(dx, 0), w, h)).rgb);
        float dColor = length(sample - center) / sigmaR;
        float dSpace = float(dx) / sigmaS;
        float weight = exp(-0.5f * (dColor * dColor + dSpace * dSpace));
        accum += sample * weight;
        wSum += weight;
    }

    float3 out = accum / max(wSum, 1e-6f);
    tmpRGB.write(half4(half(safeRetouchFinite(out.r)), half(safeRetouchFinite(out.g)), half(safeRetouchFinite(out.b)), half(1.0h)), gid);
}

kernel void retouch_surface_blur_v(
    texture2d<half, access::read> tmpRGB [[texture(0)]],
    texture2d<half, access::write> lowFreqOut [[texture(1)]],
    constant FaceRetouchParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = min(params.tileValidWidth, lowFreqOut.get_width());
    const uint h = min(params.tileValidHeight, lowFreqOut.get_height());
    if (gid.x >= w || gid.y >= h) { return; }

    int radius = clamp(params.blurRadius, 2, 14);
    float sigmaR = max(params.edgeSigma, 0.01f);
    float sigmaS = max(float(radius) * 0.55f, 1.0f);

    float3 center = float3(tmpRGB.read(gid).rgb);
    float3 accum = float3(0.0f);
    float wSum = 0.0f;
    int2 p = int2(gid);

    for (int dy = -radius; dy <= radius; ++dy) {
        float3 sample = float3(tmpRGB.read(clampRetouchCoord(p + int2(0, dy), w, h)).rgb);
        float dColor = length(sample - center) / sigmaR;
        float dSpace = float(dy) / sigmaS;
        float weight = exp(-0.5f * (dColor * dColor + dSpace * dSpace));
        accum += sample * weight;
        wSum += weight;
    }

    float3 out = accum / max(wSum, 1e-6f);
    lowFreqOut.write(half4(half(safeRetouchFinite(out.r)), half(safeRetouchFinite(out.g)), half(safeRetouchFinite(out.b)), half(1.0h)), gid);
}

// Per-tile High-Pass Frequency Separation Composite (zero full-res intermediate lowFreq texture!)
kernel void retouch_highpass_composite(
    texture2d<half, access::read> origTileRGB [[texture(0)]],
    texture2d<half, access::read> lowFreqTileRGB [[texture(1)]],
    texture2d<half, access::read> maskPack [[texture(2)]],
    texture2d<half, access::write> outTileRGB [[texture(3)]],
    constant FaceRetouchParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint tw = min(params.tileValidWidth, outTileRGB.get_width());
    const uint th = min(params.tileValidHeight, outTileRGB.get_height());
    if (gid.x >= tw || gid.y >= th) { return; }

    float3 orig = float3(origTileRGB.read(gid).rgb);
    float3 lowFreq = float3(lowFreqTileRGB.read(gid).rgb);

    // Map tile-local coordinate cleanly into full-image normalized UV for maskPack lookup
    uint2 fullPos = uint2(params.tileOriginX + gid.x, params.tileOriginY + gid.y);
    float2 uv = (float2(fullPos) + 0.5f) / float2(max(params.fullWidth, 1u), max(params.fullHeight, 1u));
    uint2 maskCoord = clampRetouchCoord(
        int2(uv * float2(maskPack.get_width(), maskPack.get_height())),
        maskPack.get_width(),
        maskPack.get_height()
    );
    float3 masks = float3(maskPack.read(maskCoord).rgb);
    float skinMask = clamp(masks.r, 0.0f, 1.0f);
    float underEyeMask = clamp(masks.g, 0.0f, 1.0f);
    float clarityMask = clamp(masks.b, 0.0f, 1.0f);

    // 1. Frequency separation: preserve real micro-pores via poreRetentionFloor
    float3 highFreq = orig - lowFreq;
    float hfMag = length(highFreq);
    float poreWeight = mix(1.0f, params.poreRetentionFloor, smoothstep(0.012f, 0.085f, hfMag));
    float3 preservedHighFreq = highFreq * poreWeight;

    float3 smoothedSkin = clamp(lowFreq + preservedHighFreq, float3(0.0f), float3(1.0f));
    float effectiveBlend = clamp(params.smoothOpacity * skinMask, 0.0f, 0.78f);
    float3 result = mix(orig, smoothedSkin, effectiveBlend);

    // 2. Luminance-only under-eye shadow lift (zero hue/melanin shift across all skin tones)
    if (underEyeMask > 0.005f && params.underEyeLift > 0.001f) {
        float lum = max(dot(result, float3(0.2126f, 0.7152f, 0.0722f)), 1e-5f);
        float shadowFactor = (1.0f - smoothstep(0.18f, 0.65f, lum));
        float liftGain = 1.0f + params.underEyeLift * underEyeMask * (0.45f + 0.55f * shadowFactor);
        result = clamp(result * liftGain, float3(0.0f), float3(1.0f));
    }

    // 3. Eye/iris & eyebrow micro-clarity sharpening
    if (clarityMask > 0.005f && params.eyeBrowClarity > 0.001f) {
        int2 p = int2(gid);
        float3 nAvg = 0.25f * (
            float3(origTileRGB.read(clampRetouchCoord(p + int2(-1,  0), tw, th)).rgb) +
            float3(origTileRGB.read(clampRetouchCoord(p + int2( 1,  0), tw, th)).rgb) +
            float3(origTileRGB.read(clampRetouchCoord(p + int2( 0, -1), tw, th)).rgb) +
            float3(origTileRGB.read(clampRetouchCoord(p + int2( 0,  1), tw, th)).rgb)
        );
        float3 microDetail = orig - nAvg;
        result = clamp(result + microDetail * (params.eyeBrowClarity * clarityMask * 2.2f), float3(0.0f), float3(1.0f));
    }

    outTileRGB.write(half4(half(safeRetouchFinite(result.r)), half(safeRetouchFinite(result.g)), half(safeRetouchFinite(result.b)), half(1.0h)), gid);
}
