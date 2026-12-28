#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Shared Parameter Structs (Explicitly 16-byte aligned to match Swift layout)
// ============================================================================

struct PhotonNormalizeParams {
    uint cfaPattern;       // 0=RGGB, 1=GRBG, 2=GBRG, 3=BGGR
    float whiteLevel;
    float exposureScale;
    float hotPixelThreshold;
    float4 blackLevel;     // (R, Gr, Gb, B)
};

struct PhotonAlignParams {
    uint tileSize;         // Tile dimension at this pyramid level
    uint searchRadius;     // Search window radius in pixels
    uint levelIndex;       // Current pyramid level (0 = finest)
    uint hasCoarseFlow;    // 1 if reading from coarse flow texture
};

struct PhotonMergeParams {
    uint tileSize;
    float ghostThreshold;
    float noiseFloor;
    float frameReliability; // Gyro-derived reliability (0.0 - 1.0)
    float exposureScale;    // Relative exposure gain vs reference frame (2^(refEV - altEV))
    float _pad0;
    float _pad1;
    float _pad2;
};

struct PhotonWarpParams {
    uint tileSize;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct PhotonDemosaicParams {
    uint cfaPattern;
    float wbR;
    float wbG;
    float wbB;
    float4 ccmRow0;
    float4 ccmRow1;
    float4 ccmRow2;
};

struct PhotonDenoiseParams {
    float lumaStrength;
    float chromaStrength;
    float noiseFloor;
    float _pad;
};

struct PhotonToneMapParams {
    float highlightRecovery;
    float shadowLift;
    float localContrast;
    float highlightRolloff;
    float detailSharpening;
    float saturation;
    float hasUnderexposed;
    float _pad;
};

// ============================================================================
// Pure MSL Inline Helpers (Zero C++ Lambdas)
// ============================================================================

inline uint2 clampCoord(int2 p, uint w, uint h) {
    return uint2(clamp(p.x, 0, int(w) - 1), clamp(p.y, 0, int(h) - 1));
}

inline uint bayerChannel(uint2 pos, uint cfaPattern) {
    uint px = pos.x & 1u;
    uint py = pos.y & 1u;
    uint idx = (py << 1u) | px; // 0:(0,0), 1:(1,0), 2:(0,1), 3:(1,1)
    if (cfaPattern == 0u) {        // RGGB
        return idx;
    } else if (cfaPattern == 1u) { // GRBG
        constexpr uint map[4] = {1u, 0u, 3u, 2u};
        return map[idx];
    } else if (cfaPattern == 2u) { // GBRG
        constexpr uint map[4] = {1u, 3u, 0u, 2u};
        return map[idx];
    } else {                       // BGGR
        constexpr uint map[4] = {3u, 1u, 2u, 0u};
        return map[idx];
    }
}

inline float safeFinite(float v, float fallback = 0.0f) {
    return isfinite(v) ? v : fallback;
}

inline float evalTileSAD(
    texture2d<float, access::read> refLuma,
    texture2d<float, access::read> altLuma,
    int2 tileOrigin,
    int tileSize,
    int step,
    int2 shift,
    uint w,
    uint h
) {
    float sad = 0.0f;
    float samples = 0.0f;
    for (int ty = 0; ty < tileSize; ty += step) {
        for (int tx = 0; tx < tileSize; tx += step) {
            int2 refP = tileOrigin + int2(tx, ty);
            if (refP.x >= int(w) || refP.y >= int(h)) { continue; }
            float rVal = refLuma.read(uint2(refP)).r;
            float aVal = altLuma.read(clampCoord(refP + shift, w, h)).r;
            // Clamp both at 1.0 during SAD so clipped reference highlights match bright skies reliably
            sad += fabs(min(rVal, 1.0f) - min(aVal, 1.0f));
            samples += 1.0f;
        }
    }
    return sad / max(samples, 1.0f);
}

inline float sampleBayerClamped(
    texture2d<float, access::read> bayerIn,
    int2 p,
    int dx,
    int dy,
    uint w,
    uint h
) {
    return bayerIn.read(clampCoord(p + int2(dx, dy), w, h)).r;
}

inline float3 rgbToYCbCr(float3 rgb) {
    float y  =  0.2126f * rgb.r + 0.7152f * rgb.g + 0.0722f * rgb.b;
    float cb = (rgb.b - y) * 0.5389f;
    float cr = (rgb.r - y) * 0.6350f;
    return float3(y, cb, cr);
}

inline float3 yCbCrToRGB(float3 ycc) {
    float r = ycc.x + 1.5748f * ycc.z;
    float g = ycc.x - 0.1873f * ycc.y - 0.4681f * ycc.z;
    float b = ycc.x + 1.8556f * ycc.y;
    return max(float3(r, g, b), float3(0.0f));
}

inline float3 linearToDisplayGamma(float3 c) {
    c = clamp(c, float3(0.0f), float3(1.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(1e-6f)), float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, c <= float3(0.0031308f));
}

// ============================================================================
// KERNEL 0: Zero-Staging GPU Accumulator Seed (replaces 96MB CPU loop!)
// ============================================================================
kernel void photon_seed_accumulators(
    texture2d<float, access::read> refLinear [[texture(0)]],
    texture2d<float, access::write> accumSumOut [[texture(1)]],
    texture2d<float, access::write> accumWeightOut [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = accumSumOut.get_width();
    const uint h = accumSumOut.get_height();
    if (gid.x >= w || gid.y >= h) { return; }

    float v = safeFinite(refLinear.read(gid).r, 0.0f);
    accumSumOut.write(float4(v, 0.0f, 0.0f, 1.0f), gid);
    accumWeightOut.write(float4(1.0f, 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// KERNEL 1: Bayer RAW Normalization + Black-Level Subtraction + Hot-Pixel Fix
// ============================================================================
kernel void photon_bayer_normalize(
    texture2d<uint, access::read> rawIn [[texture(0)]],
    texture2d<float, access::write> linearOut [[texture(1)]],
    constant PhotonNormalizeParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = linearOut.get_width();
    const uint h = linearOut.get_height();
    if (gid.x >= w || gid.y >= h) { return; }

    uint ch = bayerChannel(gid, params.cfaPattern);
    float bl = params.blackLevel[ch];
    float denom = max(params.whiteLevel - bl, 1.0f);

    float center = max(float(rawIn.read(gid).r) - bl, 0.0f) / denom;

    // 4-neighbor same-CFA hot-pixel suppression (step = 2 pixels stays on exact same CFA channel)
    int2 p = int2(gid);
    float n0 = max(float(rawIn.read(clampCoord(p + int2(-2,  0), w, h)).r) - bl, 0.0f) / denom;
    float n1 = max(float(rawIn.read(clampCoord(p + int2( 2,  0), w, h)).r) - bl, 0.0f) / denom;
    float n2 = max(float(rawIn.read(clampCoord(p + int2( 0, -2), w, h)).r) - bl, 0.0f) / denom;
    float n3 = max(float(rawIn.read(clampCoord(p + int2( 0,  2), w, h)).r) - bl, 0.0f) / denom;

    float neighborMax = max(max(n0, n1), max(n2, n3));
    float neighborAvg = 0.25f * (n0 + n1 + n2 + n3);

    if (center > neighborMax + params.hotPixelThreshold) {
        center = neighborAvg;
    }

    float scaled = safeFinite(center * params.exposureScale, 0.0f);
    linearOut.write(float4(scaled, 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// KERNEL 2: Bayer 2x2 Luma Proxy for Coarse-to-Fine Alignment Pyramid
// ============================================================================
kernel void photon_bayer_to_luma_proxy(
    texture2d<float, access::read> bayerLinear [[texture(0)]],
    texture2d<float, access::write> lumaOut [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint outW = lumaOut.get_width();
    const uint outH = lumaOut.get_height();
    if (gid.x >= outW || gid.y >= outH) { return; }

    const uint inW = bayerLinear.get_width();
    const uint inH = bayerLinear.get_height();
    int2 base = int2(gid * 2u);

    float p00 = bayerLinear.read(clampCoord(base + int2(0, 0), inW, inH)).r;
    float p10 = bayerLinear.read(clampCoord(base + int2(1, 0), inW, inH)).r;
    float p01 = bayerLinear.read(clampCoord(base + int2(0, 1), inW, inH)).r;
    float p11 = bayerLinear.read(clampCoord(base + int2(1, 1), inW, inH)).r;

    float avg = 0.25f * (p00 + p10 + p01 + p11);
    lumaOut.write(float4(safeFinite(avg), 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// KERNEL 3: Pyramid 2x Downsample
// ============================================================================
kernel void photon_downsample_2x(
    texture2d<float, access::read> src [[texture(0)]],
    texture2d<float, access::write> dst [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint outW = dst.get_width();
    const uint outH = dst.get_height();
    if (gid.x >= outW || gid.y >= outH) { return; }

    const uint inW = src.get_width();
    const uint inH = src.get_height();
    int2 base = int2(gid * 2u);

    float s00 = src.read(clampCoord(base + int2(0, 0), inW, inH)).r;
    float s10 = src.read(clampCoord(base + int2(1, 0), inW, inH)).r;
    float s01 = src.read(clampCoord(base + int2(0, 1), inW, inH)).r;
    float s11 = src.read(clampCoord(base + int2(1, 1), inW, inH)).r;

    dst.write(float4(0.25f * (s00 + s10 + s01 + s11), 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// KERNEL 4: Coarse-to-Fine Tile Alignment with Subpixel Parabolic Refinement
// ============================================================================
kernel void photon_tile_align_search(
    texture2d<float, access::read> refLuma [[texture(0)]],
    texture2d<float, access::read> altLuma [[texture(1)]],
    texture2d<float, access::read> coarseFlow [[texture(2)]],
    texture2d<float, access::write> outFlow [[texture(3)]],
    constant PhotonAlignParams& params [[buffer(0)]],
    uint2 tileId [[thread_position_in_grid]]
) {
    const uint gridW = outFlow.get_width();
    const uint gridH = outFlow.get_height();
    if (tileId.x >= gridW || tileId.y >= gridH) { return; }

    const uint w = refLuma.get_width();
    const uint h = refLuma.get_height();
    const int tileSize = max(int(params.tileSize), 4);
    const int radius = clamp(int(params.searchRadius), 1, 8);

    int2 initOffset = int2(0, 0);
    if (params.hasCoarseFlow != 0u) {
        uint2 coarseCoord = clampCoord(int2(tileId / 2u), coarseFlow.get_width(), coarseFlow.get_height());
        float2 cFlow = coarseFlow.read(coarseCoord).xy;
        initOffset = int2(round(cFlow * 2.0f));
    }

    int2 tileOrigin = int2(tileId) * tileSize;
    int step = max(tileSize / 8, 1);

    float bestCost = 1e20f;
    int2 bestShift = initOffset;

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            int2 cand = initOffset + int2(dx, dy);
            float meanCost = evalTileSAD(refLuma, altLuma, tileOrigin, tileSize, step, cand, w, h);
            if (meanCost < bestCost) {
                bestCost = meanCost;
                bestShift = cand;
            }
        }
    }

    float cL = evalTileSAD(refLuma, altLuma, tileOrigin, tileSize, step, bestShift + int2(-1,  0), w, h);
    float cR = evalTileSAD(refLuma, altLuma, tileOrigin, tileSize, step, bestShift + int2( 1,  0), w, h);
    float cU = evalTileSAD(refLuma, altLuma, tileOrigin, tileSize, step, bestShift + int2( 0, -1), w, h);
    float cD = evalTileSAD(refLuma, altLuma, tileOrigin, tileSize, step, bestShift + int2( 0,  1), w, h);

    float denomX = max(cL + cR - 2.0f * bestCost, 1e-6f);
    float denomY = max(cU + cD - 2.0f * bestCost, 1e-6f);
    float subX = clamp(0.5f * (cL - cR) / denomX, -0.5f, 0.5f);
    float subY = clamp(0.5f * (cU - cD) / denomY, -0.5f, 0.5f);

    float2 finalFlow = float2(bestShift) + float2(safeFinite(subX), safeFinite(subY));
    float confidence = clamp(1.0f - bestCost * 8.0f, 0.0f, 1.0f);
    outFlow.write(float4(finalFlow.x, finalFlow.y, safeFinite(bestCost), confidence), tileId);
}

// ============================================================================
// KERNEL 5: Ghost-Safe Robust Bayer-Domain Accumulate / Merge
// Fixed: clipGuard inspects UNSCALED sensor value (altVal / exposureScale) so
// clipped highlights in +EV brackets NEVER corrupt reference midtones!
// ============================================================================
kernel void photon_robust_raw_merge(
    texture2d<float, access::read> refBayer [[texture(0)]],
    texture2d<float, access::read> altBayer [[texture(1)]],
    texture2d<float, access::read> flowTex [[texture(2)]],
    texture2d<float, access::read> accumSumIn [[texture(3)]],
    texture2d<float, access::read> accumWeightIn [[texture(4)]],
    texture2d<float, access::write> accumSumOut [[texture(5)]],
    texture2d<float, access::write> accumWeightOut [[texture(6)]],
    constant PhotonMergeParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = accumSumOut.get_width();
    const uint h = accumSumOut.get_height();
    if (gid.x >= w || gid.y >= h) { return; }

    float prevSum = accumSumIn.read(gid).r;
    float prevW = accumWeightIn.read(gid).r;
    float refVal = refBayer.read(gid).r;

    uint2 proxyCoord = gid / 2u;
    uint2 tileCoord = clampCoord(
        int2(proxyCoord / max(params.tileSize, 1u)),
        flowTex.get_width(),
        flowTex.get_height()
    );
    float4 flowInfo = flowTex.read(tileCoord);

    // Snap shift to Bayer 2x2 pair units to guarantee exact CFA parity preservation
    int2 bayerShift = int2(round(flowInfo.xy)) * 2;
    int2 altPos = int2(gid) + bayerShift;

    if (altPos.x < 0 || altPos.y < 0 || altPos.x >= int(w) || altPos.y >= int(h)) {
        accumSumOut.write(float4(prevSum, 0.0f, 0.0f, 1.0f), gid);
        accumWeightOut.write(float4(prevW, 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    float altVal = altBayer.read(uint2(altPos)).r;
    // Recover raw unscaled sensor saturation level of alternate frame
    float altRawSensor = altVal / max(params.exposureScale, 1e-4f);
    // Reject pixels where the alternate sensor was clipped (>0.96) while reference wasn't
    float clipGuard = (altRawSensor > 0.96f && refVal < 0.94f) ? 0.0f : 1.0f;

    float diff = fabs(altVal - refVal);
    float sigma = max(params.ghostThreshold * (0.25f + sqrt(max(refVal, 0.0f))), params.noiseFloor);
    float normalizedDiff = diff / max(sigma, 1e-5f);
    float robustWeight = exp(-0.5f * normalizedDiff * normalizedDiff);

    // Extra boost for brighter (+EV) frames in deep shadows where they have higher SNR
    float shadowSNRBoost = (params.exposureScale < 0.85f && refVal < 0.15f && altRawSensor < 0.90f) ? 1.35f : 1.0f;
    float wFinal = clamp(robustWeight * flowInfo.w * params.frameReliability * clipGuard * shadowSNRBoost, 0.0f, 1.35f);

    accumSumOut.write(float4(safeFinite(prevSum + altVal * wFinal, prevSum), 0.0f, 0.0f, 1.0f), gid);
    accumWeightOut.write(float4(safeFinite(prevW + wFinal, prevW), 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// KERNEL 5B: Parity-Safe Bayer Warp for Underexposed Highlight Recovery Branch
// Ensures recovered bright skies align pixel-perfectly with zero double edges!
// ============================================================================
kernel void photon_warp_bayer_parity(
    texture2d<float, access::read> refBayer [[texture(0)]],
    texture2d<float, access::read> underBayer [[texture(1)]],
    texture2d<float, access::read> flowTex [[texture(2)]],
    texture2d<float, access::write> alignedUnderOut [[texture(3)]],
    constant PhotonWarpParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = alignedUnderOut.get_width();
    const uint h = alignedUnderOut.get_height();
    if (gid.x >= w || gid.y >= h) { return; }

    float refVal = refBayer.read(gid).r;
    uint2 proxyCoord = gid / 2u;
    uint2 tileCoord = clampCoord(
        int2(proxyCoord / max(params.tileSize, 1u)),
        flowTex.get_width(),
        flowTex.get_height()
    );
    float4 flowInfo = flowTex.read(tileCoord);
    int2 bayerShift = int2(round(flowInfo.xy)) * 2;
    int2 srcPos = int2(gid) + bayerShift;

    float outVal = refVal;
    if (srcPos.x >= 0 && srcPos.y >= 0 && srcPos.x < int(w) && srcPos.y < int(h)) {
        float warped = underBayer.read(uint2(srcPos)).r;
        // Blend smoothly back to reference only if alignment confidence is near zero
        outVal = mix(refVal, warped, smoothstep(0.10f, 0.35f, flowInfo.w));
    }
    alignedUnderOut.write(float4(safeFinite(outVal, refVal), 0.0f, 0.0f, 1.0f), gid);
}

kernel void photon_finalize_raw_merge(
    texture2d<float, access::read> accumSum [[texture(0)]],
    texture2d<float, access::read> accumWeight [[texture(1)]],
    texture2d<float, access::write> mergedBayerOut [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = mergedBayerOut.get_width();
    const uint h = mergedBayerOut.get_height();
    if (gid.x >= w || gid.y >= h) { return; }

    float sum = accumSum.read(gid).r;
    float weight = max(accumWeight.read(gid).r, 1e-6f);
    mergedBayerOut.write(float4(safeFinite(sum / weight, 0.0f), 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// KERNEL 6: Malvar-He-Cutler 5x5 High-Quality Bayer Demosaic + WB + CCM
// ============================================================================
kernel void photon_bayer_demosaic_malvar(
    texture2d<float, access::read> bayerIn [[texture(0)]],
    texture2d<half, access::write> linearRGBOut [[texture(1)]],
    constant PhotonDemosaicParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = linearRGBOut.get_width();
    const uint h = linearRGBOut.get_height();
    if (gid.x >= w || gid.y >= h) { return; }

    int2 p = int2(gid);
    float C  = sampleBayerClamped(bayerIn, p,  0,  0, w, h);
    float N  = sampleBayerClamped(bayerIn, p,  0, -1, w, h);
    float S1 = sampleBayerClamped(bayerIn, p,  0,  1, w, h);
    float W  = sampleBayerClamped(bayerIn, p, -1,  0, w, h);
    float E  = sampleBayerClamped(bayerIn, p,  1,  0, w, h);
    float NW = sampleBayerClamped(bayerIn, p, -1, -1, w, h);
    float NE = sampleBayerClamped(bayerIn, p,  1, -1, w, h);
    float SW = sampleBayerClamped(bayerIn, p, -1,  1, w, h);
    float SE = sampleBayerClamped(bayerIn, p,  1,  1, w, h);
    float N2 = sampleBayerClamped(bayerIn, p,  0, -2, w, h);
    float S2 = sampleBayerClamped(bayerIn, p,  0,  2, w, h);
    float W2 = sampleBayerClamped(bayerIn, p, -2,  0, w, h);
    float E2 = sampleBayerClamped(bayerIn, p,  2,  0, w, h);

    uint ch = bayerChannel(gid, params.cfaPattern);
    float r = 0.0f, g = 0.0f, b = 0.0f;

    if (ch == 0u) {
        r = C;
        g = (4.0f * C + 2.0f * (N + S1 + W + E) - (N2 + S2 + W2 + E2)) * 0.125f;
        b = (6.0f * C + 2.0f * (NW + NE + SW + SE) - 1.5f * (N2 + S2 + W2 + E2)) * 0.125f;
    } else if (ch == 3u) {
        b = C;
        g = (4.0f * C + 2.0f * (N + S1 + W + E) - (N2 + S2 + W2 + E2)) * 0.125f;
        r = (6.0f * C + 2.0f * (NW + NE + SW + SE) - 1.5f * (N2 + S2 + W2 + E2)) * 0.125f;
    } else if (ch == 1u) {
        g = C;
        r = (5.0f * C + 4.0f * (W + E) - (NW + NE + SW + SE + W2 + E2) + 0.5f * (N2 + S2)) * 0.125f;
        b = (5.0f * C + 4.0f * (N + S1) - (NW + NE + SW + SE + N2 + S2) + 0.5f * (W2 + E2)) * 0.125f;
    } else {
        g = C;
        b = (5.0f * C + 4.0f * (W + E) - (NW + NE + SW + SE + W2 + E2) + 0.5f * (N2 + S2)) * 0.125f;
        r = (5.0f * C + 4.0f * (N + S1) - (NW + NE + SW + SE + N2 + S2) + 0.5f * (W2 + E2)) * 0.125f;
    }

    float3 wbRGB = max(float3(r * params.wbR, g * params.wbG, b * params.wbB), float3(0.0f));
    float3 ccmRGB = float3(
        dot(params.ccmRow0.xyz, wbRGB),
        dot(params.ccmRow1.xyz, wbRGB),
        dot(params.ccmRow2.xyz, wbRGB)
    );
    ccmRGB = max(ccmRGB, float3(0.0f));

    linearRGBOut.write(half4(half(safeFinite(ccmRGB.r)), half(safeFinite(ccmRGB.g)), half(safeFinite(ccmRGB.b)), half(1.0h)), gid);
}

// ============================================================================
// KERNEL 7: Edge-Aware YCbCr Bilateral Denoise (Preserves Fine Texture)
// ============================================================================
kernel void photon_bilateral_denoise(
    texture2d<half, access::read> rgbIn [[texture(0)]],
    texture2d<half, access::write> rgbOut [[texture(1)]],
    constant PhotonDenoiseParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = rgbOut.get_width();
    const uint h = rgbOut.get_height();
    if (gid.x >= w || gid.y >= h) { return; }

    float3 centerRGB = float3(rgbIn.read(gid).rgb);
    float3 centerYCC = rgbToYCbCr(centerRGB);

    float sigmaY = max(params.lumaStrength * 0.055f + params.noiseFloor, 1e-4f);
    float sigmaC = max(params.chromaStrength * 0.095f + params.noiseFloor, 1e-4f);

    float sumY = 0.0f, wSumY = 0.0f;
    float2 sumC = float2(0.0f);
    float wSumC = 0.0f;

    int2 p = int2(gid);
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            float spatialW = exp(-0.18f * float(dx * dx + dy * dy));
            float3 nRGB = float3(rgbIn.read(clampCoord(p + int2(dx, dy), w, h)).rgb);
            float3 nYCC = rgbToYCbCr(nRGB);

            float dY = (nYCC.x - centerYCC.x) / sigmaY;
            float dC = length(nYCC.yz - centerYCC.yz) / sigmaC;

            float wY = spatialW * exp(-0.5f * dY * dY);
            float wC = spatialW * exp(-0.5f * dC * dC);

            sumY += nYCC.x * wY;
            wSumY += wY;
            sumC += nYCC.yz * wC;
            wSumC += wC;
        }
    }

    float3 filteredYCC = float3(
        mix(centerYCC.x, sumY / max(wSumY, 1e-6f), clamp(params.lumaStrength, 0.0f, 1.0f)),
        mix(centerYCC.y, sumC.x / max(wSumC, 1e-6f), clamp(params.chromaStrength, 0.0f, 1.0f)),
        mix(centerYCC.z, sumC.y / max(wSumC, 1e-6f), clamp(params.chromaStrength, 0.0f, 1.0f))
    );

    float3 outRGB = yCbCrToRGB(filteredYCC);
    rgbOut.write(half4(half(safeFinite(outRGB.r)), half(safeFinite(outRGB.g)), half(safeFinite(outRGB.b)), half(1.0h)), gid);
}

// ============================================================================
// KERNEL 8: Natural HDR Highlight/Shadow Fusion + Local Tone Map + Detail Sharpen
// ============================================================================
kernel void photon_local_tonemap_sharpen(
    texture2d<half, access::read> baseLinearRGB [[texture(0)]],
    texture2d<half, access::read> underLinearRGB [[texture(1)]],
    texture2d<half, access::write> displayOut [[texture(2)]],
    constant PhotonToneMapParams& params [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint w = displayOut.get_width();
    const uint h = displayOut.get_height();
    if (gid.x >= w || gid.y >= h) { return; }

    float3 base = max(float3(baseLinearRGB.read(gid).rgb), float3(0.0f));
    float baseMax = max(base.r, max(base.g, base.b));

    // Blend aligned underexposed linear highlights seamlessly into bright regions
    float3 hdr = base;
    if (params.hasUnderexposed > 0.5f && baseMax > 0.60f) {
        float3 under = max(float3(underLinearRGB.read(gid).rgb), float3(0.0f));
        float blend = smoothstep(0.60f, 0.95f, baseMax) * clamp(params.highlightRecovery, 0.0f, 1.0f);
        hdr = mix(base, under, blend);
    }

    int2 p = int2(gid);
    float3 localSum = float3(0.0f);
    localSum += float3(baseLinearRGB.read(clampCoord(p + int2(-2,  0), w, h)).rgb);
    localSum += float3(baseLinearRGB.read(clampCoord(p + int2( 2,  0), w, h)).rgb);
    localSum += float3(baseLinearRGB.read(clampCoord(p + int2( 0, -2), w, h)).rgb);
    localSum += float3(baseLinearRGB.read(clampCoord(p + int2( 0,  2), w, h)).rgb);
    float3 localBlur = localSum * 0.25f;

    float lum = max(dot(hdr, float3(0.2126f, 0.7152f, 0.0722f)), 1e-6f);
    float localLum = max(dot(localBlur, float3(0.2126f, 0.7152f, 0.0722f)), 1e-6f);

    float shadowMask = exp(-lum * 6.5f) * smoothstep(0.002f, 0.025f, lum);
    float shadowGain = 1.0f + params.shadowLift * shadowMask;
    float3 lifted = hdr * shadowGain;

    float liftedLum = max(dot(lifted, float3(0.2126f, 0.7152f, 0.0722f)), 1e-6f);
    float whitePt = max(params.highlightRolloff, 1.05f);
    float mappedLum = (liftedLum * (1.0f + liftedLum / (whitePt * whitePt))) / (1.0f + liftedLum);
    float3 toneMapped = lifted * (mappedLum / liftedLum);

    float detailRatio = clamp(lum / localLum, 0.75f, 1.35f);
    float contrastFactor = 1.0f + params.localContrast * (detailRatio - 1.0f);
    toneMapped *= contrastFactor;

    float3 detailDelta = base - localBlur;
    float edgeMask = smoothstep(0.008f, 0.06f, length(detailDelta));
    toneMapped += detailDelta * (params.detailSharpening * edgeMask);

    float outLum = dot(toneMapped, float3(0.2126f, 0.7152f, 0.0722f));
    toneMapped = mix(float3(outLum), toneMapped, params.saturation);

    float3 encoded = linearToDisplayGamma(max(toneMapped, float3(0.0f)));
    displayOut.write(half4(half(safeFinite(encoded.r)), half(safeFinite(encoded.g)), half(safeFinite(encoded.b)), half(1.0h)), gid);
}
