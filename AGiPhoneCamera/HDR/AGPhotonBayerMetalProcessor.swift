import Foundation
import Metal
import CoreImage
import CoreVideo
import ImageIO

/// Pure Swift 6 + Metal Bayer RAW multi-frame HDR+ processor.
/// Zero GPL-3.0 code; clean-room multi-frame computational photography pipeline:
///   1. Bayer RAW normalization + per-channel black-level subtraction + hot-pixel removal
///   2. 3-level coarse-to-fine pyramid alignment with subpixel parabolic refinement
///   3. Ghost-safe robust Bayer-domain merging (exact 2x2 CFA parity preserved, unscaled clipGuard)
///   4. Parity-safe aligned underexposed highlight recovery branch (zero ghosted skies)
///   5. Malvar-He-Cutler 5x5 demosaic + DNG-calibrated WB & Display P3 CCM
///   6. Edge-aware YCbCr bilateral denoise + filmic local tone mapping & detail sharpening
public final class AGPhotonBayerMetalProcessor: @unchecked Sendable {

    public struct BayerFrameInput: @unchecked Sendable {
        public let pixelBuffer: CVPixelBuffer
        public let metadata: AGBayerMetadata
        public let gyroRotationRate: Double
        public let rawDNGData: Data?

        public init(
            pixelBuffer: CVPixelBuffer,
            metadata: AGBayerMetadata,
            gyroRotationRate: Double,
            rawDNGData: Data? = nil
        ) {
            self.pixelBuffer = pixelBuffer
            self.metadata = metadata
            self.gyroRotationRate = gyroRotationRate
            self.rawDNGData = rawDNGData
        }
    }

    // Exact byte-for-byte 16-byte-aligned match with AGPhotonHDRShaders.metal
    private struct PhotonNormalizeParams {
        var cfaPattern: UInt32
        var whiteLevel: Float
        var exposureScale: Float
        var hotPixelThreshold: Float
        var blackLevel: SIMD4<Float>
    }

    private struct PhotonAlignParams {
        var tileSize: UInt32
        var searchRadius: UInt32
        var levelIndex: UInt32
        var hasCoarseFlow: UInt32
    }

    private struct PhotonMergeParams {
        var tileSize: UInt32
        var ghostThreshold: Float
        var noiseFloor: Float
        var frameReliability: Float
        var exposureScale: Float
        var _pad0: Float = 0
        var _pad1: Float = 0
        var _pad2: Float = 0
    }

    private struct PhotonWarpParams {
        var tileSize: UInt32
        var _pad0: UInt32 = 0
        var _pad1: UInt32 = 0
        var _pad2: UInt32 = 0
    }

    private struct PhotonDemosaicParams {
        var cfaPattern: UInt32
        var wbR: Float
        var wbG: Float
        var wbB: Float
        var ccmRow0: SIMD4<Float>
        var ccmRow1: SIMD4<Float>
        var ccmRow2: SIMD4<Float>
    }

    private struct PhotonDenoiseParams {
        var lumaStrength: Float
        var chromaStrength: Float
        var noiseFloor: Float
        var _pad: Float = 0
    }

    private struct PhotonToneMapParams {
        var highlightRecovery: Float
        var shadowLift: Float
        var localContrast: Float
        var highlightRolloff: Float
        var detailSharpening: Float
        var saturation: Float
        var hasUnderexposed: Float
        var _pad: Float = 0
    }

    private let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private let seedPSO: MTLComputePipelineState
    private let normalizePSO: MTLComputePipelineState
    private let lumaProxyPSO: MTLComputePipelineState
    private let downsamplePSO: MTLComputePipelineState
    private let alignPSO: MTLComputePipelineState
    private let mergePSO: MTLComputePipelineState
    private let warpParityPSO: MTLComputePipelineState
    private let finalizeMergePSO: MTLComputePipelineState
    private let demosaicPSO: MTLComputePipelineState
    private let denoisePSO: MTLComputePipelineState
    private let tonemapPSO: MTLComputePipelineState

    public init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) throws {
        guard let mtlDevice = device,
              let queue = mtlDevice.makeCommandQueue(),
              let library = mtlDevice.makeDefaultLibrary() else {
            throw AGCaptureError.metalUnavailable
        }

        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw AGCaptureError.shaderPipelineFailed("Missing Metal kernel: \(name)")
            }
            return try mtlDevice.makeComputePipelineState(function: fn)
        }

        self.device = mtlDevice
        self.commandQueue = queue
        self.seedPSO = try makePSO("photon_seed_accumulators")
        self.normalizePSO = try makePSO("photon_bayer_normalize")
        self.lumaProxyPSO = try makePSO("photon_bayer_to_luma_proxy")
        self.downsamplePSO = try makePSO("photon_downsample_2x")
        self.alignPSO = try makePSO("photon_tile_align_search")
        self.mergePSO = try makePSO("photon_robust_raw_merge")
        self.warpParityPSO = try makePSO("photon_warp_bayer_parity")
        self.finalizeMergePSO = try makePSO("photon_finalize_raw_merge")
        self.demosaicPSO = try makePSO("photon_bayer_demosaic_malvar")
        self.denoisePSO = try makePSO("photon_bilateral_denoise")
        self.tonemapPSO = try makePSO("photon_local_tonemap_sharpen")
    }

    public static func threadgroups(width: Int, height: Int, tileW: Int = 16, tileH: Int = 16) -> (grid: MTLSize, group: MTLSize) {
        let gw = max((width + tileW - 1) / tileW, 1)
        let gh = max((height + tileH - 1) / tileH, 1)
        return (MTLSize(width: gw, height: gh, depth: 1), MTLSize(width: tileW, height: tileH, depth: 1))
    }

    public static func pyramidDimensions(baseWidth: Int, baseHeight: Int, levels: Int) -> [(width: Int, height: Int)] {
        let clampedLevels = max(1, min(levels, 5))
        var dims: [(Int, Int)] = []
        var w = max(baseWidth, 2)
        var h = max(baseHeight, 2)
        for _ in 0..<clampedLevels {
            dims.append((w, h))
            w = max(w / 2, 2)
            h = max(h / 2, 2)
        }
        return dims
    }

    /// Pure deterministic clipGuard check mirrored in `photon_robust_raw_merge` for unit testing.
    public static func shouldRejectClippedAlternate(
        altScaledValue: Float,
        exposureScale: Float,
        refValue: Float
    ) -> Bool {
        let altRawSensor = altScaledValue / max(exposureScale, 1e-4)
        return altRawSensor > 0.96 && refValue < 0.94
    }

    public func fuse(
        _ frames: [BayerFrameInput],
        config: OPCameraTuningConfig.PhotonHDR
    ) throws -> CIImage {
        guard !frames.isEmpty else {
            throw AGCaptureError.emptyFrameBuffer
        }

        return try autoreleasepool {
            let refIndex = AGMotionStabilityMonitor.selectReferenceFrameIndex(
                gyroRates: frames.map(\.gyroRotationRate),
                evBiases: frames.map(\.metadata.exposureBiasEV),
                maxAcceptableGyro: config.maxAcceptableGyroRadPerSec
            )
            let refFrame = frames[refIndex]
            let width = CVPixelBufferGetWidth(refFrame.pixelBuffer)
            let height = CVPixelBufferGetHeight(refFrame.pixelBuffer)

            guard width >= 16, height >= 16 else {
                throw AGCaptureError.emptyFrameBuffer
            }

            let refRawTex = try makeR16UintTexture(from: refFrame.pixelBuffer)
            let refLinearTex = try makeTexture(width: width, height: height, pixelFormat: .r32Float)
            try encodeNormalize(
                rawIn: refRawTex,
                linearOut: refLinearTex,
                metadata: refFrame.metadata,
                exposureScale: 1.0,
                hotPixelThreshold: config.hotPixelThreshold
            )

            let levels = max(1, min(config.pyramidLevels, 4))
            let refPyramid = try buildLumaPyramid(from: refLinearTex, levels: levels)

            // Ping-pong accumulators (reuses 2 texture pairs instead of reallocating per frame)
            var accumSumA = try makeTexture(width: width, height: height, pixelFormat: .r32Float)
            var accumWeightA = try makeTexture(width: width, height: height, pixelFormat: .r32Float)
            var accumSumB = try makeTexture(width: width, height: height, pixelFormat: .r32Float)
            var accumWeightB = try makeTexture(width: width, height: height, pixelFormat: .r32Float)

            // Zero-staging GPU seed pass
            try encodeSeedAccumulators(refLinear: refLinearTex, sumOut: accumSumA, weightOut: accumWeightA)

            var alignedUnderexposedBayerTex: MTLTexture? = nil
            var lowestEV = refFrame.metadata.exposureBiasEV

            for (idx, frame) in frames.enumerated() where idx != refIndex {
                guard CVPixelBufferGetWidth(frame.pixelBuffer) == width,
                      CVPixelBufferGetHeight(frame.pixelBuffer) == height else {
                    continue
                }

                try autoreleasepool {
                    let deltaEV = refFrame.metadata.exposureBiasEV - frame.metadata.exposureBiasEV
                    let exposureScale = pow(2.0, deltaEV)

                    let altRawTex = try makeR16UintTexture(from: frame.pixelBuffer)
                    let altLinearTex = try makeTexture(width: width, height: height, pixelFormat: .r32Float)
                    try encodeNormalize(
                        rawIn: altRawTex,
                        linearOut: altLinearTex,
                        metadata: frame.metadata,
                        exposureScale: exposureScale,
                        hotPixelThreshold: config.hotPixelThreshold
                    )

                    let altPyramid = try buildLumaPyramid(from: altLinearTex, levels: levels)
                    let fineFlow = try computePyramidFlow(
                        refPyramid: refPyramid,
                        altPyramid: altPyramid,
                        tileSize: config.alignmentTileSize,
                        searchRadius: config.alignmentSearchRadius
                    )

                    let gyroRatio = frame.gyroRotationRate / max(config.maxAcceptableGyroRadPerSec, 0.05)
                    let reliability = Float(max(0.05, min(1.0, exp(-0.8 * gyroRatio * gyroRatio))))

                    try encodeMergeStep(
                        refBayer: refLinearTex,
                        altBayer: altLinearTex,
                        flowTex: fineFlow,
                        accumSumIn: accumSumA,
                        accumWeightIn: accumWeightA,
                        accumSumOut: accumSumB,
                        accumWeightOut: accumWeightB,
                        tileSize: config.alignmentTileSize,
                        ghostThreshold: config.ghostRejectionStrength,
                        noiseFloor: config.noiseFloor,
                        reliability: reliability,
                        exposureScale: exposureScale
                    )
                    swap(&accumSumA, &accumSumB)
                    swap(&accumWeightA, &accumWeightB)

                    // Warp the darkest bracket using its exact `fineFlow` so highlight recovery NEVER ghosts!
                    if frame.metadata.exposureBiasEV < lowestEV - 0.45 {
                        lowestEV = frame.metadata.exposureBiasEV
                        let warpedUnder = try makeTexture(width: width, height: height, pixelFormat: .r32Float)
                        try encodeWarpBayerParity(
                            refBayer: refLinearTex,
                            underBayer: altLinearTex,
                            flowTex: fineFlow,
                            alignedOut: warpedUnder,
                            tileSize: config.alignmentTileSize
                        )
                        alignedUnderexposedBayerTex = warpedUnder
                    }
                }
            }

            // Reuse accumSumB as mergedBayer output to minimize peak GPU memory
            let mergedBayer = accumSumB
            try encodeFinalizeMerge(accumSum: accumSumA, accumWeight: accumWeightA, mergedOut: mergedBayer)

            let baseLinearRGB = try makeTexture(width: width, height: height, pixelFormat: .rgba16Float)
            try encodeDemosaic(bayerIn: mergedBayer, linearRGBOut: baseLinearRGB, metadata: refFrame.metadata)

            let denoisedRGB = try makeTexture(width: width, height: height, pixelFormat: .rgba16Float)
            try encodeDenoise(rgbIn: baseLinearRGB, rgbOut: denoisedRGB, config: config)

            let underRGB: MTLTexture
            let hasUnder: Float
            if let alignedUnder = alignedUnderexposedBayerTex {
                // Reuse baseLinearRGB buffer (already consumed by denoise) for underexposed demosaic!
                try encodeDemosaic(bayerIn: alignedUnder, linearRGBOut: baseLinearRGB, metadata: refFrame.metadata)
                underRGB = baseLinearRGB
                hasUnder = 1.0
            } else {
                underRGB = denoisedRGB
                hasUnder = 0.0
            }

            let displayRGB = try makeTexture(
                width: width,
                height: height,
                pixelFormat: .rgba16Float,
                usage: [.shaderRead, .shaderWrite]
            )
            try encodeToneMap(
                baseRGB: denoisedRGB,
                underRGB: underRGB,
                displayOut: displayRGB,
                hasUnderexposed: hasUnder,
                config: config
            )

            let colorSpace = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
            guard let ciImage = CIImage(
                mtlTexture: displayRGB,
                options: [.colorSpace: colorSpace]
            ) else {
                throw AGCaptureError.shaderPipelineFailed("Unable to create CIImage from Metal output texture.")
            }

            let flipped = ciImage.transformed(
                by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -ciImage.extent.height)
            )
            return flipped
        }
    }

    /// Core Image RAW 9 safe fallback (never touches deprecated RAW 9 properties).
    public static func developSingleRawWithCIRAW9(dngData: Data, exposureBias: Float = 0.0) -> CIImage? {
        guard let rawFilter = CIRAWFilter(imageData: dngData, identifierHint: nil) else {
            return nil
        }
        rawFilter.exposure = exposureBias
        rawFilter.boostAmount = 0.85
        rawFilter.boostShadowAmount = 0.25
        rawFilter.luminanceNoiseReductionAmount = 0.25
        rawFilter.sharpnessAmount = 0.20
        rawFilter.isDraftModeEnabled = false
        return rawFilter.outputImage
    }

    // MARK: - Metal Encoding Helpers

    private func makeTexture(
        width: Int,
        height: Int,
        pixelFormat: MTLPixelFormat,
        usage: MTLTextureUsage = [.shaderRead, .shaderWrite]
    ) throws -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: max(width, 1),
            height: max(height, 1),
            mipmapped: false
        )
        desc.usage = usage
        desc.storageMode = .private
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw AGCaptureError.shaderPipelineFailed("Failed to allocate \(width)x\(height) Metal texture.")
        }
        return tex
    }

    private func makeR16UintTexture(from pixelBuffer: CVPixelBuffer) throws -> MTLTexture {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw AGCaptureError.emptyFrameBuffer
        }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r16Uint,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw AGCaptureError.shaderPipelineFailed("Failed to allocate r16Uint Bayer upload texture.")
        }
        tex.replace(
            region: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0,
            withBytes: baseAddress,
            bytesPerRow: bytesPerRow
        )
        return tex
    }

    private func runCompute(_ encode: (MTLComputeCommandEncoder) -> Void) throws {
        guard let cmdBuf = commandQueue.makeCommandBuffer(),
              let encoder = cmdBuf.makeComputeCommandEncoder() else {
            throw AGCaptureError.shaderPipelineFailed("Failed to create Metal command encoder.")
        }
        encode(encoder)
        encoder.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()
        if let err = cmdBuf.error {
            throw AGCaptureError.shaderPipelineFailed(err.localizedDescription)
        }
    }

    private func encodeSeedAccumulators(refLinear: MTLTexture, sumOut: MTLTexture, weightOut: MTLTexture) throws {
        let tg = Self.threadgroups(width: sumOut.width, height: sumOut.height)
        try runCompute { enc in
            enc.setComputePipelineState(seedPSO)
            enc.setTexture(refLinear, index: 0)
            enc.setTexture(sumOut, index: 1)
            enc.setTexture(weightOut, index: 2)
            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
        }
    }

    private func encodeNormalize(
        rawIn: MTLTexture,
        linearOut: MTLTexture,
        metadata: AGBayerMetadata,
        exposureScale: Float,
        hotPixelThreshold: Float
    ) throws {
        var params = PhotonNormalizeParams(
            cfaPattern: metadata.cfaPattern.rawValue,
            whiteLevel: metadata.whiteLevel,
            exposureScale: exposureScale,
            hotPixelThreshold: hotPixelThreshold,
            blackLevel: metadata.blackLevel
        )
        let tg = Self.threadgroups(width: linearOut.width, height: linearOut.height)
        try runCompute { enc in
            enc.setComputePipelineState(normalizePSO)
            enc.setTexture(rawIn, index: 0)
            enc.setTexture(linearOut, index: 1)
            enc.setBytes(&params, length: MemoryLayout<PhotonNormalizeParams>.stride, index: 0)
            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
        }
    }

    private func buildLumaPyramid(from bayerLinear: MTLTexture, levels: Int) throws -> [MTLTexture] {
        let proxyW = max(bayerLinear.width / 2, 2)
        let proxyH = max(bayerLinear.height / 2, 2)
        let level0 = try makeTexture(width: proxyW, height: proxyH, pixelFormat: .r32Float)

        let tg0 = Self.threadgroups(width: proxyW, height: proxyH)
        try runCompute { enc in
            enc.setComputePipelineState(lumaProxyPSO)
            enc.setTexture(bayerLinear, index: 0)
            enc.setTexture(level0, index: 1)
            enc.dispatchThreadgroups(tg0.grid, threadsPerThreadgroup: tg0.group)
        }

        var pyramid: [MTLTexture] = [level0]
        for level in 1..<levels {
            let prev = pyramid[level - 1]
            let nextW = max(prev.width / 2, 2)
            let nextH = max(prev.height / 2, 2)
            let nextTex = try makeTexture(width: nextW, height: nextH, pixelFormat: .r32Float)
            let tg = Self.threadgroups(width: nextW, height: nextH)
            try runCompute { enc in
                enc.setComputePipelineState(downsamplePSO)
                enc.setTexture(prev, index: 0)
                enc.setTexture(nextTex, index: 1)
                enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
            }
            pyramid.append(nextTex)
        }
        return pyramid
    }

    private func computePyramidFlow(
        refPyramid: [MTLTexture],
        altPyramid: [MTLTexture],
        tileSize: Int,
        searchRadius: Int
    ) throws -> MTLTexture {
        let levels = min(refPyramid.count, altPyramid.count)
        let safeTile = max(tileSize, 4)
        var coarseFlow: MTLTexture? = nil

        for level in stride(from: levels - 1, through: 0, by: -1) {
            let refTex = refPyramid[level]
            let altTex = altPyramid[level]
            let gridW = max((refTex.width + safeTile - 1) / safeTile, 1)
            let gridH = max((refTex.height + safeTile - 1) / safeTile, 1)
            let outFlow = try makeTexture(width: gridW, height: gridH, pixelFormat: .rgba32Float)
            let dummyCoarse = coarseFlow ?? outFlow

            var params = PhotonAlignParams(
                tileSize: UInt32(safeTile),
                searchRadius: UInt32(max(searchRadius, 1)),
                levelIndex: UInt32(level),
                hasCoarseFlow: coarseFlow != nil ? 1 : 0
            )
            let tg = Self.threadgroups(width: gridW, height: gridH, tileW: 8, tileH: 8)
            try runCompute { enc in
                enc.setComputePipelineState(alignPSO)
                enc.setTexture(refTex, index: 0)
                enc.setTexture(altTex, index: 1)
                enc.setTexture(dummyCoarse, index: 2)
                enc.setTexture(outFlow, index: 3)
                enc.setBytes(&params, length: MemoryLayout<PhotonAlignParams>.stride, index: 0)
                enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
            }
            coarseFlow = outFlow
        }

        guard let finalFlow = coarseFlow else {
            throw AGCaptureError.shaderPipelineFailed("Pyramid flow generation produced no output.")
        }
        return finalFlow
    }

    private func encodeMergeStep(
        refBayer: MTLTexture,
        altBayer: MTLTexture,
        flowTex: MTLTexture,
        accumSumIn: MTLTexture,
        accumWeightIn: MTLTexture,
        accumSumOut: MTLTexture,
        accumWeightOut: MTLTexture,
        tileSize: Int,
        ghostThreshold: Float,
        noiseFloor: Float,
        reliability: Float,
        exposureScale: Float
    ) throws {
        var params = PhotonMergeParams(
            tileSize: UInt32(max(tileSize, 4)),
            ghostThreshold: ghostThreshold,
            noiseFloor: noiseFloor,
            frameReliability: reliability,
            exposureScale: exposureScale
        )
        let tg = Self.threadgroups(width: accumSumOut.width, height: accumSumOut.height)
        try runCompute { enc in
            enc.setComputePipelineState(mergePSO)
            enc.setTexture(refBayer, index: 0)
            enc.setTexture(altBayer, index: 1)
            enc.setTexture(flowTex, index: 2)
            enc.setTexture(accumSumIn, index: 3)
            enc.setTexture(accumWeightIn, index: 4)
            enc.setTexture(accumSumOut, index: 5)
            enc.setTexture(accumWeightOut, index: 6)
            enc.setBytes(&params, length: MemoryLayout<PhotonMergeParams>.stride, index: 0)
            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
        }
    }

    private func encodeWarpBayerParity(
        refBayer: MTLTexture,
        underBayer: MTLTexture,
        flowTex: MTLTexture,
        alignedOut: MTLTexture,
        tileSize: Int
    ) throws {
        var params = PhotonWarpParams(tileSize: UInt32(max(tileSize, 4)))
        let tg = Self.threadgroups(width: alignedOut.width, height: alignedOut.height)
        try runCompute { enc in
            enc.setComputePipelineState(warpParityPSO)
            enc.setTexture(refBayer, index: 0)
            enc.setTexture(underBayer, index: 1)
            enc.setTexture(flowTex, index: 2)
            enc.setTexture(alignedOut, index: 3)
            enc.setBytes(&params, length: MemoryLayout<PhotonWarpParams>.stride, index: 0)
            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
        }
    }

    private func encodeFinalizeMerge(accumSum: MTLTexture, accumWeight: MTLTexture, mergedOut: MTLTexture) throws {
        let tg = Self.threadgroups(width: mergedOut.width, height: mergedOut.height)
        try runCompute { enc in
            enc.setComputePipelineState(finalizeMergePSO)
            enc.setTexture(accumSum, index: 0)
            enc.setTexture(accumWeight, index: 1)
            enc.setTexture(mergedOut, index: 2)
            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
        }
    }

    private func encodeDemosaic(bayerIn: MTLTexture, linearRGBOut: MTLTexture, metadata: AGBayerMetadata) throws {
        var params = PhotonDemosaicParams(
            cfaPattern: metadata.cfaPattern.rawValue,
            wbR: metadata.wbGains.x,
            wbG: metadata.wbGains.y,
            wbB: metadata.wbGains.z,
            ccmRow0: metadata.ccmRow0,
            ccmRow1: metadata.ccmRow1,
            ccmRow2: metadata.ccmRow2
        )
        let tg = Self.threadgroups(width: linearRGBOut.width, height: linearRGBOut.height)
        try runCompute { enc in
            enc.setComputePipelineState(demosaicPSO)
            enc.setTexture(bayerIn, index: 0)
            enc.setTexture(linearRGBOut, index: 1)
            enc.setBytes(&params, length: MemoryLayout<PhotonDemosaicParams>.stride, index: 0)
            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
        }
    }

    private func encodeDenoise(rgbIn: MTLTexture, rgbOut: MTLTexture, config: OPCameraTuningConfig.PhotonHDR) throws {
        var params = PhotonDenoiseParams(
            lumaStrength: config.lumaDenoiseStrength,
            chromaStrength: config.chromaDenoiseStrength,
            noiseFloor: config.noiseFloor
        )
        let tg = Self.threadgroups(width: rgbOut.width, height: rgbOut.height)
        try runCompute { enc in
            enc.setComputePipelineState(denoisePSO)
            enc.setTexture(rgbIn, index: 0)
            enc.setTexture(rgbOut, index: 1)
            enc.setBytes(&params, length: MemoryLayout<PhotonDenoiseParams>.stride, index: 0)
            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
        }
    }

    private func encodeToneMap(
        baseRGB: MTLTexture,
        underRGB: MTLTexture,
        displayOut: MTLTexture,
        hasUnderexposed: Float,
        config: OPCameraTuningConfig.PhotonHDR
    ) throws {
        var params = PhotonToneMapParams(
            highlightRecovery: config.highlightRecoveryWeight,
            shadowLift: config.shadowLiftStrength,
            localContrast: config.localContrast,
            highlightRolloff: config.highlightRolloff,
            detailSharpening: config.detailSharpening,
            saturation: config.saturation,
            hasUnderexposed: hasUnderexposed
        )
        let tg = Self.threadgroups(width: displayOut.width, height: displayOut.height)
        try runCompute { enc in
            enc.setComputePipelineState(tonemapPSO)
            enc.setTexture(baseRGB, index: 0)
            enc.setTexture(underRGB, index: 1)
            enc.setTexture(displayOut, index: 2)
            enc.setBytes(&params, length: MemoryLayout<PhotonToneMapParams>.stride, index: 0)
            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
        }
    }
}
