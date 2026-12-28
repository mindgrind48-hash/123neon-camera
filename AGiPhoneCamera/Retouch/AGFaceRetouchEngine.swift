import Foundation
import Metal
import CoreImage
import ImageIO

/// GCam-Style Natural Face Retouching Engine (Off / Subtle / Smooth).
/// Executes fully tiled Metal High-Pass Frequency Separation (surface blur H/V + masked composite
/// inside recycled tile scratch buffers) so 24MP/48MP photos process cleanly without Jetsam OOM spikes.
public final class AGFaceRetouchEngine: @unchecked Sendable {

    // Exact byte-for-byte match with AGFaceRetouchShaders.metal
    private struct FaceRetouchParams {
        var smoothOpacity: Float
        var poreRetentionFloor: Float
        var underEyeLift: Float
        var eyeBrowClarity: Float
        var edgeSigma: Float
        var blurRadius: Int32
        var tileOriginX: UInt32
        var tileOriginY: UInt32
        var fullWidth: UInt32
        var fullHeight: UInt32
        var tileValidWidth: UInt32
        var tileValidHeight: UInt32
    }

    private let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private let blurHPSO: MTLComputePipelineState?
    private let blurVPSO: MTLComputePipelineState?
    private let compositePSO: MTLComputePipelineState?
    private let ciContext: CIContext
    private let maskGenerator = AGFaceMaskGenerator()

    public init() {
        let mtlDevice = MTLCreateSystemDefaultDevice()
        self.device = mtlDevice
        self.commandQueue = mtlDevice?.makeCommandQueue()

        let options: [CIContextOption: Any] = [
            .cacheIntermediates: false,
            .workingColorSpace: CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB(),
            .workingFormat: CIFormat.RGBAh
        ]
        if let mtlDevice {
            self.ciContext = CIContext(mtlDevice: mtlDevice, options: options)
            let lib = mtlDevice.makeDefaultLibrary()
            self.blurHPSO = lib?.makeFunction(name: "retouch_surface_blur_h").flatMap { try? mtlDevice.makeComputePipelineState(function: $0) }
            self.blurVPSO = lib?.makeFunction(name: "retouch_surface_blur_v").flatMap { try? mtlDevice.makeComputePipelineState(function: $0) }
            self.compositePSO = lib?.makeFunction(name: "retouch_highpass_composite").flatMap { try? mtlDevice.makeComputePipelineState(function: $0) }
        } else {
            self.ciContext = CIContext(options: options)
            self.blurHPSO = nil
            self.blurVPSO = nil
            self.compositePSO = nil
        }
    }

    public func process(
        image: CIImage,
        mode: AGFaceRetouchMode,
        orientation: CGImagePropertyOrientation,
        mattes: AGFaceMaskGenerator.SemanticMattes?,
        config: OPCameraTuningConfig.FaceRetouch
    ) -> CIImage {
        guard mode != .off else { return image }
        guard let device, let commandQueue,
              let blurHPSO, let blurVPSO, let compositePSO else {
            return image
        }

        return autoreleasepool {
            guard let packedMask = maskGenerator.generatePackedMask(
                for: image,
                orientation: orientation,
                mattes: mattes,
                featherRadiusPx: config.maskFeatherRadiusPx
            ) else {
                return image
            }

            let extent = image.extent.integral
            let width = Int(extent.width)
            let height = Int(extent.height)
            guard width >= 16, height >= 16 else { return image }

            let colorSpace = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()

            let maskW = Int(packedMask.extent.width)
            let maskH = Int(packedMask.extent.height)

            // Only 2 full-res textures (srcTex + finalTex) — NO full-res lowFreqTex allocation!
            guard let maskTex = makeTexture(device: device, width: maskW, height: maskH, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let srcTex = makeTexture(device: device, width: width, height: height, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let finalTex = makeTexture(device: device, width: width, height: height, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]) else {
                return image
            }

            let normImg = image.transformed(by: CGAffineTransform(translationX: -extent.origin.x, y: -extent.origin.y))
            let normMask = packedMask.transformed(by: CGAffineTransform(translationX: -packedMask.extent.origin.x, y: -packedMask.extent.origin.y))

            guard let prepCmd = commandQueue.makeCommandBuffer() else { return image }
            ciContext.render(normImg, to: srcTex, commandBuffer: prepCmd, bounds: CGRect(x: 0, y: 0, width: width, height: height), colorSpace: colorSpace)
            ciContext.render(normMask, to: maskTex, commandBuffer: prepCmd, bounds: CGRect(x: 0, y: 0, width: maskW, height: maskH), colorSpace: colorSpace)
            prepCmd.commit()
            prepCmd.waitUntilCompleted()

            let resScale = Float(max(width, height)) / 2000.0
            let scaledRadius = Int32(min(max((config.baseFrequencyRadiusPx * resScale).rounded(), 2), 14))
            let modeParams = config.parameters(for: mode)

            let tileDim = max(config.tileDimensionPx, 256)
            let overlap = max(config.tileOverlapPx, Int(scaledRadius) + 4)
            let scratchSize = tileDim + overlap * 2

            guard let tileSrc = makeTexture(device: device, width: scratchSize, height: scratchSize, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let tileTmp = makeTexture(device: device, width: scratchSize, height: scratchSize, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let tileLow = makeTexture(device: device, width: scratchSize, height: scratchSize, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]),
                  let tileOut = makeTexture(device: device, width: scratchSize, height: scratchSize, format: .rgba16Float, usage: [.shaderRead, .shaderWrite]) else {
                return image
            }

            for tileY in stride(from: 0, to: height, by: tileDim) {
                for tileX in stride(from: 0, to: width, by: tileDim) {
                    autoreleasepool {
                        let validW = min(tileDim, width - tileX)
                        let validH = min(tileDim, height - tileY)

                        let srcX = max(tileX - overlap, 0)
                        let srcY = max(tileY - overlap, 0)
                        let srcRight = min(tileX + validW + overlap, width)
                        let srcBottom = min(tileY + validH + overlap, height)
                        let copyW = srcRight - srcX
                        let copyH = srcBottom - srcY

                        let padLeft = tileX - srcX
                        let padTop = tileY - srcY

                        var params = FaceRetouchParams(
                            smoothOpacity: modeParams.opacity,
                            poreRetentionFloor: min(max(config.poreRetentionFloor, 0.35), 0.90),
                            underEyeLift: modeParams.underEyeLift,
                            eyeBrowClarity: modeParams.eyeClarity,
                            edgeSigma: config.edgePreservationSigma,
                            blurRadius: scaledRadius,
                            tileOriginX: UInt32(srcX),
                            tileOriginY: UInt32(srcY),
                            fullWidth: UInt32(width),
                            fullHeight: UInt32(height),
                            tileValidWidth: UInt32(copyW),
                            tileValidHeight: UInt32(copyH)
                        )

                        guard let cmd = commandQueue.makeCommandBuffer() else { return }

                        if let blit = cmd.makeBlitCommandEncoder() {
                            blit.copy(
                                from: srcTex, sourceSlice: 0, sourceLevel: 0,
                                sourceOrigin: MTLOrigin(x: srcX, y: srcY, z: 0),
                                sourceSize: MTLSize(width: copyW, height: copyH, depth: 1),
                                to: tileSrc, destinationSlice: 0, destinationLevel: 0,
                                destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0)
                            )
                            blit.endEncoding()
                        }

                        let tg = AGPhotonBayerMetalProcessor.threadgroups(width: copyW, height: copyH)
                        if let enc = cmd.makeComputeCommandEncoder() {
                            enc.setComputePipelineState(blurHPSO)
                            enc.setTexture(tileSrc, index: 0)
                            enc.setTexture(tileTmp, index: 1)
                            enc.setBytes(&params, length: MemoryLayout<FaceRetouchParams>.stride, index: 0)
                            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)

                            enc.setComputePipelineState(blurVPSO)
                            enc.setTexture(tileTmp, index: 0)
                            enc.setTexture(tileLow, index: 1)
                            enc.setBytes(&params, length: MemoryLayout<FaceRetouchParams>.stride, index: 0)
                            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)

                            enc.setComputePipelineState(compositePSO)
                            enc.setTexture(tileSrc, index: 0)
                            enc.setTexture(tileLow, index: 1)
                            enc.setTexture(maskTex, index: 2)
                            enc.setTexture(tileOut, index: 3)
                            enc.setBytes(&params, length: MemoryLayout<FaceRetouchParams>.stride, index: 0)
                            enc.dispatchThreadgroups(tg.grid, threadsPerThreadgroup: tg.group)
                            enc.endEncoding()
                        }

                        if let blit2 = cmd.makeBlitCommandEncoder() {
                            blit2.copy(
                                from: tileOut, sourceSlice: 0, sourceLevel: 0,
                                sourceOrigin: MTLOrigin(x: padLeft, y: padTop, z: 0),
                                sourceSize: MTLSize(width: validW, height: validH, depth: 1),
                                to: finalTex, destinationSlice: 0, destinationLevel: 0,
                                destinationOrigin: MTLOrigin(x: tileX, y: tileY, z: 0)
                            )
                            blit2.endEncoding()
                        }

                        cmd.commit()
                        cmd.waitUntilCompleted()
                    }
                }
            }

            guard let resultCI = CIImage(mtlTexture: finalTex, options: [.colorSpace: colorSpace]) else {
                return image
            }
            return resultCI.transformed(by: CGAffineTransform(translationX: extent.origin.x, y: extent.origin.y))
        }
    }

    private func makeTexture(
        device: MTLDevice,
        width: Int,
        height: Int,
        format: MTLPixelFormat,
        usage: MTLTextureUsage
    ) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format,
            width: max(width, 1),
            height: max(height, 1),
            mipmapped: false
        )
        desc.usage = usage
        desc.storageMode = .private
        return device.makeTexture(descriptor: desc)
    }
}
