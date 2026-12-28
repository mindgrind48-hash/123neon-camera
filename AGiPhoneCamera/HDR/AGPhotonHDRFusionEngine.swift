import Foundation
import AVFoundation
import CoreImage
import ImageIO

/// High-level Photon HDR fusion coordinator.
/// Extracts per-sensor DNG calibration metadata (BlackLevel, WhiteLevel, AsShotNeutral,
/// ColorMatrix1/2 -> Display P3 CCM), invokes `AGPhotonBayerMetalProcessor`, and falls back
/// safely to Core Image RAW 9 when needed.
public final class AGPhotonHDRFusionEngine: @unchecked Sendable {
    private let processor: AGPhotonBayerMetalProcessor?

    public init() {
        self.processor = try? AGPhotonBayerMetalProcessor()
    }

    public func fuseBayerBracket(
        photos: [AVCapturePhoto],
        evBiases: [Float],
        gyroRates: [Double],
        isFrontCamera: Bool,
        config: OPCameraTuningConfig.PhotonHDR
    ) throws -> (image: CIImage, metadata: [String: Any]) {
        guard !photos.isEmpty else {
            throw AGCaptureError.emptyFrameBuffer
        }

        var inputs: [AGPhotonBayerMetalProcessor.BayerFrameInput] = []
        var inputPhotos: [AVCapturePhoto] = []

        for (idx, photo) in photos.enumerated() {
            let ev = idx < evBiases.count ? evBiases[idx] : 0.0
            let gyro = idx < gyroRates.count ? gyroRates[idx] : 0.0
            let dngData = photo.fileDataRepresentation()

            if let pixelBuffer = photo.pixelBuffer {
                let parsed = Self.extractBayerMetadata(
                    from: photo,
                    evBias: ev,
                    isFrontCamera: isFrontCamera
                )
                inputs.append(
                    AGPhotonBayerMetalProcessor.BayerFrameInput(
                        pixelBuffer: pixelBuffer,
                        metadata: parsed,
                        gyroRotationRate: gyro,
                        rawDNGData: dngData
                    )
                )
                inputPhotos.append(photo)
            }
        }

        if let processor, !inputs.isEmpty {
            let exactRefIdx = AGMotionStabilityMonitor.selectReferenceFrameIndex(
                gyroRates: inputs.map(\.gyroRotationRate),
                evBiases: inputs.map(\.metadata.exposureBiasEV),
                maxAcceptableGyro: config.maxAcceptableGyroRadPerSec
            )
            let referenceMetadataDict = inputPhotos[min(exactRefIdx, inputPhotos.count - 1)].metadata
            let fused = try processor.fuse(inputs, config: config)
            return (fused, referenceMetadataDict)
        }

        let refIdx = AGMotionStabilityMonitor.selectReferenceFrameIndex(
            gyroRates: gyroRates,
            evBiases: evBiases,
            maxAcceptableGyro: config.maxAcceptableGyroRadPerSec
        )
        let refPhoto = photos[min(refIdx, photos.count - 1)]
        if let dngData = refPhoto.fileDataRepresentation(),
           let ciDeveloped = AGPhotonBayerMetalProcessor.developSingleRawWithCIRAW9(dngData: dngData) {
            return (ciDeveloped, refPhoto.metadata)
        }

        throw AGCaptureError.emptyFrameBuffer
    }

    /// Safely extracts EXIF orientation from Objective-C bridged metadata dictionaries (`NSNumber`, `Int`, `UInt32`).
    public static func extractEXIFOrientation(from metadata: [String: Any], fallback: UInt32 = 6) -> UInt32 {
        let raw = metadata[kCGImagePropertyOrientation as String]
        let value: UInt32?
        if let num = raw as? NSNumber {
            value = num.uint32Value
        } else if let u = raw as? UInt32 {
            value = u
        } else if let i = raw as? Int {
            value = UInt32(clamping: i)
        } else {
            value = nil
        }
        guard let valid = value, (1...8).contains(valid) else { return fallback }
        return valid
    }

    /// Converts a 9-element DNG `ColorMatrix` (XYZ D65 -> Camera RGB) into a row-normalized
    /// 3x3 `Camera RGB -> Linear Display P3` matrix so colors match the iPhone sensor accurately.
    public static func computeCameraToDisplayP3Matrix(
        fromDNGColorMatrix cm: [Float]
    ) -> (row0: SIMD4<Float>, row1: SIMD4<Float>, row2: SIMD4<Float>)? {
        guard cm.count >= 9 else { return nil }
        let a = Double(cm[0]), b = Double(cm[1]), c = Double(cm[2])
        let d = Double(cm[3]), e = Double(cm[4]), f = Double(cm[5])
        let g = Double(cm[6]), h = Double(cm[7]), i = Double(cm[8])

        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        guard abs(det) > 1e-6, det.isFinite else { return nil }
        let invDet = 1.0 / det

        // Inverse: Camera RGB -> CIE XYZ (D65)
        let camToXYZ: [[Double]] = [
            [(e * i - f * h) * invDet, (c * h - b * i) * invDet, (b * f - c * e) * invDet],
            [(f * g - d * i) * invDet, (a * i - c * g) * invDet, (c * d - a * f) * invDet],
            [(d * h - e * g) * invDet, (b * g - a * h) * invDet, (a * e - b * d) * invDet]
        ]

        // Standard CIE XYZ (D65) -> Linear Display P3 (SMPTE EG 432-1)
        let xyzToP3: [[Double]] = [
            [ 2.4934969, -0.9313836, -0.4027108],
            [-0.8294890,  1.7626641,  0.0236247],
            [ 0.0358458, -0.0761724,  0.9568845]
        ]

        var p3 = [[Double]](repeating: [0, 0, 0], count: 3)
        for r in 0..<3 {
            for col in 0..<3 {
                var sum = 0.0
                for k in 0..<3 {
                    sum += xyzToP3[r][k] * camToXYZ[k][col]
                }
                p3[r][col] = sum
            }
            // Row-normalize so white-balanced neutral [1, 1, 1] maps strictly to [1, 1, 1]
            let rowSum = p3[r][0] + p3[r][1] + p3[r][2]
            guard abs(rowSum) > 1e-4, rowSum.isFinite else { return nil }
            p3[r][0] /= rowSum
            p3[r][1] /= rowSum
            p3[r][2] /= rowSum
        }

        return (
            SIMD4<Float>(Float(p3[0][0]), Float(p3[0][1]), Float(p3[0][2]), 0.0),
            SIMD4<Float>(Float(p3[1][0]), Float(p3[1][1]), Float(p3[1][2]), 0.0),
            SIMD4<Float>(Float(p3[2][0]), Float(p3[2][1]), Float(p3[2][2]), 0.0)
        )
    }

    public static func extractBayerMetadata(
        from photo: AVCapturePhoto,
        evBias: Float,
        isFrontCamera: Bool
    ) -> AGBayerMetadata {
        var meta = AGBayerMetadata()
        meta.exposureBiasEV = evBias
        meta.isFrontCameraMirrored = isFrontCamera

        if let pb = photo.pixelBuffer {
            meta.cfaPattern = AGBayerCFAPattern.from(pixelFormat: CVPixelBufferGetPixelFormatType(pb))
        }

        let dict = photo.metadata
        meta.orientation = extractEXIFOrientation(from: dict, fallback: 6)

        if let dng = dict[kCGImagePropertyDNGDictionary as String] as? [String: Any] {
            if let blArray = dng[kCGImagePropertyDNGBlackLevel as String] as? [NSNumber], !blArray.isEmpty {
                let values = blArray.map(\.floatValue)
                let repeatDimensions = dng[kCGImagePropertyDNGBlackLevelRepeatDim as String] as? [NSNumber]
                if values.count >= 4,
                   let repeatDimensions,
                   repeatDimensions.count >= 2,
                   repeatDimensions[0].intValue == 2,
                   repeatDimensions[1].intValue == 2 {
                    meta.blackLevel = meta.cfaPattern.canonicalBlackLevels(fromRowMajor: Array(values.prefix(4)))
                } else {
                    // Non-2x2 or unspecified repeat geometry cannot be safely mapped to CFA channels.
                    // Use a neutral mean instead of assigning row/column values to the wrong colors.
                    let mean = values.reduce(0, +) / Float(values.count)
                    meta.blackLevel = SIMD4<Float>(mean, mean, mean, mean)
                }
            } else if let blSingle = dng[kCGImagePropertyDNGBlackLevel as String] as? NSNumber {
                let v = blSingle.floatValue
                meta.blackLevel = SIMD4<Float>(v, v, v, v)
            }

            if let wlArray = dng[kCGImagePropertyDNGWhiteLevel as String] as? [NSNumber], let first = wlArray.first {
                meta.whiteLevel = max(first.floatValue, 1023.0)
            } else if let wl = dng[kCGImagePropertyDNGWhiteLevel as String] as? NSNumber {
                meta.whiteLevel = max(wl.floatValue, 1023.0)
            }

            if let neutral = dng[kCGImagePropertyDNGAsShotNeutral as String] as? [NSNumber], neutral.count >= 3 {
                let rN = max(neutral[0].floatValue, 0.05)
                let gN = max(neutral[1].floatValue, 0.05)
                let bN = max(neutral[2].floatValue, 0.05)
                meta.wbGains = SIMD3<Float>(gN / rN, 1.0, gN / bN)
            }

            // Prefer D65 ColorMatrix2, fall back to ColorMatrix1
            let cmNums = (dng["ColorMatrix2"] as? [NSNumber])
                ?? (dng["ColorMatrix1"] as? [NSNumber])
            if let cmNums, cmNums.count >= 9,
               let rows = computeCameraToDisplayP3Matrix(fromDNGColorMatrix: cmNums.map(\.floatValue)) {
                meta.ccmRow0 = rows.row0
                meta.ccmRow1 = rows.row1
                meta.ccmRow2 = rows.row2
            }
        }

        return meta
    }
}
