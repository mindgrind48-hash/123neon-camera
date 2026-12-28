import Foundation
import AVFoundation
import CoreImage
import Vision

/// Preserved and hardened OPcamera HDR engine (multi-frame processed HEIF exposure fusion).
public final class AGHDRFusionEngine: @unchecked Sendable {
    public init() {}

    public func fuseHEIFBrackets(
        photos: [AVCapturePhoto],
        evBiases: [Float]
    ) throws -> (image: CIImage, metadata: [String: Any], referencePhoto: AVCapturePhoto) {
        guard !photos.isEmpty else {
            throw AGCaptureError.emptyFrameBuffer
        }

        return try autoreleasepool {
            var images: [(image: CIImage, ev: Float, metadata: [String: Any], photo: AVCapturePhoto)] = []
            for (idx, photo) in photos.enumerated() {
                guard let data = photo.fileDataRepresentation(),
                      let ci = CIImage(data: data, options: [.applyOrientationProperty: false]) else {
                    continue
                }
                let ev = idx < evBiases.count ? evBiases[idx] : 0.0
                images.append((ci, ev, photo.metadata, photo))
            }

            guard !images.isEmpty else {
                throw AGCaptureError.emptyFrameBuffer
            }

            let refEntry = images.min(by: { abs($0.ev) < abs($1.ev) }) ?? images[0]
            var result = refEntry.image
            let extent = refEntry.image.extent

            for entry in images where entry.ev != refEntry.ev {
                let aligned = align(floating: entry.image, to: refEntry.image).cropped(to: extent)

                if entry.ev < refEntry.ev {
                    let highlightMask = buildHighlightMask(from: refEntry.image)
                    result = aligned.applyingFilter("CIBlendWithMask", parameters: [
                        kCIInputBackgroundImageKey: result,
                        kCIInputMaskImageKey: highlightMask
                    ]).cropped(to: extent)
                } else {
                    let shadowMask = buildShadowMask(from: refEntry.image)
                    result = aligned.applyingFilter("CIBlendWithMask", parameters: [
                        kCIInputBackgroundImageKey: result,
                        kCIInputMaskImageKey: shadowMask
                    ]).cropped(to: extent)
                }
            }

            return (result, refEntry.metadata, refEntry.photo)
        }
    }

    private func align(floating: CIImage, to reference: CIImage) -> CIImage {
        let request = VNTranslationalImageRegistrationRequest(targetedCIImage: floating)
        let handler = VNImageRequestHandler(ciImage: reference, options: [:])
        do {
            try handler.perform([request])
            if let obs = request.results?.first as? VNImageTranslationAlignmentObservation {
                return floating.transformed(by: obs.alignmentTransform)
            }
        } catch {}
        return floating
    }

    private func buildHighlightMask(from image: CIImage) -> CIImage {
        let luma = image.applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: 0.0])
        let clamped = luma.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: 2.8, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 0, y: 2.8, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: 2.8, w: 0),
            "inputBiasVector": CIVector(x: -1.85, y: -1.85, z: -1.85, w: 0)
        ])
        return clamped.clampedToExtent().applyingGaussianBlur(sigma: 12.0).cropped(to: image.extent)
    }

    private func buildShadowMask(from image: CIImage) -> CIImage {
        let luma = image.applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: 0.0])
        let inverted = luma.applyingFilter("CIColorInvert")
        let weighted = inverted.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: 0.55, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 0, y: 0.55, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: 0.55, w: 0),
            "inputBiasVector": CIVector(x: -0.25, y: -0.25, z: -0.25, w: 0)
        ])
        return weighted.clampedToExtent().applyingGaussianBlur(sigma: 14.0).cropped(to: image.extent)
    }
}
