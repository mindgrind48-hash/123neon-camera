import Foundation
import CoreImage
import Photos
import ImageIO
import UniformTypeIdentifiers
import UIKit

/// Preserves exact EXIF, GPS, orientation, lens metadata, and Display P3 ICC profiles when saving
/// HEIF/JPEG photos to the Photos Library.
public final class AGPhotoLibrarySaver: @unchecked Sendable {
    public struct EncodedPhoto: Sendable {
        public let data: Data
        public let uti: UTType

        public init(data: Data, uti: UTType) {
            self.data = data
            self.uti = uti
        }
    }

    private let ciContext: CIContext

    public init() {
        let p3 = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
        let opts: [CIContextOption: Any] = [
            .cacheIntermediates: false,
            .workingColorSpace: p3,
            .workingFormat: CIFormat.RGBAh
        ]
        if let device = MTLCreateSystemDefaultDevice() {
            self.ciContext = CIContext(mtlDevice: device, options: opts)
        } else {
            self.ciContext = CIContext(options: opts)
        }
    }

    /// Encodes `image` to Display P3 HEIF (or JPEG fallback) with exact matched UTType and full EXIF/GPS/orientation.
    public func encodePhotoData(
        image: CIImage,
        metadata: [String: Any],
        quality: CGFloat = 0.94
    ) throws -> EncodedPhoto {
        return try autoreleasepool {
            let p3 = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
            var finalProps = metadata
            finalProps[kCGImageDestinationLossyCompressionQuality as String] = quality

            let taggedImage = image.settingProperties(finalProps)
            let qualityKey = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
            let options: [CIImageRepresentationOption: Any] = [
                qualityKey: quality
            ]

            if let heifData = ciContext.heifRepresentation(
                of: taggedImage,
                format: .RGBA8,
                colorSpace: p3,
                options: options
            ) {
                return EncodedPhoto(data: heifData, uti: .heic)
            }

            if let jpegData = ciContext.jpegRepresentation(
                of: taggedImage,
                colorSpace: p3,
                options: options
            ) {
                return EncodedPhoto(data: jpegData, uti: .jpeg)
            }

            throw AGCaptureError.saveFailed("Core Image failed to encode Display P3 HEIF/JPEG data.")
        }
    }

    public func saveToPhotoLibrary(imageData: Data, uti: UTType) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw AGCaptureError.saveFailed("Photo Library add permission denied.")
        }

        try await PHPhotoLibrary.shared().performChanges {
            let request = PHAssetCreationRequest.forAsset()
            let resourceOpts = PHAssetResourceCreationOptions()
            resourceOpts.uniformTypeIdentifier = uti.identifier
            request.addResource(with: .photo, data: imageData, options: resourceOpts)
        }
    }

    public func makePreviewThumbnail(from image: CIImage, maxDimension: CGFloat = 180) -> UIImage? {
        let extent = image.extent
        guard extent.width > 0, extent.height > 0 else { return nil }
        let scale = min(1.0, maxDimension / max(extent.width, extent.height))
        let scaled = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        guard let cg = ciContext.createCGImage(scaled, from: scaled.extent) else { return nil }
        return UIImage(cgImage: cg)
    }
}
