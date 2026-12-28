import Foundation
import AVFoundation
import CoreImage
import CoreGraphics
import ImageIO
import Vision

/// Zero-dependency Apple Native face-skin mask generator.
/// Fuses `AVSemanticSegmentationMatte` (.skin, .hair, .teeth) with Vision facial landmarks
/// so eyes, eyelashes, eyebrows, nostrils, lips, teeth, and hair are strictly excluded.
/// Because `VNImageRequestHandler(ciImage: image, orientation: orientation)` runs directly on
/// `image`, Vision's upright normalized coordinates map back to `image` pixel space via the
/// EXACT mathematical inverse `inverseOrientationPoint(_, orientation:)` for all 8 EXIF orientations
/// (both rear portraits and mirrored front selfies, with zero double-flip or opposite-side bugs).
public final class AGFaceMaskGenerator: @unchecked Sendable {

    public struct SemanticMattes: @unchecked Sendable {
        public let skinMatte: CIImage?
        public let hairMatte: CIImage?
        public let teethMatte: CIImage?

        public init(skinMatte: CIImage? = nil, hairMatte: CIImage? = nil, teethMatte: CIImage? = nil) {
            self.skinMatte = skinMatte
            self.hairMatte = hairMatte
            self.teethMatte = teethMatte
        }

        public static func from(photo: AVCapturePhoto) -> SemanticMattes {
            let skin = photo.semanticSegmentationMatte(for: .skin).map { CIImage(cvPixelBuffer: $0.mattingImage) }
            let hair = photo.semanticSegmentationMatte(for: .hair).map { CIImage(cvPixelBuffer: $0.mattingImage) }
            let teeth = photo.semanticSegmentationMatte(for: .teeth).map { CIImage(cvPixelBuffer: $0.mattingImage) }
            return SemanticMattes(skinMatte: skin, hairMatte: hair, teethMatte: teeth)
        }
    }

    public init() {}

    public func generatePackedMask(
        for image: CIImage,
        orientation: CGImagePropertyOrientation,
        mattes: SemanticMattes?,
        featherRadiusPx: Float
    ) -> CIImage? {
        return autoreleasepool {
            let extent = image.extent
            guard extent.width >= 32, extent.height >= 32 else { return nil }

            let maxEdge: CGFloat = 1024.0
            let scale = min(1.0, maxEdge / max(extent.width, extent.height))
            let maskW = max(Int((extent.width * scale).rounded()), 32)
            let maskH = max(Int((extent.height * scale).rounded()), 32)

            let landmarksRequest = VNDetectFaceLandmarksRequest()
            let handler = VNImageRequestHandler(ciImage: image, orientation: orientation, options: [:])
            do {
                try handler.perform([landmarksRequest])
            } catch {
                return nil
            }

            guard let faces = landmarksRequest.results, !faces.isEmpty else {
                return nil
            }

            guard let skinCtx = makeGrayscaleContext(width: maskW, height: maskH),
                  let underEyeCtx = makeGrayscaleContext(width: maskW, height: maskH),
                  let clarityCtx = makeGrayscaleContext(width: maskW, height: maskH) else {
                return nil
            }

            let canvasSize = CGSize(width: maskW, height: maskH)

            for face in faces {
                guard let landmarks = face.landmarks else { continue }
                let bbox = face.boundingBox

                // 1. Face skin silhouette + forehead extension built strictly in UPRIGHT normalized space
                if let contour = landmarks.faceContour {
                    let uprightContour = Self.uprightNormalizedPoints(contour.normalizedPoints, in: bbox)
                    let uprightWithForehead = Self.extendForeheadInUprightSpace(uprightContour)
                    let rawSkinPoly = Self.mapUprightToSensorCanvas(
                        uprightWithForehead,
                        canvasSize: canvasSize,
                        orientation: orientation
                    )
                    fillPolygon(in: skinCtx, points: rawSkinPoly, grayValue: 1.0)
                }

                // 2. Strictly EXCLUDE eyes, eyebrows, nostrils/nose crest, and lips from skin mask
                let excludedRegions: [(VNFaceLandmarkRegion2D?, CGFloat)] = [
                    (landmarks.leftEye, 1.38),
                    (landmarks.rightEye, 1.38),
                    (landmarks.leftEyebrow, 1.28),
                    (landmarks.rightEyebrow, 1.28),
                    (landmarks.outerLips, 1.18),
                    (landmarks.innerLips, 1.15),
                    (landmarks.nose, 0.95)
                ]

                for (region, expansion) in excludedRegions {
                    guard let region else { continue }
                    let uprightPts = Self.expandPolygon(
                        Self.uprightNormalizedPoints(region.normalizedPoints, in: bbox),
                        factor: expansion
                    )
                    let rawPts = Self.mapUprightToSensorCanvas(
                        uprightPts,
                        canvasSize: canvasSize,
                        orientation: orientation
                    )
                    fillPolygon(in: skinCtx, points: rawPts, grayValue: 0.0)
                }

                // 3. Under-eye shadow polygons built strictly BELOW eyes in UPRIGHT space, then mapped
                for eyeRegion in [landmarks.leftEye, landmarks.rightEye] {
                    guard let eyeRegion else { continue }
                    let uprightEye = Self.uprightNormalizedPoints(eyeRegion.normalizedPoints, in: bbox)
                    if let uprightUnder = Self.underEyePolygonInUprightSpace(from: uprightEye) {
                        let rawUnder = Self.mapUprightToSensorCanvas(
                            uprightUnder,
                            canvasSize: canvasSize,
                            orientation: orientation
                        )
                        let rawEyeExclude = Self.mapUprightToSensorCanvas(
                            Self.expandPolygon(uprightEye, factor: 1.15),
                            canvasSize: canvasSize,
                            orientation: orientation
                        )
                        fillPolygon(in: underEyeCtx, points: rawUnder, grayValue: 1.0)
                        fillPolygon(in: underEyeCtx, points: rawEyeExclude, grayValue: 0.0)
                    }
                }

                // 4. Eye + eyebrow micro-clarity mask
                for clarityRegion in [landmarks.leftEye, landmarks.rightEye, landmarks.leftEyebrow, landmarks.rightEyebrow] {
                    guard let clarityRegion else { continue }
                    let uprightClarity = Self.expandPolygon(
                        Self.uprightNormalizedPoints(clarityRegion.normalizedPoints, in: bbox),
                        factor: 1.12
                    )
                    let rawClarity = Self.mapUprightToSensorCanvas(
                        uprightClarity,
                        canvasSize: canvasSize,
                        orientation: orientation
                    )
                    fillPolygon(in: clarityCtx, points: rawClarity, grayValue: 1.0)
                }
            }

            guard let skinCG = skinCtx.makeImage(),
                  let underCG = underEyeCtx.makeImage(),
                  let clarityCG = clarityCtx.makeImage() else {
                return nil
            }

            var skinCI = CIImage(cgImage: skinCG)
            let underCI = CIImage(cgImage: underCG)
            let clarityCI = CIImage(cgImage: clarityCG)
            let maskExtent = skinCI.extent

            if let mattes {
                if let nativeSkin = mattes.skinMatte {
                    let resizedSkin = resize(nativeSkin, to: maskExtent)
                    skinCI = skinCI.applyingFilter("CIMultiplyCompositing", parameters: [
                        kCIInputBackgroundImageKey: resizedSkin
                    ]).cropped(to: maskExtent)
                }
                if let hair = mattes.hairMatte {
                    let invertedHair = resize(hair, to: maskExtent).applyingFilter("CIColorInvert")
                    skinCI = skinCI.applyingFilter("CIMultiplyCompositing", parameters: [
                        kCIInputBackgroundImageKey: invertedHair
                    ]).cropped(to: maskExtent)
                }
                if let teeth = mattes.teethMatte {
                    let invertedTeeth = resize(teeth, to: maskExtent).applyingFilter("CIColorInvert")
                    skinCI = skinCI.applyingFilter("CIMultiplyCompositing", parameters: [
                        kCIInputBackgroundImageKey: invertedTeeth
                    ]).cropped(to: maskExtent)
                }
            }

            let scaledFeather = max(Double(featherRadiusPx) * Double(scale), 1.5)
            let featheredSkin = skinCI.clampedToExtent().applyingGaussianBlur(sigma: scaledFeather).cropped(to: maskExtent)
            let featheredUnder = underCI.clampedToExtent().applyingGaussianBlur(sigma: scaledFeather * 1.4).cropped(to: maskExtent)
            let featheredClarity = clarityCI.clampedToExtent().applyingGaussianBlur(sigma: 1.5).cropped(to: maskExtent)

            let rChannel = featheredSkin.applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: 1, y: 0, z: 0, w: 0),
                "inputGVector": CIVector(x: 0, y: 0, z: 0, w: 0),
                "inputBVector": CIVector(x: 0, y: 0, z: 0, w: 0)
            ])
            let gChannel = featheredUnder.applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: 0, y: 0, z: 0, w: 0),
                "inputGVector": CIVector(x: 0, y: 1, z: 0, w: 0),
                "inputBVector": CIVector(x: 0, y: 0, z: 0, w: 0)
            ])
            let bChannel = featheredClarity.applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: 0, y: 0, z: 0, w: 0),
                "inputGVector": CIVector(x: 0, y: 0, z: 0, w: 0),
                "inputBVector": CIVector(x: 0, y: 0, z: 1, w: 0)
            ])

            let rg = rChannel.applyingFilter("CIAdditionCompositing", parameters: [kCIInputBackgroundImageKey: gChannel])
            let rgb = rg.applyingFilter("CIAdditionCompositing", parameters: [kCIInputBackgroundImageKey: bChannel])
            return rgb.cropped(to: maskExtent)
        }
    }

    // MARK: - Mathematically Verified Upright & Inverse-Orientation Geometry Helpers

    public static func uprightNormalizedPoints(_ points: [CGPoint], in boundingBox: CGRect) -> [CGPoint] {
        points.map { pt in
            CGPoint(
                x: boundingBox.origin.x + pt.x * boundingBox.size.width,
                y: boundingBox.origin.y + pt.y * boundingBox.size.height
            )
        }
    }

    public static func extendForeheadInUprightSpace(_ contour: [CGPoint]) -> [CGPoint] {
        guard contour.count >= 3, let first = contour.first, let last = contour.last else {
            return contour
        }
        let faceSpan = hypot(last.x - first.x, last.y - first.y)
        let midX = (first.x + last.x) * 0.5
        let topY = max(first.y, last.y) + faceSpan * 0.34
        var extended = contour
        extended.append(CGPoint(x: last.x, y: last.y + faceSpan * 0.22))
        extended.append(CGPoint(x: midX, y: topY))
        extended.append(CGPoint(x: first.x, y: first.y + faceSpan * 0.22))
        return extended
    }

    public static func underEyePolygonInUprightSpace(from eyePoints: [CGPoint]) -> [CGPoint]? {
        guard eyePoints.count >= 4 else { return nil }
        let xs = eyePoints.map(\.x)
        let ys = eyePoints.map(\.y)
        guard let minX = xs.min(), let maxX = xs.max(),
              let minY = ys.min(), let maxY = ys.max() else { return nil }
        let eyeW = max(maxX - minX, 0.004)
        let eyeH = max(maxY - minY, 0.002)
        let midX = (minX + maxX) * 0.5
        let topY = minY - eyeH * 0.15
        let botY = minY - eyeH * 1.45 - eyeW * 0.14
        return [
            CGPoint(x: minX - eyeW * 0.08, y: topY),
            CGPoint(x: maxX + eyeW * 0.08, y: topY),
            CGPoint(x: maxX - eyeW * 0.04, y: botY),
            CGPoint(x: midX, y: botY - eyeH * 0.25),
            CGPoint(x: minX + eyeW * 0.04, y: botY)
        ]
    }

    /// Forward `CGImagePropertyOrientation` transform from raw bottom-left normalized `(rx, ry)`
    /// to Vision upright bottom-left normalized `(ux, uy)`. Used to verify exact round-trip inverse in tests.
    public static func forwardOrientationPoint(
        _ raw: CGPoint,
        orientation: CGImagePropertyOrientation
    ) -> CGPoint {
        let rx = raw.x
        let ry = raw.y
        switch orientation {
        case .up:            return CGPoint(x: rx,       y: ry)
        case .upMirrored:    return CGPoint(x: 1.0 - rx, y: ry)
        case .down:          return CGPoint(x: 1.0 - rx, y: 1.0 - ry)
        case .downMirrored:  return CGPoint(x: rx,       y: 1.0 - ry)
        case .leftMirrored:  return CGPoint(x: 1.0 - ry, y: 1.0 - rx)
        case .right:         return CGPoint(x: ry,       y: 1.0 - rx)
        case .rightMirrored: return CGPoint(x: ry,       y: rx)
        case .left:          return CGPoint(x: 1.0 - ry, y: rx)
        @unknown default:    return CGPoint(x: rx,       y: ry)
        }
    }

    /// Exact inverse of `forwardOrientationPoint(_:orientation:)` for all 8 EXIF orientations.
    public static func inverseOrientationPoint(
        _ upright: CGPoint,
        orientation: CGImagePropertyOrientation
    ) -> CGPoint {
        let ux = upright.x
        let uy = upright.y
        switch orientation {
        case .up:            return CGPoint(x: ux,       y: uy)
        case .upMirrored:    return CGPoint(x: 1.0 - ux, y: uy)
        case .down:          return CGPoint(x: 1.0 - ux, y: 1.0 - uy)
        case .downMirrored:  return CGPoint(x: ux,       y: 1.0 - uy)
        case .leftMirrored:  return CGPoint(x: 1.0 - uy, y: 1.0 - ux)
        case .right:         return CGPoint(x: 1.0 - uy, y: ux)
        case .rightMirrored: return CGPoint(x: uy,       y: ux)
        case .left:          return CGPoint(x: uy,       y: 1.0 - ux)
        @unknown default:    return CGPoint(x: ux,       y: uy)
        }
    }

    /// Maps upright Vision normalized coordinates directly back to the raw `CIImage` sensor canvas.
    public static func mapUprightToSensorCanvas(
        _ uprightPoints: [CGPoint],
        canvasSize: CGSize,
        orientation: CGImagePropertyOrientation
    ) -> [CGPoint] {
        uprightPoints.map { pt in
            let rawNorm = inverseOrientationPoint(pt, orientation: orientation)
            return CGPoint(
                x: min(max(rawNorm.x, 0.0), 1.0) * canvasSize.width,
                y: min(max(rawNorm.y, 0.0), 1.0) * canvasSize.height
            )
        }
    }

    public static func expandPolygon(_ points: [CGPoint], factor: CGFloat) -> [CGPoint] {
        guard !points.isEmpty else { return [] }
        let cx = points.reduce(0.0) { $0 + $1.x } / CGFloat(points.count)
        let cy = points.reduce(0.0) { $0 + $1.y } / CGFloat(points.count)
        return points.map { pt in
            CGPoint(x: cx + (pt.x - cx) * factor, y: cy + (pt.y - cy) * factor)
        }
    }

    private func makeGrayscaleContext(width: Int, height: Int) -> CGContext? {
        let cs = CGColorSpaceCreateDeviceGray()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        ) else { return nil }
        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return ctx
    }

    private func fillPolygon(in ctx: CGContext, points: [CGPoint], grayValue: CGFloat) {
        guard points.count >= 3 else { return }
        ctx.saveGState()
        ctx.setFillColor(gray: grayValue, alpha: 1.0)
        ctx.beginPath()
        ctx.move(to: points[0])
        for pt in points.dropFirst() {
            ctx.addLine(to: pt)
        }
        ctx.closePath()
        ctx.fillPath()
        ctx.restoreGState()
    }

    private func resize(_ image: CIImage, to targetExtent: CGRect) -> CIImage {
        let sx = targetExtent.width / max(image.extent.width, 1.0)
        let sy = targetExtent.height / max(image.extent.height, 1.0)
        return image
            .transformed(by: CGAffineTransform(translationX: -image.extent.origin.x, y: -image.extent.origin.y))
            .transformed(by: CGAffineTransform(scaleX: sx, y: sy))
            .cropped(to: targetExtent)
    }
}
