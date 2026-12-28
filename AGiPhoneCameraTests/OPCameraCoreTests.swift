import XCTest
import CoreMedia
import ImageIO
@testable import AGiPhoneCamera

final class OPCameraCoreTests: XCTestCase {

    // MARK: - Bayer CFA, Threadgroup & Pyramid Math
    func testBayerCFAPhasesAreDistinct() {
        XCTAssertEqual(AGBayerCFAPattern.rggb.redPhase.x, 0)
        XCTAssertEqual(AGBayerCFAPattern.rggb.redPhase.y, 0)
        XCTAssertEqual(AGBayerCFAPattern.grbg.redPhase.x, 1)
        XCTAssertEqual(AGBayerCFAPattern.grbg.redPhase.y, 0)
        XCTAssertEqual(AGBayerCFAPattern.gbrg.redPhase.x, 0)
        XCTAssertEqual(AGBayerCFAPattern.gbrg.redPhase.y, 1)
        XCTAssertEqual(AGBayerCFAPattern.bggr.redPhase.x, 1)
        XCTAssertEqual(AGBayerCFAPattern.bggr.redPhase.y, 1)
    }

    func testAllBayerPatternsMapPixelsToCanonicalChannels() {
        let expected: [(AGBayerCFAPattern, [UInt32])] = [
            (.rggb, [0, 1, 2, 3]),
            (.grbg, [1, 0, 3, 2]),
            (.gbrg, [2, 3, 0, 1]),
            (.bggr, [3, 2, 1, 0])
        ]
        for (pattern, channels) in expected {
            let actual = [
                pattern.channelIndex(x: 0, y: 0),
                pattern.channelIndex(x: 1, y: 0),
                pattern.channelIndex(x: 0, y: 1),
                pattern.channelIndex(x: 1, y: 1)
            ]
            XCTAssertEqual(actual, channels)
        }
    }

    func testDNGBlackLevelsConvertFromRowMajorToCanonicalChannels() {
        let raw: [Float] = [10, 20, 30, 40]
        XCTAssertEqual(AGBayerCFAPattern.rggb.canonicalBlackLevels(fromRowMajor: raw), SIMD4<Float>(10, 20, 30, 40))
        XCTAssertEqual(AGBayerCFAPattern.grbg.canonicalBlackLevels(fromRowMajor: raw), SIMD4<Float>(20, 10, 40, 30))
        XCTAssertEqual(AGBayerCFAPattern.gbrg.canonicalBlackLevels(fromRowMajor: raw), SIMD4<Float>(30, 40, 10, 20))
        XCTAssertEqual(AGBayerCFAPattern.bggr.canonicalBlackLevels(fromRowMajor: raw), SIMD4<Float>(40, 30, 20, 10))
    }

    func testNonMultipleOf16ThreadgroupBoundsCoverFullImage() {
        let tg = AGPhotonBayerMetalProcessor.threadgroups(width: 4033, height: 3025, tileW: 16, tileH: 16)
        XCTAssertGreaterThanOrEqual(tg.grid.width * tg.group.width, 4033)
        XCTAssertGreaterThanOrEqual(tg.grid.height * tg.group.height, 3025)
    }

    func testPyramidDimensionsShrinkSafely() {
        let dims = AGPhotonBayerMetalProcessor.pyramidDimensions(baseWidth: 2016, baseHeight: 1512, levels: 3)
        XCTAssertEqual(dims.count, 3)
        XCTAssertEqual(dims[0].width, 2016)
        XCTAssertEqual(dims[1].width, 1008)
        XCTAssertEqual(dims[2].width, 504)
    }

    func testUnscaledClipGuardRejectsClippedPlusEVHighlights() {
        // +1.5 EV frame -> exposureScale = 2^(-1.5) ≈ 0.3535.
        // A sensor-clipped pixel (raw = 0.99) scales to ~0.350, which MUST still be rejected!
        let scale = powf(2.0, -1.5)
        let clippedScaled = 0.99 * scale
        XCTAssertTrue(
            AGPhotonBayerMetalProcessor.shouldRejectClippedAlternate(
                altScaledValue: clippedScaled,
                exposureScale: scale,
                refValue: 0.40
            )
        )
        // Non-clipped shadow pixel (raw = 0.50) must be ACCEPTED
        XCTAssertFalse(
            AGPhotonBayerMetalProcessor.shouldRejectClippedAlternate(
                altScaledValue: 0.50 * scale,
                exposureScale: scale,
                refValue: 0.18
            )
        )
    }

    func testDNGColorMatrixInversionPreservesNeutralWhiteInDisplayP3() {
        // Typical iPhone D65 XYZ->Camera ColorMatrix2
        let sampleCM2: [Float] = [
            0.98, -0.32, -0.08,
           -0.38,  1.18,  0.22,
           -0.06,  0.19,  0.71
        ]
        guard let ccm = AGPhotonHDRFusionEngine.computeCameraToDisplayP3Matrix(fromDNGColorMatrix: sampleCM2) else {
            XCTFail("Expected valid Camera->Display P3 matrix")
            return
        }
        // Row-normalized CCM must map neutral [1,1,1] -> [1,1,1]
        XCTAssertEqual(ccm.row0.x + ccm.row0.y + ccm.row0.z, 1.0, accuracy: 0.001)
        XCTAssertEqual(ccm.row1.x + ccm.row1.y + ccm.row1.z, 1.0, accuracy: 0.001)
        XCTAssertEqual(ccm.row2.x + ccm.row2.y + ccm.row2.z, 1.0, accuracy: 0.001)
    }

    // MARK: - Bracket Clamping, Gyro & Dimension Clamping
    func testBracketClampingRespectsHardwareAndThermalCaps() {
        var caps = AGDeviceCapabilities()
        caps.maxBracketedPhotoCount = 4

        XCTAssertEqual(caps.clampedBracketCount(4, thermalLevel: .nominal), 4)
        XCTAssertEqual(caps.clampedBracketCount(4, thermalLevel: .fair), 3)
        XCTAssertEqual(caps.clampedBracketCount(4, thermalLevel: .serious), 2)
        XCTAssertEqual(caps.clampedBracketCount(4, thermalLevel: .critical), 1)

        caps.maxBracketedPhotoCount = 3
        XCTAssertEqual(caps.clampedBracketCount(5, thermalLevel: .nominal), 3)
    }

    func testMotionReferenceFramePrefersLowGyroAndBaseEV() {
        let idx = AGMotionStabilityMonitor.selectReferenceFrameIndex(
            gyroRates: [0.95, 0.08, 0.12, 0.40],
            evBiases: [-2.0, 0.0, 0.0, 1.5],
            maxAcceptableGyro: 0.85
        )
        XCTAssertEqual(idx, 1)
    }

    func testVariableApertureClampingAndFixedFallback() {
        var pro18 = AGDeviceCapabilities()
        pro18.supportsVariableAperture = true
        pro18.minAperture = 1.48
        pro18.maxAperture = 4.0
        pro18.currentAperture = 1.78

        XCTAssertEqual(pro18.clampedAperture(1.20), 1.48, accuracy: 0.001)
        XCTAssertEqual(pro18.clampedAperture(2.80), 2.80, accuracy: 0.001)
        XCTAssertEqual(pro18.clampedAperture(8.00), 4.00, accuracy: 0.001)

        var fixedPhone = AGDeviceCapabilities()
        fixedPhone.supportsVariableAperture = false
        fixedPhone.currentAperture = 1.78
        XCTAssertEqual(fixedPhone.clampedAperture(4.0), 1.78, accuracy: 0.001)
    }

    func testResolutionNegotiationAndOutputMaxClamping() {
        let dims = [
            CMVideoDimensions(width: 8064, height: 6048),
            CMVideoDimensions(width: 5712, height: 4284),
            CMVideoDimensions(width: 4032, height: 3024)
        ]
        let max48 = AGiOS27HardwareBridge.bestPhotoDimensions(from: dims, maxMegapixels: nil)
        XCTAssertEqual(max48.width, 8064)

        let cap24 = AGiOS27HardwareBridge.bestPhotoDimensions(from: dims, maxMegapixels: 24.5)
        XCTAssertEqual(cap24.width, 5712)

        // Clamping 48MP against a 12MP photoOutput.maxPhotoDimensions must NEVER exceed 12MP
        let clamped = AGiOS27HardwareBridge.clampDimensions(
            max48,
            toOutputMax: CMVideoDimensions(width: 4032, height: 3024),
            supported: dims
        )
        XCTAssertEqual(clamped.width, 4032)
        XCTAssertEqual(clamped.height, 3024)
    }

    func testEXIFOrientationExtractionHandlesNSNumber() {
        let dictNS: [String: Any] = [kCGImagePropertyOrientation as String: NSNumber(value: 8)]
        XCTAssertEqual(AGPhotonHDRFusionEngine.extractEXIFOrientation(from: dictNS), 8)

        let dictInvalid: [String: Any] = [kCGImagePropertyOrientation as String: NSNumber(value: 99)]
        XCTAssertEqual(AGPhotonHDRFusionEngine.extractEXIFOrientation(from: dictInvalid, fallback: 6), 6)
    }

    // MARK: - GCam Face Retouching & Exact 8-Orientation Inverse Mapping
    func testFaceRetouchParametersStayWithinNaturalBounds() {
        let cfg = OPCameraTuningConfig.default.faceRetouch
        let off = cfg.parameters(for: .off)
        let subtle = cfg.parameters(for: .subtle)
        let smooth = cfg.parameters(for: .smooth)

        XCTAssertEqual(off.opacity, 0.0)
        XCTAssertGreaterThan(subtle.opacity, 0.15)
        XCTAssertLessThan(subtle.opacity, smooth.opacity)
        XCTAssertLessThanOrEqual(smooth.opacity, 0.75)
        XCTAssertGreaterThanOrEqual(cfg.poreRetentionFloor, 0.45)
    }

    func testInverseOrientationPortraitRightMatchesSensorTopLeft() {
        // Standard iPhone portrait rear photo (.right = EXIF 6):
        // Upright top-right (ux=1, uy=1) corresponds to raw sensor top-left (rx=0, ry=1)
        let rawTopRight = AGFaceMaskGenerator.inverseOrientationPoint(CGPoint(x: 1.0, y: 1.0), orientation: .right)
        XCTAssertEqual(rawTopRight.x, 0.0, accuracy: 0.0001)
        XCTAssertEqual(rawTopRight.y, 1.0, accuracy: 0.0001)

        // Upright bottom-left (ux=0, uy=0) corresponds to raw sensor bottom-right (rx=1, ry=0)
        let rawBotLeft = AGFaceMaskGenerator.inverseOrientationPoint(CGPoint(x: 0.0, y: 0.0), orientation: .right)
        XCTAssertEqual(rawBotLeft.x, 1.0, accuracy: 0.0001)
        XCTAssertEqual(rawBotLeft.y, 0.0, accuracy: 0.0001)
    }

    func testAllEightEXIFOrientationsRoundTripExactlyBetweenRawAndVisionUpright() {
        let allOrientations: [CGImagePropertyOrientation] = [
            .up, .upMirrored, .down, .downMirrored, .leftMirrored, .right, .rightMirrored, .left
        ]
        let sampleRawPoints = [
            CGPoint(x: 0.15, y: 0.25),
            CGPoint(x: 0.82, y: 0.31),
            CGPoint(x: 0.40, y: 0.90)
        ]
        for orient in allOrientations {
            for rawPt in sampleRawPoints {
                let upright = AGFaceMaskGenerator.forwardOrientationPoint(rawPt, orientation: orient)
                let recovered = AGFaceMaskGenerator.inverseOrientationPoint(upright, orientation: orient)
                XCTAssertEqual(recovered.x, rawPt.x, accuracy: 0.0001, "X mismatch for orientation \(orient.rawValue)")
                XCTAssertEqual(recovered.y, rawPt.y, accuracy: 0.0001, "Y mismatch for orientation \(orient.rawValue)")
            }
        }
    }

    func testMirroredSelfieCanvasMappingMatchesVisionDirectlyWithoutDoubleFlip() {
        // When Vision runs on an already-mirrored selfie with .upMirrored, mapping back to canvas is exact inverse
        let mapped = AGFaceMaskGenerator.mapUprightToSensorCanvas(
            [CGPoint(x: 0.25, y: 0.60)],
            canvasSize: CGSize(width: 100, height: 100),
            orientation: .upMirrored
        )
        XCTAssertEqual(mapped[0].x, 75.0, accuracy: 0.01)
        XCTAssertEqual(mapped[0].y, 60.0, accuracy: 0.01)
    }

    func testUprightForeheadAndUnderEyeGeometryDirections() {
        let eye = [
            CGPoint(x: 0.35, y: 0.60),
            CGPoint(x: 0.45, y: 0.60),
            CGPoint(x: 0.45, y: 0.63),
            CGPoint(x: 0.35, y: 0.63)
        ]
        guard let under = AGFaceMaskGenerator.underEyePolygonInUprightSpace(from: eye) else {
            XCTFail("Expected under-eye polygon")
            return
        }
        // Every point of under-eye polygon must be strictly BELOW eye minY (0.60) in upright space
        XCTAssertTrue(under.allSatisfy { $0.y < 0.60 })

        let jaw = [CGPoint(x: 0.30, y: 0.60), CGPoint(x: 0.50, y: 0.30), CGPoint(x: 0.70, y: 0.60)]
        let withForehead = AGFaceMaskGenerator.extendForeheadInUprightSpace(jaw)
        let maxY = withForehead.map(\.y).max() ?? 0
        XCTAssertGreaterThan(maxY, 0.70)
    }

    func testCaptureStateBusyTransitions() {
        XCTAssertFalse(AGCaptureState.idle.isBusy)
        XCTAssertTrue(AGCaptureState.capturing(mode: .photonHDR, progress: 0.5).isBusy)
        XCTAssertTrue(AGCaptureState.processing(mode: .photonHDR, stage: "Merging").isBusy)
        XCTAssertFalse(AGCaptureState.failed("Error").isBusy)
    }
}
