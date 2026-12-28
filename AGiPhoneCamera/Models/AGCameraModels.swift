import Foundation
import AVFoundation
import CoreMedia
import CoreImage

// MARK: - Concurrency Ownership Box
/// Explicit ownership-transfer wrapper for non-Sendable Apple media objects moved cleanly across queues.
public struct AGUnsafeSendableBox<Value>: @unchecked Sendable {
    public let value: Value
    public init(_ value: Value) {
        self.value = value
    }
}

// MARK: - Capture Modes
public enum AGCaptureMode: String, CaseIterable, Identifiable, Sendable, Codable {
    case appleNative = "Apple Native"
    case opcameraHDR = "OPcamera HDR"
    case photonHDR = "Photon HDR"

    public var id: String { rawValue }

    public var shortLabel: String {
        switch self {
        case .appleNative: return "NATIVE"
        case .opcameraHDR: return "OP HDR"
        case .photonHDR: return "PHOTON RAW"
        }
    }
}

// MARK: - GCam-Style Face Retouch Mode
public enum AGFaceRetouchMode: String, CaseIterable, Identifiable, Sendable, Codable {
    case off = "Off"
    case subtle = "Subtle"
    case smooth = "Smooth"

    public var id: String { rawValue }
}

// MARK: - Pro Fusion Lenses (iPhone 18 Pro Max & Earlier Dynamic Mapping)
public enum AGProLensOption: String, CaseIterable, Identifiable, Sendable {
    case ultraWide05x = "0.5x"
    case main1x = "1x"
    case crop2x = "2x"
    case tele4x = "4x"
    case crop8x = "8x"

    public var id: String { rawValue }

    public var focalLengthMM: Int {
        switch self {
        case .ultraWide05x: return 13
        case .main1x: return 24
        case .crop2x: return 48
        case .tele4x: return 100
        case .crop8x: return 200
        }
    }

    /// Logical zoom multiplier relative to 1x Main (24mm).
    public var relativeMultiplier: CGFloat {
        switch self {
        case .ultraWide05x: return 0.5
        case .main1x: return 1.0
        case .crop2x: return 2.0
        case .tele4x: return 4.0
        case .crop8x: return 8.0
        }
    }
}

// MARK: - Variable Aperture Presets (iPhone 18 Pro / 18 Pro Max Hardware-Gated)
public enum AGAperturePreset: Equatable, Hashable, Sendable, Identifiable {
    case auto
    case f148
    case f18
    case f28
    case f40
    case custom(Float)

    public static let standardPresets: [AGAperturePreset] = [.auto, .f148, .f18, .f28, .f40]

    public var id: String { label }

    public var fNumber: Float? {
        switch self {
        case .auto: return nil
        case .f148: return 1.48
        case .f18: return 1.8
        case .f28: return 2.8
        case .f40: return 4.0
        case .custom(let v): return v
        }
    }

    public var label: String {
        switch self {
        case .auto: return "Auto"
        case .f148: return "ƒ/1.48"
        case .f18: return "ƒ/1.8"
        case .f28: return "ƒ/2.8"
        case .f40: return "ƒ/4.0"
        case .custom(let v): return String(format: "ƒ/%.2f", v)
        }
    }
}

// MARK: - White Balance Presets
public enum AGWhiteBalancePreset: Equatable, Hashable, Sendable, Identifiable {
    case auto
    case daylight
    case cloudy
    case tungsten
    case fluorescent
    case custom(kelvin: Float, tint: Float)

    public static let quickPresets: [AGWhiteBalancePreset] = [
        .auto, .daylight, .cloudy, .tungsten, .fluorescent
    ]

    public var id: String { label }

    public var label: String {
        switch self {
        case .auto: return "AWB"
        case .daylight: return "5500K"
        case .cloudy: return "6500K"
        case .tungsten: return "3200K"
        case .fluorescent: return "4200K"
        case .custom(let k, _): return "\(Int(k))K"
        }
    }

    public var temperatureAndTint: (kelvin: Float, tint: Float)? {
        switch self {
        case .auto: return nil
        case .daylight: return (5500, 0)
        case .cloudy: return (6500, 8)
        case .tungsten: return (3200, 0)
        case .fluorescent: return (4200, 12)
        case .custom(let k, let t): return (k, t)
        }
    }
}

// MARK: - Pro Manual Settings Snapshot
public struct AGProManualSettings: Sendable, Equatable {
    public var aperture: AGAperturePreset = .auto
    public var isManualExposure: Bool = false
    /// Shutter duration in seconds (e.g., 1/120 = 0.00833).
    public var shutterDurationSeconds: Double = 1.0 / 120.0
    public var iso: Float = 100.0
    public var exposureBiasEV: Float = 0.0
    public var whiteBalance: AGWhiteBalancePreset = .auto
    public var prefer48MPWhenSupported: Bool = true
    public var isLensLocked: Bool = false
    public var isSubjectTrackingEnabled: Bool = true
    public var showLiveHistogram: Bool = true

    public init() {}
}

// MARK: - Runtime Hardware Capabilities (Zero Hardcoding)
public struct AGDeviceCapabilities: Sendable, Equatable {
    public var supportsBayerRAW: Bool = false
    public var preferredBayerRAWPixelFormat: OSType? = nil
    public var maxBracketedPhotoCount: Int = 1
    public var supportsBracketLensStabilization: Bool = false
    public var supportsResponsiveCapture: Bool = false
    public var supportsVariableAperture: Bool = false
    public var minAperture: Float = 1.78
    public var maxAperture: Float = 1.78
    public var currentAperture: Float = 1.78
    public var maxSupportedPhotoWidth: Int32 = 4032
    public var maxSupportedPhotoHeight: Int32 = 3024
    public var maxSafeMultiFrameRawWidth: Int32 = 4032
    public var maxSafeMultiFrameRawHeight: Int32 = 3024
    public var supports48MP: Bool = false
    public var supports24MP: Bool = false
    public var supportsLensLockAPI: Bool = false
    public var supportsSubjectTrackingAPI: Bool = false
    public var supportsSemanticSkinMatte: Bool = false
    public var availableLenses: [AGProLensOption] = [.main1x, .crop2x]
    public var minISO: Float = 32
    public var maxISO: Float = 3200
    public var minExposureDurationSec: Double = 1.0 / 8000.0
    public var maxExposureDurationSec: Double = 1.0
    public var minExposureBias: Float = -3.0
    public var maxExposureBias: Float = 3.0

    public init() {}

    public func clampedAperture(_ requested: Float) -> Float {
        guard supportsVariableAperture, maxAperture > minAperture else {
            return currentAperture
        }
        return min(max(requested, minAperture), maxAperture)
    }

    public func clampedBracketCount(_ requested: Int, thermalLevel: AGThermalThrottleLevel) -> Int {
        let thermalCap: Int
        switch thermalLevel {
        case .nominal: thermalCap = requested
        case .fair: thermalCap = min(requested, 3)
        case .serious: thermalCap = min(requested, 2)
        case .critical: thermalCap = 1
        }
        return max(1, min(thermalCap, maxBracketedPhotoCount))
    }
}

// MARK: - Thermal Throttling Level
public enum AGThermalThrottleLevel: Int, Sendable, Comparable {
    case nominal = 0
    case fair = 1
    case serious = 2
    case critical = 3

    public static func < (lhs: AGThermalThrottleLevel, rhs: AGThermalThrottleLevel) -> Bool {
        lhs.rawValue < rhs.rawValue
    }

    public var label: String {
        switch self {
        case .nominal: return "Nominal"
        case .fair: return "Warm"
        case .serious: return "Hot (Throttled)"
        case .critical: return "Critical Thermal"
        }
    }
}

// MARK: - Capture Lifecycle State Machine
public enum AGCaptureState: Sendable, Equatable {
    case idle
    case capturing(mode: AGCaptureMode, progress: Double)
    case processing(mode: AGCaptureMode, stage: String)
    case failed(String)

    public var isBusy: Bool {
        switch self {
        case .capturing, .processing: return true
        case .idle, .failed: return false
        }
    }
}

// MARK: - Live Histogram Payload
public struct AGHistogramData: Sendable, Equatable {
    public static let empty = AGHistogramData(
        lumaBins: Array(repeating: 0, count: 64),
        redBins: Array(repeating: 0, count: 64),
        greenBins: Array(repeating: 0, count: 64),
        blueBins: Array(repeating: 0, count: 64),
        isHighlightClipped: false,
        isShadowClipped: false
    )

    public let lumaBins: [Float]
    public let redBins: [Float]
    public let greenBins: [Float]
    public let blueBins: [Float]
    public let isHighlightClipped: Bool
    public let isShadowClipped: Bool

    public init(
        lumaBins: [Float],
        redBins: [Float],
        greenBins: [Float],
        blueBins: [Float],
        isHighlightClipped: Bool,
        isShadowClipped: Bool
    ) {
        self.lumaBins = lumaBins
        self.redBins = redBins
        self.greenBins = greenBins
        self.blueBins = blueBins
        self.isHighlightClipped = isHighlightClipped
        self.isShadowClipped = isShadowClipped
    }
}

// MARK: - Bayer CFA Pattern & Metadata
public enum AGBayerCFAPattern: UInt32, Sendable, Equatable {
    case rggb = 0
    case grbg = 1
    case gbrg = 2
    case bggr = 3

    /// Determines CFA pattern from CoreVideo Bayer pixel format OSType.
    public static func from(pixelFormat: OSType) -> AGBayerCFAPattern {
        switch pixelFormat {
        case kCVPixelFormatType_14Bayer_RGGB: return .rggb
        case kCVPixelFormatType_14Bayer_GRBG: return .grbg
        case kCVPixelFormatType_14Bayer_GBRG: return .gbrg
        case kCVPixelFormatType_14Bayer_BGGR: return .bggr
        default: return .rggb
        }
    }

    /// Maps a pixel position in the 2x2 CFA cell to canonical channel indices:
    /// 0 = Red, 1 = Green on the red row, 2 = Green on the blue row, 3 = Blue.
    public func channelIndex(x: Int, y: Int) -> UInt32 {
        let position = ((y & 1) << 1) | (x & 1)
        let channelIndices: [UInt32]
        switch self {
        case .rggb:
            channelIndices = [0, 1, 2, 3]
        case .grbg:
            channelIndices = [1, 0, 3, 2]
        case .gbrg:
            channelIndices = [2, 3, 0, 1]
        case .bggr:
            channelIndices = [3, 2, 1, 0]
        }
        return channelIndices[position]
    }

    /// Converts DNG's row-column 2x2 BlackLevel order to canonical (R, Gr, Gb, B).
    /// The caller must only use this for a verified 2x2 repeat dimension.
    public func canonicalBlackLevels(fromRowMajor levels: [Float]) -> SIMD4<Float> {
        let fallback = levels.first ?? 0
        let b0 = levels.indices.contains(0) ? levels[0] : fallback
        let b1 = levels.indices.contains(1) ? levels[1] : fallback
        let b2 = levels.indices.contains(2) ? levels[2] : fallback
        let b3 = levels.indices.contains(3) ? levels[3] : fallback
        switch self {
        case .rggb: return SIMD4<Float>(b0, b1, b2, b3)
        case .grbg: return SIMD4<Float>(b1, b0, b3, b2)
        case .gbrg: return SIMD4<Float>(b2, b3, b0, b1)
        case .bggr: return SIMD4<Float>(b3, b2, b1, b0)
        }
    }

    /// Returns phase (xOffset, yOffset) for Red pixel inside a 2x2 Bayer cell.
    public var redPhase: (x: Int, y: Int) {
        switch self {
        case .rggb: return (0, 0)
        case .grbg: return (1, 0)
        case .gbrg: return (0, 1)
        case .bggr: return (1, 1)
        }
    }
}

public struct AGBayerMetadata: Sendable, Equatable {
    public var cfaPattern: AGBayerCFAPattern
    public var blackLevel: SIMD4<Float>
    public var whiteLevel: Float
    public var wbGains: SIMD3<Float>
    public var ccmRow0: SIMD4<Float>
    public var ccmRow1: SIMD4<Float>
    public var ccmRow2: SIMD4<Float>
    public var exposureBiasEV: Float
    public var orientation: UInt32
    public var isFrontCameraMirrored: Bool

    public init(
        cfaPattern: AGBayerCFAPattern = .rggb,
        blackLevel: SIMD4<Float> = SIMD4<Float>(528, 528, 528, 528),
        whiteLevel: Float = 16383.0,
        wbGains: SIMD3<Float> = SIMD3<Float>(1.85, 1.0, 1.55),
        ccmRow0: SIMD4<Float> = SIMD4<Float>(1.65, -0.52, -0.13, 0.0),
        ccmRow1: SIMD4<Float> = SIMD4<Float>(-0.22, 1.38, -0.16, 0.0),
        ccmRow2: SIMD4<Float> = SIMD4<Float>(0.02, -0.45, 1.43, 0.0),
        exposureBiasEV: Float = 0.0,
        orientation: UInt32 = 6,
        isFrontCameraMirrored: Bool = false
    ) {
        self.cfaPattern = cfaPattern
        self.blackLevel = blackLevel
        self.whiteLevel = max(whiteLevel, 1023.0)
        self.wbGains = wbGains
        self.ccmRow0 = ccmRow0
        self.ccmRow1 = ccmRow1
        self.ccmRow2 = ccmRow2
        self.exposureBiasEV = exposureBiasEV
        self.orientation = orientation
        self.isFrontCameraMirrored = isFrontCameraMirrored
    }
}

// MARK: - Capture Errors
public enum AGCaptureError: Error, LocalizedError, Sendable {
    case cameraUnavailable
    case captureAlreadyInProgress
    case bayerRAWUnsupported
    case metalUnavailable
    case shaderPipelineFailed(String)
    case emptyFrameBuffer
    case watchdogTimedOut
    case hardwareCostExceeded(Float)
    case saveFailed(String)
    case underlying(String)

    public var errorDescription: String? {
        switch self {
        case .cameraUnavailable: return "Camera device is currently unavailable."
        case .captureAlreadyInProgress: return "A capture is already in progress."
        case .bayerRAWUnsupported: return "Bayer RAW bracketed capture is not supported on this lens/format."
        case .metalUnavailable: return "Metal GPU device could not be initialized."
        case .shaderPipelineFailed(let msg): return "Metal shader pipeline failed: \(msg)"
        case .emptyFrameBuffer: return "No valid image frames were captured."
        case .watchdogTimedOut: return "Capture timed out and was safely reset."
        case .hardwareCostExceeded(let cost): return String(format: "Session hardware cost %.2f exceeded 1.0 limit.", cost)
        case .saveFailed(let msg): return "Failed to save photo: \(msg)"
        case .underlying(let msg): return msg
        }
    }
}
