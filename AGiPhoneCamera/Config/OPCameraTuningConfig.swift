import Foundation
import CoreGraphics

/// Centralized hardware-calibration and computational photography tuning parameters.
/// Adjust values here after on-device shooting tests without touching shader or engine logic.
public struct OPCameraTuningConfig: Sendable, Equatable {
    public static let `default` = OPCameraTuningConfig()

    // MARK: - Photon HDR (Bayer RAW Multi-Frame Pipeline)
    public struct PhotonHDR: Sendable, Equatable {
        /// Maximum Bayer RAW bracket frames requested under nominal thermal state.
        public var nominalBracketCount: Int = 4
        /// Reduced bracket count under fair/serious thermal state.
        public var fairThermalBracketCount: Int = 3
        /// Fallback bracket count under critical thermal pressure.
        public var criticalThermalBracketCount: Int = 2
        /// Maximum megapixel cap for multi-frame Bayer RAW brackets (24MP protects against Jetsam OOM).
        public var maxMultiFrameRawMegapixels: Double = 24.5
        /// EV bracket offsets used for 4-frame capture (underexposed sky, base, second base, shadow lift).
        public var evBracketOffsets4: [Float] = [-2.0, 0.0, 0.0, 1.5]
        /// EV bracket offsets used for 3-frame capture.
        public var evBracketOffsets3: [Float] = [-1.8, 0.0, 1.2]
        /// EV bracket offsets used for 2-frame capture.
        public var evBracketOffsets2: [Float] = [-1.5, 0.5]
        /// Alignment tile dimension in Bayer-pair units (16 = 32x32 Bayer pixels).
        public var alignmentTileSize: Int = 16
        /// Search radius in pixels per pyramid level.
        public var alignmentSearchRadius: Int = 4
        /// Number of coarse-to-fine pyramid levels (3 levels covers ~28 px displacement cleanly).
        public var pyramidLevels: Int = 3
        /// Maximum gyro rotation rate (rad/s) tolerated before down-weighting a frame.
        public var maxAcceptableGyroRadPerSec: Double = 0.85
        /// Robust temporal merge ghost rejection threshold (smaller = stricter anti-ghosting).
        public var ghostRejectionStrength: Float = 0.085
        /// Estimated read/shot noise floor used in robust Bayer merging.
        public var noiseFloor: Float = 0.0025
        /// Edge-aware luma denoising strength (0.0 - 1.0).
        public var lumaDenoiseStrength: Float = 0.28
        /// Edge-aware chroma denoising strength (0.0 - 1.0).
        public var chromaDenoiseStrength: Float = 0.58
        /// Highlight recovery blend weight from underexposed bracket.
        public var highlightRecoveryWeight: Float = 0.82
        /// Shadow lift strength from brighter exposures (natural, non-artificial HDR).
        public var shadowLiftStrength: Float = 0.34
        /// Natural local contrast boost.
        public var localContrast: Float = 0.14
        /// Filmic highlight shoulder rolloff (higher = smoother bright sky rolloff).
        public var highlightRolloff: Float = 1.35
        /// Natural micro-detail sharpening amount (0.0 - 1.0).
        public var detailSharpening: Float = 0.24
        /// Saturation multiplier (1.0 = neutral).
        public var saturation: Float = 1.04
        /// Hot-pixel threshold relative to neighborhood maximum.
        public var hotPixelThreshold: Float = 0.12

        public init() {}

        public func bracketOffsets(for count: Int) -> [Float] {
            switch count {
            case ...1:
                return [0.0]
            case 2:
                return evBracketOffsets2
            case 3:
                return evBracketOffsets3
            default:
                if count == 4 { return evBracketOffsets4 }
                return (0..<count).map { idx in
                    let t = Float(idx) / Float(max(count - 1, 1))
                    return -2.0 + t * 3.5
                }
            }
        }
    }

    // MARK: - GCam-Style Natural Face Retouching
    public struct FaceRetouch: Sendable, Equatable {
        /// Subtle mode (Pixel default aesthetic): keeps natural pores, softens blotchiness lightly.
        public var subtleOpacity: Float = 0.28
        public var subtleUnderEyeLift: Float = 0.10
        public var subtleEyeBrowClarity: Float = 0.11

        /// Smooth mode: stronger blotchiness smoothing with strict pore-preservation floor.
        public var smoothOpacity: Float = 0.52
        public var smoothUnderEyeLift: Float = 0.15
        public var smoothEyeBrowClarity: Float = 0.14

        /// Minimum fraction of original high-frequency pore detail ALWAYS retained (prevents waxy look).
        public var poreRetentionFloor: Float = 0.58
        /// High-pass frequency separation base blur radius in pixels (scaled by image resolution / 2000px).
        public var baseFrequencyRadiusPx: Float = 9.0
        /// Edge-preservation sigma for surface blur (keeps facial edges sharp).
        public var edgePreservationSigma: Float = 0.075
        /// Feather radius for skin mask transitions in pixels (at 2000px reference).
        public var maskFeatherRadiusPx: Float = 6.0
        /// Tile size for 24MP/48MP tiled Metal retouching to cap peak GPU memory.
        public var tileDimensionPx: Int = 1024
        /// Tile halo overlap to avoid tile seam artifacts during blur.
        public var tileOverlapPx: Int = 32

        public init() {}

        public func parameters(for mode: AGFaceRetouchMode) -> (opacity: Float, underEyeLift: Float, eyeClarity: Float) {
            switch mode {
            case .off:
                return (0.0, 0.0, 0.0)
            case .subtle:
                return (
                    min(max(subtleOpacity, 0.0), 0.75),
                    min(max(subtleUnderEyeLift, 0.0), 0.30),
                    min(max(subtleEyeBrowClarity, 0.0), 0.35)
                )
            case .smooth:
                return (
                    min(max(smoothOpacity, 0.0), 0.75),
                    min(max(smoothUnderEyeLift, 0.0), 0.30),
                    min(max(smoothEyeBrowClarity, 0.0), 0.35)
                )
            }
        }
    }

    // MARK: - Memory, Thermal & Capture Watchdog
    public struct SystemHealth: Sendable, Equatable {
        /// Core Image working memory cap in megabytes (WWDC26 recommendation).
        public var ciContextMemoryLimitMB: Int = 512
        /// Maximum time (seconds) before a hung capture session automatically resets shutter state.
        public var captureWatchdogTimeoutSec: TimeInterval = 12.0
        /// Live histogram target FPS under nominal thermal state.
        public var histogramNominalFPS: Double = 15.0
        /// Live histogram target FPS under fair/serious thermal pressure.
        public var histogramThrottledFPS: Double = 5.0
        /// HEIF export compression quality (0.0 - 1.0).
        public var heifCompressionQuality: CGFloat = 0.94

        public init() {}
    }

    public var photonHDR = PhotonHDR()
    public var faceRetouch = FaceRetouch()
    public var systemHealth = SystemHealth()

    public init() {}
}
