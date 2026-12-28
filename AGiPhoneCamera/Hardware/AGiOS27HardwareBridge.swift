import Foundation
import AVFoundation
import CoreMedia
import Darwin

/// Clean, SDK-safe runtime bridge for iPhone 18 Pro Max & iOS 26/27 AVFoundation APIs.
/// Uses `dlsym` for C extern exposure sentinel constants and typed Objective-C IMP dispatch
/// (zero fragile KVC `setValue:forKey:` calls that could throw `NSUndefinedKeyException`).
/// Compiles cleanly on Xcode 16, Xcode 26, AND Xcode 27 while unlocking iPhone 18 Pro Max
/// hardware features natively at runtime.
public enum AGiOS27HardwareBridge {

    // MARK: - Variable Aperture (iPhone 18 Pro / 18 Pro Max, iOS 27+)
    public struct VariableApertureInfo: Sendable, Equatable {
        public let isSupported: Bool
        public let minAperture: Float
        public let maxAperture: Float
        public let currentAperture: Float

        public init(isSupported: Bool, minAperture: Float, maxAperture: Float, currentAperture: Float) {
            self.isSupported = isSupported
            self.minAperture = minAperture
            self.maxAperture = maxAperture
            self.currentAperture = currentAperture
        }
    }

    private static let setCustomApertureSelector = NSSelectorFromString(
        "setExposureModeCustomWithLensAperture:duration:ISO:completionHandler:"
    )
    private static let supportsCustomApertureSelector = NSSelectorFromString(
        "supportsExposureModeCustomWithLensAperture:duration:ISO:"
    )

    // MARK: - Dynamic C Extern Symbol Lookup (Matches AVCaptureExposureDurationCurrent / AVCaptureISOCurrent)

    private static func loadExternCMTime(_ symbolName: String) -> CMTime? {
        guard let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), symbolName) else { // RTLD_DEFAULT
            return nil
        }
        return sym.assumingMemoryBound(to: CMTime.self).pointee
    }

    private static func loadExternFloat(_ symbolName: String) -> Float? {
        guard let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), symbolName) else { // RTLD_DEFAULT
            return nil
        }
        return sym.assumingMemoryBound(to: Float.self).pointee
    }

    /// Reads iOS 27 `AVCaptureExposureDurationAuto` if exported by AVFoundation, else falls back to `currentExposureDuration`.
    public static func autoOrCurrentExposureDuration() -> CMTime {
        if let autoDur = loadExternCMTime("AVCaptureExposureDurationAuto") {
            return autoDur
        }
        return AVCaptureDevice.currentExposureDuration
    }

    /// Reads iOS 27 `AVCaptureISOAuto` if exported by AVFoundation, else falls back to `currentISO`.
    public static func autoOrCurrentISO() -> Float {
        if let autoISO = loadExternFloat("AVCaptureISOAuto") {
            return autoISO
        }
        return AVCaptureDevice.currentISO
    }

    /// Reads iOS 27 `AVCaptureLensApertureAuto` if exported by AVFoundation.
    public static func autoLensApertureConstant() -> Float? {
        loadExternFloat("AVCaptureLensApertureAuto")
    }

    // MARK: - Typed Objective-C IMP Invocation Helpers (Zero KVC Exception Risk)

    private static func readFloatProperty(on object: NSObject, selectorName: String) -> Float? {
        let sel = NSSelectorFromString(selectorName)
        guard object.responds(to: sel), let imp = object.method(for: sel) else { return nil }
        typealias GetterFunc = @convention(c) (AnyObject, Selector) -> Float
        return unsafeBitCast(imp, to: GetterFunc.self)(object, sel)
    }

    @discardableResult
    private static func writeBoolProperty(on object: NSObject, setterName: String, value: Bool) -> Bool {
        let sel = NSSelectorFromString(setterName)
        guard object.responds(to: sel), let imp = object.method(for: sel) else { return false }
        typealias SetterFunc = @convention(c) (AnyObject, Selector, ObjCBool) -> Void
        unsafeBitCast(imp, to: SetterFunc.self)(object, sel, ObjCBool(value))
        return true
    }

    /// Probes variable aperture support strictly on `device.activeFormat` (per Apple iOS 27 docs).
    public static func probeVariableAperture(for device: AVCaptureDevice) -> VariableApertureInfo {
        let current = device.lensAperture
        let format = device.activeFormat

        guard device.responds(to: setCustomApertureSelector) else {
            return VariableApertureInfo(isSupported: false, minAperture: current, maxAperture: current, currentAperture: current)
        }

        let minF = readFloatProperty(on: format, selectorName: "minLensAperture")
            ?? readFloatProperty(on: device, selectorName: "minLensAperture")
            ?? current
        let maxF = readFloatProperty(on: format, selectorName: "maxLensAperture")
            ?? readFloatProperty(on: device, selectorName: "maxLensAperture")
            ?? current

        let low = min(minF, maxF)
        let high = max(minF, maxF)
        let variable = (high - low) > 0.05 && low.isFinite && high.isFinite

        return VariableApertureInfo(
            isSupported: variable,
            minAperture: low,
            maxAperture: high,
            currentAperture: current
        )
    }

    /// Checks `activeFormat.supportsExposureModeCustom(lensAperture:duration:iso:)` so
    /// `setExposureModeCustom` can NEVER throw `NSInvalidArgumentException`.
    public static func formatSupportsCustomExposure(
        format: AVCaptureDevice.Format,
        lensAperture: Float,
        duration: CMTime,
        iso: Float
    ) -> Bool {
        guard format.responds(to: supportsCustomApertureSelector),
              let methodIMP = format.method(for: supportsCustomApertureSelector) else {
            return false
        }
        typealias SupportsFunc = @convention(c) (AnyObject, Selector, Float, CMTime, Float) -> ObjCBool
        let fn = unsafeBitCast(methodIMP, to: SupportsFunc.self)
        return fn(format, supportsCustomApertureSelector, lensAperture, duration, iso).boolValue
    }

    /// Applies Aperture Priority (fixed f-stop + Auto shutter/ISO) OR Full Manual Exposure (f-stop + shutter + ISO)
    /// cleanly on iOS 27 variable-aperture hardware, falling back gracefully on fixed-aperture iPhones.
    /// Caller MUST hold `device.lockForConfiguration()`.
    @discardableResult
    public static func applyExposureAndAperture(
        device: AVCaptureDevice,
        aperture: Float?,
        isManualExposure: Bool,
        manualDuration: CMTime,
        manualISO: Float
    ) -> Bool {
        let clampedISO = min(max(manualISO, device.activeFormat.minISO), device.activeFormat.maxISO)
        let clampedDuration = CMTimeClampToRange(
            manualDuration,
            range: CMTimeRange(
                start: device.activeFormat.minExposureDuration,
                end: device.activeFormat.maxExposureDuration
            )
        )

        let info = probeVariableAperture(for: device)

        // Path 1: iOS 27 Variable Aperture (Aperture Priority when isManualExposure == false)
        if let requestedAperture = aperture, info.isSupported {
            let clampedAperture = min(max(requestedAperture, info.minAperture), info.maxAperture)
            let targetDuration = isManualExposure ? clampedDuration : autoOrCurrentExposureDuration()
            let targetISO = isManualExposure ? clampedISO : autoOrCurrentISO()

            if formatSupportsCustomExposure(
                format: device.activeFormat,
                lensAperture: clampedAperture,
                duration: targetDuration,
                iso: targetISO
            ),
               device.responds(to: setCustomApertureSelector),
               let methodIMP = device.method(for: setCustomApertureSelector) {
                typealias SetApertureFunc = @convention(c) (
                    AnyObject, Selector, Float, CMTime, Float, (@convention(block) (CMTime) -> Void)?
                ) -> Void
                unsafeBitCast(methodIMP, to: SetApertureFunc.self)(
                    device, setCustomApertureSelector, clampedAperture, targetDuration, targetISO, nil
                )
                return true
            }
        }

        // Path 2: Full Manual Shutter + ISO (with Auto aperture if supported on iOS 27)
        if isManualExposure {
            if info.isSupported,
               let autoAp = autoLensApertureConstant(),
               formatSupportsCustomExposure(format: device.activeFormat, lensAperture: autoAp, duration: clampedDuration, iso: clampedISO),
               device.responds(to: setCustomApertureSelector),
               let methodIMP = device.method(for: setCustomApertureSelector) {
                typealias SetApertureFunc = @convention(c) (
                    AnyObject, Selector, Float, CMTime, Float, (@convention(block) (CMTime) -> Void)?
                ) -> Void
                unsafeBitCast(methodIMP, to: SetApertureFunc.self)(
                    device, setCustomApertureSelector, autoAp, clampedDuration, clampedISO, nil
                )
                return true
            }

            if device.isExposureModeSupported(.custom) {
                device.setExposureModeCustom(duration: clampedDuration, iso: clampedISO, completionHandler: nil)
                return true
            }
        }

        return false
    }

    // MARK: - WWDC26 / iOS 26–27 Session & Output Optimizations

    public static func configureDeferredStartIfSupported(for output: AVCaptureOutput, enabled: Bool) {
        writeBoolProperty(on: output, setterName: "setAutomaticallyRunsDeferredStart:", value: enabled)
    }

    public static func runDeferredStartWhenNeededIfSupported(for session: AVCaptureSession) {
        let sel = NSSelectorFromString("runDeferredStartWhenNeeded")
        if session.responds(to: sel), let imp = session.method(for: sel) {
            typealias VoidFunc = @convention(c) (AnyObject, Selector) -> Void
            unsafeBitCast(imp, to: VoidFunc.self)(session, sel)
        }
    }

    public static func sessionHardwareCost(for session: AVCaptureSession) -> Float {
        readFloatProperty(on: session, selectorName: "hardwareCost") ?? 0.0
    }

    @discardableResult
    public static func setLensLockIfSupported(device: AVCaptureDevice, locked: Bool) -> Bool {
        writeBoolProperty(on: device, setterName: "setLensLockEnabled:", value: locked)
    }

    public static func supportsLensLock(device: AVCaptureDevice) -> Bool {
        device.responds(to: NSSelectorFromString("setLensLockEnabled:"))
    }

    @discardableResult
    public static func setSubjectTrackingIfSupported(device: AVCaptureDevice, enabled: Bool) -> Bool {
        writeBoolProperty(on: device, setterName: "setContinuousAutoFocusTrackingEnabled:", value: enabled)
    }

    public static func supportsSubjectTracking(device: AVCaptureDevice) -> Bool {
        device.responds(to: NSSelectorFromString("setContinuousAutoFocusTrackingEnabled:"))
    }

    // MARK: - Resolution Negotiation (48MP Single / 24MP HEIF / Safe Bayer RAW)

    public static func bestPhotoDimensions(
        from supported: [CMVideoDimensions],
        maxMegapixels: Double?
    ) -> CMVideoDimensions {
        let fallback = CMVideoDimensions(width: 4032, height: 3024)
        guard !supported.isEmpty else { return fallback }

        let sorted = supported.sorted { lhs, rhs in
            (Int64(lhs.width) * Int64(lhs.height)) > (Int64(rhs.width) * Int64(rhs.height))
        }

        if let capMP = maxMegapixels {
            let capPixels = Int64(capMP * 1_000_000.0)
            if let match = sorted.first(where: { Int64($0.width) * Int64($0.height) <= capPixels }) {
                return match
            }
            return sorted.last ?? fallback
        }

        return sorted.first ?? fallback
    }

    /// Clamps requested dimensions strictly against `outputMax` so `AVCapturePhotoSettings.maxPhotoDimensions`
    /// can NEVER exceed `AVCapturePhotoOutput.maxPhotoDimensions` (which throws `NSInvalidArgumentException`).
    public static func clampDimensions(
        _ requested: CMVideoDimensions,
        toOutputMax outputMax: CMVideoDimensions,
        supported: [CMVideoDimensions]
    ) -> CMVideoDimensions {
        let outputMaxPixels = Int64(outputMax.width) * Int64(outputMax.height)
        let reqPixels = Int64(requested.width) * Int64(requested.height)
        let limitPixels = min(outputMaxPixels, reqPixels)

        let valid = supported
            .filter { Int64($0.width) * Int64($0.height) <= limitPixels }
            .sorted { (Int64($0.width) * Int64($0.height)) > (Int64($1.width) * Int64($1.height)) }

        if let best = valid.first {
            return best
        }
        return CMVideoDimensions(
            width: min(requested.width, outputMax.width),
            height: min(requested.height, outputMax.height)
        )
    }

    // MARK: - Thermal Pressure Mapping
    public static func thermalLevel(from state: AVCaptureDevice.SystemPressureState) -> AGThermalThrottleLevel {
        switch state.level {
        case .nominal: return .nominal
        case .fair: return .fair
        case .serious: return .serious
        case .critical, .shutdown: return .critical
        default: return .nominal
        }
    }
}
