import Foundation
import AVFoundation
import CoreMedia
import CoreImage
import UIKit
import UniformTypeIdentifiers
import os

/// Thread-safe per-capture delegate stored strongly by `AGCaptureEngine` keyed by `uniqueID`
/// until `didFinishCaptureFor`, silent cancel, or watchdog timeout clears it.
private final class AGPhotoCaptureSessionDelegate: NSObject, AVCapturePhotoCaptureDelegate, @unchecked Sendable {
    private struct State: @unchecked Sendable {
        var collectedPhotos: [AVCapturePhoto] = []
        var gyroRates: [Double] = []
        var expectedCount: Int = 1
        var isFinished: Bool = false
    }

    private let lock = OSAllocatedUnfairLock(initialState: State())
    private let motionMonitor: AGMotionStabilityMonitor
    private let onProgress: @Sendable (Double) -> Void
    private let onCompletion: @Sendable (Result<AGUnsafeSendableBox<[AVCapturePhoto]>, Error>, [Double]) -> Void
    private var watchdogTask: Task<Void, Never>?

    init(
        expectedCount: Int,
        timeoutSeconds: TimeInterval,
        motionMonitor: AGMotionStabilityMonitor,
        onProgress: @escaping @Sendable (Double) -> Void,
        onCompletion: @escaping @Sendable (Result<AGUnsafeSendableBox<[AVCapturePhoto]>, Error>, [Double]) -> Void
    ) {
        self.motionMonitor = motionMonitor
        self.onProgress = onProgress
        self.onCompletion = onCompletion
        super.init()
        self.lock.withLock { $0.expectedCount = max(expectedCount, 1) }

        self.watchdogTask = Task.detached { [weak self] in
            let nanos = UInt64(max(timeoutSeconds, 3.0) * 1_000_000_000)
            try? await Task.sleep(nanoseconds: nanos)
            self?.triggerWatchdogIfPending()
        }
    }

    private func triggerWatchdogIfPending() {
        let shouldFail = lock.withLock { state -> Bool in
            guard !state.isFinished else { return false }
            state.isFinished = true
            return true
        }
        if shouldFail {
            onCompletion(.failure(AGCaptureError.watchdogTimedOut), [])
        }
    }

    /// Cancels pending capture. When `silent == true`, suppresses error callback so caller can set `.idle` race-free.
    func cancel(silent: Bool = true) {
        watchdogTask?.cancel()
        let shouldNotify = lock.withLock { state -> Bool in
            guard !state.isFinished else { return false }
            state.isFinished = true
            return !silent
        }
        if shouldNotify {
            onCompletion(.failure(AGCaptureError.underlying("Capture cancelled.")), [])
        }
    }

    func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishProcessingPhoto photo: AVCapturePhoto,
        error: Error?
    ) {
        let now = Date().timeIntervalSinceReferenceDate
        let gyroRate = motionMonitor.rotationRate(around: now)

        if let error {
            finishOnce(result: .failure(error))
            return
        }

        let boxedPhoto = AGUnsafeSendableBox(photo)
        let progress = lock.withLock { state -> Double in
            guard !state.isFinished else { return 1.0 }
            state.collectedPhotos.append(boxedPhoto.value)
            state.gyroRates.append(gyroRate)
            let expected = max(Int(photo.resolvedSettings.expectedPhotoCount), state.expectedCount)
            return min(Double(state.collectedPhotos.count) / Double(max(expected, 1)), 1.0)
        }
        onProgress(progress)
    }

    func photoOutput(
        _ output: AVCapturePhotoOutput,
        didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
        error: Error?
    ) {
        if let error {
            finishOnce(result: .failure(error))
            return
        }

        let (boxedPhotos, rates) = lock.withLock { state -> (AGUnsafeSendableBox<[AVCapturePhoto]>, [Double]) in
            (AGUnsafeSendableBox(state.collectedPhotos), state.gyroRates)
        }
        if boxedPhotos.value.isEmpty {
            finishOnce(result: .failure(AGCaptureError.emptyFrameBuffer))
        } else {
            finishOnce(result: .success(boxedPhotos), gyroRates: rates)
        }
    }

    private func finishOnce(result: Result<AGUnsafeSendableBox<[AVCapturePhoto]>, Error>, gyroRates: [Double] = []) {
        watchdogTask?.cancel()
        let canDeliver = lock.withLock { state -> Bool in
            guard !state.isFinished else { return false }
            state.isFinished = true
            return true
        }
        if canDeliver {
            onCompletion(result, gyroRates)
        }
    }
}

/// Core AVFoundation Capture Engine for OPcamera.
/// Hardened for Swift 6 strict concurrency, Apple Native + OPcamera HDR + Photon HDR,
/// iPhone 18 Pro Max Variable Aperture & Pro controls, and GCam-style natural face retouching.
public final class AGCaptureEngine: NSObject, @unchecked Sendable {

    public struct Callbacks: Sendable {
        public var onCapabilitiesChanged: @Sendable (AGDeviceCapabilities) -> Void
        public var onStateChanged: @Sendable (AGCaptureState) -> Void
        public var onHistogramUpdated: @Sendable (AGHistogramData) -> Void
        public var onThermalChanged: @Sendable (AGThermalThrottleLevel) -> Void
        public var onThumbnailReady: @Sendable (AGUnsafeSendableBox<UIImage>) -> Void

        public init(
            onCapabilitiesChanged: @escaping @Sendable (AGDeviceCapabilities) -> Void = { _ in },
            onStateChanged: @escaping @Sendable (AGCaptureState) -> Void = { _ in },
            onHistogramUpdated: @escaping @Sendable (AGHistogramData) -> Void = { _ in },
            onThermalChanged: @escaping @Sendable (AGThermalThrottleLevel) -> Void = { _ in },
            onThumbnailReady: @escaping @Sendable (AGUnsafeSendableBox<UIImage>) -> Void = { _ in }
        ) {
            self.onCapabilitiesChanged = onCapabilitiesChanged
            self.onStateChanged = onStateChanged
            self.onHistogramUpdated = onHistogramUpdated
            self.onThermalChanged = onThermalChanged
            self.onThumbnailReady = onThumbnailReady
        }
    }

    public let session = AVCaptureSession()

    /// Thread-safe accessor for calibration parameters.
    public var tuningConfig: OPCameraTuningConfig {
        get { stateLock.withLock { $0.tuningConfig } }
        set { stateLock.withLock { $0.tuningConfig = newValue } }
    }

    private let sessionQueue = DispatchQueue(label: "com.opcamera.session", qos: .userInitiated)
    private let videoDataQueue = DispatchQueue(label: "com.opcamera.videodata", qos: .utility)
    private let processingQueue = DispatchQueue(label: "com.opcamera.processing", qos: .userInitiated)

    private let photoOutput = AVCapturePhotoOutput()
    private let videoDataOutput = AVCaptureVideoDataOutput()

    private let motionMonitor = AGMotionStabilityMonitor()
    private let histogramProcessor = AGLiveHistogramProcessor()
    private let photonEngine = AGPhotonHDRFusionEngine()
    private let heifHDREngine = AGHDRFusionEngine()
    private let retouchEngine = AGFaceRetouchEngine()
    private let photoSaver = AGPhotoLibrarySaver()

    private var videoInput: AVCaptureDeviceInput?
    private var activeDevice: AVCaptureDevice?
    private var currentPosition: AVCaptureDevice.Position = .back
    private var thermalObservation: NSKeyValueObservation?
    private var interruptionObservers: [NSObjectProtocol] = []

    private struct RuntimeState {
        var tuningConfig = OPCameraTuningConfig.default
        var capabilities = AGDeviceCapabilities()
        var thermalLevel: AGThermalThrottleLevel = .nominal
        var isCapturing = false
        var showHistogram = true
        var activeDelegates: [Int64: AGPhotoCaptureSessionDelegate] = [:]
    }
    private let stateLock = OSAllocatedUnfairLock(initialState: RuntimeState())
    private let callbacks: Callbacks

    public init(callbacks: Callbacks = Callbacks()) {
        self.callbacks = callbacks
        super.init()
    }

    deinit {
        thermalObservation?.invalidate()
        for obs in interruptionObservers {
            NotificationCenter.default.removeObserver(obs)
        }
    }

    // MARK: - Lifecycle

    public func start() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.configureSessionIfNeeded()
            self.installInterruptionObserversIfNeeded()

            // WWDC26: Verify hardwareCost <= 1.0 before starting session
            let cost = AGiOS27HardwareBridge.sessionHardwareCost(for: self.session)
            if cost > 1.0 {
                self.session.beginConfiguration()
                if self.session.outputs.contains(self.videoDataOutput) {
                    self.session.removeOutput(self.videoDataOutput)
                }
                self.session.commitConfiguration()
            }

            if !self.session.isRunning {
                self.session.startRunning()
            }
            self.motionMonitor.startMonitoring()
        }
    }

    public func stop() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.motionMonitor.stopMonitoring()
            self.cancelAllPendingCaptures()
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    private func installInterruptionObserversIfNeeded() {
        guard interruptionObservers.isEmpty else { return }
        let nc = NotificationCenter.default
        let obs1 = nc.addObserver(
            forName: AVCaptureSession.wasInterruptedNotification,
            object: session,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.sessionQueue.async { [weak self] in
                self?.cancelAllPendingCaptures()
            }
        }
        let obs2 = nc.addObserver(
            forName: AVCaptureSession.runtimeErrorNotification,
            object: session,
            queue: nil
        ) { [weak self] _ in
            guard let self else { return }
            self.sessionQueue.async { [weak self] in
                self?.cancelAllPendingCaptures()
            }
        }
        interruptionObservers = [obs1, obs2]
    }

    private func configureSessionIfNeeded() {
        guard videoInput == nil else { return }

        session.beginConfiguration()
        defer {
            session.commitConfiguration()
            // Query matte availability only after the initial session configuration is committed.
            configureSemanticMatteDelivery()
        }

        if session.canSetSessionPreset(.photo) {
            session.sessionPreset = .photo
        }

        guard let device = bestCameraDevice(for: currentPosition),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            callbacks.onStateChanged(.failed(AGCaptureError.cameraUnavailable.localizedDescription))
            return
        }

        session.addInput(input)
        self.videoInput = input
        self.activeDevice = device

        if session.canAddOutput(photoOutput) {
            session.addOutput(photoOutput)

            let maxDims = AGiOS27HardwareBridge.bestPhotoDimensions(
                from: device.activeFormat.supportedMaxPhotoDimensions,
                maxMegapixels: nil
            )
            photoOutput.maxPhotoDimensions = maxDims
            photoOutput.maxPhotoQualityPrioritization = .quality

            if photoOutput.isResponsiveCaptureSupported {
                photoOutput.isResponsiveCaptureEnabled = true
            }

            // Do NOT enable isDepthDataDeliveryEnabled unconditionally — depth delivery restricts
            // 48MP & Bayer RAW brackets on iPhone! Vision facial landmarks handle all modes cleanly.
            photoOutput.isDepthDataDeliveryEnabled = false
        }

        videoDataOutput.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        videoDataOutput.alwaysDiscardsLateVideoFrames = true
        videoDataOutput.setSampleBufferDelegate(self, queue: videoDataQueue)
        if session.canAddOutput(videoDataOutput) {
            session.addOutput(videoDataOutput)
        }

        observeThermalPressure(on: device)
        refreshCapabilitiesLocked(for: device)
        preparePhotoPipelineLocked()
    }

    private func bestCameraDevice(for position: AVCaptureDevice.Position) -> AVCaptureDevice? {
        if position == .back {
            let preferredTypes: [AVCaptureDevice.DeviceType] = [
                .builtInTripleCamera,
                .builtInDualWideCamera,
                .builtInDualCamera,
                .builtInWideAngleCamera
            ]
            let discovery = AVCaptureDevice.DiscoverySession(
                deviceTypes: preferredTypes,
                mediaType: .video,
                position: .back
            )
            return discovery.devices.first
        } else {
            return AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front)
        }
    }

    private func observeThermalPressure(on device: AVCaptureDevice) {
        thermalObservation?.invalidate()
        thermalObservation = device.observe(\.systemPressureState, options: [.initial, .new]) { [weak self] dev, _ in
            guard let self else { return }
            let level = AGiOS27HardwareBridge.thermalLevel(from: dev.systemPressureState)
            self.stateLock.withLock { $0.thermalLevel = level }
            self.callbacks.onThermalChanged(level)
        }
    }

    private func refreshCapabilitiesLocked(for device: AVCaptureDevice) {
        let cfg = tuningConfig
        var caps = AGDeviceCapabilities()

        let bayerFormats = photoOutput.availableRawPhotoPixelFormatTypes.filter {
            AVCapturePhotoOutput.isBayerRAWPixelFormat($0)
        }
        caps.supportsBayerRAW = !bayerFormats.isEmpty
        caps.preferredBayerRAWPixelFormat = bayerFormats.first

        caps.maxBracketedPhotoCount = max(photoOutput.maxBracketedCapturePhotoCount, 1)
        caps.supportsBracketLensStabilization = photoOutput.isLensStabilizationDuringBracketedCaptureSupported
        caps.supportsResponsiveCapture = photoOutput.isResponsiveCaptureSupported

        let apInfo = AGiOS27HardwareBridge.probeVariableAperture(for: device)
        caps.supportsVariableAperture = apInfo.isSupported
        caps.minAperture = apInfo.minAperture
        caps.maxAperture = apInfo.maxAperture
        caps.currentAperture = apInfo.currentAperture

        let supportedDims = device.activeFormat.supportedMaxPhotoDimensions
        let maxDims = AGiOS27HardwareBridge.bestPhotoDimensions(from: supportedDims, maxMegapixels: nil)
        let safeBracketDims = AGiOS27HardwareBridge.bestPhotoDimensions(
            from: supportedDims,
            maxMegapixels: cfg.photonHDR.maxMultiFrameRawMegapixels
        )
        caps.maxSupportedPhotoWidth = maxDims.width
        caps.maxSupportedPhotoHeight = maxDims.height
        caps.maxSafeMultiFrameRawWidth = safeBracketDims.width
        caps.maxSafeMultiFrameRawHeight = safeBracketDims.height

        let maxMP = Double(Int64(maxDims.width) * Int64(maxDims.height)) / 1_000_000.0
        caps.supports48MP = maxMP >= 45.0
        caps.supports24MP = maxMP >= 22.0

        caps.supportsLensLockAPI = AGiOS27HardwareBridge.supportsLensLock(device: device)
        caps.supportsSubjectTrackingAPI = AGiOS27HardwareBridge.supportsSubjectTracking(device: device)
        caps.supportsSemanticSkinMatte = photoOutput.availableSemanticSegmentationMatteTypes.contains(.skin)

        caps.minISO = device.activeFormat.minISO
        caps.maxISO = max(device.activeFormat.maxISO, device.activeFormat.minISO + 1.0)
        caps.minExposureDurationSec = CMTimeGetSeconds(device.activeFormat.minExposureDuration)
        caps.maxExposureDurationSec = max(CMTimeGetSeconds(device.activeFormat.maxExposureDuration), caps.minExposureDurationSec + 0.001)
        caps.minExposureBias = device.minExposureTargetBias
        caps.maxExposureBias = max(device.maxExposureTargetBias, device.minExposureTargetBias + 0.5)

        if device.position == .front {
            caps.availableLenses = [.main1x]
        } else {
            var lenses: [AGProLensOption] = []
            if device.constituentDevices.contains(where: { $0.deviceType == .builtInUltraWideCamera }) {
                lenses.append(.ultraWide05x)
            }
            lenses.append(.main1x)
            lenses.append(.crop2x)
            if device.constituentDevices.contains(where: { $0.deviceType == .builtInTelephotoCamera }) {
                lenses.append(.tele4x)
                if device.maxAvailableVideoZoomFactor >= 8.0 {
                    lenses.append(.crop8x)
                }
            }
            caps.availableLenses = lenses
        }

        let finalCaps = caps
        stateLock.withLock { $0.capabilities = finalCaps }
        callbacks.onCapabilitiesChanged(finalCaps)
    }

    private func configureSemanticMatteDelivery() {
        let available = photoOutput.availableSemanticSegmentationMatteTypes
        let requested: [AVSemanticSegmentationMatte.MatteType] = [.skin, .hair, .teeth]
        photoOutput.enabledSemanticSegmentationMatteTypes = requested.filter { available.contains($0) }
    }

    private func applySemanticMattesIfNeeded(
        to settings: AVCapturePhotoSettings,
        retouchMode: AGFaceRetouchMode
    ) {
        guard retouchMode != .off else { return }
        let enabled = photoOutput.enabledSemanticSegmentationMatteTypes
        guard !enabled.isEmpty else { return }
        settings.enabledSemanticSegmentationMatteTypes = enabled
        settings.embedsSemanticSegmentationMattesInPhoto = true
    }

    private func preferredProcessedFormat() -> [String: Any] {
        if photoOutput.availablePhotoCodecTypes.contains(.hevc) {
            return [AVVideoCodecKey: AVVideoCodecType.hevc]
        }
        return [AVVideoCodecKey: AVVideoCodecType.jpeg]
    }

    private func preparePhotoPipelineLocked() {
        let prepared = AVCapturePhotoSettings(format: preferredProcessedFormat())
        prepared.maxPhotoDimensions = photoOutput.maxPhotoDimensions
        prepared.photoQualityPrioritization = .quality
        photoOutput.setPreparedPhotoSettingsArray([prepared], completionHandler: nil)
    }

    // MARK: - Camera Controls

    public func toggleCameraPosition() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            let nextPos: AVCaptureDevice.Position = (self.currentPosition == .back) ? .front : .back
            guard let newDevice = self.bestCameraDevice(for: nextPos),
                  let newInput = try? AVCaptureDeviceInput(device: newDevice) else { return }

            self.cancelAllPendingCaptures()
            self.session.beginConfiguration()
            if let oldInput = self.videoInput {
                self.session.removeInput(oldInput)
            }
            if self.session.canAddInput(newInput) {
                self.session.addInput(newInput)
                self.videoInput = newInput
                self.activeDevice = newDevice
                self.currentPosition = nextPos

                let maxDims = AGiOS27HardwareBridge.bestPhotoDimensions(
                    from: newDevice.activeFormat.supportedMaxPhotoDimensions,
                    maxMegapixels: nil
                )
                self.photoOutput.maxPhotoDimensions = maxDims
                self.photoOutput.isDepthDataDeliveryEnabled = false
            } else if let oldInput = self.videoInput, self.session.canAddInput(oldInput) {
                self.session.addInput(oldInput)
            }
            self.session.commitConfiguration()
            self.configureSemanticMatteDelivery()

            if let dev = self.activeDevice {
                self.observeThermalPressure(on: dev)
                self.refreshCapabilitiesLocked(for: dev)
                self.preparePhotoPipelineLocked()
            }
        }
    }

    public func selectLens(_ lens: AGProLensOption) {
        sessionQueue.async { [weak self] in
            guard let self, let device = self.activeDevice else { return }
            let wideFactor: CGFloat
            if device.constituentDevices.first?.deviceType == .builtInUltraWideCamera,
               let firstSwitch = device.virtualDeviceSwitchOverVideoZoomFactors.first {
                wideFactor = CGFloat(truncating: firstSwitch)
            } else {
                wideFactor = 1.0
            }

            let targetZoom = max(
                device.minAvailableVideoZoomFactor,
                min(wideFactor * lens.relativeMultiplier, device.maxAvailableVideoZoomFactor)
            )
            do {
                try device.lockForConfiguration()
                device.ramp(toVideoZoomFactor: targetZoom, withRate: 12.0)
                device.unlockForConfiguration()
            } catch {}
        }
    }

    public func applyProSettings(_ settings: AGProManualSettings) {
        stateLock.withLock { $0.showHistogram = settings.showLiveHistogram }

        sessionQueue.async { [weak self] in
            guard let self, let device = self.activeDevice else { return }
            do {
                try device.lockForConfiguration()
                defer { device.unlockForConfiguration() }

                if settings.isManualExposure || settings.aperture != .auto {
                    let duration = CMTimeMakeWithSeconds(settings.shutterDurationSeconds, preferredTimescale: 1_000_000)
                    let appliedCustom = AGiOS27HardwareBridge.applyExposureAndAperture(
                        device: device,
                        aperture: settings.aperture.fNumber,
                        isManualExposure: settings.isManualExposure,
                        manualDuration: duration,
                        manualISO: settings.iso
                    )
                    if !appliedCustom && device.isExposureModeSupported(.continuousAutoExposure) {
                        device.exposureMode = .continuousAutoExposure
                    }
                } else {
                    if device.isExposureModeSupported(.continuousAutoExposure) {
                        device.exposureMode = .continuousAutoExposure
                    }
                    let clampedBias = min(max(settings.exposureBiasEV, device.minExposureTargetBias), device.maxExposureTargetBias)
                    device.setExposureTargetBias(clampedBias, completionHandler: nil)
                }

                if let wb = settings.whiteBalance.temperatureAndTint {
                    let tempTint = AVCaptureDevice.WhiteBalanceTemperatureAndTintValues(
                        temperature: wb.kelvin,
                        tint: wb.tint
                    )
                    var gains = device.deviceWhiteBalanceGains(for: tempTint)
                    gains.redGain = min(max(gains.redGain, 1.0), device.maxWhiteBalanceGain)
                    gains.greenGain = min(max(gains.greenGain, 1.0), device.maxWhiteBalanceGain)
                    gains.blueGain = min(max(gains.blueGain, 1.0), device.maxWhiteBalanceGain)
                    device.setWhiteBalanceModeLocked(with: gains, completionHandler: nil)
                } else if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                    device.whiteBalanceMode = .continuousAutoWhiteBalance
                }

                _ = AGiOS27HardwareBridge.setLensLockIfSupported(device: device, locked: settings.isLensLocked)
                _ = AGiOS27HardwareBridge.setSubjectTrackingIfSupported(device: device, enabled: settings.isSubjectTrackingEnabled)
            } catch {}
        }
    }

    public func focusAndExpose(at devicePoint: CGPoint) {
        sessionQueue.async { [weak self] in
            guard let self, let device = self.activeDevice else { return }
            do {
                try device.lockForConfiguration()
                defer { device.unlockForConfiguration() }
                if device.isFocusPointOfInterestSupported, device.isFocusModeSupported(.autoFocus) {
                    device.focusPointOfInterest = devicePoint
                    device.focusMode = .autoFocus
                }
                if device.isExposurePointOfInterestSupported, device.isExposureModeSupported(.autoExpose) {
                    device.exposurePointOfInterest = devicePoint
                    device.exposureMode = .autoExpose
                }
            } catch {}
        }
    }

    // MARK: - Unified Capture Entry Point

    public func capturePhoto(
        mode: AGCaptureMode,
        retouchMode: AGFaceRetouchMode,
        proSettings: AGProManualSettings
    ) {
        let canStart = stateLock.withLock { state -> Bool in
            guard !state.isCapturing else { return false }
            state.isCapturing = true
            return true
        }
        guard canStart else {
            callbacks.onStateChanged(.failed(AGCaptureError.captureAlreadyInProgress.localizedDescription))
            return
        }

        callbacks.onStateChanged(.capturing(mode: mode, progress: 0.0))

        sessionQueue.async { [weak self] in
            guard let self else { return }

            // Guard active video connection to guarantee capturePhoto never throws NSInvalidArgumentException
            guard self.session.isRunning,
                  let connection = self.photoOutput.connection(with: .video),
                  connection.isActive,
                  let device = self.activeDevice else {
                self.finishBusyState(with: .failed(AGCaptureError.cameraUnavailable.localizedDescription))
                return
            }

            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = (self.currentPosition == .front)
            }

            let snapshot = self.stateLock.withLock { ($0.capabilities, $0.thermalLevel, $0.tuningConfig) }
            let caps = snapshot.0
            let thermal = snapshot.1
            let cfg = snapshot.2
            let isFront = (self.currentPosition == .front)

            switch mode {
            case .appleNative:
                self.dispatchAppleNativeCapture(
                    device: device,
                    caps: caps,
                    cfg: cfg,
                    retouchMode: retouchMode,
                    proSettings: proSettings,
                    isFront: isFront
                )
            case .opcameraHDR:
                self.dispatchOPcameraHDRCapture(
                    device: device,
                    caps: caps,
                    cfg: cfg,
                    thermal: thermal,
                    retouchMode: retouchMode,
                    isFront: isFront
                )
            case .photonHDR:
                if caps.supportsBayerRAW, let bayerFmt = caps.preferredBayerRAWPixelFormat {
                    self.dispatchPhotonBayerRAWCapture(
                        device: device,
                        bayerPixelFormat: bayerFmt,
                        caps: caps,
                        cfg: cfg,
                        thermal: thermal,
                        retouchMode: retouchMode,
                        isFront: isFront
                    )
                } else {
                    self.dispatchOPcameraHDRCapture(
                        device: device,
                        caps: caps,
                        cfg: cfg,
                        thermal: thermal,
                        retouchMode: retouchMode,
                        isFront: isFront
                    )
                }
            }
        }
    }

    private func dispatchAppleNativeCapture(
        device: AVCaptureDevice,
        caps: AGDeviceCapabilities,
        cfg: OPCameraTuningConfig,
        retouchMode: AGFaceRetouchMode,
        proSettings: AGProManualSettings,
        isFront: Bool
    ) {
        let settings = AVCapturePhotoSettings(format: preferredProcessedFormat())
        applySemanticMattesIfNeeded(to: settings, retouchMode: retouchMode)
        let desired = proSettings.prefer48MPWhenSupported
            ? CMVideoDimensions(width: caps.maxSupportedPhotoWidth, height: caps.maxSupportedPhotoHeight)
            : CMVideoDimensions(width: caps.maxSafeMultiFrameRawWidth, height: caps.maxSafeMultiFrameRawHeight)
        settings.maxPhotoDimensions = AGiOS27HardwareBridge.clampDimensions(
            desired,
            toOutputMax: photoOutput.maxPhotoDimensions,
            supported: device.activeFormat.supportedMaxPhotoDimensions
        )

        // Per Apple AVFoundation docs: manual custom exposure requires `.speed` prioritization
        // so Apple's multi-frame fusion does not override locked ISO/shutter speed in low light.
        settings.photoQualityPrioritization = proSettings.isManualExposure ? .speed : .quality

        let uniqueID = settings.uniqueID
        let delegate = AGPhotoCaptureSessionDelegate(
            expectedCount: 1,
            timeoutSeconds: cfg.systemHealth.captureWatchdogTimeoutSec,
            motionMonitor: motionMonitor,
            onProgress: { [weak self] p in
                self?.callbacks.onStateChanged(.capturing(mode: .appleNative, progress: p))
            },
            onCompletion: { [weak self] result, _ in
                self?.handleCaptureCompletion(
                    uniqueID: uniqueID,
                    mode: .appleNative,
                    result: result,
                    evBiases: [0.0],
                    gyroRates: [],
                    retouchMode: retouchMode,
                    isFront: isFront,
                    cfg: cfg
                )
            }
        )

        storeDelegate(delegate, for: uniqueID)
        photoOutput.capturePhoto(with: settings, delegate: delegate)
    }

    private func dispatchOPcameraHDRCapture(
        device: AVCaptureDevice,
        caps: AGDeviceCapabilities,
        cfg: OPCameraTuningConfig,
        thermal: AGThermalThrottleLevel,
        retouchMode: AGFaceRetouchMode,
        isFront: Bool
    ) {
        let count = caps.clampedBracketCount(3, thermalLevel: thermal)
        let evOffsets = cfg.photonHDR.bracketOffsets(for: count).map {
            min(max($0, caps.minExposureBias), caps.maxExposureBias)
        }
        let bracketSettings = evOffsets.map {
            AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(exposureTargetBias: $0)
        }

        let settings = AVCapturePhotoBracketSettings(
            rawPixelFormatType: 0,
            processedFormat: preferredProcessedFormat(),
            bracketedSettings: bracketSettings
        )
        applySemanticMattesIfNeeded(to: settings, retouchMode: retouchMode)
        if photoOutput.isLensStabilizationDuringBracketedCaptureSupported {
            settings.isLensStabilizationEnabled = true
        }
        let desired = CMVideoDimensions(width: caps.maxSafeMultiFrameRawWidth, height: caps.maxSafeMultiFrameRawHeight)
        settings.maxPhotoDimensions = AGiOS27HardwareBridge.clampDimensions(
            desired,
            toOutputMax: photoOutput.maxPhotoDimensions,
            supported: device.activeFormat.supportedMaxPhotoDimensions
        )

        let uniqueID = settings.uniqueID
        let delegate = AGPhotoCaptureSessionDelegate(
            expectedCount: count,
            timeoutSeconds: cfg.systemHealth.captureWatchdogTimeoutSec,
            motionMonitor: motionMonitor,
            onProgress: { [weak self] p in
                self?.callbacks.onStateChanged(.capturing(mode: .opcameraHDR, progress: p))
            },
            onCompletion: { [weak self] result, gyroRates in
                self?.handleCaptureCompletion(
                    uniqueID: uniqueID,
                    mode: .opcameraHDR,
                    result: result,
                    evBiases: evOffsets,
                    gyroRates: gyroRates,
                    retouchMode: retouchMode,
                    isFront: isFront,
                    cfg: cfg
                )
            }
        )

        storeDelegate(delegate, for: uniqueID)
        photoOutput.capturePhoto(with: settings, delegate: delegate)
    }

    private func dispatchPhotonBayerRAWCapture(
        device: AVCaptureDevice,
        bayerPixelFormat: OSType,
        caps: AGDeviceCapabilities,
        cfg: OPCameraTuningConfig,
        thermal: AGThermalThrottleLevel,
        retouchMode: AGFaceRetouchMode,
        isFront: Bool
    ) {
        let desiredCount = cfg.photonHDR.nominalBracketCount
        let clampedCount = caps.clampedBracketCount(desiredCount, thermalLevel: thermal)
        let evOffsets = cfg.photonHDR.bracketOffsets(for: clampedCount).map {
            min(max($0, caps.minExposureBias), caps.maxExposureBias)
        }

        let bracketSettings = evOffsets.map {
            AVCaptureAutoExposureBracketedStillImageSettings.autoExposureSettings(exposureTargetBias: $0)
        }

        // Explicitly verified Bayer RAW format (NEVER Apple ProRAW)
        let settings = AVCapturePhotoBracketSettings(
            rawPixelFormatType: bayerPixelFormat,
            processedFormat: nil,
            bracketedSettings: bracketSettings
        )

        if photoOutput.isLensStabilizationDuringBracketedCaptureSupported {
            settings.isLensStabilizationEnabled = true
        }

        // For Bayer RAW brackets, leave default native Bayer sensor resolution or clamp safely
        // to <= 12.5MP when the sensor only exposes 12MP Bayer RAW (prevents NSInvalidArgumentException)
        let bayerSafeDims = AGiOS27HardwareBridge.bestPhotoDimensions(
            from: device.activeFormat.supportedMaxPhotoDimensions,
            maxMegapixels: min(cfg.photonHDR.maxMultiFrameRawMegapixels, 12.5)
        )
        settings.maxPhotoDimensions = AGiOS27HardwareBridge.clampDimensions(
            bayerSafeDims,
            toOutputMax: photoOutput.maxPhotoDimensions,
            supported: device.activeFormat.supportedMaxPhotoDimensions
        )

        let uniqueID = settings.uniqueID
        let delegate = AGPhotoCaptureSessionDelegate(
            expectedCount: clampedCount,
            timeoutSeconds: cfg.systemHealth.captureWatchdogTimeoutSec,
            motionMonitor: motionMonitor,
            onProgress: { [weak self] p in
                self?.callbacks.onStateChanged(.capturing(mode: .photonHDR, progress: p))
            },
            onCompletion: { [weak self] result, gyroRates in
                self?.handleCaptureCompletion(
                    uniqueID: uniqueID,
                    mode: .photonHDR,
                    result: result,
                    evBiases: evOffsets,
                    gyroRates: gyroRates,
                    retouchMode: retouchMode,
                    isFront: isFront,
                    cfg: cfg
                )
            }
        )

        storeDelegate(delegate, for: uniqueID)
        photoOutput.capturePhoto(with: settings, delegate: delegate)
    }

    // MARK: - Post-Capture Processing Pipeline

    private func handleCaptureCompletion(
        uniqueID: Int64,
        mode: AGCaptureMode,
        result: Result<AGUnsafeSendableBox<[AVCapturePhoto]>, Error>,
        evBiases: [Float],
        gyroRates: [Double],
        retouchMode: AGFaceRetouchMode,
        isFront: Bool,
        cfg: OPCameraTuningConfig
    ) {
        removeDelegate(for: uniqueID)

        switch result {
        case .failure(let error):
            finishBusyState(with: .failed(error.localizedDescription))

        case .success(let boxedPhotos):
            processingQueue.async { [weak self] in
                guard let self else { return }
                let capturedPhotos = boxedPhotos.value

                do {
                    self.callbacks.onStateChanged(.processing(mode: mode, stage: "Fusing frames..."))

                    if mode == .appleNative && retouchMode == .off,
                       let nativeData = capturedPhotos.first?.fileDataRepresentation() {
                        if let thumbCI = CIImage(data: nativeData, options: [.applyOrientationProperty: true]),
                           let thumb = self.photoSaver.makePreviewThumbnail(from: thumbCI) {
                            self.callbacks.onThumbnailReady(AGUnsafeSendableBox(thumb))
                        }
                        let nativeUTI: UTType = self.photoOutput.availablePhotoCodecTypes.contains(.hevc) ? .heic : .jpeg
                        self.saveFinalData(nativeData, uti: nativeUTI)
                        return
                    }

                    let baseImage: CIImage
                    let metadata: [String: Any]
                    let mattes: AGFaceMaskGenerator.SemanticMattes?

                    switch mode {
                    case .appleNative:
                        guard let first = capturedPhotos.first,
                              let data = first.fileDataRepresentation(),
                              let ci = CIImage(data: data, options: [.applyOrientationProperty: false]) else {
                            throw AGCaptureError.emptyFrameBuffer
                        }
                        baseImage = ci
                        metadata = first.metadata
                        mattes = AGFaceMaskGenerator.SemanticMattes.from(photo: first)

                    case .opcameraHDR:
                        let fused = try self.heifHDREngine.fuseHEIFBrackets(photos: capturedPhotos, evBiases: evBiases)
                        baseImage = fused.image
                        metadata = fused.metadata
                        mattes = AGFaceMaskGenerator.SemanticMattes.from(photo: fused.referencePhoto)

                    case .photonHDR:
                        let fused = try self.photonEngine.fuseBayerBracket(
                            photos: capturedPhotos,
                            evBiases: evBiases,
                            gyroRates: gyroRates,
                            isFrontCamera: isFront,
                            config: cfg.photonHDR
                        )
                        baseImage = fused.image
                        metadata = fused.metadata
                        mattes = nil
                    }

                    let exifOrient = AGPhotonHDRFusionEngine.extractEXIFOrientation(from: metadata, fallback: 6)
                    let cgOrient = CGImagePropertyOrientation(rawValue: exifOrient) ?? .right

                    var finalImage = baseImage
                    if retouchMode != .off {
                        self.callbacks.onStateChanged(.processing(mode: mode, stage: "Natural face retouching..."))
                        finalImage = self.retouchEngine.process(
                            image: baseImage,
                            mode: retouchMode,
                            orientation: cgOrient,
                            mattes: mattes,
                            config: cfg.faceRetouch
                        )
                    }

                    self.callbacks.onStateChanged(.processing(mode: mode, stage: "Encoding Display P3 HEIF..."))
                    let encoded = try self.photoSaver.encodePhotoData(
                        image: finalImage,
                        metadata: metadata,
                        quality: cfg.systemHealth.heifCompressionQuality
                    )

                    let orientedPreview = finalImage.oriented(forExifOrientation: Int32(exifOrient))
                    if let thumb = self.photoSaver.makePreviewThumbnail(from: orientedPreview) {
                        self.callbacks.onThumbnailReady(AGUnsafeSendableBox(thumb))
                    }

                    self.saveFinalData(encoded.data, uti: encoded.uti)
                } catch {
                    self.finishBusyState(with: .failed(error.localizedDescription))
                }
            }
        }
    }

    private func saveFinalData(_ data: Data, uti: UTType) {
        Task { [weak self] in
            guard let self else { return }
            do {
                try await self.photoSaver.saveToPhotoLibrary(imageData: data, uti: uti)
                self.finishBusyState(with: .idle)
            } catch {
                self.finishBusyState(with: .failed(error.localizedDescription))
            }
        }
    }

    private func storeDelegate(_ delegate: AGPhotoCaptureSessionDelegate, for uniqueID: Int64) {
        stateLock.withLock { $0.activeDelegates[uniqueID] = delegate }
    }

    private func removeDelegate(for uniqueID: Int64) {
        stateLock.withLock { _ = $0.activeDelegates.removeValue(forKey: uniqueID) }
    }

    private func cancelAllPendingCaptures() {
        let delegates = stateLock.withLock { state -> [AGPhotoCaptureSessionDelegate] in
            let list = Array(state.activeDelegates.values)
            state.activeDelegates.removeAll()
            state.isCapturing = false
            return list
        }
        delegates.forEach { $0.cancel(silent: true) }
        callbacks.onStateChanged(.idle)
    }

    private func finishBusyState(with nextState: AGCaptureState) {
        stateLock.withLock { $0.isCapturing = false }
        callbacks.onStateChanged(nextState)
    }
}

extension AGCaptureEngine: AVCaptureVideoDataOutputSampleBufferDelegate {
    public func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let (show, thermal, cfg) = stateLock.withLock { ($0.showHistogram, $0.thermalLevel, $0.tuningConfig) }
        guard show, let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        if let data = histogramProcessor.processIfReady(
            pixelBuffer: pixelBuffer,
            thermalLevel: thermal,
            config: cfg.systemHealth
        ) {
            callbacks.onHistogramUpdated(data)
        }
    }
}
