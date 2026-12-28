import Foundation
import SwiftUI
import UIKit

@MainActor
public final class AGCameraViewModel: ObservableObject {
    @Published public var captureMode: AGCaptureMode = .photonHDR
    @Published public var retouchMode: AGFaceRetouchMode = .subtle
    @Published public var selectedLens: AGProLensOption = .main1x
    @Published public var proSettings = AGProManualSettings()
    @Published public var capabilities = AGDeviceCapabilities()
    @Published public var captureState: AGCaptureState = .idle
    @Published public var histogram: AGHistogramData = .empty
    @Published public var thermalLevel: AGThermalThrottleLevel = .nominal
    @Published public var latestThumbnail: UIImage? = nil
    @Published public var showProDrawer: Bool = false

    private final class WeakRef: @unchecked Sendable {
        weak var vm: AGCameraViewModel?
    }

    public let engine: AGCaptureEngine

    public init() {
        let ref = WeakRef()
        let callbacks = AGCaptureEngine.Callbacks(
            onCapabilitiesChanged: { caps in
                Task { @MainActor in
                    ref.vm?.applyUpdatedCapabilities(caps)
                }
            },
            onStateChanged: { state in
                Task { @MainActor in ref.vm?.captureState = state }
            },
            onHistogramUpdated: { hist in
                Task { @MainActor in ref.vm?.histogram = hist }
            },
            onThermalChanged: { level in
                Task { @MainActor in ref.vm?.thermalLevel = level }
            },
            onThumbnailReady: { boxedImage in
                Task { @MainActor in ref.vm?.latestThumbnail = boxedImage.value }
            }
        )
        self.engine = AGCaptureEngine(callbacks: callbacks)
        ref.vm = self
    }

    private func applyUpdatedCapabilities(_ caps: AGDeviceCapabilities) {
        self.capabilities = caps
        // Clamp manual controls strictly within the active camera's legal hardware bounds
        proSettings.iso = min(max(proSettings.iso, caps.minISO), caps.maxISO)
        proSettings.exposureBiasEV = min(max(proSettings.exposureBiasEV, caps.minExposureBias), caps.maxExposureBias)
        proSettings.shutterDurationSeconds = min(
            max(proSettings.shutterDurationSeconds, caps.minExposureDurationSec),
            caps.maxExposureDurationSec
        )
        if !caps.supportsVariableAperture {
            proSettings.aperture = .auto
        }
        if !caps.availableLenses.contains(selectedLens) {
            selectedLens = .main1x
        }
    }

    public func onAppear() {
        engine.start()
    }

    public func onDisappear() {
        engine.stop()
    }

    public func triggerCapture() {
        guard !captureState.isBusy else { return }
        engine.capturePhoto(mode: captureMode, retouchMode: retouchMode, proSettings: proSettings)
    }

    public func selectLens(_ lens: AGProLensOption) {
        selectedLens = lens
        engine.selectLens(lens)
    }

    public func flipCamera() {
        engine.toggleCameraPosition()
        selectedLens = .main1x
    }

    public func syncProSettings() {
        engine.applyProSettings(proSettings)
    }

    public func tapToFocus(normalizedPoint: CGPoint) {
        engine.focusAndExpose(at: normalizedPoint)
    }
}
