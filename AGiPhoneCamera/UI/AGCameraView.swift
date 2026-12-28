import SwiftUI

public struct AGCameraView: View {
    @StateObject private var viewModel = AGCameraViewModel()

    public init() {}

    public var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            AGCameraPreviewView(session: viewModel.engine.session) { pt in
                viewModel.tapToFocus(normalizedPoint: pt)
            }
            .ignoresSafeArea()

            VStack(spacing: 12) {
                topStatusBar
                if viewModel.proSettings.showLiveHistogram {
                    HStack {
                        Spacer()
                        liveHistogramOverlay
                    }
                    .padding(.horizontal, 14)
                }

                Spacer()

                if case .processing(_, let stage) = viewModel.captureState {
                    Text(stage)
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                        .foregroundStyle(.white)
                } else if case .failed(let msg) = viewModel.captureState {
                    Text(msg)
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 6)
                        .background(Color.red.opacity(0.85), in: Capsule())
                        .foregroundStyle(.white)
                }

                if viewModel.showProDrawer {
                    proControlsDrawer
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                }

                lensSelectorBar
                modeSelectorBar
                shutterControlsBar
            }
            .padding(.bottom, 18)
        }
        .onAppear { viewModel.onAppear() }
        .onDisappear { viewModel.onDisappear() }
    }

    private var topStatusBar: some View {
        HStack(spacing: 10) {
            Button {
                withAnimation(.easeInOut(duration: 0.2)) {
                    viewModel.showProDrawer.toggle()
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "camera.aperture")
                    Text(apertureBadgeText)
                }
                .font(.caption.weight(.bold))
                .foregroundStyle(viewModel.capabilities.supportsVariableAperture ? .yellow : .white)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.black.opacity(0.55), in: Capsule())
            }

            Spacer()

            Menu {
                ForEach(AGFaceRetouchMode.allCases) { mode in
                    Button {
                        viewModel.retouchMode = mode
                    } label: {
                        Label(mode.rawValue, systemImage: viewModel.retouchMode == mode ? "checkmark" : "face.smiling")
                    }
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "sparkles")
                    Text("Skin: \(viewModel.retouchMode.rawValue)")
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(viewModel.retouchMode == .off ? .white.opacity(0.8) : .mint)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(.black.opacity(0.55), in: Capsule())
            }

            if viewModel.thermalLevel != .nominal {
                Text(viewModel.thermalLevel.label)
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.orange)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(.black.opacity(0.65), in: Capsule())
            }

            Button {
                withAnimation(.easeInOut(duration: 0.2)) {
                    viewModel.showProDrawer.toggle()
                }
            } label: {
                Text("PRO")
                    .font(.caption.weight(.black))
                    .foregroundStyle(viewModel.showProDrawer ? .black : .white)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(viewModel.showProDrawer ? Color.yellow : Color.black.opacity(0.55), in: Capsule())
            }
        }
        .padding(.horizontal, 14)
        .padding(.top, 8)
    }

    private var apertureBadgeText: String {
        if viewModel.capabilities.supportsVariableAperture {
            return viewModel.proSettings.aperture.label
        }
        return String(format: "ƒ/%.2f", viewModel.capabilities.currentAperture)
    }

    private var shutterLabelText: String {
        let sec = max(viewModel.proSettings.shutterDurationSeconds, 0.0001)
        if sec >= 0.5 {
            return String(format: "%.1fs", sec)
        }
        let denom = max(Int((1.0 / sec).rounded()), 1)
        return "1/\(denom)s"
    }

    private var liveHistogramOverlay: some View {
        VStack(alignment: .trailing, spacing: 2) {
            Canvas { context, size in
                let bins = viewModel.histogram.lumaBins
                guard !bins.isEmpty else { return }
                let barW = size.width / CGFloat(bins.count)
                var path = Path()
                path.move(to: CGPoint(x: 0, y: size.height))
                for (i, val) in bins.enumerated() {
                    let x = CGFloat(i) * barW
                    let y = size.height * (1.0 - CGFloat(min(max(val, 0), 1)))
                    path.addLine(to: CGPoint(x: x, y: y))
                }
                path.addLine(to: CGPoint(x: size.width, y: size.height))
                path.closeSubpath()
                context.fill(path, with: .color(.white.opacity(0.75)))
            }
            .frame(width: 112, height: 38)
            .padding(5)
            .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 8))
            .overlay(
                HStack {
                    Circle().fill(viewModel.histogram.isShadowClipped ? .blue : .clear).frame(width: 6, height: 6)
                    Spacer()
                    Circle().fill(viewModel.histogram.isHighlightClipped ? .red : .clear).frame(width: 6, height: 6)
                }
                .padding(4),
                alignment: .top
            )
        }
    }

    private var proControlsDrawer: some View {
        let minEV = viewModel.capabilities.minExposureBias
        let maxEV = max(viewModel.capabilities.maxExposureBias, minEV + 0.5)
        let minISO = viewModel.capabilities.minISO
        let maxISO = max(viewModel.capabilities.maxISO, minISO + 50.0)

        return VStack(spacing: 10) {
            if viewModel.capabilities.supportsVariableAperture {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        Text("Aperture")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.white.opacity(0.7))
                        ForEach(AGAperturePreset.standardPresets) { preset in
                            Button(preset.label) {
                                viewModel.proSettings.aperture = preset
                                viewModel.syncProSettings()
                            }
                            .font(.caption.weight(.bold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(viewModel.proSettings.aperture == preset ? Color.yellow : Color.white.opacity(0.15), in: Capsule())
                            .foregroundStyle(viewModel.proSettings.aperture == preset ? .black : .white)
                        }
                    }
                }
            }

            // Auto EV vs Full Manual Shutter & ISO
            HStack(spacing: 10) {
                Toggle("Manual Exp", isOn: $viewModel.proSettings.isManualExposure)
                    .toggleStyle(.button)
                    .font(.caption2.weight(.bold))
                    .tint(.yellow)
                    .onChange(of: viewModel.proSettings.isManualExposure) { _, _ in
                        viewModel.syncProSettings()
                    }

                if !viewModel.proSettings.isManualExposure {
                    Text(String(format: "EV %+.1f", viewModel.proSettings.exposureBiasEV))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.white)
                        .frame(width: 58, alignment: .leading)
                    Slider(value: $viewModel.proSettings.exposureBiasEV, in: minEV...maxEV, step: 0.1)
                        .tint(.yellow)
                        .onChange(of: viewModel.proSettings.exposureBiasEV) { _, _ in
                            viewModel.syncProSettings()
                        }
                } else {
                    Text("ISO \(Int(viewModel.proSettings.iso)) · \(shutterLabelText)")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.yellow)
                    Spacer()
                }
            }

            if viewModel.proSettings.isManualExposure {
                // Logarithmic Shutter Speed Slider: -12 (1/4096s) to -1 (1/2s)
                HStack(spacing: 10) {
                    Text(shutterLabelText)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.white)
                        .frame(width: 58, alignment: .leading)
                    Slider(
                        value: Binding(
                            get: { log2(max(viewModel.proSettings.shutterDurationSeconds, 1.0 / 4096.0)) },
                            set: { viewModel.proSettings.shutterDurationSeconds = pow(2.0, $0) }
                        ),
                        in: -12.0...(-1.0)
                    )
                    .tint(.yellow)
                    .onChange(of: viewModel.proSettings.shutterDurationSeconds) { _, _ in
                        viewModel.syncProSettings()
                    }
                }

                // ISO Slider
                HStack(spacing: 10) {
                    Text("ISO \(Int(viewModel.proSettings.iso))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.white)
                        .frame(width: 58, alignment: .leading)
                    Slider(value: $viewModel.proSettings.iso, in: minISO...maxISO)
                        .tint(.yellow)
                        .onChange(of: viewModel.proSettings.iso) { _, _ in
                            viewModel.syncProSettings()
                        }
                }
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 8) {
                    ForEach(AGWhiteBalancePreset.quickPresets) { wb in
                        Button(wb.label) {
                            viewModel.proSettings.whiteBalance = wb
                            viewModel.syncProSettings()
                        }
                        .font(.caption2.weight(.bold))
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(viewModel.proSettings.whiteBalance == wb ? Color.cyan : Color.white.opacity(0.14), in: Capsule())
                        .foregroundStyle(viewModel.proSettings.whiteBalance == wb ? .black : .white)
                    }

                    if viewModel.capabilities.supports48MP {
                        Toggle("48MP", isOn: $viewModel.proSettings.prefer48MPWhenSupported)
                            .toggleStyle(.button)
                            .font(.caption2.weight(.bold))
                            .tint(.yellow)
                    }

                    if viewModel.capabilities.supportsLensLockAPI {
                        Toggle("Lens Lock", isOn: $viewModel.proSettings.isLensLocked)
                            .toggleStyle(.button)
                            .font(.caption2.weight(.bold))
                            .tint(.orange)
                            .onChange(of: viewModel.proSettings.isLensLocked) { _, _ in
                                viewModel.syncProSettings()
                            }
                    }

                    if viewModel.capabilities.supportsSubjectTrackingAPI {
                        Toggle("Track", isOn: $viewModel.proSettings.isSubjectTrackingEnabled)
                            .toggleStyle(.button)
                            .font(.caption2.weight(.bold))
                            .tint(.green)
                            .onChange(of: viewModel.proSettings.isSubjectTrackingEnabled) { _, _ in
                                viewModel.syncProSettings()
                            }
                    }

                    Toggle("Hist", isOn: $viewModel.proSettings.showLiveHistogram)
                        .toggleStyle(.button)
                        .font(.caption2.weight(.bold))
                        .tint(.white)
                        .onChange(of: viewModel.proSettings.showLiveHistogram) { _, _ in
                            viewModel.syncProSettings()
                        }
                }
            }
        }
        .padding(12)
        .background(.black.opacity(0.76), in: RoundedRectangle(cornerRadius: 16))
        .padding(.horizontal, 14)
    }

    private var lensSelectorBar: some View {
        HStack(spacing: 10) {
            ForEach(viewModel.capabilities.availableLenses) { lens in
                Button {
                    viewModel.selectLens(lens)
                } label: {
                    Text(lens.rawValue)
                        .font(.caption.weight(.bold))
                        .foregroundStyle(viewModel.selectedLens == lens ? .yellow : .white)
                        .frame(width: 38, height: 38)
                        .background(
                            Circle().fill(viewModel.selectedLens == lens ? Color.black.opacity(0.8) : Color.black.opacity(0.45))
                        )
                        .overlay(
                            Circle().stroke(viewModel.selectedLens == lens ? Color.yellow : Color.clear, lineWidth: 1.5)
                        )
                }
            }
        }
    }

    private var modeSelectorBar: some View {
        HStack(spacing: 8) {
            ForEach(AGCaptureMode.allCases) { mode in
                Button {
                    viewModel.captureMode = mode
                } label: {
                    Text(mode.shortLabel)
                        .font(.caption.weight(.bold))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 7)
                        .background(
                            Capsule().fill(viewModel.captureMode == mode ? Color.yellow : Color.black.opacity(0.55))
                        )
                        .foregroundStyle(viewModel.captureMode == mode ? .black : .white)
                }
            }
        }
    }

    private var shutterControlsBar: some View {
        HStack {
            Group {
                if let thumb = viewModel.latestThumbnail {
                    Image(uiImage: thumb)
                        .resizable()
                        .scaledToFill()
                } else {
                    Color.white.opacity(0.15)
                }
            }
            .frame(width: 52, height: 52)
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).stroke(.white.opacity(0.4), lineWidth: 1))

            Spacer()

            Button {
                viewModel.triggerCapture()
            } label: {
                ZStack {
                    Circle()
                        .stroke(.white, lineWidth: 4)
                        .frame(width: 76, height: 76)
                    Circle()
                        .fill(viewModel.captureState.isBusy ? Color.yellow.opacity(0.7) : Color.white)
                        .frame(width: 64, height: 64)
                    if viewModel.captureState.isBusy {
                        ProgressView()
                            .tint(.black)
                    }
                }
            }
            .disabled(viewModel.captureState.isBusy)

            Spacer()

            Button {
                viewModel.flipCamera()
            } label: {
                Image(systemName: "arrow.triangle.2.circlepath.camera")
                    .font(.title3.weight(.semibold))
                    .foregroundStyle(.white)
                    .frame(width: 52, height: 52)
                    .background(.black.opacity(0.55), in: Circle())
            }
        }
        .padding(.horizontal, 28)
    }
}
