import SwiftUI
import AVFoundation

public struct AGCameraPreviewView: UIViewRepresentable {
    public let session: AVCaptureSession
    public let onTapFocus: (CGPoint) -> Void

    public init(session: AVCaptureSession, onTapFocus: @escaping (CGPoint) -> Void) {
        self.session = session
        self.onTapFocus = onTapFocus
    }

    public func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        view.onTap = onTapFocus
        return view
    }

    public func updateUIView(_ uiView: PreviewUIView, context: Context) {
        if uiView.previewLayer.session !== session {
            uiView.previewLayer.session = session
        }
        uiView.onTap = onTapFocus
    }

    public final class PreviewUIView: UIView {
        public override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        public var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
        public var onTap: ((CGPoint) -> Void)?

        public override init(frame: CGRect) {
            super.init(frame: frame)
            backgroundColor = .black
            let tap = UITapGestureRecognizer(target: self, action: #selector(handleTap(_:)))
            addGestureRecognizer(tap)
        }

        required init?(coder: NSCoder) {
            fatalError("init(coder:) has not been implemented")
        }

        @objc private func handleTap(_ gesture: UITapGestureRecognizer) {
            let loc = gesture.location(in: self)
            let devicePt = previewLayer.captureDevicePointConverted(fromLayerPoint: loc)
            onTap?(devicePt)
        }
    }
}
