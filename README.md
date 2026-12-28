# OPcamera

OPcamera is an iOS camera app prototype built with Swift, AVFoundation, Core Image, Vision, and Metal.

## Project contents

- AVFoundation camera capture and device capability detection
- Native processed-photo capture and bracketed HEIF HDR
- Experimental Bayer RAW multi-frame Photon HDR using Metal
- Optional Vision-guided facial retouch with Metal processing
- Manual exposure, white balance, lens selection, and a live histogram
- Unit tests for selected math, orientation, and capture-state helpers

## Build

1. Use a Mac with Xcode installed.
2. Install XcodeGen: `brew install xcodegen`.
3. Generate the project: `xcodegen generate --spec project.yml`.
4. Open `OPcamera.xcodeproj` in Xcode, select the `AGiPhoneCamera` scheme, and build for an iPhone or iOS Simulator.
5. Run the `AGiPhoneCameraTests` test action.

The GitHub Actions workflow performs simulator tests, creates an unsigned device build, packages an IPA, and publishes the build when the workflow succeeds.

## Hardware and validation notes

Camera capabilities vary by iPhone model, iOS version, active camera, and capture format. Bayer RAW, semantic segmentation mattes, variable aperture, and lens switching are enabled only when the device reports support. The experimental RAW HDR and retouch pipelines still require on-device image-quality, memory, thermal, and battery testing.

An unsigned IPA is not installable like a normally signed App Store/TestFlight build. A valid signing profile and distribution process are needed for normal installation.
