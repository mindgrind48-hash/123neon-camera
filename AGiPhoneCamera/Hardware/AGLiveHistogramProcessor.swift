import Foundation
import Accelerate
import CoreVideo
import os

/// Off-main-thread Accelerate (vImage) RGB + Luma live histogram calculator with thermal throttling.
public final class AGLiveHistogramProcessor: @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock(initialState: TimeInterval(0))
    private let binCount = 64

    public init() {}

    public func processIfReady(
        pixelBuffer: CVPixelBuffer,
        thermalLevel: AGThermalThrottleLevel,
        config: OPCameraTuningConfig.SystemHealth
    ) -> AGHistogramData? {
        let targetFPS = thermalLevel == .nominal ? config.histogramNominalFPS : config.histogramThrottledFPS
        let minInterval = 1.0 / max(targetFPS, 1.0)
        let now = CFAbsoluteTimeGetCurrent()

        let shouldRun = lock.withLock { lastTime -> Bool in
            if now - lastTime >= minInterval {
                lastTime = now
                return true
            }
            return false
        }
        guard shouldRun else { return nil }

        guard CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA else {
            return nil
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)

        var srcBuffer = vImage_Buffer(
            data: baseAddress,
            height: vImagePixelCount(height),
            width: vImagePixelCount(width),
            rowBytes: rowBytes
        )

        var blueHist = [vImagePixelCount](repeating: 0, count: 256)
        var greenHist = [vImagePixelCount](repeating: 0, count: 256)
        var redHist = [vImagePixelCount](repeating: 0, count: 256)
        var alphaHist = [vImagePixelCount](repeating: 0, count: 256)

        let err: vImage_Error = blueHist.withUnsafeMutableBufferPointer { bPtr in
            greenHist.withUnsafeMutableBufferPointer { gPtr in
                redHist.withUnsafeMutableBufferPointer { rPtr in
                    alphaHist.withUnsafeMutableBufferPointer { aPtr in
                        var ptrs: [UnsafeMutablePointer<vImagePixelCount>?] = [
                            bPtr.baseAddress, gPtr.baseAddress, rPtr.baseAddress, aPtr.baseAddress
                        ]
                        return ptrs.withUnsafeMutableBufferPointer { histArrayPtr in
                            vImageHistogramCalculation_ARGB8888(
                                &srcBuffer,
                                histArrayPtr.baseAddress!,
                                vImage_Flags(kvImageNoFlags)
                            )
                        }
                    }
                }
            }
        }

        guard err == kvImageNoError else { return nil }

        let totalPixels = max(Float(width * height), 1.0)
        let stride = 256 / binCount

        var rBins = [Float](repeating: 0, count: binCount)
        var gBins = [Float](repeating: 0, count: binCount)
        var bBins = [Float](repeating: 0, count: binCount)
        var lBins = [Float](repeating: 0, count: binCount)

        for bin in 0..<binCount {
            var rSum: Float = 0
            var gSum: Float = 0
            var bSum: Float = 0
            for offset in 0..<stride {
                let idx = bin * stride + offset
                rSum += Float(redHist[idx])
                gSum += Float(greenHist[idx])
                bSum += Float(blueHist[idx])
            }
            rBins[bin] = rSum
            gBins[bin] = gSum
            bBins[bin] = bSum
            lBins[bin] = 0.2126 * rSum + 0.7152 * gSum + 0.0722 * bSum
        }

        let maxVal = max(lBins.max() ?? 1.0, max(rBins.max() ?? 1.0, max(gBins.max() ?? 1.0, bBins.max() ?? 1.0)), 1.0)
        for i in 0..<binCount {
            rBins[i] /= maxVal
            gBins[i] /= maxVal
            bBins[i] /= maxVal
            lBins[i] /= maxVal
        }

        let highlightClipRatio = Float(redHist[255] + greenHist[255] + blueHist[255]) / (3.0 * totalPixels)
        let shadowClipRatio = Float(redHist[0] + greenHist[0] + blueHist[0]) / (3.0 * totalPixels)

        return AGHistogramData(
            lumaBins: lBins,
            redBins: rBins,
            greenBins: gBins,
            blueBins: bBins,
            isHighlightClipped: highlightClipRatio > 0.015,
            isShadowClipped: shadowClipRatio > 0.025
        )
    }
}
