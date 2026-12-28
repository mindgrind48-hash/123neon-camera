import Foundation
import CoreMotion
import os

/// Thread-safe gyroscope sampler that records device rotation rate during multi-frame
/// Photon HDR brackets to select the sharpest reference frame and reject motion blur.
public final class AGMotionStabilityMonitor: @unchecked Sendable {
    public struct MotionSample: Sendable, Equatable {
        public let timestamp: TimeInterval
        public let rotationMagnitudeRadPerSec: Double

        public init(timestamp: TimeInterval, rotationMagnitudeRadPerSec: Double) {
            self.timestamp = timestamp
            self.rotationMagnitudeRadPerSec = rotationMagnitudeRadPerSec
        }
    }

    private let motionManager = CMMotionManager()
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.name = "com.opcamera.motion"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInteractive
        return q
    }()

    private let lock = OSAllocatedUnfairLock(initialState: [MotionSample]())
    private let maxSamples = 200

    public init() {}

    public func startMonitoring() {
        guard motionManager.isGyroAvailable, !motionManager.isGyroActive else { return }
        motionManager.gyroUpdateInterval = 1.0 / 100.0
        motionManager.startGyroUpdates(to: queue) { [weak self] data, _ in
            guard let self, let data else { return }
            let rate = data.rotationRate
            let mag = sqrt(rate.x * rate.x + rate.y * rate.y + rate.z * rate.z)
            let sample = MotionSample(timestamp: Date().timeIntervalSinceReferenceDate, rotationMagnitudeRadPerSec: mag)
            self.lock.withLock { buffer in
                buffer.append(sample)
                if buffer.count > self.maxSamples {
                    buffer.removeFirst(buffer.count - self.maxSamples)
                }
            }
        }
    }

    public func stopMonitoring() {
        if motionManager.isGyroActive {
            motionManager.stopGyroUpdates()
        }
        lock.withLock { $0.removeAll() }
    }

    public func rotationRate(around timestamp: TimeInterval, windowSec: TimeInterval = 0.04) -> Double {
        let snapshot = lock.withLock { $0 }
        return Self.computeRotationRate(samples: snapshot, around: timestamp, windowSec: windowSec)
    }

    public static func computeRotationRate(
        samples: [MotionSample],
        around timestamp: TimeInterval,
        windowSec: TimeInterval = 0.04
    ) -> Double {
        guard !samples.isEmpty else { return 0.0 }
        let matched = samples.filter { abs($0.timestamp - timestamp) <= windowSec }
        if !matched.isEmpty {
            let sum = matched.reduce(0.0) { $0 + $1.rotationMagnitudeRadPerSec }
            return sum / Double(matched.count)
        }
        if let nearest = samples.min(by: { abs($0.timestamp - timestamp) < abs($1.timestamp - timestamp) }) {
            return nearest.rotationMagnitudeRadPerSec
        }
        return 0.0
    }

    public static func selectReferenceFrameIndex(
        gyroRates: [Double],
        evBiases: [Float],
        maxAcceptableGyro: Double
    ) -> Int {
        let count = min(gyroRates.count, evBiases.count)
        guard count > 0 else { return 0 }

        var bestIndex = 0
        var bestScore = Double.greatestFiniteMagnitude

        for i in 0..<count {
            let motionPenalty = gyroRates[i] / max(maxAcceptableGyro, 0.05)
            let evPenalty = abs(Double(evBiases[i])) * 0.65
            let score = motionPenalty + evPenalty
            if score < bestScore {
                bestScore = score
                bestIndex = i
            }
        }
        return bestIndex
    }
}
