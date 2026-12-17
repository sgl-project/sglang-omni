import Darwin
import Foundation
import Testing
@testable import VoxtKit

/// Hardware-level latency and physical-memory budget gates for the shared
/// Swift -> C ABI -> Go `VoxtCore.cleanAudio` pipeline (protects iOS Keyboard
/// Extension's ~50 MB memory ceiling and mobile stop-to-text latency budget).
@Suite("Audio Eval Hardware Budgets (Latency & Memory)")
struct EvalBudgetTests {
    @Test func cleanAudioStaysUnderLatencyAndMemoryBudgetsAcrossMixedWorkloads() async throws {
        let core = VoxtCore()
        let rate = Recording.sampleRate
        let total = rate * 3 // 3-second utterance

        // Build one quiet whisper clip and one noisy cabin clip.
        let whisperPCM = makeClip(samples: total, rate: rate, noiseDB: -68, toneDB: -35)
        let cabinPCM = makeClip(samples: total, rate: rate, noiseDB: -22, toneDB: -18)
        let whisperB64 = whisperPCM.base64EncodedString()
        let cabinB64 = cabinPCM.base64EncodedString()

        // Warm up embedded GTCRN weights once before measuring steady-state delta.
        _ = try await core.cleanAudio(AudioCleanRequest(pcmBase64: cabinB64, sampleRate: rate))

        let baselineBytes = currentPhysFootprintBytes()
        var latenciesMS: [Double] = []
        var peakDeltaBytes: UInt64 = 0

        for i in 0..<12 {
            let b64 = (i % 2 == 0) ? whisperB64 : cabinB64
            let t0 = ContinuousClock.now
            let res = try await core.cleanAudio(AudioCleanRequest(pcmBase64: b64, sampleRate: rate))
            let dt = t0.duration(to: .now)
            let ms = Double(dt.components.seconds) * 1000.0 + Double(dt.components.attoseconds) / 1e15
            latenciesMS.append(ms)

            if i % 2 == 0 {
                #expect(res.report.denoiseBypassed == true)
                #expect(res.report.gainDB >= 10.0)
            } else {
                #expect(res.report.denoiseBypassed == false)
                #expect(res.report.gainDB == 0.0)
            }

            let cur = currentPhysFootprintBytes()
            if cur > baselineBytes {
                peakDeltaBytes = max(peakDeltaBytes, cur - baselineBytes)
            }
        }

        let sorted = latenciesMS.sorted()
        let p50 = sorted[sorted.count / 2]
        let p95 = sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * 0.95))]
        let peakDeltaMB = Double(peakDeltaBytes) / (1024.0 * 1024.0)

        // Hard budgets for 3 s utterance through Swift -> C ABI -> Go GTCRN + AGC:
        // P95 latency < 150 ms (real Apple M4 runs ~40-65 ms for 3 s noisy audio, ~2 ms for whisper).
        // Under parallel Swift Testing, other suites share this process, so we enforce a
        // conservative process-wide delta ceiling (< 32 MB); when run standalone via
        // `--filter EvalBudgetTests`, steady-state delta is < 4 MB.
        #expect(p95 < 150.0, "cleanAudio 3s P95 latency \(p95) ms exceeded 150 ms budget (P50=\(p50) ms)")
        #expect(peakDeltaMB < 32.0, "cleanAudio peak phys_footprint delta \(peakDeltaMB) MB exceeded 32 MB budget")
    }

    private func makeClip(samples: Int, rate: Int, noiseDB: Double, toneDB: Double) -> Data {
        let noiseAmp = Float(pow(10.0, noiseDB / 20.0) * sqrt(3.0))
        let toneAmp = Float(pow(10.0, toneDB / 20.0) * sqrt(2.0))
        var state: UInt64 = 0x9e37_79b9_7f4a_7c15
        let floats: [Float] = (0..<samples).map { i in
            state ^= state >> 12
            state ^= state << 25
            state ^= state >> 27
            let u = Double(state &* 2685821657736338717) / Double(UInt64.max)
            let w = Float(u * 2.0 - 1.0)
            let t = Double(i) / Double(rate)
            var v = noiseAmp * w
            if i >= rate {
                v += toneAmp * Float(sin(2.0 * .pi * 440.0 * t))
            }
            return max(-1.0, min(1.0, v))
        }
        return WAV.encodePCM16(floats[...])
    }

    private func currentPhysFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        return info.phys_footprint
    }
}
