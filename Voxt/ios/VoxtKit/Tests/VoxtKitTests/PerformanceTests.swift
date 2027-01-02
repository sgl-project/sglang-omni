import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

/// Deterministic performance regression tests and throughput measurements.
/// Budgets are intentionally generous for debug builds and slow CI runners while
/// catching order-of-magnitude regressions (unpooled buffers, per-tick disk reads,
/// uncached bundle lookups, etc.).
@Suite struct PerformanceTests {
    @Test func wavEncode60SecondsPerformance() {
        let count = Recording.sampleRate * 60 // 960,000 samples (~1.92 MB WAV)
        var samples = [Float](repeating: 0, count: count)
        for i in 0..<count {
            samples[i] = Float((i % 200) - 100) / 100.0
        }
        samples[0] = 0
        samples[1] = 1.5
        samples[2] = -1.5

        let clock = ContinuousClock()
        var encoded = Data()
        let elapsed = clock.measure {
            encoded = WAV.encode(samples, sampleRate: Recording.sampleRate)
        }

        #expect(encoded.count == 44 + count * 2)
        #expect(String(decoding: encoded[0..<4], as: UTF8.self) == "RIFF")
        #expect(String(decoding: encoded[8..<16], as: UTF8.self) == "WAVEfmt ")
        #expect(String(decoding: encoded[36..<40], as: UTF8.self) == "data")
        let firstThree = encoded[44..<50].withUnsafeBytes { bytes in
            (0..<3).map { Int16(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 2, as: Int16.self)) }
        }
        #expect(firstThree == [0, Int16.max, -Int16.max])
        #expect(elapsed < .milliseconds(Int(500 * ciSlack)), "60s WAV.encode took \(elapsed)")
    }

    @Test func appLocalization2000CallsPerformance() {
        // Warm cache once, then measure 2,000 lookups alternating locales.
        #expect(KeyboardView.localized("Transcribe", language: "zh-Hans") == "转录")
        #expect(KeyboardView.localized("Translate", language: "en") == "Translate")

        let clock = ContinuousClock()
        var matched = 0
        let elapsed = clock.measure {
            for i in 0..<2_000 {
                if i.isMultiple(of: 2) {
                    if KeyboardView.localized("Transcribe", language: "zh-Hans") == "转录" {
                        matched += 1
                    }
                } else {
                    if KeyboardView.localized("Translate", language: "en") == "Translate" {
                        matched += 1
                    }
                }
            }
        }

        #expect(matched == 2_000)
        #expect(elapsed < .milliseconds(250), "2,000 AppLocalization lookups took \(elapsed)")
    }

    @Test func historyStore500EntriesAddAndCachedReadsPerformance() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        // Seed 500 entries on disk once, then measure add() + rapid cached entries().
        let seed = (0..<500).map { i in
            HistoryEntry(
                feature: .transcribe,
                speech: "Sample spoken sentence number \(i) for history performance measurement.",
                result: "Sample polished sentence number \(i) for history performance measurement.",
                seconds: 3.2
            )
        }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        try encoder.encode(seed).write(to: dir.appendingPathComponent("history.json"), options: .atomic)

        let store = HistoryStore(directory: dir, limit: 500)
        #expect(store.entries().count == 500)

        let clock = ContinuousClock()
        let addElapsed = clock.measure {
            for i in 0..<10 {
                let entry = HistoryEntry(feature: .transcribe, speech: "new \(i)", result: "NEW \(i)", seconds: 1.0)
                _ = try? store.add(entry)
            }
        }
        let readElapsed = clock.measure {
            for _ in 0..<100 {
                _ = store.entries()
            }
        }

        let current = store.entries()
        #expect(current.count == 500)
        #expect(current.first?.result == "NEW 9")
        #expect(addElapsed < .milliseconds(750), "10 HistoryStore.add calls at 500 entries took \(addElapsed)")
        #expect(readElapsed < .milliseconds(250), "100 cached HistoryStore.entries calls at 500 entries took \(readElapsed)")

        // External disk edits must invalidate the in-memory cache immediately.
        let external = [HistoryEntry(feature: .rewrite, speech: "ext", result: "EXTERNAL")]
        try encoder.encode(external).write(to: dir.appendingPathComponent("history.json"), options: .atomic)
        #expect(store.entries().map(\.result) == ["EXTERNAL"])
    }

    @Test func takeStoreAppendAndReadPerformance() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let take = try store.begin(feature: .transcribe, source: "")
        // 5 chunks × 2 seconds each = 10 seconds (160,000 samples).
        let chunk = [Float](repeating: 0.25, count: Recording.sampleRate * 2)

        let clock = ContinuousClock()
        var loaded = Recording(samples: [])
        let elapsed = clock.measure {
            for _ in 0..<5 {
                try? store.append(chunk[...], to: take.id)
            }
            if let rec = try? store.recording(take.id) {
                loaded = rec
            }
        }

        #expect(loaded.samples.count == Recording.sampleRate * 10)
        #expect(abs((loaded.samples.first ?? 0) - 0.25) < 0.001)
        #expect(elapsed < .milliseconds(500), "10s TakeStore append+read took \(elapsed)")
    }

    @Test func dictationChannelRoundTripPerformance() throws {
        let channel = testChannel()
        defer { try? FileManager.default.removeItem(at: channel.directory) }

        let clock = ContinuousClock()
        var verified = 0
        let elapsed = clock.measure {
            for i in 1...100 {
                let state = DictationState(
                    phase: .recording,
                    feature: .transcribe,
                    level: Float(i % 10) / 10.0,
                    result: "",
                    resultID: 0,
                    message: "",
                    command: i,
                    aliveUntil: Date(timeIntervalSince1970: 2_000_000_000)
                )
                let cmd = DictationCommand(id: i, action: .start, feature: .transcribe)
                if (try? channel.publish(state)) != nil,
                   channel.state()?.command == i,
                   (try? channel.send(cmd)) != nil,
                   channel.command()?.id == i {
                    verified += 1
                }
            }
        }

        #expect(verified == 100)
        #expect(elapsed < .milliseconds(750), "100 DictationChannel round-trips took \(elapsed)")
    }

    @Test func micRecorderLevelThroughputAndThrottling() {
        // Throughput: 1,000 buffers of ~21 ms (341 samples at 16 kHz).
        let chunk = (0..<341).map { i in sin(Float(i) * 0.1) * 0.5 }
        let clock = ContinuousClock()
        var last: Float = 0
        let elapsed = clock.measure {
            for _ in 0..<1_000 {
                last = MicRecorder.level(chunk)
            }
        }
        #expect(last > 0.5 && last <= 1.0)
        #expect(elapsed < .milliseconds(250), "1,000 MicRecorder.level calls took \(elapsed)")

        // Deterministic throttling: 48 buffers at ~47 Hz (every 21 ms over 1s)
        // must keep all samples while firing onLevel at most 20 times/sec.
        final class FakeClock: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 10.0
            var now: TimeInterval {
                get { lock.withLock { value } }
                set { lock.withLock { value = newValue } }
            }
        }
        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 0
            func increment() { lock.withLock { value += 1 } }
            var count: Int { lock.withLock { value } }
        }

        let fakeClock = FakeClock()
        let recorder = MicRecorder(clock: { fakeClock.now })
        let delivered = Counter()
        recorder.record(onLevel: { _ in delivered.increment() }, onInterrupted: {})

        chunk.withUnsafeBufferPointer { ptr in
            for i in 0..<48 {
                fakeClock.now = 10.0 + Double(i) * 0.021
                if let callback = recorder.append(ptr) {
                    callback(MicRecorder.level(ptr))
                }
            }
        }
        let recording = recorder.stop()
        #expect(recording.samples.count == 48 * chunk.count)
        #expect(delivered.count >= 15 && delivered.count <= 20, "expected <=20 Hz level updates, got \(delivered.count)")
    }

    @MainActor
    @Test func appModelLanguageCacheMatchesCatalogue() async {
        let previous = UILanguage.current
        defer { UILanguage.current = previous }

        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = AppModel(core: VoxtCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(),
                             directory: dir, saveDelay: .zero, microphoneAllowed: { true })
        await model.loadCatalogues()
        #expect(model.languages.count >= 50)
        model.settings.general.language = "en"
        #expect(model.languageName("en") == "English")
        #expect(model.languageName("zh") == "Chinese")
        #expect(model.languageName("xx") == "xx")

        model.settings.general.language = "zh-Hans"
        #expect(model.languageName("zh") == "中文")
        let englishChinese = model.languages.first { $0.code == "en" }?.chinese
        #expect(englishChinese != nil && model.languageName("en") == englishChinese)
    }
}
