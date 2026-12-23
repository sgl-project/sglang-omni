import Foundation
import KotoLiveActivityKit
import Testing
@testable import VoxtBridge
@testable import VoxtKit

@Suite("WANG-324 KotoBench (kotobench/1) Harness & Guardrails")
struct KotoBenchTests {
    @Test("kotobench/1 JSON encodes unread optional metrics as explicit null (never omitted or fake 0)")
    func explicitNullEncodingForUnreadFields() throws {
        let report = KotoBenchReport(
            commit: "abc1234",
            device: "TestDevice",
            mode: .dictation,
            coldStartMs: nil,
            utterances: [
                KotoBenchUtterance(
                    id: "u1",
                    t0Anchor: "audio_end_or_first_voiced",
                    stagesMs: KotoBenchStagesMs(
                        audioCaptureReady: 12.4,
                        asrFirstPartial: nil,
                        asrFinal: 245.6,
                        llmFirstToken: nil,
                        llmDone: 510.2,
                        uiOrLiveActivityRendered: 521.8
                    ),
                    ttftMs: nil,
                    ttfaMs: nil,
                    audioDurationMs: 4200,
                    renderedChars: 42,
                    committedRewrites: 0,
                    droppedFrames: nil,
                    jankFrames: nil
                ),
            ],
            memory250ms: KotoBenchMemory250ms(
                mainAppPhysFootprintPeakMB: 142.5,
                mainAppAvailableMinMB: nil,
                keyboardExtPhysFootprintPeakMB: nil,
                liveActivityExtPhysFootprintPeakMB: nil,
                thermalStateMax: "nominal"
            )
        )

        let data = try report.encodedJSON()
        let obj = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(obj["schema"] as? String == "kotobench/1")
        #expect(obj["app"] as? String == "voxt-ios")
        #expect(obj["cold_start_ms"] is NSNull)

        let utterances = try #require(obj["utterances"] as? [[String: Any]])
        let u1 = try #require(utterances.first)
        #expect(u1["ttft_ms"] is NSNull)
        #expect(u1["ttfa_ms"] is NSNull)
        #expect(u1["dropped_frames"] is NSNull)
        #expect(u1["jank_frames"] is NSNull)

        let stages = try #require(u1["stages_ms"] as? [String: Any])
        #expect(stages["asr_first_partial"] is NSNull)
        #expect(stages["llm_first_token"] is NSNull)
        #expect((stages["asr_final"] as? Double) == 245.6)

        let mem = try #require(obj["memory_250ms"] as? [String: Any])
        #expect(mem["main_app_available_min_mb"] is NSNull)
        #expect(mem["keyboard_ext_phys_footprint_peak_mb"] is NSNull)
        #expect(mem["live_activity_ext_phys_footprint_peak_mb"] is NSNull)
        #expect(mem["thermal_state_max"] as? String == "nominal")
    }

    @Test("Monotonic waterfall computes non-negative millisecond deltas from uptimeNanoseconds")
    func monotonicWaterfallTimings() throws {
        var nowNs: UInt64 = 10_000_000_000
        var wf = KotoBenchWaterfall(nowNanoseconds: { nowNs })
        wf.markT0()

        nowNs += 18_200_000 // +18.2 ms
        wf.mark(.audioCaptureReady)

        nowNs += 126_800_000 // +145.0 ms total
        wf.mark(.asrFirstPartial)

        nowNs += 165_400_000 // +310.4 ms total
        wf.mark(.asrFinal)

        nowNs += 179_800_000 // +490.2 ms total
        wf.mark(.llmFirstToken)

        nowNs += 290_400_000 // +780.6 ms total
        wf.mark(.llmDone)

        nowNs += 21_500_000 // +802.1 ms total
        wf.mark(.uiOrLiveActivityRendered)

        let stages = wf.stagesMs()
        #expect(stages.audioCaptureReady == 18.2)
        #expect(stages.asrFirstPartial == 145.0)
        #expect(stages.asrFinal == 310.4)
        #expect(stages.llmFirstToken == 490.2)
        #expect(stages.llmDone == 780.6)
        #expect(stages.uiOrLiveActivityRendered == 802.1)
        #expect(wf.ttftMs == 490.2)
    }

    @Test("Commit horizon guard flags any rewrite of already-committed text")
    func commitHorizonGuardDetectsRewrites() {
        var clean = KotoBenchCommitHorizonGuard()
        clean.observe(committedPrefix: "我们下周三")
        clean.observe(committedPrefix: "我们下周三下午三点开个会")
        clean.observe(committedPrefix: "我们下周三下午三点开个会，讨论一下预算。")
        #expect(clean.committedRewrites == 0)

        var cheating = KotoBenchCommitHorizonGuard()
        cheating.observe(committedPrefix: "我们下周二下午三点")
        cheating.observe(committedPrefix: "我们下周三下午三点") // rewrote committed text!
        cheating.observe(committedPrefix: "我们下周三") // truncated committed text!
        #expect(cheating.committedRewrites == 2)
    }

    @Test("250ms memory sampler reads real phys_footprint and tracks thermal max")
    func memorySamplerMeasuresRealFootprint() async {
        let sampler = KotoBenchMemorySampler(intervalMs: 50)
        sampler.start()
        try? await Task.sleep(for: .milliseconds(160))
        let snap = sampler.stop()

        #expect((snap.peakPhysFootprintMB ?? 0) > 1.0)
        #expect(snap.sampleCount >= 2)
        #expect(["nominal", "fair", "serious", "critical"].contains(snap.thermalStateMax ?? ""))
    }

    @Test("Redlines mechanically reject Jetsam overruns, thermal spikes, fake offline stages, committed rewrites, jank, and truncation")
    func redlineValidatorEnforcesAllGuardrails() {
        let bad = KotoBenchReport(
            commit: "deadbeef",
            device: "iPhone 16 Pro",
            mode: .liveCaptions,
            coldStartMs: 320.0,
            utterances: [
                KotoBenchUtterance(
                    id: "u1",
                    t0Anchor: "audio_end_or_first_voiced",
                    stagesMs: KotoBenchStagesMs(asrFinal: 120.0, uiOrLiveActivityRendered: 140.0),
                    ttftMs: 120.0,
                    ttfaMs: nil,
                    audioDurationMs: 2000,
                    renderedChars: 4,
                    committedRewrites: 1,
                    droppedFrames: 2,
                    jankFrames: 1
                ),
            ],
            memory250ms: KotoBenchMemory250ms(
                mainAppPhysFootprintPeakMB: 2550.0,
                mainAppAvailableMinMB: 900.0,
                keyboardExtPhysFootprintPeakMB: 46.2,
                liveActivityExtPhysFootprintPeakMB: 26.4,
                thermalStateMax: "serious"
            )
        )

        let violations = KotoBenchRedlines.validate(bad, expectedTokensByID: ["u1": ["Omni"]], renderedTextByID: ["u1": "我们用。"])
        #expect(violations.contains { $0.contains("committed_rewrites") })
        #expect(violations.contains { $0.contains("dropped_frames") })
        #expect(violations.contains { $0.contains("jank_frames") })
        #expect(violations.contains { $0.contains("main_app_phys_footprint_peak_mb") })
        #expect(violations.contains { $0.contains("keyboard_ext") })
        #expect(violations.contains { $0.contains("live_activity_ext") })
        #expect(violations.contains { $0.contains("thermal_state_max") })
        #expect(violations.contains { $0.contains("missing expected token") })

        let cheatingDSP = KotoBenchReport(
            commit: "deadbeef",
            device: "macOS",
            mode: .dspOnly,
            coldStartMs: 100.0,
            utterances: [
                KotoBenchUtterance(
                    id: "u1",
                    stagesMs: KotoBenchStagesMs(
                        audioCaptureReady: 12.0,
                        asrFinal: 50.0,
                        llmDone: 60.0,
                        uiOrLiveActivityRendered: 62.0
                    ),
                    ttftMs: nil,
                    audioDurationMs: 2000,
                    renderedChars: 0,
                    committedRewrites: 0,
                    droppedFrames: nil,
                    jankFrames: nil
                ),
            ],
            memory250ms: KotoBenchMemory250ms(
                mainAppPhysFootprintPeakMB: 650.0,
                thermalStateMax: "critical"
            )
        )
        let dspViolations = KotoBenchRedlines.validate(cheatingDSP)
        #expect(dspViolations.contains { $0.contains("asr_final") })
        #expect(dspViolations.contains { $0.contains("llm_done") })
        #expect(dspViolations.contains { $0.contains("main_app_phys_footprint_peak_mb") })
        #expect(dspViolations.contains { $0.contains("thermal_state_max") })
    }

    @MainActor
    @Test("Fixed 5-clip 16 kHz WAV corpus replays through real VoxtCore DSP + LiveActivity sync and produces valid kotobench/1 JSON")
    func replayFixedCorpusAndEmitKotoBenchReport() async throws {
        let fixturesDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("BenchFixtures", isDirectory: true)
            .standardized

        let manifestURL = fixturesDir.appendingPathComponent("manifest.json")
        #expect(FileManager.default.fileExists(atPath: manifestURL.path), "Missing BenchFixtures/manifest.json")

        let manifest = try JSONDecoder().decode(KotoBenchFixtureManifest.self, from: Data(contentsOf: manifestURL))
        #expect(manifest.utterances.count >= 4 && manifest.utterances.count <= 6)

        final class BenchLiveDriver: VoxtLiveActivityDriving {
            var updates = 0
            func startOrUpdate(sessionId: String, title: String, state: KotoLiveState) { updates += 1 }
            func end() {}
        }

        let core = VoxtCore()
        let driver = BenchLiveDriver()
        let coord = VoxtLiveActivityCoordinator(channel: nil, driver: driver, onStop: {}, onCancel: {})

        let coldStartClock = DispatchTime.now().uptimeNanoseconds
        _ = try await core.presets()
        let coldStartMs = Double(DispatchTime.now().uptimeNanoseconds - coldStartClock) / 1_000_000.0

        let sampler = KotoBenchMemorySampler(intervalMs: 250)
        sampler.start()

        var results: [KotoBenchUtterance] = []
        var expectedByID: [String: [String]] = [:]
        var renderedByID: [String: String] = [:]

        let liveSonioxKey = ProcessInfo.processInfo.environment["VOXT_KOTOBENCH_SONIOX_KEY"] ?? ""
        let useLiveASR = !liveSonioxKey.isEmpty

        for fixture in manifest.utterances {
            let wavURL = fixturesDir.appendingPathComponent(fixture.file)
            let wavData = try Data(contentsOf: wavURL)
            let pcm16 = try KotoBenchWAV.extractPCM16Mono16k(from: wavData)
            let audioMs = Int((Double(pcm16.count / 2) / 16000.0 * 1000.0).rounded())

            var wf = KotoBenchWaterfall()
            var horizon = KotoBenchCommitHorizonGuard()
            wf.markT0()

            // Stage 1: Real Go GTCRN / audio front-end DSP on the 16 kHz fixture audio
            _ = try await core.cleanAudio(AudioCleanRequest(
                pcmBase64: pcm16.base64EncodedString(),
                sampleRate: 16_000
            ))
            wf.mark(.audioCaptureReady)

            // Stage 2 & 3: ASR + Compose — only run live Soniox when VOXT_KOTOBENCH_SONIOX_KEY is provided.
            // Offline runs are labeled `dsp-only` and MUST leave asrFinal / llmDone strictly null (no fake reference replay).
            let liveTranscript: String
            let renderedChars: Int
            if useLiveASR {
                let res = try await core.transcribe(SpeechRequest(
                    path: wavURL.path,
                    preset: "soniox",
                    model: "stt-rt-v6",
                    key: liveSonioxKey,
                    language: fixture.lang,
                    languageHints: ["zh", "en"],
                    terms: [Term(term: "Omni"), Term(term: "Kubernetes"), Term(term: "Voxt")]
                ))
                let recognizedText = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
                horizon.observe(committedPrefix: recognizedText)
                wf.mark(.asrFinal)

                // Deterministic compose pass-through (cleanup=false); does NOT invoke an LLM so llmDone stays null.
                let composed = try await core.process(ProcessRequest(
                    task: "transcribe",
                    text: recognizedText,
                    mainLanguage: fixture.lang,
                    feature: CoreFeature(cleanup: false),
                    provider: CoreProvider(preset: "openai", baseURL: "", model: "", key: "")
                ))
                liveTranscript = composed.text
                renderedChars = composed.text.count
                expectedByID[fixture.id] = fixture.mustContain
                renderedByID[fixture.id] = composed.text
            } else {
                liveTranscript = ""
                renderedChars = 0
            }

            // Stage 4: Live Activity state sync via KotoLiveActivityKit (zero KotoCore protocol changes)
            coord.sync(
                state: .recording,
                feature: .transcribe,
                startedAt: Date(),
                liveTranscript: liveTranscript,
                inputDevice: "KotoBench-16k"
            )
            coord.sync(
                state: .done,
                feature: .transcribe,
                startedAt: nil,
                liveTranscript: "",
                inputDevice: nil
            )
            wf.mark(.uiOrLiveActivityRendered)

            results.append(KotoBenchUtterance(
                id: fixture.id,
                t0Anchor: "audio_end_or_first_voiced",
                stagesMs: wf.stagesMs(),
                ttftMs: wf.ttftMs,
                ttfaMs: nil,
                audioDurationMs: audioMs,
                renderedChars: renderedChars,
                committedRewrites: horizon.committedRewrites,
                droppedFrames: nil,
                jankFrames: nil
            ))
        }

        let memSnap = sampler.stop()
        let commitSHA = ProcessInfo.processInfo.environment["VOXT_KOTOBENCH_COMMIT"] ?? "local"
        let deviceLabel = ProcessInfo.processInfo.environment["VOXT_KOTOBENCH_DEVICE"]
            ?? "macOS (\(ProcessInfo.processInfo.operatingSystemVersionString))"

        let report = KotoBenchReport(
            commit: commitSHA,
            device: deviceLabel,
            mode: useLiveASR ? .dictation : .dspOnly,
            coldStartMs: KotoBenchWaterfall.roundMs(coldStartMs),
            utterances: results,
            memory250ms: KotoBenchMemory250ms(
                mainAppPhysFootprintPeakMB: memSnap.peakPhysFootprintMB,
                mainAppAvailableMinMB: memSnap.minAvailableMemoryMB,
                keyboardExtPhysFootprintPeakMB: nil,
                liveActivityExtPhysFootprintPeakMB: nil,
                thermalStateMax: memSnap.thermalStateMax
            )
        )

        if !useLiveASR {
            #expect(report.mode == .dspOnly)
            for u in report.utterances {
                #expect(u.stagesMs.audioCaptureReady != nil)
                #expect(u.stagesMs.asrFinal == nil)
                #expect(u.stagesMs.llmDone == nil)
            }
        }

        let violations = KotoBenchRedlines.validate(
            report,
            expectedTokensByID: expectedByID,
            renderedTextByID: renderedByID
        )
        #expect(violations.isEmpty, "KotoBench redline violations: \(violations.joined(separator: "; "))")
        #expect(driver.updates == manifest.utterances.count)

        if let outPath = ProcessInfo.processInfo.environment["VOXT_KOTOBENCH_OUT"], !outPath.isEmpty {
            let outURL = URL(fileURLWithPath: outPath)
            try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try report.encodedJSON().write(to: outURL, options: .atomic)
        }
    }
}
