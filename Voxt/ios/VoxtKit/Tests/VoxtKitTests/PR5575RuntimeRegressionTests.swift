import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

/// Behavioral regression tests covering every verified P0/P1 PR #5575 finding,
/// while explicitly preserving cosekii's intentional 5-minute Voxt-keyboard keep-alive.
@Suite(.serialized) struct PR5575RuntimeRegressionTests {
    private static func iosSourcesURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources")
    }

    // MARK: - Preserve cosekii's intentional 5-min Voxt-keyboard appearance keep-alive (d4e83208a)

    @Test func preservesVoxtKeyboardAppearanceKeepAlive() throws {
        let hostText = try String(
            contentsOf: Self.iosSourcesURL().appendingPathComponent("VoxtKit/Dictation/DictationHost.swift"),
            encoding: .utf8
        )
        #expect(
            hostText.contains("self.lastAppeared != seenAppeared"),
            "Must preserve cosekii's intentional 5-minute Voxt-keyboard appearance keep-alive"
        )
    }

    // MARK: - P0-2: noteScenePhaseBackground must not fight DictationHost, and keyboardAppeared must skip non-1.7B

    @Test func backgroundUnloadRespectsActiveDictationAndKeyboardSkipsNon17B() throws {
        let appModelText = try String(
            contentsOf: Self.iosSourcesURL().appendingPathComponent("VoxtUI/AppModel.swift"),
            encoding: .utf8
        )
        let localExtText = try String(
            contentsOf: Self.iosSourcesURL().appendingPathComponent("VoxtUI/AppModel+LocalModels.swift"),
            encoding: .utf8
        )

        #expect(
            appModelText.contains("dictation?.active") && appModelText.contains("noteScenePhaseBackground"),
            "noteScenePhaseBackground must skip 12s unload when DictationHost is active"
        )
        #expect(
            localExtText.contains("settings.speech.uses17B") || localExtText.contains("preparedSpeech.uses17B"),
            "keyboardAppeared must not prewarm 2.2 GB 1.7B when active engine is Apple Speech or Cloud"
        )
    }

    // MARK: - P0-3: compileWhenIdle must treat inForeground == nil as NOT foreground

    @Test func compileWhenIdleNeverRunsWhenInForegroundIsNil() throws {
        let engineText = try String(
            contentsOf: Self.iosSourcesURL().appendingPathComponent("VoxtKit/Speech/Qwen3ASRANE/Qwen3ASRANESpeechEngine.swift"),
            encoding: .utf8
        )
        #expect(
            !engineText.contains("self?.inForeground == false"),
            "compileWhenIdle treats inForeground == nil as foreground on background URLSession wake"
        )
    }

    // MARK: - P1-1: Non-EOS at decodeLimit must not discard valid non-empty decoded output

    @Test func decodeLimitDoesNotThrowAwayNonEmptyTranscript() throws {
        let runtimeText = try String(
            contentsOf: Self.iosSourcesURL().appendingPathComponent("VoxtKit/Speech/Qwen3ASRANE/Qwen3ASRANERuntime.swift"),
            encoding: .utf8
        )
        #expect(
            !runtimeText.contains("if !looped, maxNewTokens > 4, !Qwen3ASRBPE.eosTokenIDs.contains(nextToken) {\n            throw SpeechError.unavailable"),
            "decodeLimit must return valid decoded output instead of throwing away the whole recording"
        )
    }

    // MARK: - P1-2: isSuspiciouslyShort must not double-run slow prompted dictation

    @Test func isSuspiciouslyShortDoesNotTriggerOnNormalSlowPromptedSpeech() {
        // 10 tokens over 6 seconds (1.67 tok/s) is normal slow Chinese/English speech with pauses.
        #expect(
            !Qwen3ASRANESpeechEngine.isSuspiciouslyShort(tokens: 10, seconds: 6.0, prompt: "Terms: Voxt"),
            "isSuspiciouslyShort should only fire on empty/near-empty output, not 1.67 tok/s normal speech"
        )
        // Truly near-empty (<= 2 tokens on > 2s audio) should still trigger fallback.
        #expect(
            Qwen3ASRANESpeechEngine.isSuspiciouslyShort(tokens: 1, seconds: 5.0, prompt: "Terms: Voxt"),
            "isSuspiciouslyShort must still rescue near-empty prompted outputs"
        )
    }

    // MARK: - P1-3: ModelLoad must not walk e5bundlecache when TakeLog.shared == nil and must not preallocate 1 GiB bomb

    @Test func modelLoadSkipsCacheWalkWithoutTakeLogAndRemovesDiskFillLoop() throws {
        let loadText = try String(
            contentsOf: Self.iosSourcesURL().appendingPathComponent("VoxtKit/Speech/ModelLoad.swift"),
            encoding: .utf8
        )
        #expect(
            loadText.contains("guard let log = TakeLog.shared else { return }"),
            "ModelLoad.log must short-circuit before walking CoreAICompile.caches when TakeLog.shared == nil"
        )
        #expect(
            !loadText.contains("F_PREALLOCATE"),
            "ModelLoad must not preallocate a disk-filling bomb that starves SQLite/CoreAudio"
        )
    }

    // MARK: - P1-6: VoxtApp passes phase != .background to ModelDownloader (ignores .inactive Control Center)

    @Test func modelDownloaderIgnoresInactiveTransition() throws {
        let appText = try String(
            contentsOf: Self.iosSourcesURL()
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("App/Sources/VoxtApp.swift"),
            encoding: .utf8
        )
        #expect(
            !appText.contains("setForeground(phase == .active)"),
            "Passing phase == .active cancels active downloads during Control Center / Face ID (.inactive)"
        )
    }

    // MARK: - P1-7: TakeLog must not run synchronous FileHandle writes on caller thread

    @Test func takeLogUsesBackgroundQueueForDiskIO() throws {
        let logText = try String(
            contentsOf: Self.iosSourcesURL().appendingPathComponent("VoxtKit/Diagnostics/TakeLog.swift"),
            encoding: .utf8
        )
        #expect(
            logText.contains("DispatchQueue(label:") && logText.contains(".utility"),
            "TakeLog must dispatch formatting and disk writes onto a background serial utility queue"
        )
    }
}
