import Foundation
import Testing
@testable import VoxtKit

@MainActor
@Suite struct VoiceSessionTests {
    @Test func transcribeRecognisesThenCleansUpAndKeepsTheEntry() async throws {
        let h = Harness(speech: "um hello there")
        h.core.answer = ProcessResult(text: "Hello there.", profile: "transcribe:cleanup", latencyMillis: 3)
        var settings = AppSettings()
        settings.general.mainLanguage = "en"
        settings.dictionary.terms = [Term(term: "Voxt", aliases: ["vox"]), Term(term: " ")]
        settings.snippets = [Snippet(trigger: "my email", text: "me@example.com")]
        let session = h.session(.transcribe, settings: settings)
        await session.start()
        #expect(session.state == .recording && h.recorder.started == 1)
        session.stop()
        await session.settled()
        #expect(session.state == .done)
        #expect(session.speech == "um hello there" && session.result == "Hello there.")
        let request = try #require(h.core.requests.first)
        #expect(request.task == "transcribe" && request.text == "um hello there" && request.mainLanguage == "en")
        #expect(request.terms?.map(\.term) == ["Voxt"], "blank terms are not sent")
        #expect(request.snippets?.first?.trigger == "my email")
        #expect(request.provider == CoreProvider(preset: "openai", key: "sk-test"))
        #expect(h.speech.inputs.first?.language == "en" && h.speech.inputs.first?.terms.count == 1)
        let entry = try #require(h.history.entries().first)
        #expect(entry.feature == .transcribe && entry.result == "Hello there." && entry.speech == "um hello there")
    }

    @Test func aDegradedCleanupShowsTheWarning() async {
        let h = Harness()
        h.core.answer = ProcessResult(text: "hello there", degraded: true, warning: "OpenAI needs an API key", warningField: "key", latencyMillis: 1)
        let session = h.session(.transcribe)
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.state == .done && session.warning.contains("API key") && session.warningField == "key")
    }

    @Test func rewriteFollowUpsCarryTheEarlierTurns() async throws {
        let h = Harness(speech: "make it polite")
        h.core.answer = ProcessResult(text: "Could you send it?", latencyMillis: 1)
        let session = h.session(.rewrite)
        session.source = "send it"
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.state == .done && session.turns.count == 1 && session.source.isEmpty)
        let first = try #require(h.core.requests.first)
        #expect(first.instruction == "make it polite" && first.text == "send it" && first.previous == nil)

        h.speech.text = "shorter"
        await session.start()
        session.stop()
        await session.settled()
        let second = try #require(h.core.requests.last)
        #expect(second.instruction == "shorter" && second.text.isEmpty)
        #expect(second.previous == [CoreTurn(instruction: "make it polite", source: "send it", title: nil, answer: "Could you send it?")])
        #expect(session.turns.count == 2)
        session.clearConversation()
        #expect(session.turns.isEmpty && session.result.isEmpty)
    }

    @Test func translateTypedTextSkipsSpeech() async throws {
        let h = Harness()
        h.core.answer = ProcessResult(text: "Good morning", latencyMillis: 1)
        var settings = AppSettings()
        settings.translate.targetLanguage = "en"
        let session = h.session(.translate, settings: settings)
        session.translateTyped()
        #expect(session.state == .failed(.noSource))
        session.source = "  早上好 "
        session.translateTyped()
        await session.settled()
        #expect(session.state == .done && session.result == "Good morning" && h.speech.inputs.isEmpty)
        let request = try #require(h.core.requests.first)
        #expect(request.text == "早上好" && request.typed == true && request.targetLanguage == "en")
        #expect(h.history.entries().first?.source == "早上好")
    }

    @Test func problemsEndTheSessionWithTheirKind() async {
        let cases: [(Error?, Error?, SessionProblem)] = [
            (SpeechError.noSpeech, nil, .noSpeech),
            (SpeechError.notAuthorized, nil, .speechNotAuthorized),
            (SpeechError.notOffline("ko-KR"), nil, .notOffline("ko-KR")),
            (CoreError(code: CoreError.speech, message: "500"), nil, .speech("500")),
            (CoreError(code: CoreError.config, message: "401"), nil, .speechConfig("401")),
            (nil, CoreError(code: CoreError.config, message: "bad address"), .config("bad address")),
            (nil, CoreError(code: CoreError.config, message: "OpenAI needs an API key", field: "key"), .missing("key")),
            (nil, CoreError(code: CoreError.untranslated, message: "x"), .notTranslated),
            (nil, CoreError(code: CoreError.truncated, message: "x"), .truncated),
            (nil, CoreError(code: CoreError.empty, message: "x"), .emptyAnswer),
            (nil, CoreError(code: CoreError.languageModel, message: "429"), .languageModel("429")),
        ]
        for (speechError, coreError, want) in cases {
            let h = Harness()
            h.speech.error = speechError
            h.core.error = coreError
            let session = h.session(.transcribe)
            await session.start()
            session.stop()
            await session.settled()
            #expect(session.state == .failed(want), "\(String(describing: speechError ?? coreError))")
            #expect(h.history.entries().isEmpty)
        }
    }

    @Test func aTooShortRecordingIsNoSpeech() async {
        let h = Harness()
        h.recorder.seconds = 0.1
        let session = h.session(.transcribe)
        await session.start()
        session.stop()
        #expect(session.state == .failed(.noSpeech) && h.speech.inputs.isEmpty)
    }

    @Test func theMicrophoneMustBeAllowed() async {
        var h = Harness()
        h.allowed = false
        let session = h.session(.transcribe)
        await session.start()
        #expect(session.state == .failed(.microphoneDenied) && h.recorder.started == 0)
        let denied = Harness()
        denied.recorder.startError = RecorderError.microphoneDenied
        let other = denied.session(.transcribe)
        await other.start()
        #expect(other.state == .failed(.microphoneDenied))
    }

    /// APP-04: when a call or another app holds the microphone, the session says so instead of a raw OSStatus.
    @Test func aMicrophoneTakenByAnotherAppSaysSo() async {
        for code in [561_017_449, 560_557_684] {
            let h = Harness()
            h.recorder.startError = NSError(domain: NSOSStatusErrorDomain, code: code)
            let session = h.session(.transcribe)
            await session.start()
            #expect(session.state == .failed(.microphoneInUse))
        }
        let h = Harness()
        h.recorder.startError = NSError(domain: NSOSStatusErrorDomain, code: -50)
        let session = h.session(.transcribe)
        await session.start()
        #expect(session.state == .failed(.microphoneUnavailable), "AU2: any other error asks for a retry; the system's words go to diagnostics")
    }

    /// H3: during a call the system often fails the microphone with a generic error, or loses it with none; that is the
    /// call holding it, not a retry case.
    @Test func aCallInProgressIsTheReasonTheMicrophoneFails() {
        let generic = NSError(domain: NSOSStatusErrorDomain, code: -50)
        #expect(VoiceSession.microphoneTaken(generic, inCall: true))
        #expect(!VoiceSession.microphoneTaken(generic, inCall: false))
        #expect(VoiceSession.microphoneTaken(nil, inCall: true))
        #expect(!VoiceSession.microphoneTaken(nil, inCall: false))
        #expect(VoiceSession.microphoneTaken(NSError(domain: NSOSStatusErrorDomain, code: 561_017_449), inCall: false))
    }

    @Test func aSlowStartIgnoresASecondTapAndHonoursACancel() async {
        let h = Harness()
        h.recorder.holds = true
        let session = h.session(.transcribe)
        let first = Task { await session.start() }
        for _ in 0..<10_000 where !h.recorder.isHolding {
            await Task.yield()
        }
        await session.start() // a second tap while the audio opens
        session.source = "typed"
        session.translateTyped() // blocked while starting
        #expect(h.recorder.started == 1 && session.state == .starting && session.isBusy)
        session.cancel()
        h.recorder.finishStart()
        await first.value
        #expect(session.state == .idle && h.recorder.cancelled == 1, "the recording opened after the cancel is closed")

        // start -> cancel -> start: the superseded start must not cancel the new recording.
        h.recorder.holds = true
        let stale = Task { await session.start() }
        for _ in 0..<10_000 where !h.recorder.isHolding {
            await Task.yield()
        }
        session.cancel()
        h.recorder.holds = false
        let fresh = Task { await session.start() }
        await fresh.value
        #expect(session.state == .recording && h.recorder.started == 3)
        let cancelsBeforeStaleReturns = h.recorder.cancelled
        h.recorder.finishStart()
        await stale.value
        #expect(session.state == .recording && h.recorder.cancelled == cancelsBeforeStaleReturns, "stale start must not cancel the active restart")
    }

    @Test func staleOpenCancelsRecorderWhenNewStartStillAwaitsPermission() async throws {
        final class PermissionGate: @unchecked Sendable {
            private let lock = NSLock()
            private var callCount = 0
            private var waiting: CheckedContinuation<Bool, Never>?
            private var released = false
            private var grantedValue = true

            var isWaiting: Bool { lock.withLock { waiting != nil } }

            func check() async -> Bool {
                let immediate: Bool? = lock.withLock {
                    callCount += 1
                    if callCount == 1 { return true }
                    if released { return grantedValue }
                    return nil
                }
                if let immediate { return immediate }
                return await withCheckedContinuation { continuation in
                    let already: Bool? = lock.withLock {
                        if released { return grantedValue }
                        waiting = continuation
                        return nil
                    }
                    if let already {
                        continuation.resume(returning: already)
                    }
                }
            }

            func release(_ granted: Bool) {
                let cont: CheckedContinuation<Bool, Never>? = lock.withLock {
                    released = true
                    grantedValue = granted
                    let c = waiting
                    waiting = nil
                    return c
                }
                cont?.resume(returning: granted)
            }
        }

        let gate = PermissionGate()
        var h = Harness()
        h.recorder.holds = true
        h.microphoneAllowed = { await gate.check() }
        let session = h.session(.transcribe)

        // Start A enters recorder.start and holds.
        let startA = Task { await session.start() }
        for _ in 0..<2_000 where !h.recorder.isHolding {
            try await Task.sleep(for: .milliseconds(1))
        }
        #expect(h.recorder.isHolding)
        // Cancel A, then begin Start B which suspends in microphoneAllowed.
        session.cancel()
        let startB = Task { await session.start() }
        for _ in 0..<2_000 where !gate.isWaiting {
            try await Task.sleep(for: .milliseconds(1))
        }
        #expect(gate.isWaiting && session.state == .starting && h.recorder.cancelled == 0)

        // A finishes opening the recorder while B has not opened it yet: A must close its recorder.
        h.recorder.finishStart()
        await startA.value
        #expect(h.recorder.cancelled == 1, "stale open must release its recorder when B has not claimed it")

        // Cancelling B before permission resolves leaves the session idle with no open recorder.
        session.cancel()
        gate.release(true)
        await startB.value
        #expect(session.state == .idle && h.recorder.started == 1 && h.recorder.cancelled == 1)
    }

    @Test func interruptionStopsAnActiveRecording() async {
        let h = Harness(speech: "interrupted take")
        h.core.answer = ProcessResult(text: "Interrupted take.", latencyMillis: 1)
        let session = h.session(.transcribe)
        await session.start()
        #expect(session.state == .recording)
        h.recorder.triggerInterruption()
        for _ in 0..<10_000 where session.state == .recording {
            await Task.yield()
        }
        await session.settled()
        #expect(session.state == .done && session.result == "Interrupted take.")
    }

    @Test func speechLanguageHonoursEngineCapabilities() async {
        // On-device Apple speech keeps explicit mainLanguage even when otherLanguages is set.
        let h1 = Harness()
        var s1 = AppSettings()
        s1.speech.engine = .onDevice
        s1.general.mainLanguage = "zh"
        s1.general.otherLanguages = ["en"]
        let sess1 = h1.session(.transcribe, settings: s1)
        await sess1.start()
        sess1.stop()
        await sess1.settled()
        #expect(h1.speech.inputs.first?.language == "zh")

        // Remote Whisper passes nil to auto-detect when otherLanguages is non-empty,
        // while still forwarding full ordered languageHints for multilingual providers like Soniox.
        let h2 = Harness()
        var s2 = AppSettings()
        s2.speech.engine = .remote
        s2.general.mainLanguage = "zh"
        s2.general.otherLanguages = ["yue", "en", "ja"]
        let sess2 = h2.session(.transcribe, settings: s2)
        await sess2.start()
        sess2.stop()
        await sess2.settled()
        #expect(h2.speech.inputs.first?.language == nil)
        #expect(h2.speech.inputs.first?.languageHints == ["zh", "yue", "en", "ja"])
        #expect(h2.speech.inputs.first?.prompt?.contains("粤语") == true)
    }

    @Test func cancelDropsTheRecordingOrTheRequest() async {
        let h = Harness()
        let session = h.session(.transcribe)
        await session.start()
        session.cancel()
        #expect(session.state == .idle && h.recorder.cancelled == 1)

        h.core.hang = true
        await session.start()
        session.stop()
        for _ in 0..<10_000 where h.core.requests.isEmpty {
            await Task.yield()
        }
        #expect(session.state == .composing)
        session.cancel()
        for _ in 0..<1_000 {
            await Task.yield()
        }
        #expect(session.state == .idle && h.history.entries().isEmpty)
    }

    @Test func historyEntryRecordsActualRecordingDurationExcludingPostStopProcessingWait() async throws {
        let h = Harness()
        // Recording is 2.0 seconds long; wall-clock elapsed during test is < 0.05s.
        h.recorder.seconds = 2.0
        let session = h.session(.transcribe)
        await session.start()
        session.stop()
        await session.settled()

        let entry = try #require(h.history.entries().first)
        // Must reflect the actual 2.0s audio duration, NOT elapsed wall clock (which included processing wait)!
        #expect(abs(entry.seconds - 2.0) < 0.05)
    }

    @Test func switchFeaturePreservesTranslationResultAndDraftNonDestructively() async {
        let h = Harness()
        let session = h.session(.translate)
        session.source = "Hello world"
        session.translateTyped()
        await session.settled()

        #expect(session.state == .done)
        #expect(session.resultFeature == .translate)
        #expect(session.showsResultForCurrentFeature)
        #expect(session.hasClearableContentForCurrentFeature)
        let translatedResult = session.result
        #expect(!translatedResult.isEmpty)

        // Switching to Transcribe hides Translate's result cleanly without destroying it.
        session.switchFeature(to: .transcribe)
        #expect(session.feature == .transcribe)
        #expect(!session.showsResultForCurrentFeature)
        #expect(!session.hasClearableContentForCurrentFeature)

        // Switching to Rewrite starts with its own clean draft source.
        session.switchFeature(to: .rewrite)
        #expect(session.feature == .rewrite)
        #expect(session.source.isEmpty)
        #expect(!session.showsResultForCurrentFeature)
        session.source = "Rewrite draft"
        #expect(session.hasClearableContentForCurrentFeature)

        // Switching back to Translate restores both source and translation intact.
        session.switchFeature(to: .translate)
        #expect(session.feature == .translate)
        #expect(session.source == "Hello world")
        #expect(session.showsResultForCurrentFeature)
        #expect(session.result == translatedResult)

        // Clearing Rewrite clears only Rewrite and stays in Rewrite without wiping Translate's result.
        session.switchFeature(to: .rewrite)
        #expect(session.source == "Rewrite draft")
        session.clearCurrentMode()
        #expect(session.feature == .rewrite)
        #expect(session.source.isEmpty)
        #expect(!session.hasClearableContentForCurrentFeature)

        session.switchFeature(to: .translate)
        #expect(session.showsResultForCurrentFeature)
        #expect(session.source == "Hello world")
        #expect(session.result == translatedResult)

        // Clearing Translate clears Translate's draft and result while staying in Translate.
        session.clearCurrentMode()
        #expect(session.feature == .translate)
        #expect(session.source.isEmpty)
        #expect(session.result.isEmpty)
        #expect(session.resultFeature == nil)
        #expect(session.state == .idle)
        #expect(!session.showsResultForCurrentFeature)
        #expect(!session.hasClearableContentForCurrentFeature)
    }

    @Test func switchFeatureIsIgnoredWhileBusyAndStartingNewTakeReplacesOldResultFeature() async {
        let h = Harness()
        let session = h.session(.translate)
        session.source = "Good morning"
        session.translateTyped()
        await session.settled()
        #expect(session.resultFeature == .translate)

        // Switch to Transcribe and start recording: mode switch must be ignored while busy.
        session.switchFeature(to: .transcribe)
        await session.start()
        #expect(session.isBusy)
        session.switchFeature(to: .rewrite)
        #expect(session.feature == .transcribe)

        session.stop()
        await session.settled()
        #expect(session.state == .done)
        #expect(session.resultFeature == .transcribe)
        #expect(session.showsResultForCurrentFeature)

        // Switching back to Translate no longer shows stale Transcribe result.
        session.switchFeature(to: .translate)
        #expect(!session.showsResultForCurrentFeature)
        #expect(session.source == "Good morning")
    }
}
