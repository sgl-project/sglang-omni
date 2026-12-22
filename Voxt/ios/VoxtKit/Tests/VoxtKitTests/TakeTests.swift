import Foundation
import Testing
@testable import VoxtKit

@MainActor
@Suite(.timeLimit(.minutes(1))) struct TakeTests {
    @Test func speechFailureKeepsTheFlushedPrefixAndTheFinalSamplesOnce() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let h = Harness(takes: store)
        h.speech.error = CoreError(code: CoreError.speech, message: "offline")
        h.recorder.recordedSoFar = [-1.5, 0.25]
        let session = h.session(.rewrite)
        session.source = "  a draft  "
        await session.start()
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        let pcm = try #require(files.first { $0.pathExtension == "pcm" })
        await eventually { (try? Data(contentsOf: pcm).count) == 4 }
        #expect(try Data(contentsOf: pcm) == Data([1, 128, 0, 32]))
        #expect(store.takes().isEmpty)

        h.recorder.recordedSoFar! += Array(repeating: -0.4, count: 4_799)
        session.stop()
        await session.settled()
        let take = try #require(store.takes().first)
        #expect(session.kept == take.id && take.status == .failed && take.problem == .speech("offline"))
        #expect(take.feature == .rewrite && take.source == "a draft")
        let samples = try store.recording(take.id).samples
        try #require(samples.count == 4_801)
        #expect(samples.first == -1)
        #expect(abs(samples[1] - 0.25) < 1 / Float(Int16.max))
        #expect(samples.dropFirst(2).allSatisfy { abs($0 + 0.4) < 1 / Float(Int16.max) })

        h.speech.error = nil
        h.core.error = CoreError(code: CoreError.languageModel, message: "timeout")
        session.source = "other text"
        await session.retry(take.id)
        #expect(store.takes().map(\.id) == [take.id] && session.kept == take.id)
        #expect(store.takes().first?.problem == .languageModel("timeout"))
        #expect(h.core.requests.last?.text == "a draft" && h.recorder.started == 1)
    }

    @Test func cancellingDuringRecordingOrRecognitionKeepsTheAudio() async throws {
        let store = TakeStore(directory: scratchDirectory())
        let h = Harness(takes: store)
        let session = h.session(.transcribe)
        for recognizing in [false, true] {
            await session.start()
            if recognizing {
                session.stop()
                #expect(session.state == .recognizing)
            }
            session.cancel()
            let id = try #require(session.kept)
            #expect(store.takes().first(where: { $0.id == id })?.status == .cancelled)
            #expect(try store.recording(id).duration == 2)
        }
        #expect(h.recorder.cancelled == 0 && h.history.entries().isEmpty)
    }

    @Test func cancelKeepsSamplesThatArriveAsRecordingStops() async throws {
        let store = TakeStore(directory: scratchDirectory())
        let h = Harness(takes: store)
        h.recorder.recordedSoFar = Array(repeating: 1, count: 4_800)
        h.recorder.stopSamples = h.recorder.recordedSoFar! + [-1]
        let session = h.session(.transcribe)
        await session.start()
        session.cancel()
        let id = try #require(session.kept)
        #expect(try store.recording(id).samples == h.recorder.stopSamples)
    }

    @Test func anAnswerIsDeliveredEvenWhenHistoryCannotBeWritten() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("file")
        try Data().write(to: file)
        let takes = dir.appendingPathComponent("Takes")
        let store = TakeStore(directory: takes)
        let h = Harness(takes: store, history: HistoryStore(directory: file))
        let session = h.session(.transcribe)
        await session.start()
        session.cancel()
        let id = try #require(session.kept)
        await session.retry(id)
        #expect(session.state == .done && session.result == "done" && h.history.entries().isEmpty)
        // The answer is on screen, so it counts as delivered: no retry banner,
        // and the take and its audio leave nothing behind.
        #expect(session.kept == nil && store.takes().isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: takes.path).isEmpty)
    }

    @Test func aDeliveredTakeIsDiscardedEvenWhenItsWritesFail() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("file")
        try Data().write(to: file)
        let directory = dir.appendingPathComponent("Takes")
        let store = TakeStore(directory: directory)
        let h = Harness(takes: store, history: HistoryStore(directory: file))
        let samples = Array(repeating: Float(1), count: 4_799) + [-1]
        h.recorder.stopSamples = samples
        h.recorder.recordedSoFar = []
        let session = h.session(.transcribe)
        await session.start()
        session.feature = .rewrite
        session.source = "draft"
        session.stop()
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        let json = try #require(files.first { $0.pathExtension == "json" })
        try FileManager.default.setAttributes([.immutable: true], ofItemAtPath: json.path)
        defer { try? FileManager.default.setAttributes([.immutable: false], ofItemAtPath: json.path) }
        await session.settled()
        // The answer was delivered: the audio is gone, and the metadata that
        // could not be deleted is an orphan that launch recovery cleans up.
        #expect(session.result == "done" && h.history.entries().isEmpty && session.kept == nil)
        #expect(store.takes().isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path) == [json.lastPathComponent])
        try FileManager.default.setAttributes([.immutable: false], ofItemAtPath: json.path)
        let reopened = TakeStore(directory: directory)
        reopened.recover()
        #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path).isEmpty)
    }

    @Test func aFailedMetadataUpdateDoesNotDeleteARetriedTake() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let h = Harness(takes: store)
        let session = h.session(.transcribe)
        await session.start()
        session.cancel()
        let id = try #require(session.kept)
        h.core.hang = true
        let retry = Task { await session.retry(id) }
        await waitUntil { !h.core.requests.isEmpty }
        let json = dir.appendingPathComponent("\(id).json")
        try FileManager.default.setAttributes([.immutable: true], ofItemAtPath: json.path)
        defer { try? FileManager.default.setAttributes([.immutable: false], ofItemAtPath: json.path) }
        session.cancel()
        await retry.value
        #expect(session.kept == nil && store.takes().first?.id == id)
        #expect(try store.recording(id).duration == 2)
    }

    @Test func deletionKeepsMetadataUntilTheAudioIsGone() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let id = try store.begin(feature: .transcribe, source: "").id
        try store.mark(id, .cancelled, feature: .transcribe, source: "", turns: [])
        let pcm = dir.appendingPathComponent("\(id).pcm")
        try FileManager.default.setAttributes([.immutable: true], ofItemAtPath: pcm.path)
        defer { try? FileManager.default.setAttributes([.immutable: false], ofItemAtPath: pcm.path) }
        #expect(!store.delete(id))
        #expect(store.takes().map(\.id) == [id])
        try FileManager.default.setAttributes([.immutable: false], ofItemAtPath: pcm.path)
        try FileManager.default.removeItem(at: pcm)
        #expect(store.delete(id))
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).isEmpty)
    }

    @Test func appendReportsACloseErrorAfterWriting() throws {
        let store = TakeStore(directory: scratchDirectory())
        let id = try store.begin(feature: .transcribe, source: "").id
        let failure = CocoaError(.fileWriteUnknown)
        #expect(throws: failure) {
            try store.append([1], to: id) { handle in
                try handle.close()
                throw failure
            }
        }
        #expect(try store.recording(id).samples == [1])
    }

    @Test func aRetriedRewriteUsesTheTurnsBeforeTheFailure() async throws {
        let store = TakeStore(directory: scratchDirectory())
        let h = Harness(takes: store)
        let session = h.session(.rewrite)
        session.source = "draft"
        await session.start()
        session.stop()
        await session.settled()
        let first = try #require(session.turns.first)
        h.speech.text = "make it shorter"
        h.core.error = CoreError(code: CoreError.languageModel, message: "timeout")
        await session.start()
        session.stop()
        await session.settled()
        let id = try #require(session.kept)
        h.core.error = nil
        await h.session(.transcribe).retry(id)
        #expect(h.core.requests.count == 3)
        #expect(h.core.requests.last?.previous == [first])
        #expect(h.core.requests.last?.instruction == "make it shorter")
    }

    @Test func olderTakesHaveNoPreviousTurns() throws {
        let json = """
        {"id":"\(UUID())","date":0,"feature":"rewrite","source":"draft","status":"failed","seconds":1}
        """
        let take = try JSONDecoder().decode(Take.self, from: Data(json.utf8))
        #expect(take.turns.isEmpty)
    }

    @Test func concurrentRetriesRunOnlyOneCoreRequest() async throws {
        let store = TakeStore(directory: scratchDirectory())
        let h = Harness(takes: store)
        let session = h.session(.transcribe)
        await session.start()
        session.cancel()
        let id = try #require(session.kept)
        h.core.hang = true
        let first = Task { await session.retry(id) }
        await waitUntil { !h.core.requests.isEmpty }
        let other = Harness(takes: store)
        let second = other.session(.transcribe)
        await second.retry(id)
        #expect(second.state == .idle && other.core.requests.isEmpty && h.core.requests.count == 1)
        session.cancel()
        await first.value
        await second.retry(id)
        #expect(second.state == .done && other.core.requests.count == 1)
    }

    @Test func successAndTooShortTakesLeaveNoFiles() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let h = Harness(takes: TakeStore(directory: dir))
        let session = h.session(.transcribe)
        h.recorder.seconds = 0.3
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.state == .done && h.history.entries().first?.result == "done")
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).isEmpty)

        h.recorder.recordedSoFar = Array(repeating: 1, count: 4_799)
        await session.start()
        session.stop()
        #expect(session.state == .failed(.noSpeech) && session.kept == nil)
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).isEmpty)
        await session.start()
        session.cancel()
        #expect(session.kept == nil)
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).isEmpty)
    }

    @Test func aWriteFailureAfterBeginDoesNotClaimTheTakeWasKept() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let h = Harness(takes: TakeStore(directory: dir))
        h.speech.error = SpeechError.noSpeech
        let session = h.session(.transcribe)
        await session.start()
        try FileManager.default.removeItem(at: dir)
        try Data().write(to: dir)
        session.stop()
        await session.settled()
        #expect(session.state == .failed(.noSpeech) && session.kept == nil)
    }

    @Test func launchRecoversOnlyTheNonemptyRecordingWithItsActualDuration() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let full = try store.begin(feature: .transcribe, source: "")
        _ = try store.begin(feature: .translate, source: "")
        try store.append(Array(repeating: 0.5, count: 8_000)[...], to: full.id)
        let reopened = TakeStore(directory: dir)
        reopened.recover()
        let recovered = try #require(reopened.takes().first)
        #expect(recovered.id == full.id && recovered.status == .interrupted && recovered.seconds == 0.5)
        #expect(recovered.feature == .transcribe && recovered.date == full.date)
        #expect(try Set(FileManager.default.contentsOfDirectory(atPath: dir.path)) == ["\(full.id).json", "\(full.id).pcm"])
    }

    @Test func theTakesDirectoryIsExcludedFromDeviceBackups() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        _ = try TakeStore(directory: dir).begin(feature: .transcribe, source: "")
        #expect(try dir.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)
        // A directory from an install before this attribute: launch recovery excludes it too.
        let old = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: old) }
        try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)
        TakeStore(directory: old).recover()
        #expect(try old.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)
    }

    @Test func launchDeletesTakesOlderThanAWeek() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let expired = try store.begin(feature: .transcribe, source: "")
        let almost = try store.begin(feature: .translate, source: "")
        let kept = try store.begin(feature: .rewrite, source: "")
        try store.append(Array(repeating: 0.5, count: 100)[...], to: almost.id)
        try store.mark(kept.id, .cancelled, feature: .rewrite, source: "", turns: [])
        try ageTake(expired.id, in: dir, by: 8 * 24 * 60 * 60)
        try ageTake(almost.id, in: dir, by: 7 * 24 * 60 * 60 - 60)
        store.recover()
        #expect(Set(store.takes().map(\.id)) == [almost.id, kept.id])
        #expect(try Set(FileManager.default.contentsOfDirectory(atPath: dir.path)) ==
                ["\(almost.id).json", "\(almost.id).pcm", "\(kept.id).json", "\(kept.id).pcm"])
    }
}
