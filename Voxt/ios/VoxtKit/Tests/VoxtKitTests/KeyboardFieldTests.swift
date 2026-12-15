import Foundation
import Testing
@testable import VoxtKeyboard

@MainActor
@Suite struct KeyboardFieldTests {
    typealias Setup = KeyboardModelTests.Setup

    private func ready() -> Setup {
        Setup(state: KeyboardModelTests.alive(.ready))
    }

    private func answer(_ text: String, message: String = "", in s: Setup) {
        s.publish(KeyboardModelTests.alive(.done, resultID: 7, result: text, message: message, command: 1))
    }

    @Test func undoRemovesOnlyTheInsertedCharacters() {
        let s = ready()
        s.input.text = "ab"
        s.input.caret = 1
        s.record()
        answer("👩🏽‍💻!", in: s)
        #expect(s.input.text == "a👩🏽‍💻!b" && s.input.typed == ["👩🏽‍💻!"])
        #expect(s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
        s.model.undo()
        #expect(s.input.text == "ab" && s.input.deleted == 2 && !s.model.canUndo)
    }

    @Test func undoRestoresTheReplacedSelection() {
        let s = ready()
        s.input.text = "Hello world"
        s.input.selection = 6..<11
        s.record()
        answer("team", in: s)
        #expect(s.input.text == "Hello team" && s.input.typed == ["team"] && s.model.canUndo)
        #expect(s.channel!.acknowledgedResultID() == 7)
        s.model.undo()
        #expect(s.input.text == "Hello world" && s.input.typed == ["team", "world"] && !s.model.canUndo)
    }

    enum Change: CaseIterable { case type, delete, move, record, disappear }

    @Test(arguments: Change.allCases) func undoEndsWhenEditingContinues(_ change: Change) {
        let s = ready()
        answer("ab", in: s)
        s.model.fieldChanged()
        #expect(s.model.canUndo && s.input.text == "ab" && s.input.typed == ["ab"])
        switch change {
        case .type:
            s.model.type(" ")
            #expect(s.input.text == "ab " && s.input.typed == ["ab", " "])
        case .delete:
            s.model.deleteBackward()
            #expect(s.input.text == "a" && s.input.typed == ["ab"])
        case .move:
            s.input.caret = 1
            s.model.fieldChanged()
            #expect(s.input.text == "ab" && s.input.typed == ["ab"])
        case .record: s.model.press()
        case .disappear: s.model.disappear()
        }
        #expect(!s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func undoChecksForUnannouncedHostEdits() {
        let s = ready()
        answer("Word", in: s)
        #expect(s.model.canUndo)
        s.input.text = "Words"
        s.input.caret = 5
        s.model.undo()
        #expect(s.input.text == "Words" && s.input.typed == ["Word"] && s.input.deleted == 0)
        #expect(!s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func undoLeavesUnannouncedEditsAfterTheCaret() {
        let s = ready()
        answer("Word", in: s)
        #expect(s.model.canUndo)
        s.input.text = "Word!"
        s.model.undo()
        #expect(s.input.text == "!" && s.input.typed == ["Word"] && s.input.deleted == 4)
        #expect(!s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func undoDoesNotDeleteWithASelection() {
        let s = ready()
        answer("Word", in: s)
        s.input.text = "Word!"
        s.input.selection = 4..<5 // "!" selected without a notification: the text before still ends in "Word"
        s.model.undo()
        #expect(s.input.text == "Word!" && s.input.typed == ["Word"] && s.input.deleted == 0)
        #expect(!s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func undoDoesNotDeleteInADifferentDocument() {
        let s = ready()
        answer("Word", in: s)
        #expect(s.model.canUndo)
        s.input.id = UUID()
        s.model.undo()
        #expect(s.input.text == "Word" && s.input.typed == ["Word"] && s.input.deleted == 0)
        #expect(!s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func staleReadBackOffersNoUndo() {
        let s = ready()
        s.input.reportedBefore = ""
        answer("Hello", in: s)
        #expect(s.input.text == "Hello" && s.input.typed == ["Hello"])
        #expect(!s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func undoRemovesALongAnswerThroughATruncatedReadBack() {
        let s = ready()
        let text = "First sentence. Second sentence. Third one."
        s.input.reportedBefore = "Third one." // the host cut the read-back at a sentence end
        answer(text, in: s)
        #expect(s.input.text == text && s.model.canUndo)
        s.model.undo()
        #expect(s.input.text == "" && s.input.deleted == text.count && !s.model.canUndo)
    }

    @Test func undoRemovesAnAnswerThroughAReadBackCutAtALineBreak() {
        let s = ready()
        let text = "First line\nSecond line"
        s.input.reportedBefore = "Second line" // the host cut the read-back at the line break
        answer(text, in: s)
        #expect(s.input.text == text && s.model.canUndo)
        s.model.undo()
        #expect(s.input.text == "" && s.input.deleted == text.count)
    }

    @Test func undoAcceptsAReadBackThatShrinksLater() {
        let s = ready()
        answer("Hello world", in: s)
        #expect(s.model.canUndo)
        s.input.reportedBefore = "world" // a later read comes back cut short
        s.model.undo()
        #expect(s.input.text == "" && s.input.deleted == "Hello world".count)
    }

    @Test func aReadBackThatIsNotTheAnswersTailOffersNoUndo() {
        let s = ready()
        s.input.reportedBefore = "Second sentence." // not the answer's own end
        answer("First sentence. Second sentence. Third one.", in: s)
        #expect(s.input.text == "First sentence. Second sentence. Third one.")
        #expect(!s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func movedCaretStillTypesAtTheNewCaret() {
        let s = ready()
        s.input.text = "ab"
        s.record()
        s.input.caret = 1
        answer("X", in: s)
        #expect(s.input.text == "aXb" && s.input.typed == ["X"] && s.model.canUndo)
        #expect(s.channel!.acknowledgedResultID() == 7)
        s.model.undo()
        #expect(s.input.text == "ab" && s.input.deleted == 1 && !s.model.canUndo)
    }

    @Test func newDocumentStillTypes() {
        let s = ready()
        s.record()
        s.input.id = UUID()
        answer("X", in: s)
        #expect(s.input.text == "X" && s.input.typed == ["X"] && s.model.canUndo)
        #expect(s.channel!.acknowledgedResultID() == 7)
    }

    @Test func unreadableFieldTypesWithoutUndo() {
        let s = ready()
        s.input.reportsContext = false
        s.record()
        answer("Hello", in: s)
        #expect(s.input.text == "Hello" && s.input.typed == ["Hello"])
        #expect(!s.model.canUndo && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func theCaptionState() {
        let s = ready()
        #expect(s.model.caption == .speak)
        s.model.press()
        s.model.choice = .translate
        #expect(s.model.caption == .choosing(.translate))
        s.model.cancel()
        #expect(s.model.caption == .speak)
        answer("Word", in: s)
        #expect(s.model.caption == .undo)
    }

    @Test func aWarningShowsTheUndoBesideIt() {
        let s = ready()
        answer("It worked.", message: "Add the key", in: s)
        #expect(s.input.text == "It worked." && s.model.canUndo)
        #expect(s.model.caption == .warning("Add the key", undo: true))
        s.publish(KeyboardModelTests.alive(.failed, resultID: 7, message: "No speech was heard.", command: 1))
        #expect(s.model.caption == .warning("No speech was heard.", undo: true))
        s.model.undo()
        #expect(s.input.text == "" && s.model.caption == .warning("No speech was heard.", undo: false))
    }

    @Test func resultArrivingBeforeProxyIsReadyWaitsForViewDidAppearInsteadOfDropping() {
        let s = ready()
        s.input.isReadyForInput = false
        // Simulates viewWillAppear firing before view.window attaches.
        s.model.appear()
        answer("Never dropped", in: s)
        #expect(s.input.typed.isEmpty)
        #expect(s.channel!.acknowledgedResultID() == 0)

        // Simulates viewDidAppear once view.window != nil.
        s.input.isReadyForInput = true
        s.model.appear()
        #expect(s.input.text == "Never dropped" && s.input.typed == ["Never dropped"])
        #expect(s.channel!.acknowledgedResultID() == 7 && s.model.canUndo)
    }

    @Test func offScreenResultReturningThroughViewWillAppearThenViewDidAppearAutoInsertsInSameField() {
        let s = ready()
        s.model.appear()
        s.record()
        s.model.release()
        s.model.disappear()
        try! s.channel!.publish(KeyboardModelTests.alive(.done, resultID: 7, result: "After brief dismiss"))

        // 1) viewWillAppear: view.window is still nil so proxy/documentIdentifier are nil.
        s.input.isReadyForInput = false
        s.model.appear()
        #expect(s.input.typed.isEmpty && s.model.recoveryText == nil && s.channel!.acknowledgedResultID() == 0)

        // 2) viewDidAppear: view.window attaches and original documentIdentifier is visible.
        s.input.isReadyForInput = true
        s.model.appear()
        #expect(s.input.text == "After brief dismiss" && s.model.recoveryText == nil && s.channel!.acknowledgedResultID() == 7)
    }

    @Test func silentlyDroppedInsertionRetriesOnceAndSurfacesRecoveryIfHostStillRejects() async {
        let s = ready()
        s.model.insertionVerifyDelay = .milliseconds(15)
        s.model.appear()
        s.input.dropInserts = true
        answer("Host ignored me", in: s)
        #expect(s.input.typed == ["Host ignored me"] && s.input.text == "")

        await waitUntil(seconds: 2) { s.model.recoveryText == "Host ignored me" }
        #expect(s.input.typed == ["Host ignored me", "Host ignored me"])
        #expect(s.model.recoveryText == "Host ignored me")

        // User taps 1-tap Insert once field accepts input again.
        s.input.dropInserts = false
        s.model.insertRecovery()
        #expect(s.input.text == "Host ignored me" && s.model.recoveryText == nil)
    }

    @Test func safeDocumentIdentifierHandlesRuntimeNilWithoutCrashing() {
        final class NilDocProxy: NSObject {
            @objc var documentIdentifier: NSUUID? { nil }
        }
        final class ValidDocProxy: NSObject {
            let value: NSUUID
            init(_ value: NSUUID) { self.value = value }
            @objc var documentIdentifier: NSUUID? { value }
        }
        final class NoSelectorProxy: NSObject {}

        #expect(SafeDocumentIdentifier.read(from: nil) == nil)
        #expect(SafeDocumentIdentifier.read(from: NilDocProxy()) == nil)
        #expect(SafeDocumentIdentifier.read(from: NoSelectorProxy()) == nil)

        let expected = UUID()
        let valid = ValidDocProxy(expected as NSUUID)
        #expect(SafeDocumentIdentifier.read(from: valid) == expected)
    }

    @Test func keyboardExtensionSourcesUseSafeDocumentIdentifierAndAvoidHeavySpellChecker() throws {
        let iosRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios

        let dirs = [
            iosRoot.appendingPathComponent("VoxtKit/Sources/VoxtKeyboard", isDirectory: true),
            iosRoot.appendingPathComponent("App/Keyboard", isDirectory: true),
        ]

        var scannedFiles = 0
        for dir in dirs {
            guard let enumerator = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: nil) else {
                continue
            }
            for case let fileURL as URL in enumerator where fileURL.pathExtension == "swift" {
                scannedFiles += 1
                let source = try String(contentsOf: fileURL, encoding: .utf8)
                #expect(
                    !source.contains("proxy?.documentIdentifier") && !source.contains("textDocumentProxy.documentIdentifier"),
                    "\(fileURL.lastPathComponent) must read documentIdentifier via SafeDocumentIdentifier.read(from:)"
                )
                #expect(
                    !source.contains("UITextChecker"),
                    "\(fileURL.lastPathComponent) must not instantiate UITextChecker inside the keyboard extension"
                )
            }
        }
        #expect(scannedFiles >= 2, "Expected to audit keyboard extension Swift sources")
    }

    @Test func keyboardLifecycleOperationsStayWithinMainThreadBudget() {
        let s = ready()
        let clock = ContinuousClock()
        let elapsed = clock.measure {
            s.model.appear()
            for _ in 0..<25 {
                s.model.fieldChanged()
                s.model.refresh(checkLanguage: false)
            }
            s.model.disappear()
        }
        #expect(elapsed < .milliseconds(150), "Keyboard lifecycle loop took \(elapsed)")
    }
}
