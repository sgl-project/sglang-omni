import Foundation
import Testing
@testable import VoxtKeyboard

@MainActor
@Suite struct KeyboardFieldTests {
    typealias Setup = KeyboardModelTests.Setup

    private func ready() -> Setup {
        Setup(state: KeyboardModelTests.alive(.ready))
    }

    private func answer(_ text: String, in s: Setup) {
        s.publish(KeyboardModelTests.alive(.done, resultID: 7, result: text, command: 1))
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
}
