import AppKit
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

final class TaskPasteTests: XCTestCase {
    private let app = App(pid: 7, bundleId: nil, name: nil)
    private let editor = NSObject()

    private func field(pid: Int = 7, element: NSObject? = nil, at: Int = 2, length: Int = 3,
                       text: String? = "old") -> TaskPaste.Field {
        TaskPaste.Field(pid: pid, element: element ?? editor, range: CFRange(location: at, length: length),
                        selection: length == 0 ? nil : text)
    }

    func testSelectionMustStillMatch() {
        let original = field(text: "早👋")
        XCTAssertTrue(original.matches(field(text: "早👋")))
        XCTAssertFalse(original.matches(field(text: "好👋")))
        XCTAssertFalse(original.matchesSelection("好👋"))
        XCTAssertFalse(field(text: nil).matches(field(text: nil)))
        XCTAssertFalse(field(length: 0).matchesSelection("unexpected"))
    }

    @MainActor func testFocusMovedWhilePreparingClipboard() {
        let original = field()
        let changed: [TaskPaste.Field?] = [nil, field(pid: 42), field(element: NSObject()), field(at: 3), field(length: 0),
                                           field(text: "new"), field(text: nil)]
        for current in changed {
            let result = TaskPaste.send(target: app.pid, front: app, original: original, focused: current, ready: true,
                                        start: monotonicMs(), post: { _ in XCTFail("sent to the wrong editor"); return true },
                                        putBack: { (true, false) })
            XCTAssertEqual(result?.posted, false)
            XCTAssertEqual(result?.restored, true)
        }
    }

    @MainActor func testMissingOriginalNeverFallsBackToPID() {
        let result = TaskPaste.send(target: app.pid, front: app, original: nil, focused: field(), ready: true,
                                    start: monotonicMs(), post: { _ in XCTFail("no original field"); return true },
                                    putBack: { (true, false) })
        XCTAssertEqual(result?.posted, false)
    }

    @MainActor func testRefusedTaskPasteDuringPendingRestore() {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        board.setString("original", forType: .string)
        let clipboard = PasteClipboard(board)
        let earlier = clipboard.write("dictation", restore: true)
        let task = clipboard.writeChecked("task", restore: true)
        XCTAssertTrue(task.wrote)
        let result = TaskPaste.send(target: app.pid, front: app, original: field(), focused: nil,
                                    ready: task.wrote && board.changeCount == task.count, start: monotonicMs(),
                                    post: { _ in XCTFail("focus changed"); return true },
                                    putBack: {
                                        let restored = clipboard.restore(task.count)
                                        return (restored, !restored)
                                    })
        XCTAssertEqual(result?.restored, true)
        XCTAssertFalse(clipboard.restore(earlier))
        XCTAssertEqual(board.string(forType: .string), "original")
    }

    @MainActor func testNothingIsPastedWhileMacOSAsksTheUser() {
        let result = TaskPaste.send(target: app.pid, front: app, original: field(), focused: field(), ready: true, asks: true,
                                    start: monotonicMs(), post: { _ in XCTFail("pasted beside a system dialog"); return true },
                                    putBack: { (true, false) })
        XCTAssertEqual(result?.posted, false)
        XCTAssertEqual(result?.restored, true)
        XCTAssertEqual(result?.systemPrompt, true)
    }

    @MainActor func testClipboardTaken() {
        let result = TaskPaste.send(target: app.pid, front: app, original: field(), focused: field(), ready: false,
                                    start: monotonicMs(), post: { _ in XCTFail("pasted a later copy"); return true },
                                    putBack: { (false, true) })
        XCTAssertEqual(result?.posted, false)
        XCTAssertEqual(result?.clipboardTaken, true)
        XCTAssertEqual(result?.restored, false)
    }

    @MainActor func testDirectedPasteDoesNotRetry() {
        for sent in [false, true] {
            var calls: [pid_t] = []
            var restores = 0
            let result = TaskPaste.send(target: app.pid, front: app, original: field(length: 0), focused: field(length: 0),
                                        ready: true, start: monotonicMs(), post: { calls.append($0); return sent },
                                        putBack: { restores += 1; return (true, false) })
            XCTAssertEqual(calls, [7])
            XCTAssertEqual(result == nil, sent)
            XCTAssertEqual(restores, sent ? 0 : 1)
        }
    }
}
