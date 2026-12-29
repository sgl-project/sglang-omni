import AppKit
import CoreGraphics
import Foundation
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

/// TextIO.copySelection at its boundary: the clipboard, the held keys and
/// the posted ⌘C are faked, the ordering is real. #3835 (a shortcut
/// modifier still held turns the helper's ⌘C into no copy) and the
/// clipboard snapshot's place after the modifier wait (a change during
/// the wait is the user's newer clipboard, not the ⌘C's result).
final class CopySelectionTests: XCTestCase {
    /// The world copySelection runs against, scripted by each test.
    private final class Fake: @unchecked Sendable {
        var items: [[NSPasteboard.PasteboardType: Data]] = [[.string: Data("user text".utf8)]]
        var changes = 5
        var now = 0.0
        var flags: CGEventFlags = .maskControl
        var sleepCount = 0
        /// What happens on each sleep (another process writing, the user
        /// lifting a key), by sleep number.
        var onSleep: ((Int, Fake) -> Void)?
        /// What the app puts on the clipboard for the posted ⌘C; nil: it
        /// copied nothing.
        var copyText: String?
        var postedKey: UInt16?
        var postedWithFlags: CGEventFlags?
        var nowAtPost: Double?
        var readCalls = 0
        var restoredSnap: [[NSPasteboard.PasteboardType: Data]]?

        func write(_ text: String) {
            items = [[.string: Data(text.utf8)]]
            changes += 1
        }

        func world() -> CopyWorld {
            CopyWorld(
                snapshot: { (self.items, self.changes) },
                changeCount: { self.changes },
                heldFlags: { self.flags },
                copyKey: { 34 }, // C with Dvorak
                postCopy: { key in
                    self.postedKey = key
                    self.postedWithFlags = self.flags
                    self.nowAtPost = self.now
                    // As the apps in the reports: a ⌘C posted with a
                    // blocking modifier still held copies nothing
                    // (Chrome reads Control+⌘C as no copy, #3835).
                    if self.flags.isEmpty, let text = self.copyText { self.write(text) }
                },
                readAndRestore: { snap in
                    self.readCalls += 1
                    self.restoredSnap = snap
                    let text = self.items.first?[.string].flatMap { String(data: $0, encoding: .utf8) }
                    self.items = snap
                    self.changes += 1
                    return (text, ["public.utf8-plain-text"], [:], nil)
                },
                restore: { snap in
                    self.items = snap
                    self.changes += 1
                },
                now: { self.now },
                sleep: { ns in
                    self.sleepCount += 1
                    self.now += Double(ns) / 1_000_000
                    self.onSleep?(self.sleepCount, self)
                }
            )
        }
    }

    /// Use the real pasteboard operations with a scripted ⌘C and clock.
    private func copyWorld(_ clipboard: PasteClipboard, postCopy: @escaping @MainActor @Sendable () -> Void) -> CopyWorld {
        let clock = Fake()
        var world = CopyWorld.live { clipboard }
        world.heldFlags = { [] }
        world.now = { clock.now }
        world.sleep = { ns in clock.now += Double(ns) / 1_000_000 }
        world.postCopy = { _ in onMainSync(postCopy) }
        return world
    }

    /// Rewrite needs ⌘C before the previous dictation's delayed restore runs.
    @MainActor func testSelectionCopyDuringPendingPaste() async {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        let clipboard = PasteClipboard(board)
        let world = copyWorld(clipboard) {
            clipboard.board.clearContents()
            clipboard.board.setString("selection", forType: .string)
        }

        board.setString("original", forType: .string)
        let count = clipboard.write("dictation", restore: true)
        let gate = AsyncStream<Void>.makeStream()
        let pending = clipboard.schedule(count, in: PendingRestores()) {
            for await _ in gate.stream {}
        }
        var editorRead: String?
        clipboard.willWait = {
            editorRead = board.string(forType: .string)
            gate.continuation.finish()
        }
        let result = await TextIO.copySelection(timeoutMs: 300, modifierWaitMs: 0, world: world)
        XCTAssertEqual(editorRead, "dictation", "the late reader must see the transcript before ⌘C")
        gate.continuation.finish()
        await pending.value
        XCTAssertEqual(result.text, "selection")
        XCTAssertFalse(clipboard.restore(count))
        XCTAssertEqual(board.string(forType: .string), "original")

        let next = clipboard.write("second", restore: true)
        board.clearContents()
        board.setString("new copy", forType: .string)
        let again = await TextIO.copySelection(timeoutMs: 300, modifierWaitMs: 0, world: world)
        XCTAssertEqual(again.text, "selection")
        XCTAssertFalse(clipboard.restore(next))
        XCTAssertEqual(board.string(forType: .string), "new copy")
    }

    /// If ⌘C does nothing, the paste timer must not supply the user's clipboard as the selection.
    @MainActor func testPasteRestoreIsNotASelection() async {
        let board = NSPasteboard.withUniqueName()
        defer { board.releaseGlobally() }
        board.setString("original", forType: .string)
        let clipboard = PasteClipboard(board)
        let count = clipboard.write("dictation", restore: true)
        var editorRead: String?
        clipboard.willWait = {
            editorRead = board.string(forType: .string)
            XCTAssertTrue(clipboard.restore(count))
        }
        defer { clipboard.willWait = nil }
        let world = copyWorld(clipboard) {
            XCTAssertEqual(editorRead, "dictation")
            XCTAssertEqual(board.string(forType: .string), "original")
        }

        let result = await TextIO.copySelection(timeoutMs: 300, modifierWaitMs: 0, world: world)
        XCTAssertNil(result.text)
        XCTAssertEqual(board.string(forType: .string), "original")
    }

    /// Another process writes to the clipboard during the modifier wait
    /// and the ⌘C copies nothing: that write is not the selection, and
    /// nothing is restored over it.
    func testClipboardChangeDuringWaitIsNotTheCopy() async {
        let f = Fake()
        f.onSleep = { n, f in
            if n == 1 { f.write("external") } // another process, mid-wait
            if n == 2 { f.flags = [] } // the user lifts Control
        }
        let r = await TextIO.copySelection(timeoutMs: 50, modifierWaitMs: 800, world: f.world())
        XCTAssertNil(r.text, "the external write is not the ⌘C's result: \(r.note)")
        XCTAssertEqual(r.note, "copy: clipboard unchanged")
        XCTAssertEqual(f.readCalls, 0, "nothing read, nothing restored")
        XCTAssertNil(f.restoredSnap)
    }

    /// The snapshot taken after the wait is what the restore puts back:
    /// a clipboard written during the wait survives the ⌘C.
    func testRestoreKeepsClipboardWrittenDuringWait() async {
        let f = Fake()
        f.copyText = "selected text"
        f.onSleep = { n, f in
            if n == 1 { f.write("external") }
            if n == 2 { f.flags = [] }
        }
        let r = await TextIO.copySelection(timeoutMs: 50, modifierWaitMs: 800, world: f.world())
        XCTAssertEqual(r.text, "selected text", r.note)
        XCTAssertEqual(r.note, "copy: changed")
        let restored = f.restoredSnap?.first?[.string].flatMap { String(data: $0, encoding: .utf8) }
        XCTAssertEqual(restored, "external", "the restore puts back the snapshot from after the wait, not over it")
    }

    /// The ⌘C is posted only once the shortcut's modifiers have lifted:
    /// the app reads ⌘C, not Control+⌘C (#3835).
    func testCopyWaitsForModifierRelease() async {
        let f = Fake()
        f.copyText = "selected text"
        f.onSleep = { n, f in
            if n == 3 { f.flags = [] }
        }
        let r = await TextIO.copySelection(timeoutMs: 50, modifierWaitMs: 800, world: f.world())
        XCTAssertEqual(f.postedWithFlags, [], "posted while Control was still held")
        XCTAssertEqual(f.postedKey, 34, "the key that the layout in use has for C")
        XCTAssertEqual(r.note, "copy: changed", "no held= once the keys lifted")
        XCTAssertEqual(r.text, "selected text")
    }

    /// A modifier that never lifts (a hold-to-record shortcut keeps its
    /// key down) blocks the ⌘C: posting it would reach the app as a
    /// chord that copies nothing (#3835), so after modifierWaitMs the
    /// copy is skipped and no contaminated key is posted.
    func testCopySkippedWhileModifierHeld() async {
        let f = Fake()
        f.copyText = "selected text"
        let r = await TextIO.copySelection(timeoutMs: 50, modifierWaitMs: 100, world: f.world())
        XCTAssertNil(f.postedWithFlags, "no contaminated keystroke")
        XCTAssertNil(r.text)
        XCTAssertEqual(r.note, "copy: skipped held=control")
        XCTAssertEqual(f.now, 100, "the wait is modifierWaitMs, no more")
        XCTAssertEqual(f.readCalls, 0, "the clipboard is never touched")
    }

    /// A modifier that goes down while the key of C is looked up blocks
    /// the ⌘C as one still held does (#3835).
    func testCopySkippedWhenModifierGoesDownDuringLookUp() async {
        let f = Fake()
        f.flags = []
        var world = f.world()
        world.copyKey = { f.flags = .maskControl; return 8 }
        let r = await TextIO.copySelection(timeoutMs: 50, modifierWaitMs: 0, world: world)
        XCTAssertNil(f.postedWithFlags, "no contaminated keystroke")
        XCTAssertEqual(r.note, "copy: skipped held=control")
    }

    /// VX-141: the app writes the copied selection in two steps, the text
    /// and, 20 ms later, a picture of it. The user's clipboard ends as it
    /// was, not as the app's picture.
    func testLateSecondWriteLeavesTheUserClipboard() async {
        let f = Fake()
        f.flags = []
        f.copyText = "selected text"
        var landed = false
        let late: (Fake) -> Void = { f in
            guard !landed, let at = f.nowAtPost, f.now >= at + 20 else { return }
            landed = true
            f.items[0][.png] = Data([0x89])
            f.changes += 1
        }
        f.onSleep = { _, f in late(f) }
        let r = await TextIO.copySelection(timeoutMs: 300, modifierWaitMs: 800, world: f.world())
        f.now += 100
        late(f) // the app's second write, if it had not landed yet
        XCTAssertEqual(r.text, "selected text", r.note)
        XCTAssertEqual(f.items, [[.string: Data("user text".utf8)]], "the user's clipboard changed")
    }
}
