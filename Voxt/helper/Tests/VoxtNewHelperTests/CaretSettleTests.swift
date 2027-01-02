import ApplicationServices
import CoreGraphics
import Foundation
@testable import VoxtNewHelper
@testable import VoxtNewHelperKit
import XCTest

/// TextIO.selection's caret-settle loop with scripted accessibility
/// readings and a fake clock (#4467): a selection made with ⌘A in the
/// shortcut's motion shows up readings late, and a real caret answers
/// only after the app's settle budget is spent.
final class CaretSettleTests: XCTestCase {
    /// Scripted readings and a clock the sleeps advance.
    private final class Fake: @unchecked Sendable {
        var readings: [SelectionReading?]
        var now = 0.0
        var reads = 0
        var copies = 0

        init(_ readings: [SelectionReading?]) { self.readings = readings }

        func world() -> SelectionWorld {
            SelectionWorld(
                read: {
                    self.reads += 1
                    guard !self.readings.isEmpty else { return nil }
                    return self.readings.removeFirst()
                },
                now: { self.now },
                sleep: { ns in self.now += Double(ns) / 1_000_000 }
            )
        }
    }

    private let caret = SelectionReading(role: "AXTextField", selected: nil,
                                         range: CFRange(location: 3, length: 0),
                                         ranged: nil, marker: nil, editable: true)

    /// The first readings are the caret from before the ⌘A; the selection
    /// shows up two readings later and is the answer.
    func testCaretSettleReadsLateSelection() async throws {
        let selected = SelectionReading(role: "AXTextField", selected: "hello world",
                                        range: CFRange(location: 0, length: 11),
                                        ranged: "hello world", marker: nil, editable: true)
        let f = Fake([caret, caret, selected])
        var p = SelectionParams()
        p.caretSettleMs = 600
        p.caretPollMs = 60
        let r = try await TextIO.selection(p, world: f.world())
        XCTAssertEqual(r.text, "hello world")
        XCTAssertEqual(r.via, SelectionVia.ax)
        XCTAssertEqual(f.reads, 3, "the read polled until the selection showed")
        XCTAssertTrue(r.steps?.contains("caret-settle") ?? false, "steps \(r.steps ?? [])")
    }

    /// A caretSettleMs of 0 on the wire disables the settle: the
    /// dictionary's AX-only probe, which must answer inside its own
    /// 300 ms, gets the caret's answer at once.
    func testCaretSettleZeroDisables() async throws {
        let f = Fake([caret, caret])
        var p = SelectionParams()
        p.caretSettleMs = 0
        p.caretPollMs = 60
        let r = try await TextIO.selection(p, world: f.world())
        XCTAssertNil(r.text)
        XCTAssertEqual(r.via, SelectionVia.none)
        XCTAssertEqual(f.reads, 1, "no polling with a zero settle")
        XCTAssertEqual(f.now, 0)
        XCTAssertFalse(r.steps?.contains("caret-settle") ?? true)
        XCTAssertEqual(r.steps?.last, "caret-only")
    }

    /// A page's AX lags the ⌘A the same way a field's does (#3835): an
    /// empty, non-editable AXWebArea reading settles too, and the
    /// selection that shows up a reading later is the answer.
    func testEmptyWebAreaSettlesIntoSelection() async throws {
        let webCaret = SelectionReading(role: "AXWebArea", selected: nil,
                                        range: CFRange(location: 0, length: 0),
                                        ranged: nil, marker: nil, editable: false)
        let page = SelectionReading(role: "AXWebArea", selected: "page text",
                                    range: CFRange(location: 0, length: 9),
                                    ranged: "page text", marker: nil, editable: false)
        let f = Fake([webCaret, page])
        var p = SelectionParams()
        p.caretSettleMs = 600
        p.caretPollMs = 60
        let r = try await TextIO.selection(p, world: f.world())
        XCTAssertEqual(r.text, "page text")
        XCTAssertEqual(r.via, SelectionVia.ax)
        XCTAssertEqual(f.reads, 2, "the empty page reading polled once more")
        XCTAssertTrue(r.steps?.contains("empty-settle") ?? false, "steps \(r.steps ?? [])")
    }

    /// An empty, non-editable reading that stays empty (a PDF view whose
    /// AX shows nothing of the selection, #3835) goes on to ⌘C after the
    /// settle — while a genuine editable caret never does.
    func testEmptyPDFViewSettlesThenCopies() async throws {
        let pdfCaret = SelectionReading(role: "AXScrollArea", selected: nil,
                                        range: CFRange(location: 0, length: 0),
                                        ranged: nil, marker: nil, editable: false)
        let f = Fake([pdfCaret, pdfCaret, pdfCaret])
        var p = SelectionParams()
        p.caretSettleMs = 100
        p.caretPollMs = 60
        p.allowCopy = true
        let copy = CopyWorld(
            snapshot: { ([], 1) },
            changeCount: { 2 },
            heldFlags: { [] },
            copyKey: { 8 },
            postCopy: { _ in },
            readAndRestore: { _ in ("copied page", ["public.utf8-plain-text"], [:], nil) },
            now: { 0 },
            sleep: { _ in }
        )
        let r = try await TextIO.selection(p, world: f.world(), copyWorld: copy)
        XCTAssertEqual(r.text, "copied page")
        XCTAssertEqual(r.via, SelectionVia.copy)
        XCTAssertEqual(f.reads, 3, "the settle ran out before the ⌘C")
        XCTAssertTrue(r.steps?.contains("empty-settle") ?? false, "steps \(r.steps ?? [])")
    }

    /// A nil range is an empty reading too (fixture c23 reads an
    /// AXGroup's range as nil): a non-editable AXWebArea with no range
    /// settles, and the selection that shows up later is the answer.
    func testNilRangeWebAreaSettlesIntoSelection() async throws {
        let webEmpty = SelectionReading(role: "AXWebArea", selected: nil,
                                        range: nil, ranged: nil, marker: nil, editable: false)
        let page = SelectionReading(role: "AXWebArea", selected: "page text",
                                    range: CFRange(location: 0, length: 9),
                                    ranged: "page text", marker: nil, editable: false)
        let f = Fake([webEmpty, page])
        var p = SelectionParams()
        p.caretSettleMs = 600
        p.caretPollMs = 60
        let r = try await TextIO.selection(p, world: f.world())
        XCTAssertEqual(r.text, "page text")
        XCTAssertEqual(r.via, SelectionVia.ax)
        XCTAssertEqual(f.reads, 2, "the nil-range reading polled once more")
        XCTAssertTrue(r.steps?.contains("empty-settle") ?? false, "steps \(r.steps ?? [])")
    }

    /// focus=nil does not settle: nothing is focused (the desktop), a
    /// state, not a reading that can lag the ⌘A. The answer comes from
    /// the first reading (here: no copy allowed, so none).
    func testFocusNilDoesNotSettle() async throws {
        let page = SelectionReading(role: "AXWebArea", selected: "page text",
                                    range: CFRange(location: 0, length: 9),
                                    ranged: "page text", marker: nil, editable: false)
        let f = Fake([nil, page])
        var p = SelectionParams()
        p.caretSettleMs = 600
        p.caretPollMs = 60
        let r = try await TextIO.selection(p, world: f.world())
        XCTAssertNil(r.text)
        XCTAssertEqual(r.via, SelectionVia.none)
        XCTAssertEqual(f.reads, 1, "a missing focus is final, not polled")
        XCTAssertEqual(f.now, 0)
        XCTAssertEqual(r.steps, ["focus=nil"])
    }

    /// A caret that stays a caret is the answer once the app's settle
    /// budget is spent: caret-only, none, no ⌘C.
    func testCaretSettleGivesUpAfterTheBudget() async throws {
        let f = Fake([caret, caret, caret, caret])
        var p = SelectionParams()
        p.caretSettleMs = 100
        p.caretPollMs = 60
        p.allowCopy = true
        let r = try await TextIO.selection(p, world: f.world())
        XCTAssertNil(r.text)
        XCTAssertEqual(r.via, SelectionVia.none)
        XCTAssertEqual(f.reads, 3, "the third reading is past the budget")
        XCTAssertEqual(f.now, 120, "two polls of 60 ms spend the 100 ms budget")
        XCTAssertEqual(r.steps?.first, "focus=AXTextField")
        XCTAssertEqual(r.steps?.last, "caret-only")
    }

    /// A web page's field keeps the focus while the text selected is
    /// outside it (Slack, a terminal in Electron): only ⌘C reads that, and
    /// without the settle, so the shortcut stays quick.
    func testWebFieldCaretCopies() async throws {
        let field = SelectionReading(role: "AXTextArea", selected: nil,
                                     range: CFRange(location: 0, length: 0),
                                     ranged: nil, marker: "", editable: true)
        var p = SelectionParams()
        p.caretSettleMs = 600
        p.caretPollMs = 60
        p.allowCopy = true
        for (copied, want) in [("selected in the page", "selected in the page"), ("the caret's line\n", nil), ("two\nlines\n", "two\nlines\n")] {
            let f = Fake([field, field])
            let r = try await TextIO.selection(p, world: f.world(), copyWorld: copyWorld(copied))
            XCTAssertEqual(r.text, want)
            XCTAssertNil(r.terminalOutput)
            XCTAssertEqual(f.reads, 1, "no settle before the ⌘C")
        }
        // A modifier held turns ⌘C into another shortcut: wait as for any caret.
        let held = Fake([field, field, field])
        p.caretSettleMs = 100
        let r = try await TextIO.selection(p, world: held.world(), copyWorld: copyWorld("x", held: .maskAlternate))
        XCTAssertNil(r.text)
        XCTAssertEqual(r.steps?.last, "caret-only")
    }

    /// An output selection can coexist with an empty input caret. With a
    /// confirmed terminal, even an entire line ending in a newline is real.
    func testTranslateTerminalSelection() async throws {
        for mode in ["app", "xterm"] {
            var p = SelectionParams()
            p.allowCopy = mode == "app"
            p.terminalCopy = mode
            let field = SelectionReading(role: "AXTextArea", selected: nil,
                                         range: CFRange(location: 959, length: 0),
                                         ranged: nil, marker: mode == "app" ? nil : "", editable: true,
                                         terminalFocused: { true })
            for text in ["word", "a whole line\n", "first\nsecond\n"] {
                let f = Fake(Array(repeating: field, count: 11))
                let result = try await TextIO.selection(p, world: f.world(), copyWorld: copyWorld(text))
                XCTAssertEqual(result.via, SelectionVia.copy)
                XCTAssertEqual(result.terminalOutput, true)
                XCTAssertEqual(result.text, text)
                XCTAssertEqual(f.reads, 1)
            }
        }
    }

    func testTerminalInputIdentification() {
        XCTAssertTrue(TerminalFocus.isTerminalInput(classes: ["xterm-helper-textarea"], label: nil))
        for label in ["Terminal input", "Terminal 1, zsh\nPress …", "终端 2，zsh", "终端输入"] {
            XCTAssertTrue(TerminalFocus.isTerminalInput(classes: [], label: label))
        }
        for label in ["Terminal", "Terminal settings", "Terminal 1.swift", "Editor content", ""] {
            XCTAssertFalse(TerminalFocus.isTerminalInput(classes: [], label: label))
        }
        XCTAssertFalse(TerminalFocus.isTerminalInput(classes: ["inputarea"], label: "Terminal input"))
    }

    func testTerminalControlsAcrossHosts() {
        func matches(_ attributes: [String: CFTypeRef], role: String = "AXTextArea", allowCopy: Bool = true) -> Bool {
            TerminalFocus.recognizes(role: role, mode: "xterm", allowCopy: allowCopy, caretOnly: true) { attributes[$0] }
        }
        XCTAssertTrue(matches([kAXIdentifierAttribute: "terminal-view" as CFString]))
        XCTAssertTrue(matches([kAXRoleDescriptionAttribute: "Terminal emulator" as CFString], role: "AXGroup"))
        XCTAssertTrue(matches([kAXSubroleAttribute: "AXTerminal" as CFString], role: "AXScrollArea"))
        XCTAssertTrue(matches(["AXDOMClassList": ["xterm-helper-textarea"] as CFArray], role: "AXTextField", allowCopy: false))
        XCTAssertTrue(matches([kAXDescriptionAttribute: "终端输入" as CFString], role: "AXTextField", allowCopy: false))
        XCTAssertFalse(matches([:]))
        XCTAssertFalse(matches([kAXIdentifierAttribute: "terminal-search" as CFString], role: "AXTextField"))
        XCTAssertFalse(matches([kAXIdentifierAttribute: "terminal-view" as CFString], role: "AXButton"))
        XCTAssertFalse(matches([kAXSubroleAttribute: "AXSecureTextField" as CFString, kAXIdentifierAttribute: "terminal-input" as CFString]))
        XCTAssertFalse(matches(["AXDOMClassList": ["inputarea"] as CFArray, kAXDescriptionAttribute: "Terminal input" as CFString]))
    }

    func testOutputRangeBehindCaret() throws {
        var empty = CFRange(location: 5, length: 0)
        var selected = CFRange(location: 41, length: 7)
        let caret = try XCTUnwrap(AXValueCreate(.cfRange, &empty))
        let output = try XCTUnwrap(AXValueCreate(.cfRange, &selected))
        func matches(_ ranges: [AXValue], allowCopy: Bool = true, caretOnly: Bool = true) -> Bool {
            TerminalFocus.recognizes(role: "AXTextArea", mode: "xterm", allowCopy: allowCopy, caretOnly: caretOnly) {
                $0 == kAXSelectedTextRangesAttribute ? ranges as CFArray : nil
            }
        }
        XCTAssertTrue(matches([caret, output]))
        XCTAssertFalse(matches([caret]))
        XCTAssertFalse(matches([output], allowCopy: false))
        XCTAssertFalse(matches([output], caretOnly: false))
    }

    func testSecureFieldDoesNotFallThroughToCopy() async throws {
        var p = SelectionParams()
        p.terminalCopy = "xterm"
        p.allowCopy = true
        let f = Fake([SelectionReading(role: "AXTextField", selected: nil, range: nil, ranged: nil, marker: "",
                                       editable: false, secure: true)])
        let result = try await TextIO.selection(p, world: f.world(), copyWorld: copyWorld("not selected", fake: f))
        XCTAssertNil(result.text)
        XCTAssertNil(result.terminalOutput)
        XCTAssertEqual(f.copies, 0)
    }

    func testTerminalRechecksFocusInTheOriginalApp() throws {
        let pid = getpid()
        let element = AXUIElementCreateApplication(pid)
        let target = try XCTUnwrap(TerminalFocus(element, pid: Int(pid), mode: "app", allowCopy: true, role: "AXTextArea"))
        // Only an app-scoped query can find this element (Orca on macOS 27).
        let focus: (pid_t?) -> AXUIElement? = { $0 == pid ? element : nil }
        XCTAssertTrue(target.matches(front: pid, focused: focus))
        XCTAssertFalse(target.matches(front: pid) { _ in nil })
        XCTAssertFalse(target.matches(front: pid) { _ in AXUIElementCreateSystemWide() })
        XCTAssertFalse(target.matches(front: nil, focused: focus))
        XCTAssertFalse(target.matches(front: pid + 1, focused: focus))
    }

    func testTerminalCopyChecksFocusAndClipboard() async throws {
        var p = SelectionParams()
        p.terminalCopy = "xterm"
        p.allowCopy = false
        p.caretSettleMs = 0
        p.copyTimeoutMs = 40
        let field = SelectionReading(role: "AXTextArea", selected: nil, range: CFRange(location: 0, length: 0),
                                     ranged: nil, marker: "", editable: true)
        for (focus, copies) in [(nil, 0), (false, 0), (true, 1)] {
            var target = field
            if let focus { target.terminalFocused = { focus } }
            let f = Fake([target])
            let r = try await TextIO.selection(p, world: f.world(), copyWorld: copyWorld(nil, fake: f))
            XCTAssertEqual(f.copies, copies)
            XCTAssertNil(r.text)
            XCTAssertEqual(r.via, SelectionVia.none)
        }
        // The clipboard changed while checking the original field. Do not
        // post Copy or mistake the new clipboard for the terminal selection.
        var target = field
        target.terminalFocused = { true }
        let f = Fake([target])
        var changed = copyWorld("not selected", fake: f)
        changed.changeCount = { 2 }
        let r = try await TextIO.selection(p, world: f.world(), copyWorld: changed)
        XCTAssertNil(r.text)
        XCTAssertEqual(f.copies, 0)
    }

    func testTerminalSelectionUsesAccessibilityFirst() async throws {
        var p = SelectionParams()
        p.allowCopy = true
        p.terminalCopy = "app"
        for via in [SelectionVia.ax, SelectionVia.axRange, SelectionVia.axMarker] {
            let selected = SelectionReading(role: "AXTextArea", selected: via == SelectionVia.ax ? "word" : nil,
                                            range: CFRange(location: 2, length: 4), ranged: via == SelectionVia.axRange ? "word" : nil,
                                            marker: via == SelectionVia.axMarker ? "word" : nil, editable: true, terminalFocused: { true })
            let f = Fake([selected])
            let result = try await TextIO.selection(p, world: f.world(), copyWorld: copyWorld("other", fake: f))
            XCTAssertEqual(result.text, "word")
            XCTAssertEqual(result.via, via)
            XCTAssertEqual(result.terminalOutput, true)
            XCTAssertEqual(f.copies, 0)
        }
    }

    func testTerminalLostFocusAfterCopy() async throws {
        // A later clipboard change might belong to the new window.
        let f = Fake([])
        f.readings = [SelectionReading(role: "AXTextArea", selected: nil, range: CFRange(location: 1, length: 0),
                                       ranged: nil, marker: nil, editable: true, terminalFocused: { f.copies == 0 })]
        var p = SelectionParams()
        p.terminalCopy = "app"
        p.allowCopy = true
        var copy = copyWorld("other window", fake: f)
        copy.readAndRestore = { _ in
            XCTFail("must leave the new clipboard alone")
            return (nil, [], [:], nil)
        }
        let result = try await TextIO.selection(p, world: f.world(), copyWorld: copy)
        XCTAssertEqual(f.copies, 1)
        XCTAssertNil(result.text)
        XCTAssertEqual(result.via, SelectionVia.none)
    }

    private func copyWorld(_ text: String?, held: CGEventFlags = [], fake: Fake = Fake([])) -> CopyWorld {
        CopyWorld(snapshot: { ([], 1) }, changeCount: { text == nil ? 1 : 1 + fake.copies }, heldFlags: { held },
                  copyKey: { 8 }, postCopy: { _ in fake.copies += 1 },
                  readAndRestore: { _ in (text ?? "old clipboard", ["public.utf8-plain-text"], [:], nil) },
                  now: { fake.now }, sleep: { fake.now += Double($0) / 1_000_000 })
    }
}
