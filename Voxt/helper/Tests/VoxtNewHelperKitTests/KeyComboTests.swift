import Carbon
import CoreGraphics
import Foundation
import XCTest
@testable import VoxtNewHelperKit

/// The keys behind the gateway's names, on layouts that macOS brings along.
@MainActor
final class KeyComboTests: XCTestCase {
    private func layout(_ name: String) throws -> KeyLayout {
        let wanted = [kTISPropertyInputSourceID as String: "com.apple.keylayout." + name] as CFDictionary
        let found = TISCreateInputSourceList(wanted, true)?.takeRetainedValue() as? [TISInputSource]
        let data = try XCTUnwrap(TISGetInputSourceProperty(XCTUnwrap(found?.first), kTISPropertyUnicodeKeyLayoutData))
        // An ANSI keyboard, whatever this Mac has.
        return KeyLayout(data: Unmanaged<CFData>.fromOpaque(data).takeUnretainedValue() as Data, keyboardType: 40)
    }

    private func check(_ cases: [(String, CGEventFlags, [CGKeyCode])], on name: String) throws {
        let layout = try layout(name)
        for (text, flags, keys) in cases {
            let got = KeyCombo(text, layout: layout)
            XCTAssertEqual(got?.flags, flags, "\(name) \(text)")
            XCTAssertEqual(got?.keys, keys, "\(name) \(text)")
        }
    }

    func testKeyNames() throws {
        try check([
            ("Enter", [], [36]), (" command + L ", .maskCommand, [37]), ("Command+Shift+p", [.maskCommand, .maskShift], [35]),
            ("ArrowRight+d", [], [124, 2]), ("a+a", [], [0]), ("Option+left", .maskAlternate, [123]), ("F5", [], [96]), ("F12", [], [111]),
            ("+", .maskShift, [24]), ("Command++", [.maskCommand, .maskShift], [24]), ("ctrl+plus", [.maskControl, .maskShift], [24]),
            ("?", .maskShift, [44]), ("Meta+@", [.maskCommand, .maskShift], [19]), ("0", [], [29]), ("-", [], [27]), ("Space", [], [49]),
        ], on: "US")
        let us = try layout("US")
        for text in ["", "Command", "Shift+", "Hyper+a", "a+Command", "?+a", "??", "+a", "é"] { XCTAssertNil(KeyCombo(text, layout: us), text) }
    }

    func testAShortcutIsTheCharacterOfTheLayout() throws {
        // At the US places these would be Command+Q and Command+W.
        try check([("Command+a", .maskCommand, [12]), ("Command+z", .maskCommand, [13]), ("Command+q", .maskCommand, [0]), ("w", [], [6]),
                   ("1", .maskShift, [18]), ("Command+3", .maskCommand, [20]), ("Command+.", [.maskCommand, .maskShift], [43])], on: "French")
        try check([("Command+w", .maskCommand, [43]), ("Command+v", .maskCommand, [47])], on: "Dvorak")
        try check([("Command+w", .maskCommand, [13]), ("w", [], [43])], on: "DVORAK-QWERTYCMD")
        try check([("Command+a", .maskCommand, [0]), ("d", [], [2])], on: "Russian")
        XCTAssertNil(KeyCombo("Command+a", layout: nil))
        XCTAssertEqual(KeyCombo("Command+Enter", layout: nil)?.keys, [36])
    }

    /// The app judges the key's name after Go's TrimSpace, which keeps these.
    func testNoInvisibleCharacterIsDropped() throws {
        let us = try layout("US")
        for hidden in ["\u{200b}", "\u{feff}", "\u{2060}", "\u{180e}"] {
            for text in ["Command+\(hidden)w", "Command+w\(hidden)", "\(hidden)Command+w"] { XCTAssertNil(KeyCombo(text, layout: us)) }
        }
        XCTAssertEqual(KeyCombo("\u{a0}Command\t+\u{3000}w\u{85}", layout: us)?.keys, [13])
    }

    /// Nobody judged the control that Space or Return reaches after a Tab.
    func testNoPressAfterTheFocusMoved() throws {
        let us = try layout("US")
        for text in ["Tab+Space", "Shift+Tab+Enter", "Space+Tab", "Escape+Return"] { XCTAssertEqual(KeyCombo.find(text, layout: us), .failure(.movesFocus), text) }
        for text in ["Tab", "Escape", "Space", "ArrowRight+Space", "Tab+d"] { XCTAssertEqual(KeyCombo.find(text, layout: us), .success(try XCTUnwrap(KeyCombo(text, layout: us))), text) }
        XCTAssertEqual(KeyCombo.find("Hyper+a", layout: us), .failure(.noKey))
    }

    func testKeysThatPressTheFocus() throws {
        let us = try layout("US")
        for text in ["Enter", "Return", "NumpadEnter", "Space", "Command+Enter", "d+Space"] { XCTAssertEqual(KeyCombo(text, layout: us)?.presses, true, text) }
        for text in ["Tab", "a", "Command+a", "Escape"] { XCTAssertEqual(KeyCombo(text, layout: us)?.presses, false, text) }
        XCTAssertEqual(KeyCombo("a", layout: us)?.settleMs, 120)
        XCTAssertEqual(KeyCombo("Command+l", layout: us)?.settleMs, 400)
        XCTAssertEqual(KeyCombo("Enter", layout: us)?.settleMs, 400)
    }
}
