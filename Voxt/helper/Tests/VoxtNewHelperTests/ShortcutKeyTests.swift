import Carbon
import Foundation
@testable import VoxtNewHelper
import XCTest

/// Where ⌘C and ⌘V are in the layouts that macOS ships. Nothing is
/// selected and nothing is posted here: the test reads the layouts.
final class ShortcutKeyTests: XCTestCase {
    @MainActor private func layout(_ name: String) throws -> TISInputSource {
        let id = [kTISPropertyInputSourceID as String: "com.apple.keylayout.\(name)"] as CFDictionary
        let found = TISCreateInputSourceList(id, true)?.takeRetainedValue() as? [TISInputSource]
        return try XCTUnwrap(found?.first, name)
    }

    /// At the keys that a U.S. keyboard has for ⌘C and ⌘V, Dvorak has ⌘J
    /// and ⌘K, and Turkish F has ⌘V and ⌘C.
    @MainActor
    func testShortcutsFollowTheKeyboardLayout() throws {
        let keys: [(layout: String, c: UInt16, v: UInt16)] = [
            ("US", 8, 9), ("French", 8, 9), ("Russian", 8, 9), ("DVORAK-QWERTYCMD", 8, 9),
            ("Dvorak", 34, 47), ("Dvorak-Right", 37, 43), ("Turkish-Standard", 9, 8),
            ("Turkmen", 8, 9), // no key gives c or v
        ]
        for want in keys {
            let layout = try layout(want.layout)
            XCTAssertEqual(shortcutKey("c", us: 8, layout: layout), want.c, "⌘C with \(want.layout)")
            XCTAssertEqual(shortcutKey("v", us: 9, layout: layout), want.v, "⌘V with \(want.layout)")
        }
        XCTAssertEqual(shortcutKey("v", us: 9, layout: nil), 9, "no layout to read")
    }
}
