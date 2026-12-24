import Carbon
import CoreGraphics
import Foundation

/// Which key types a character on the user's keyboard layout. An app takes
/// the shortcut from the character: where a US keyboard has A, a French one
/// has Q, and ⌘Q quits.
public struct KeyLayout: Sendable {
    /// The layout's 'uchr' data.
    private let data: Data
    private let keyboardType: UInt32

    public init(data: Data, keyboardType: UInt32 = UInt32(LMGetKbdType())) {
        self.data = data
        self.keyboardType = keyboardType
    }

    /// The key for a character in lower case, and whether it needs Shift.
    /// Layouts without Latin letters have them while Command is down.
    func key(_ character: String, command: Bool) -> (code: CGKeyCode, shift: Bool)? {
        guard !character.isEmpty else { return nil }
        for modifiers in [command ? cmdKey : 0, shiftKey, cmdKey, cmdKey | shiftKey] {
            if let code = Self.codes.first(where: { text($0, modifiers) == character }) { return (code, modifiers & shiftKey != 0) }
        }
        return nil
    }

    /// The keys that type, without the number pad.
    private static let codes: ClosedRange<CGKeyCode> = 0...50

    private func text(_ code: CGKeyCode, _ modifiers: Int) -> String? {
        var dead: UInt32 = 0
        var count = 0
        var characters = [UniChar](repeating: 0, count: 4)
        let status = data.withUnsafeBytes { bytes -> OSStatus in
            guard let layout = bytes.bindMemory(to: UCKeyboardLayout.self).baseAddress else { return OSStatus(paramErr) }
            return UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), UInt32(modifiers >> 8), keyboardType,
                                  OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, characters.count, &count, &characters)
        }
        return status == noErr ? String(utf16CodeUnits: characters, count: count) : nil
    }
}
