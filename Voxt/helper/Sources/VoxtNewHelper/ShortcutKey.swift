import Carbon
import Foundation

/// The key that gives ⌘ and letter in the keyboard layout in use. Apps go
/// by the letter, and a layout can have it at another key than a U.S.
/// keyboard (us): the key of ⌘V there is ⌘K with Dvorak and ⌘C with
/// Turkish F. us when no key gives the letter (Turkmen) or the layout
/// cannot be read.
@MainActor func shortcutKey(_ letter: String, us: UInt16,
                            layout: TISInputSource? = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue()) -> UInt16 {
    guard let layout, let property = TISGetInputSourceProperty(layout, kTISPropertyUnicodeKeyLayoutData) else { return us }
    let data = Unmanaged<CFData>.fromOpaque(property).takeUnretainedValue() as Data
    return data.withUnsafeBytes { bytes in
        guard let keys = bytes.bindMemory(to: UCKeyboardLayout.self).baseAddress else { return us }
        // us first: most layouts have the letter there.
        return ([us] + Array(0..<128)).first { key in
            var dead: UInt32 = 0
            var count = 0
            var text = [UniChar](repeating: 0, count: 4)
            let status = UCKeyTranslate(keys, key, UInt16(kUCKeyActionDown), UInt32(cmdKey >> 8), UInt32(LMGetKbdType()),
                                        OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, text.count, &count, &text)
            return status == noErr && String(decoding: text.prefix(count), as: UTF16.self) == letter
        } ?? us
    }
}
