import Foundation
import VoxtBridge
import VoxtKit
#if os(iOS)
import UIKit
#else
import AppKit
#endif

/// Thread-safe holder for the active in-app UI language tag ("", "en", "zh-Hans").
enum UILanguage {
    private static let lock = NSLock()
    private static var value = ""

    static var current: String {
        get {
            lock.lock()
            defer { lock.unlock() }
            return value
        }
        set {
            lock.lock()
            value = newValue
            lock.unlock()
        }
    }
}

/// A user-visible string: the literal English message is the key, its
/// Simplified Chinese in Resources/zh-Hans.lproj (as internal/i18n's T on
/// macOS). LocalizationTests checks that every L literal has both.
func L(_ key: String) -> String {
    AppLocalization.string(key, in: Bundle.module, language: UILanguage.current)
}

/// L with format arguments ("%@", "%d").
func L(_ key: String, _ args: CVarArg...) -> String {
    let supported = AppLocalization.supportedLocales(in: Bundle.module)
    return String(format: L(key), locale: AppLocalization.locale(for: UILanguage.current, supported: supported), arguments: args)
}

/// Whether the app shows Chinese (the language names follow it).
var showsChinese: Bool {
    AppLocalization.isChinese(UILanguage.current, supported: AppLocalization.supportedLocales(in: Bundle.module))
}

extension Feature {
    var label: String {
        switch self {
        case .transcribe: return L("Transcribe")
        case .translate: return L("Translate")
        case .rewrite: return L("Rewrite")
        }
    }

    var symbol: String {
        switch self {
        case .transcribe: return "text.bubble"
        case .translate: return "globe"
        case .rewrite: return "wand.and.stars"
        }
    }
}

extension SessionProblem {
    var message: String {
        switch self {
        case .microphoneDenied: return L("Voxt cannot use the microphone. Allow it in Settings → Privacy → Microphone.")
        case .microphoneBusy: return L("Another recording is already in progress.")
        case .microphoneInUse: return L("Another app is using the microphone, such as a call. Try again when it ends.")
        case .microphoneUnavailable: return L("The microphone could not start for now. Tap to try again.")
        case .microphoneNeedsApp: return L("The microphone can only restart with Voxt open. Tap to open Voxt.")
        case .speechNotAuthorized: return L("Speech recognition is not allowed. Allow it in Settings → Privacy → Speech Recognition.")
        case .noSpeech: return L("No speech was heard.")
        case .notOffline(let locale): return L("This iPhone cannot recognise %@ offline. Turn off \"Only on this iPhone\" or choose a remote speech model.", locale)
        case .speech(let detail): return L("Speech recognition failed: %@", detail)
        case .languageModel(let detail): return L("The language model failed: %@", detail)
        case .config(let detail): return L("Check Settings → Language models: %@", detail)
        case .speechConfig(let detail): return L("Check Settings → Speech models: %@", detail)
        case .missing("key"): return L("Add the API key in Settings → Language models.")
        case .missing("model"): return L("Choose a model in Settings → Language models.")
        case .missing("address"): return L("Enter the API address in Settings → Language models.")
        case .missing("sign_in"): return L("This service needs a sign-in, which the iOS app does not offer yet. Choose another in Settings → Language models.")
        case .missing: return L("Choose a service in Settings → Language models.")
        case .notTranslated: return L("The language model did not translate the text.")
        case .truncated: return L("The answer stopped at the language model's length limit.")
        case .emptyAnswer: return L("The language model returned an empty answer.")
        case .noSource: return L("Type or paste the text first.")
        case .other(let detail): return detail
        case .localModels(let p): return p.message
        case .cleanupSkipped(let s): return s.message
        }
    }
}

extension SessionProblem {
    /// H4: its message already says what was kept.
    var isCleanupSkip: Bool { if case .cleanupSkipped = self { true } else { false } }
}

extension CleanupSkip {
    /// H4: one short reason beside a local result that is not the full clean-up (history and keyboard).
    var message: String {
        switch self {
        case .notLoaded: L("Recognition only: the cleanup model was not loaded.")
        case .held(.lowPower): L("Recognition only: cleanup waits while Low Power Mode is on.")
        case .held(.hot): L("Recognition only: cleanup waits while the iPhone is hot.")
        case .restoring: L("Recognition only: the cleanup was still coming back.")
        case .cut: L("Kept your wording: the cleanup took too long.")
        case .failed: L("Kept your wording: the cleanup failed.")
        case .refused(.number): L("Kept your wording: a number changed.")
        case .refused(.name): L("Kept your wording: a name was dropped.")
        case .refused(.term): L("Kept your wording: a term changed.")
        case .refused(.language): L("Kept your wording: it was translated.")
        case .refused(.meaning): L("Kept your wording: the meaning changed.")
        case .refused(.correction): L("Kept your wording: a correction was undone.")
        case .refused(.omission): L("Kept your wording: words were left out.")
        }
    }
}

extension PackageProblem {
    /// What to do, for the settings page and the keyboard.
    var message: String {
        switch self {
        case .manifestCorrupt: L("The model list (manifest.json) is damaged. Copy it again together with the models.")
        case .missing: L("The models are not on this iPhone yet. Tap Use Voxt on this iPhone on the Voice screen, or copy them into Voxt's Models folder in the Files app.")
        case .incomplete: L("The models were not copied completely. Copy them again and wait until the copy finishes.")
        case .versionMismatch: L("The models do not match this version of Voxt. Delete the old model folders, then copy this version's models.")
        case .loadFailed: L("The models could not be loaded. Try again; if it keeps failing, copy the models again.")
        case .noSpace: L("Not enough free storage to prepare the speech model. Free up space, then try again.")
        }
    }

    /// A model's row on the settings page.
    var label: String {
        switch self {
        case .manifestCorrupt: L("manifest.json damaged")
        case .missing: L("missing")
        case .incomplete: L("copy incomplete")
        case .versionMismatch: L("another version")
        case .loadFailed: L("failed to load")
        case .noSpace: L("not enough storage")
        }
    }
}

enum Clipboard {
    static func copy(_ text: String) {
        #if os(iOS)
        UIPasteboard.general.string = text
        #else
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        #endif
    }

    static var text: String? {
        #if os(iOS)
        UIPasteboard.general.string
        #else
        NSPasteboard.general.string(forType: .string)
        #endif
    }
}
