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
    String(format: L(key), locale: AppLocalization.locale(for: UILanguage.current), arguments: args)
}

/// L resolved for an explicit language tag (used by pure formatting helpers & unit tests).
func L(_ key: String, language: String, _ args: CVarArg...) -> String {
    let template = AppLocalization.string(key, in: Bundle.module, language: language)
    guard !args.isEmpty else { return template }
    return String(format: template, locale: AppLocalization.locale(for: language), arguments: args)
}

/// Whether the app shows Chinese (the language names follow it).
var showsChinese: Bool {
    AppLocalization.isChinese(UILanguage.current)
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
        case .missing("sign_in"): return L("Provider sign-in expired or missing. Sign in again in Settings → Providers.")
        case .missing: return L("Choose a service in Settings → Language models.")
        case .notTranslated: return L("The language model did not translate the text.")
        case .truncated: return L("The answer stopped at the language model's length limit.")
        case .emptyAnswer: return L("The language model returned an empty answer.")
        case .noSource: return L("Type or paste the text first.")
        case .other(let detail): return detail
        }
    }
}

public enum VoxtErrorDisplay {
    public static func message(for error: Error) -> String {
        if let coreError = error as? CoreError,
           coreError.code == CoreError.config,
           coreError.field == "sign_in" {
            return L("Provider sign-in expired or missing. Sign in again in Settings → Providers.")
        }
        return message(for: error.localizedDescription)
    }

    public static func message(for raw: String) -> String {
        let lower = raw.lowercased()
        if lower.contains("llm.sign_in") || lower.contains("sign-in expired") {
            return L("Provider sign-in expired or missing. Sign in again in Settings → Providers.")
        }
        if lower.contains("recording interrupted") && lower.contains("retry") {
            return L("Recording interrupted — audio is saved. Tap below to continue.")
        }
        if lower.contains("recording interrupted") && lower.contains("history") {
            return L("Recording interrupted — saved in History.")
        }
        return raw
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
