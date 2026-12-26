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
        case .microphoneInUse: return L("Another app is using the microphone, such as a call. Try again when it ends.")
        case .microphoneUnavailable: return L("The microphone could not start for now. Tap to try again.")
        case .microphoneNeedsApp: return L("The microphone can only restart with Voxt open. Tap to open Voxt.")
        case .speechNotAuthorized: return L("Speech recognition is not allowed. Allow it in Settings → Privacy → Speech Recognition.")
        case .noSpeech: return L("No speech was heard.")
        case .notOffline(let locale): return L("This iPhone cannot recognise %@ offline. Turn off \"Only on this iPhone\" or choose a remote speech model.", locale)
        case .speech(let detail): return L("Speech recognition failed: %@", detail)
        case .languageModel(let detail): return L("The language model failed: %@", detail)
        case .config(let detail):
            let lower = detail.lowercased()
            if lower.contains("llm.") {
                return VoxtErrorDisplay.message(for: detail)
            }
            if lower.hasPrefix("asr ") {
                let mapped = VoxtErrorDisplay.message(for: detail)
                return mapped == detail ? L("Check Settings → Speech models: %@", detail) : mapped
            }
            return L("Check Settings → Language models: %@", detail)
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
        case .localModels(let p): return p.message
        case .noStorage(let model, let bytes): return PackageProblem.message(model, lacks: bytes)
        case .cleanupSkipped(let s): return s.message
        }
    }
}

extension SessionProblem {
    /// H4: its message already says what was kept.
    var isCleanupSkip: Bool { if case .cleanupSkipped = self { true } else { false } }
    /// The notice under a result that is not the language model's.
    var keptMessage: String { isCleanupSkip ? message : L("Kept as recognised: %@", message) }
}

extension HistoryEntry {
    /// H4: the reason in place of the core's raw warning ("piece 1 of 1 …"); nil when the result is the full one.
    var keptMessage: String? { cleanupSkip?.message ?? (warning.isEmpty ? nil : VoxtErrorDisplay.message(for: warning)) }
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

    static func message(_ why: String) -> String { shortage(why).map { message($0.model, lacks: $0.bytes) } ?? PackageProblem(why).message }
    static func message(_ model: String, lacks bytes: Int64) -> String {
        L("Not enough free storage to prepare %@. Free up %@ more, then try again.", model, LocalSetup.bytes(bytes))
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

public enum VoxtErrorDisplay {
    public static func message(for error: Error) -> String {
        if let coreError = error as? CoreError {
            switch coreError.code {
            case CoreError.config:
                switch coreError.field {
                case "sign_in":
                    return L("Provider sign-in expired or missing. Sign in again in Settings → Providers.")
                case "key":
                    return L("Add the API key in Settings → Language models.")
                case "model":
                    return L("Choose a model in Settings → Language models.")
                case "address":
                    return L("Enter the API address in Settings → Language models.")
                case "preset":
                    return L("Choose a service in Settings → Language models.")
                default:
                    let detail = coreError.message.trimmingCharacters(in: .whitespacesAndNewlines)
                    let lower = detail.lowercased()
                    if lower.contains("llm.") {
                        return message(for: detail)
                    }
                    if lower.hasPrefix("asr ") {
                        let mapped = message(for: detail)
                        return mapped == detail ? L("Check Settings → Speech models: %@", detail) : mapped
                    }
                    return detail.isEmpty ? L("Check Settings → Language models.") : L("Check Settings → Language models: %@", detail)
                }
            case CoreError.empty:
                return L("The language model returned an empty answer.")
            case CoreError.untranslated:
                return L("The language model did not translate the text.")
            case CoreError.truncated:
                return L("The answer stopped at the language model's length limit.")
            case CoreError.noText:
                return L("Type or paste the text first.")
            case CoreError.cancelled:
                return L("Cancelled")
            default:
                return message(for: coreError.message)
            }
        }
        if let llmError = error as? UniversalLLMError {
            switch llmError {
            case .badEndpoint:
                return L("Enter the API address in Settings → Language models.")
            case .unsupportedWireAPI(let api):
                return L("Unsupported language model API: %@", api)
            case .unsupportedAuthKind(let kind):
                return L("Unsupported language model auth: %@", kind)
            case .missingCredential:
                return L("Add the API key in Settings → Language models.")
            case .invalidOAuthSession, .oauthRefreshFailed:
                return L("Provider sign-in expired or missing. Sign in again in Settings → Providers.")
            case .httpStatus(let status, let detail):
                let trimmed = detail.trimmingCharacters(in: .whitespacesAndNewlines)
                return trimmed.isEmpty
                    ? L("Language model request failed (HTTP %d).", status)
                    : L("Language model request failed (HTTP %d): %@", status, trimmed)
            case .emptyStream:
                return L("The language model returned an empty answer.")
            }
        }
        if let speechError = error as? SpeechError {
            switch speechError {
            case .noSpeech:
                return L("No speech was heard.")
            case .notAuthorized:
                return L("Speech recognition is not allowed. Allow it in Settings → Privacy → Speech Recognition.")
            case .notOffline(let locale):
                return L("This iPhone cannot recognise %@ offline. Turn off \"Only on this iPhone\" or choose a remote speech model.", locale)
            case .unavailable(let detail):
                return message(for: detail)
            }
        }
        return message(for: error.localizedDescription)
    }

    public static func message(for raw: String) -> String {
        if PackageProblem.shortage(raw) != nil { return PackageProblem.message(raw) }
        let lower = raw.lowercased()
        if lower.contains("llm.sign_in")
            || lower.contains("sign-in expired")
            || lower.contains("invalid oauth session")
            || lower.contains("oauth refresh failed") {
            return L("Provider sign-in expired or missing. Sign in again in Settings → Providers.")
        }
        if lower.contains("llm.model_not_found") {
            let modelName = extractGoParam("model", from: raw)
            let cleanDetail = cleanLLMErrorDetail(extractGoParam("detail", from: raw))
            if let modelName, !modelName.isEmpty {
                if let cleanDetail, !cleanDetail.isEmpty {
                    return L("Model \"%@\" is unavailable: %@", modelName, cleanDetail)
                }
                return L("Model \"%@\" is not available for this account. Choose another model in Settings → Providers.", modelName)
            }
            return L("This model is not available for your account. Choose another model in Settings → Providers.")
        }
        if lower.contains("llm.auth") {
            if let cleanDetail = cleanLLMErrorDetail(extractGoParam("detail", from: raw)), !cleanDetail.isEmpty {
                return L("API key was rejected: %@", cleanDetail)
            }
            return L("API key was rejected. Check your key in Settings → Providers.")
        }
        if lower.contains("llm.rate_limited") {
            return L("Rate limit reached. Try again in a moment.")
        }
        if lower.contains("llm.overloaded") {
            return L("The model service is temporarily overloaded. Try again shortly.")
        }
        if lower.contains("llm.timeout") {
            return L("The model service timed out. Check your connection and try again.")
        }
        if lower.contains("llm.network") {
            return L("Could not reach the model service. Check your connection and try again.")
        }
        if lower.contains("llm.server") {
            return L("The model service returned a server error. Try again shortly.")
        }
        if lower.contains("llm.bad_request") {
            if let cleanDetail = cleanLLMErrorDetail(extractGoParam("detail", from: raw)), !cleanDetail.isEmpty {
                return cleanDetail
            }
            return L("The model service rejected this request. Check the model and settings in Settings → Providers.")
        }
        if lower.hasPrefix("asr "), let colon = lower.range(of: ": ") {
            let after = lower[colon.upperBound...]
            if after.hasPrefix("auth") {
                return L("API key was rejected. Check your key in Settings → Providers.")
            }
            if after.hasPrefix("quota") {
                return L("Rate limit reached. Try again in a moment.")
            }
            if after.hasPrefix("timeout") {
                return L("The model service timed out. Check your connection and try again.")
            }
            if after.hasPrefix("network") {
                return L("Could not reach the model service. Check your connection and try again.")
            }
            if after.hasPrefix("server") {
                return L("The model service returned a server error. Try again shortly.")
            }
            if after.hasPrefix("config") {
                if after.contains("api address is required") {
                    return L("Enter a valid speech service address in Settings → Speech models.")
                }
                if after.contains("model is required") {
                    return L("Check Settings → Speech models: %@", raw)
                }
                if after.contains("(status 404)") || after.contains("model") {
                    return L("This model is not available for your account. Choose another model in Settings → Providers.")
                }
            }
        }
        if lower.contains("recording interrupted") && lower.contains("retry") {
            return L("Recording interrupted — audio is saved. Tap below to continue.")
        }
        if lower.contains("recording interrupted") && lower.contains("history") {
            return L("Recording interrupted — saved in History.")
        }
        if lower.contains("webkit microphone capture timed out") {
            return L("In-keyboard microphone timed out. Try again or open Voxt.")
        }
        if lower.contains("in-keyboard capture is not configured") {
            return L("In-keyboard recording is not set up. Open Voxt to configure a speech model.")
        }
        if lower.contains("invalid speech service endpoint") {
            return L("Enter a valid speech service address in Settings → Speech models.")
        }
        if lower.contains("too noisy here") {
            return L("Too noisy — open Voxt for noise cancel")
        }
        if lower == "no speech was heard." || lower == "no speech was heard" {
            return L("No speech was heard.")
        }
        if lower.contains("qwen3-asr") && lower.contains("not downloaded") {
            return L("Qwen3-ASR 1.7B is not downloaded yet. Open Settings → Speech models to download it.")
        }
        if lower.contains("qwen3-asr") && (lower.contains("requires ios 27") || lower.contains("core ai")) {
            return L("Qwen3-ASR 1.7B requires iOS 27+.")
        }
        if lower.contains("exceeded ane kv capacity") {
            return L("Audio segment was too long for the on-device neural model. Try a shorter clip or a remote speech model.")
        }
        if lower.contains("download failed for") {
            return L("Model download failed. Check your network and try again.")
        }
        if lower.contains("incomplete download for") {
            return L("Model download was incomplete. Please retry.")
        }
        if lower.contains("does not include apple core ai") {
            return L("This build does not support the on-device neural model.")
        }
        if lower.contains("llm stream ended without output") {
            return L("The language model returned an empty answer.")
        }
        if lower.contains("missing llm credential") {
            return L("Add the API key in Settings → Language models.")
        }
        if lower.contains("invalid llm endpoint") {
            return L("Enter the API address in Settings → Language models.")
        }
        return raw
    }

    private static func extractGoParam(_ name: String, from raw: String) -> String? {
        let marker = "\(name)=\""
        guard let start = raw.range(of: marker) else { return nil }
        var idx = start.upperBound
        var result = ""
        var escaped = false
        while idx < raw.endIndex {
            let ch = raw[idx]
            if escaped {
                switch ch {
                case "\"": result.append("\"")
                case "\\": result.append("\\")
                case "n": result.append(" ")
                case "t": result.append(" ")
                default: result.append(ch)
                }
                escaped = false
            } else if ch == "\\" {
                escaped = true
            } else if ch == "\"" {
                break
            } else {
                result.append(ch)
            }
            idx = raw.index(after: idx)
        }
        let trimmed = result.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func cleanLLMErrorDetail(_ rawDetail: String?) -> String? {
        guard let rawDetail else { return nil }
        var text = rawDetail.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return nil }
        // Unwrap nested JSON error message when upstream returned an array/object payload.
        if text.contains("{") || text.contains("[") {
            if let data = text.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) {
                if let msg = findNestedErrorMessage(in: obj) {
                    text = msg
                }
            } else if let regex = try? NSRegularExpression(pattern: #""message"\s*:\s*"([^"]+)""#),
                      let match = regex.firstMatch(in: text, range: NSRange(text.startIndex..<text.endIndex, in: text)),
                      let r = Range(match.range(at: 1), in: text) {
                text = String(text[r])
            } else {
                return nil
            }
        }
        // Collapse whitespace and strip noisy Interactions API recommendation suffix.
        text = text.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }.joined(separator: " ")
        if let recRange = text.range(of: " We recommend you to use the Interactions API", options: .caseInsensitive) {
            text = String(text[..<recRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if text.count > 220 {
            let end = text.index(text.startIndex, offsetBy: 220)
            text = String(text[..<end]).trimmingCharacters(in: .whitespacesAndNewlines) + "…"
        }
        return text.isEmpty ? nil : text
    }

    private static func findNestedErrorMessage(in obj: Any) -> String? {
        if let dict = obj as? [String: Any] {
            if let msg = dict["message"] as? String, !msg.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return msg
            }
            if let err = dict["error"] {
                return findNestedErrorMessage(in: err)
            }
        } else if let arr = obj as? [Any], let first = arr.first {
            return findNestedErrorMessage(in: first)
        }
        return nil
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
