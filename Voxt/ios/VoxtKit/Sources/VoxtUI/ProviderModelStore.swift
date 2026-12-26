import Foundation
import Observation
import VoxtKit

/// Apple iOS 17+ native `@Observable` unidirectional store for provider accounts,
/// active speech/language readiness, picker shortcuts, scenario overrides, and
/// explicit reselection prompts.
///
/// Updates every property with Equatable diffing so SwiftUI views reading only a
/// subset of properties re-render only when those exact values change.
@MainActor
@Observable
public final class ProviderModelStore {
    public struct OwnedSlots: Equatable, Sendable {
        public var llmSlots: Set<String>
        public var speechSlots: Set<String>
        public var credentialIDs: Set<String>
    }

    public struct Snapshot: Equatable, Sendable {
        public var accounts: [ProviderAccount]
        public var speechAccounts: [ProviderAccount]
        public var languageAccounts: [ProviderAccount]
        public var validRecentSpeechRefs: [String]
        public var validRecentLanguageRefs: [String]
        public var isActiveSpeechConfigured: Bool
        public var isActiveLanguageConfigured: Bool
        public var activeSpeechDisplayName: String
        public var activeLanguageDisplayName: String
        public var speechLongOverrideLabel: String
        public var summaryLLMOverrideLabel: String
    }

    public enum Action {
        case syncSnapshot(Snapshot)
        case requestReselection(AppModel.ModelReselectionTarget?)
    }

    public private(set) var accounts: [ProviderAccount] = []
    public private(set) var speechAccounts: [ProviderAccount] = []
    public private(set) var languageAccounts: [ProviderAccount] = []
    public private(set) var validRecentSpeechRefs: [String] = []
    public private(set) var validRecentLanguageRefs: [String] = []
    public private(set) var isActiveSpeechConfigured: Bool = true
    public private(set) var isActiveLanguageConfigured: Bool = false
    public private(set) var activeSpeechDisplayName: String = ""
    public private(set) var activeLanguageDisplayName: String = ""
    public private(set) var speechLongOverrideLabel: String = ""
    public private(set) var summaryLLMOverrideLabel: String = ""
    public var pendingReselection: AppModel.ModelReselectionTarget? = nil

    public init() {}

    public func send(_ action: Action) {
        switch action {
        case .syncSnapshot(let next):
            if accounts != next.accounts { accounts = next.accounts }
            if speechAccounts != next.speechAccounts { speechAccounts = next.speechAccounts }
            if languageAccounts != next.languageAccounts { languageAccounts = next.languageAccounts }
            if validRecentSpeechRefs != next.validRecentSpeechRefs { validRecentSpeechRefs = next.validRecentSpeechRefs }
            if validRecentLanguageRefs != next.validRecentLanguageRefs { validRecentLanguageRefs = next.validRecentLanguageRefs }
            if isActiveSpeechConfigured != next.isActiveSpeechConfigured { isActiveSpeechConfigured = next.isActiveSpeechConfigured }
            if isActiveLanguageConfigured != next.isActiveLanguageConfigured { isActiveLanguageConfigured = next.isActiveLanguageConfigured }
            if activeSpeechDisplayName != next.activeSpeechDisplayName { activeSpeechDisplayName = next.activeSpeechDisplayName }
            if activeLanguageDisplayName != next.activeLanguageDisplayName { activeLanguageDisplayName = next.activeLanguageDisplayName }
            if speechLongOverrideLabel != next.speechLongOverrideLabel { speechLongOverrideLabel = next.speechLongOverrideLabel }
            if summaryLLMOverrideLabel != next.summaryLLMOverrideLabel { summaryLLMOverrideLabel = next.summaryLLMOverrideLabel }
        case .requestReselection(let target):
            if pendingReselection != target {
                pendingReselection = target
            }
        }
    }

    /// Collects every LLM slot, Speech slot, and Keychain credential ID owned by a parent
    /// provider account regardless of its current `supportsSpeech`/`supportsLanguage` toggles.
    /// Guarantees deleting a parent provider never leaves zombie Keychain keys behind.
    public static func allOwnedSlots(for account: ProviderAccount) -> OwnedSlots {
        var llmSlots = Set<String>()
        var speechSlots = Set<String>()
        var credentialIDs = Set<String>()

        if account.providerID == "custom" {
            llmSlots.insert(account.id)
            speechSlots.insert(account.id)
        } else {
            let entry = AIProviderCatalog.entry(id: account.providerID)
            if let mapped = account.llmSlotID(canonicalLLMPreset: entry?.llmPresetID) {
                llmSlots.insert(mapped)
            }
            if let mapped = account.speechSlotID(canonicalSpeechPreset: entry?.speechPresetID) {
                speechSlots.insert(mapped)
            }
            if let baseLLM = entry?.llmPresetID {
                if account.id == account.providerID {
                    llmSlots.insert(baseLLM)
                } else if let n = SavedProviderProfile.slotNumber(for: account.id) {
                    llmSlots.insert("\(baseLLM)-\(n)")
                }
            }
            if let baseSpeech = entry?.speechPresetID {
                if account.id == account.providerID {
                    speechSlots.insert(baseSpeech)
                } else if let n = SavedProviderProfile.slotNumber(for: account.id) {
                    speechSlots.insert("\(baseSpeech)-\(n)")
                }
            }
        }

        for slot in llmSlots {
            credentialIDs.insert(KeyAccount.languageModel(slot))
        }
        for slot in speechSlots {
            credentialIDs.insert(KeyAccount.speech(slot))
        }
        if let credID = account.credentialRef?.credID.trimmingCharacters(in: .whitespacesAndNewlines),
           !credID.isEmpty {
            credentialIDs.insert(credID)
        }
        return OwnedSlots(llmSlots: llmSlots, speechSlots: speechSlots, credentialIDs: credentialIDs)
    }
}
