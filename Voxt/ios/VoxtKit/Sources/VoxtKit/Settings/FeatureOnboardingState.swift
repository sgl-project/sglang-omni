import Foundation

/// Identifies an optional Voxt capability highlighted in the skippable feature onboarding sheet.
/// Add a new case whenever a major user-facing workflow ships so both new users and existing
/// upgraders who have not yet tried it can discover it once without re-running full onboarding.
public enum FeatureSpotlightID: String, Codable, CaseIterable, Identifiable, Hashable, Sendable {
    case systemVoiceAccess
    case connectorsAutoSave
    case multiRecordingSummaries

    public var id: String { rawValue }
}

/// Persisted discovery state for skippable feature onboarding, decoupled from first-run
/// `OnboardingProgress` so existing users can see unseen capabilities once while anything
/// they have already used stays hidden automatically.
public struct FeatureOnboardingState: Codable, Equatable, Sendable {
    public static let storageKey = "voxt.featureOnboarding.state"
    public static let testLaunchEnvKey = "VOXT_TEST_FEATURE_ONBOARDING"

    public var seenIDs: Set<FeatureSpotlightID>
    public var usedIDs: Set<FeatureSpotlightID>

    public init(
        seenIDs: Set<FeatureSpotlightID> = [],
        usedIDs: Set<FeatureSpotlightID> = []
    ) {
        self.seenIDs = seenIDs
        self.usedIDs = usedIDs
    }

    /// Loads persisted state while respecting test launch overrides and silencing prompts under XCTest.
    ///
    /// `VOXT_TEST_FEATURE_ONBOARDING`:
    /// - `"all"`: treats all highlights as unseen and unused
    /// - `"none"`: marks all highlights as seen
    /// - comma-separated rawValues: leaves only listed IDs pending
    public static func load(
        from defaults: UserDefaults,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> FeatureOnboardingState {
        if let override = environment[testLaunchEnvKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
           !override.isEmpty {
            let lower = override.lowercased()
            if lower == "all" {
                return FeatureOnboardingState()
            }
            if lower == "none" {
                return FeatureOnboardingState(seenIDs: Set(FeatureSpotlightID.allCases))
            }
            let requested = Set(
                override
                    .split(separator: ",")
                    .compactMap { FeatureSpotlightID(rawValue: $0.trimmingCharacters(in: .whitespacesAndNewlines)) }
            )
            let hidden = Set(FeatureSpotlightID.allCases).subtracting(requested)
            return FeatureOnboardingState(seenIDs: hidden)
        }
        if environment["XCTestConfigurationFilePath"] != nil {
            return FeatureOnboardingState(seenIDs: Set(FeatureSpotlightID.allCases))
        }
        if let data = defaults.data(forKey: storageKey),
           let saved = try? JSONDecoder().decode(FeatureOnboardingState.self, from: data) {
            return saved
        }
        return FeatureOnboardingState()
    }

    public func save(to defaults: UserDefaults) {
        if let data = try? JSONEncoder().encode(self) {
            defaults.set(data, forKey: Self.storageKey)
        }
    }

    /// Returns highlights in canonical order that have neither been seen nor used.
    public func pendingFeatures(runtimeUsed: Set<FeatureSpotlightID> = []) -> [FeatureSpotlightID] {
        FeatureSpotlightID.allCases.filter { id in
            !seenIDs.contains(id) && !usedIDs.contains(id) && !runtimeUsed.contains(id)
        }
    }

    public mutating func markSeen(_ ids: some Sequence<FeatureSpotlightID>) {
        for id in ids {
            seenIDs.insert(id)
        }
    }

    public mutating func markUsed(_ id: FeatureSpotlightID) {
        usedIDs.insert(id)
    }
}
