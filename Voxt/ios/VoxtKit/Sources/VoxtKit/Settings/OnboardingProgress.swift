import Foundation

/// First-open walkthrough progress for Voxt iOS (ported from Voxt Mobile 1.x),
/// persisted so returning from iOS Settings resumes the exact step.
public struct OnboardingProgress: Codable, Equatable, Sendable {
    public enum Step: Int, Codable, CaseIterable, Comparable, Sendable {
        case welcome, addKeyboard, fullAccess, connectAI, tryIt, systemAccess

        public static func < (a: Step, b: Step) -> Bool { a.rawValue < b.rawValue }

        /// Parses a step name ("welcome", "addKeyboard", "fullAccess", "connectAI", "tryIt", "systemAccess") for UI test launch overrides.
        public init?(name: String) {
            guard let step = Self.allCases.first(where: { "\($0)" == name }) else { return nil }
            self = step
        }
    }

    public static let storageKey = "voxt.onboarding.progress"

    public var step: Step
    public var isDone: Bool

    public init(step: Step = .welcome, isDone: Bool = false) {
        self.step = step
        self.isDone = isDone
    }

    /// Parses `VOXT_TEST_ONBOARDING`: a step name opens that step; `"done"` skips straight to the app.
    public init?(testLaunchSetting name: String) {
        if name == "done" {
            self.init(step: .systemAccess, isDone: true)
        } else if let step = Step(name: name) {
            self.init(step: step, isDone: false)
        } else {
            return nil
        }
    }

    /// Loads persisted progress. Users who already have history or the keyboard enabled
    /// before onboarding existed skip straight into the app.
    public static func load(
        from defaults: UserDefaults,
        alreadySetUp: Bool = false,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> OnboardingProgress {
        if let override = environment["VOXT_TEST_ONBOARDING"],
           let forced = OnboardingProgress(testLaunchSetting: override) {
            return forced
        }
        if environment["XCTestConfigurationFilePath"] != nil {
            return OnboardingProgress(step: .systemAccess, isDone: true)
        }
        if let data = defaults.data(forKey: storageKey),
           let saved = try? JSONDecoder().decode(OnboardingProgress.self, from: data) {
            return saved
        }
        return alreadySetUp ? OnboardingProgress(step: .systemAccess, isDone: true) : OnboardingProgress()
    }

    public func save(to defaults: UserDefaults) {
        if let data = try? JSONEncoder().encode(self) {
            defaults.set(data, forKey: Self.storageKey)
        }
    }

    /// Current onboarding screen to present, or `nil` when finished.
    public var screen: Step? {
        isDone ? nil : step
    }

    /// Advances to the next step, finishing once past `.systemAccess`.
    public mutating func advance() {
        guard !isDone else { return }
        if let next = Step(rawValue: step.rawValue + 1) {
            step = next
        } else {
            finish()
        }
    }

    public mutating func finish() {
        step = .systemAccess
        isDone = true
    }

    /// Re-runs the keyboard setup steps from Settings → Voxt keyboard.
    public mutating func setUpAgain() {
        step = .addKeyboard
        isDone = false
    }

    /// Jumps directly to a specific walkthrough step.
    public mutating func goTo(_ target: Step) {
        step = target
        isDone = false
    }
}

/// Pure state machine for the onboarding Try-It screen (ported from Voxt Mobile 1.x).
public struct TryItProgress: Equatable, Sendable {
    public enum Card: Equatable, Sendable {
        case switchKeyboard
        case ready
        case done
    }

    public var startHistoryCount: Int
    public private(set) var keyboardChangedAt: Date?

    public init(startHistoryCount: Int) {
        self.startHistoryCount = startHistoryCount
    }

    public mutating func keyboardChanged(at date: Date) {
        keyboardChangedAt = date
    }

    public func card(keyboardEnabled: Bool, keyboardActive: Bool, historyCount: Int) -> Card {
        if historyCount > startHistoryCount { return .done }
        if keyboardEnabled && (keyboardActive || keyboardChangedAt != nil) { return .ready }
        return .switchKeyboard
    }
}
