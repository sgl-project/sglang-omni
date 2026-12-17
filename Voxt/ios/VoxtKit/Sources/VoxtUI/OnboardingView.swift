import SwiftUI
import VoxtDesign
import VoxtKit
#if os(iOS)
import UIKit
#endif

/// First-open walkthrough in pure monochrome + Liquid Glass:
/// 1. Welcome (concrete before/after example)
/// 2. Add the Voxt keyboard (accurate iOS 18/26/27 Settings path + live detection)
/// 3. Allow Full Access & Microphone (1-tap system mic permission + Full Access guide)
/// 4. Connect AI model (instant iCloud Keychain restore OR inline key + Test Connection)
/// 5. Try it (pure keyboard test box with full AI-polished experience)
struct OnboardingView: View {
    @ObservedObject var model: AppModel
    let step: OnboardingProgress.Step
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if step != .welcome {
                OnboardingProgressBar(filled: step.rawValue + 1, total: OnboardingProgress.Step.allCases.count)
                    .padding(.horizontal, VoxtSpacing.gutter)
                    .padding(.top, VoxtSpacing.sp3)
                    .voxtReadableColumn(maxWidth: 560)
            }
            switch step {
            case .welcome:
                WelcomeStep(model: model)
            case .addKeyboard:
                AddKeyboardStep(model: model)
            case .fullAccess:
                FullAccessStep(model: model)
            case .connectAI:
                ConnectAIStep(model: model)
            case .tryIt:
                TryItStep(model: model)
            }
        }
        .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
        .foregroundStyle(theme.colors.textPrimary.color)
        .animation(VoxtMotion.snappy, value: step)
    }
}

private struct OnboardingProgressBar: View {
    let filled: Int
    let total: Int
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        HStack(spacing: 6) {
            ForEach(0..<total, id: \.self) { index in
                Capsule()
                    .fill(index < filled ? theme.colors.ink.color : theme.colors.divider.color)
                    .frame(height: 4)
            }
        }
        .accessibilityElement()
        .accessibilityLabel(L("Step %d of %d", filled, total))
    }
}

/// Shared monochrome frame for every onboarding step: bold title, content, and bottom primary ink pill.
private struct OnboardingPage<Content: View>: View {
    let title: String
    var button: String?
    var secondaryButton: String?
    var buttonID = "onboarding.next"
    var action: () -> Void = {}
    var secondaryAction: () -> Void = {}
    @ViewBuilder var content: Content

    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp5) {
                    Text(title)
                        .font(.system(size: 30, weight: .bold))
                        .tracking(-0.5)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityAddTraits(.isHeader)
                        .accessibilityIdentifier("onboarding.title")

                    content
                }
                .padding(.horizontal, VoxtSpacing.gutter)
                .padding(.top, VoxtSpacing.sp5)
                .padding(.bottom, VoxtSpacing.sp6)
                .voxtReadableColumn(maxWidth: 560)
            }

            VStack(spacing: VoxtSpacing.sp2) {
                if let button {
                    Button(button, action: action)
                        .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                        .accessibilityIdentifier(buttonID)
                }
                if let secondaryButton {
                    Button(secondaryButton, action: secondaryAction)
                        .buttonStyle(.voxt(.ghost, size: .compact))
                        .accessibilityIdentifier("onboarding.skip")
                }
            }
            .padding(.horizontal, VoxtSpacing.gutter)
            .padding(.bottom, VoxtSpacing.sp4)
            .voxtReadableColumn(maxWidth: 560)
        }
    }
}

// MARK: - Step 1: Welcome (concrete before/after example, zero marketing fluff)

private struct WelcomeStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        OnboardingPage(
            title: L("Voxt"),
            button: L("Get started"),
            secondaryButton: L("Skip for now"),
            action: { model.advanceOnboarding() },
            secondaryAction: { model.finishOnboarding() }
        ) {
            VoxtCard(surface: .elevated, padding: VoxtSpacing.sp5) {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                    Text(L("You say"))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)

                    Text(L("“hi karen um the heater in 4B stopped working on tuesday, uh, can you send someone this week? thanks”"))
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)

                    HStack(spacing: VoxtSpacing.sp3) {
                        Image(systemName: "mic.fill")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.colors.onInk.color)
                            .frame(width: 42, height: 26)
                            .background(theme.colors.ink.color, in: Capsule())
                        Rectangle()
                            .fill(theme.colors.divider.color)
                            .frame(height: 1)
                    }
                    .padding(.vertical, 2)
                    .accessibilityHidden(true)

                    Text(L("Voxt writes"))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)

                    VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                        Text(L("Hi Karen,"))
                        Text(L("The heater in Unit 4B stopped working on Tuesday. Could you send someone this week?"))
                        Text(L("Thanks"))
                    }
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

// MARK: - Step 2: Add the Voxt keyboard (accurate iOS 18/26/27 Settings path + live detection)

private struct AddKeyboardStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var tapStage = 0

    var body: some View {
        OnboardingPage(
            title: L("Add the Voxt keyboard"),
            button: model.isKeyboardAddedInSystem ? L("Continue") : L("Open Settings"),
            secondaryButton: model.isKeyboardAddedInSystem ? L("Skip for now") : L("I've added it"),
            action: {
                if model.isKeyboardAddedInSystem {
                    model.advanceOnboarding()
                } else {
                    openSystemSettings()
                }
            },
            secondaryAction: {
                if model.isKeyboardAddedInSystem {
                    model.finishOnboarding()
                } else {
                    model.advanceOnboarding()
                }
            }
        ) {
            if model.isKeyboardAddedInSystem {
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    HStack(spacing: VoxtSpacing.sp3) {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundStyle(theme.colors.ink.color)
                        Text(L("Voxt keyboard added"))
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Spacer()
                    }
                }
            }

            Text(L("Tap Open Settings. If you see Keyboards under Voxt, turn on Voxt and Allow Full Access."))
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textSecondary.color)
                .fixedSize(horizontal: false, vertical: true)

            VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    Text(L("Only seeing Language in Voxt's Settings page?"))
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                    Text(L("Tap Back (‹), then open General → Keyboard → Keyboards → Add New Keyboard → Voxt. Tap Voxt again to turn on Allow Full Access."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            HStack(alignment: .top, spacing: VoxtSpacing.sp2) {
                MiniSettingsPage(back: L("General"), title: L("Keyboards")) {
                    MiniSettingsRow(title: L("Add New Keyboard…"), chevron: true, highlighted: tapStage == 0)
                    MiniSettingsRow(title: "Voxt", chevron: true, highlighted: tapStage == 1)
                }
                MiniSettingsPage(back: L("Keyboards"), title: "Voxt") {
                    MiniSettingsRow(title: L("Full Access"), toggle: tapStage >= 2, highlighted: tapStage == 2)
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(L("Tap Back (‹), then open General → Keyboard → Keyboards → Add New Keyboard → Voxt. Tap Voxt again to turn on Allow Full Access."))
        }
        .onAppear {
            model.refreshKeyboardInstallation()
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                model.refreshKeyboardInstallation()
            }
        }
        .task {
            guard !reduceMotion else { tapStage = 2; return }
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1.4))
                withAnimation(.easeInOut(duration: 0.28)) {
                    tapStage = (tapStage + 1) % 3
                }
            }
        }
    }

    private func openSystemSettings() {
        #if os(iOS)
        if let url = URL(string: UIApplication.openSettingsURLString) {
            UIApplication.shared.open(url)
        }
        #endif
    }
}

// MARK: - Step 3: Allow Full Access & Microphone

private struct FullAccessStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme
    @Environment(\.scenePhase) private var scenePhase
    @State private var explained = false
    @State private var requestingMic = false

    var body: some View {
        OnboardingPage(
            title: L("Allow Microphone & Full Access"),
            button: L("Continue"),
            secondaryButton: L("Open Settings"),
            action: { model.advanceOnboarding() },
            secondaryAction: openSettings
        ) {
            Text(L("Voxt needs Microphone access to hear you, and keyboard Full Access so the keyboard can talk to Voxt on this iPhone."))
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textSecondary.color)
                .fixedSize(horizontal: false, vertical: true)

            VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                HStack(spacing: VoxtSpacing.sp3) {
                    Image(systemName: model.microphonePermissionGranted ? "checkmark.circle.fill" : "mic.fill")
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundStyle(theme.colors.ink.color)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(L("Microphone"))
                            .font(.system(size: 14.5, weight: .semibold))
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(model.microphonePermissionGranted ? L("Allowed") : L("Tap to allow so iOS registers microphone access"))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 6)
                    if !model.microphonePermissionGranted {
                        Button {
                            guard !requestingMic else { return }
                            requestingMic = true
                            Task {
                                _ = await model.requestMicrophoneAccess()
                                requestingMic = false
                            }
                        } label: {
                            Text(L("Allow"))
                        }
                        .buttonStyle(.voxt(.primary, size: .compact))
                        .disabled(requestingMic)
                        .accessibilityIdentifier("onboarding.allowMic")
                    }
                }
            }

            if explained {
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    Text(L("iOS asks this of every keyboard that works with its own app. Voxt uses it only to pass audio to this app and return the finished text."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                }
            } else {
                Button(L("What's Full Access?")) {
                    withAnimation(VoxtMotion.snappy) { explained = true }
                }
                .voxtText(.footnote)
                .foregroundStyle(theme.colors.textPrimary.color)
            }

            ZStack {
                MiniSettingsPage(back: L("Keyboards"), title: "Voxt") {
                    MiniSettingsRow(title: L("Full Access"), toggle: true, highlighted: true)
                    Color.clear.frame(height: 120)
                }
                .overlay(Color.black.opacity(0.22).clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous)))

                VStack(spacing: 10) {
                    Text(L("Allow Full Access for “Voxt” Keyboards?"))
                        .font(.system(size: 14, weight: .semibold))
                        .multilineTextAlignment(.center)
                    Text(L("iOS shows this warning for every keyboard with Full Access."))
                        .font(.system(size: 11.5))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .multilineTextAlignment(.center)
                    HStack(spacing: 8) {
                        Text(L("Don't Allow"))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(theme.colors.control.color, in: Capsule())
                        Text(L("Allow"))
                            .foregroundStyle(theme.colors.onInk.color)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(theme.colors.ink.color, in: Capsule())
                    }
                    .font(.system(size: 13, weight: .semibold))
                }
                .padding(14)
                .frame(maxWidth: 256)
                .voxtGlass(.regular, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                .offset(y: 44)
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(L("Allow Microphone & Full Access"))
        }
        .onAppear {
            model.refreshMicrophoneStatus()
            model.refreshKeyboardInstallation()
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                model.refreshMicrophoneStatus()
                model.refreshKeyboardInstallation()
            }
        }
    }

    private func openSettings() {
        #if os(iOS)
        if let url = URL(string: UIApplication.openSettingsURLString) {
            UIApplication.shared.open(url)
        }
        #endif
    }
}

// MARK: - Step 4: Connect AI model (so Try It delivers the full AI-polished experience)

private struct ConnectAIStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme
    @State private var apiKey = ""
    @State private var revealKey = false
    @State private var reuseOpenAIForSpeech = true
    @State private var showEditorWhenReady = false
    @State private var testing = false
    @State private var testSucceeded = false
    @State private var testMessage: String?
    @State private var testTask: Task<Void, Never>?

    private var selectedPreset: Preset? {
        model.presets.first { $0.id == model.settings.languageModel.preset }
    }

    private var activeAccount: String {
        KeyAccount.languageModel(model.settings.languageModel.preset)
    }

    private var isOpenAI: Bool {
        model.settings.languageModel.preset == "openai"
    }

    var body: some View {
        let ready = model.llmReady
        OnboardingPage(
            title: L("Connect your AI model"),
            button: L("Continue"),
            secondaryButton: ready ? nil : L("Set up later"),
            action: {
                persistCurrentKeyIfNeeded()
                model.advanceOnboarding()
            },
            secondaryAction: {
                model.advanceOnboarding()
            }
        ) {
            Text(L("Voxt uses your language model to remove fillers, fix punctuation, and polish speech. Keys sync end-to-end encrypted via iCloud Keychain."))
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textSecondary.color)
                .fixedSize(horizontal: false, vertical: true)

            if ready && !showEditorWhenReady {
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                        HStack(spacing: VoxtSpacing.sp3) {
                            Image(systemName: "checkmark.circle.fill")
                                .font(.system(size: 20, weight: .semibold))
                                .foregroundStyle(theme.colors.ink.color)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(model.restoredFromICloud ? L("Restored from iCloud") : L("AI model ready"))
                                    .font(.system(size: 15, weight: .semibold))
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Text(model.llmDisplayName)
                                    .voxtText(.footnote)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                            Spacer()
                            Button(L("Change")) {
                                withAnimation(VoxtMotion.snappy) {
                                    showEditorWhenReady = true
                                }
                            }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                        }
                    }
                }
            } else {
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                        HStack {
                            Text(L("Service"))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                            Spacer()
                            Menu {
                                ForEach(model.presets) { preset in
                                    Button {
                                        model.settings.languageModel.preset = preset.id
                                        model.settings.languageModel.baseURL = ""
                                        model.settings.languageModel.model = ""
                                    } label: {
                                        if preset.id == model.settings.languageModel.preset {
                                            Label(preset.name, systemImage: "checkmark")
                                        } else {
                                            Text(preset.name)
                                        }
                                    }
                                }
                            } label: {
                                VoxtActionChip(model.llmDisplayName, trailingSymbol: "chevron.down", style: .outlined)
                            }
                        }

                        if selectedPreset?.keyOptional != true {
                            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                Text(L("API key"))
                                    .voxtText(.footnote)
                                    .foregroundStyle(theme.colors.textSecondary.color)

                                HStack(spacing: VoxtSpacing.sp2) {
                                    Group {
                                        if revealKey {
                                            TextField(L("Paste API key"), text: $apiKey)
                                        } else {
                                            SecureField(L("Paste API key"), text: $apiKey)
                                        }
                                    }
                                    #if os(iOS)
                                    .textInputAutocapitalization(.never)
                                    #endif
                                    .autocorrectionDisabled()
                                    .font(.system(size: 14, design: .monospaced))
                                    .accessibilityIdentifier("onboarding.apiKey")

                                    Button {
                                        revealKey.toggle()
                                    } label: {
                                        Image(systemName: revealKey ? "eye.slash" : "eye")
                                            .font(.system(size: 14, weight: .medium))
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(.horizontal, 12)
                                .padding(.vertical, 10)
                                .background(theme.colors.groupedCanvas.color, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
                                )
                            }
                        }

                        if isOpenAI {
                            Toggle(isOn: $reuseOpenAIForSpeech) {
                                Text(L("Also use this OpenAI key for speech recognition"))
                                    .voxtText(.footnote)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                            }
                        }

                        Button {
                            persistCurrentKeyIfNeeded()
                            testTask?.cancel()
                            testTask = Task { await runTest() }
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                if testing {
                                    ProgressView().controlSize(.small)
                                }
                                Text(testing ? L("Testing…") : L("Test connection"))
                            }
                        }
                        .buttonStyle(.voxt(.secondary, size: .regular, fullWidth: true))
                        .disabled(testing || (selectedPreset?.keyOptional != true && apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
                        .accessibilityIdentifier("onboarding.testAI")

                        if let testMessage {
                            VoxtNotice(tone: testSucceeded ? .neutral : .error, message: testMessage)
                        }
                    }
                }

                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    HStack(spacing: VoxtSpacing.sp3) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(L("Already use Voxt on Mac?"))
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Text(L("Import a .voxtlibrary file exported from Mac Settings → Storage."))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 0)
                        Button(L("Import")) {
                            model.choosingLibrary = true
                        }
                        .buttonStyle(.voxt(.secondary, size: .compact))
                        .accessibilityIdentifier("onboarding.importLibrary")
                    }
                }
            }
        }
        .task {
            if model.presets.isEmpty {
                await model.loadCatalogues()
            }
            loadKeyForCurrentPreset()
        }
        .onChange(of: model.settings.languageModel.preset) { _, _ in
            testTask?.cancel()
            testing = false
            testMessage = nil
            testSucceeded = false
            loadKeyForCurrentPreset()
        }
        .onChange(of: apiKey) { _, _ in
            persistCurrentKeyIfNeeded()
        }
        .onChange(of: reuseOpenAIForSpeech) { _, _ in
            persistCurrentKeyIfNeeded()
        }
        .onDisappear {
            testTask?.cancel()
            testTask = nil
        }
    }

    private func loadKeyForCurrentPreset() {
        apiKey = model.keys.key(activeAccount) ?? ""
    }

    private func persistCurrentKeyIfNeeded() {
        let trimmed = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        _ = model.saveKey(trimmed, for: activeAccount)
        if isOpenAI && reuseOpenAIForSpeech {
            _ = model.saveKey(trimmed, for: KeyAccount.speech("openai"))
            model.settings.speech.engine = .remote
            model.settings.speech.preset = "openai"
        }
        model.saveNow()
    }

    private func runTest() async {
        testing = true
        defer {
            if !Task.isCancelled { testing = false }
        }
        do {
            let result = try await model.core.testProvider(model.settings.languageModel.provider(keys: model.keys))
            guard !Task.isCancelled else { return }
            testSucceeded = true
            testMessage = L("Connected in %d ms.", result.latencyMillis)
        } catch {
            guard !Task.isCancelled else { return }
            testSucceeded = false
            testMessage = L("Not connected: %@", error.localizedDescription)
        }
    }
}

// MARK: - Step 5: Try it (pure keyboard test field, ZERO competing in-app mic)

private struct TryItStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme
    @Environment(\.scenePhase) private var scenePhase
    @State private var text = ""
    @State private var progress = TryItProgress(startHistoryCount: 0)
    @FocusState private var focused: Bool

    var body: some View {
        let card = progress.card(
            keyboardEnabled: model.isKeyboardAddedInSystem,
            keyboardActive: model.keyboardActive,
            historyCount: model.historyTotalCount
        )
        OnboardingPage(
            title: L("Try it"),
            button: card == .done ? L("Done") : nil,
            secondaryButton: card == .done ? nil : L("Skip for now"),
            action: { model.finishOnboarding() },
            secondaryAction: { model.finishOnboarding() }
        ) {
            if !model.llmReady {
                Button {
                    model.goToOnboardingStep(.connectAI)
                } label: {
                    VoxtNotice(
                        tone: .warning,
                        message: L("No AI model connected yet. Tap here to connect one for full AI polish.")
                    )
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("onboarding.tryItConnectAI")
            }

            VoxtTextArea(
                text: $text,
                placeholder: L("Say anything"),
                isFocused: focused,
                minHeight: 112
            )
            .focused($focused)
            .accessibilityIdentifier("onboarding.tryItField")

            switch card {
            case .switchKeyboard:
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                        Image(systemName: "globe")
                            .font(.system(size: 18, weight: .medium))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .accessibilityHidden(true)
                        Text(L("Hold the globe key and choose Voxt."))
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }

            case .ready:
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    Text(L("Tap the microphone on the Voxt keyboard and say anything."))
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

            case .done:
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    Text(L("That's it. Use it in any app."))
                        .voxtText(.cardTitle)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            if model.shouldShowInKeyboardMicPrompt {
                InKeyboardMicPromptCard(model: model)
            }
        }
        .onAppear {
            progress = TryItProgress(startHistoryCount: model.historyTotalCount)
            model.refreshKeyboardInstallation()
            if model.isKeyboardAddedInSystem && model.microphonePermissionGranted && !model.keyboardActive {
                Task { await model.activateKeyboardNow() }
            }
            focused = true
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                model.refreshKeyboardInstallation()
            }
        }
        #if os(iOS)
        .onReceive(NotificationCenter.default.publisher(for: UITextInputMode.currentInputModeDidChangeNotification)) { _ in
            progress.keyboardChanged(at: Date())
            model.refreshKeyboardInstallation()
        }
        .onReceive(NotificationCenter.default.publisher(for: UIResponder.keyboardWillShowNotification)) { _ in
            progress.keyboardChanged(at: Date())
        }
        #endif
    }
}

// MARK: - Monochrome Miniature iOS Settings Illustrations

private struct MiniSettingsPage<Rows: View>: View {
    let back: String
    let title: String
    @ViewBuilder var rows: Rows
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 4) {
                Text("‹ \(back)")
                    .foregroundStyle(theme.colors.textSecondary.color)
                Text(title)
                    .fontWeight(.semibold)
                    .foregroundStyle(theme.colors.textPrimary.color)
            }
            .font(.system(size: 12))
            .lineLimit(1)

            VStack(spacing: 0) { rows }
                .background(theme.colors.elevatedCard.color, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(theme.colors.groupedCanvas.color, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
    }
}

private struct MiniSettingsRow: View {
    let title: String
    var chevron = false
    var toggle: Bool?
    var highlighted = false
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        HStack(spacing: 6) {
            Text(title)
                .font(.system(size: 12, weight: highlighted ? .semibold : .regular))
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(2)
                .minimumScaleFactor(0.75)
            Spacer(minLength: 4)
            if let toggle {
                Capsule()
                    .fill(toggle ? theme.colors.ink.color : theme.colors.control.color)
                    .frame(width: 32, height: 19)
                    .overlay(alignment: toggle ? .trailing : .leading) {
                        Circle()
                            .fill(toggle ? theme.colors.onInk.color : theme.colors.elevatedCard.color)
                            .padding(2)
                    }
            }
            if chevron {
                Image(systemName: "chevron.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(theme.colors.textMuted.color)
            }
        }
        .padding(.horizontal, 9)
        .frame(minHeight: 34)
        .background(highlighted ? theme.colors.ink.color.opacity(theme.isDark ? 0.14 : 0.07) : Color.clear)
    }
}
