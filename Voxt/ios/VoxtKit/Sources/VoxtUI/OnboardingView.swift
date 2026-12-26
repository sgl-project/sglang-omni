import SwiftUI
import VoxtBridge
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
            case .systemAccess:
                SystemAccessStep(model: model)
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

            ZStack(alignment: .bottom) {
                MiniSettingsPage(back: L("Keyboards"), title: "Voxt") {
                    MiniSettingsRow(title: L("Full Access"), toggle: true, highlighted: true)
                    Color.clear.frame(height: 158)
                }
                .overlay(Color.black.opacity(0.28).clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous)))

                VStack(spacing: 10) {
                    Text(L("Allow Full Access for “Voxt” Keyboards?"))
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .multilineTextAlignment(.center)
                    Text(L("iOS shows this warning for every keyboard with Full Access."))
                        .font(.system(size: 11.5))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .multilineTextAlignment(.center)
                    HStack(spacing: 8) {
                        Text(L("Don't Allow"))
                            .foregroundStyle(theme.colors.textPrimary.color)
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
                .background(
                    RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .fill(theme.colors.elevatedCard.color)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                )
                .shadow(color: Color.black.opacity(theme.isDark ? 0.45 : 0.16), radius: 16, x: 0, y: 6)
                .padding(.bottom, 12)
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
    @State private var showAPIKeyEditor = false
    @State private var oauthBusy = false
    @State private var oauthActiveProvider: String?
    @State private var oauthLastProvider = "openrouter"
    @State private var oauthError: String?
    @State private var showManualPaste = false
    @State private var manualCallback = ""
    @State private var testing = false
    @State private var testSucceeded = false
    @State private var testMessage: String?
    @State private var testTask: Task<Void, Never>?
    @State private var discoveredModels: [String] = []
    @State private var discoveringModels = false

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
                // Card 1: One-tap OAuth sign-in (OpenRouter PKCE & OpenAI Sign in with ChatGPT)
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                        oauthRowButton(
                            providerID: "openrouter",
                            glyph: "OR",
                            title: L("Sign in with OpenRouter"),
                            subtitle: L("Claude, GPT, Gemini, and more"),
                            identifier: "onboarding.signInOpenRouter"
                        ) {
                            startOAuthSignIn(provider: "openrouter")
                        }

                        if AppReleasePolicy.allowsUnofficialCodexSignIn {
                            oauthRowButton(
                                providerID: "codex",
                                glyph: "OA",
                                title: L("Sign in with ChatGPT"),
                                subtitle: L("Use your OpenAI account"),
                                identifier: "onboarding.signInOpenAI"
                            ) {
                                startOAuthSignIn(provider: "codex")
                            }
                        }

                        Button {
                            withAnimation(VoxtMotion.snappy) {
                                showManualPaste.toggle()
                            }
                        } label: {
                            Text(L("Having trouble? Paste sign-in link"))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                        .buttonStyle(.plain)

                        if showManualPaste {
                            TextField(L("Paste callback URL or code"), text: $manualCallback)
                                #if os(iOS)
                                .textInputAutocapitalization(.never)
                                #endif
                                .autocorrectionDisabled()
                                .font(.system(size: 13, design: .monospaced))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 9)
                                .background(theme.colors.groupedCanvas.color, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
                                )
                            Button(L("Complete sign-in")) {
                                completeManualOAuth()
                            }
                            .buttonStyle(.voxt(.secondary, size: .compact))
                            .disabled(oauthBusy || manualCallback.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }

                        if let oauthError {
                            VoxtNotice(tone: .error, message: oauthError)
                        }
                    }
                }

                // Card 2: Collapsible manual API key entry
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    VStack(alignment: .leading, spacing: showAPIKeyEditor ? VoxtSpacing.sp3 : 0) {
                        Button {
                            withAnimation(VoxtMotion.snappy) {
                                showAPIKeyEditor.toggle()
                            }
                        } label: {
                            HStack(spacing: VoxtSpacing.sp3) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(L("Use an API key"))
                                        .font(.system(size: 14, weight: .semibold))
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Text(L("OpenAI, Anthropic, custom gateway"))
                                        .voxtText(.footnote)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Spacer(minLength: 0)
                                Image(systemName: showAPIKeyEditor ? "chevron.down" : "chevron.right")
                                    .font(.system(size: 12, weight: .semibold))
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("onboarding.useAPIKey")

                        if showAPIKeyEditor {
                            Divider()
                                .overlay(theme.colors.divider.color)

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
                                    let label = model.settings.languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                        ? L("Select provider")
                                        : model.llmDisplayName
                                    VoxtActionChip(label, trailingSymbol: "chevron.down", style: .outlined)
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

                            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                HStack {
                                    Text(L("Model"))
                                        .voxtText(.footnote)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                    Spacer()
                                    if discoveringModels {
                                        ProgressView().controlSize(.mini)
                                    }
                                }
                                HStack(spacing: VoxtSpacing.sp2) {
                                    TextField(
                                        selectedPreset == nil ? L("Select a provider first") : L("Model ID"),
                                        text: Binding(
                                            get: { model.settings.languageModel.model },
                                            set: { model.settings.languageModel.model = $0 }
                                        )
                                    )
                                    .disabled(selectedPreset == nil)
                                    #if os(iOS)
                                    .textInputAutocapitalization(.never)
                                    #endif
                                    .autocorrectionDisabled()
                                    .font(.system(size: 14, design: .monospaced))
                                    .accessibilityIdentifier("onboarding.model")

                                    Menu {
                                        let choices = onboardingModelChoices
                                        if !choices.isEmpty {
                                            ForEach(choices, id: \.self) { candidate in
                                                Button {
                                                    model.settings.languageModel.model = candidate
                                                    model.saveNow()
                                                } label: {
                                                    if candidate == activeModelDisplayValue {
                                                        Label(candidate, systemImage: "checkmark")
                                                    } else {
                                                        Text(verbatim: candidate)
                                                    }
                                                }
                                            }
                                            Divider()
                                        }
                                        Button {
                                            refreshOnboardingModels()
                                        } label: {
                                            Label(L("Refresh models"), systemImage: "arrow.clockwise")
                                        }
                                        .disabled(discoveringModels || (selectedPreset?.keyOptional != true && apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
                                    } label: {
                                        Image(systemName: "chevron.up.chevron.down")
                                            .font(.system(size: 13, weight: .medium))
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                    .accessibilityIdentifier("onboarding.modelMenu")
                                }
                                .padding(.horizontal, 12)
                                .padding(.vertical, 10)
                                .background(theme.colors.groupedCanvas.color, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
                                )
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
                            .disabled(testing || selectedPreset == nil || (selectedPreset?.keyOptional != true && apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
                            .accessibilityIdentifier("onboarding.testAI")

                            if let testMessage {
                                VoxtNotice(tone: testSucceeded ? .success : .error, message: testMessage)
                            }
                        }
                    }
                }

                // Card 3: Existing Mac library import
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
            discoveredModels = model.cachedLiveModels(
                forPreset: model.settings.languageModel.preset,
                baseURL: model.settings.languageModel.baseURL.isEmpty ? nil : model.settings.languageModel.baseURL
            )
            loadKeyForCurrentPreset()
        }
        .onAppear {
            if !model.llmReady {
                showEditorWhenReady = true
            }
            loadKeyForCurrentPreset()
            discoveredModels = model.cachedLiveModels(
                forPreset: model.settings.languageModel.preset,
                baseURL: model.settings.languageModel.baseURL.isEmpty ? nil : model.settings.languageModel.baseURL
            )
            if !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                showAPIKeyEditor = true
            }
        }
        .onChange(of: reuseOpenAIForSpeech) { _, enabled in
            if !enabled,
               isOpenAI,
               model.settings.speech.engine == .remote,
               model.settings.speech.preset == "openai" {
                model.settings.speech.engine = .onDevice
                model.saveNow()
            } else {
                persistCurrentKeyIfNeeded()
            }
        }
        .onDisappear {
            testTask?.cancel()
            testTask = nil
        }
    }

    @ViewBuilder
    private func oauthRowButton(
        providerID: String,
        glyph: String,
        title: String,
        subtitle: String,
        identifier: String,
        action: @escaping () -> Void
    ) -> some View {
        let isBusyHere = oauthBusy && oauthActiveProvider == providerID
        Button(action: action) {
            HStack(spacing: VoxtSpacing.sp3) {
                AppFaviconView(url: nil, glyph: glyph, bundledID: providerID, size: 34, cornerRadius: 9)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                    Text(subtitle)
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
                Spacer(minLength: 0)
                if isBusyHere {
                    ProgressView().controlSize(.small)
                } else {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.colors.textMuted.color)
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(theme.colors.control.color, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(oauthBusy)
        .accessibilityIdentifier(identifier)
    }

    private func startOAuthSignIn(provider: String) {
        oauthBusy = true
        oauthActiveProvider = provider
        oauthLastProvider = provider
        oauthError = nil
        Task {
            defer {
                oauthBusy = false
                oauthActiveProvider = nil
            }
            do {
                if provider == "openrouter" {
                    _ = try await model.startOpenRouterSignIn()
                } else {
                    _ = try await model.startOpenAISignIn()
                }
                showEditorWhenReady = false
                loadKeyForCurrentPreset()
            } catch {
                if !(error is CancellationError) {
                    let msg = VoxtErrorDisplay.message(for: error)
                    if !msg.lowercased().contains("cancel") {
                        oauthError = msg
                    }
                }
            }
        }
    }

    private func completeManualOAuth() {
        let input = manualCallback.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { return }
        oauthBusy = true
        oauthActiveProvider = oauthLastProvider
        oauthError = nil
        Task {
            defer {
                oauthBusy = false
                oauthActiveProvider = nil
            }
            do {
                if oauthLastProvider == "openrouter" {
                    _ = try await model.exchangeOpenRouterCallback(input)
                } else {
                    _ = try await model.exchangeOpenAICallback(input)
                }
                manualCallback = ""
                showManualPaste = false
                showEditorWhenReady = false
                loadKeyForCurrentPreset()
            } catch {
                oauthError = VoxtErrorDisplay.message(for: error)
            }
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

    private var onboardingModelChoices: [String] {
        var seen: Set<String> = []
        var out: [String] = []
        for id in discoveredModels + (selectedPreset?.models ?? []) {
            let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed).inserted else { continue }
            out.append(trimmed)
        }
        return out
    }

    private var activeModelDisplayValue: String {
        model.settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func refreshOnboardingModels() {
        let cleanKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let presetID = model.settings.languageModel.preset
        let baseURL = model.settings.languageModel.baseURL
        discoveringModels = true
        Task {
            defer { discoveringModels = false }
            if let live = try? await model.fetchLiveModelsForPreset(
                preset: presetID,
                baseURL: baseURL.isEmpty ? nil : baseURL,
                key: cleanKey.isEmpty ? nil : cleanKey
            ), !live.isEmpty {
                discoveredModels = live
                if model.settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                   let preferred = ProviderModelDiscovery.pickDefaultLanguageModel(from: live) {
                    model.settings.languageModel.model = preferred
                    model.saveNow()
                }
            }
        }
    }

    private func runTest() async {
        testing = true
        defer {
            if !Task.isCancelled { testing = false }
        }
        let presetID = model.settings.languageModel.preset
        let baseURL = model.settings.languageModel.baseURL
        let currentModel = model.settings.languageModel.model
        let cleanKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let key = cleanKey.isEmpty ? model.keys.key(activeAccount) : cleanKey
        do {
            let outcome = try await model.testLanguageProviderWithModelFallback(
                preset: presetID,
                baseURL: baseURL.isEmpty ? nil : baseURL,
                model: currentModel.isEmpty ? nil : currentModel,
                key: key,
                allowAutoSwitch: true
            )
            model.persistRotatedLanguageModelKey(outcome.result.rotatedKey, preset: presetID)
            guard !Task.isCancelled else { return }
            testSucceeded = true
            if let switched = outcome.switchedModel {
                testMessage = L("Connected with %@ (%d ms).", switched, outcome.result.latencyMillis)
            } else {
                testMessage = L("Connected in %d ms.", outcome.result.latencyMillis)
            }
            if discoveredModels.isEmpty {
                Task {
                    if let live = try? await model.fetchLiveModelsForPreset(
                        preset: presetID,
                        baseURL: baseURL.isEmpty ? nil : baseURL,
                        key: key,
                        forceRefresh: false
                    ), !live.isEmpty {
                        discoveredModels = live
                    }
                }
            }
        } catch {
            guard !Task.isCancelled else { return }
            testSucceeded = false
            testMessage = L("Not connected: %@", VoxtErrorDisplay.message(for: error))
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
            button: card == .done ? L("Continue") : nil,
            secondaryButton: card == .done ? nil : L("Skip for now"),
            action: { model.advanceOnboarding() },
            secondaryAction: { model.advanceOnboarding() }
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

// MARK: - Step 6: Skippable System Voice Access (Action Button, Control Center, Siri, Shortcuts, Spotlight)

private struct SystemAccessStep: View {
    @ObservedObject var model: AppModel

    var body: some View {
        OnboardingPage(
            title: L("Use Voxt anywhere"),
            button: L("Done"),
            secondaryButton: L("Skip for now"),
            action: { model.finishOnboarding() },
            secondaryAction: { model.finishOnboarding() }
        ) {
            SystemShortcutsGuideContent()
        }
    }
}

/// Resolves a shortcut workflow action from bundled official iCloud share links
/// (`ShortcutLinks.json`, gated to the matching `Bundle.main.bundleIdentifier` so
/// forks with different Bundle/Team IDs never open broken links), falling back to
/// build-time Apple-signed `.shortcut` templates when no iCloud link is configured.
@MainActor
enum VoxtShortcutTemplateInstaller {
    private struct LinksConfig: Decodable {
        let bundleIdentifier: String
        let links: [String: [String: String]]
    }

    #if os(iOS)
    private static var activeController: UIDocumentInteractionController?
    #endif

    static func resolvedPreferredLanguage(
        uiLanguage: String = UILanguage.current,
        preferredLanguages: [String] = Locale.preferredLanguages
    ) -> String {
        AppLocalization.isChinese(uiLanguage, preferred: preferredLanguages) ? "zh-Hans" : "en"
    }

    static func parseValidICloudLink(from raw: String?) -> URL? {
        guard let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines),
              !trimmed.isEmpty,
              let parsed = URL(string: trimmed),
              parsed.scheme?.lowercased() == "https",
              parsed.host?.lowercased() == "www.icloud.com",
              parsed.path.hasPrefix("/shortcuts/") else {
            return nil
        }
        let suffix = String(parsed.path.dropFirst("/shortcuts/".count))
        guard !suffix.isEmpty, !suffix.contains("/") else { return nil }
        return parsed
    }

    static func resolveICloudLink(templateID: String, preferredLang: String) -> URL? {
        guard let url = Bundle.main.url(forResource: "ShortcutLinks", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let config = try? JSONDecoder().decode(LinksConfig.self, from: data),
              let appBundleID = Bundle.main.bundleIdentifier,
              config.bundleIdentifier == appBundleID,
              let perLang = config.links[templateID] else {
            return nil
        }
        return [perLang[preferredLang], perLang["en"]]
            .compactMap { parseValidICloudLink(from: $0) }
            .first
    }

    static func hasOfficialICloudLink(templateID: String) -> Bool {
        resolveICloudLink(templateID: templateID, preferredLang: resolvedPreferredLanguage()) != nil
    }

    static func present(
        templateID: String,
        displayName: String,
        fallbackOpenURL: OpenURLAction
    ) {
        let preferredLang = resolvedPreferredLanguage()
        if let iCloudURL = resolveICloudLink(templateID: templateID, preferredLang: preferredLang) {
            fallbackOpenURL(iCloudURL)
            return
        }
        #if os(iOS)
        let candidates: [URL?] = [
            Bundle.main.url(forResource: "\(templateID).\(preferredLang)", withExtension: "shortcut", subdirectory: "ShortcutTemplates"),
            Bundle.main.url(forResource: "\(templateID).en", withExtension: "shortcut", subdirectory: "ShortcutTemplates"),
            Bundle.main.url(forResource: "\(templateID).\(preferredLang)", withExtension: "shortcut"),
            Bundle.main.url(forResource: "\(templateID).en", withExtension: "shortcut"),
        ]
        guard let sourceURL = candidates.compactMap({ $0 }).first else {
            if let url = URL(string: "shortcuts://") {
                fallbackOpenURL(url)
            }
            return
        }

        let safeName = displayName
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: ":", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let filename = (safeName.isEmpty ? templateID : safeName) + ".shortcut"
        let tempURL = FileManager.default.temporaryDirectory.appendingPathComponent(filename)
        try? FileManager.default.removeItem(at: tempURL)
        do {
            try FileManager.default.copyItem(at: sourceURL, to: tempURL)
        } catch {
            if let url = URL(string: "shortcuts://") {
                fallbackOpenURL(url)
            }
            return
        }

        guard let topVC = topViewController() else {
            if let url = URL(string: "shortcuts://") {
                fallbackOpenURL(url)
            }
            return
        }

        let doc = UIDocumentInteractionController(url: tempURL)
        doc.uti = "com.apple.shortcut"
        doc.name = safeName.isEmpty ? templateID : safeName
        activeController = doc
        let anchor = CGRect(x: topVC.view.bounds.midX, y: topVC.view.bounds.maxY - 60, width: 1, height: 1)
        if !doc.presentOpenInMenu(from: anchor, in: topVC.view, animated: true) {
            let activity = UIActivityViewController(activityItems: [tempURL], applicationActivities: nil)
            if let pop = activity.popoverPresentationController {
                pop.sourceView = topVC.view
                pop.sourceRect = anchor
            }
            topVC.present(activity, animated: true)
        }
        #else
        if let url = URL(string: "shortcuts://") {
            fallbackOpenURL(url)
        }
        #endif
    }

    #if os(iOS)
    private static func topViewController() -> UIViewController? {
        let scenes = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .filter { $0.activationState == .foregroundActive || $0.activationState == .foregroundInactive }
        let root = scenes.flatMap(\.windows).first(where: \.isKeyWindow)?.rootViewController
            ?? scenes.flatMap(\.windows).first?.rootViewController
        var current = root
        while let presented = current?.presentedViewController {
            current = presented
        }
        return current
    }
    #endif
}

/// Reusable guide showcasing Voxt's system-wide iOS capture, Siri phrases, and Red/Blue-vetted Shortcuts workflows.
struct SystemShortcutsGuideContent: View {
    @Environment(\.voxtTheme) private var theme
    @Environment(\.openURL) private var openURL
    @State private var selectedExample: ShortcutExample? = nil

    private struct ShortcutStep: Identifiable, Hashable {
        let id = UUID()
        let number: Int
        let title: String
        let detail: String
    }

    private struct ShortcutExample: Identifiable, Hashable {
        let id: String
        let title: String
        let subtitle: String
        let description: String
        let steps: [ShortcutStep]
        let promptToCopy: String?
    }

    private var examples: [ShortcutExample] {
        [
            ShortcutExample(
                id: "daily_digest",
                title: L("End-of-day voice digest to Reminders"),
                subtitle: L("Daily 21:00 or Work Focus off, Summarize Today, Add Reminders"),
                description: L("Capture messy voice fragments silently all day on your Lock Screen. Every evening, iOS merges them into one structured digest and files every action item into Apple Reminders."),
                steps: [
                    ShortcutStep(number: 1, title: L("Personal Automation trigger"), detail: L("Set Time of Day (21:00) or Work Focus turns off, and enable Run Immediately.")),
                    ShortcutStep(number: 2, title: L("Summarize Today's Voxt Recordings"), detail: L("Combines every recording captured today into one summary with Action Items.")),
                    ShortcutStep(number: 3, title: L("Add New Reminder"), detail: L("Repeat with each item in Action Items and save to your Reminders inbox."))
                ],
                promptToCopy: nil
            ),
            ShortcutExample(
                id: "meeting_focus_autopilot",
                title: L("One-tap recording toggle and Meeting Focus"),
                subtitle: L("Toggle recording from Action Button, Back Tap, or Meeting Focus"),
                description: L("Installs a one-tap Toggle Voxt Recording shortcut you can bind to the Action Button, Back Tap, or an NFC tag. You can also create two Meeting Focus Automations to start and stop recording automatically."),
                steps: [
                    ShortcutStep(number: 1, title: L("Add Toggle Voxt Recording"), detail: L("Use the shortcut directly on the Action Button, Back Tap, or Home Screen to start or stop in one tap.")),
                    ShortcutStep(number: 2, title: L("Optional: When Meeting Focus turns on"), detail: L("In Shortcuts Automations, run Start Voxt Recording with Run Immediately enabled.")),
                    ShortcutStep(number: 3, title: L("Optional: When Meeting Focus turns off"), detail: L("Add a second automation to run Stop Voxt Recording and transcribe in the background."))
                ],
                promptToCopy: nil
            ),
            ShortcutExample(
                id: "morning_memory_brief",
                title: L("Morning spoken brief of yesterday's promises"),
                subtitle: L("Reads your last 24 hours of commitments and open tasks aloud over AirPods"),
                description: L("When you dismiss your morning alarm or ask Siri over AirPods, hear what you committed to in the last 24 hours without looking at your phone. Skips cleanly when nothing was recorded."),
                steps: [
                    ShortcutStep(number: 1, title: L("Alarm stopped or AirPods Siri trigger"), detail: L("Runs eyes-free before you check a single app.")),
                    ShortcutStep(number: 2, title: L("Ask Recent Voxt Voice Memory"), detail: L("Range: Last 24 Hours. Prompt: What did I promise yesterday and what is still open? Answer in 3 short sentences.")),
                    ShortcutStep(number: 3, title: L("Speak Text"), detail: L("Reads the grounded answer directly through your AirPods."))
                ],
                promptToCopy: L("What did I promise yesterday and what is still open? Answer in 3 short sentences.")
            ),
            ShortcutExample(
                id: "weekly_mcp_rollup",
                title: L("Weekly summary rollup to a connected app"),
                subtitle: L("Combine this week's summaries and send to Notion, Linear, or MCP"),
                description: L("Roll up an entire week of summaries into one brief, then send it straight to Notion, Linear, GitHub, or any connected app."),
                steps: [
                    ShortcutStep(number: 1, title: L("Find Voxt Summaries"), detail: L("Set Time Range to This Week (or filter by title, date, or duration).")),
                    ShortcutStep(number: 2, title: L("Combine Voxt Summaries"), detail: L("Pass the found summaries and add a custom instruction such as highlights, risks, and next week's priorities.")),
                    ShortcutStep(number: 3, title: L("Send Summary to Voxt Connector"), detail: L("Choose any connected built-in or custom MCP app and get the saved link back."))
                ],
                promptToCopy: L("Summarize highlights, risks, and next week's priorities.")
            ),
            ShortcutExample(
                id: "voice_to_custom_mcp",
                title: L("Rewrite latest transcript and copy"),
                subtitle: L("Transform your latest recording with a custom prompt and copy"),
                description: L("Turn your latest Voxt transcript into structured output with a custom prompt and copy it to your clipboard."),
                steps: [
                    ShortcutStep(number: 1, title: L("Get Latest Voxt Transcript"), detail: L("Fetches the text of your most recent Voxt recording.")),
                    ShortcutStep(number: 2, title: L("Process Text with Voxt"), detail: L("Pass the recording transcript with Custom Instruction mode, reusing your local dictionary and language model.")),
                    ShortcutStep(number: 3, title: L("Copy and show result"), detail: L("Copies the transformed output to your clipboard and displays it, or swap the last step for Send to Connector."))
                ],
                promptToCopy: L("Turn this voice note into a concise task spec with clear acceptance criteria.")
            )
        ]
    }

    var body: some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
            Text(L("Start background recordings, ask Siri, or connect Voxt to iOS automations without opening the app."))
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textSecondary.color)
                .lineLimit(nil)
                .fixedSize(horizontal: false, vertical: true)

            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                VoxtSectionHeader(L("Ask Siri directly"))
                    .padding(.horizontal, VoxtSpacing.sp2)
                VoxtCard(surface: .elevated, padding: 0) {
                    VStack(spacing: 0) {
                        siriRow(
                            symbol: "waveform",
                            phrase: L("Start recording with Voxt"),
                            caption: L("Starts silently on Lock Screen or in background")
                        )
                        Divider().padding(.leading, 54)
                        siriRow(
                            symbol: "text.badge.plus",
                            phrase: L("Summarize today's recordings in Voxt"),
                            caption: L("Merges today's notes into one digest")
                        )
                        Divider().padding(.leading, 54)
                        siriRow(
                            symbol: "bubble.left.and.text.bubble.right",
                            phrase: L("Ask my recent voice memory in Voxt"),
                            caption: L("Answers grounded in recent recordings")
                        )
                    }
                }
            }

            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                VoxtSectionHeader(L("Shortcut examples"))
                    .padding(.horizontal, VoxtSpacing.sp2)
                VoxtCard(surface: .elevated, padding: 0) {
                    VStack(spacing: 0) {
                        ForEach(Array(examples.enumerated()), id: \.element.id) { index, example in
                            if index > 0 {
                                Divider().padding(.leading, VoxtSpacing.sp4)
                            }
                            Button {
                                selectedExample = example
                            } label: {
                                HStack(spacing: VoxtSpacing.sp3) {
                                    VStack(alignment: .leading, spacing: 3) {
                                        Text(example.title)
                                            .font(.system(size: 15, weight: .medium))
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                            .lineLimit(nil)
                                            .fixedSize(horizontal: false, vertical: true)
                                            .multilineTextAlignment(.leading)
                                        Text(example.subtitle)
                                            .voxtText(.caption)
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                            .lineLimit(2)
                                            .multilineTextAlignment(.leading)
                                    }
                                    Spacer()
                                    Image(systemName: "chevron.right")
                                        .font(.system(size: 12, weight: .semibold))
                                        .foregroundStyle(theme.colors.textMuted.color)
                                }
                                .padding(.horizontal, VoxtSpacing.sp4)
                                .padding(.vertical, 12)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("shortcuts.example.\(example.id)")
                        }
                    }
                }
            }

            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                VoxtSectionHeader(L("System entry points"))
                    .padding(.horizontal, VoxtSpacing.sp2)
                VoxtCard(surface: .elevated, padding: 0) {
                    VStack(spacing: 0) {
                        siriRow(
                            symbol: "waveform.circle.fill",
                            phrase: L("Action Button and Control Center"),
                            caption: L("Add Record with Voxt for one-tap capture")
                        )
                        Divider().padding(.leading, 54)
                        siriRow(
                            symbol: "magnifyingglass",
                            phrase: L("Spotlight search"),
                            caption: L("Saved summaries and transcripts are indexed locally")
                        )
                        Divider().padding(.leading, 54)
                        siriRow(
                            symbol: "iphone.radiowaves.left.and.right",
                            phrase: L("Dynamic Island controls"),
                            caption: L("Pause, resume, or stop right from Lock Screen")
                        )
                    }
                }
            }
        }
        .sheet(item: $selectedExample) { example in
            NavigationStack {
                ScrollView {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            Text(example.title)
                                .font(.system(size: 20, weight: .semibold))
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .lineLimit(nil)
                                .fixedSize(horizontal: false, vertical: true)
                            Text(example.description)
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .lineLimit(nil)
                                .fixedSize(horizontal: false, vertical: true)
                        }

                        VStack(alignment: .leading, spacing: 0) {
                            ForEach(Array(example.steps.enumerated()), id: \.element.id) { index, step in
                                if index > 0 {
                                    Rectangle()
                                        .fill(theme.colors.divider.color)
                                        .frame(width: 2, height: 14)
                                        .padding(.leading, 27)
                                }
                                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                                    HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                                        Text("\(step.number)")
                                            .font(.system(size: 13, weight: .semibold))
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                            .frame(width: 24, height: 24)
                                            .background(Circle().fill(theme.colors.control.color))
                                        VStack(alignment: .leading, spacing: 3) {
                                            Text(step.title)
                                                .font(.system(size: 15, weight: .semibold))
                                                .foregroundStyle(theme.colors.textPrimary.color)
                                                .lineLimit(nil)
                                                .fixedSize(horizontal: false, vertical: true)
                                            Text(step.detail)
                                                .voxtText(.footnote)
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                                .lineLimit(nil)
                                                .fixedSize(horizontal: false, vertical: true)
                                        }
                                        Spacer(minLength: 0)
                                    }
                                }
                            }
                        }

                        VStack(spacing: VoxtSpacing.sp3) {
                            Button(L("Add to Shortcuts")) {
                                VoxtHaptics.lightImpact()
                                VoxtShortcutTemplateInstaller.present(
                                    templateID: example.id,
                                    displayName: example.title,
                                    fallbackOpenURL: openURL
                                )
                            }
                            .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                            .accessibilityIdentifier("shortcuts.install.\(example.id)")

                            Text(
                                VoxtShortcutTemplateInstaller.hasOfficialICloudLink(templateID: example.id)
                                    ? L("Adds this ready-to-run shortcut to Apple Shortcuts. You can also attach it to a trigger in Shortcuts Automations.")
                                    : L("Opens the share sheet with a signed shortcut file — choose Shortcuts to add it.")
                            )
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .multilineTextAlignment(.center)
                                .lineLimit(nil)
                                .fixedSize(horizontal: false, vertical: true)

                            if let promptToCopy = example.promptToCopy {
                                VoxtCopyButton(title: L("Copy prompt"), copiedTitle: L("Copied")) {
                                    Clipboard.copy(promptToCopy)
                                }
                            }
                        }
                        .padding(.top, VoxtSpacing.sp2)
                    }
                    .padding(.horizontal, VoxtSpacing.gutter)
                    .padding(.vertical, VoxtSpacing.sp4)
                }
                .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
                .navigationTitle(L("Example steps"))
                .inlineTitle()
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button(L("Done")) {
                            selectedExample = nil
                        }
                    }
                }
            }
            .voxtThemed()
            .presentationDetents([.large])
            .presentationDragIndicator(.visible)
        }
    }

    private func siriRow(symbol: String, phrase: String, caption: String) -> some View {
        HStack(spacing: VoxtSpacing.sp3) {
            VoxtIconBadge(symbol, size: 28, cornerRadius: 7, bordered: false)
            VStack(alignment: .leading, spacing: 2) {
                Text(phrase)
                    .font(.system(size: 14.5, weight: .medium))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(nil)
                    .fixedSize(horizontal: false, vertical: true)
                Text(caption)
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(nil)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, VoxtSpacing.sp4)
        .padding(.vertical, 10)
    }
}

/// Always-accessible Settings page so users can revisit system voice controls and replay onboarding anytime.
struct SystemShortcutsGuideView: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
                SystemShortcutsGuideContent()

                VoxtCard(surface: .filled, padding: VoxtSpacing.sp4) {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                        Text(L("Need the full walkthrough again?"))
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .lineLimit(nil)
                            .fixedSize(horizontal: false, vertical: true)
                        HStack(spacing: VoxtSpacing.sp2) {
                            Button(L("Replay setup guide")) {
                                model.setUpOnboardingAgain()
                            }
                            .buttonStyle(.voxt(.secondary, size: .compact))
                            .accessibilityIdentifier("settings.systemShortcuts.replayOnboarding")

                            Button(L("View feature highlights")) {
                                model.presentFeatureOnboardingReplay()
                            }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                            .accessibilityIdentifier("settings.systemShortcuts.featureHighlights")
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding(.horizontal, VoxtSpacing.gutter)
            .padding(.vertical, VoxtSpacing.sp4)
            .voxtReadableColumn(maxWidth: 560)
        }
        .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
        .navigationTitle(L("Siri & Shortcuts"))
        .inlineTitle()
        .hideTabBarOnPush()
    }
}

// MARK: - Skippable Post-Upgrade Feature Onboarding Sheet

/// Reusable, Apple-native sheet shown once when idle to existing users who have unseen,
/// unused capabilities. Already-used features are omitted automatically, and users can
/// skip immediately or reopen anytime from Settings.
struct FeatureOnboardingSheet: View {
    @ObservedObject var model: AppModel
    let items: [FeatureSpotlightID]
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 0) {
                ScrollView {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            Text(L("Explore what's new in Voxt"))
                                .font(.system(size: 28, weight: .bold))
                                .tracking(-0.4)
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .fixedSize(horizontal: false, vertical: true)
                                .accessibilityAddTraits(.isHeader)
                                .accessibilityIdentifier("featureOnboarding.title")

                            Text(L("Only features you haven't tried yet are shown. Revisit anytime in Settings."))
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .fixedSize(horizontal: false, vertical: true)
                        }

                        VoxtCard(surface: .elevated, padding: 0) {
                            VStack(spacing: 0) {
                                ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                                    if index > 0 {
                                        Divider().padding(.leading, 57)
                                    }
                                    Button {
                                        model.openFeatureFromOnboarding(item)
                                    } label: {
                                        HStack(spacing: VoxtSpacing.sp3) {
                                            VoxtIconBadge(symbol(for: item), size: 28, cornerRadius: 7, bordered: false)
                                                .frame(maxHeight: .infinity, alignment: .top)
                                                .padding(.top, 2)

                                            VStack(alignment: .leading, spacing: 4) {
                                                Text(title(for: item))
                                                    .font(.system(size: 15, weight: .semibold))
                                                    .foregroundStyle(theme.colors.textPrimary.color)
                                                    .lineLimit(nil)
                                                    .fixedSize(horizontal: false, vertical: true)
                                                    .multilineTextAlignment(.leading)

                                                Text(detail(for: item))
                                                    .voxtText(.footnote)
                                                    .foregroundStyle(theme.colors.textSecondary.color)
                                                    .lineLimit(nil)
                                                    .fixedSize(horizontal: false, vertical: true)
                                                    .multilineTextAlignment(.leading)
                                            }
                                            Spacer(minLength: 8)

                                            HStack(spacing: 4) {
                                                Text(actionLabel(for: item))
                                                    .font(.system(size: 12.5, weight: .medium))
                                                    .foregroundStyle(theme.colors.textSecondary.color)
                                                    .fixedSize()
                                                Image(systemName: "chevron.right")
                                                    .font(.system(size: 11, weight: .semibold))
                                                    .foregroundStyle(theme.colors.textMuted.color)
                                            }
                                        }
                                        .padding(.horizontal, VoxtSpacing.sp4)
                                        .padding(.vertical, 15)
                                        .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                    .accessibilityIdentifier("featureOnboarding.row.\(item.rawValue)")
                                }
                            }
                        }
                    }
                    .padding(.horizontal, VoxtSpacing.gutter)
                    .padding(.top, VoxtSpacing.sp2)
                    .padding(.bottom, VoxtSpacing.sp5)
                    .voxtReadableColumn(maxWidth: 560)
                }

                VStack(spacing: VoxtSpacing.sp2) {
                    Button(L("Done")) {
                        model.dismissFeatureOnboarding(markShownAsSeen: true)
                    }
                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                    .accessibilityIdentifier("featureOnboarding.done")
                }
                .padding(.horizontal, VoxtSpacing.gutter)
                .padding(.bottom, VoxtSpacing.sp4)
                .voxtReadableColumn(maxWidth: 560)
            }
            .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(L("Skip")) {
                        model.dismissFeatureOnboarding(markShownAsSeen: true)
                    }
                    .accessibilityIdentifier("featureOnboarding.skipTop")
                }
            }
        }
        .presentationDragIndicator(.visible)
        .interactiveDismissDisabled(false)
    }

    private func symbol(for item: FeatureSpotlightID) -> String {
        switch item {
        case .systemVoiceAccess:
            return "waveform"
        case .connectorsAutoSave:
            return "link"
        case .multiRecordingSummaries:
            return "doc.on.doc"
        }
    }

    private func title(for item: FeatureSpotlightID) -> String {
        switch item {
        case .systemVoiceAccess:
            return L("Siri, Shortcuts, and system recording")
        case .connectorsAutoSave:
            return L("Connected apps and auto-save")
        case .multiRecordingSummaries:
            return L("Combined summaries and voice memory")
        }
    }

    private func detail(for item: FeatureSpotlightID) -> String {
        switch item {
        case .systemVoiceAccess:
            return L("Record silently from the Action Button, or let external AI compose Voxt recordings, summaries, and MCP actions.")
        case .connectorsAutoSave:
            return L("Connect Notion, Linear, GitHub, or any custom MCP server to save new summaries automatically.")
        case .multiRecordingSummaries:
            return L("Select multiple recordings to create standalone summaries and ask follow-up questions across them.")
        }
    }

    private func actionLabel(for item: FeatureSpotlightID) -> String {
        switch item {
        case .systemVoiceAccess:
            return L("View")
        case .connectorsAutoSave:
            return L("Connect")
        case .multiRecordingSummaries:
            return L("History")
        }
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
