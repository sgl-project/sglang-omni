import SwiftUI
import VoxtDesign
import VoxtKit
#if os(iOS)
import UIKit
#endif

/// Lightweight one-time prompt (used in Onboarding and on the main Voice screen for
/// existing users) offering optional experimental in-keyboard recording with clear
/// trade-offs so users can decide for themselves.
struct InKeyboardMicPromptCard: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                HStack(alignment: .center, spacing: VoxtSpacing.sp2) {
                    Text(L("Record right in the keyboard"))
                        .font(.system(size: 14.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                    VoxtBadge(L("Experimental"))
                    Spacer(minLength: 0)
                }

                VStack(alignment: .leading, spacing: 6) {
                    HStack(alignment: .top, spacing: 7) {
                        Image(systemName: "checkmark.circle")
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .padding(.top, 1.5)
                        Text(L("No app switching and no persistent background mic indicator."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    HStack(alignment: .top, spacing: 7) {
                        Image(systemName: "exclamationmark.circle")
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .padding(.top, 1.5)
                        Text(L("Noise reduction is weaker in loud places, and closing the keyboard or locking the screen ends the current recording. Change anytime in Settings."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                HStack(spacing: VoxtSpacing.sp2) {
                    Button(L("Turn on")) {
                        VoxtHaptics.lightImpact()
                        withAnimation(VoxtMotion.snappy) {
                            model.enableExperimentalInKeyboardMicFromPrompt()
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .compact))
                    .accessibilityIdentifier("keyboard.prompt.enableInKeyboardMic")

                    Button(L("Keep default")) {
                        VoxtHaptics.lightImpact()
                        withAnimation(VoxtMotion.snappy) {
                            model.dismissInKeyboardMicPrompt()
                        }
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                    .accessibilityIdentifier("keyboard.prompt.dismissInKeyboardMic")

                    Spacer(minLength: 0)
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("keyboard.inKeyboardMicPrompt")
    }
}

/// How to turn the Voxt keyboard on, and what it does: live status card,
/// scannable numbered steps, auto-ready switch, and one primary Settings button.
struct KeyboardSettings: View {
    @ObservedObject var model: AppModel
    var focusMicToggle: Bool = false
    @State private var highlightMicToggle = false
    @State private var showingInKeyboardMicUnavailableAlert = false
    @State private var showingSpeechPicker = false
    @Environment(\.voxtTheme) private var theme

    private var inKeyboardMicActive: Bool {
        model.canSupportInKeyboardMic && model.settings.developer.experimentalInKeyboardMic
    }

    var body: some View {
        ScrollViewReader { proxy in
            Form {
                Section {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp1) {
                        HStack(spacing: 6) {
                            Text(inKeyboardMicActive
                                 ? L("In-keyboard mic")
                                 : (model.keyboardActive ? L("Voxt keyboard is ready") : L("Voxt keyboard")))
                                .voxtText(.cardTitle)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            if model.keyboardActive {
                                Button(L("Turn off")) {
                                    model.turnOffKeyboard()
                                }
                                .buttonStyle(.voxt(.subtle, size: .compact))
                                .accessibilityIdentifier("keyboard.turnOff")
                            }
                        }
                        Text(L("Speak in any app: the Voxt keyboard types what you say, cleaned up or translated by your language model, like the Voice screen."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.vertical, 4)
                }

                Section {
                    Group {
                        if model.canSupportInKeyboardMic {
                            Toggle(
                                L("Record right in the keyboard"),
                                isOn: $model.settings.developer.experimentalInKeyboardMic
                            )
                            .voxtText(.body)
                            .accessibilityIdentifier("keyboard.experimentalInKeyboardMic")
                        } else {
                            Button {
                                VoxtHaptics.lightImpact()
                                showingInKeyboardMicUnavailableAlert = true
                            } label: {
                                HStack(spacing: VoxtSpacing.sp3) {
                                    VStack(alignment: .leading, spacing: 4) {
                                        Text(L("Record right in the keyboard"))
                                            .voxtText(.body)
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                        HStack(spacing: 5) {
                                            Image(systemName: "exclamationmark.triangle")
                                                .font(.system(size: 11.5, weight: .semibold))
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                            Text(L("Unavailable with %@", model.speechDisplayName))
                                                .voxtText(.footnote)
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                        }
                                    }
                                    Spacer(minLength: 8)
                                    Toggle("", isOn: .constant(false))
                                        .labelsHidden()
                                        .allowsHitTesting(false)
                                        .opacity(0.45)
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("keyboard.experimentalInKeyboardMic")
                        }
                    }
                    .padding(.vertical, 2)
                    .listRowBackground(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(theme.colors.elevatedCard.color)
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(
                                        highlightMicToggle ? theme.colors.ink.color : Color.clear,
                                        lineWidth: highlightMicToggle ? 1.5 : 0
                                    )
                            )
                    )
                } footer: {
                    Text(
                        model.canSupportInKeyboardMic
                            ? L("No switching back to Voxt and no persistent mic indicator. Pauses when the keyboard closes or screen locks. Turn off if you want recording to continue while closed.")
                            : L("Tap to see why or switch your speech model.")
                    )
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                }
                .id("keyboard.micToggle")

                if !inKeyboardMicActive {
                    Section {
                        Toggle(L("Prepare background mic on launch"), isOn: $model.settings.keyboard.ready)
                            .voxtText(.body)
                            .accessibilityIdentifier("keyboard.ready")
                    } footer: {
                        Text(L("Off: Voxt only starts background mic the first time you tap the keyboard mic."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                Section {
                    VoxtStepRow(
                        step: 1,
                        text: L("In Settings → General → Keyboard → Keyboards, add Voxt and allow Full Access (the keyboard reaches this app through it; it sends nothing elsewhere).")
                    )
                    VoxtStepRow(
                        step: 2,
                        text: L("Open Voxt once. It keeps the microphone ready in the background (the microphone indicator shows), so the keyboard then works in any app without coming back here.")
                    )
                    VoxtStepRow(
                        step: 3,
                        text: L("Turn off ends it. If iOS closes Voxt (a restart, or you close it), open Voxt once again.")
                    )
                }

                Section {
                    Button(L("Set up again")) {
                        model.setUpOnboardingAgain()
                    }
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                }

                #if os(iOS)
                Section {
                    Button {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Text(L("Open Settings"))
                            Image(systemName: "arrow.up.right")
                                .font(.system(size: 12, weight: .semibold))
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                    .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                    .listRowBackground(Color.clear)
                }
                #endif
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Voxt keyboard"))
            .inlineTitle()
            .hideTabBarOnPush()
            .onAppear {
                if focusMicToggle {
                    triggerMicToggleFocus(proxy: proxy)
                }
            }
            .onChange(of: model.keyboardMicFocusNonce) { _, _ in
                triggerMicToggleFocus(proxy: proxy)
            }
            .alert(L("Cannot record right in the keyboard"), isPresented: $showingInKeyboardMicUnavailableAlert) {
                Button(L("Switch speech model")) {
                    showingSpeechPicker = true
                }
                Button(L("OK"), role: .cancel) {}
            } message: {
                Text(model.inKeyboardMicUnavailableMessage)
            }
            .sheet(isPresented: $showingSpeechPicker) {
                ActiveSpeechPickerSheet(model: model)
                    .voxtThemed()
            }
        }
    }

    private func triggerMicToggleFocus(proxy: ScrollViewProxy) {
        withAnimation(VoxtMotion.snappy) {
            proxy.scrollTo("keyboard.micToggle", anchor: .center)
            highlightMicToggle = true
        }
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(2.2))
            withAnimation(.easeOut(duration: 0.35)) {
                highlightMicToggle = false
            }
        }
    }
}
