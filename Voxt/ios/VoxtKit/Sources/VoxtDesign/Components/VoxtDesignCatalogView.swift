import SwiftUI

/// Interactive gallery of every selectable component family in `VoxtDesign`.
///
/// Renders all 8 families (Surfaces & Liquid Glass, Buttons, Controls & Chips,
/// Voice Stage & Waveform, Cards & Setting Rows, Status & Notices, Keyboard Chrome,
/// and Inputs) in pure black/white/grey across light and dark appearances.
public struct VoxtDesignCatalogView: View {
    @State private var selectedMode = "transcribe"
    @State private var sampleURL = "https://api.openai.com/v1"
    @State private var sampleKey = "sk-demo-key"
    @State private var sampleNotes = ""
    @Environment(\.voxtTheme) private var theme

    private let sampleLevels: [Float] = [
        0.12, 0.25, 0.40, 0.65, 0.85, 0.55, 0.30, 0.72,
        0.95, 0.68, 0.44, 0.82, 0.90, 0.58, 0.35, 0.62,
        0.78, 0.46, 0.28, 0.54, 0.36, 0.22, 0.16, 0.10,
    ]

    public init() {}

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp6) {
                familySection("1. Surfaces & Liquid Glass") {
                    HStack(spacing: VoxtSpacing.sp3) {
                        VoxtCard(surface: .filled, padding: VoxtSpacing.sp3) {
                            Text("Filled").voxtText(.caption)
                        }
                        VoxtCard(surface: .outlined, padding: VoxtSpacing.sp3) {
                            Text("Outlined").voxtText(.caption)
                        }
                        VoxtCard(surface: .elevated, padding: VoxtSpacing.sp3) {
                            Text("Elevated").voxtText(.caption)
                        }
                        VoxtCard(surface: .glass, padding: VoxtSpacing.sp3) {
                            Text("Liquid Glass").voxtText(.caption)
                        }
                    }
                }

                familySection("2. Buttons & Circular Icon Controls") {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Button("Primary") {}.buttonStyle(.voxt(.primary, size: .compact))
                            Button("Glass") {}.buttonStyle(.voxt(.glass, size: .compact))
                            Button("Secondary") {}.buttonStyle(.voxt(.secondary, size: .compact))
                            Button("Subtle") {}.buttonStyle(.voxt(.subtle, size: .compact))
                        }
                        HStack(spacing: VoxtSpacing.sp3) {
                            VoxtIconButton(symbol: "xmark", style: .glass, accessibilityLabel: "Cancel") {}
                            VoxtIconButton(symbol: "arrow.clockwise", style: .elevated, accessibilityLabel: "Retry") {}
                            VoxtIconButton(symbol: "checkmark", style: .ink, accessibilityLabel: "Done") {}
                            VoxtCopyButton(title: "Copy", copiedTitle: "Copied") {}
                        }
                    }
                }

                familySection("3. Segmented Controls & Action Chips") {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                        VoxtSegmentedControl(
                            options: [
                                VoxtSegmentOption("transcribe", title: "Transcribe", symbol: "waveform"),
                                VoxtSegmentOption("translate", title: "Translate", symbol: "globe"),
                                VoxtSegmentOption("rewrite", title: "Rewrite", symbol: "sparkles"),
                            ],
                            selection: $selectedMode,
                            style: .glass
                        )
                        HStack(spacing: VoxtSpacing.sp2) {
                            VoxtActionChip("On-Device · OpenAI", style: .glass, statusActive: true)
                            VoxtActionChip("English", symbol: "globe", trailingSymbol: "chevron.down", style: .outlined)
                            VoxtActionChip("Cleanup", style: .subtle)
                        }
                    }
                }

                familySection("4. Voice Stage & Live Waveform") {
                    VStack(spacing: VoxtSpacing.sp4) {
                        VoxtGlassContainer(spacing: 16) {
                            HStack(spacing: VoxtSpacing.sp4) {
                                VoxtMicOrb(state: .idle, style: .glassRing, diameter: 72, accessibilityLabel: "Speak") {}
                                VoxtVoiceCaptureCapsule(
                                    mode: .recording(levels: sampleLevels, level: 0.65),
                                    width: 176,
                                    height: 68,
                                    accessibilityLabel: "Finish"
                                ) {}
                            }
                        }
                        VoxtStatusPill("Listening", useGlass: true, leading: {
                            VoxtRecordingDot()
                        }, trailing: {
                            VoxtElapsedTimer(since: Date().addingTimeInterval(-14))
                        })
                    }
                    .frame(maxWidth: .infinity)
                }

                familySection("5. Settings Rows, Readiness Tiles & Steps") {
                    VStack(spacing: VoxtSpacing.sp3) {
                        HStack(spacing: VoxtSpacing.sp2) {
                            VoxtSummaryTile(label: "LLM", value: "OpenAI", active: true)
                            VoxtSummaryTile(label: "Speech", value: "On-Device", active: true)
                            VoxtSummaryTile(label: "Keyboard", value: "Ready", active: true)
                        }
                        VoxtCard(surface: .elevated, padding: VoxtSpacing.sp3) {
                            VStack(spacing: VoxtSpacing.sp3) {
                                VoxtSettingRow(title: "Language models", value: "OpenAI · gpt-4o-mini", statusActive: true)
                                Divider()
                                VoxtSettingRow(title: "Speech models", value: "On-Device", statusActive: true)
                            }
                        }
                        VoxtCard(surface: .filled, padding: VoxtSpacing.sp3) {
                            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                VoxtStepRow(step: 1, text: "Enable Voxt in iOS Keyboard settings with Full Access.")
                                VoxtStepRow(step: 2, text: "Open Voxt once to keep the background voice session ready.")
                            }
                        }
                    }
                }

                familySection("6. Status Strips & Inline Notices") {
                    VStack(spacing: VoxtSpacing.sp2) {
                        VoxtNotice(tone: .neutral, message: "Connected in 142 ms.")
                        VoxtNotice(tone: .warning, message: "Kept as recognised.", detail: "POST /v1/chat/completions -> 504")
                        VoxtNotice(tone: .error, message: "Add an API key in Settings to clean up speech.")
                    }
                }

                familySection("7. Liquid Glass Keyboard Dock Keys") {
                    VoxtGlassContainer(spacing: 8) {
                        HStack(spacing: 6) {
                            VoxtDockKey(style: .standard, width: 46, accessibilityLabel: "Next keyboard", action: {}) {
                                Image(systemName: "globe").font(.system(size: 17))
                            }
                            VoxtDockKey(style: .prominent, accessibilityLabel: "space", action: {}) {
                                Text("space").font(.system(size: 14, weight: .medium))
                            }
                            VoxtRepeatingDockKey(accessibilityLabel: "Delete", action: {})
                            VoxtDockKey(style: .ink, width: 74, accessibilityLabel: "Send", action: {}) {
                                Text("Send").font(.system(size: 14, weight: .semibold))
                            }
                        }
                    }
                }

                familySection("8. Labeled & Secret Inputs") {
                    VoxtCard(surface: .elevated, padding: VoxtSpacing.sp3) {
                        VStack(spacing: VoxtSpacing.sp3) {
                            VoxtLabeledField(label: "API address", placeholder: "https://api.openai.com/v1", text: $sampleURL)
                            Divider()
                            VoxtSecretField(label: "API key", placeholder: "sk-...", text: $sampleKey, savedLabel: "Saved", isSaved: true)
                            VoxtTextArea(text: $sampleNotes, placeholder: "Your custom rules...")
                        }
                    }
                }
            }
            .padding(.horizontal, VoxtSpacing.gutter)
            .padding(.vertical, VoxtSpacing.sp5)
        }
        .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
        .navigationTitle("VoxtDesign Catalog")
    }

    @ViewBuilder
    private func familySection<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
            VoxtSectionHeader(title)
            content()
        }
    }
}
