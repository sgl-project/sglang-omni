import SwiftUI
import Testing
import VoxtBridge
@testable import VoxtDesign
@testable import VoxtKeyboard
#if os(macOS)
import AppKit
#endif

/// Verifies all 8 selectable component families in `VoxtDesign`.
@Suite struct VoxtDesignComponentsTests {
    @Test func buttonRolesAndSizesCoverCatalogAndHIGTouchTargets() {
        #expect(VoxtButtonRole.allCases.contains(.glass))
        #expect(VoxtButtonRole.allCases.contains(.glassProminent))
        #expect(VoxtButtonSize.regular.minHeight >= VoxtSpacing.touchTarget)
        #expect(VoxtButtonSize.large.minHeight >= VoxtSpacing.touchTarget)
        #expect(VoxtButtonSize.compact.minHeight < VoxtButtonSize.regular.minHeight)
    }

    @Test func surfaceAndControlVariantsAreComplete() {
        #expect(VoxtCardSurface.allCases == [.filled, .outlined, .elevated, .glass])
        #expect(VoxtSegmentedStyle.allCases == [.pill, .glass])
        #expect(VoxtChipStyle.allCases == [.glass, .subtle, .outlined])
        #expect(VoxtIconButtonStyle.allCases == [.glass, .subtle, .elevated, .ink])
        #expect(VoxtMicOrbStyle.allCases == [.monochrome, .glassRing, .compact])
        #expect(VoxtWaveformVariant.allCases == [.bars, .mini])
        #expect(VoxtKeyStyle.allCases == [.standard, .prominent, .ink])
    }

    @Test func micOrbClampsAudioLevels() {
        #expect(VoxtMicOrbState.idle.clampedLevel == 0)
        #expect(VoxtMicOrbState.recording(level: -0.5).clampedLevel == 0)
        #expect(VoxtMicOrbState.recording(level: 0.42).clampedLevel == CGFloat(Float(0.42)))
        #expect(VoxtMicOrbState.recording(level: 2.5).clampedLevel == 1)
        #expect(VoxtMicOrbState.recording(level: 0.2).isRecording)
        #expect(!VoxtMicOrbState.busy.isRecording)
        #expect(VoxtMicOrbState.busy.isBusy)
    }

    @Test func segmentOptionUsesValueAsID() {
        let opt = VoxtSegmentOption("transcribe", title: "Transcribe", symbol: "waveform")
        #expect(opt.id == "transcribe")
        #expect(opt.title == "Transcribe")
        #expect(opt.symbol == "waveform")
    }

    @Test func cancelGuardRequiresSecondTapWithinWindow() {
        var guardState = VoxtCancelGuard(timeout: 3.5)
        let t0 = Date(timeIntervalSince1970: 1000)

        // First tap arms confirmation without canceling.
        #expect(guardState.tap(at: t0) == .armed)
        #expect(guardState.isArmed(at: t0.addingTimeInterval(1.0)))

        // Second tap within timeout confirms and disarms.
        #expect(guardState.tap(at: t0.addingTimeInterval(1.5)) == .confirmed)
        #expect(!guardState.isArmed(at: t0.addingTimeInterval(1.6)))

        // Tap after timeout expires re-arms instead of canceling accidentally.
        #expect(guardState.tap(at: t0.addingTimeInterval(2.0)) == .armed)
        #expect(!guardState.isArmed(at: t0.addingTimeInterval(6.0)))
        #expect(guardState.tap(at: t0.addingTimeInterval(6.0)) == .armed)

        // Explicit reset disarms cleanly.
        guardState.reset()
        #expect(!guardState.isArmed(at: t0.addingTimeInterval(6.1)))
    }

    #if os(macOS)
    @MainActor
    private final class PreviewTextInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String?
        var documentContextAfterInput: String?
        var selectedText: String?
        func insertText(_ text: String) {}
        func deleteBackward() {}
    }

    @Test @MainActor func voiceCaptureCapsuleRendersSnapshotsWhenRequested() throws {
        guard let dir = ProcessInfo.processInfo.environment["VOXT_RENDER_DESIGN_DIR"], !dir.isEmpty else {
            return
        }
        let outDir = URL(fileURLWithPath: dir, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        func writeSnapshot(_ view: some View, name: String, dark: Bool) throws {
            let bg = dark ? Color(red: 0.086, green: 0.086, blue: 0.094) : Color(red: 0.922, green: 0.922, blue: 0.937)
            let wrapped = view
                .frame(width: 393, height: 258)
                .background(bg)
                .environment(\.colorScheme, dark ? .dark : .light)
            let renderer = ImageRenderer(content: wrapped)
            renderer.scale = 3.0
            guard let cgImage = renderer.cgImage else { return }
            let rep = NSBitmapImageRep(cgImage: cgImage)
            if let png = rep.representation(using: .png, properties: [:]) {
                try png.write(to: outDir.appendingPathComponent(name))
            }
        }

        let capsulePreview = VStack(spacing: 18) {
            VoxtVoiceCaptureCapsule(mode: .recording(levels: [], level: 0.15), width: 204, height: 54, accessibilityLabel: "Low") {}
            VoxtVoiceCaptureCapsule(mode: .recording(levels: [], level: 0.55), width: 204, height: 54, accessibilityLabel: "Mid") {}
            VoxtVoiceCaptureCapsule(mode: .recording(levels: [], level: 0.92), width: 204, height: 54, accessibilityLabel: "High") {}
        }
        try writeSnapshot(capsulePreview, name: "siri-wave-light.png", dark: false)
        try writeSnapshot(capsulePreview, name: "siri-wave-dark.png", dark: true)
    }
    #endif
}
