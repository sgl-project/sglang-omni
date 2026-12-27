package main

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

func TestModelsDemoActionControls(t *testing.T) {
	for _, test := range []struct {
		name     string
		fixture  string
		steps    []historyDemoStep
		want     []string
		wantText string
		check    func(*testing.T, *meetingDemoHost)
	}{
		{name: "network cancel", fixture: "en/models-network-automatic", steps: historySteps("Cancel"), want: []string{"closeNetwork"}},
		{name: "network save", fixture: "en/models-network-automatic", steps: historySteps("Save"), want: []string{"saveNetwork", "closeNetwork"}},
		{name: "network proxy input", fixture: "en/models-network-custom-validation", steps: []historyDemoStep{{label: "Proxy address", text: "fixture-proxy"}}, check: func(t *testing.T, host *meetingDemoHost) {
			if host.modelsUI.netForm.proxyURL != "fixture-proxy" {
				t.Fatalf("proxy input %q", host.modelsUI.netForm.proxyURL)
			}
		}},
		{name: "download", fixture: "en/models-download-fresh", steps: historySteps("Qwen3-ASR 0.6B (4bit)", "Download Qwen3-ASR 0.6B (4bit)"), want: []string{"downloadModel " + models.ASRFast}},
		{name: "download again", fixture: "en/models-download-deleted", steps: historySteps("Qwen3-ASR 0.6B (4bit)", "Download Qwen3-ASR 0.6B (4bit)"), want: []string{"downloadModel " + models.ASRFast}},
		{name: "resume", fixture: "en/models-download-stopped", steps: historySteps("Qwen3-ASR 0.6B (4bit)", "Download Qwen3-ASR 0.6B (4bit)"), want: []string{"downloadModel " + models.ASRFast}},
		{name: "retry", fixture: "en/models-error-not-found", steps: historySteps("Try again"), want: []string{"downloadModel " + models.ASRFast}},
		{name: "cancel download", fixture: "en/models-download-progress", steps: historySteps("Qwen3-ASR 0.6B (4bit)", "Cancel downloading Qwen3-ASR 0.6B (4bit)"), want: []string{"cancelModel " + models.ASRFast}},
		{name: "discard download", fixture: "en/models-download-stopped", steps: historySteps("Qwen3-ASR 0.6B (4bit)", "Delete the partial download of Qwen3-ASR 0.6B (4bit)"), want: []string{"discardModelDownload " + models.ASRFast}},
		{name: "discard retired", fixture: "en/models-download-partial-retired", steps: historySteps("Qwen3.5 2B (4bit)", "Delete the partial download of Qwen3.5 2B (4bit)"), want: []string{"discardModelDownload " + models.LLMFast}},
		{name: "use on disk", fixture: "en/models-download-on-disk", steps: historySteps("Qwen3-ASR 0.6B (4bit)", "Use Qwen3-ASR 0.6B (4bit)"), want: []string{"useModel " + models.ASRFast}},
		{name: "ask delete", fixture: "en/models-page-normal", steps: historySteps("Qwen3-ASR 1.7B (8bit)", "Delete Qwen3-ASR 1.7B (8bit)…"), want: []string{"askDeleteModel " + models.ASRAccurate}},
		{name: "delete plain", fixture: "en/models-delete-plain", steps: historySteps("Delete Qwen3-ASR 1.7B (8bit)"), want: []string{"confirmModelDelete " + models.ASRAccurate + " false"}},
		{name: "delete plain cancel", fixture: "en/models-delete-plain", steps: historySteps("Cancel"), check: func(t *testing.T, host *meetingDemoHost) {
			if host.modelsUI.modelAsk != "" {
				t.Fatal("plain deletion stayed open")
			}
		}},
		{name: "delete shared", fixture: "en/models-delete-shared", steps: historySteps("Remove from Voxt"), want: []string{"confirmModelDelete " + models.ASRAccurate + " false"}},
		{name: "delete all", fixture: "en/models-delete-shared", steps: historySteps("Delete for all apps…", "Delete Qwen3-ASR 1.7B (8bit) for all apps"), want: []string{"confirmModelDelete " + models.ASRAccurate + " true"}},
		{name: "delete shared cancel", fixture: "en/models-delete-shared", steps: historySteps("Cancel"), check: func(t *testing.T, host *meetingDemoHost) {
			if host.modelsUI.modelShared != nil {
				t.Fatal("shared deletion stayed open")
			}
		}},
		{name: "delete all cancel", fixture: "en/models-delete-all", steps: historySteps("Cancel"), check: func(t *testing.T, host *meetingDemoHost) {
			if host.modelsUI.modelShared != nil {
				t.Fatal("all-app deletion stayed open")
			}
		}},
		{name: "assign open", fixture: "en/models-page-normal", steps: historySteps("Qwen3-ASR 1.7B (8bit)", "Apply Qwen3-ASR 1.7B (8bit) to features"), want: []string{"openModelAssignment asr " + models.ASRAccurate}},
		{name: "assign cancel", fixture: "en/models-assign-asr", steps: historySteps("Cancel"), check: func(t *testing.T, host *meetingDemoHost) {
			if host.modelsUI.assign.open {
				t.Fatal("the assignment dialog stayed open")
			}
		}},
		{name: "assign apply", fixture: "en/models-assign-asr", steps: historySteps("Apply"), want: []string{"applyModelAssignment"}, check: func(t *testing.T, host *meetingDemoHost) {
			if host.modelsUI.assign.open {
				t.Fatal("the assignment dialog stayed open after applying")
			}
		}},
		{name: "assign remote notice", fixture: "en/models-assign-remote", wantText: "Recordings from the selected features will be sent to this speech service."},
		{name: "assign unsupported", fixture: "en/models-assign-llm", wantText: "This model does not support this feature."},
		{name: "assign cleanup off", fixture: "en/models-assign-cleanup-off", wantText: "Clean-up is off. This model will be used when you turn it on."},
		{name: "assign unavailable", fixture: "en/models-assign-unavailable", wantText: "This model is no longer available. Close this dialog and set it up again."},
		{name: "assign toggle disables apply", fixture: "en/models-assign-asr", steps: historySteps("Apply model to Transcribe", "Apply model to Ask"), check: func(t *testing.T, host *meetingDemoHost) {
			state := host.modelsViewState()
			if state.Assignment == nil || state.Assignment.CanApply {
				t.Fatal("Apply stays enabled with nothing checked")
			}
			if err := newMeetingDemoTester(t, host).ClickControl("Apply"); err == nil {
				t.Fatal("disabled Apply accepted a click")
			}
		}},
		{name: "assign toggle enables apply", fixture: "en/models-assign-asr", steps: historySteps("Apply model to Transcribe", "Apply model to Ask", "Apply model to Transcribe"), check: func(t *testing.T, host *meetingDemoHost) {
			state := host.modelsViewState()
			if state.Assignment == nil || !state.Assignment.CanApply {
				t.Fatal("Apply stays disabled with Transcribe checked again")
			}
			if !state.Assignment.Checked[0] {
				t.Fatal("the Transcribe check did not come back")
			}
		}},
		{name: "draft download", fixture: "en/models-draft-on-missing", steps: historySteps("Qwen3-ASR 1.7B (8bit)", "Download Qwen3-ASR 1.7B DFlash draft"), want: []string{"downloadModel " + models.ASRAccurateDraft}},
		{name: "keep loaded", fixture: "en/models-keep-auto", steps: []historyDemoStep{{label: "Automatic", click: true}, {label: "Until Voxt quits", click: true}}, want: []string{`setModelsKeepLoaded "quit"`}},
		{name: "backend", fixture: "en/models-backend", steps: []historyDemoStep{{label: "ExecuTorch (default)", click: true}, {label: "MLX", click: true}}, want: []string{`setModelsBackend "mlx"`}},
	} {
		t.Run(test.name, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, test.fixture)
			tester := newMeetingDemoTester(t, host)
			tester.SetSize(1000, 6000)
			frames(tester)
			for _, step := range test.steps {
				step.label = platformText(step.label)
				var err error
				switch {
				case step.text != "":
					err = tester.Click(step.label)
					if err == nil {
						tester.Type(step.text)
					}
				case step.click:
					err = tester.Click(step.label)
				default:
					err = tester.ClickControl(step.label)
				}
				if err != nil {
					t.Fatalf("%s: %v (controls %q)", step.label, err, tester.AccessLabels())
				}
				frames(tester)
			}
			if test.wantText != "" && !tester.HasText(test.wantText) {
				t.Fatalf("frame does not show %q: %q", test.wantText, tester.Texts())
			}
			if !slices.Equal(host.calls, test.want) {
				t.Fatalf("calls %q, want %q", host.calls, test.want)
			}
			if test.check != nil {
				test.check(t, host)
			}
		})
	}
}

// TestModelsDemoDetails keeps language and family guidance available on hover
// without putting it back into the simplified rows.
func TestModelsDemoDetails(t *testing.T) {
	previousLocale := i18n.Locale()
	t.Cleanup(func() { i18n.SetLocale(previousLocale) })
	for _, locale := range []string{"en", "zh-Hans"} {
		t.Run(locale, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, locale+"/models-page-normal")
			state := host.modelsViewState()
			var single modelRowViewState
			var family modelCardViewState
			for _, card := range state.ASR {
				if card.FamilyName == "" && single.ID == "" {
					single = card.Rows[0]
				}
				if card.FamilyName != "" && family.FamilyName == "" {
					family = card
				}
			}
			if single.ID == "" || family.FamilyName == "" || state.Dictation == nil {
				t.Fatal("the fixture needs a single-model card, a family card and System dictation")
			}
			for _, test := range []struct {
				name   string
				anchor string
				want   string
			}{
				{name: "family languages", anchor: family.Rows[0].Name, want: family.Languages},
				{name: "single-model languages", anchor: single.Name, want: uitext.ModelLanguagesFor(i18n.CurrentTranslator(), single.ID)},
				{name: "dictation languages", anchor: state.Dictation.Rows[0].Name, want: uitext.ModelLanguagesFor(i18n.CurrentTranslator(), state.Dictation.Rows[0].ID)},
			} {
				t.Run(test.name, func(t *testing.T) {
					if test.want == "" {
						t.Fatal("nothing to expect")
					}
					tester := newMeetingDemoTester(t, host)
					tester.SetSize(1000, 6000)
					frames(tester)
					if tester.HasText(test.want) {
						t.Fatalf("the details start visible: %q", test.want)
					}
					click(t, tester, test.anchor)
					if !tester.HasText(platformText(test.want)) {
						t.Fatalf("opening %q does not show %q: %q", test.anchor, test.want, tester.Texts())
					}
				})
			}
		})
	}
}

func TestModelsDemoDisabledControls(t *testing.T) {
	for _, test := range []struct {
		fixture string
		model   string
		label   string
	}{
		{fixture: "en/models-download-elsewhere", model: "Qwen3-ASR 0.6B (4bit)", label: "Download Qwen3-ASR 0.6B (4bit)"},
		{fixture: "en/models-deciding-delete", model: "Qwen3-ASR 1.7B (8bit)", label: "Delete Qwen3-ASR 1.7B (8bit)…"},
	} {
		t.Run(test.fixture, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, test.fixture)
			tester := newMeetingDemoTester(t, host)
			tester.SetSize(1000, 6000)
			frames(tester)
			click(t, tester, test.model)
			if !slices.Contains(tester.AccessLabels(), test.label) {
				t.Fatalf("disabled control %q is missing", test.label)
			}
			if err := tester.ClickControl(test.label); err == nil {
				t.Fatalf("disabled %q accepted a click", test.label)
			}
			if len(host.calls) != 0 {
				t.Fatalf("disabled control recorded %v", host.calls)
			}
		})
	}
}
