package main

import (
	"context"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// llmShelf is installed language models, no speech model; opening
// broken fails.
type llmShelf struct {
	local.NotInstalled
	models     []local.Model
	broken     string
	substitute bool
}

func (f llmShelf) Installed(kind local.Kind) []local.Model {
	if kind == local.LLM {
		return f.models
	}
	return nil
}

func (f llmShelf) LLM(_ context.Context, id string) (local.Chat, local.Model, error) {
	m, _ := local.Choose(f.models, id)
	if f.substitute && len(f.models) > 0 {
		m = f.models[0]
	}
	if m.ID == f.broken {
		return nil, m, errors.New("no key in the Keychain")
	}
	return &llm.Client{Backend: &fakeChat{}}, m, nil
}

// TestResolverFallback: Translate's fallback model is opened beside its
// language model, and stands in for it when that one does not open;
// never for another feature, the same model, or a model not installed.
func TestResolverFallback(t *testing.T) {
	models := []local.Model{{Kind: local.LLM, ID: "deepseek", Name: "DeepSeek"}, {Kind: local.LLM, ID: "ollama", Name: "Ollama"}}
	for _, tc := range []struct {
		name               string
		kind               store.Kind
		main, fallback     string
		broken             string
		wantMain, wantBack string
	}{
		{"translate", store.KindTranslate, "deepseek", "ollama", "", "deepseek", "ollama"},
		{"automatic", store.KindTranslate, "", "ollama", "", "deepseek", "ollama"},
		{"none", store.KindTranslate, "deepseek", "", "", "deepseek", ""},
		{"the same model", store.KindTranslate, "", "deepseek", "", "deepseek", ""},
		{"not installed", store.KindTranslate, "deepseek", "gone", "", "deepseek", ""},
		{"rewrite has none", store.KindRewrite, "deepseek", "ollama", "", "deepseek", ""},
		{"the model does not open", store.KindTranslate, "deepseek", "ollama", "deepseek", "ollama", ""},
		{"the fallback does not open", store.KindTranslate, "deepseek", "ollama", "ollama", "deepseek", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := settings.Defaults()
			s.Features.Translate.LLM, s.Features.Translate.Fallback = tc.main, tc.fallback
			s.Features.Rewrite.LLM = tc.main
			svc, err := resolver(llmShelf{models: models, broken: tc.broken})(context.Background(), tc.kind, s, true)
			if err != nil {
				t.Fatal(err)
			}
			if svc.LLMInfo.ID != tc.wantMain || svc.FallbackInfo.ID != tc.wantBack || (svc.LLM != nil) != (tc.wantMain != "") || (svc.Fallback != nil) != (tc.wantBack != "") {
				t.Errorf("model %q, fallback %q; want %q, %q", svc.LLMInfo.ID, svc.FallbackInfo.ID, tc.wantMain, tc.wantBack)
			}
		})
	}
}

// TestResolverSwitch: with Models.LLMSwitch every feature falls back to
// the next model that opens, after Translate's own fallback model.
func TestResolverSwitch(t *testing.T) {
	// deepseek and openai are external APIs; custom (a loopback setup),
	// ollama and lmstudio are servers on this Mac.
	models := []local.Model{{Kind: local.LLM, ID: "deepseek"}, {Kind: local.LLM, ID: "openai"}, {Kind: local.LLM, ID: "custom"}, {Kind: local.LLM, ID: "ollama"}, {Kind: local.LLM, ID: "lmstudio"}}
	for _, tc := range []struct {
		name               string
		kind               store.Kind
		on                 bool
		fallback, broken   string
		wantMain, wantBack string
	}{
		{"off", store.KindRewrite, false, "", "", "deepseek", ""},
		{"rewrite uses the next configured API", store.KindRewrite, true, "", "", "deepseek", "openai"},
		{"transcribe uses the next configured API", store.KindTranscribe, true, "", "", "deepseek", "openai"},
		{"the next one does not open", store.KindRewrite, true, "", "openai", "deepseek", "custom"},
		{"the model does not open", store.KindRewrite, true, "", "deepseek", "openai", ""},
		{"translate's own external fallback first", store.KindTranslate, true, "openai", "", "deepseek", "openai"},
		{"translate's fallback does not open", store.KindTranslate, true, "openai", "openai", "deepseek", "custom"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := settings.Defaults()
			s.Providers.LLM = []settings.Provider{{ID: "custom", Endpoint: "http://127.0.0.1:8080/v1", Model: "m"}}
			s.Models.LLMSwitch = tc.on
			s.Features.Transcribe.Enhance = true
			s.Features.Transcribe.LLM, s.Features.Translate.LLM, s.Features.Rewrite.LLM = "deepseek", "deepseek", "deepseek"
			s.Features.Translate.Fallback = tc.fallback
			svc, err := resolver(llmShelf{models: models, broken: tc.broken})(context.Background(), tc.kind, s, false)
			if err != nil {
				t.Fatal(err)
			}
			if svc.LLMInfo.ID != tc.wantMain || svc.FallbackInfo.ID != tc.wantBack || (svc.Fallback != nil) != (tc.wantBack != "") {
				t.Errorf("model %q, fallback %q; want %q, %q", svc.LLMInfo.ID, svc.FallbackInfo.ID, tc.wantMain, tc.wantBack)
			}
		})
	}
}

// TestResolverSwitchUsesRemoteAPI: with no local server after the chosen
// model, the switch uses the next configured external API.
func TestResolverSwitchUsesRemoteAPI(t *testing.T) {
	models := []local.Model{{Kind: local.LLM, ID: "ollama"}, {Kind: local.LLM, ID: "deepseek"}, {Kind: local.LLM, ID: "openai"}}
	s := settings.Defaults()
	s.Models.LLMSwitch = true
	s.Features.Transcribe.Enhance = true
	s.Features.Transcribe.LLM, s.Features.Rewrite.LLM = "ollama", "deepseek"
	svc, err := resolver(llmShelf{models: models})(context.Background(), store.KindTranscribe, s, false)
	if err != nil {
		t.Fatal(err)
	}
	if svc.LLMInfo.ID != "ollama" || svc.FallbackInfo.ID != "deepseek" || svc.Fallback == nil {
		t.Errorf("model %q, fallback %q; want ollama and deepseek", svc.LLMInfo.ID, svc.FallbackInfo.ID)
	}
}

// TestResolverKeepsAnUnavailableChoiceClosed: a feature whose chosen model
// is not ready gets no other model, even if the opener substitutes one.
func TestResolverKeepsAnUnavailableChoiceClosed(t *testing.T) {
	models := []local.Model{{Kind: local.LLM, ID: "deepseek"}, {Kind: local.LLM, ID: "ollama"}}
	for _, kind := range []store.Kind{store.KindTranscribe, store.KindTranslate, store.KindRewrite} {
		t.Run(string(kind), func(t *testing.T) {
			s := settings.Defaults()
			s.Features.Transcribe.Enhance = true
			s.Features.Transcribe.LLM = "gone"
			s.Features.Translate.LLM = "gone"
			s.Features.Rewrite.LLM = "gone"
			svc, err := resolver(llmShelf{models: models})(context.Background(), kind, s, false)
			if err != nil {
				t.Fatal(err)
			}
			if svc.LLM != nil || svc.LLMInfo.ID != "" || svc.Fallback != nil {
				t.Errorf("unavailable choice opened %q with fallback %q", svc.LLMInfo.ID, svc.FallbackInfo.ID)
			}
		})
	}

	t.Run("translate uses only its explicit fallback", func(t *testing.T) {
		s := settings.Defaults()
		s.Features.Translate.LLM = "gone"
		s.Features.Translate.Fallback = "ollama"
		svc, err := resolver(llmShelf{models: models})(context.Background(), store.KindTranslate, s, false)
		if err != nil {
			t.Fatal(err)
		}
		if svc.LLMInfo.ID != "ollama" || svc.Fallback != nil {
			t.Errorf("model %q, fallback %q; want only the explicit fallback", svc.LLMInfo.ID, svc.FallbackInfo.ID)
		}
	})

	t.Run("an opener cannot substitute another model", func(t *testing.T) {
		s := settings.Defaults()
		s.Features.Rewrite.LLM = "ollama"
		svc, err := resolver(llmShelf{models: models, substitute: true})(context.Background(), store.KindRewrite, s, false)
		if err != nil {
			t.Fatal(err)
		}
		if svc.LLM != nil || svc.LLMInfo.ID != "" {
			t.Errorf("opener substituted %q for the chosen model", svc.LLMInfo.ID)
		}
	})

	t.Run("a fallback opener cannot substitute another model", func(t *testing.T) {
		s := settings.Defaults()
		s.Features.Translate.LLM = "deepseek"
		s.Features.Translate.Fallback = "ollama"
		svc, err := resolver(llmShelf{models: models, substitute: true})(context.Background(), store.KindTranslate, s, false)
		if err != nil {
			t.Fatal(err)
		}
		if svc.LLMInfo.ID != "deepseek" || svc.Fallback != nil || svc.FallbackInfo.ID != "" {
			t.Errorf("model %q, fallback %q; want no substituted fallback", svc.LLMInfo.ID, svc.FallbackInfo.ID)
		}
	})
}

// speechShelf is llmShelf with a speech model that counts its openings.
type speechShelf struct {
	llmShelf
	opened *int
}

func (f speechShelf) ASR(context.Context, string) (asr.Provider, local.Model, error) {
	*f.opened++
	return nil, local.Model{Kind: local.ASR, ID: "sensevoice"}, nil
}

// TestResolverWithoutSpeech: a session that hears nothing (a selection
// to translate) does not open the speech model, which may have to load
// again (#3838), yet gets its language model and fallback.
func TestResolverWithoutSpeech(t *testing.T) {
	models := []local.Model{{Kind: local.LLM, ID: "deepseek"}, {Kind: local.LLM, ID: "ollama"}}
	s := settings.Defaults()
	s.Features.Translate.LLM, s.Features.Translate.Fallback = "deepseek", "ollama"
	for _, speech := range []bool{false, true} {
		opened := 0
		svc, err := resolver(speechShelf{llmShelf{models: models}, &opened})(context.Background(), store.KindTranslate, s, speech)
		if err != nil {
			t.Fatal(err)
		}
		if want := map[bool]int{false: 0, true: 1}[speech]; opened != want {
			t.Errorf("speech %v: the speech model opened %d times; want %d", speech, opened, want)
		}
		if svc.LLMInfo.ID != "deepseek" || svc.FallbackInfo.ID != "ollama" {
			t.Errorf("speech %v: model %q, fallback %q", speech, svc.LLMInfo.ID, svc.FallbackInfo.ID)
		}
	}
}

type splitResolverServices struct {
	models       []local.Model
	speechModels []local.Model
	asrCalls     int
	asrInstalled int
	llmCalls     []string
	installed    int
}

func (s *splitResolverServices) Installed(kind local.Kind) []local.Model {
	if kind == local.ASR {
		s.asrInstalled++
		return s.speechModels
	}
	if kind == local.LLM {
		s.installed++
		return s.models
	}
	return nil
}

func (s *splitResolverServices) ASR(_ context.Context, id string) (asr.Provider, local.Model, error) {
	s.asrCalls++
	return nil, local.Model{Kind: local.ASR, ID: id, Name: "Fake speech"}, nil
}

func (s *splitResolverServices) LLM(_ context.Context, id string) (local.Chat, local.Model, error) {
	s.llmCalls = append(s.llmCalls, id)
	m, _ := local.Choose(s.models, id)
	return &llm.Client{Backend: &fakeChat{}}, m, nil
}

func TestSessionResolversSplitSpeechAndCleanupProviderWork(t *testing.T) {
	shelf := &splitResolverServices{models: []local.Model{
		{Kind: local.LLM, ID: "deepseek", Name: "DeepSeek"},
		{Kind: local.LLM, ID: "ollama", Name: "Ollama"},
	}}
	_, resolveASR, resolveLLM := sessionResolvers(shelf)
	s := settings.Defaults()
	s.Features.Transcribe.ASR = "sensevoice"
	s.Features.Transcribe.Enhance = true
	s.Features.Transcribe.LLM = "deepseek"

	voice := resolveASR(context.Background(), store.KindTranscribe, s)
	if voice.Err != nil || voice.ASRInfo.ID != "sensevoice" || shelf.asrCalls != 1 || shelf.installed != 0 || len(shelf.llmCalls) != 0 {
		t.Fatalf("ASR readiness %+v, shelf %+v", voice, shelf)
	}

	s.Features.Translate.Fallback = "ollama"
	cleanup := resolveLLM(context.Background(), store.KindTranslate, s)
	if cleanup.Outcome != session.LLMAvailable || cleanup.LLMInfo.ID != "deepseek" || cleanup.FallbackInfo.ID != "ollama" ||
		shelf.asrCalls != 1 || shelf.installed != 1 || len(shelf.llmCalls) != 2 || shelf.llmCalls[0] != "deepseek" || shelf.llmCalls[1] != "ollama" {
		t.Fatalf("LLM readiness %+v, shelf %+v", cleanup, shelf)
	}

	s.Features.Transcribe.Enhance = false
	notRequested := resolveLLM(context.Background(), store.KindTranscribe, s)
	if notRequested.Outcome != session.LLMNotRequested || shelf.installed != 1 || len(shelf.llmCalls) != 2 {
		t.Fatalf("disabled Cleanup did provider work: %+v, shelf %+v", notRequested, shelf)
	}
}

func TestSessionResolversAutomaticSpeechSelectionInBothPaths(t *testing.T) {
	for _, tc := range []struct {
		name   string
		models []local.Model
		want   string
	}{
		{"prefer installed local speech model", []local.Model{
			{Kind: local.ASR, ID: "doubao"}, {Kind: local.ASR, ID: "asr.fast"},
		}, "asr.fast"},
		{"use remote when no local speech model exists", []local.Model{
			{Kind: local.ASR, ID: "doubao"},
		}, "doubao"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			shelf := &splitResolverServices{speechModels: tc.models}
			resolve, resolveASR, _ := sessionResolvers(shelf)
			prefs := settings.Defaults()
			prefs.General.MainLanguage = "en"
			prefs.Features.Transcribe.ASR = ""
			prefs.Features.Transcribe.Enhance = false

			voice := resolveASR(context.Background(), store.KindTranscribe, prefs)
			if voice.Err != nil || voice.ASRInfo.ID != tc.want {
				t.Fatalf("split ASR readiness %+v, want %q", voice, tc.want)
			}
			combined, err := resolve(context.Background(), store.KindTranscribe, prefs, true)
			if err != nil || combined.ASRInfo.ID != tc.want {
				t.Fatalf("combined services %+v, error %v, want ASR %q", combined, err, tc.want)
			}
			if shelf.asrCalls != 2 || shelf.asrInstalled != 2 {
				t.Fatalf("automatic speech resolution opened %d models after %d installed-list reads", shelf.asrCalls, shelf.asrInstalled)
			}
		})
	}
}

// TestReturnFinishQueuedStateChange: a Return the helper still reports as
// Finish from the old configuration (its new one is on its way) stops
// nothing once the setting is off or the recording is a note's; another
// feature's recording it stops, as Return finishes every feature's.
func TestReturnFinishQueuedStateChange(t *testing.T) {
	a := &app{sess: session.Snapshot{State: session.Recording, Kind: store.KindTranscribe}}
	a.prefs = settings.Defaults()
	a.prefs.Features.ReturnFinishes = true
	cfg := a.hotkeyPlan().Configure(true)
	if !slices.ContainsFunc(cfg.Bindings, func(b proto.HotkeyBinding) bool { return b.ID == "finish" }) {
		t.Fatal("finish was not configured")
	}
	e := proto.HotkeyEventParams{Binding: "finish", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap}
	a.prefs.Features.ReturnFinishes = false
	if d := hotkey.Route(e, a.hotkeyPhase(), a.sess.HoldBinding, a.strictFeature(), a.returnFinishes()); d.Action != hotkey.None {
		t.Errorf("opt-out event stopped the session: %+v", d)
	}
	a.sess.Kind = store.KindTranslate
	a.prefs.Features.ReturnFinishes = true
	if d := hotkey.Route(e, a.hotkeyPhase(), a.sess.HoldBinding, a.strictFeature(), a.returnFinishes()); d.Action != hotkey.Stop {
		t.Errorf("Return did not stop a Translate recording: %+v", d)
	}
	a.sess.Kind = store.KindTranscribe
	a.sess.Note = true
	if d := hotkey.Route(e, a.hotkeyPhase(), a.sess.HoldBinding, a.strictFeature(), a.returnFinishes()); d.Action != hotkey.None {
		t.Errorf("event from the old Transcribe configuration stopped a note dictation: %+v", d)
	}
}

// TestReturnFinishPlanScope: the helper gets Return for a Transcribe,
// Translate or Rewrite recording with Settings → Shortcuts' switch on,
// never for a note or idle work.
// With Paste last on Return, its tap routes to Stop in the same cases and
// nowhere else: opted out, or another feature's session, Return waits.
func TestReturnFinishPlanScope(t *testing.T) {
	for _, tc := range []struct {
		name  string
		state session.State
		kind  store.Kind
		note  bool
		on    bool
		want  bool
	}{
		{name: "Transcribe recording", state: session.Recording, kind: store.KindTranscribe, on: true, want: true},
		{name: "setting off", state: session.Recording, kind: store.KindTranscribe, want: false},
		{name: "idle", state: session.Idle, kind: store.KindTranscribe, on: true, want: false},
		{name: "recognizing", state: session.Recognizing, kind: store.KindTranscribe, on: true, want: false},
		{name: "Translate", state: session.Recording, kind: store.KindTranslate, on: true, want: true},
		{name: "Rewrite", state: session.Recording, kind: store.KindRewrite, on: true, want: true},
		{name: "Translate, setting off", state: session.Recording, kind: store.KindTranslate, want: false},
		{name: "note", state: session.Recording, kind: store.KindTranscribe, note: true, on: true, want: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := &app{sess: session.Snapshot{State: tc.state, Kind: tc.kind, Note: tc.note}}
			a.prefs = settings.Defaults()
			a.prefs.Features.ReturnFinishes = tc.on
			cfg := a.hotkeyPlan().Configure(tc.state.Live())
			got := slices.ContainsFunc(cfg.Bindings, func(b proto.HotkeyBinding) bool { return b.ID == "finish" })
			if got != tc.want {
				t.Errorf("Return bound %v, want %v: %+v", got, tc.want, cfg.Bindings)
			}
			// With Paste last on Return, Build drops Finish for it; its tap
			// must route to Stop in the same cases and nowhere else.
			a.prefs.Features.PasteLast = settings.Hotkey{Keys: "Return"}
			e := proto.HotkeyEventParams{Binding: hotkey.PasteLast, Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap}
			d := hotkey.Route(e, a.hotkeyPhase(), a.sess.HoldBinding, a.strictFeature(), a.returnFinishes())
			if stopped := d.Action == hotkey.Stop; stopped != tc.want {
				t.Errorf("paste last on Return stops %v, want %v: %+v", stopped, tc.want, d)
			}
		})
	}
}

// TestResolverFallbackStopsWhenCancelled: the next model on the order
// opens with the caller's context, so a cancelled session opens none.
func TestResolverFallbackStopsWhenCancelled(t *testing.T) {
	models := []local.Model{{Kind: local.LLM, ID: "deepseek"}, {Kind: local.LLM, ID: "openai"}, {Kind: local.LLM, ID: "lmstudio"}}
	s := settings.Defaults()
	s.Models.LLMSwitch = true
	s.Features.Rewrite.LLM = "deepseek"
	svc, err := resolver(ctxShelf{llmShelf{models: models}})(context.Background(), store.KindRewrite, s, false)
	if err != nil || svc.NextFallback == nil {
		t.Fatalf("resolve: %v, next fallback %v", err, svc.NextFallback != nil)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if llm, info := svc.NextFallback(ctx); llm != nil {
		t.Errorf("opened %s after the session was cancelled", info.ID)
	}
}

// ctxShelf fails to open a model once the context has ended, as a model
// server start does.
type ctxShelf struct{ llmShelf }

func (f ctxShelf) LLM(ctx context.Context, id string) (local.Chat, local.Model, error) {
	if err := ctx.Err(); err != nil {
		return nil, local.Model{}, err
	}
	return f.llmShelf.LLM(ctx, id)
}

// TestResolverSwitchOrder: Switch models when one fails tries the models
// in Models.LLMOrder first, then the rest in their own order, and opens
// each only when the one before it has failed.
func TestResolverSwitchOrder(t *testing.T) {
	models := []local.Model{{Kind: local.LLM, ID: "deepseek"}, {Kind: local.LLM, ID: "openai"}, {Kind: local.LLM, ID: "ollama"}, {Kind: local.LLM, ID: "lmstudio"}}
	s := settings.Defaults()
	s.Models.LLMSwitch = true
	s.Models.LLMOrder = []string{"lmstudio", "ollama"}
	s.Features.Rewrite.LLM = "deepseek"
	svc, err := resolver(llmShelf{models: models, broken: "ollama"})(context.Background(), store.KindRewrite, s, false)
	if err != nil {
		t.Fatal(err)
	}
	got := []string{svc.LLMInfo.ID, svc.FallbackInfo.ID}
	for svc.NextFallback != nil {
		llm, info := svc.NextFallback(context.Background())
		if llm == nil {
			break
		}
		got = append(got, info.ID)
	}
	if want := []string{"deepseek", "lmstudio", "openai"}; !slices.Equal(got, want) {
		t.Errorf("tried %v, want %v (ollama does not open)", got, want)
	}
}

func TestMovedOrder(t *testing.T) {
	models := []local.Model{{ID: "a"}, {ID: "b"}, {ID: "c"}}
	for _, tc := range []struct {
		order []string
		id    string
		by    int
		want  []string
	}{
		{nil, "c", -1, []string{"a", "c", "b"}},
		{[]string{"c"}, "a", 1, []string{"c", "b", "a"}},
		{nil, "a", -1, nil},
		{nil, "c", 1, nil},
		{nil, "gone", 1, nil},
		{nil, "c", -2, []string{"c", "a", "b"}}, // a drag past two rows
		{nil, "a", 2, []string{"b", "c", "a"}},
	} {
		if got := movedOrder(models, tc.order, tc.id, tc.by); !slices.Equal(got, tc.want) {
			t.Errorf("move %s by %d in %v: %v, want %v", tc.id, tc.by, tc.order, got, tc.want)
		}
	}
	state := buildRemotePageViewState(i18n.NewTranslator("en"), remotePageStateInput{Switch: true, Models: models, Order: []string{"b"}})
	if len(state.Order) != 3 || state.Order[0].ID != "b" || state.Order[0].Up || !state.Order[0].Down || state.Order[2].Down {
		t.Errorf("order rows %+v", state.Order)
	}
	if off := buildRemotePageViewState(i18n.NewTranslator("en"), remotePageStateInput{Switch: false, Models: models}); off.Order != nil {
		t.Errorf("rows with the switch off: %+v", off.Order)
	}
}

// TestIdleStartAcceptedWhileDeactivateConfigureInFlight: right after a
// session ends, syncHotkeys sends active=false with a higher hotkeyGen. A
// Right Option tap decided by the helper just before that configure lands
// must still start a new recording while idle, instead of being dropped.
func TestIdleStartAcceptedWhileDeactivateConfigureInFlight(t *testing.T) {
	set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
	ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
	a := newSessionApp(t, ev, set, keys)
	a.pump("first recording", func() bool { return a.sess.State == session.Recording })
	s1 := a.sess.ID
	genDuringS1 := a.hotkeyGen
	a.stopSession()
	a.pump("first session ended", func() bool { return a.sess.State.Ended() })
	if a.hotkeyGen <= genDuringS1 {
		t.Fatalf("expected hotkeyGen to advance on session end: got %d, was %d", a.hotkeyGen, genDuringS1)
	}
	// Helper fires transcribe/0 tagged with genDuringS1 before active=false arrives.
	a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: genDuringS1})
	a.pump("second recording", func() bool { return a.sess.State == session.Recording && a.sess.ID != s1 })
}

// TestIdleStartRejectedAfterBindingChangeOrKeyRecording: changing a feature's
// shortcut binding or pausing shortcuts while recording a key bumps
// hotkeyBindingsGen so a stale idle start event from an older configuration
// is still dropped.
func TestIdleStartRejectedAfterBindingChangeOrKeyRecording(t *testing.T) {
	t.Run("binding change", func(t *testing.T) {
		set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
		ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
		a := newSessionApp(t, ev, set, keys)
		a.pump("first recording", func() bool { return a.sess.State == session.Recording })
		s1 := a.sess.ID
		a.stopSession()
		a.pump("first session ended", func() bool { return a.sess.State.Ended() })

		genBefore := a.hotkeyGen
		a.prefs.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Option+Space", Trigger: settings.TriggerTap}}
		a.syncHotkeys()
		if a.hotkeyBindingsGen <= genBefore {
			t.Fatalf("binding change did not bump hotkeyBindingsGen: got %d, was %d", a.hotkeyBindingsGen, genBefore)
		}

		// Stale event tagged with the generation before the binding change is dropped.
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: genBefore})
		a.drain(250 * time.Millisecond)
		if a.sess.State.Live() || a.sess.ID != s1 {
			t.Fatalf("stale start event after binding change started a session: %+v", a.sess)
		}

		// Current generation still starts a new recording.
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: a.hotkeyGen})
		a.pump("second recording", func() bool { return a.sess.State == session.Recording && a.sess.ID != s1 })
	})

	t.Run("keysListening pause", func(t *testing.T) {
		set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
		ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
		a := newSessionApp(t, ev, set, keys)
		a.pump("first recording", func() bool { return a.sess.State == session.Recording })
		s1 := a.sess.ID
		a.stopSession()
		a.pump("first session ended", func() bool { return a.sess.State.Ended() })

		genBefore := a.hotkeyGen
		a.keysListening = true
		a.syncHotkeys()
		if a.hotkeyBindingsGen <= genBefore {
			t.Fatalf("keysListening pause did not bump hotkeyBindingsGen: got %d, was %d", a.hotkeyBindingsGen, genBefore)
		}

		// Rejected while listening for a shortcut key.
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: genBefore})
		a.drain(250 * time.Millisecond)
		if a.sess.State.Live() || a.sess.ID != s1 {
			t.Fatalf("stale start event while keysListening started a session: %+v", a.sess)
		}

		// Still rejected after leaving key-recording mode because hotkeyBindingsGen advanced.
		a.keysListening = false
		a.syncHotkeys()
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: genBefore})
		a.drain(250 * time.Millisecond)
		if a.sess.State.Live() || a.sess.ID != s1 {
			t.Fatalf("stale start event from before keysListening started a session: %+v", a.sess)
		}

		// Current generation starts normally once key recording ends.
		a.hotkeyFired(proto.HotkeyEventParams{Binding: "transcribe/0", Phase: proto.PhaseTrigger, Behavior: proto.BehaviorTap, Generation: a.hotkeyGen})
		a.pump("second recording", func() bool { return a.sess.State == session.Recording && a.sess.ID != s1 })
	})
}
