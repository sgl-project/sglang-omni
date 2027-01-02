def edit(p,rs):
    s=open(p).read()
    for a,b in rs:
        assert s.count(a)==1,(p,s.count(a),a); s=s.replace(a,b)
    open(p,'w').write(s)
edit('internal/session/headstart_test.go',[('''func TestHeadStartLateCandidateAfterCapture''','''// TestHeadStartPunctuation: with Transcribe.CleanAskOnPunctuation on, a Final
// with other punctuation than the text asked about is asked about again.
func TestHeadStartPunctuation(t *testing.T) {
	const live, final, early = "我不同意。他去", "我不同意他去", "我不同意。他去。"
	for _, on := range []bool{false, true} {
		t.Run(fmt.Sprint(on), func(t *testing.T) {
			model := newControlledLiveLLM(false)
			t.Cleanup(model.close)
			h := newHeadSession(t, &fakeStreamer{partials: []string{live}, final: final}, model, func(_ *headSession, s *settings.Settings) {
				s.Features.Transcribe.CleanAskOnPunctuation = on
			})
			h.pause()
			call := waitLiveCall(t, model, "a request at the pause")
			h.m.Stop(h.id)
			want, asks := early, 1
			if on {
				fresh := waitLiveCall(t, model, "the Final's request")
				want, asks = "我不同意他去。", 2
				fresh.complete(t, want, nil)
			} else {
				call.complete(t, early, nil)
			}
			if end := h.rec.wait(t); end.Result != want || end.Problem != nil {
				t.Errorf("result %q, problem %+v, want %q", end.Result, end.Problem, want)
			}
			if n := model.requestCount(); n != asks {
				t.Errorf("%d requests, want %d", n, asks)
			}
		})
	}
}

func TestHeadStartLateCandidateAfterCapture''')])
s=open('internal/session/headstart_test.go').read()
if '\t"fmt"\n' not in s:
    s=s.replace('\t"errors"\n','\t"errors"\n\t"fmt"\n'); open('internal/session/headstart_test.go','w').write(s)
edit('app/feature_view_state.go',[('''			When:      featureCleanWhen(translator, input.Settings.Features.Transcribe.CleanWhen()),
''','''			When:      featureCleanWhen(translator, input.Settings.Features.Transcribe.CleanWhen()),
			Recheck:   input.Settings.Features.Transcribe.CleanAskOnPunctuation,
''')])
edit('app/feature_models.go',[('''	cleanup, structure, when := state.Cleanup, state.Structure, state.When.Value
''','''	cleanup, structure, when := state.Cleanup, state.Structure, state.When.Value
	recheck := state.Recheck
'''),('''		})
	settingRow(c, "tr-cleanup",''','''		})
	// It is about the early answers, which only Fastest takes.
	if len(state.When.Options) > 0 && when == state.When.Options[0].Label {
		title := i18n.T("Ask again when punctuation changes")
		settingRow(c, "tr-recheck", title,
			i18n.T("For fewer wrong commas and full stops. If the final text is punctuated differently from what was heard at a pause, it is sent again, and the result comes a little later."), func() {
				if toggle(c.Key("tr-recheck-switch"), &recheck).Label(title).Changed() {
					actions.setFeatureCleanRecheck(recheck)
				}
			})
	}
	settingRow(c, "tr-cleanup",''')])
edit('app/feature_actions.go',[('''	setFeatureCleanWhen(when string) // a settings.Clean* value
''','''	setFeatureCleanWhen(when string) // a settings.Clean* value
	setFeatureCleanRecheck(on bool)
''')])
edit('app/feature_model_controller.go',[('''func (a *app) setFeatureEndWord(''','''func (a *app) setFeatureCleanRecheck(on bool) {
	a.updateSettings(func(settings *settings.Settings) { settings.Features.Transcribe.CleanAskOnPunctuation = on })
}

func (a *app) setFeatureEndWord(''')])
edit('app/feature_demo.go',[('''func (host *meetingDemoHost) setFeatureCleanWhen(''','''func (host *meetingDemoHost) setFeatureCleanRecheck(on bool) {
	host.record("setFeatureCleanRecheck %t", on)
}

func (host *meetingDemoHost) setFeatureCleanWhen(''')])
edit('app/lab_view_state.go',[('''			add(now.Transcribe.Structure, feature, "structure",''','''			add(now.Transcribe.CleanAskOnPunctuation, feature, "recheck", "/settings/transcribe", translator.T("Ask again when punctuation changes"), onOff(true))
			add(now.Transcribe.Structure, feature, "structure",'''),('''	case "structure":
		s.Features.Transcribe.Structure = false
''','''	case "structure":
		s.Features.Transcribe.Structure = false
	case "recheck":
		s.Features.Transcribe.CleanAskOnPunctuation = false
''')])
import re,glob
s=open('app/feature_view_state.go').read()
m=re.search(r'type featureCleanupViewState struct \{.*?\n\}',s,re.S)
if m:
    s=s[:m.end()-2]+'\n\tRecheck bool'+s[m.end()-2:]; open('app/feature_view_state.go','w').write(s)
else:
    import subprocess; print(subprocess.run('grep -n -A8 "type featureCleanupViewState" app/*.go',shell=True,capture_output=True,text=True).stdout)
