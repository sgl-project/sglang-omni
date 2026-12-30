package main

import (
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
)

func TestSessionDemoRejectsInvalidCardFixture(t *testing.T) {
	for _, test := range []struct {
		name string
		card sessionCardViewState
		want string
	}{
		{name: "size step", card: sessionCardViewState{SizeStep: 99}, want: "size step 99"},
		{name: "live count", card: sessionCardViewState{LiveCount: 3}, want: "live count 3"},
	} {
		t.Run(test.name, func(t *testing.T) {
			fixture := meetingFixtureState{Name: "invalid", Kind: "session-overlay", Session: &sessionOverlayViewState{Card: &test.card}, SessionUI: &sessionOverlayFixtureUI{}}
			data, err := json.Marshal(fixture)
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "invalid.json")
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := readMeetingDemoFixture(path); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("invalid fixture error %v, want text %q", err, test.want)
			}
		})
	}
}

func TestSessionDemoImageInputGetsFixturePreview(t *testing.T) {
	host := &meetingDemoHost{}
	host.resetSessionFixture(meetingFixtureState{Kind: "session-overlay", Session: &sessionOverlayViewState{Card: &sessionCardViewState{
		Inputs: []sessionCardInput{{Label: "draft.png", Width: 20, Height: 10, Image: true}},
	}}, SessionUI: &sessionOverlayFixtureUI{}})
	if len(host.sessionUI.cardPreviews) != 1 || host.sessionUI.cardPreviews[0].Image == nil {
		t.Fatalf("image input lost its fixture preview: %+v", host.sessionUI.cardPreviews)
	}
	if got := host.sessionUI.cardPreviews[0]; got.Width != 20 || got.Height != 10 {
		t.Fatalf("fixture dimensions %d × %d", got.Width, got.Height)
	}
}

func newSessionDemoActionTester(t *testing.T, host *meetingDemoHost) *ui.Tester {
	t.Helper()
	placement := host.sessionDemoPlacement()
	width := max(placement.width, layout.CardFillW(ovTestArea, 96)+2*layout.Pad)
	tester := ui.NewTester(func(context *ui.Context) { sessionDemoOverlayView(context, host) }, width, placement.height+ovLangMaxH+2*layout.Pad) // a menu opens under it
	tester.SetLocale(host.current().locale)
	tester.SetFontSmoothing(hudSmoothing)
	frames(tester)
	return tester
}

func TestAnswerCardMathRequestsPreview(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/card-rewrite")
	host.sessionState.Card.Blocks[0].Text = "$x^2$"
	newSessionDemoActionTester(t, host)
	if !slices.Contains(host.calls, `overlayTranscriptResult "$x^2$"`) {
		t.Fatalf("math answer did not ask for the transcript preview: %q", host.calls)
	}
}

// sessionDemoRow gives the fixture's card a session row of two sessions.
func sessionDemoRow(host *meetingDemoHost) {
	host.sessionState.Card.Sessions = []sessionChipViewState{{ID: 3, Title: "Goroutines", Current: true}, {ID: 7}}
}

type sessionDemoActionCase struct {
	name           string
	fixture        string
	setup          func(*meetingDemoHost) // changes the fixture's state before it is drawn
	methods        []string
	steps          []meetingDemoStep
	notice         bool
	bubble         bool
	disabledLabels []string
	want           []string
	check          func(*testing.T, *meetingDemoHost, *ui.Tester)
}

func sessionDemoActionCases() []sessionDemoActionCase {
	return []sessionDemoActionCase{
		{name: "skip", fixture: "en/card-short", setup: func(host *meetingDemoHost) {
			card := host.sessionState.Card
			card.Writing, card.Busy, card.CanUseTranscript = true, true, true
		}, methods: []string{"skipLLM"}, steps: steps("Use transcript"), want: []string{"skipLLM"}},
		{name: "cancel", fixture: "en/overlay-recording", methods: []string{"cancelSession"}, steps: steps("Cancel"), want: []string{"cancelSession"}},
		{name: "switch mode", fixture: "en/overlay-recording", setup: func(host *meetingDemoHost) { host.sessionState.Pill.CanSwitch = true },
			methods: []string{"switchNext"}, steps: steps("Switch mode"), want: []string{"switchNext"}},
		{name: "bar language", fixture: "en/overlay-recording", setup: func(host *meetingDemoHost) {
			host.sessionState.Pill.CanSwitch, host.sessionState.Pill.LangText = true, "→ Japanese"
			host.sessionSeed.LanguageMenu = &sessionMenuViewState{Kind: sessionMenuLanguage, Label: "Translate into",
				Options: []sessionMenuOption{{Language: "en", Label: "English"}, {Language: "ja", Label: "Japanese", Selected: true}}, SelectedIndex: 1}
		}, methods: []string{"togglePillLangMenu"}, steps: steps("→ Japanese", "English"), want: []string{"togglePillLangMenu", "chooseLanguage en"}},
		{name: "stop session", fixture: "en/card-follow-up-recording", methods: []string{"stopSession"}, steps: steps("Done"), want: []string{"stopSession"}},
		{name: "stop answer", fixture: "en/card-follow-up-writing", methods: []string{"stopLLM"}, steps: steps("Stop"), want: []string{"stopLLM"}},
		{name: "follow up", fixture: "en/card-short", methods: []string{"followUpAnswer"}, steps: steps("Ask about this"), want: []string{`followUpAnswer ""`}},
		{name: "retry", fixture: "en/card-failed", methods: []string{"retryAnswer"}, steps: steps("Try again"), want: []string{`retryAnswer ""`}},
		{name: "polish retry", fixture: "en/session-notice-chain-problem", setup: func(host *meetingDemoHost) {
			host.sessionState.Card.CanRetryPolish = true
		}, methods: []string{"retryPolish"}, steps: steps("Polish again"), want: []string{"retryPolish"}},
		{name: "task", fixture: "en/card-rewrite", methods: []string{"answerToTask", "toggleResultMenu"}, steps: steps("More", "Hand to DeepSeek Harness"), want: []string{"toggleResultMenu", "toggleResultMenu", "answerToTask"}},
		{name: "reset position", fixture: "en/card-short", methods: []string{"resetVoicePlace"}, steps: steps("More", "Reset position"), want: []string{"toggleResultMenu", "toggleResultMenu", "resetVoicePlace"}},
		{name: "add a word", fixture: "en/card-short", methods: []string{"addWordFromCard"}, steps: steps("More", "Add a word to Dictionary…"), want: []string{"toggleResultMenu", "toggleResultMenu", "addWordFromCard"}},
		{name: "save as note", fixture: "en/card-short", methods: []string{"saveAnswerNote"}, steps: steps("More", "Save as note"), want: []string{"toggleResultMenu", "toggleResultMenu", "saveAnswerNote"}},
		{name: "insert", fixture: "en/card-short", methods: []string{"insertAnswer"}, steps: steps("Insert"), want: []string{"insertAnswer"}},
		{name: "copy", fixture: "en/card-short", methods: []string{"copyAnswer"}, steps: steps("Copy"), want: []string{"copyAnswer"}, check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
			if !host.sessionState.Card.Copied {
				t.Fatal("copy did not update the local card")
			}
		}},
		{name: "close", fixture: "en/card-short", methods: []string{"closeAnswer"}, steps: steps("Close"), want: []string{"closeAnswer"}, check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
			if host.sessionState.Mode != ovHidden || host.sessionState.Card != nil {
				t.Fatal("close did not hide the local card")
			}
		}},
		{name: "session row", fixture: "en/card-short", setup: sessionDemoRow, methods: []string{"switchSession", "newSession", "deleteSession", "askClearSessions"},
			steps: steps("Session 2", "New session", "Delete session 1", "More", "Clear all sessions…"), want: []string{"switchSession 7", "newSession", "deleteSession 3", "toggleResultMenu", "toggleResultMenu", "askClearSessions"}},
		{name: "session add menu", fixture: "en/card-short", setup: func(host *meetingDemoHost) {
			sessionDemoRow(host)
			host.sessionState.Card.Sessions[0].CanNewTask = true
		}, methods: []string{"newRewriteSession", "newTaskSession"}, steps: steps("New session", "New rewrite", "New session", "New task"), want: []string{"newRewriteSession", "newTaskSession"}},
		{name: "task session", fixture: "en/card-short", setup: func(host *meetingDemoHost) {
			host.sessionState.Card.Sessions = []sessionChipViewState{{ID: 3, Current: true}, {Task: true, TaskID: "weekly", Title: "Report"}}
		}, check: func(t *testing.T, _ *meetingDemoHost, tester *ui.Tester) {
			if _, ok := tester.Find("Clear all sessions…"); ok {
				t.Fatal("a task counted as a second conversation")
			}
		}, methods: []string{"switchTaskSession"}, steps: steps("Session 2"), want: []string{"switchTaskSession weekly"}},
		{name: "only session", fixture: "en/card-short", setup: func(host *meetingDemoHost) {
			host.sessionState.Card.Sessions = []sessionChipViewState{{ID: 3, Current: true}}
		}, methods: []string{"deleteSession"}, steps: steps("Delete session 1"), want: []string{"deleteSession 3"}}, // the only session closes too
		{name: "session row scrolls", fixture: "en/card-short", setup: func(host *meetingDemoHost) {
			chips := []sessionChipViewState{{ID: 1, Title: "First"}}
			for id := 2; id <= 30; id++ {
				chips = append(chips, sessionChipViewState{ID: id, Current: id == 20})
			}
			host.sessionState.Card.Sessions = chips
		}, check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
			// The current session came into view, which put the first out of it.
			frames(tester)
			if _, ok := tester.Find("Clear all sessions…"); ok {
				t.Fatal("clear belongs in More")
			}
			now, ok := tester.Find("20 New session")
			first, _ := tester.Find("1 First")
			if !ok || now.W == 0 || first.W != 0 {
				t.Fatalf("session 20 at %v (%v), session 1 at %v", now, ok, first)
			}
			// The row scrolls back to the first session and stays there.
			tester.Scroll(now.X, now.Y+now.H/2, -100000, 0)
			frames(tester)
			if first, ok = tester.Find("1 First"); !ok || first.W == 0 {
				t.Fatalf("after scrolling back, session 1 at %v (%v)", first, ok)
			}
		}},
		{name: "session rename", fixture: "en/card-short", setup: sessionDemoRow, methods: []string{"renameSession", "nameSession"},
			check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
				// A double click on the current session, a new title, Return.
				if _, ok := tester.Find("2 New session"); !ok {
					t.Fatalf("the untitled session is not named New session (%q)", tester.Texts())
				}
				box, ok := tester.Find("1 Goroutines")
				if !ok {
					t.Fatalf("no session chip (controls %q)", tester.AccessLabels())
				}
				x, y := box.X+box.W/2, box.Y+box.H/2
				tester.ClickAt(x, y)
				tester.ClickAt(x, y)
				frames(tester)
				// The field starts empty: typing needs no clearing first.
				tester.Type("Go notes")
				tester.Key(0, ui.KeyEnter)
				frames(tester)
				if want := []string{"renameSession 3", `nameSession 3 "Go notes"`}; !slices.Equal(host.calls, want) {
					t.Fatalf("calls %q, want %q", host.calls, want)
				}
			}},
		{name: "notice models", fixture: "en/session-problem-no-asr", methods: []string{"noticeAction"}, notice: true, want: []string{"noticeAction models"}},
		{name: "notice language", fixture: "en/session-problem-no-llm", methods: []string{"noticeAction"}, notice: true, want: []string{"noticeAction language"}},
		{name: "notice permissions", fixture: "en/session-problem-microphone", methods: []string{"noticeAction"}, notice: true, want: []string{"noticeAction permissions"}},
		{name: "notice helper", fixture: "en/session-problem-helper", methods: []string{"noticeAction"}, notice: true, want: []string{"noticeAction helper"}},
		{name: "notice retry", fixture: "en/session-problem-asr-retry", methods: []string{"noticeAction"}, notice: true, want: []string{"noticeAction retry"}},
		{name: "notice sign in", fixture: "en/session-problem-llm-sign-in", methods: []string{"noticeAction"}, notice: true, want: []string{"noticeAction signin"}},
		{name: "notice usage", fixture: "en/session-problem-llm-usage", methods: []string{"noticeAction"}, notice: true, want: []string{"noticeAction usage"}},
		{name: "language open and choose", fixture: "en/card-short", methods: []string{"toggleLangMenu", "chooseLanguage"}, steps: steps("Translate into", "English"), want: []string{"toggleLangMenu", "chooseLanguage en"}, check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
			card := host.sessionState.Card
			if card.Language != "en" || card.LanguageLabel != "English" || host.sessionState.Menu != nil {
				t.Fatalf("language choice did not update and close the local menu: %+v", card)
			}
		}},
		{name: "card thinking open and choose", fixture: "en/card-thinking", methods: []string{"toggleThinkMenu", "chooseThinking"}, steps: steps("More", "Thinking level", "Default"), want: []string{"toggleResultMenu", "toggleResultMenu", "toggleThinkMenu", `chooseThinking "" "" 0`}, check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
			if host.sessionState.Card.Thinking != (sessionThinkingValue{}) || host.sessionState.Menu != nil {
				t.Fatal("thinking choice did not update and close the local menu")
			}
		}},
		{name: "open card thinking choose", fixture: "en/session-menu-card-thinking", methods: []string{"chooseThinking"}, steps: steps("Default"), want: []string{`chooseThinking "" "" 0`}},
		{name: "open pill thinking choose", fixture: "en/session-menu-pill-thinking", methods: []string{"chooseThinking"}, steps: steps("Default"), want: []string{`chooseThinking "" "" 0`}},
		{name: "source open", fixture: "en/overlay-translate-card-long", methods: []string{"toggleSource"}, steps: steps("From English · 196 characters"), want: []string{"toggleSource"}},
		{name: "quote open", fixture: "en/card-follow-up-selected-long", methods: []string{"toggleQuote"}, steps: steps("Show all"), want: []string{"toggleQuote 3"}, check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
			block := sessionDemoQuoteBlock(host, 3)
			if block == nil || !block.Open || block.Quote != block.FullQuote {
				t.Fatal("Show all did not expand the full local quote")
			}
		}},
		{name: "quote close", fixture: "en/card-follow-up-selected-open", methods: []string{"toggleQuote"}, steps: steps("Show less"), want: []string{"toggleQuote 3"}, check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
			block := sessionDemoQuoteBlock(host, 3)
			if block == nil || block.Open || !block.Cut || block.Quote == block.FullQuote {
				t.Fatal("Show less did not truncate the local quote")
			}
		}},
		{name: "resize from an edge", fixture: "en/card-short", methods: []string{"resizeCard", "endCardResize"}, check: func(t *testing.T, host *meetingDemoHost, tester *ui.Tester) {
			edge, ok := tester.Find("Resize the card")
			if !ok {
				t.Fatalf("no resize handle in %q", tester.AccessLabels())
			}
			x, y := edge.X+edge.W/2, edge.Y+edge.H/2
			tester.Press(x, y)
			tester.Move(x-20, y)
			frames(tester)
			tester.Release(x-20, y)
			frames(tester)
			if len(host.calls) < 2 || host.calls[0] != "resizeCard 1" || host.calls[len(host.calls)-1] != "endCardResize" {
				t.Fatalf("calls %q, want resizeCard 1 then endCardResize", host.calls)
			}
		}},
		{name: "disabled controls", fixture: "en/card-redo", disabledLabels: []string{"Insert", "Translate into"}},
	}
}

func TestSessionDemoActionControls(t *testing.T) {
	for _, test := range sessionDemoActionCases() {
		t.Run(test.name, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, test.fixture)
			original := host.current().state.Session.Card
			originalText := ""
			if original != nil && len(original.Blocks) > 0 {
				originalText = original.Blocks[0].Text
			}
			if test.setup != nil {
				test.setup(host)
			}
			tester := newSessionDemoActionTester(t, host)
			if test.notice {
				notice := host.sessionState.Notice
				if notice == nil {
					t.Fatal("notice fixture has no notice")
				}
				test.steps = steps(notice.Text + " · " + notice.ActionLabel)
			}
			for _, step := range test.steps {
				step.label = platformText(step.label)
				if err := tester.ClickControl(step.label); err != nil {
					t.Fatalf("%s: %v (controls %q)", step.label, err, tester.AccessLabels())
				}
				frames(tester)
			}
			for _, label := range test.disabledLabels {
				if err := tester.Click(label); err != nil {
					t.Fatalf("disabled %s: %v", label, err)
				}
				frames(tester)
			}
			if !slices.Equal(host.calls, test.want) {
				t.Fatalf("calls %q, want %q", host.calls, test.want)
			}
			if test.check != nil {
				test.check(t, host, tester)
			}
			if original != nil && len(original.Blocks) > 0 && original.Blocks[0].Text != originalText {
				t.Fatal("local action mutated the stored fixture")
			}
			if test.notice && host.sessionState.Mode != ovHidden {
				t.Fatal("notice action did not hide the local notice")
			}
		})
	}
}

func TestSessionDemoMenuChoicesSurviveReopen(t *testing.T) {
	for _, test := range []struct {
		name, fixture, kind, choose string
	}{
		{name: "language", fixture: "en/card-short", kind: sessionMenuLanguage, choose: "English"},
		{name: "card thinking", fixture: "en/card-thinking", kind: sessionMenuCardThinking, choose: "Default"},
	} {
		t.Run(test.name, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, test.fixture)
			tester := newSessionDemoActionTester(t, host)
			open := "Translate into"
			if test.kind != sessionMenuLanguage {
				open = "Thinking level"
				if test.kind == sessionMenuPillThinking {
					open = host.sessionState.Pill.ThinkingLabel
				}
			}
			for step := range 2 {
				if test.kind == sessionMenuCardThinking {
					if err := tester.ClickControl("More"); err != nil {
						t.Fatal(err)
					}
					frames(tester)
				}
				if err := tester.ClickControl(open); err != nil {
					t.Fatalf("open %s: %v", open, err)
				}
				frames(tester)
				if host.sessionState.Menu == nil {
					t.Fatal("menu did not open")
				}
				if step == 0 {
					if err := tester.ClickControl(test.choose); err != nil {
						t.Fatalf("choose %s: %v", test.choose, err)
					}
					frames(tester)
				}
				if test.kind == sessionMenuPillThinking {
					open = host.sessionState.Pill.ThinkingLabel
				}
			}
			menu := host.sessionState.Menu
			if menu == nil {
				t.Fatal("menu did not reopen")
			}
			selected := -1
			for index, option := range menu.Options {
				if !option.Selected {
					continue
				}
				if selected >= 0 {
					t.Fatal("multiple options selected after reopen")
				}
				selected = index
				if test.kind == sessionMenuLanguage && option.Language != "en" || test.kind != sessionMenuLanguage && option.Thinking != (sessionThinkingValue{}) {
					t.Fatalf("stale option after reopen: %+v", option)
				}
			}
			if selected < 0 || menu.SelectedIndex != selected {
				t.Fatalf("selection after reopen: index %d, selected %d", menu.SelectedIndex, selected)
			}
		})
	}
}

func sessionDemoQuoteBlock(host *meetingDemoHost, turn int) *sessionCardBlock {
	card := host.sessionState.Card
	if card == nil {
		return nil
	}
	for index := range card.Blocks {
		if card.Blocks[index].Turn == turn && card.Blocks[index].Kind == sessionCardBubble && card.Blocks[index].User {
			return &card.Blocks[index]
		}
	}
	return nil
}

func sessionOverlayContentSentinel(state sessionOverlayViewState) string {
	if state.Mode == ovHidden {
		return ""
	}
	if state.Menu != nil && state.Menu.Label != "" {
		return state.Menu.Label
	}
	if state.Notice != nil && state.Notice.Text != "" {
		return state.Notice.Text
	}
	if card := state.Card; card != nil {
		if card.Message != "" {
			return card.Message
		}
		for index := 0; index < sessionCardBlockCount(card); index++ {
			if block := sessionCardBlockAt(card, index); block.Text != "" {
				if block.Markdown { // drawn a paragraph per text element
					return strings.SplitN(block.Text, "\n\n", 2)[0]
				}
				return block.Text
			}
		}
		if card.Title != "" {
			return card.Title
		}
	}
	if state.Mode == ovWorking && state.Pill.WorkingLabel != "" {
		return state.Pill.WorkingLabel // the capsule shows only its word (spec 4.2)
	}
	if state.Pill.LiveText != "" {
		return state.Pill.LiveText
	}
	if state.Pill.Starting && state.Pill.WaitingLabel != "" {
		return state.Pill.WaitingLabel
	}
	if state.Pill.Title != "" {
		return state.Pill.Title
	}
	return state.Pill.WorkingLabel
}

func TestSessionDemoActionCoverage(t *testing.T) {
	syntax, err := parser.ParseFile(token.NewFileSet(), "app/session_overlay_state.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	required := map[string]bool{}
	for _, declaration := range syntax.Decls {
		general, ok := declaration.(*ast.GenDecl)
		if !ok || general.Tok != token.TYPE {
			continue
		}
		for _, specification := range general.Specs {
			typeSpecification := specification.(*ast.TypeSpec)
			if typeSpecification.Name.Name != "sessionOverlayActions" {
				continue
			}
			for _, method := range typeSpecification.Type.(*ast.InterfaceType).Methods.List {
				for _, name := range method.Names {
					required[name.Name] = true
				}
			}
		}
	}
	if len(required) == 0 {
		t.Fatal("sessionOverlayActions has no methods")
	}
	covered := map[string]bool{
		"overlayTranscriptResult": true, // TestAnswerCardMathRequestsPreview covers this automatic action.
		"cardHovered":             true, // TestCardHoverFromTheOverlayView covers this automatic action.
		"editAnswer":              true, // TestCardTextIsEditedInPlace covers the answer's field.
	}
	for _, test := range sessionDemoActionCases() {
		for _, method := range test.methods {
			covered[method] = true
		}
	}
	for method := range required {
		if !covered[method] {
			t.Errorf("no session demo control covers %s", method)
		}
	}
	for method := range covered {
		if !required[method] {
			t.Errorf("session demo coverage names unknown method %s", method)
		}
	}
}

// TestAnswerCardFadesWhatGoesOn: a text longer than the card fades into the
// face at its foot, without a scroll bar, until it is scrolled to its end.
func TestAnswerCardFadesWhatGoesOn(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/overlay-translate-card-long")
	block := &host.sessionState.Card.Blocks[0]
	block.Text = strings.TrimSpace(strings.Repeat("MMMMMMMMMMMMMMMMMMMMMMMMMMMM\n", 30))
	host.sessionState.Card.Frame.H = 300 // a size the user dragged: the body scrolls inside it
	tester := newSessionDemoActionTester(t, host)
	card := host.sessionDemoPlacement().overlay
	x, y := float32(card.X+card.Width/2), float32(card.Y+card.Height/2)
	tester.SetScale(1)
	// The darkest ink of the text's last 24 points, where a line always is.
	ink := func() int {
		tester.Move(x, y)
		frames(tester)
		img := tester.Image()
		const scale = float32(1)
		foot := float32(card.Y + card.Height - layout.Pad - layout.CardPadY - layout.CardFootH - layout.CardFootGap)
		darkest := 255
		for py := int((foot - 24) * scale); py < int((foot-2)*scale); py++ {
			for px := int(float32(card.X+layout.Pad+30) * scale); px < int(x*scale); px++ {
				r, _, _, _ := img.At(px, py).RGBA()
				darkest = min(darkest, int(r>>8))
			}
		}
		return darkest
	}
	before := ink()
	tester.Scroll(x, y, 0, 100000)
	if after := ink(); after >= before-40 {
		t.Fatalf("the foot's darkest ink is %d with more below and %d at the end: it does not fade", before, after)
	}
}

// TestAnswerCardFadeFollowsStreamingText: a scrolling answer that grows
// draws its fade for the new text in the frame after the text arrives,
// not one change late (#4927 review).
func TestAnswerCardFadeFollowsStreamingText(t *testing.T) {
	answer := func(lines int) *meetingDemoHost {
		host, err := loadMeetingDemoHost("testdata/meeting")
		if err != nil {
			t.Fatal(err)
		}
		selectMeetingDemoFixture(t, host, "en/overlay-translate-card-long")
		card := host.sessionState.Card
		card.Blocks[0].Text = strings.Repeat(card.Blocks[0].Text+"\n", lines)
		card.Frame.H = 300 // the body scrolls inside it
		return host
	}
	host := answer(20)
	tester := newSessionDemoActionTester(t, host)
	tester.Move(1, 1)
	frames(tester)
	host.sessionState.Card.Blocks[0].Text = answer(60).sessionState.Card.Blocks[0].Text
	tester.Frame() // the frame the new text arrives in, and any it asks for
	fresh := newSessionDemoActionTester(t, answer(60))
	fresh.Move(1, 1)
	frames(fresh)
	if !slices.Equal(tester.Image().Pix, fresh.Image().Pix) {
		t.Fatal("the grown answer's thumb is not where a card built with that text puts it")
	}
}
