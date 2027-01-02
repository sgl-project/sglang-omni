//go:build windows

package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

type fakeElement struct {
	kind     int
	name     string
	rect     screenRect
	disabled bool
	parent   *fakeElement
	address  string
}

type fakeTree struct{}

func (fakeTree) controlType(e *fakeElement) int             { return e.kind }
func (fakeTree) name(e *fakeElement) string                 { return e.name }
func (fakeTree) rect(e *fakeElement) (screenRect, bool)     { return e.rect, true }
func (fakeTree) enabled(e *fakeElement) bool                { return !e.disabled }
func (fakeTree) parent(e *fakeElement) (*fakeElement, bool) { return e.parent, e.parent != nil }
func (fakeTree) same(a, b *fakeElement) bool                { return a == b }
func (fakeTree) address(e *fakeElement) string              { return e.address }

var testDisplay = screenRect{100, 0, 1100, 800}

func candidate(kind int, name string, rect screenRect) screenCandidate[*fakeElement] {
	return screenCandidate[*fakeElement]{element: &fakeElement{kind: kind, name: name, rect: rect}, controlType: kind, name: name, rect: rect}
}

// A look lists a page's controls first, each control once, on display and
// named, without password fields; a control without a name of its own gets one
// where it is a field.
func TestListControls(t *testing.T) {
	toolbar := candidate(controlTypeButton, "Back", screenRect{110, 10, 130, 30})
	field := candidate(controlTypeEdit, "", screenRect{110, 40, 400, 60})
	password := candidate(controlTypeEdit, "Password", screenRect{110, 70, 400, 90})
	password.password = true
	offDisplay := candidate(controlTypeButton, "Elsewhere", screenRect{1200, 10, 1300, 30})
	unnamed := candidate(controlTypeButton, "  ", screenRect{110, 100, 130, 120})
	group := candidate(controlTypeGroup, "A group", screenRect{110, 130, 400, 160})
	box := candidate(controlTypeCheckBox, "Agree   to\nthe terms", screenRect{110, 200, 300, 220})
	box.state = "checked"
	button := candidate(controlTypeButton, "Send", screenRect{110, 300, 200, 330})
	button.state = "checked" // a state only a checkbox or radio button shows
	box.inPage, button.inPage = true, true
	again := candidate(controlTypeButton, "Send", screenRect{110, 300, 200, 330})
	listed, cut := listControls([]screenCandidate[*fakeElement]{toolbar, field, password, offDisplay, unnamed, group, box, button, again}, testDisplay, false)
	var got []string
	for _, l := range listed {
		got = append(got, l.control.Role+" "+l.control.Name+" "+l.control.State)
	}
	want := []string{"checkbox Agree to the terms checked", "button Send ", "button Back ", "field Text field "}
	if !slices.Equal(got, want) || cut {
		t.Fatalf("listed %q (cut %v), want %q", got, cut, want)
	}
	if r := listed[0].control.Rect; r != [4]float64{10, 200, 200, 220} {
		t.Errorf("the rectangle is not on the display: %v", r)
	}
	if listed[1].element != button.element {
		t.Error("the listed control lost its element")
	}
}

// The list stops at screenMaxControls, with the page's controls kept first.
func TestListControlsCut(t *testing.T) {
	var found []screenCandidate[*fakeElement]
	for i := range screenMaxControls + 5 {
		c := candidate(controlTypeButton, "Button "+strings.Repeat("x", i), screenRect{110, int32(i * 10), 130, int32(i*10 + 8)})
		c.inPage = i >= 10
		found = append(found, c)
	}
	listed, cut := listControls(found, testDisplay, false)
	if len(listed) != screenMaxControls || !cut {
		t.Fatalf("%d listed, cut %v", len(listed), cut)
	}
	if listed[0].control.Name != "Button "+strings.Repeat("x", 10) {
		t.Errorf("the page's controls do not come first: %q", listed[0].control.Name)
	}
	if _, cut := listControls(found[:3], testDisplay, true); !cut {
		t.Error("more elements than were read is a cut list")
	}
}

// Controls that share a name read top to bottom; the others keep their places.
func TestTopToBottom(t *testing.T) {
	entry := func(name string, top float64) listedControl[int] {
		return listedControl[int]{control: proto.ScreenControl{Name: name, Rect: [4]float64{0, top, 1, top + 1}}}
	}
	got := topToBottom([]listedControl[int]{entry("Reply", 300), entry("Other", 50), entry("Reply", 100), entry("Reply", 200)})
	var tops []float64
	for _, g := range got {
		tops = append(tops, g.control.Rect[1])
	}
	if !slices.Equal(tops, []float64{100, 50, 200, 300}) {
		t.Errorf("tops %v", tops)
	}
}

func listedFor(e *fakeElement) listedControl[*fakeElement] {
	return listedControl[*fakeElement]{control: proto.ScreenControl{Role: screenRoles[e.kind], Name: screenLabel(e.kind, e.name, screenMaxName)}, element: e}
}

// A click reaches a control when what is at its middle is the control, inside
// it, the group around it, or the label of a styled web checkbox; anything
// else covers it.
func TestFindPress(t *testing.T) {
	window := &fakeElement{kind: controlTypeWindow}
	page := &fakeElement{kind: controlTypeDocument, parent: window, address: "https://mail.example.com/u/0?token=secret#/inbox?x=1"}
	toolbar := &fakeElement{kind: controlTypeToolBar, parent: page}
	send := &fakeElement{kind: controlTypeButton, name: "Send", rect: screenRect{200, 200, 300, 240}, parent: toolbar}
	icon := &fakeElement{kind: controlTypeImage, name: "paper plane", parent: send}
	row := &fakeElement{kind: controlTypeGroup, parent: page}
	box := &fakeElement{kind: controlTypeCheckBox, name: "Remember me", rect: screenRect{200, 300, 210, 310}, parent: row}
	label := &fakeElement{kind: controlTypeText, name: "Remember me", parent: row}
	dialog := &fakeElement{kind: controlTypeButton, name: "Cancel", parent: window}
	at := func(e *fakeElement) func(int32, int32) (*fakeElement, bool) {
		return func(int32, int32) (*fakeElement, bool) { return e, e != nil }
	}
	found, miss := findPress(listedFor(send), fakeTree{}, testDisplay, at(icon))
	if miss != nil || found.x != 250 || found.y != 220 {
		t.Fatalf("the icon in the button: %+v, %v", found, miss)
	}
	if !slices.Equal(found.labels, []string{"Send", "paper plane"}) {
		t.Errorf("labels %q", found.labels)
	}
	if len(found.presses) != 1 || found.presses[0].Name != "Send" || !slices.Equal(found.presses[0].Pages, []string{"https://mail.example.com/u/0#/inbox"}) {
		t.Errorf("presses %+v", found.presses)
	}
	if _, miss := findPress(listedFor(send), fakeTree{}, testDisplay, at(toolbar)); miss != nil {
		t.Errorf("the toolbar around the button covers it: %v", miss)
	}
	if _, miss := findPress(listedFor(box), fakeTree{}, testDisplay, at(label)); miss != nil {
		t.Errorf("the label a web checkbox draws covers it: %v", miss)
	}
	for name, c := range map[string]struct {
		hit  *fakeElement
		want screenMiss
	}{
		"a dialog's button":  {dialog, missCovered},
		"the page":           {page, missCovered},
		"nothing at a point": {nil, missCovered},
	} {
		if _, miss := findPress(listedFor(send), fakeTree{}, testDisplay, at(c.hit)); miss == nil || *miss != c.want {
			t.Errorf("%s: %v, want %v", name, miss, c.want)
		}
	}
	renamed := listedFor(send)
	renamed.control.Name = "Save"
	if _, miss := findPress(renamed, fakeTree{}, testDisplay, at(send)); miss == nil || *miss != missMoved {
		t.Errorf("a renamed control: %v", miss)
	}
	send.disabled = true
	if _, miss := findPress(listedFor(send), fakeTree{}, testDisplay, at(send)); miss == nil || *miss != missDisabled {
		t.Errorf("a disabled control: %v", miss)
	}
	send.disabled = false
	send.rect = screenRect{1200, 0, 1300, 20}
	if _, miss := findPress(listedFor(send), fakeTree{}, testDisplay, at(send)); miss == nil || *miss != missMoved {
		t.Errorf("a control off the display: %v", miss)
	}
}

// A hit test counts once two answers agree on something that is not a page.
func TestSettledHit(t *testing.T) {
	page := &fakeElement{kind: controlTypeDocument}
	button := &fakeElement{kind: controlTypeButton}
	answers := []*fakeElement{page, page, button, button}
	next := 0
	hit := func() (*fakeElement, bool) {
		e := answers[min(next, len(answers)-1)]
		next++
		return e, true
	}
	waits := 0
	got, ok := settledHit[*fakeElement](fakeTree{}, hit, func() bool { waits++; return waits < 10 })
	if !ok || got != button {
		t.Fatalf("settled on %+v, %v", got, ok)
	}
	if _, ok := settledHit[*fakeElement](fakeTree{}, func() (*fakeElement, bool) { return page, true }, func() bool { waits++; return waits < 20 }); ok {
		t.Error("a page alone settled")
	}
}

// The parts of an address that can be private stay out (the Mac's PageRulesTests).
func TestPageAddress(t *testing.T) {
	for url, want := range map[string]string{
		"https://user:pass@Example.com:8443/a;jsessionid=1/b?q=1#frag": "https://Example.com/a/b",
		"HTTP://example.com/app#!/route;x?y=1":                         "http://example.com/app#!/route",
		"https://[::1]:8080/x":                                         "https://[::1]/x",
		"file:///C:/x.html":                                            "",
		"about:blank":                                                  "",
		"https://example.com":                                          "https://example.com",
	} {
		if got := pageAddress(url); got != want {
			t.Errorf("pageAddress(%q) = %q, want %q", url, got, want)
		}
	}
}

// What comes first wins between a click, a cancel and the user's input.
func TestPressGate(t *testing.T) {
	var answers []proto.ScreenActResult
	answer := func(r proto.ScreenActResult) { answers = append(answers, r) }
	g := &pressGate{}
	if err := g.begin("a", answer); err == nil || err.Code != proto.CodeBadRequest {
		t.Fatalf("an act without a watch: %v", err)
	}
	g.watch(true)
	if err := g.begin("a", answer); err != nil {
		t.Fatal(err)
	}
	if err := g.begin("b", answer); err == nil || err.Code != proto.CodeBusy {
		t.Errorf("a second act: %v", err)
	}
	// A cancel before the press refuses it.
	if !g.cancel("a") || len(answers) != 1 || answers[0] != gateCancelled {
		t.Fatalf("cancel: %+v", answers)
	}
	if g.cancel("a") {
		t.Error("a cancelled act was cancelled again")
	}
	// The user's input stops an act that pressed nothing yet.
	_ = g.begin("c", answer)
	if !g.userInput() || g.userInput() {
		t.Error("only the first input of a watch counts")
	}
	if why := g.post("c", "mouse", nil, func() { t.Error("an event went out over the user's input") }); why == nil || why.Reason != proto.ScreenUserInput {
		t.Errorf("post: %+v", why)
	}
	g.finish("c", proto.ScreenActResult{Result: proto.ScreenDone})
	if last := answers[len(answers)-1]; last.Reason != proto.ScreenUserInput {
		t.Errorf("finish: %+v", last)
	}
	// A new watch forgets the input; a press that went out is done, and its
	// button goes back up as it ends.
	g.watch(true)
	_ = g.begin("d", answer)
	released := 0
	if why := g.post("d", "mouse", func() { released++ }, func() {}); why != nil {
		t.Fatal(why)
	}
	g.finish("d", proto.ScreenActResult{Result: proto.ScreenDone, Via: "mouse"})
	if last := answers[len(answers)-1]; last.Result != proto.ScreenDone || released != 1 {
		t.Errorf("finish after the press: %+v, released %d", last, released)
	}
	// A stop during the press is unsure, and a system prompt stops the next one.
	_ = g.begin("e", answer)
	_ = g.post("e", "mouse", func() { released++ }, func() {})
	if !g.cancel("e") || answers[len(answers)-1].Result != proto.ScreenUnsure || released != 2 {
		t.Errorf("cancel during the press: %+v", answers[len(answers)-1])
	}
	g.prompt = func() bool { return true }
	_ = g.begin("f", answer)
	if why := g.post("f", "", nil, func() {}); why == nil || why.Message != systemPromptMessage {
		t.Errorf("a system prompt: %+v", why)
	}
	g.finish("f", *g.post("f", "", nil, func() {}))
	// An ended watch stops the act, and the helper's exit lets the button go.
	g.prompt = nil
	_ = g.begin("g", answer)
	_ = g.post("g", "mouse", func() { released++ }, func() {})
	g.close()
	if released != 3 {
		t.Errorf("the exit did not let the button go: %d", released)
	}
}
