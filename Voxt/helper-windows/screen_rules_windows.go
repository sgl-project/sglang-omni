//go:build windows

package main

// screen.look's, screen.target's and screen.act's rules, pure so that they are
// tested: which controls a look lists and in what order, whether a press at a
// control's middle reaches that control, what the app must judge first, and who
// wins when a stop, the user's input and a press meet. They follow the Mac
// helper's ScreenRules, PressRules, PageRules and PressGate
// (helper/Sources/VoxtNewHelperKit), with UI Automation's control types in
// place of Accessibility's roles as SGLive's Windows driver names them
// (examples/sglive/gateway/desktop/uia.py).

import (
	"cmp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// UI Automation's control types that the rules name, beside uia_windows.go's.
const (
	controlTypeCheckBox    = 50002
	controlTypeHyperlink   = 50005
	controlTypeImage       = 50006
	controlTypeListItem    = 50007
	controlTypeMenu        = 50009
	controlTypeMenuItem    = 50011
	controlTypeRadioButton = 50013
	controlTypeScrollBar   = 50014
	controlTypeTabItem     = 50019
	controlTypeToolBar     = 50021
	controlTypeTreeItem    = 50024
	controlTypeList        = 50008
	controlTypeTable       = 50036
	controlTypeSplitButton = 50031
	controlTypeTitleBar    = 50037
)

const (
	screenImageWidth = 1280
	// A larger picture would come near the wire's line limit (proto.MaxLine) in base64.
	screenMaxJPEG     = 2 << 20
	screenMaxControls = 60
	screenMaxElements = 400
	screenMaxName     = 100
	screenMaxTitle    = 200
	// What a press walks up from the element at a point.
	pressMaxDepth = 40
)

// screenRoles are what a look calls the control types it lists, as SGLive's
// Windows driver does.
var screenRoles = map[int]string{
	controlTypeButton:      "button",
	controlTypeSplitButton: "button",
	controlTypeMenuItem:    "menu",
	controlTypeEdit:        "field",
	controlTypeDocument:    "text",
	controlTypeTabItem:     "tab",
	controlTypeCheckBox:    "checkbox",
	controlTypeComboBox:    "dropdown",
	controlTypeHyperlink:   "link",
	controlTypeListItem:    "item",
	controlTypeRadioButton: "radio",
	controlTypeTreeItem:    "item",
}

// screenUnnamed names a control that has no name of its own.
var screenUnnamed = map[int]string{
	controlTypeEdit:     "Text field",
	controlTypeDocument: "Text area",
	controlTypeComboBox: "Dropdown",
}

// A press on anything inside one of these presses it.
var pressedTypes = []int{controlTypeButton, controlTypeSplitButton, controlTypeHyperlink, controlTypeMenuItem}

// One of these at the point says that the control moved away, or is a page
// that does not know yet what is there.
var pageTypes = []int{controlTypeWindow, controlTypeDocument, controlTypePane}
var containerTypes = append(slices.Clone(pageTypes), controlTypeList, controlTypeTable)

type screenRect struct{ left, top, right, bottom int32 }

func (r screenRect) empty() bool { return r.right <= r.left || r.bottom <= r.top }

func (r screenRect) center() (int32, int32) { return (r.left + r.right) / 2, (r.top + r.bottom) / 2 }

func (r screenRect) contains(x, y int32) bool {
	return x >= r.left && x < r.right && y >= r.top && y < r.bottom
}

func (r screenRect) intersects(o screenRect) bool {
	return r.left < o.right && o.left < r.right && r.top < o.bottom && o.top < r.bottom
}

// screenOneLine is text on one line, at most limit characters.
func screenOneLine(text string, limit int) string {
	line := strings.Join(strings.Fields(text), " ")
	if r := []rune(line); len(r) > limit {
		return string(r[:limit])
	}
	return line
}

// screenLabel is the name a control shows, "" for none.
func screenLabel(controlType int, name string, limit int) string {
	return cmp.Or(screenOneLine(name, limit), screenUnnamed[controlType])
}

// screenCandidate is an element a look read: a listed control once the rules keep it.
type screenCandidate[E any] struct {
	element     E
	controlType int
	name        string
	rect        screenRect
	password    bool
	state       string // "checked", "unchecked" or ""
	inPage      bool   // found inside a web page or document
}

type listedControl[E any] struct {
	control proto.ScreenControl
	element E
}

// listControls keeps the candidates that are controls on display: a page's
// first, so that a browser's toolbar cannot use up their places, each group
// top to bottom where names repeat. cut: the list stopped at a limit.
func listControls[E any](found []screenCandidate[E], display screenRect, more bool) (listed []listedControl[E], cut bool) {
	type seenKey struct {
		role, name string
		rect       [4]float64
	}
	seen := map[seenKey]bool{}
	var page, rest []listedControl[E]
	for _, c := range found {
		role := screenRoles[c.controlType]
		if role == "" || c.password || c.rect.empty() {
			continue
		}
		name := screenLabel(c.controlType, c.name, screenMaxName)
		if name == "" {
			continue
		}
		x, y := c.rect.center()
		if !display.contains(x, y) {
			continue
		}
		rect := [4]float64{float64(c.rect.left - display.left), float64(c.rect.top - display.top), float64(c.rect.right - display.left), float64(c.rect.bottom - display.top)}
		// Chromium can expose a control twice, in the page and in its own tree.
		key := seenKey{role, name, rect}
		if seen[key] {
			continue
		}
		seen[key] = true
		state := ""
		if role == "checkbox" || role == "radio" {
			state = c.state
		}
		entry := listedControl[E]{control: proto.ScreenControl{Role: role, Name: name, State: state, Rect: rect}, element: c.element}
		if c.inPage {
			page = append(page, entry)
		} else {
			rest = append(rest, entry)
		}
	}
	if len(page) > screenMaxControls {
		page, more = page[:screenMaxControls], true
	}
	room := screenMaxControls - len(page)
	if len(rest) > room {
		rest, more = rest[:room], true
	}
	return append(topToBottom(page), topToBottom(rest)...), more
}

// topToBottom has controls that share a name trade places so that they read top
// to bottom: the model sees only number, role and name.
func topToBottom[E any](group []listedControl[E]) []listedControl[E] {
	out := slices.Clone(group)
	places := map[string][]int{}
	for i, entry := range group {
		places[entry.control.Name] = append(places[entry.control.Name], i)
	}
	for _, at := range places {
		if len(at) < 2 {
			continue
		}
		sorted := make([]listedControl[E], len(at))
		for i, place := range at {
			sorted[i] = group[place]
		}
		slices.SortStableFunc(sorted, func(a, b listedControl[E]) int {
			return cmp.Or(cmp.Compare(a.control.Rect[1], b.control.Rect[1]), cmp.Compare(a.control.Rect[0], b.control.Rect[0]))
		})
		for i, place := range at {
			out[place] = sorted[i]
		}
	}
	return out
}

// pressTree reads what a press needs of elements now: the live UI Automation
// tree, or a test's.
type pressTree[E any] interface {
	controlType(E) int
	name(E) string
	rect(E) (screenRect, bool)
	enabled(E) bool
	parent(E) (E, bool)
	same(a, b E) bool
	// address is a web page's, for a document; "" for none.
	address(E) string
}

// screenMiss is why a control cannot be pressed: a result and a sentence without its name.
type screenMiss struct{ result, message string }

var (
	missAnotherView  = screenMiss{proto.ScreenViewChanged, "Another window is in front, or the window moved"}
	missSystemPrompt = screenMiss{proto.ScreenViewChanged, systemPromptMessage}
	missMoved        = screenMiss{proto.ScreenViewChanged, "The control moved away or changed"}
	missCovered      = screenMiss{proto.ScreenViewChanged, "Something covers the control"}
	missRelabelled   = screenMiss{proto.ScreenViewChanged, "What is at the control changed since screen.target"}
	missDisabled     = screenMiss{proto.ScreenFailed, "The control is disabled"}
	missUnanswered   = screenMiss{proto.ScreenFailed, "The app did not answer in time"}
	missNotWatching  = screenMiss{proto.ScreenFailed, "The user's input is not watched any more"}
	missNoEvent      = screenMiss{proto.ScreenFailed, "Windows took no mouse event"}
)

const systemPromptMessage = "Windows is asking the user something in a system dialog, which only the user may answer"

func (m screenMiss) targetResult() proto.ScreenTargetResult {
	return proto.ScreenTargetResult{Result: m.result, Message: m.message}
}

func (m screenMiss) actResult() proto.ScreenActResult {
	return proto.ScreenActResult{Result: m.result, Message: m.message}
}

// pressFound is a control that a click at point reaches.
type pressFound struct {
	labels  []string // the control's name first, then what is around it
	x, y    int32    // its middle now, on the screen
	presses []proto.ScreenPressed
}

// findPress says where a click presses a listed control now, or why not. hit
// answers what is at a point.
func findPress[E any](listed listedControl[E], tree pressTree[E], display screenRect, hit func(x, y int32) (E, bool)) (pressFound, *screenMiss) {
	element := listed.element
	place, ok := tree.rect(element)
	kind := tree.controlType(element)
	if !ok || place.empty() || screenRoles[kind] != listed.control.Role || screenLabel(kind, tree.name(element), screenMaxName) != listed.control.Name {
		return pressFound{}, &missMoved
	}
	if !tree.enabled(element) {
		return pressFound{}, &missDisabled
	}
	x, y := place.center()
	if !display.contains(x, y) {
		return pressFound{}, &missMoved
	}
	at, ok := hit(x, y)
	if !ok || !pressReaches(at, listed, tree) {
		return pressFound{}, &missCovered
	}
	var labels []string
	for _, text := range append([]string{fullLabel(element, tree)}, pressedLabels(at, tree)...) {
		if text != "" && !slices.Contains(labels, text) {
			labels = append(labels, text)
		}
	}
	return pressFound{labels: labels, x: x, y: y, presses: pagePresses([]E{element, at}, tree)}, nil
}

// pressReaches says whether a click on hit, the element at a control's middle,
// lands on that control: on it or inside it, on the label a styled web checkbox
// or radio button draws over itself, or on the group around it.
func pressReaches[E any](hit E, listed listedControl[E], tree pressTree[E]) bool {
	element := listed.element
	var chain []E
	next, ok := hit, true
	for ok && !tree.same(next, element) && len(chain) < 6 {
		chain = append(chain, next)
		next, ok = tree.parent(next)
	}
	if ok && tree.same(next, element) {
		return true
	}
	if role := listed.control.Role; role == "radio" || role == "checkbox" {
		if parent, ok := tree.parent(element); ok && !slices.Contains(containerTypes, tree.controlType(parent)) {
			if i := slices.IndexFunc(chain, func(e E) bool { return tree.same(e, parent) }); i >= 0 &&
				slices.ContainsFunc(chain[:i], func(e E) bool {
					return screenLabel(tree.controlType(e), tree.name(e), screenMaxName) == listed.control.Name
				}) {
				return true
			}
		}
	}
	// An app can answer with the group or toolbar around the control.
	return !slices.Contains(containerTypes, tree.controlType(hit)) && pressContains(hit, element, tree)
}

func pressContains[E any](ancestor, element E, tree pressTree[E]) bool {
	next, ok := tree.parent(element)
	for range pressMaxDepth {
		if !ok {
			return false
		}
		if tree.same(next, ancestor) {
			return true
		}
		next, ok = tree.parent(next)
	}
	return false
}

// fullLabel is an element's whole name: the app judges the risk from it, and a
// word like "Delete" can stand after what a look shows of a long name.
func fullLabel[E any](element E, tree pressTree[E]) string {
	return screenLabel(tree.controlType(element), tree.name(element), 1<<20)
}

// pressedLabels are the labels of an element and of the pressed control around
// it: a page can answer with the text or the icon in a button.
func pressedLabels[E any](element E, tree pressTree[E]) []string {
	labels := []string{fullLabel(element, tree)}
	next, ok := element, true
	for range pressMaxDepth {
		if !ok {
			break
		}
		kind := tree.controlType(next)
		if slices.Contains(pressedTypes, kind) {
			labels = append(labels, fullLabel(next, tree))
			break
		}
		if slices.Contains(pageTypes, kind) {
			break
		}
		next, ok = tree.parent(next)
	}
	return labels
}

// settledHit is what is at a point once two answers agree, or false while they
// change: an app can answer a hit test from before a dialog came. wait lets some
// time pass, and is false when it is over.
func settledHit[E any](tree pressTree[E], hit func() (E, bool), wait func() bool) (E, bool) {
	last, had := hit()
	for wait() {
		now, ok := hit()
		if had && ok && tree.same(last, now) && !slices.Contains(pageTypes, tree.controlType(now)) {
			return now, true
		}
		last, had = now, ok
	}
	var none E
	return none, false
}

// judged reports whether every label, or press in a page, found now was among
// those the app judged.
func judged[T comparable](now, then []T) bool {
	for _, n := range now {
		if !slices.Contains(then, n) {
			return false
		}
	}
	return true
}

// pagePresses are the buttons of a web page that a click on elements reaches,
// with the page's addresses.
func pagePresses[E any](elements []E, tree pressTree[E]) []proto.ScreenPressed {
	var reached []E
	var out []proto.ScreenPressed
	for _, element := range elements {
		control, ok := pageButton(element, tree)
		if !ok || slices.ContainsFunc(reached, func(e E) bool { return tree.same(e, control) }) {
			continue
		}
		reached = append(reached, control)
		var pages []string
		next, ok := control, true
		for range screenMaxElements {
			if !ok || tree.controlType(next) == controlTypeWindow {
				break
			}
			if tree.controlType(next) == controlTypeDocument {
				if page := pageAddress(tree.address(next)); page != "" {
					pages = append(pages, page)
				}
			}
			next, ok = tree.parent(next)
		}
		if len(pages) > 0 {
			out = append(out, proto.ScreenPressed{Control: proto.ScreenButton, Name: fullLabel(control, tree), Pages: pages})
		}
	}
	return out
}

// pageButton is the button that a press on element presses; false for any
// other control.
func pageButton[E any](element E, tree pressTree[E]) (E, bool) {
	next, ok := element, true
	for range screenMaxElements {
		if !ok {
			break
		}
		kind := tree.controlType(next)
		if kind == controlTypeButton {
			return next, true
		}
		if screenRoles[kind] != "" || slices.Contains(pageTypes, kind) {
			break
		}
		next, ok = tree.parent(next)
	}
	var none E
	return none, false
}

// pageAddress is the scheme, the host, the path and the route after the # of a
// web address, "" for one that is not of the web. The rest can hold what is
// private: a name and a password, a query, a session after a semicolon.
func pageAddress(url string) string {
	main, fragment, hasFragment := strings.Cut(url, "#")
	scheme, place, ok := strings.Cut(main, "://")
	scheme = strings.ToLower(scheme)
	if !ok || scheme != "http" && scheme != "https" {
		return ""
	}
	place, _, _ = strings.Cut(place, "?")
	server, path := place, ""
	if i := strings.IndexByte(place, '/'); i >= 0 {
		server, path = place[:i], place[i:]
	}
	if at := strings.LastIndexByte(server, '@'); at >= 0 {
		server = server[at+1:]
	}
	host := server
	if strings.HasPrefix(server, "[") {
		if end := strings.IndexByte(server, ']'); end >= 0 {
			host = server[:end+1]
		}
	} else if colon := strings.IndexByte(server, ':'); colon >= 0 {
		host = server[:colon]
	}
	route := ""
	if hasFragment && (strings.HasPrefix(fragment, "/") || strings.HasPrefix(fragment, "!/")) {
		route, _, _ = strings.Cut(fragment, "?")
		route = "#" + plainPath(route)
	}
	return scheme + "://" + host + plainPath(path) + route
}

func plainPath(path string) string {
	parts := strings.Split(path, "/")
	for i, part := range parts {
		parts[i], _, _ = strings.Cut(part, ";")
	}
	return strings.Join(parts, "/")
}

// screenModifierKeys are keys that alone press nothing: on the Mac they are no
// key down at all, and Voxt's own shortcuts are made of them.
var screenModifierKeys = []uint32{0x10, 0x11, 0x12, 0x14, 0x5b, 0x5c, 0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5}
