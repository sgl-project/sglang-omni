//go:build windows

package main

// The live UI Automation tree that screen.look lists and screen.target and
// screen.act judge (screen_rules_windows.go). It runs on the automation thread.

import "unsafe"

// IUIAutomation, IUIAutomationElement, IUIAutomationCacheRequest and
// IUIAutomationTreeWalker methods, in their vtables' order.
const (
	automationElementFromPoint        = 7
	automationRawViewWalker           = 16
	automationCreateCacheRequest      = 20
	automationCreatePropertyCondition = 23
	automationCreateAndCondition      = 25
	automationCreateOrCondition       = 28
	elementFindAllBuildCache          = 8
	elementCachedPropertyValueEx      = 13
	elementCurrentIsEnabled           = 28
	elementCurrentBoundingRectangle   = 43
	elementCachedControlType          = 53
	elementCachedName                 = 55
	elementCachedIsPassword           = 67
	elementCachedBoundingRectangle    = 75
	cacheRequestAddProperty           = 3
	walkerParentElement               = 3

	propertyBoundingRectangle   = 30001
	propertyControlType         = 30003
	propertyName                = 30005
	propertyIsEnabled           = 30010
	propertyIsPassword          = 30019
	propertyIsOffscreen         = 30022
	propertySelectionIsSelected = 30079
	propertyToggleState         = 30086

	// UIA_E_TIMEOUT: the app did not answer within UI Automation's timeout.
	uiaTimeout = 0x80131505
)

// intVariant and boolVariant are VARIANTs (dispatch_windows.go's) for a
// property condition; UI Automation takes them by pointer on 64-bit Windows.
func intVariant(n int) variant {
	v := variant{kind: variantInt32}
	*(*int64)(unsafe.Pointer(&v.data)) = int64(n)
	return v
}

func boolVariant(on bool) variant {
	v := variant{kind: variantBool}
	if on {
		*(*int64)(unsafe.Pointer(&v.data)) = 0xffff // VARIANT_TRUE
	}
	return v
}

// liveTree reads elements for a press. It remembers that an app did not answer,
// which a missing value alone does not say, and holds the elements it found on
// the way, which release gives back.
type liveTree struct {
	automation *comObject
	walker     *comObject
	goOn       func() bool
	unanswered bool
	held       []*comObject
}

func newLiveTree(automation *comObject, goOn func() bool) *liveTree {
	tree := &liveTree{automation: automation, goOn: goOn}
	var walker *comObject
	if result := automation.call(automationRawViewWalker, uintptr(unsafe.Pointer(&walker))); int32(result) >= 0 && walker != nil {
		tree.walker = walker
	}
	return tree
}

func (t *liveTree) release() {
	for _, e := range t.held {
		e.release()
	}
	t.held = nil
	if t.walker != nil {
		t.walker.release()
		t.walker = nil
	}
}

// ask reports whether a read may go on, and notes a timeout of the one before.
func (t *liveTree) ask() bool {
	if t.goOn != nil && !t.goOn() {
		t.unanswered = true
	}
	return !t.unanswered
}

func (t *liveTree) answered(result uintptr) bool {
	if uint32(result) == uiaTimeout {
		t.unanswered = true
	}
	return int32(result) >= 0
}

func (t *liveTree) controlType(e *comObject) int {
	var kind int32
	if !t.ask() || !t.answered(e.call(elementCurrentControlType, uintptr(unsafe.Pointer(&kind)))) {
		return 0
	}
	return int(kind)
}

func (t *liveTree) name(e *comObject) string {
	var address *uint16
	if !t.ask() || !t.answered(e.call(elementCurrentName, uintptr(unsafe.Pointer(&address)))) {
		return ""
	}
	return readBSTR(address)
}

func (t *liveTree) rect(e *comObject) (screenRect, bool) {
	var r screenRect
	if !t.ask() || !t.answered(e.call(elementCurrentBoundingRectangle, uintptr(unsafe.Pointer(&r)))) {
		return screenRect{}, false
	}
	return r, true
}

func (t *liveTree) enabled(e *comObject) bool {
	var on int32
	if !t.ask() || !t.answered(e.call(elementCurrentIsEnabled, uintptr(unsafe.Pointer(&on)))) {
		return true // only an explicit no is disabled
	}
	return on != 0
}

func (t *liveTree) parent(e *comObject) (*comObject, bool) {
	if t.walker == nil || !t.ask() {
		return nil, false
	}
	var parent *comObject
	if !t.answered(t.walker.call(walkerParentElement, uintptr(unsafe.Pointer(e)), uintptr(unsafe.Pointer(&parent)))) || parent == nil {
		return nil, false
	}
	t.held = append(t.held, parent)
	return parent, true
}

func (t *liveTree) same(a, b *comObject) bool {
	if a == nil || b == nil || !t.ask() {
		return false
	}
	same, err := sameElement(t.automation, a, b)
	return err == nil && same
}

func (t *liveTree) address(e *comObject) string {
	if !t.ask() {
		return ""
	}
	pattern, err := currentPattern(e, patternValue, &interfaceValuePattern)
	if err != nil {
		return ""
	}
	defer pattern.release()
	var address *uint16
	if !t.answered(pattern.call(valuePatternCurrentValue, uintptr(unsafe.Pointer(&address)))) {
		return ""
	}
	return readBSTR(address)
}

// at is the element under a point of the screen.
func (t *liveTree) at(x, y int32) (*comObject, bool) {
	if !t.ask() {
		return nil, false
	}
	var found *comObject
	point := uintptr(uint32(x)) | uintptr(uint32(y))<<32 // a POINT by value
	if !t.answered(t.automation.call(automationElementFromPoint, point, uintptr(unsafe.Pointer(&found)))) || found == nil {
		return nil, false
	}
	t.held = append(t.held, found)
	return found, true
}

// screenReader lists a window's controls with one cached request per search.
type screenReader struct {
	automation *comObject
	request    *comObject
	controls   *comObject // the listed control types, on screen and enabled
	documents  *comObject // web pages and documents
}

func newScreenReader(automation *comObject) (*screenReader, error) {
	r := &screenReader{automation: automation}
	request, err := automation.output(automationCreateCacheRequest)
	if err != nil {
		return nil, err
	}
	r.request = request
	for _, property := range []int{propertyName, propertyControlType, propertyBoundingRectangle, propertyIsPassword, propertyToggleState, propertySelectionIsSelected} {
		if result := request.call(cacheRequestAddProperty, uintptr(property)); int32(result) < 0 {
			r.release()
			return nil, hresultError("AddProperty", result)
		}
	}
	var types *comObject
	for kind := range screenRoles {
		one, err := r.condition(propertyControlType, intVariant(kind))
		if err != nil {
			r.release()
			return nil, err
		}
		if types == nil {
			types = one
			continue
		}
		both, err := r.join(automationCreateOrCondition, types, one)
		if err != nil {
			r.release()
			return nil, err
		}
		types = both
	}
	for _, c := range []struct {
		property int
		value    bool
	}{{propertyIsOffscreen, false}, {propertyIsEnabled, true}} {
		one, err := r.condition(c.property, boolVariant(c.value))
		if err == nil {
			types, err = r.join(automationCreateAndCondition, types, one)
		}
		if err != nil {
			types.release()
			r.release()
			return nil, err
		}
	}
	r.controls = types
	if r.documents, err = r.condition(propertyControlType, intVariant(controlTypeDocument)); err != nil {
		r.release()
		return nil, err
	}
	return r, nil
}

func (r *screenReader) condition(property int, value variant) (*comObject, error) {
	return r.automation.output(automationCreatePropertyCondition, uintptr(property), uintptr(unsafe.Pointer(&value)))
}

// join makes one condition of two, and gives both back.
func (r *screenReader) join(method int, first, second *comObject) (*comObject, error) {
	defer first.release()
	defer second.release()
	return r.automation.output(method, uintptr(unsafe.Pointer(first)), uintptr(unsafe.Pointer(second)))
}

func (r *screenReader) release() {
	for _, o := range []*comObject{r.request, r.controls, r.documents} {
		if o != nil {
			o.release()
		}
	}
}

// find is the elements under root that match condition, with their cached
// properties; each one must be released.
func (r *screenReader) find(root, condition *comObject, limit int) []*comObject {
	found, err := root.output(elementFindAllBuildCache, treeScopeDescendants, uintptr(unsafe.Pointer(condition)), uintptr(unsafe.Pointer(r.request)))
	if err != nil {
		return nil
	}
	defer found.release()
	var count int32
	if result := found.call(arrayLength, uintptr(unsafe.Pointer(&count))); int32(result) < 0 {
		return nil
	}
	var out []*comObject
	for i := int32(0); i < count && len(out) < limit; i++ {
		if e, err := found.output(arrayElement, uintptr(i)); err == nil {
			out = append(out, e)
		}
	}
	return out
}

// candidates reads the controls of window: a web page's or document's first.
// more: there were more than it read.
func (r *screenReader) candidates(window uintptr) (found []screenCandidate[*comObject], more bool) {
	root, err := r.automation.output(automationElementFromHandle, window)
	if err != nil {
		return nil, false
	}
	defer root.release()
	budget := screenMaxElements
	read := func(under *comObject, inPage bool) {
		elements := r.find(under, r.controls, budget+1)
		if len(elements) > budget {
			more = true
		}
		for i, e := range elements {
			if i >= budget {
				e.release()
				continue
			}
			found = append(found, readCandidate(e, inPage))
		}
		budget -= min(budget, len(elements))
	}
	for _, page := range r.find(root, r.documents, 8) {
		read(page, true)
		page.release()
	}
	read(root, false)
	return found, more
}

func readCandidate(e *comObject, inPage bool) screenCandidate[*comObject] {
	c := screenCandidate[*comObject]{element: e, inPage: inPage}
	var kind, password int32
	var nameAddress *uint16
	e.call(elementCachedControlType, uintptr(unsafe.Pointer(&kind)))
	e.call(elementCachedName, uintptr(unsafe.Pointer(&nameAddress)))
	e.call(elementCachedIsPassword, uintptr(unsafe.Pointer(&password)))
	e.call(elementCachedBoundingRectangle, uintptr(unsafe.Pointer(&c.rect)))
	c.controlType, c.name, c.password = int(kind), readBSTR(nameAddress), password != 0
	switch c.controlType {
	case controlTypeRadioButton:
		// UI Automation's default for an unsupported toggle would mark it unchecked.
		if selected, ok := cachedBool(e, propertySelectionIsSelected); ok {
			c.state = map[bool]string{true: "checked", false: "unchecked"}[selected]
		}
	case controlTypeCheckBox:
		switch state, ok := cachedInt(e, propertyToggleState); {
		case ok && state == 1:
			c.state = "checked"
		case ok && state == 0:
			c.state = "unchecked"
		}
	}
	return c
}

// cachedValue reads a cached property; ok is false where the element does not
// support it (UI Automation's NotSupported, with the default ignored).
func cachedValue(e *comObject, property int) (variant, bool) {
	var v variant
	if result := e.call(elementCachedPropertyValueEx, uintptr(property), 1, uintptr(unsafe.Pointer(&v))); int32(result) < 0 {
		return v, false
	}
	if v.kind != variantInt32 && v.kind != variantBool {
		procVariantClear.Call(uintptr(unsafe.Pointer(&v)))
		return v, false
	}
	return v, true
}

func cachedBool(e *comObject, property int) (bool, bool) {
	v, ok := cachedValue(e, property)
	return ok && v.kind == variantBool && int16(v.bits()) != 0, ok && v.kind == variantBool
}

func cachedInt(e *comObject, property int) (int32, bool) {
	v, ok := cachedValue(e, property)
	return int32(v.bits()), ok && v.kind == variantInt32
}

// screenDPI runs body with the calling thread aware of each display's own scale,
// so that UI Automation's, GDI's and the mouse's coordinates are the same pixels.
// The thread must stay the same for the call.
func screenDPI(body func()) {
	old, _, _ := procSetThreadDpiAwarenessContext.Call(dpiPerMonitorAwareV2)
	defer procSetThreadDpiAwarenessContext.Call(old)
	body()
}

var procSetThreadDpiAwarenessContext = user32.NewProc("SetThreadDpiAwarenessContext")

// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
var dpiPerMonitorAwareV2 = ^uintptr(3) // (DPI_AWARENESS_CONTEXT)-4
