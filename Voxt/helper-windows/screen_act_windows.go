//go:build windows

package main

// screen.target and screen.act: a click on a control that the newest look
// listed (the Mac helper's ScreenAct). The rules are screen_rules_windows.go's,
// and the pressGate decides between a click, a cancel and the user's input. A
// click goes out with the mouse, as SGLive's Windows driver clicks: a control's
// own Invoke can wait for the dialog it opens to close.

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

const (
	// All checks of a request together.
	screenCheckTime = 5 * time.Second
	// What is at a point settles within this, and two answers this far apart must agree.
	screenSettle     = 200 * time.Millisecond
	screenSettleStep = 20 * time.Millisecond
	// Games read input once a frame and drop a press and release that land in the same one.
	screenHover = 150 * time.Millisecond
	screenHold  = 80 * time.Millisecond

	mouseEventMove        = 0x0001
	mouseEventLeftDown    = 0x0002
	mouseEventAbsolute    = 0x8000
	mouseEventVirtualDesk = 0x4000
)

var procScreenGetSystemMetrics = user32.NewProc("GetSystemMetrics")

// seenView is the newest look, as a click needs it. It never leaves the helper.
// Its elements go back once no look, target or act holds it.
type seenView struct {
	id     string
	target screenTarget
	hide   int // Voxt's process
	listed []listedControl[*comObject]
	holds  int // under screenActs.mu
}

// screenAim is what screen.target found, for one act.
type screenAim struct {
	id      string
	view    *seenView
	index   int
	labels  []string
	presses []proto.ScreenPressed
}

type screenActs struct {
	server *helperServer
	gate   *pressGate
	watch  *screenWatch

	mu   sync.Mutex
	view *seenView
	aim  *screenAim
}

func newScreenActs(server *helperServer) *screenActs {
	s := &screenActs{server: server, gate: &pressGate{prompt: systemAsks}}
	s.watch = newScreenWatch(server, s.gate)
	return s
}

// close is the helper's exit: a held mouse button goes back up.
func (s *screenActs) close() {
	s.gate.close()
	s.watch.set(proto.ScreenWatchParams{})
}

// see keeps a new look; the one before and its target are gone.
func (s *screenActs) see(view *seenView) {
	s.mu.Lock()
	old := s.view
	view.holds = 1
	s.view, s.aim = view, nil
	s.mu.Unlock()
	s.letGo(old)
}

// hold keeps view's elements while a request uses them; letGo ends that.
func (s *screenActs) hold(view *seenView) {
	s.mu.Lock()
	view.holds++
	s.mu.Unlock()
}

func (s *screenActs) letGo(view *seenView) {
	if view == nil {
		return
	}
	s.mu.Lock()
	view.holds--
	last := view.holds == 0
	s.mu.Unlock()
	if last {
		s.drop(view.listed)
	}
}

// drop gives listed elements back.
func (s *screenActs) drop(listed []listedControl[*comObject]) {
	if len(listed) == 0 {
		return
	}
	s.server.automation.call(func(*comObject) {
		for _, entry := range listed {
			entry.element.release()
		}
	})
}

func (s *screenActs) target(p proto.ScreenTargetParams) (proto.ScreenTargetResult, *proto.Error) {
	if p.Action != proto.ScreenClick {
		return proto.ScreenTargetResult{}, proto.Errorf(proto.CodeBadRequest, "Unknown action")
	}
	s.mu.Lock()
	s.aim = nil
	view := s.view
	if view == nil || view.id != p.View {
		s.mu.Unlock()
		return missAnotherView.targetResult(), nil
	}
	if p.Control < 1 || p.Control > len(view.listed) {
		s.mu.Unlock()
		return proto.ScreenTargetResult{}, proto.Errorf(proto.CodeBadRequest, "No such control in this view")
	}
	view.holds++
	s.mu.Unlock()
	defer s.letGo(view)
	start := time.Now()
	found, miss := s.check(view, p.Control-1, func() bool { return time.Since(start) < screenCheckTime })
	if miss != nil {
		s.server.log("debug", fmt.Sprintf("screen.target: %s in %v: %s", miss.result, time.Since(start).Round(time.Millisecond), miss.message))
		return miss.targetResult(), nil
	}
	aim := &screenAim{id: screenID(), view: view, index: p.Control - 1, labels: found.labels, presses: found.presses}
	s.mu.Lock()
	kept := s.view == view // a new look can have come meanwhile
	if kept {
		s.aim = aim
	}
	s.mu.Unlock()
	if !kept {
		return missAnotherView.targetResult(), nil
	}
	s.server.log("debug", fmt.Sprintf("screen.target: %d labels, in %v", len(found.labels), time.Since(start).Round(time.Millisecond)))
	return proto.ScreenTargetResult{Target: aim.id, Labels: found.labels, Presses: found.presses}, nil
}

// start registers the act before the next request is read; the act answers itself.
func (s *screenActs) start(job string, p proto.ScreenActParams) *proto.Error {
	if !s.watch.alive.Load() {
		return proto.Errorf(proto.CodeBadRequest, "screen.act needs screen.watch on")
	}
	began := time.Now()
	if err := s.gate.begin(job, func(r proto.ScreenActResult) {
		s.server.log("debug", fmt.Sprintf("screen.act: %s %s in %v", r.Result, r.Reason+r.Via, time.Since(began).Round(time.Millisecond)))
		s.server.result(job, r)
	}); err != nil {
		return err
	}
	s.mu.Lock()
	aim := s.aim
	if aim == nil || aim.id != p.Target {
		aim = nil
	} else {
		s.aim = nil
		aim.view.holds++
	}
	s.mu.Unlock()
	if aim == nil {
		s.gate.finish(job, missAnotherView.actResult())
		return nil
	}
	go func() {
		defer s.letGo(aim.view)
		s.gate.finish(job, s.press(job, aim))
	}()
	return nil
}

// press clicks what aim names. A cancelled job was answered already: then the
// gate drops this result, and nothing more is posted.
func (s *screenActs) press(job string, aim *screenAim) proto.ScreenActResult {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var out proto.ScreenActResult
	screenDPI(func() {
		deadline := time.Now().Add(screenCheckTime)
		checked := func() (pressFound, *screenMiss) {
			if !s.watch.alive.Load() {
				return pressFound{}, &missNotWatching
			}
			found, miss := s.check(aim.view, aim.index, func() bool { return s.gate.stopped(job) == nil && time.Now().Before(deadline) })
			if miss == nil && (!judged(found.labels, aim.labels) || !judged(pressKeys(found.presses), pressKeys(aim.presses))) {
				return pressFound{}, &missRelabelled
			}
			return found, miss
		}
		found, miss := checked()
		if miss != nil {
			out = miss.actResult()
			return
		}
		var sent bool
		if why := s.gate.post(job, "", nil, func() { sent = sendMouse(found.x, found.y, 0) }); why != nil {
			out = *why
			return
		}
		if !sent {
			out = missNoEvent.actResult()
			return
		}
		time.Sleep(screenHover)
		// The hover can have changed what is there.
		if found, miss = checked(); miss != nil {
			out = miss.actResult()
			return
		}
		// Without an owner nothing takes the click.
		if owner := windowOwnerAt(found.x, found.y); owner == 0 || owner == aim.view.hide {
			out = missCovered.actResult()
			return
		}
		// The button goes back up where it went down, when the act ends: on
		// another thread, whose pixels can be another size.
		up, ok := mouseAt(found.x, found.y, mouseEventLeftUp)
		release := func() { sendInput(up) }
		if why := s.gate.post(job, "mouse", release, func() { sent = ok && sendMouse(found.x, found.y, mouseEventLeftDown) }); why != nil {
			out = *why
			return
		}
		if !sent {
			out = missNoEvent.actResult()
			return
		}
		time.Sleep(screenHold)
		// The gate lets go of the button as the job ends.
		out = proto.ScreenActResult{Result: proto.ScreenDone, Via: "mouse"}
	})
	return out
}

// pressKeys are presses as values that compare.
func pressKeys(presses []proto.ScreenPressed) []string {
	keys := make([]string, len(presses))
	for i, p := range presses {
		keys[i] = p.Control + "\x00" + p.Name + "\x00" + strings.Join(p.Pages, "\x00")
	}
	return keys
}

// check says whether and how the control can be clicked now. goOn is asked
// before each read, so that a stopped act ends soon.
func (s *screenActs) check(view *seenView, index int, goOn func() bool) (pressFound, *screenMiss) {
	runtime.LockOSThread() // the thread's DPI awareness must hold for the checks
	defer runtime.UnlockOSThread()
	var found pressFound
	var miss *screenMiss
	run := func() {
		there := frontComes(func(pid int) bool { return pid == view.target.pid }, goOn)
		if systemAsks() {
			miss = &missSystemPrompt
			return
		}
		if now, ok := currentTarget(view.target.pid); !there || !ok || now != view.target {
			miss = &missAnotherView
			return
		}
		s.server.automation.call(func(automation *comObject) {
			screenDPI(func() {
				tree := newLiveTree(automation, goOn)
				defer tree.release()
				hit := func(x, y int32) (*comObject, bool) {
					deadline := time.Now().Add(screenSettle)
					return settledHit[*comObject](tree, func() (*comObject, bool) { return tree.at(x, y) }, func() bool {
						time.Sleep(screenSettleStep)
						return time.Now().Before(deadline)
					})
				}
				found, miss = findPress(view.listed[index], pressTree[*comObject](tree), view.target.display, hit)
				// What was not read can neither be trusted nor judged by the app.
				if tree.unanswered {
					found, miss = pressFound{}, &missUnanswered
				}
			})
		})
	}
	screenDPI(run)
	return found, miss
}

// sendMouse puts the pointer at a point of the screen in pixels, with flags
// (a button's down or up) there. It needs screenDPI.
func sendMouse(x, y int32, flags uint32) bool {
	event, ok := mouseAt(x, y, flags)
	return ok && sendInput(event)
}

func sendInput(event mouseEvent) bool {
	sent, _, _ := procSendInput.Call(1, uintptr(unsafe.Pointer(&event)), unsafe.Sizeof(event))
	return sent == 1
}

// mouseAt is the event that sendMouse sends. It needs screenDPI.
func mouseAt(x, y int32, flags uint32) (mouseEvent, bool) {
	const virtualLeft, virtualTop, virtualWidth, virtualHeight = 76, 77, 78, 79
	metric := func(index uintptr) int32 {
		v, _, _ := procScreenGetSystemMetrics.Call(index)
		return int32(v)
	}
	left, top, width, height := metric(virtualLeft), metric(virtualTop), metric(virtualWidth), metric(virtualHeight)
	if width <= 1 || height <= 1 {
		return mouseEvent{}, false
	}
	event := mouseEvent{kind: inputMouse, mouse: mouseInput{
		deltaX:    int32((int64(x-left)*65535 + int64(width-1)/2) / int64(width-1)),
		deltaY:    int32((int64(y-top)*65535 + int64(height-1)/2) / int64(height-1)),
		flags:     flags | mouseEventMove | mouseEventAbsolute | mouseEventVirtualDesk,
		extraInfo: helperInputMarker,
	}}
	return event, true
}
