//go:build windows

package main

// The press gate of screen.act (the Mac helper's PressGate).

import (
	"sync"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// pressGate is the one place that decides between a press, job.cancel and the
// user's input, all under one lock: what comes first wins. It holds the one act
// that runs and answers it once (the Mac helper's PressGate).
type pressGate struct {
	mu       sync.Mutex
	watches  int
	watching bool
	input    bool
	closed   bool
	act      *gateAct
	// prompt says whether Windows asks the user something (systemAsks).
	prompt func() bool
}

type gateAct struct {
	job    string
	watch  int
	answer func(proto.ScreenActResult)
	// via is set once the control may have been pressed.
	via string
	// release puts back what the press holds: the mouse button.
	release func()
}

// watch starts a new watch, which forgets the input so far, or ends it.
func (g *pressGate) watch(on bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.watches++
	g.watching = on
	g.input = false
}

// waiting reports whether the watch still waits for its first input.
func (g *pressGate) waiting() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.watching && !g.input
}

// userInput notes the user's input; true for the first of a watch.
func (g *pressGate) userInput() bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if !g.watching || g.input {
		return false
	}
	g.input = true
	return true
}

// begin registers an act; answer is called once, also after a cancel.
func (g *pressGate) begin(job string, answer func(proto.ScreenActResult)) *proto.Error {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.act != nil {
		return proto.Errorf(proto.CodeBusy, "Another screen.act runs already")
	}
	if !g.watching {
		return proto.Errorf(proto.CodeBadRequest, "screen.act needs screen.watch on")
	}
	g.act = &gateAct{job: job, watch: g.watches, answer: answer}
	return nil
}

// stopped is why job may do nothing any more, or nil.
func (g *pressGate) stopped(job string) *proto.ScreenActResult {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.stop(job)
}

// post runs event unless job is stopped or Windows asks the user something,
// else says why. With via, event may press the control. release runs exactly
// once: as the act ends, or as the helper exits. event runs under the lock, so
// that a stop handled first always wins: keep it to posting.
func (g *pressGate) post(job, via string, release func(), event func()) *proto.ScreenActResult {
	asks := g.prompt != nil && g.prompt() // outside the lock, which the user's input waits for
	g.mu.Lock()
	defer g.mu.Unlock()
	if why := g.stop(job); why != nil {
		return why
	}
	if asks {
		r := missSystemPrompt.actResult()
		return &r
	}
	g.act.via = via
	g.act.release = release
	event()
	return nil
}

// finish ends job with result; a stop wins as long as nothing was pressed.
func (g *pressGate) finish(job string, result proto.ScreenActResult) {
	g.end(job, func(act *gateAct) proto.ScreenActResult {
		if act.via == "" {
			if why := g.stop(job); why != nil {
				return *why
			}
		}
		return result
	})
}

// cancel ends job at once, whatever it waits for; false when it does not run.
func (g *pressGate) cancel(job string) bool {
	return g.end(job, func(act *gateAct) proto.ScreenActResult {
		if act.via == "" {
			return gateCancelled
		}
		return proto.ScreenActResult{Result: proto.ScreenUnsure, Message: "Stopped while the control was pressed", Via: act.via}
	})
}

// close is the helper's exit: nothing is posted any more but the release.
func (g *pressGate) close() {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.closed = true
	if g.act != nil && g.act.release != nil {
		g.act.release()
		g.act.release = nil
	}
}

var gateCancelled = proto.ScreenActResult{Result: proto.ScreenRefused, Reason: proto.ScreenCancelled}

// stop is under the lock.
func (g *pressGate) stop(job string) *proto.ScreenActResult {
	if g.closed || g.act == nil || g.act.job != job {
		r := gateCancelled
		return &r
	}
	if !g.watching || g.act.watch != g.watches {
		r := missNotWatching.actResult()
		return &r
	}
	if g.input {
		return &proto.ScreenActResult{Result: proto.ScreenRefused, Reason: proto.ScreenUserInput}
	}
	return nil
}

func (g *pressGate) end(job string, result func(*gateAct) proto.ScreenActResult) bool {
	g.mu.Lock()
	act := g.act
	if act == nil || act.job != job {
		g.mu.Unlock()
		return false
	}
	if act.release != nil {
		act.release()
	}
	r := result(act)
	g.act = nil
	g.mu.Unlock()
	act.answer(r)
	return true
}
