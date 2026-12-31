//go:build windows

package main

import (
	"bufio"
	"bytes"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// lockedBuffer is the helper's output, read while it is written.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// TestWaitForRestoreWaitsForThePaste: textio.waitForRestore answers only
// once a paste under way has given the clipboard back.
func TestWaitForRestoreWaitsForThePaste(t *testing.T) {
	automation, err := startAutomationThread()
	if err != nil {
		t.Fatal(err)
	}
	defer automation.close()
	out := &lockedBuffer{}
	server := &helperServer{output: bufio.NewWriter(out), shutdown: make(chan struct{}), jobs: map[string]*helperJob{}, automation: automation}

	pasting, restored := make(chan struct{}), make(chan struct{})
	go automation.call(func(*comObject) { // a paste: its clipboard is back once restored closes
		close(pasting)
		<-restored
	})
	<-pasting
	answered := make(chan struct{})
	go func() {
		server.serveTextIO(proto.Message{ID: "w1", Method: proto.MethodTextWaitForRestore})
		close(answered)
	}()
	select {
	case <-answered:
		t.Fatalf("answered while the paste still held the clipboard: %s", out.String())
	case <-time.After(100 * time.Millisecond):
	}
	close(restored)
	select {
	case <-answered:
	case <-time.After(5 * time.Second):
		t.Fatal("no answer after the clipboard was restored")
	}
	if got := out.String(); !strings.Contains(got, `"id":"w1"`) || strings.Contains(got, `"error"`) {
		t.Fatalf("answer %s", got)
	}
}
