package sglivetest

import (
	"path/filepath"
	"strings"
	"testing"
)

// A permission probe can read the file while the test changes the answer.
// Readers must see the whole old answer or the whole new one, never a
// truncated file that looks like invalid JSON.
func TestGatewayWriteIsAtomic(t *testing.T) {
	g := NewGateway(t, "")
	path := filepath.Join(g.dir, "permissions")
	payload := strings.Repeat("x", 1<<20)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for range 10 {
			g.write(t, "permissions", payload)
		}
	}()
	for {
		select {
		case <-done:
			return
		default:
		}
		data, err := readProbeFile(path)
		if err != nil {
			<-done
			t.Fatal(err)
		}
		if len(data) != len(payload) && len(data) != len(`{"accessibility": true, "screen_recording": true, "input_monitoring": true}`) {
			<-done
			t.Fatalf("a probe read a partial permissions file of %d bytes", len(data))
		}
	}
}
