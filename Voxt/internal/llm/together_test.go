package llm

import (
	"sync"
	"testing"
	"time"
)

// TestTogether: every index runs once, never more than most at a time.
func TestTogether(t *testing.T) {
	for _, most := range []int{0, 1, 3} {
		var mu sync.Mutex
		ran, now, peak := map[int]int{}, 0, 0
		want := max(most, 1)
		full, once := make(chan struct{}), sync.Once{}
		Together(10, most, func(i int) {
			mu.Lock()
			ran[i]++
			now++
			peak = max(peak, now)
			if now >= want {
				once.Do(func() { close(full) })
			}
			mu.Unlock()
			// stays until want calls run at once; one that waits 2 s in vain lets them all go, and the peak then fails the test
			select {
			case <-full:
			case <-time.After(2 * time.Second):
				once.Do(func() { close(full) })
			}
			mu.Lock()
			now--
			mu.Unlock()
		})
		if len(ran) != 10 {
			t.Fatalf("most %d: ran %v", most, ran)
		}
		if peak != want {
			t.Errorf("most %d: %d at once, want %d", most, peak, want)
		}
	}
}
