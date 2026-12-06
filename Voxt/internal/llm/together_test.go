package llm

import (
	"sync"
	"testing"
	"time"
)

// TestTogether: every index runs once, most at a time and never more.
// A call stays until most of them run at once; one that waits 2 s in vain
// lets them all go, and the peak then fails the test.
func TestTogether(t *testing.T) {
	for _, most := range []int{0, 1, 3} {
		var mu sync.Mutex
		var once sync.Once
		full := make(chan struct{})
		ran, now, peak := map[int]int{}, 0, 0
		Together(10, most, func(i int) {
			mu.Lock()
			ran[i]++
			now++
			peak = max(peak, now)
			if now >= max(most, 1) {
				once.Do(func() { close(full) })
			}
			mu.Unlock()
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
		if want := max(most, 1); peak != want {
			t.Errorf("most %d: %d at once, want %d", most, peak, want)
		}
	}
}
