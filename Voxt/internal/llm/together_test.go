package llm

import (
	"sync"
	"testing"
	"time"
)

// TestTogether: every index runs once, never more than most at a time;
// each call waits until most are running (or a second has passed).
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
			if now == max(most, 1) {
				once.Do(func() { close(full) })
			}
			mu.Unlock()
			select {
			case <-full:
			case <-time.After(time.Second):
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
