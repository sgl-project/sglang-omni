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
		Together(10, most, func(i int) {
			mu.Lock()
			ran[i]++
			now++
			peak = max(peak, now)
			mu.Unlock()
			time.Sleep(5 * time.Millisecond)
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
