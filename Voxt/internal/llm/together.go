package llm

import "sync"

// PartsTogether is how many requests of one long job (a dictation's
// parts, a meeting's correction batches or summary windows) a remote
// service is asked at once (settings.CleanTuning.PartsTogether).
const PartsTogether = 4

// Together runs ask for 0 to n-1, at most most at a time (at least one),
// and returns when every call has. The calls start in order, so one at a
// time is 0 to n-1 in turn: a meeting's correction with turns carries
// each batch's answer to the next.
func Together(n, most int, ask func(i int)) {
	slots := make(chan struct{}, max(most, 1))
	var wg sync.WaitGroup
	for i := range n {
		slots <- struct{}{}
		wg.Go(func() {
			defer func() { <-slots }()
			ask(i)
		})
	}
	wg.Wait()
}
