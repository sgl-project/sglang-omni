package llm

import "sync"

// PartsTogether is how many requests of one long job (a dictation's
// parts, a meeting's correction batches or summary windows) a remote
// service is asked at once (settings.CleanTuning.PartsTogether).
const PartsTogether = 4

// Together runs ask for 0 to n-1, at most most at a time (at least one),
// and returns when every call has. The calls start in order, so one at a
// time is 0 to n-1 in turn.
func Together(n, most int, ask func(i int)) {
	slots := make(chan struct{}, max(most, 1))
	var wg sync.WaitGroup
	var (
		panicOnce sync.Once
		panicVal  any
		panicked  bool
	)
	for i := range n {
		slots <- struct{}{}
		wg.Go(func() {
			defer func() {
				if rec := recover(); rec != nil {
					panicOnce.Do(func() {
						panicVal = rec
						panicked = true
					})
				}
				<-slots
			}()
			ask(i)
		})
	}
	wg.Wait()
	if panicked {
		panic(panicVal)
	}
}
