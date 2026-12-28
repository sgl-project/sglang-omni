package settings

import "testing"

func TestSGLiveStepsAreOneOfTheChoices(t *testing.T) {
	for saved, want := range map[int]int{0: 25, 10: 10, 100: 100, -1: 25, 7: 25, 1000: 25} {
		s := Defaults()
		s.Features.SGLive.MaxSteps = saved
		if got := normalize(s).Features.SGLive.Steps(); got != want {
			t.Errorf("%d steps in the file count as %d, want %d", saved, got, want)
		}
	}
}
