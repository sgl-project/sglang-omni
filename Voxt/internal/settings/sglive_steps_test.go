package settings

import "testing"

func TestSGLiveStepsAreOneOfTheChoices(t *testing.T) {
	for saved, want := range map[int]int{0: 50, 10: 10, 25: 25, 100: 100, 300: 300, -1: -1, -2: 50, 7: 50, 1000: 50} {
		s := Defaults()
		s.Features.SGLive.MaxSteps = saved
		if got := normalize(s).Features.SGLive.Steps(); got != want {
			t.Errorf("%d steps in the file count as %d, want %d", saved, got, want)
		}
	}
}
