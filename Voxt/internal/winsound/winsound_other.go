//go:build !windows

package winsound

// Voice is a sound that plays.
type Voice struct{ done chan struct{} }

// Play fails off Windows (ErrUnsupported).
func Play(left, right []float32, rate int, volume float64) (*Voice, error) {
	return nil, ErrUnsupported
}

// Stop ends the sound now.
func (v *Voice) Stop() {}

// Done is closed once the sound has ended.
func (v *Voice) Done() <-chan struct{} { return v.done }
