package macx

import (
	"errors"
	"io"
)

// ErrNoAudioFile means audio files are not read or written off macOS.
var ErrNoAudioFile = errors.New("macx: audio files need macOS")

// EncodeAAC writes the WAV at wav as AAC in an M4A file at out (afconvert,
// average bit rate: speech about 25 kbps, silence about 0.5 kbps).
func EncodeAAC(wav, out string) error { return encodeAAC(wav, out) }

// AudioFile decodes an audio file macOS can read (ExtAudioFile) as mono
// samples at the file's own rate. It is a MyGo audio.Decoder; one
// goroutine uses it at a time.
type AudioFile struct {
	ref     uintptr
	rate    int
	length  int64
	scratch []int16
}

// OpenAudioFile opens the audio file at path for decoding.
func OpenAudioFile(path string) (*AudioFile, error) { return openAudioFile(path) }

// SampleRate is the file's frames per second.
func (f *AudioFile) SampleRate() int { return f.rate }

// Channels is 1: the file is mixed down to mono.
func (f *AudioFile) Channels() int { return 1 }

// Len is the file's length in frames.
func (f *AudioFile) Len() int64 { return f.length }

// Read decodes the next frames into buf, with io.EOF at the end.
func (f *AudioFile) Read(buf []float32) (int, error) {
	if len(buf) == 0 {
		return 0, nil
	}
	if cap(f.scratch) < len(buf) {
		f.scratch = make([]int16, len(buf))
	}
	s := f.scratch[:len(buf)]
	n, err := f.read(s)
	for i := range n {
		buf[i] = float32(s[i]) / 32768
	}
	if n == 0 && err == nil {
		err = io.EOF
	}
	return n, err
}

// SetPosition moves to frame, counted from the start.
func (f *AudioFile) SetPosition(frame int64) error { return f.seek(frame) }

// Close releases the file.
func (f *AudioFile) Close() error { return f.close() }

// ReadAudioFile decodes the whole audio file at path as PCM16 mono
// (little-endian) and returns its rate.
func ReadAudioFile(path string) ([]byte, int, error) {
	f, err := OpenAudioFile(path)
	if err != nil {
		return nil, 0, err
	}
	samples := make([]int16, 0, max(f.length, 0))
	chunk := make([]int16, 64*1024)
	for {
		n, err := f.read(chunk)
		samples = append(samples, chunk[:n]...)
		if err != nil {
			return nil, 0, errors.Join(err, f.Close())
		}
		if n == 0 {
			break
		}
	}
	pcm := make([]byte, 2*len(samples))
	for i, s := range samples {
		pcm[2*i], pcm[2*i+1] = byte(s), byte(s>>8)
	}
	return pcm, f.rate, f.Close()
}
