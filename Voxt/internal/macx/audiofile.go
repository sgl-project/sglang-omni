package macx

import (
	"context"
	"errors"
	"io"
	"path/filepath"
)

// ErrNoAudioFile is returned off macOS: only macOS reads and writes audio files here.
var ErrNoAudioFile = errors.New("macx: audio files need macOS")

// EncodeAAC transcodes the WAV file wav to an M4A (AAC) file at out, with
// afconvert at an average bit rate; cancelling ctx stops afconvert.
func EncodeAAC(ctx context.Context, wav, out string) error {
	// A relative name starting with "-" would be an option to afconvert.
	wav, err := filepath.Abs(wav)
	if err != nil {
		return err
	}
	if out, err = filepath.Abs(out); err != nil {
		return err
	}
	return encodeAAC(ctx, wav, out)
}

// AudioFile decodes an audio file macOS can read (ExtAudioFile) as mono
// samples at the file's own rate. It is a MyGo audio.Decoder, not safe for
// concurrent use.
type AudioFile struct {
	ref     uintptr
	rate    int
	length  int64
	scratch []int16
	pcm     []int16
	pos     int
}

// OpenAudioFile opens the audio file at path for decoding.
func OpenAudioFile(path string) (*AudioFile, error) { return openAudioFile(path) }

// SampleRate is the file's frames per second.
func (f *AudioFile) SampleRate() int { return f.rate }

// Channels is 1: the output is mono.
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
	pcm := make([]byte, 0, 2*max(f.length, 0))
	chunk := make([]int16, 64*1024)
	for {
		n, err := f.read(chunk)
		for _, s := range chunk[:n] {
			pcm = append(pcm, byte(s), byte(s>>8))
		}
		if err != nil {
			return nil, 0, errors.Join(err, f.Close())
		}
		if n == 0 {
			break
		}
	}
	return pcm, f.rate, f.Close()
}
