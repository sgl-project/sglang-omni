//go:build !darwin && !windows

package macx

import "context"

type audioRef = uintptr

func encodeAAC(context.Context, string, string) error { return ErrNoAudioFile }

func openAudioFile(string) (*AudioFile, error) { return nil, ErrNoAudioFile }

func (f *AudioFile) read([]int16) (int, error) { return 0, ErrNoAudioFile }

func (f *AudioFile) seek(int64) error { return ErrNoAudioFile }

func (f *AudioFile) close() error { return nil }
