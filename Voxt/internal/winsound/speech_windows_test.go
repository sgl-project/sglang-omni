package winsound

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Set the stream before calling Speak. A failure to redirect must stop the
// test rather than speak to a physical output device.
func speechWAV(path string) func(*speechObject) (func(), error) {
	return func(voice *speechObject) (func(), error) {
		stream, err := newSpeechObject("{715D9C59-4442-11D2-9605-00C04F8EE628}", "{12E3CCA9-7518-44C5-A5E7-BA5A79CB929E}")
		if err != nil {
			return nil, err
		}
		wave, err := windows.GUIDFromString("{C31ADBAE-527F-4FF5-A230-F62BB61FF70C}")
		if err != nil {
			stream.release()
			return nil, err
		}
		format := waveFormat{formatTag: 1, channels: 1, samplesPerSec: 22050, avgBytesPerSec: 44100, blockAlign: 2, bitsPerSample: 16}
		name := windows.StringToUTF16Ptr(path)
		// ISpStream::BindToFile(SPFM_CREATE_ALWAYS), ISpVoice::SetOutput.
		if _, err = stream.invoke(17, uintptr(unsafe.Pointer(name)), 3, uintptr(unsafe.Pointer(&wave)), uintptr(unsafe.Pointer(&format)), 0); err != nil {
			stream.release()
			return nil, err
		}
		closeStream := func() {
			_, _ = stream.invoke(18)
			stream.release()
		}
		if _, err = voice.invoke(13, uintptr(unsafe.Pointer(stream)), 0); err != nil {
			closeStream()
			return nil, err
		}
		return closeStream, nil
	}
}

func TestSpeechIntoPrivateWAV(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	for _, text := range []string{"Read the answer out loud.", "你好，这是本地语音测试。Voice test.", "<invalid> literal text only"} {
		file := filepath.Join(t.TempDir(), "测试.wav")
		if err := speakTo(ctx, text, speechWAV(file)); err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(file)
		if err != nil || len(data) < 1024 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WAVE" || !bytes.Contains(data, []byte("data")) {
			t.Fatalf("invalid speech WAV, %d bytes: %v", len(data), err)
		}
	}
}

func TestSpeechCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	path := filepath.Join(t.TempDir(), "cancel.wav")
	redirect := func(o *speechObject) (func(), error) {
		closeStream, err := speechWAV(path)(o)
		if err == nil {
			time.AfterFunc(25*time.Millisecond, cancel)
		}
		return closeStream, err
	}
	if err := speakTo(ctx, strings.Repeat("Synthetic test sentence. ", 500), redirect); !errors.Is(err, context.Canceled) {
		t.Fatalf("speech after cancellation: %v", err)
	}
	if err := Speak(ctx, ""); !errors.Is(err, context.Canceled) {
		t.Fatalf("pre-cancelled speech: %v", err)
	}
}
