package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Exercise generated local media on a Windows host with the Media Feature Pack.
func TestWindowsLocalMediaFixtures(t *testing.T) {
	dir := os.Getenv("VOXT_TEST_MEDIA_FIXTURES")
	if dir == "" {
		t.Skip("set VOXT_TEST_MEDIA_FIXTURES to a directory of synthetic audio and video files")
	}
	files, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	count := 0
	for _, f := range files {
		switch strings.ToLower(filepath.Ext(f.Name())) {
		case ".m4a", ".mp3", ".mp4", ".mov", ".wav", ".flac", ".aac", ".aiff", ".caf":
		default:
			continue
		}
		count++
		t.Run(f.Name(), func(t *testing.T) {
			pcm, err := decodeAudio(filepath.Join(dir, f.Name()))
			if err != nil || len(pcm) < 3200 || len(pcm)%2 != 0 {
				t.Fatalf("PCM bytes %d: %v", len(pcm), err)
			}
			loud := false
			for i := 1; i < len(pcm); i += 2 {
				if pcm[i] > 1 && pcm[i] < 254 {
					loud = true
					break
				}
			}
			if !loud {
				t.Error("unexpected silence")
			}
			t.Logf("%d frames, %.3fs", len(pcm)/2, float64(len(pcm))/32000)
		})
	}
	if count == 0 {
		t.Fatal("no synthetic fixture files")
	}
}
