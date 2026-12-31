package macx

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Windows' AAC encoder expects 44.1 or 48 kHz. The source reader resamples
// meeting audio and supplies timestamps for the sink writer. Publish only
// after reopening and checking the completed file. A failure keeps the WAV.
func encodeAAC(ctx context.Context, wav, out string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	input, err := localMediaPath(wav)
	if err != nil {
		return err
	}
	dir, err := os.MkdirTemp(filepath.Dir(out), ".voxt-aac-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	// The sink chooses its container from the extension, not .m4a.part.
	path := filepath.Join(dir, "track.m4a")
	result := make(chan error, 1)
	go func() {
		result <- withMedia(func() error {
			src, err := openMediaSource(input, 48000)
			if err != nil {
				return err
			}
			defer src.close()
			if src.ticks <= 0 {
				return errors.New("missing source duration")
			}
			if err = writeAAC(ctx, src, path); err != nil {
				return err
			}
			check, err := openMediaSource(path, 16000)
			if err != nil {
				return err
			}
			defer check.close()
			if delta := check.ticks - src.ticks; delta < -mfTicks/10 || delta > mfTicks/10 || check.ticks <= 0 {
				return fmt.Errorf("AAC duration mismatch: %d ticks", delta)
			}
			// Check every encoded packet. In particular, never replace a kept
			// recording when a truncated file only has a plausible header.
			var count int64
			stream := mediaStream{source: check, trimTo: -1}
			for !check.end {
				if err := ctx.Err(); err != nil {
					return err
				}
				if err := stream.load(); err != nil {
					return err
				}
				count += int64(len(stream.pending))
				stream.pending = stream.pending[:0]
			}
			if delta := count*mfTicks/16000 - src.ticks; count == 0 || delta < -mfTicks/10 || delta > mfTicks/10 {
				return fmt.Errorf("AAC audio length mismatch: %d ticks", delta)
			}
			return ctx.Err()
		})
	}()
	if err = <-result; err != nil {
		return err
	}
	if err = ctx.Err(); err != nil {
		return err
	}
	return os.Rename(path, out)
}

func writeAAC(ctx context.Context, src *mediaSource, path string) error {
	const addStream = 3
	const inputType = 4
	const start = 5
	const write = 6
	const finalize = 11
	dest, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return err
	}
	var sink *mfObject
	if err = mfInvoke(mfOpenSink, uintptr(unsafe.Pointer(dest)), 0, 0, uintptr(unsafe.Pointer(&sink))); err != nil {
		return err
	}
	defer sink.release()
	out, err := mfAudioType(48000, true)
	if err != nil {
		return err
	}
	defer out.release()
	var stream uint32
	if err = sink.call(addStream, uintptr(unsafe.Pointer(out)), uintptr(unsafe.Pointer(&stream))); err != nil {
		return err
	}
	if err = sink.call(inputType, uintptr(stream), uintptr(unsafe.Pointer(src.format)), 0); err != nil {
		return err
	}
	if err = sink.call(start); err != nil {
		return err
	}
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		sample, _, err := src.next()
		if err != nil {
			return err
		}
		if sample == nil {
			break
		}
		err = sink.call(write, uintptr(stream), uintptr(unsafe.Pointer(sample)))
		sample.release()
		if err != nil {
			return err
		}
	}
	return sink.call(finalize)
}
