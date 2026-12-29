package meeting

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// A kept recording becomes AAC (.m4a) once the meeting is done, after its
// final pass if it has one: about a tenth of the WAV's size. Everything
// before reads the WAVs: capture, alignment, recovery and the first final
// pass. Done comes first, so a slow afconvert only delays the M4A.

// compressTimeout bounds encoding a track of the given length: about 20
// times what afconvert takes (3 s an hour), and 10 s to start.
func compressTimeout(audio time.Duration) time.Duration {
	return 10*time.Second + audio/60
}

// compressMu keeps two passes over one folder from writing the same .part.
var compressMu sync.Mutex

// trackSources are the tracks a meeting folder can hold.
var trackSources = []Source{SourceMic, SourceSystem}

// wavHeader is the size of the WAV header archive.go writes.
const wavHeader = 44

// trackPath is src's recording in dir: its .m4a once compressed, else its .wav.
func trackPath(dir string, src Source) string {
	path, _ := trackFile(dir, src)
	return path
}

// trackFile is trackPath, and whether that file holds audio.
func trackFile(dir string, src Source) (string, bool) {
	m4a := filepath.Join(dir, string(src)+".m4a")
	if st, err := os.Stat(m4a); err == nil {
		return m4a, st.Size() > 0
	}
	wav := filepath.Join(dir, string(src)+".wav")
	st, err := os.Stat(wav)
	return wav, err == nil && st.Size() > wavHeader
}

// compressLater compresses a done meeting's recording in the background if
// it is kept. Its context is its own: a caller's may end first (the final
// pass's ends with the correction that follows it); the timeout bounds it.
func (m *Manager) compressLater(mt store.Meeting) {
	m.mu.Lock()
	cfg := m.cfg // correctOverlap changes under mu
	m.mu.Unlock()
	m.compressing.Go(func() { compressKept(context.Background(), cfg, mt) })
}

func compressKept(ctx context.Context, cfg Config, mt store.Meeting) {
	if mt.Audio == "" || !(cfg.Privacy().KeepAudio || fromStoreMode(mt.Mode).KeepsAudio()) {
		return
	}
	compressTracks(ctx, cfg, filepath.Join(cfg.Dir, mt.Audio))
}

// compressTracks turns each track's WAV in dir into an .m4a with
// cfg.Compress; a track it fails on keeps its WAV.
func compressTracks(ctx context.Context, cfg Config, dir string) {
	if cfg.Compress == nil {
		return
	}
	compressMu.Lock()
	defer compressMu.Unlock()
	for _, src := range trackSources {
		if err := compressTrack(ctx, cfg.Compress, dir, src); err != nil && cfg.Warn != nil {
			cfg.Warn(fmt.Sprintf("meeting: compressing the %s track failed, keeping its WAV: %v", src, err))
		}
	}
}

func compressTrack(ctx context.Context, compress func(ctx context.Context, wav, out string) error, dir string, src Source) error {
	wav := filepath.Join(dir, string(src)+".wav")
	m4a := filepath.Join(dir, string(src)+".m4a")
	st, err := os.Stat(wav)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	if st.Size() <= wavHeader {
		return os.Remove(wav) // no audio to keep
	}
	// The .m4a appears only by rename, so one that exists is complete: a
	// crash between the rename and the WAV's removal left both.
	if _, err := os.Stat(m4a); os.IsNotExist(err) {
		part := m4a + ".part"
		audio := time.Duration((st.Size()-wavHeader)/asr.BytesPerSecond) * time.Second
		ctx, cancel := context.WithTimeout(ctx, compressTimeout(audio))
		err := compress(ctx, wav, part)
		cancel()
		if err != nil {
			return errors.Join(err, removePart(part))
		}
		if err := os.Rename(part, m4a); err != nil {
			return errors.Join(err, removePart(part))
		}
	} else if err != nil {
		return err
	}
	return os.Remove(wav)
}

func removePart(path string) error {
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}
