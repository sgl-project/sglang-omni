package main

import (
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// This describes the packaged build, not the latest GitHub commit,
// the currently selected device or the user's downloaded weights.
type bundledBuild struct {
	commit, backend string
	asr, vad        int
}

var bundledMLX = sync.OnceValue(func() bundledBuild {
	if runtime.GOOS != "windows" {
		return bundledBuild{}
	}
	exe, err := os.Executable()
	if err != nil || len(filepath.VolumeName(exe)) != 2 {
		return bundledBuild{}
	}
	return readBundledMLX(filepath.Dir(exe))
})

func readBundledMLX(dir string) bundledBuild {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return bundledBuild{}
	}
	defer root.Close()
	sub, err := root.Lstat("omni")
	if err != nil || !sub.IsDir() || sub.Mode()&os.ModeSymlink != 0 {
		return bundledBuild{}
	}
	const name = "omni/voxt-runtime.json"
	const maxBytes = 256 << 10
	fi, err := root.Lstat(name)
	if err != nil || !fi.Mode().IsRegular() || fi.Size() > maxBytes {
		return bundledBuild{}
	}
	f, err := root.Open(name)
	if err != nil {
		return bundledBuild{}
	}
	defer f.Close()
	if stat, err := f.Stat(); err != nil || !os.SameFile(fi, stat) {
		return bundledBuild{}
	}
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	var m struct {
		Platform, Backend, MLX string
		Models                 []struct {
			ID        string
			Available bool
		}
	}
	if err != nil || len(data) > maxBytes || json.Unmarshal(data, &m) != nil || m.Platform != "windows" ||
		(m.Backend != "CUDA" && m.Backend != "CPU") || len(m.MLX) != 40 {
		return bundledBuild{}
	}
	if _, err := hex.DecodeString(m.MLX); err != nil {
		return bundledBuild{}
	}
	info := bundledBuild{commit: m.MLX[:12], backend: m.Backend}
	seen := map[string]bool{}
	for _, model := range m.Models {
		if !model.Available || seen[model.ID] {
			continue
		}
		seen[model.ID] = true
		switch {
		case strings.HasPrefix(model.ID, "asr.") && len(model.ID) > 4:
			info.asr++
		case strings.HasPrefix(model.ID, "vad.") && len(model.ID) > 4:
			info.vad++
		}
	}
	return info
}

func (b bundledBuild) detail(translator *i18n.Translator) string {
	if b.commit == "" || b.asr+b.vad == 0 {
		return ""
	}
	return translator.T("%s · %s · Supports %d models (%d for transcription, %d for speech detection).", b.commit, b.backend, b.asr+b.vad, b.asr, b.vad)
}
