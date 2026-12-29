// Command runtime-map derives each desktop package from the model specs the
// app actually runs. It never downloads a model or executes a staged binary.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
)

type model struct {
	ID, Kind, Repo, Revision, Binary, TuningSHA256 string
	Available                                      bool
	Reason                                         string
	Languages                                      []string
	ASR                                            *omni.ASRTuning
	VAD                                            *omni.VADTuning
}

type runtimeMap struct {
	Platform, Backend, MLX     string
	Patches, Servers, Required []string
	Models                     []model
}

var validServer = regexp.MustCompile("^[a-z][a-z0-9_]*_server$")
var validCommit = regexp.MustCompile("^[0-9a-f]{40}$")
var mlxSetting = regexp.MustCompile("(?m)^mlx_commit=([0-9a-f]{40})\\r?$")

func pinnedMLX(dir string) (string, error) {
	script, err := os.ReadFile(filepath.Join(dir, "scripts", "build_runtime.sh"))
	if err != nil {
		return "", err
	}
	found := mlxSetting.FindAllSubmatch(script, -1)
	if len(found) != 1 {
		return "", fmt.Errorf("expected one full mlx_commit in scripts/build_runtime.sh")
	}
	return string(found[0][1]), nil
}

// Derive package files by model kind, not by a second hand-maintained
// list. Reject new unreviewed Windows backends instead of silently
// omitting them from releases.
func project(platform string, specs []omni.Spec) (runtimeMap, error) {
	m := runtimeMap{Platform: platform}
	suffix := ""
	switch platform {
	case "darwin":
		m.Backend = "Metal"
	case "windows":
		m.Backend = "CUDA"
		suffix = ".exe"
	default:
		return m, fmt.Errorf("unsupported platform %q", platform)
	}
	seen := map[string]bool{}
	for _, spec := range specs {
		name := spec.Binary
		if name == "" {
			name = filepath.Base(omni.ServerBinary)
		}
		if !validServer.MatchString(name) || spec.ID == "" || spec.Kind == "" || seen[spec.ID] ||
			!validCommit.MatchString(spec.Revision) || spec.Repo == "" || (spec.ASR == nil) == (spec.VAD == nil) {
			return m, fmt.Errorf("invalid or duplicate model spec %q (%q)", spec.ID, name)
		}
		seen[spec.ID] = true
		data, err := json.Marshal(spec)
		if err != nil {
			return m, err
		}
		hash := sha256.Sum256(data)
		item := model{ID: spec.ID, Kind: spec.Kind, Repo: spec.Repo, Revision: spec.Revision,
			Binary: name + suffix, TuningSHA256: hex.EncodeToString(hash[:]), Available: spec.RunsOn(platform),
			Languages: spec.Languages, ASR: spec.ASR, VAD: spec.VAD}
		if !item.Available {
			return m, fmt.Errorf("unmapped %s model %s (%s): verify the backend and update Spec.RunsOn", platform, spec.ID, spec.Kind)
		}
		if !slices.Contains(m.Required, item.Binary) {
			m.Required = append(m.Required, item.Binary)
		}
		// These are already copied by their dedicated build steps.
		switch name {
		case filepath.Base(omni.ServerBinary), filepath.Base(omni.CPUBinary), "silero_vad_server":
		default:
			if !slices.Contains(m.Servers, name) {
				m.Servers = append(m.Servers, name)
			}
		}
		m.Models = append(m.Models, item)
	}
	for _, id := range []string{omni.ASRAccurate, omni.VADSilero, omni.ASRXASR} {
		if !seen[id] {
			return m, fmt.Errorf("missing base model %s", id)
		}
	}
	m.Required = append(m.Required, "meeting_voice_encoder"+suffix, "silero_vad_v5.onnx")
	if platform == "windows" {
		m.Required = append(m.Required, "mlx.dll", "onnxruntime.dll", "voxtnew-speaker.exe")
	} else {
		m.Required = append(m.Required, "libmlx.dylib", "mlx.metallib", "libonnxruntime.dylib")
	}
	slices.Sort(m.Required)
	slices.Sort(m.Servers)
	return m, nil
}

func (m *runtimeMap) native(dir string) error {
	pin, err := pinnedMLX(dir)
	if err != nil {
		return err
	}
	m.MLX = pin
	folders := []string{"mlx-patches"}
	if m.Platform == "windows" {
		folders = append(folders, "mlx-patches-windows")
	}
	for _, folder := range folders {
		root := filepath.Join(dir, "scripts", folder)
		entries, err := os.ReadDir(root)
		if err != nil {
			return err
		}
		for _, item := range entries {
			if item.IsDir() || !strings.HasSuffix(item.Name(), ".patch") {
				continue
			}
			data, err := os.ReadFile(filepath.Join(root, item.Name()))
			if err != nil {
				return err
			}
			sum := sha256.Sum256([]byte(strings.ReplaceAll(string(data), "\r\n", "\n")))
			m.Patches = append(m.Patches, fmt.Sprintf("%s/%s %x", folder, item.Name(), sum))
		}
	}
	return nil
}

func (m runtimeMap) verify(bin string) error {
	var missing []string
	for _, name := range m.Required {
		st, err := os.Stat(filepath.Join(bin, name))
		if err != nil || !st.Mode().IsRegular() || st.Size() == 0 {
			missing = append(missing, name)
		}
	}
	if len(missing) > 0 {
		return fmt.Errorf("missing or empty runtime files for %s: %s", m.Platform, strings.Join(missing, ", "))
	}
	return nil
}

func run() error {
	platform := flag.String("platform", "", "darwin or windows")
	native := flag.String("native", "../sglang_omni_mlx/native", "path to the shared native runtime source")
	servers := flag.Bool("servers", false, "print dedicated server stems for the packaging scripts")
	bin := flag.String("verify", "", "check the staged bin directory before emitting its manifest")
	flag.Parse()
	m, err := project(*platform, omni.Models())
	if err != nil {
		return err
	}
	if err = m.native(*native); err != nil {
		return err
	}
	if *bin != "" {
		if err = m.verify(*bin); err != nil {
			return err
		}
	}
	if *servers {
		fmt.Println(strings.Join(m.Servers, " "))
		return nil
	}
	output := json.NewEncoder(os.Stdout)
	output.SetIndent("", "  ")
	return output.Encode(m)
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "runtime-map:", err)
		os.Exit(1)
	}
}
