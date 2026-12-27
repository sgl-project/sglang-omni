package models

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	fammodels "github.com/hehehai/actnowkit/models"
)

// fakeWheels are two wheels, and a package host that has them.
func fakeWheels(t *testing.T) (wheels []Wheel, content map[string][]byte, host http.Handler) {
	t.Helper()
	content = map[string][]byte{}
	for _, name := range []string{"cublasLt", "nvrtc"} {
		library := make([]byte, 3<<20)
		_, _ = rand.Read(library)
		var file bytes.Buffer
		archive := zip.NewWriter(&file)
		for member, data := range map[string][]byte{"nvidia/cu13/lib/" + name: library, "nvidia/cu13/lib/" + name + "-unused": nil} {
			w, err := archive.Create(member)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := w.Write(data); err != nil {
				t.Fatal(err)
			}
		}
		if err := archive.Close(); err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(file.Bytes())
		at := "ab/" + name + ".whl"
		content["/"+at], content[name] = file.Bytes(), library
		wheels = append(wheels, Wheel{Path: at, Size: int64(file.Len()), SHA256: hex.EncodeToString(sum[:]), Libraries: []string{name}})
	}
	return wheels, content, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.ServeContent(w, r, path.Base(r.URL.Path), time.Time{}, bytes.NewReader(content[r.URL.Path]))
	})
}

func startHost(t *testing.T, handler http.Handler) string {
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	return server.URL
}

// TestCUDALibraries: a model of the MLX backend is installed with NVIDIA's
// libraries, which the first one downloads and the last one's deletion removes;
// the default backend's asks no package host.
func TestCUDALibraries(t *testing.T) {
	wheels, content, files := fakeWheels(t)
	var requests atomic.Int64
	host := startHost(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		files.ServeHTTP(w, r)
	}))
	first, second, other := repoModel("first", ASR, repoSpeech), repoModel("second", ASR, repoLLM), repoModel("other", ASR, repoVAD)
	first.Backend, second.Backend, other.Backend = BackendMLX, BackendMLX, BackendExecuTorch
	e := newEnv(t, []Model{first, second, other}, Options{Wheels: wheels, Network: Network{Packages: []string{host}}})
	size := wheels[0].Size + wheels[1].Size
	older := filepath.Join(filepath.Dir(e.m.CUDADir()), "12.0.0")
	if err := os.MkdirAll(older, 0o755); err != nil {
		t.Fatal(err)
	}

	if err := e.m.Download("other"); err != nil {
		t.Fatal(err)
	}
	if s := wait(t, e.m, "other"); !s.Installed || s.Libraries != 0 || requests.Load() != 0 {
		t.Fatalf("%+v after %d requests to the package host", s, requests.Load())
	}
	if s := e.m.Status("first"); s.Libraries != size {
		t.Errorf("libraries of %d bytes, want %d", s.Libraries, size)
	}
	if err := e.m.Download("first"); err != nil {
		t.Fatal(err)
	}
	if s := e.m.Status("first"); s.Downloading && s.Total != first.Size()+size {
		t.Errorf("total %d, want %d", s.Total, first.Size()+size)
	}
	if s := wait(t, e.m, "first"); !s.Installed || s.Err != nil || s.Libraries != 0 {
		t.Fatalf("%+v", s)
	}
	entries, _ := os.ReadDir(e.m.CUDADir())
	if len(entries) != len(wheels) {
		t.Errorf("%v beside the libraries", entries)
	}
	for _, w := range wheels {
		if got, err := os.ReadFile(filepath.Join(e.m.CUDADir(), w.Libraries[0])); err != nil || !bytes.Equal(got, content[w.Libraries[0]]) {
			t.Errorf("%s: %d bytes, %v", w.Libraries[0], len(got), err)
		}
	}

	if _, err := os.Stat(older); !os.IsNotExist(err) {
		t.Errorf("an older version's libraries are kept: %v", err)
	}

	before := requests.Load()
	if err := e.m.Download("second"); err != nil {
		t.Fatal(err)
	}
	if s := wait(t, e.m, "second"); !s.Installed || requests.Load() != before {
		t.Fatalf("%+v after %d more requests", s, requests.Load()-before)
	}
	for _, id := range []string{"first", "other", "second"} {
		if _, err := os.Stat(e.m.CUDADir()); err != nil {
			t.Fatalf("before deleting %s: %v", id, err)
		}
		if _, err := e.m.Delete(ctxT(t), id, fammodels.ThisApp); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := os.Stat(filepath.Dir(e.m.CUDADir())); !os.IsNotExist(err) {
		t.Errorf("libraries kept with no model: %v", err)
	}
}

// TestCUDALibrariesMissing: the MLX weights that an earlier Voxt downloaded are
// no installed model until the libraries are there, and only those are fetched.
func TestCUDALibrariesMissing(t *testing.T) {
	wheels, _, files := fakeWheels(t)
	model := repoModel("asr", ASR, repoSpeech)
	model.Backend = BackendMLX
	e := newEnv(t, []Model{model}, Options{Wheels: wheels, Network: Network{Packages: []string{startHost(t, files)}}})
	e.fx.Install(repoSpeech)
	e.claim(t, voxtnew, repoSpeech)
	e.m.Refresh()
	if s := e.m.Status("asr"); s.Installed || s.OnDisk || s.Done != model.Size() || !s.Mine {
		t.Fatalf("%+v", s)
	}
	if err := e.m.Download("asr"); err != nil {
		t.Fatal(err)
	}
	if s := wait(t, e.m, "asr"); !s.Installed || s.Err != nil {
		t.Fatalf("%+v", s)
	}
	if e.hub.Served() != 0 {
		t.Errorf("fetched %d bytes of the model again", e.hub.Served())
	}
}

// TestWheelDownload: a download goes on where one stopped, leaves a host that
// breaks off for another, and does not keep a damaged file.
func TestWheelDownload(t *testing.T) {
	wheels, content, files := fakeWheels(t)
	wheel := wheels[0]
	want := content["/"+wheel.Path]
	var asked []string
	var mu sync.Mutex
	good := startHost(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		asked = append(asked, r.Header.Get("Range"))
		mu.Unlock()
		files.ServeHTTP(w, r)
	}))
	gone := startHost(t, http.NotFoundHandler())
	file := filepath.Join(t.TempDir(), "wheel")
	network := Network{Packages: []string{gone, good}}
	if err := os.WriteFile(file, want[:2<<20], 0o644); err != nil {
		t.Fatal(err)
	}
	var done int64
	if err := wheel.download(ctxT(t), network, file, func(n int64) { done = n }); err != nil || done != wheel.Size {
		t.Fatalf("%d of %d bytes: %v", done, wheel.Size, err)
	}
	if got, _ := os.ReadFile(file); !bytes.Equal(got, want) {
		t.Error("another file")
	}
	if last := asked[len(asked)-1]; !strings.HasPrefix(last, "bytes=2097152-") {
		t.Errorf("asked for %q", asked)
	}

	damaged := bytes.Repeat([]byte{1}, len(want))
	if err := os.WriteFile(file, damaged, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := wheel.download(ctxT(t), network, file, func(int64) {}); err == nil {
		t.Error("a damaged file passes")
	}
	if fi, _ := os.Stat(file); fi.Size() != 0 {
		t.Errorf("%d damaged bytes kept", fi.Size())
	}
	if err := wheel.download(ctxT(t), Network{Packages: []string{gone}}, file, func(int64) {}); err == nil {
		t.Error("downloaded from a host without the file")
	}
}

// TestWheelHostSlows: a host that slows down after the first part is left for
// another.
func TestWheelHostSlows(t *testing.T) {
	wheels, content, files := fakeWheels(t)
	wheel := wheels[0]
	part := wheelPart
	wheelPart = wheelProbe
	t.Cleanup(func() { wheelPart = part })
	var first, second atomic.Int64
	slows := startHost(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if first.Add(1) > 2 { // the first race and part
			<-r.Context().Done()
			return
		}
		files.ServeHTTP(w, r)
	}))
	steady := startHost(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if second.Add(1) == 1 {
			<-r.Context().Done() // loses the first race
			return
		}
		files.ServeHTTP(w, r)
	}))
	file := filepath.Join(t.TempDir(), "wheel")
	if err := wheel.download(ctxT(t), Network{Packages: []string{slows, steady}}, file, func(int64) {}); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(file); !bytes.Equal(got, content["/"+wheel.Path]) {
		t.Error("another file")
	}
}

// TestCUDACancel: a cancelled download of the libraries keeps what came, and
// deleting the model removes that too.
func TestCUDACancel(t *testing.T) {
	wheels, content, files := fakeWheels(t)
	reached := make(chan struct{})
	host := startHost(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/"+wheels[1].Path {
			files.ServeHTTP(w, r)
			return
		}
		if r.Header.Get("Range") == "bytes=0-1048575" { // the race
			files.ServeHTTP(w, r)
			return
		}
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(content[r.URL.Path][:1<<20])
		_ = http.NewResponseController(w).Flush()
		close(reached)
		<-r.Context().Done()
	}))
	model := repoModel("asr", ASR, repoSpeech)
	model.Backend = BackendMLX
	e := newEnv(t, []Model{model}, Options{Wheels: wheels, Network: Network{Packages: []string{host}}})
	if err := e.m.Download("asr"); err != nil {
		t.Fatal(err)
	}
	<-reached
	e.m.Cancel("asr")
	s := e.m.Status("asr")
	if s.Installed || s.Err != nil || s.Done != model.Size() || s.Libraries != wheels[1].Size {
		t.Fatalf("%+v", s)
	}
	if _, err := os.Stat(filepath.Join(e.m.CUDADir(), "nvrtc.whl")); err != nil {
		t.Error(err)
	}
	if _, err := e.m.Delete(context.Background(), "asr", fammodels.ThisApp); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(e.m.CUDADir()); !os.IsNotExist(err) {
		t.Errorf("libraries kept: %v", err)
	}
}

// TestCUDAWheels: every pinned wheel has a complete entry, and MLX is built
// with the CUDA Toolkit they are of.
func TestCUDAWheels(t *testing.T) {
	for system, wheels := range cudaWheels {
		for _, w := range wheels {
			if w.Size <= 0 || len(w.SHA256) != 64 || len(w.Libraries) == 0 || !strings.HasSuffix(w.Path, ".whl") || strings.HasPrefix(w.Path, "/") {
				t.Errorf("%s: %+v", system, w)
			}
		}
	}
	script, err := os.ReadFile("../../../sglang_omni_mlx/native/scripts/fetch_cuda_windows.ps1")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(script), "$Version = '"+cudaVersion+"'") {
		t.Errorf("fetch_cuda_windows.ps1 fetches another CUDA Toolkit than %s", cudaVersion)
	}
}
