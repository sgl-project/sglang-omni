package models

// NVIDIA's CUDA libraries, which MLX loads on Windows and Linux. Voxt does not
// ship them: they come from PyPI with the first model of BackendMLX, and are
// deleted with the last.

import (
	"archive/zip"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"slices"
	"time"

	"github.com/hehehai/actnowkit/hfhub"
)

// Wheel is one of NVIDIA's packages on PyPI, a zip archive.
type Wheel struct {
	// Path is its place on every package host.
	Path   string
	Size   int64
	SHA256 string
	// Libraries are the names of the files MLX loads from it.
	Libraries []string
}

// PyPI has the wheels, and PyPIMirrors the same files at the same paths.
const PyPI = "https://files.pythonhosted.org/packages"

var PyPIMirrors = []string{"https://mirrors.aliyun.com/pypi/packages", "https://repo.huaweicloud.com/repository/pypi/packages"}

// cudaVersion is the CUDA Toolkit of cudaWheels, the one that
// sglang_omni_mlx/native/scripts/fetch_cuda_windows.ps1 builds MLX with.
const cudaVersion = "13.5.1"

// cudaWheels are the packages of each system (runtime.GOOS). mlx.dll loads a
// library when it first calls it, and no speech model calls cuSOLVER; on Linux
// MLX does not start without it and the libraries it needs.
var cudaWheels = map[string][]Wheel{
	"windows": {
		{"a9/c8/1cffcc871945b15f841dc38b0667cc9c47581e355765f6a334e5718bdf5f/nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl", 382714188, "d588500dea1bbb55139862456cfb9d869c984ffd408a28f04351a47f19eec3b0", []string{"cublasLt64_13.dll"}},
		{"29/cc/bcf51cdb1086e551c63af58ec0cd2d2bdf97c1e7319f7f751ef7cd028375/nvidia_cufft-12.5.0.65-py3-none-win_amd64.whl", 165610015, "4c14de5c90208d5d50c1e2edaa2be6777d9bc7938974a55add94606c0ce20ef7", []string{"cufft64_12.dll"}},
		{"9c/ee/fe8d7ad2c5b1622f468679ac61f2d45e046c93e9c53db5a22e8049ce1a02/nvidia_cuda_nvrtc-13.5.79-py3-none-win_amd64.whl", 50215425, "2c0103d6359b7e4cc772545e61cc0e0c7eb2cc5c20065bd6439293f20eea969f", []string{"nvrtc64_130_0.dll", "nvrtc-builtins64_135.dll"}},
	},
	"linux": {
		{"04/00/2e4c5fea10635a4c722f5d6e6b854ab6846ece521c0f78c6fe873a84e937/nvidia_cublas-13.11.0.59-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl", 401110711, "f174229685d908a1c98313d1ac6c9acb7e5072d6c8c3830c237deb8ea3789ad8", []string{"libcublasLt.so.13", "libcublas.so.13"}},
		{"ed/fc/8a5998eb1f67f170f761589ae9b353edc0ae4ebb7ff5270d8a25db4c23f5/nvidia_cufft-12.5.0.65-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl", 166236846, "f56d38bf5c3bd3cb31328384f4070700fd145cce6e62efc3e39f587855cae4bc", []string{"libcufft.so.12"}},
		{"8e/1d/dcba3aded6bd4a14f9dea04e701681969a2fdfe59e8e5eeb3c5559dcc294/nvidia_cuda_nvrtc-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl", 58985366, "6aa9dc4ff34175ec50027965859672e10adeab03aecf8b1cf67ca37b2764b313", []string{"libnvrtc.so.13", "libnvrtc-builtins.so.13.5"}},
		{"98/19/12a917735ae1db05dfbaaf0f550114db1d08bb667c983f490f23559ef4bb/nvidia_cusolver-12.4.2.4-py3-none-manylinux_2_27_x86_64.whl", 255833394, "5b075a1aa41e30440dda18ff16aa7064f75189a91128dba7ce8aeba5f95e8dbf", []string{"libcusolver.so.12"}},
		{"57/18/7d13cd69f18379f3122be53f2cb34174c6c5a2399d313da7b1603f2dcce3/nvidia_cusparse-12.9.8.2-py3-none-manylinux_2_24_x86_64.whl", 117668427, "8317dda0eb5c069c6b1617a7e26ef65f6fff84e92a8303a022827f3dc383dd82", []string{"libcusparse.so.12"}},
		{"b6/09/fe593f429d7ebd80c48f62c2f15b8d73020dff8323e7894aa6daec09653a/nvidia_nvjitlink-13.5.79-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl", 47296552, "a5921ccc7a3b110952e60bfac6b4886d296f526d51c07beeef7e51113651dcf0", []string{"libnvJitLink.so.13"}},
	},
}

const (
	// wheelTries is how often a wheel is asked for: a host that fails is
	// left by the next race.
	wheelTries = 4
	// wheelStall ends a try whose host sends nothing for so long.
	wheelStall = 30 * time.Second
	// wheelProbe is how much of a wheel a race downloads from each host.
	wheelProbe = 1 << 20
)

// wheelPart is how much is downloaded between two races: some hosts slow down
// after the first hundred megabytes. Tests make it smaller.
var wheelPart int64 = 64 << 20

// CUDADir is the folder of the CUDA libraries, there or not, beside VoxtNew's
// default model library (HubIn).
func (m *Manager) CUDADir() string {
	return filepath.Join(filepath.Dir(HubIn(m.store.Family)), "cuda", cudaVersion)
}

// wheelsLeft are the wheels whose libraries are not all in CUDADir. A library
// gets its name when it is complete.
func (m *Manager) wheelsLeft() []Wheel {
	return slices.DeleteFunc(slices.Clone(m.opt.Wheels), func(w Wheel) bool {
		return !slices.ContainsFunc(w.Libraries, func(name string) bool {
			_, err := os.Stat(filepath.Join(m.CUDADir(), name))
			return err != nil
		})
	})
}

// installCUDA downloads the libraries that are missing, one download at a time;
// progress gets the bytes of their wheels that came. What a stopped download
// kept is used by the next.
func (m *Manager) installCUDA(ctx context.Context, network Network, progress func(done int64)) error {
	select {
	case m.cudaLock <- struct{}{}:
		defer func() { <-m.cudaLock }()
	case <-ctx.Done():
		return ctx.Err()
	}
	dir := m.CUDADir()
	if _, err := os.Stat(dir); err != nil { // those of an older Voxt are of no use
		if err := os.RemoveAll(filepath.Dir(dir)); err != nil {
			return err
		}
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	var done int64
	for _, w := range m.wheelsLeft() {
		file := filepath.Join(dir, path.Base(w.Path))
		var err error
		for range wheelTries {
			if err = w.download(ctx, network, file, func(n int64) { progress(done + n) }); err == nil || ctx.Err() != nil {
				break
			}
		}
		if err == nil {
			err = w.unpack(file, dir)
		}
		if err != nil {
			return fmt.Errorf("%s: %w", path.Base(w.Path), err)
		}
		done += w.Size
	}
	return nil
}

// removeCUDA deletes the libraries, of older versions too.
func (m *Manager) removeCUDA() error {
	m.cudaLock <- struct{}{}
	defer func() { <-m.cudaLock }()
	return os.RemoveAll(filepath.Dir(m.CUDADir()))
}

// download gets the wheel into file, after what file already has, each part from
// the host that is fastest then, and checks it.
func (w Wheel) download(ctx context.Context, network Network, file string, progress func(done int64)) error {
	out, err := os.OpenFile(file, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer func() { _ = out.Close() }() // read back below, after the last write
	have, err := out.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}
	client := cmp.Or(network.Client, hfhub.NewHTTPClient("", 30*time.Second))
	for have < w.Size {
		host, err := w.race(ctx, client, network.Packages, have)
		if err != nil {
			return err
		}
		to := min(have+wheelPart, w.Size)
		body, err := w.open(ctx, client, host, have, to)
		if err != nil {
			return err
		}
		progress(have)
		_, err = io.Copy(out, &counted{body, have, progress})
		_ = body.Close() // only read
		if err != nil {
			return err
		}
		have = to
	}
	if _, err := out.Seek(0, io.SeekStart); err != nil {
		return err
	}
	hash := sha256.New()
	if _, err := io.Copy(hash, out); err != nil {
		return err
	}
	if hex.EncodeToString(hash.Sum(nil)) != w.SHA256 {
		return errors.Join(hfhub.ErrChecksum, out.Truncate(0))
	}
	return nil
}

// race asks every host for the wheel's next bytes and takes the first that sent
// them.
func (w Wheel) race(ctx context.Context, client *http.Client, hosts []string, from int64) (string, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	type answer struct {
		host string
		err  error
	}
	answers := make(chan answer, len(hosts))
	for _, host := range hosts {
		go func() {
			body, err := w.open(ctx, client, host, from, min(from+wheelProbe, w.Size))
			if err == nil {
				_, err = io.Copy(io.Discard, body)
				_ = body.Close() // only read
			}
			answers <- answer{host, err}
		}()
	}
	err := error(hfhub.ErrOffline)
	for range hosts {
		a := <-answers
		if a.err == nil {
			return a.host, nil
		}
		err = errors.Join(err, a.err)
	}
	return "", err
}

// open is the wheel's bytes from..to at host.
func (w Wheel) open(ctx context.Context, client *http.Client, host string, from, to int64) (io.ReadCloser, error) {
	ctx, cancel := context.WithCancelCause(ctx)
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, host+"/"+w.Path, nil)
	if err != nil {
		cancel(nil)
		return nil, err
	}
	request.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", from, to-1))
	request.Header.Set("User-Agent", "VoxtNew")
	response, err := client.Do(request)
	if err != nil {
		cancel(nil)
		return nil, err
	}
	body := &stalling{ReadCloser: response.Body, ctx: ctx, cancel: cancel}
	body.timer = time.AfterFunc(wheelStall, func() { cancel(fmt.Errorf("%s sent nothing for %s", request.Host, wheelStall)) })
	if response.StatusCode != http.StatusPartialContent {
		_ = body.Close() // the status says more
		return nil, fmt.Errorf("%s answered %s", request.Host, response.Status)
	}
	return body, nil
}

// stalling is a response's body that fails when nothing comes for wheelStall.
type stalling struct {
	io.ReadCloser
	ctx    context.Context
	cancel context.CancelCauseFunc
	timer  *time.Timer
}

func (s *stalling) Read(p []byte) (int, error) {
	n, err := s.ReadCloser.Read(p)
	s.timer.Reset(wheelStall)
	if err != nil && err != io.EOF && s.ctx.Err() != nil {
		err = context.Cause(s.ctx)
	}
	return n, err
}

func (s *stalling) Close() error {
	s.timer.Stop()
	err := s.ReadCloser.Close()
	s.cancel(nil)
	return err
}

// counted tells progress how many bytes were read, from done on.
type counted struct {
	io.Reader
	done     int64
	progress func(done int64)
}

func (c *counted) Read(p []byte) (int, error) {
	n, err := c.Reader.Read(p)
	c.done += int64(n)
	c.progress(c.done)
	return n, err
}

// unpack takes the libraries out of the wheel in file into dir, and deletes it.
func (w Wheel) unpack(file, dir string) error {
	archive, err := zip.OpenReader(file)
	if err != nil {
		return err
	}
	for _, name := range w.Libraries {
		if err = unpackLibrary(archive, name, dir); err != nil {
			break
		}
	}
	if err = errors.Join(err, archive.Close()); err != nil {
		return err
	}
	return os.Remove(file)
}

func unpackLibrary(archive *zip.ReadCloser, name, dir string) error {
	i := slices.IndexFunc(archive.File, func(f *zip.File) bool { return path.Base(f.Name) == name })
	if i < 0 {
		return fmt.Errorf("no %s in it", name)
	}
	in, err := archive.File[i].Open()
	if err != nil {
		return err
	}
	defer func() { _ = in.Close() }() // only read
	library := filepath.Join(dir, name)
	out, err := os.Create(library + ".incomplete")
	if err != nil {
		return err
	}
	_, err = io.Copy(out, in)
	if err = errors.Join(err, out.Close()); err != nil {
		return err
	}
	return os.Rename(library+".incomplete", library)
}
