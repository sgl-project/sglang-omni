package voiceprint

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"time"
)

const defaultIdleTimeout = 10 * time.Minute

// Client supervises a persistent voiceprint_encoder subprocess that runs
// 3D-Speaker CAM++ ONNX on CPU and answers length-prefixed PCM16 requests.
type Client struct {
	binPath   string
	modelPath string
	idle      time.Duration

	mu       sync.Mutex
	cmd      *exec.Cmd
	stdin    io.WriteCloser
	stdout   io.ReadCloser
	idleStop *time.Timer
	closed   bool
}

// NewClient creates a lazy client for voiceprint_encoder with modelPath.
func NewClient(binPath, modelPath string) *Client {
	return &Client{
		binPath:   binPath,
		modelPath: modelPath,
		idle:      defaultIdleTimeout,
	}
}

// SetPaths updates the binary and model paths, restarting on next Encode if changed.
func (c *Client) SetPaths(binPath, modelPath string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.binPath == binPath && c.modelPath == modelPath {
		return
	}
	c.stopLocked()
	c.binPath = binPath
	c.modelPath = modelPath
}

// Encode runs CAM++ on mono 16 kHz PCM16 audio and returns a unit-normalized 192-d vector.
func (c *Client) Encode(ctx context.Context, pcm []byte) (Vector, error) {
	if len(pcm) < 2 {
		return Vector{}, ErrTooShort
	}
	pcm = pcm[:len(pcm)&^1]

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return Vector{}, errors.New("voiceprint client closed")
	}
	if err := c.ensureStartedLocked(); err != nil {
		return Vector{}, err
	}
	if c.idleStop != nil {
		c.idleStop.Stop()
		c.idleStop = nil
	}

	vec, err := c.roundTripLocked(ctx, pcm)
	if err != nil {
		// Retry once on broken pipe (process died while idle).
		c.stopLocked()
		if ctx.Err() != nil {
			return Vector{}, ctx.Err()
		}
		if err2 := c.ensureStartedLocked(); err2 != nil {
			return Vector{}, err2
		}
		vec, err = c.roundTripLocked(ctx, pcm)
		if err != nil {
			c.stopLocked()
			return Vector{}, err
		}
	}
	c.armIdleLocked()
	return vec, nil
}

// Close terminates the underlying encoder process.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.closed = true
	c.stopLocked()
	return nil
}

func (c *Client) ensureStartedLocked() error {
	if c.cmd != nil && c.stdin != nil && c.stdout != nil {
		return nil
	}
	if c.binPath == "" {
		return errors.New("voiceprint_encoder binary path is empty")
	}
	if _, err := os.Stat(c.binPath); err != nil {
		return fmt.Errorf("voiceprint_encoder missing: %w", err)
	}
	if c.modelPath == "" {
		return errors.New("CAM++ voiceprint model is not installed")
	}
	if _, err := os.Stat(c.modelPath); err != nil {
		return fmt.Errorf("CAM++ voiceprint model missing: %w", err)
	}

	cmd := exec.Command(c.binPath, "--model", c.modelPath)
	cmd.Dir = filepath.Dir(c.binPath)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return err
	}
	// Discard stderr so audio/embeddings are never logged accidentally.
	cmd.Stderr = nil
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		_ = stdout.Close()
		return fmt.Errorf("start voiceprint_encoder: %w", err)
	}
	c.cmd = cmd
	c.stdin = stdin
	c.stdout = stdout
	return nil
}

func (c *Client) roundTripLocked(ctx context.Context, pcm []byte) (Vector, error) {
	type res struct {
		vec Vector
		err error
	}
	ch := make(chan res, 1)
	go func() {
		var hdr [4]byte
		binary.LittleEndian.PutUint32(hdr[:], uint32(len(pcm)/2))
		if _, err := c.stdin.Write(hdr[:]); err != nil {
			ch <- res{err: err}
			return
		}
		if _, err := c.stdin.Write(pcm); err != nil {
			ch <- res{err: err}
			return
		}
		var status int32
		if err := binary.Read(c.stdout, binary.LittleEndian, &status); err != nil {
			ch <- res{err: err}
			return
		}
		if status != 0 {
			ch <- res{err: fmt.Errorf("voiceprint_encoder returned status %d", status)}
			return
		}
		var vec Vector
		if err := binary.Read(c.stdout, binary.LittleEndian, &vec); err != nil {
			ch <- res{err: err}
			return
		}
		u, err := Normalize(vec)
		ch <- res{vec: u, err: err}
	}()

	select {
	case r := <-ch:
		return r.vec, r.err
	case <-ctx.Done():
		c.stopLocked()
		return Vector{}, ctx.Err()
	}
}

func (c *Client) armIdleLocked() {
	if c.idle <= 0 {
		return
	}
	c.idleStop = time.AfterFunc(c.idle, func() {
		c.mu.Lock()
		defer c.mu.Unlock()
		c.stopLocked()
	})
}

func (c *Client) stopLocked() {
	if c.idleStop != nil {
		c.idleStop.Stop()
		c.idleStop = nil
	}
	if c.stdin != nil {
		_ = c.stdin.Close()
		c.stdin = nil
	}
	if c.stdout != nil {
		_ = c.stdout.Close()
		c.stdout = nil
	}
	if c.cmd != nil {
		if c.cmd.Process != nil {
			_ = c.cmd.Process.Kill()
		}
		_ = c.cmd.Wait()
		c.cmd = nil
	}
}
