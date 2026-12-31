//go:build windows

package historyapi

import (
	"bufio"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"time"

	"golang.org/x/sys/windows"

	"github.com/sgl-project/sglang-omni/Voxt/internal/privatefile"
)

const endpointVersion = 1

type endpoint struct {
	Version int    `json:"version"`
	Address string `json:"address"`
	Token   string `json:"token"`
}

func isTransientWindowsFileError(err error) bool {
	return errors.Is(err, windows.ERROR_ACCESS_DENIED) || errors.Is(err, windows.ERROR_SHARING_VIOLATION)
}

// retryWindowsFileOp retries brief Windows DELETE_PENDING or scanner-lock
// errors (ERROR_ACCESS_DENIED / ERROR_SHARING_VIOLATION) for up to 500ms.
func retryWindowsFileOp(op func() error) error {
	var err error
	for attempt := range 25 {
		err = op()
		if err == nil || !isTransientWindowsFileError(err) {
			return err
		}
		if attempt < 24 {
			time.Sleep(20 * time.Millisecond)
		}
	}
	return err
}

// Listen makes a loopback listener and puts its address and a random access
// token in path. The data folder's access controls protect the token just as
// they protect the history database.
func Listen(path string) (net.Listener, error) {
	if info, err := os.Stat(path); err == nil && info.IsDir() {
		return nil, fmt.Errorf("historyapi: not replacing %s: is a directory", path)
	}
	if err := retryWindowsFileOp(func() error {
		_, err := readEndpoint(path)
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}); err != nil {
		return nil, fmt.Errorf("historyapi: not replacing %s: %w", path, err)
	}
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return nil, err
	}
	tokenBytes := make([]byte, 32)
	if _, err := rand.Read(tokenBytes); err != nil {
		listener.Close()
		return nil, err
	}
	token := hex.EncodeToString(tokenBytes)
	endpointBytes, err := json.Marshal(endpoint{Version: endpointVersion, Address: listener.Addr().String(), Token: token})
	if err != nil {
		listener.Close()
		return nil, err
	}
	stage, err := privatefile.TempDir(filepath.Dir(path), ".history-endpoint-")
	if err != nil {
		listener.Close()
		return nil, err
	}
	defer os.RemoveAll(stage)
	temporary, err := os.OpenFile(filepath.Join(stage, "token"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		listener.Close()
		return nil, err
	}
	temporaryPath := temporary.Name()
	if err = privatefile.Seal(temporary.Name()); err == nil {
		_, err = temporary.Write(endpointBytes)
	}
	if closeErr := temporary.Close(); err == nil {
		err = closeErr
	}
	if err == nil {
		err = retryWindowsFileOp(func() error {
			rmErr := os.Remove(path)
			if errors.Is(rmErr, os.ErrNotExist) {
				return nil
			}
			return rmErr
		})
	}
	if err == nil {
		err = retryWindowsFileOp(func() error {
			return os.Rename(temporaryPath, path)
		})
	}
	if err != nil {
		listener.Close()
		return nil, err
	}
	return &endpointListener{Listener: listener, path: path, token: token, unlinkOnClose: true}, nil
}

type endpointListener struct {
	net.Listener
	path          string
	token         string
	unlinkOnClose bool
}

func (listener *endpointListener) SetUnlinkOnClose(unlink bool) {
	listener.unlinkOnClose = unlink
}

func (listener *endpointListener) Accept() (net.Conn, error) {
	connection, err := listener.Listener.Accept()
	if err != nil {
		return nil, err
	}
	return &authenticatedConn{Conn: connection, reader: bufio.NewReader(connection), token: listener.token}, nil
}

func (listener *endpointListener) Close() error {
	closeErr := listener.Listener.Close()
	if !listener.unlinkOnClose {
		return closeErr
	}
	err := retryWindowsFileOp(func() error {
		current, readErr := readEndpoint(listener.path)
		if errors.Is(readErr, os.ErrNotExist) {
			return nil
		}
		if readErr != nil {
			return readErr
		}
		if current.Token != listener.token {
			return nil
		}
		rmErr := os.Remove(listener.path)
		if errors.Is(rmErr, os.ErrNotExist) {
			return nil
		}
		return rmErr
	})
	return errors.Join(closeErr, err)
}

type authenticatedConn struct {
	net.Conn
	reader        *bufio.Reader
	token         string
	authenticated bool
}

func (connection *authenticatedConn) Read(buffer []byte) (int, error) {
	if !connection.authenticated {
		// Never accumulate an unbounded line while authenticating a local client.
		line, err := connection.reader.ReadSlice('\n')
		if err != nil || len(line) != len(connection.token)+1 ||
			subtle.ConstantTimeCompare(line[:len(line)-1], []byte(connection.token)) != 1 {
			return 0, io.EOF
		}
		connection.authenticated = true
	}
	return connection.reader.Read(buffer)
}

func dial(path string) (net.Conn, error) {
	current, err := readEndpoint(path)
	if err != nil {
		return nil, err
	}
	connection, err := net.Dial("tcp4", current.Address)
	if err != nil {
		return nil, err
	}
	if _, err := connection.Write([]byte(current.Token + "\n")); err != nil {
		connection.Close()
		return nil, err
	}
	return connection, nil
}

// Dial connects to the endpoint Listen made at path (a socket on Unix),
// for the other internal sockets that share this transport
// (internal/fileasr).
func Dial(path string) (net.Conn, error) { return dial(path) }

func readEndpoint(path string) (endpoint, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return endpoint{}, err
	}
	var current endpoint
	if err := json.Unmarshal(data, &current); err != nil {
		return endpoint{}, err
	}
	address, err := netip.ParseAddrPort(current.Address)
	if current.Version != endpointVersion || err != nil || !address.Addr().IsLoopback() {
		return endpoint{}, errors.New("invalid history endpoint")
	}
	token, err := hex.DecodeString(current.Token)
	if err != nil || len(token) != 32 {
		return endpoint{}, errors.New("invalid history endpoint token")
	}
	return current, nil
}
