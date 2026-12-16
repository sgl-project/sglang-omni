package transfer

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/pbkdf2"
	"crypto/rand"
	"crypto/sha256"
	"errors"
)

const magic = "VOXT-SEALED-1\n"
const saltSize = 16

var ErrPassword = errors.New("password required or authentication failed")

// ValidPassword keeps files and sync credentials usable by both the desktop
// and single-line CLI input. Embedded and surrounding spaces are significant.
func ValidPassword(password []byte) bool {
	return len(password) >= 8 && len(password) <= 1024 && len(bytes.TrimSpace(password)) > 0 &&
		!bytes.ContainsAny(password, "\x00\r\n")
}

func keyFor(password, salt []byte) ([]byte, error) {
	if !ValidPassword(password) {
		return nil, ErrPassword
	}
	return pbkdf2.Key(sha256.New, string(password), salt, 600000, 32)
}

func seal(b, password []byte) ([]byte, error) {
	salt := make([]byte, saltSize)
	if _, err := rand.Read(salt); err != nil {
		return nil, err
	}
	key, err := keyFor(password, salt)
	if err != nil {
		return nil, err
	}
	defer clear(key)
	return encrypt(b, key, append([]byte(magic), salt...))
}

func unseal(b, password []byte) ([]byte, error) {
	start := len(magic) + saltSize
	if !bytes.HasPrefix(b, []byte(magic)) || len(b) < start {
		return nil, ErrPassword
	}
	key, err := keyFor(password, b[len(magic):start])
	if err != nil {
		return nil, err
	}
	defer clear(key)
	return decrypt(b, key, b[:start])
}

func aeadFor(key []byte) (cipher.AEAD, error) {
	c, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	return cipher.NewGCMWithRandomNonce(c)
}

func encrypt(b, key, header []byte) ([]byte, error) {
	a, err := aeadFor(key)
	if err != nil {
		return nil, err
	}
	out := make([]byte, len(header), len(header)+len(b)+a.Overhead())
	copy(out, header)
	return a.Seal(out, nil, b, header), nil
}

func decrypt(b, key, header []byte) ([]byte, error) {
	a, err := aeadFor(key)
	if err != nil {
		return nil, err
	}
	if !bytes.HasPrefix(b, header) || len(b) < len(header)+a.Overhead() {
		return nil, ErrPassword
	}
	plain, err := a.Open(nil, nil, b[len(header):], header)
	if err != nil {
		return nil, ErrPassword
	}
	return plain, nil
}
