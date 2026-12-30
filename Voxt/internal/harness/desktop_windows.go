package harness

import (
	"context"
	"crypto/x509"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"unsafe"

	"golang.org/x/sys/windows"
)

// The installer puts the app in the user's Programs folder
// (%LOCALAPPDATA%\Programs\DeepSeek Harness), as it does for any Electron app
// set up per user; dsh.cmd only sets ELECTRON_RUN_AS_NODE and runs the host.
const (
	desktopName      = "DeepSeek Harness"
	desktopExe       = `\DeepSeek Harness.exe`
	desktopResources = `\resources`
	desktopCLIPath   = `\runtime\cli\bin\dsh.cmd`
	desktopHostPath  = `\app.asar\dsh\node_modules\@deepseek-ai\dsh-desktop-host\lib\cli.js`
	desktopUnpacked  = desktopResources + `\app.asar.unpacked\dsh\node_modules\@deepseek-ai`
)

// The publisher of the signed release: its name and its registration
// number, which a certificate for another company cannot have.
const (
	desktopPublisher       = "Hangzhou DeepSeek Artificial Intelligence Co., Ltd."
	desktopPublisherNumber = "91330105MACPN4X08Y"
)

// A command script is run by cmd.exe, which needs no mode bits.
func runnable(fs.FileInfo) bool { return true }

// installedVersion is the file version of the signed program: the
// installer writes the release's own version there ("0.4.0-rc.1"), and the
// signature covers it.
func installedVersion(bundle string) (string, error) {
	if FakeVersions {
		data, err := os.ReadFile(bundle + desktopExe + ".version")
		return string(data), err
	}
	return fileVersion(bundle + desktopExe)
}

// FakeVersions makes an installation that harnesstest wrote say its
// version in a file beside its program: a test cannot write a version
// resource. Only tests set it; such an installation is never signed.
var FakeVersions bool

func fileVersion(path string) (string, error) {
	size, err := windows.GetFileVersionInfoSize(path, nil)
	if err != nil {
		return "", err
	}
	info := make([]byte, size)
	if err := windows.GetFileVersionInfo(path, 0, size, unsafe.Pointer(&info[0])); err != nil {
		return "", err
	}
	var languages *[1 << 16]uint16
	var n uint32
	if err := windows.VerQueryValue(unsafe.Pointer(&info[0]), `\VarFileInfo\Translation`, unsafe.Pointer(&languages), &n); err != nil || n < 4 {
		return "", errors.New("no version language")
	}
	var text *uint16
	key := fmt.Sprintf(`\StringFileInfo\%04x%04x\FileVersion`, languages[0], languages[1])
	if err := windows.VerQueryValue(unsafe.Pointer(&info[0]), key, unsafe.Pointer(&text), &n); err != nil || n == 0 {
		return "", errors.New("no file version")
	}
	return windows.UTF16PtrToString(text), nil
}

// verifyBundle checks the signature of the program that runs. The version
// it reports was read from the same signed file.
func verifyBundle(_ context.Context, bundle, _ string) error {
	return verifySigned(bundle + desktopExe)
}

// verifySigned accepts a file signed by DeepSeek with a certificate that
// Windows trusts, as Get-AuthenticodeSignature reports Valid.
func verifySigned(path string) error {
	if !filepath.IsAbs(path) || verifyTrust(path) != nil {
		return ErrDesktopInvalid
	}
	leaf, err := signer(path)
	if err != nil || leaf.Subject.CommonName != desktopPublisher || leaf.Subject.SerialNumber != desktopPublisherNumber {
		return ErrDesktopInvalid
	}
	return nil
}

func verifyTrust(path string) error {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return err
	}
	file := &windows.WinTrustFileInfo{Size: uint32(unsafe.Sizeof(windows.WinTrustFileInfo{})), FilePath: name}
	data := &windows.WinTrustData{
		Size:                            uint32(unsafe.Sizeof(windows.WinTrustData{})),
		UIChoice:                        windows.WTD_UI_NONE,
		RevocationChecks:                windows.WTD_REVOKE_NONE,
		UnionChoice:                     windows.WTD_CHOICE_FILE,
		StateAction:                     windows.WTD_STATEACTION_VERIFY,
		FileOrCatalogOrBlobOrSgnrOrCert: unsafe.Pointer(file),
	}
	err = windows.WinVerifyTrustEx(windows.InvalidHWND, &windows.WINTRUST_ACTION_GENERIC_VERIFY_V2, data)
	data.StateAction = windows.WTD_STATEACTION_CLOSE
	_ = windows.WinVerifyTrustEx(windows.InvalidHWND, &windows.WINTRUST_ACTION_GENERIC_VERIFY_V2, data)
	return err
}

var (
	crypt32              = windows.NewLazySystemDLL("crypt32.dll")
	procCryptMsgGetParam = crypt32.NewProc("CryptMsgGetParam")
	procCryptMsgClose    = crypt32.NewProc("CryptMsgClose")
)

// signer is the certificate of the file's first signature, the one
// WinVerifyTrust checked.
func signer(path string) (*x509.Certificate, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	var encoding, content, format uint32
	var store windows.Handle
	var msg windows.Handle
	if err := windows.CryptQueryObject(windows.CERT_QUERY_OBJECT_FILE, unsafe.Pointer(name),
		windows.CERT_QUERY_CONTENT_FLAG_PKCS7_SIGNED_EMBED, windows.CERT_QUERY_FORMAT_FLAG_BINARY, 0,
		&encoding, &content, &format, &store, &msg, nil); err != nil {
		return nil, err
	}
	defer windows.CertCloseStore(store, 0)
	defer procCryptMsgClose.Call(uintptr(msg))
	const signerCertInfo = 7 // CMSG_SIGNER_CERT_INFO_PARAM
	var size uint32
	if ok, _, err := procCryptMsgGetParam.Call(uintptr(msg), signerCertInfo, 0, 0, uintptr(unsafe.Pointer(&size))); ok == 0 {
		return nil, err
	}
	info := make([]byte, size)
	if ok, _, err := procCryptMsgGetParam.Call(uintptr(msg), signerCertInfo, 0, uintptr(unsafe.Pointer(&info[0])), uintptr(unsafe.Pointer(&size))); ok == 0 {
		return nil, err
	}
	const findSubjectCert = 11 << 16 // CERT_FIND_SUBJECT_CERT
	cert, err := windows.CertFindCertificateInStore(store, windows.X509_ASN_ENCODING|windows.PKCS_7_ASN_ENCODING, 0, findSubjectCert, unsafe.Pointer(&info[0]), nil)
	if err != nil {
		return nil, err
	}
	defer windows.CertFreeCertificateContext(cert)
	return x509.ParseCertificate(unsafe.Slice(cert.EncodedCert, cert.Length))
}
