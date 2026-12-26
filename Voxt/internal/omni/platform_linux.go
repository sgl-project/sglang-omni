package omni

import "os/exec"

// mlxLibrary is MLX's library, beside the servers.
const mlxLibrary = "libmlx.so"

// shortPath is p: the servers take paths in UTF-8.
func shortPath(p string) string { return p }

// libraryFolder is "" for the user's temporary folder: ExecuTorch deletes the
// libraries that it writes there as soon as it has loaded them.
func libraryFolder() string { return "" }

// noWindow leaves cmd as it is: a server has no window to hide here.
func noWindow(cmd *exec.Cmd) {}
