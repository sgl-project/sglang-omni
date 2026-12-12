//go:build !cgo

// Without cgo there is no C ABI to build. This file keeps the package
// buildable where CGO_ENABLED=0, so that `go list ./...`, `go vet` and
// `go test` over the whole module (as Voxt CI runs them) do not fail on it.
package main

func main() {}
