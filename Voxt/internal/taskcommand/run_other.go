//go:build !windows

package taskcommand

import "errors"

func run(options) (int, error) {
	return 0, errors.New("this runs commands on Windows only")
}
