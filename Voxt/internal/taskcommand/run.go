package taskcommand

import (
	"fmt"
	"os"
)

// failed is the exit code of DeepSeek Harness's runner when it did not start
// the command. With the words before the error, it tells the task so.
const failed = 127

// Run runs the command in args and returns its exit code. When anything about
// the protection is in doubt, the command does not run.
func Run(args []string) int {
	o, err := parse(args)
	if err == nil {
		var code int
		if code, err = run(o); err == nil {
			return code
		}
	}
	fmt.Fprintln(os.Stderr, "windows-acl-run:", err)
	return failed
}
