package harness

import "encoding/json"

// The running helper can be a versioned copy outside the installation.
type ComputerAccess struct {
	Path            string
	Accessibility   bool
	ScreenRecording bool
}

func computerStatus(data []byte) (ComputerAccess, error) {
	var response struct {
		ID     string
		Result struct {
			Accessibility, ScreenRecording *bool
			LaunchApplication              struct{ Path string }
		}
	}
	if json.Unmarshal(data, &response) != nil || response.ID != "voxt" || response.Result.Accessibility == nil || response.Result.ScreenRecording == nil {
		return ComputerAccess{}, ErrDesktopInvalid
	}
	r := response.Result
	return ComputerAccess{Path: r.LaunchApplication.Path, Accessibility: *r.Accessibility, ScreenRecording: *r.ScreenRecording}, nil
}
