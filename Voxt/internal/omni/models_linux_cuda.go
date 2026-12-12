//go:build linux && cuda

package omni

func init() {
	for i := range specs {
		switch specs[i].ID {
		case ASRAccurate:
			specs[i].Repo = "Qwen/Qwen3-ASR-1.7B"
			specs[i].Revision = "7278e1e70fe206f11671096ffdd38061171dd6e5"
		case ASRFast:
			specs[i].Repo = "Qwen/Qwen3-ASR-0.6B"
			specs[i].Revision = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
		}
	}
}
