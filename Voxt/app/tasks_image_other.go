//go:build !windows

package main

import (
	"os"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

type taskImagePins struct{}

func pinTaskImages(string, os.FileInfo, []harness.Step) taskImagePins { return taskImagePins{} }
func (taskImagePins) close()                                          {}
func (taskImagePins) changed(_ string, _ time.Time, _ *taskFolderScan, _ foldersnap.Folder, files []foldersnap.Change) (*taskImageSet, []foldersnap.Change) {
	return nil, files
}
