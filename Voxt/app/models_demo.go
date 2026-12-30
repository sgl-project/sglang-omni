package main

import (
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func (host *meetingDemoHost) modelsViewState() *modelsViewState {
	state := *host.current().state.Models
	state.Network.ProxyError = host.modelsUI.netForm.proxyErr
	state.Network.Open = host.modelsUI.netOpen
	if state.Assignment != nil {
		assignment := *state.Assignment
		assignment.Checked = [4]bool{host.modelsUI.assign.selected[0], host.modelsUI.assign.selected[1], host.modelsUI.assign.selected[2], host.modelsUI.assign.selected[3]}
		assignment.SGLiveChecked = host.modelsUI.assign.selected[4]
		assignment.CanApply = false
		for index, row := range assignment.Rows {
			checked := false
			if row.Key == hotkey.SGLive {
				checked = assignment.SGLiveChecked
			} else {
				checked = assignment.Checked[index]
			}
			assignment.CanApply = assignment.CanApply || checked && !row.Disabled
		}
		state.Assignment = &assignment
	}
	return &state
}
func (host *meetingDemoHost) saveNetwork() bool {
	host.record("saveNetwork")
	return true
}
func (host *meetingDemoHost) closeNetwork() {
	host.modelsUI.netOpen = false
	host.record("closeNetwork")
}

func (host *meetingDemoHost) downloadModel(id string) { host.record("downloadModel %s", id) }
func (host *meetingDemoHost) downloadModelPack(id string) {
	host.record("downloadModelPack %s", id)
}
func (host *meetingDemoHost) cancelModel(id string) { host.record("cancelModel %s", id) }
func (host *meetingDemoHost) askDeleteModel(id string) {
	host.record("askDeleteModel %s", id)
}
func (host *meetingDemoHost) discardModelDownload(id string) {
	host.record("discardModelDownload %s", id)
}
func (host *meetingDemoHost) useModel(id string) { host.record("useModel %s", id) }
func (host *meetingDemoHost) confirmModelDelete(id string, allApps bool) {
	host.record("confirmModelDelete %s %t", id, allApps)
}

func (host *meetingDemoHost) setModelsKeepLoaded(value string) {
	host.record("setModelsKeepLoaded %q", value)
}
func (host *meetingDemoHost) setModelsKeepResident(on bool) {
	host.record("setModelsKeepResident %t", on)
}
func (host *meetingDemoHost) openModelAssignment(kind, id string) {
	host.modelsUI.assign.open = true
	host.modelsUI.assign.kind = remoteKind(kind)
	host.modelsUI.assign.id = id
	host.record("openModelAssignment %s %s", kind, id)
}

func (host *meetingDemoHost) applyModelAssignment() {
	host.modelsUI.assign.open = false
	host.record("applyModelAssignment")
}

func (host *meetingDemoHost) labTestState(feature string) *labTestViewState {
	if host.labTest.model == "" {
		host.labTest.model, host.labTest.preset = "Demo service", "Demo"
	}
	return buildLabTestViewState(i18n.CurrentTranslator(), labTestStateInput{Feature: feature, Models: []string{"Demo service"}, Presets: []string{"Demo"}, Layers: labLayersInput{Feature: feature}, Test: &host.labTest})
}

func (host *meetingDemoHost) labState() labViewState {
	return buildLabViewState(i18n.CurrentTranslator(), labViewStateInput{Settings: settings.Defaults()})
}
