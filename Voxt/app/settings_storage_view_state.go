package main

import (
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

type settingsStorageReportViewState struct {
	DataSize string `json:"data_size"`
	FreeSize string `json:"free_size"`
}

type settingsStorageViewState struct {
	Transfer             *settingsTransferViewState      `json:"transfer,omitempty"`
	Network              settingsStorageNetworkViewState `json:"network"`
	ImportKeptName       string                          // the replaced library's file name after an import
	DataDirectory        string                          `json:"data_directory"`
	DataPath             string                          `json:"data_path"`
	RecordingsPath       string                          `json:"recordings_path"`
	PreviousPath         string                          `json:"previous_path"`
	FailedMove           string                          `json:"failed_move"`
	CanOpen              bool                            `json:"can_open"`
	Report               *settingsStorageReportViewState `json:"report"`
	MoveError            string                          `json:"move_error"`
	Moving               bool                            `json:"moving"`
	MovePath             string                          `json:"move_path"`
	MoveProgress         float64                         `json:"move_progress"`
	MoveProgressText     string                          `json:"move_progress_text"`
	CanCancelMove        bool                            `json:"can_cancel_move"`
	ResetAsk             string                          `json:"reset_ask"`
	ResetText            string                          `json:"reset_text"`
	Erasing              bool                            `json:"erasing"`
	KeptModelsText       string                          `json:"kept_models_text"`
	ModelDirectory       string                          `json:"model_directory"`
	ModelPath            string                          `json:"model_path"`
	ModelNote            string                          `json:"model_note"`
	CanChangeModelFolder bool                            `json:"can_change_model_folder"`
	ShowModelBackup      bool                            `json:"show_model_backup"`
	ModelBackup          bool                            `json:"model_backup"`
	ModelBackupHint      string                          `json:"model_backup_hint"`
	ModelMoving          bool                            `json:"model_moving"`
	ModelMoveText        string                          `json:"model_move_text"`
	CanCancelModelMove   bool                            `json:"can_cancel_model_move"`
}

// settingsStorageNetworkViewState is Proxy and Download models from.
type settingsStorageNetworkViewState struct {
	Proxy        int      `json:"proxy"` // Automatic, No proxy, Custom
	ProxyNote    string   `json:"proxy_note,omitempty"`
	Source       int      `json:"source"`
	SourceLabels []string `json:"source_labels,omitempty"`
	SourceNote   string   `json:"source_note,omitempty"`
}

func buildStorageNetworkViewState(translator *i18n.Translator, proxy, source string) settingsStorageNetworkViewState {
	state := settingsStorageNetworkViewState{
		Proxy: proxyModeOf(proxy), SourceLabels: []string{translator.T("Automatic"), translator.T("Hugging Face only"), translator.T("hf-mirror.com only")},
	}
	if state.Proxy == proxyCustom {
		state.ProxyNote = proxy
	}
	if source != "" {
		state.Source = slices.Index(networkSources, source)
	}
	if state.Source < 0 {
		state.Source, state.SourceNote = len(networkSources), source
		state.SourceLabels = append(state.SourceLabels, translator.T("Other"))
	}
	return state
}

type settingsStorageStateInput struct {
	HomeDir              string
	DataDirectory        string
	RecordingsDirectory  string
	PreviousDirectory    string
	FailedMove           string
	CanOpen              bool
	Report               *storageReport
	MoveError            string
	Moving               bool
	MoveDone             int64
	MoveTotal            int64
	MoveTo               string
	CanCancelMove        bool
	ResetAsk             string
	ResetText            string
	Erasing              bool
	KeptModelsText       string
	ModelDirectory       string
	FamilyOthers         bool
	CanChangeModelFolder bool
	NoTimeMachine        bool // not macOS: nothing backs the models up or leaves them out
	ModelBackup          bool
	ModelMoving          bool
	ModelMoveTo          string
	CanCancelModelMove   bool
}

func buildSettingsStorageViewState(translator *i18n.Translator, input settingsStorageStateInput) settingsStorageViewState {
	state := settingsStorageViewState{
		ImportKeptName: datadir.BeforeImport,
		DataDirectory:  input.DataDirectory, DataPath: uitext.ShortPathAt(input.DataDirectory, input.HomeDir),
		PreviousPath: uitext.ShortPathAt(input.PreviousDirectory, input.HomeDir),
		FailedMove:   input.FailedMove, CanOpen: input.CanOpen, MoveError: input.MoveError,
		Moving: input.Moving, MovePath: uitext.ShortPathAt(input.MoveTo, input.HomeDir),
		MoveProgressText: uitext.HumanBytes(input.MoveDone) + " / " + uitext.HumanBytes(input.MoveTotal),
		CanCancelMove:    input.CanCancelMove, ResetAsk: input.ResetAsk, ResetText: input.ResetText,
		Erasing: input.Erasing, KeptModelsText: input.KeptModelsText,
		ModelDirectory: input.ModelDirectory, ModelPath: uitext.ShortPathAt(input.ModelDirectory, input.HomeDir),
		CanChangeModelFolder: input.CanChangeModelFolder, ShowModelBackup: input.CanChangeModelFolder && !input.NoTimeMachine,
		ModelBackup: input.ModelBackup, ModelMoving: input.ModelMoving, CanCancelModelMove: input.CanCancelModelMove,
	}
	if input.RecordingsDirectory != "" {
		state.RecordingsPath = uitext.ShortPathAt(input.RecordingsDirectory, input.HomeDir)
	}
	if input.MoveTotal > 0 {
		state.MoveProgress = float64(input.MoveDone) / float64(input.MoveTotal)
	}
	if input.ModelMoving {
		state.ModelMoveText = translator.T("Moving the models to %s, then Voxt restarts. The old folder is left as it is.", uitext.ShortPathAt(input.ModelMoveTo, input.HomeDir))
		if input.FamilyOthers {
			state.ModelMoveText = translator.T("Moving every app's models to %s, then Voxt restarts. The old folders are left as they are.", uitext.ShortPathAt(input.ModelMoveTo, input.HomeDir))
		}
	}
	state.ModelBackupHint = translator.T("Models can be downloaded again, so Time Machine leaves them out.")
	if input.FamilyOthers {
		state.ModelBackupHint = translator.T("Models can be downloaded again, so Time Machine leaves them out. Applies to all apps that use this model library.")
	}
	if input.Report == nil {
		return state
	}
	state.Report = &settingsStorageReportViewState{
		DataSize: uitext.HumanBytes(input.Report.data + input.Report.modelsMine), FreeSize: uitext.HumanBytes(input.Report.free),
	}
	if input.FamilyOthers && input.Report.shared {
		state.ModelNote = translator.T("Shared by all apps that use this model library")
	}
	return state
}
