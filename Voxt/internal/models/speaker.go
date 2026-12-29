package models

import "runtime"

var nemotron3Model = SpeakerModelOn(runtime.GOOS)

// Nemotron 3 Diarization, pinned to the general-access Core ML conversion.
// Only the streaming audio classifier and its learned silence vector are used.
var nemotronCoreML = Model{
	ID: SpeakerDiarization, Name: "Nemotron 3 Diarization (fp16)", Kind: Speaker, Runtime: CoreML,
	Family: "nemotron3-diarization", Quant: "fp16",
	Repo: "FluidInference/nemotron-3-diarization-coreml", Revision: "25a90f97f254428d4b30374b76af9c74fdee8327",
	Files: []File{
		{"learnable_sil_emb.bin", 2048, "d4417b3c0eabdf7c47032fac2b5b5a7ee83d819a6ddda8fd8eaf74e2b5cc4ac7", true},
		{"monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/analytics/coremldata.bin", 243, "f874278778095b9abfc07106fcbd0e877a8fd5dc34444c7a74331735b41eee68", true},
		{"monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/coremldata.bin", 752, "cc3b262b0ac3028a749943bfe5b2502bd0e5d12c057b0d4d1fd2a2bbf9e4f1b2", true},
		{"monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/model.mil", 501600, "0ead6160e1152656f8c545b113c65d0ee3b73cb88dd96b8050039cdc58904ebf", false},
		{"monolithic/v2/Nemotron3Diarizer_fast.mlmodelc/weights/weight.bin", 198560128, "5efb213341eb1d772d662d852a9a9cf9f45372a599862e16035880742c491967", true},
	},
}

// SpeakerModelOn returns the dedicated diarizer for goos. The setting travels between platforms. Each runtime downloads and
// verifies its own conversion of the same eight-speaker checkpoint.
func SpeakerModelOn(goos string) Model {
	if goos != "windows" {
		return nemotronCoreML
	}
	return Model{
		ID: SpeakerDiarization, Name: "Nemotron 3 Diarization (int8, CPU)", Kind: Speaker, Runtime: ONNX,
		Family: "nemotron3-diarization", Quant: "int8",
		Repo: "DimQ1/nemotron-3-diarization-onnx", Revision: "abdef3b34628e38018558aeb701478c9a67458f8",
		Files: []File{
			{"LICENSE", 2619, "2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df", false},
			{"int8/diar_config.json", 13184, "c9ca962306f145b4ddd7f74399cbbae6c37f4435364a6489a97b4ba1056791e3", false},
			{"int8/diar_frontend.onnx", 1186102, "d989c70605b36e3a1ccbf9c49d50f4c6e7ef9cb70a9a4688531f47e29619751b", true},
			{"int8/diar_step.int8.onnx", 104653656, "a67c6ee1d8afa85ac4fb237442e40644abae91b96786d3015e95bac1f0a79f0a", true},
		},
	}
}
