// Package models is VoxtNew's model catalogue and its models on disk: the
// few curated models (each pinned to a Hugging Face commit, with every
// file's size and SHA-256), which of them are installed, their downloads
// (resumable, verified, cancellable) and deletions.
//
// The models live in the model library ($HUB, by default
// ~/Library/Application Support/SGLang Omni/models, HubIn; the family's
// models.root when VoxtNew follows it, family spec §7), in the Hugging
// Face cache's layout, shared with the other ActNow apps that use it: actnowkit's hfhub downloads them holding the family's locks and
// claims them for VoxtNew, and actnowkit's models decides what a deletion
// may remove (only what no other app claims, unless the user deletes for
// all apps).
// The runtimes load a model from its snapshot folder
// ($HUB/models--<owner>--<name>/snapshots/<commit>, Manager.Dir).
//
// The catalogue's ids are stable: settings keep them. A model's name (its
// family, size and quantisation) is here with its repo and revision; what
// it is good at is the UI's (internal/uitext).
//
// Imports: nothing internal (actnowkit's hfhub and models).
package models

import (
	"iter"
	"slices"
)

// Kind is what a model does.
type Kind string

const (
	ASR Kind = "asr" // speech recognition
	LLM Kind = "llm" // a language model
	VAD Kind = "vad" // voice activity detection: a helper model, not chosen by the user
	Aux Kind = "aux" // files another model loads beside its own (Whisper's tokenizer, Nemotron 3 for the Neural Engine models), never shown
	// A speech model's speculative draft (Model.Draft): a helper model
	// the user adds from the speech model's card, never a speech model
	// of its own.
	Draft   Kind = "draft"
	Speaker Kind = "speaker" // dedicated audio diarization, configured in Meetings
)

// Runtime is what runs a model.
type Runtime string

const (
	Omni Runtime = "omni" // sglang_omni_mlx/native's servers
	MLX  Runtime = "mlx"  // the retired language models' (mlx-swift-lm, no longer in Voxt)
	GGUF Runtime = "gguf" // the retired translation model's (llama.cpp, no longer in Voxt)
	// CoreML: Core ML models, independent audio speaker identification
	// (speaker.go) and voxtnew-ane on the Neural Engine (helper/Sources/VoxtNewANE).
	CoreML Runtime = "coreml"
)

// NeuralEngine reports whether m is a speech model on the Neural Engine,
// for power-saving meeting mode. These models are installed and removed in
// Settings → Experimental and never appear in speech model lists or
// feature menus; their aux (Nemotron 3) comes with them.
func (m Model) NeuralEngine() bool { return m.Runtime == CoreML && m.Kind == ASR }

// The catalogue's ids.
const (
	ASRAccurate        = "asr.accurate"
	SpeakerDiarization = "speaker.nemotron3"
	ASRFast            = "asr.fast"
	VADSilero          = "vad.silero"
	// Voxt 1.x's other local speech models.
	ASRQwen6bit     = "asr.qwen3-6bit"
	ASRWhisperTurbo = "asr.whisper-turbo"
	ASRWhisperLarge = "asr.whisper-large"
	ASRWhisperSmall = "asr.whisper-small"
	ASRParakeet     = "asr.parakeet"
	ASRSenseVoice   = "asr.sensevoice"
	ASRCohere       = "asr.cohere"
	ASRNemotron     = "asr.nemotron"
	ASRMoss         = "asr.moss"
	ASRXASR         = "asr.xasr"
	ASRTinyASR      = "asr.tinyasr"
	// The Whisper tokenizers, from OpenAI's repos (the MLX conversions
	// have none).
	AuxWhisperLarge = "aux.whisper-large-v3"
	AuxWhisperSmall = "aux.whisper-small"
	LLMBalanced     = "llm.balanced"
	LLMFast         = "llm.fast"
	LLMTranslate    = "llm.translate"
	// The family's language models VoxtNew can run when another ActNow
	// app installed them (Borrowed).
	LLMQwen3  = "llm.qwen3"
	LLMGemma4 = "llm.gemma4"
	// The speech models' DFlash drafts (Draft), one per size: quants of a size share it.
	ASRAccurateDraft     = "asr.accurate.draft"
	ASRFastDraft         = "asr.fast.draft"
	ASRMossDraft         = "asr.moss.draft"
	ASRWhisperLargeDraft = "asr.whisper-large.draft"
	// Cohere Transcribe 2 for the Neural Engine (ANE), compiled Core ML:
	// Nano, and 2B, the default.
	ANECohereNano = "ane.cohere-nano"
	ANECohere2B   = "ane.cohere-2b"
	// AuxNemotronDiar is Nemotron 3 Diarization's streaming step for the
	// Neural Engine, which the two above need: speaker labels in a meeting.
	AuxNemotronDiar = "aux.nemotron3-diar"
)

// File is one file of a model, at its path in the repo (and in the
// snapshot).
type File struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
	// LFS: the Hub keeps it in Git LFS, so that its blob is named by its
	// SHA-256 (the others' by their git blob id, which the download
	// checks instead).
	LFS bool `json:"lfs,omitempty"`
}

// Model is one model of the catalogue.
type Model struct {
	ID string
	// Name is what the UI calls it, as Voxt 1.x listed its models: the
	// family, its size and quantisation ("Qwen3-ASR 1.7B (8bit)"), so that
	// users can tell which model it is. Not translated.
	Name    string
	Kind    Kind
	Runtime Runtime
	// Repo and Revision are the Hugging Face repo and the commit pinned,
	// the family's pins table's (actnowkit models.PinsOfApp("voxtnew")).
	Repo, Revision string
	// Accept are other commits the runtimes were checked with: one of
	// them on disk is used instead of downloading the pinned one (family
	// spec §7.2).
	Accept []string
	// Files are the files used (the snapshot holds only those when VoxtNew
	// downloads it); nil: the whole snapshot (Borrowed models).
	Files []File
	// Bytes is the size when Files is nil.
	Bytes int64
	// Family and Quant are the family's model series ("qwen3-asr") and
	// quantisation ("8bit"), written into the claims.
	Family, Quant string
	// Default: the recommended model of its kind.
	Default bool
	// Features are the only features it serves ("translate"), nil for
	// every one.
	Features []string
	// Needs are models installed with it (a speech model: the VAD; a
	// Whisper model: its tokenizer, an Aux whose files its server reads
	// from the model's own folder).
	Needs []string
	// Draft is the speech model's speculative draft (a Draft model): a
	// small model that proposes several tokens a step for it to check, so
	// that it decodes faster. The user adds it from the
	// speech model's card; the runtime passes it while it is installed.
	// "" for none.
	Draft string
	// DraftOptIn: the draft came with another model's download (a shared
	// draft), so a settings document that never saw this model's switch
	// must not turn it on: Faster transcription waits for the user's own
	// switch (settings.Models.Faster), as the download never said yes
	// for this model.
	DraftOptIn bool
	// Alternatives are models that may stand in for it while it is not
	// installed (the same kind, lighter or another app's), offered to the
	// user, never chosen silently (family spec §7.2, §7.10.1).
	Alternatives []string
	// Borrowed: a model of another ActNow app that VoxtNew can run but
	// does not download: it is on offer only when it is on disk, and is
	// VoxtNew's once the user chose to use it (a claim).
	Borrowed bool
	// Retired: a model Voxt no longer offers (the local language models:
	// Voxt's are remote since 2.1). It is never downloaded or opened; the
	// Local models page shows it only while Voxt has it on this Mac, to
	// delete it.
	Retired bool
}

// Size is the size of the model's files.
func (m Model) Size() int64 {
	if len(m.Files) == 0 {
		return m.Bytes
	}
	var n int64
	for _, f := range m.Files {
		n += f.Size
	}
	return n
}

// Catalog is every model, the recommended first of each kind.
func Catalog() []Model {
	out := make([]Model, len(catalog))
	copy(out, catalog)
	return out
}

// All is every model in Catalog's order, without Catalog's copy: for
// read-only loops that run every frame.
func All() iter.Seq[Model] { return slices.Values(catalog) }

// Lookup is the model of id.
func Lookup(id string) (Model, bool) {
	for _, m := range catalog {
		if m.ID == id {
			return m, true
		}
	}
	return Model{}, false
}

// The pins are the family pins table's where it has the repo
// (TestFamilyPins); the omni models' are also sglang_omni_mlx/native/ci's
// models.json or model_pins.json, the Whisper tokenizers that file's
// (TestOmniPins). Qwen3-ASR 1.7B (8bit) is first, the recommended one;
// MOSS-Transcribe-Diarize follows the two Qwen3-ASR ones, then Voxt 1.x's
// other local models, with the files their native servers read.
// The language models' files are those Voxt's loaders take (weights,
// configs, tokenizer, chat template): Qwen3.5-4B-OptiQ without its
// optiq/ vision tower and MTP head, Hy-MT2's one GGUF file of the repo.
// The borrowed models are Dicta's and AudioSmith's, whole snapshots.
var catalog = []Model{
	{
		ID: ASRAccurate, Name: "Qwen3-ASR 1.7B (8bit)", Kind: ASR, Runtime: Omni, Default: true, Needs: []string{VADSilero}, Draft: ASRAccurateDraft,
		Family: "qwen3-asr", Quant: "8bit", Alternatives: []string{ASRFast},
		Repo: "mlx-community/Qwen3-ASR-1.7B-8bit", Revision: "a8379a2e2f9e313c9292cdf1af4055ab56d50d55",
		Files: []File{
			{"chat_template.json", 1161, "75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff", false},
			{"config.json", 7188, "1b76b3b6c655fc54595da025f7a96474ad9fa86363303fbdd61a7d8483ccfaf7", false},
			{"generation_config.json", 142, "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c", false},
			{"merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", false},
			{"model.safetensors", 2463307541, "bf304b009cc7eca79283056f787b44c952d24ac22cec787b39732bba3c23c13c", true},
			{"model.safetensors.index.json", 78968, "0a5d0ec11188602242ff81a9969883d0fdeb98cd5d85cd1413089d897c201af5", false},
			{"preprocessor_config.json", 330, "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d", false},
			{"tokenizer_config.json", 12487, "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c", false},
			{"vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", false},
		},
	},
	{
		ID: ASRFast, Name: "Qwen3-ASR 0.6B (4bit)", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero}, Draft: ASRFastDraft,
		Family: "qwen3-asr", Quant: "4bit",
		Repo: "mlx-community/Qwen3-ASR-0.6B-4bit", Revision: "313d850181767edf09f00a9c289becca70e58cd0",
		Files: []File{
			{"chat_template.json", 1161, "75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff", false},
			{"config.json", 7187, "923618cf5ca452fda0253a6be5c1a17f94a2e4851d3b98beb45848565587bd72", false},
			{"generation_config.json", 142, "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c", false},
			{"merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", false},
			{"model.safetensors", 708236945, "70c7e67e588062adce4f10796e47ad42ead51c6671eda61a0987eae38ca95ddf", true},
			{"model.safetensors.index.json", 71814, "e3bb80ef0fd42a5be07b04e90c97d60460bbde8af3531e0bfe9100a61404d81a", false},
			{"preprocessor_config.json", 330, "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d", false},
			{"tokenizer_config.json", 12487, "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c", false},
			{"vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", false},
		},
	},
	{
		ID: ASRMoss, Name: "MOSS-Transcribe-Diarize", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero},
		Family: "moss-transcribe-diarize", Quant: "bf16", Draft: ASRMossDraft,
		Repo: "OpenMOSS-Team/MOSS-Transcribe-Diarize", Revision: "704aa4a9c304e8520be88901e0d1960158ef5b15",
		Files: []File{
			{"config.json", 2335, "2b2b7a6e61334152bdd7ecf8a4da3073b4940a097e193d1d2b22093e77535234", false},
			{"merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", false},
			{"model-00000-of-00001.safetensors", 1817113576, "9a0ceb4ab7330357db3ff583dba8d83625d5b733b00e1d55d6970e11b07026c4", true},
			{"processor_config.json", 292, "a978c2dd54a65b576c3dae4b654fe9bcbac1184c6db2df0afb2c90fcdc872ae7", false},
			{"tokenizer.json", 11423222, "bcf03774334462d6e34b5005cb11120a62275f146ee2953e68731ecdbce84fbb", true},
			{"tokenizer_config.json", 503, "61d04c96104177240688396655ae3f7cf38ce2ea036db867a1d2b6883e27c3d5", false},
			{"vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", false},
		},
	},
	{
		ID: ASRQwen6bit, Name: "Qwen3-ASR 1.7B (6bit)", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero}, Draft: ASRAccurateDraft, DraftOptIn: true,
		Family: "qwen3-asr", Quant: "6bit",
		Repo: "mlx-community/Qwen3-ASR-1.7B-6bit", Revision: "edd077a475c4da058e25b6e6ec1199115ca1be2b",
		Files: []File{
			{"chat_template.json", 1161, "75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff", false},
			{"config.json", 7188, "243c07b95f6ade8db20e73b3aa2b0ba101f8bcce75b82557f7d8e957838bcf25", false},
			{"generation_config.json", 142, "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c", false},
			{"merges.txt", 1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", false},
			{"model.safetensors", 2033194557, "cacb094fef227ec2a5908d0136b3ad3384d95e0e2a8a915984ce577e4b12b2ba", true},
			{"model.safetensors.index.json", 78968, "703625934380698dbe06a62aa0e50167ec30fb4d9a383da171af6dd07c56e82d", false},
			{"preprocessor_config.json", 330, "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d", false},
			{"tokenizer_config.json", 12487, "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c", false},
			{"vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", false},
		},
	},
	{
		ID: ASRWhisperTurbo, Name: "Whisper Large v3 Turbo", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero, AuxWhisperLarge},
		Family: "whisper", Quant: "fp16",
		Repo: "mlx-community/whisper-large-v3-turbo", Revision: "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
		Files: []File{
			{"config.json", 268, "b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379", false},
			{"weights.safetensors", 1613977612, "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6", true},
		},
	},
	{
		ID: ASRWhisperLarge, Name: "Whisper Large v3", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero, AuxWhisperLarge},
		Family: "whisper", Quant: "fp16", Draft: ASRWhisperLargeDraft,
		Repo: "mlx-community/whisper-large-v3-mlx", Revision: "49e6aa286ad60c14352c404340ded53710378a11",
		Files: []File{
			{"config.json", 269, "34982ce6ae286095000f82ae9583b3431639e8b092bf60c961f203745e6500e3", false},
			{"weights.npz", 3083520416, "05ff791ce3630fae47e7c51004e9666204d786246ec07cac6110af768099b40d", true},
		},
	},
	{
		ID: ASRWhisperSmall, Name: "Whisper Small", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero, AuxWhisperSmall},
		Family: "whisper", Quant: "fp16",
		Repo: "mlx-community/whisper-small-mlx", Revision: "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e",
		Files: []File{
			{"config.json", 266, "e8f58e638208af66d5d5d67801259dc7a12d199e971967a9f9d33a8e3635668e", false},
			{"weights.npz", 481307592, "55b6674c9b339702d486e2b1573839a66f8ec8f821ed2886993ef717a86b09f5", true},
		},
	},
	{
		ID: ASRParakeet, Name: "Parakeet TDT 0.6B v3", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero},
		Family: "parakeet", Quant: "fp32",
		Repo: "mlx-community/parakeet-tdt-0.6b-v3", Revision: "ed2b7e8c15f9aaa0b5772e2efb986255eaef7e15",
		Files: []File{
			{"config.json", 244093, "f320f1292511f34ec47f513755fe20fd01dbfc09a925d42730e66059a6e1ef4c", false},
			{"model.safetensors", 2508288736, "05e01c7f396c298cf7d23f61da7b504adeab698f0aaeafd9c82d198625464592", true},
		},
	},
	{
		ID: ASRSenseVoice, Name: "SenseVoice Small", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero},
		Family: "sensevoice", Quant: "fp32",
		Repo: "mlx-community/SenseVoiceSmall", Revision: "8ddd966bd96243cff196422f81f0c5d955814792",
		Files: []File{
			{"am.mvn", 11203, "29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5", false},
			{"chn_jpn_yue_eng_ko_spectok.bpe.model", 377341, "aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8", true},
			{"config.json", 517, "32b996111892031dfe4b73751864d93c769391aa213427ea65daf2ecdef7caa5", false},
			{"model.safetensors", 936100124, "7abe356045684ae374ea60e6b8dbc967222d7d1e35cc222be870c94630b1c38a", true},
		},
	},
	{
		ID: ASRCohere, Name: "Cohere Transcribe 03-2026 (fp16)", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero},
		Family: "cohere-transcribe", Quant: "fp16",
		Repo: "beshkenadze/cohere-transcribe-03-2026-mlx-fp16", Revision: "06bbe0d853a93cbbf7c1f40cffccd4c5481459ef",
		Files: []File{
			{"config.json", 3998, "5de7e586cec6d8f51225c8d5fe17a56a3043dda9af8c42f9cb01dd545905eb18", false},
			{"model.safetensors", 4131827448, "1ec6ba9ee27da02b21b3ffdb5183b77020351d3331d05a74ad8d58a09394a2b8", true},
			{"tokenizer.model", 492827, "6d21e6a83b2d0d3e1241a7817e4bef8eb63bcb7cfe4a2675af9a35ff3bbf0e14", true},
			{"tokenizer_config.json", 48141, "0dfeb3eeba07bccaa1b4bf78f3135ad3059acf8d18f681675832b285ac0035b0", false},
		},
	},
	{
		ID: ASRNemotron, Name: "Nemotron 3.5 ASR 0.6B (8bit)", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero},
		Family: "nemotron-asr", Quant: "8bit",
		Repo: "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit", Revision: "7279359e4481b5e9e185a318bd618e429c6d86cd",
		Files: []File{
			{"config.json", 159605, "f30c7bc469fc01fd5483172b4d7c75075030ddb60f347589c44e216b0a5ea9b6", false},
			{"model.safetensors", 755598923, "a64a4da048e7d28dde4cd4ff61ce59308a63314bb5563e73e06c24aae50ea941", true},
		},
	},
	{
		ID: ASRXASR, Name: "X-ASR Zipformer (int8, CPU)", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero},
		Family: "xasr", Quant: "int8",
		Repo: "Qun1023/x-asr-zipformer-int8-onnx", Revision: "fedf94d12b93452d446e15899e335d65aa61bf01",
		Files: []File{
			{"bpe.model", 119265, "f87a38025a5fdd1e4e9591f6a44bb81295097ce0b80df6f4ab9f44e52c64ca5f", true},
			{"bpe.vocab", 69594, "28fc94d67aae53d8c58010fcfb16fc8c2f8dd263e03f3490c98210e354e8f914", false},
			{"decoder-epoch-99-avg-1.onnx", 11309084, "72f47405d3c1033bebccbef82f90071e7b4ba3e71b9c986f2b74244b25723aed", true},
			{"encoder_v2_fast.int8.onnx", 159473415, "47aba386d125cf2e6c82c629ea8e7efca5a6e14cad0390b61c19bbf5577d41c8", true},
			{"joiner-epoch-99-avg-1.int8.onnx", 2581422, "aedb7fa697b2ab43f20499826fff7c997eea7d67db77be97769aeeeb726e63b3", true},
			{"tokens.txt", 58806, "b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c", false},
		},
	},
	{
		ID: ASRTinyASR, Name: "TinyASR (zh/en, INT4 CPU)", Kind: ASR, Runtime: Omni, Needs: []string{VADSilero},
		Family: "tinyasr", Quant: "int4",
		Repo: "TelegramMessenger/TinyASR", Revision: "fd84d0d9d53869464859e521b7e783ddae89f056",
		Files: []File{
			{"models/en-ru-uk.tzf.gz", 33400935, "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53", true},
			{"models/silero_vad.onnx.gz", 1936861, "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13", true},
			{"models/tinylid.bin.gz", 3877996, "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876", true},
			{"models/tinypar.tpar.gz", 714826, "cc84c450dd4e4fd84932e09f1e4154cced22ce2026a2e949d26ceeca072a4d50", true},
			{"models/zh.tzf.gz", 37248428, "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59", true},
		},
	},
	{
		ID: AuxWhisperLarge, Name: "Whisper Large v3 tokenizer", Kind: Aux, Runtime: Omni, Family: "whisper",
		Repo: "openai/whisper-large-v3", Revision: "06f233fe06e710322aca913c1bc4249a0d71fce1",
		Files: []File{
			{"generation_config.json", 3903, "fbdfa70135de9b1d31553393f14e80aaeb1936ea36576b2ba864055943c09d23", false},
			{"merges.txt", 493869, "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6", false},
			{"tokenizer_config.json", 282843, "844b642c73a91359722f47b35705f7174686df33d252695d8572cf9ac03a6389", false},
			{"vocab.json", 1036558, "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387", false},
		},
	},
	{
		ID: AuxWhisperSmall, Name: "Whisper Small tokenizer", Kind: Aux, Runtime: Omni, Family: "whisper",
		Repo: "openai/whisper-small", Revision: "973afd24965f72e36ca33b3055d56a652f456b4d",
		Files: []File{
			{"generation_config.json", 3868, "71565b8ef50d0bf7a1193ed4bbed195b94e70c18894d81bba2f1233dcec3ab53", false},
			{"merges.txt", 493869, "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6", false},
			{"tokenizer_config.json", 282683, "2a4c4281cf9f51ac6ccc406fdc711a087afe6530f671fa7b80953edc498275ce", false},
			{"vocab.json", 835550, "8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9", false},
		},
	},
	{
		ID: VADSilero, Name: "Silero VAD v6", Kind: VAD, Runtime: Omni, Default: true, Family: "silero-vad",
		Repo: "mlx-community/silero-vad-v6", Revision: "2ebf4a5e10726a2e78ddd4d70eedfb6f1c33eb06",
		Files: []File{
			{"config.json", 463, "9fe1befb9692a0d4135adadc33f8075ef6d350bd2391b88d750f2c233f97fa0b", false},
			{"model.safetensors", 1237860, "65b6c5f0293cbc44d109e58bef78b474d9c65dedbee814cf0b90ef5f0d9150ff", true},
		},
	},
	{
		ID: ASRAccurateDraft, Name: "Qwen3-ASR 1.7B DFlash draft", Kind: Draft, Runtime: Omni, Family: "qwen3-asr-dflash", Quant: "bf16",
		Repo: "wilsonzheng0327/Qwen3-ASR-1.7B-dflash", Revision: "23a0db8ae3f0724ccb7227c969a57651ddade2e0",
		Files: []File{
			{"config.json", 1858, "890b34fd509f74fa8aeceaaea921d5d9a7110f177b75185aa54d4edb9f6af4e1", false},
			{"model.safetensors", 725684336, "00c32b078e3613073c0437e69519eb7811cbf97fcbd0066d05d62be7273670b8", true},
		},
	},
	{
		ID: ASRFastDraft, Name: "Qwen3-ASR 0.6B DFlash draft", Kind: Draft, Runtime: Omni, Family: "qwen3-asr-dflash", Quant: "bf16",
		Repo: "wilsonzheng0327/Qwen3-ASR-0.6B-dflash", Revision: "75da55f3170c28ce70379b96921c1cf9a331d008",
		Files: []File{
			{"config.json", 1858, "de349d2f8494363a3a3641ca6554a3841e001f769de089974a5349c9580931da", false},
			{"model.safetensors", 262451248, "bbfc427b9e57cb3663d23ab796d05ca82070bbdfe4c42dc9a5813430a0ace219", true},
		},
	},
	{
		ID: ASRMossDraft, Name: "MOSS-Transcribe-Diarize DFlash draft", Kind: Draft, Runtime: Omni, Family: "moss-transcribe-diarize-dflash", Quant: "bf16",
		Repo: "wilsonzheng0327/MOSS-Transcribe-Diarize-dflash", Revision: "2e3f00b0932112e4f92a4ef67a4cd60ee855056c",
		Files: []File{
			{"config.json", 1888, "c240f41c98040d6eec7ca8f0f6bd548d3d9df302cbe10f5a91e2e833d1463250", false},
			{"model.safetensors", 262451248, "b7ee3fde257d5f0c95a0f8805f62934e202e4d6b7d993f04dd53e4d512045a10", true},
		},
	},
	{
		ID: ASRWhisperLargeDraft, Name: "Whisper Large v3 Distil draft", Kind: Draft, Runtime: Omni, Family: "whisper-distil", Quant: "bf16",
		Repo: "wilsonzheng0327/Whisper-large-v3-distil-draft", Revision: "257104348ea24677cf6338967592a9d6078b383b",
		Files: []File{
			{"config.json", 1225, "e771f2e9f9ebb1838830c00d3aa2ce7e240874ef0133fa5fab8cd189ca766cdb", false},
			{"generation_config.json", 4242, "2d07fa6d3ad06295b03b3be822a20b817949c26fdcb45d73c6e73cd4cdbd91b1", false},
			{"model.safetensors", 1512875008, "de43643bd06cb2139943899fe56ef43a21ed8623f3bf24e57d96592105c30bf3", true},
		},
	},
	{
		ID: LLMBalanced, Name: "Qwen3.5 4B OptiQ (4bit)", Kind: LLM, Retired: true, Runtime: MLX, Default: true,
		Family: "qwen3.5", Quant: "4bit", Alternatives: []string{LLMQwen3, LLMGemma4},
		Repo: "mlx-community/Qwen3.5-4B-OptiQ-4bit", Revision: "6cb5bdfd0bf15f484881fb9f1ab6d7c840fddde9",
		Files: []File{
			{"chat_template.jinja", 7756, "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715", false},
			{"config.json", 55543, "aa725a49a83c5503506ff7dcbc57efdaeb7e64a5fa6e4b547d49979a29aec1b3", false},
			{"generation_config.json", 148, "f2130efdf66df1834aa4f7a6e48752e88a8dff41965739c6ffb2bb26c841615e", false},
			{"kv_config.json", 528, "5de3659fa5db489d9ae8ef95eee8963ae6c778099a4de06de7994cce61d82129", false},
			{"model.safetensors", 3269669552, "5d59fea455202270c0f7f71a1902516b06457df5600c3182e1ff9163c33287c1", true},
			{"model.safetensors.index.json", 100945, "67306a1f0b0181d92adfe92fce654b6c91ee0c5c2b51b0de114ced2a2ecdbcbc", false},
			{"optiq_metadata.json", 26224, "38eb38a541e2b169c258630fd4a64b2bf256a024abfc55ff0935f0ec495d4be2", false},
			{"tokenizer.json", 19989343, "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4", true},
			{"tokenizer_config.json", 1135, "b2bed5e033438f09f22b0ce9522115b4807d9bbcc3b82bf23372cb74d93ed081", false},
		},
	},
	{
		ID: LLMFast, Name: "Qwen3.5 2B (4bit)", Kind: LLM, Retired: true, Runtime: MLX,
		Family: "qwen3.5", Quant: "4bit", Alternatives: []string{LLMQwen3, LLMGemma4},
		Repo: "mlx-community/Qwen3.5-2B-4bit", Revision: "674aaa7240b91e8012fcad5d791b7dfe5ba90207",
		Files: []File{
			{"chat_template.jinja", 7755, "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80", false},
			{"config.json", 3113, "beb7fc5a6e0405fe332821cf1a8ef7b69bb390a8c8933171647de5579debf949", false},
			{"model.safetensors", 1722271785, "713fe7e5d3c3965f7106b0d0ee17615f7869c23c8d327996df8c1196fbcf07d5", true},
			{"model.safetensors.index.json", 81722, "8294c05cca7d53a6c33e3db2b379539bd296d054e0b689711b16b6ac93c7e49d", false},
			{"preprocessor_config.json", 390, "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516", false},
			{"processor_config.json", 1300, "14932921ca485d458a04dafd8069fbb0a4505622a48208d19ed247115801385b", false},
			{"tokenizer.json", 19989343, "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4", true},
			{"tokenizer_config.json", 1139, "e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182", false},
			{"video_preprocessor_config.json", 385, "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13", false},
			{"vocab.json", 6722759, "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003", false},
		},
	},
	{
		ID: LLMTranslate, Name: "Hy-MT2 1.8B (Q4_K_M)", Kind: LLM, Retired: true, Runtime: GGUF, Features: []string{"translate"},
		Family: "hy-mt2", Quant: "Q4_K_M",
		Repo: "tencent/Hy-MT2-1.8B-GGUF", Revision: "a0c709d9fac510f2c807aa3af52872340dc37a4a",
		Files: []File{
			{"Hy-MT2-1.8B-Q4_K_M.gguf", 1133080448, "dc5f44fcf1fa496ee7ad725982c0c8c553a4de00259b53af84c4b89fb0c06699", true},
		},
	},
	{
		ID: LLMQwen3, Name: "Qwen3 4B Instruct 2507 (4bit)", Kind: LLM, Retired: true, Runtime: MLX, Borrowed: true,
		Family: "qwen3", Quant: "4bit", Bytes: 2278969697,
		Repo: "mlx-community/Qwen3-4B-Instruct-2507-4bit", Revision: "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b",
	},
	{
		ID: LLMGemma4, Name: "Gemma 4 E4B (4bit)", Kind: LLM, Retired: true, Runtime: MLX, Borrowed: true,
		Family: "gemma4", Quant: "4bit", Bytes: 5179239349,
		Repo: "mlx-community/gemma-4-e4b-it-4bit", Revision: "475b9088d29754a3379866cf5aeb6b41acd313c2",
	},
	nemotron3Model,
	{
		ID: ANECohere2B, Name: "Cohere Transcribe 2 2B (int8)", Kind: ASR, Runtime: CoreML, Default: true, Needs: []string{VADSilero, AuxNemotronDiar},
		Family: "cohere-transcribe-ane", Quant: "int8",
		Repo: "ultragtx/cohere-transcribe-2.0-coreml-int8", Revision: "7a0c64c7e4b14e32b91438b3fe2bf0a9a223dce6",
		Files: []File{
			{"decoder_q16_c128_f150.mlmodelc/analytics/coremldata.bin", 243, "c2376fb95229d47e7ce1448c2c4527f2be9ba92816dccebd2196b9951180c447", true},
			{"decoder_q16_c128_f150.mlmodelc/coremldata.bin", 1801, "a331e3003f7ea95b53292303417acbdaf8758ec99719b1a4d13e7eb84d236c13", true},
			{"decoder_q16_c128_f150.mlmodelc/metadata.json", 18248, "1089df5fcc7326a421006d9861bec279c83f6c5725cff919aaf2f120a76c75a9", false},
			{"decoder_q16_c128_f150.mlmodelc/model.mil", 331958, "91da216649620636217d00cf66e29d2c12781a99b3a282a350b30674a7ebe10d", false},
			{"decoder_q16_c128_f150.mlmodelc/weights/weight.bin", 134846976, "b30df3f851a4a78400a23e480062e8860d642f01d835e1b64d36ffe6bd253f2e", true},
			{"decoder_q1_c128_f150.mlmodelc/analytics/coremldata.bin", 243, "9ed11383b3add5563bef1cf5099c5053bf35a0a574ec403f123fee917483bccf", true},
			{"decoder_q1_c128_f150.mlmodelc/coremldata.bin", 1801, "cb8e4abcb3fa13229d6d66f73dc5b9527dca619bdf6e6ae0fc77693b87b8601d", true},
			{"decoder_q1_c128_f150.mlmodelc/metadata.json", 18207, "9a055c4075a0367f453ac630699b2d7f68f44b15b5823fa04833245d3ba4b4e8", false},
			{"decoder_q1_c128_f150.mlmodelc/model.mil", 331202, "6f27cb3a69f9f06312b5b7cf37b86e8a48cba91db2e6d171f3b567deffe63286", false},
			{"decoder_q1_c128_f150.mlmodelc/weights/weight.bin", 134846976, "b30df3f851a4a78400a23e480062e8860d642f01d835e1b64d36ffe6bd253f2e", true},
			{"encoder_1200_p0of6.mlmodelc/analytics/coremldata.bin", 243, "7cdb58e9d02a8fc60260dcebe85618e20b881a17e447de6d3b5c2b30812f031a", true},
			{"encoder_1200_p0of6.mlmodelc/coremldata.bin", 417, "ec4c42484bcbfb5a750a8a48c14889f650d6f47b7418006732806b451ccbfca6", true},
			{"encoder_1200_p0of6.mlmodelc/metadata.json", 2694, "b90c4a14551293bc106f5ec6c5a3db9e2673f374a9d0a7020b0466ac1b5b22d3", false},
			{"encoder_1200_p0of6.mlmodelc/model.mil", 418643, "38671d7c7af2834f2bb9b71899a93203d061df3b323c25b991bde8d8e276153e", false},
			{"encoder_1200_p0of6.mlmodelc/weights/weight.bin", 334174016, "b995318faa7d8bfbdbb7a476a449de4669c55ac1768cbbe2f2bcf94e58e66488", true},
			{"encoder_1200_p1of6.mlmodelc/analytics/coremldata.bin", 243, "57fe6d152bd3fbe8006f23553b4974f6928fa2ebf6feec4c080193da3d777ad7", true},
			{"encoder_1200_p1of6.mlmodelc/coremldata.bin", 409, "bcd022ade09e848bd8ec1f89b2c56370c0556383369695ca3435c4f2b0aab11a", true},
			{"encoder_1200_p1of6.mlmodelc/metadata.json", 2627, "d9f5b76380afb294de8c85782dec263ce035917abdd3a523c4a68bacfa4cd34f", false},
			{"encoder_1200_p1of6.mlmodelc/model.mil", 386596, "4b15119a8cddd6080f86e1acd0cc36811567507e1516c405271b6e4019826bbe", false},
			{"encoder_1200_p1of6.mlmodelc/weights/weight.bin", 328779072, "232458f49a3cbf10e210168d96371f1b21ac1cd2769318b0d3350d6dc1ddae34", true},
			{"encoder_1200_p2of6.mlmodelc/analytics/coremldata.bin", 243, "779f53406020002572fb910539bed794f411cdb93a5266da99ca0f583e03169f", true},
			{"encoder_1200_p2of6.mlmodelc/coremldata.bin", 409, "eb997dea7350a696d41d56c5364ca6657e6be4ef8fa9dff706bef0d9b30a31d2", true},
			{"encoder_1200_p2of6.mlmodelc/metadata.json", 2627, "8ec03a13adfcb7bef7f414e072d75f275b19a64d03bafa3ac1a4f0674d2b41ac", false},
			{"encoder_1200_p2of6.mlmodelc/model.mil", 386758, "ed9fe68b6cfbf19b860bb804a6997f1b1df8abe286ab8c4f44926d46df343525", false},
			{"encoder_1200_p2of6.mlmodelc/weights/weight.bin", 328779072, "fed1de3a15504072dccfc1d8d64ceadd8768439294afecc5bedb210324466df4", true},
			{"encoder_1200_p3of6.mlmodelc/analytics/coremldata.bin", 243, "30699c4ffb157b6a47a420b3113d7999924291c08735323b5245f6b2bae78a05", true},
			{"encoder_1200_p3of6.mlmodelc/coremldata.bin", 409, "ef9f03400c46de6c22bd6fbef5800ef0e6545f526eaf65615f022265b270f64b", true},
			{"encoder_1200_p3of6.mlmodelc/metadata.json", 2627, "2347ca39640447ce0df0172226b87c6d61be795d5403d1f1db1b923e9f88c228", false},
			{"encoder_1200_p3of6.mlmodelc/model.mil", 386758, "a4183c4108868db632d104620e0f1e667a8348a7c9557ef0aa1a98eaa9d45ac7", false},
			{"encoder_1200_p3of6.mlmodelc/weights/weight.bin", 328779072, "144231b147a0cade95ea433a678502ea900bd97a8562f34e7e80f96071613310", true},
			{"encoder_1200_p4of6.mlmodelc/analytics/coremldata.bin", 243, "ad05978735e62203a59c3ba984a31b11f6821cd56100fdd810dffeb40c02117b", true},
			{"encoder_1200_p4of6.mlmodelc/coremldata.bin", 409, "bf0c8fbc26fc02c0af66a099bb092454546a9a4cffed6b3b9ecfb94f25c656b1", true},
			{"encoder_1200_p4of6.mlmodelc/metadata.json", 2627, "818cc5d881cf489cef09b12c4388c1b243e25e5120ada66224d54ccb7e64b6fe", false},
			{"encoder_1200_p4of6.mlmodelc/model.mil", 386758, "05c5e40cafd74e450bc6879cbce2f006eed7c335820165f037aef725337f4d69", false},
			{"encoder_1200_p4of6.mlmodelc/weights/weight.bin", 328779072, "8582143bff16abb5107156a443ea5e6c3b7190be14b13865e1408e693b650ba1", true},
			{"encoder_1200_p5of6.mlmodelc/analytics/coremldata.bin", 243, "82af8df54f4a70cd823c12ccd6e531abd6307657fceca36b8a52d7686b198bf4", true},
			{"encoder_1200_p5of6.mlmodelc/coremldata.bin", 844, "0586569ffca04be926dd1248b115c3b0ba6136c07e80f49f07450fb964d73e27", true},
			{"encoder_1200_p5of6.mlmodelc/metadata.json", 7372, "b4b200cda98ca62d50972ee075e47cf70ece711785bb610ae604155d566246c8", false},
			{"encoder_1200_p5of6.mlmodelc/model.mil", 440676, "cbddae3f0c51480de5c5abdb76e08bbbed845f245906b13858cef42af4b1b578", false},
			{"encoder_1200_p5of6.mlmodelc/weights/weight.bin", 346912384, "109c08fce1576a4df084d2b8c2decb8593e432b56df42687e66dc76dbd3dc7eb", true},
			{"vocab.json", 322131, "43439bf10b6818ed8df748a119abd0c8bd8d4d783baf5fa470d3a16903311076", false},
		},
	},
	{
		ID: ANECohereNano, Name: "Cohere Transcribe 2 Nano (int8)", Kind: ASR, Runtime: CoreML, Needs: []string{VADSilero, AuxNemotronDiar},
		Family: "cohere-transcribe-ane", Quant: "int8",
		Repo: "ultragtx/cohere-transcribe-2.0-nano-coreml-int8", Revision: "0e8dff733d3cc49af19def90b8f6b598192ad0d6",
		Files: []File{
			{"decoder_q16_c128_f150.mlmodelc/analytics/coremldata.bin", 243, "c890598d8588d3c8922c0444cd16e5ad2b216974696599addb7c0c9955f515a3", true},
			{"decoder_q16_c128_f150.mlmodelc/coremldata.bin", 1129, "979075dd686911a2a5556476c93450a3f7751531ccb614ef85453251cc6f0ffb", true},
			{"decoder_q16_c128_f150.mlmodelc/metadata.json", 10693, "3fefe2ae89f859c2475985ce88da5a426ae96a18f772b6f3453f6e5258d048b3", false},
			{"decoder_q16_c128_f150.mlmodelc/model.mil", 171468, "b54e71b7d5aa5b1cb2669ea8583e5b3247e56159a2ccc3288c3936087ee0b7ce", false},
			{"decoder_q16_c128_f150.mlmodelc/weights/weight.bin", 75994624, "13ed27a3184e7d68e1f2a4faa122dbb7692d163865a067f48cd6ac9ccd720cae", true},
			{"decoder_q1_c128_f150.mlmodelc/analytics/coremldata.bin", 243, "5f0a9fbc3e59b0b9ac8348ae5c362eaaee26c7ed6d73a1ab586906a8c816169f", true},
			{"decoder_q1_c128_f150.mlmodelc/coremldata.bin", 1129, "fc35aec42456317e2bc430cb0f5acb5b7b4fbf6b05b604889a11adb1da138fd1", true},
			{"decoder_q1_c128_f150.mlmodelc/metadata.json", 10668, "ee2cb593c7cfde2654250f6fd1870be27b8c78954d3f7f76caff2f2fb0882b28", false},
			{"decoder_q1_c128_f150.mlmodelc/model.mil", 171089, "82161ad077dcb65c4b3be33eddc14fba2a1b80afc89227aa652a8bc5fc94474f", false},
			{"decoder_q1_c128_f150.mlmodelc/weights/weight.bin", 75994624, "13ed27a3184e7d68e1f2a4faa122dbb7692d163865a067f48cd6ac9ccd720cae", true},
			{"encoder_1200.mlmodelc/analytics/coremldata.bin", 243, "ea79c36ed8061b39f78a1d33ecec015227ca9a8e145b35acf962e4d2d8e14180", true},
			{"encoder_1200.mlmodelc/coremldata.bin", 620, "478c4dd0339c0896904d436bfc49e797ed049d4ac9724ea20d04053565ecca2e", true},
			{"encoder_1200.mlmodelc/metadata.json", 4917, "513d08f1dbc830d61a7e39fb87c45cf3239ad2520e8d04bcec4adbb5fd8eba0f", false},
			{"encoder_1200.mlmodelc/model.mil", 1202661, "b1864003ee720877c2099b7df0bc84c88c3bfa3446ba7c7069484c613507dba6", false},
			{"encoder_1200.mlmodelc/weights/weight.bin", 368324736, "16599e66f3b5a57a86a0b19dbb22038f18f92cfe0bb314983990c82e9f2e9b87", true},
			{"vocab.json", 322131, "43439bf10b6818ed8df748a119abd0c8bd8d4d783baf5fa470d3a16903311076", false},
		},
	},
	{
		ID: AuxNemotronDiar, Name: "Nemotron 3 Diarization (fp16)", Kind: Aux, Runtime: CoreML, Family: "nemotron3-diar", Quant: "fp16",
		Repo: "ultragtx/nemotron-3-diarization-coreml", Revision: "80ca5e3a75cfba40589c1054b2af9756be232b09",
		Files: []File{
			{"diar_step_l541.mlmodelc/analytics/coremldata.bin", 243, "683bcde6cf91d81f5b9e27409f5c0ab5fb0c45c762adf501a7729cc4d2f9e00b", true},
			{"diar_step_l541.mlmodelc/coremldata.bin", 396, "41584dd3737c8b22b794a75a92f10a608aa3e9eb80c25b4e9f91dbffaf6f5570", true},
			{"diar_step_l541.mlmodelc/metadata.json", 2280, "a562b0b999a9e25169130bcbf752c3db7a51d3b2e05c90f16dd730798574a35a", false},
			{"diar_step_l541.mlmodelc/model.mil", 546174, "528b628814617cf50bec0292514abb27e34cf394b262f48670fcd42b65ff4fad", false},
			{"diar_step_l541.mlmodelc/weights/weight.bin", 197569664, "be7a4165cfd9e53a3e93f8e11e05845f4298e0ec9c75a6c4fdcdc0b60bf540b3", true},
			{"embedder.f32", 2097152, "add02ccfa230d319e82b55a49e6e2b0ae3d01fb326621b10e04e5aa5dd03d651", true},
			{"silence.f32", 2048, "d4417b3c0eabdf7c47032fac2b5b5a7ee83d819a6ddda8fd8eaf74e2b5cc4ac7", false},
		},
	},
}
