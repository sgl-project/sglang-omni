// Package gtcrn implements a pure-Go, zero-dependency streaming engine for
// GTCRN (Grouped Temporal Convolutional Recurrent Network, 16 kHz mono,
// 512-point STFT, 256-sample / 16 ms hop) plus SNR-gated Observation Addition
// (wet/dry blending) so quiet/whispered speech is automatically bypassed while
// noisy environments receive artifact-safe speech enhancement.
//
// Model architecture and pretrained weights (`gtcrn_simple.onnx`, folded to
// 47,665 FP16 parameters in weights.f16.gz):
//
//	Xiaobin Rong et al., "GTCRN: A Speech Enhancement Model Requiring Ultralow
//	Computational Resources", ICASSP 2024.
//	https://github.com/Xiaobin-Rong/gtcrn (MIT License).
package gtcrn
