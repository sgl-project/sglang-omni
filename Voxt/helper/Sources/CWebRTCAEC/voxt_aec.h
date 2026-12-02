// A C face for WebRTC's echo canceller (AEC3), so Swift sees no C++:
// helper/WebRTC/voxt_aec.cpp, built into libvoxtaec.a with the library by
// scripts/build-webrtc-apm.sh.
#ifndef VOXT_AEC_H
#define VOXT_AEC_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VoxtAEC VoxtAEC;

/// A canceller for mono audio at sample_rate (8000, 16000, 32000 or
/// 48000), else NULL.
VoxtAEC *voxt_aec_new(int sample_rate);
void voxt_aec_free(VoxtAEC *aec);

/// One 10 ms block (sample_rate / 100 samples, floats in [-1, 1]): the
/// sound played (reference), then the microphone's, which it cancels in
/// place. 0, or WebRTC's error code.
int voxt_aec_process(VoxtAEC *aec, const float *reference, float *capture);

/// The delay it found between the reference and its echo, in ms; -1
/// before it found one.
int voxt_aec_delay_ms(VoxtAEC *aec);

/// How late its output is: the microphone's sample from this many samples
/// before (AEC3 works in blocks of its own; 128 at 16 kHz).
int voxt_aec_latency(VoxtAEC *aec);

#ifdef __cplusplus
}
#endif

#endif
