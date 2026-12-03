// C wrapper around WebRTC's echo canceller (AEC3) so Swift avoids C++:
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

/// Estimated echo delay behind the reference in ms, or -1 until AEC3 has one.
int voxt_aec_delay_ms(VoxtAEC *aec);

/// Fixed output latency in samples (AEC3's internal blocking; 128 at 16 kHz):
/// each output sample is the input from this many samples earlier.
int voxt_aec_latency(VoxtAEC *aec);

#ifdef __cplusplus
}
#endif

#endif
