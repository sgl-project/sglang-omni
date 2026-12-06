# PCM upload allocation and latency measurements

Local ASR Final and file-VAD requests used to allocate a complete WAV and copy it into a multipart buffer. The candidate builds uploads of up to 512 KiB of PCM once; larger uploads keep form framing, the WAV header and immutable PCM in separate readers. Content-Length and replayable request bodies are preserved.

This measures request packaging and the production Go transcription client against a loopback HTTP receiver with a fixed SSE answer. It excludes speech inference, microphone capture, remote cleanup, insertion and the installed Voxt app. Allocated bytes/op exclude the input PCM allocated before timing. The 600-second case is a transport stress sample.

## Method

- Baseline: `479d023174d5e3eaf4ae17b516d684725f139722` with the same benchmark source added. The recorded baseline binary used a Go overlay restoring the original production files and omitting the candidate-only upload helper/tests.
- Candidate: production source hashes are in [manifest.json](manifest.json); the [benchmark source](../../../internal/omni/upload_bench_test.go) drives the same production client on both sides.
- Apple M4, 24 GiB, macOS 26.6.2, Go 1.27.4 darwin/arm64; `CGO_ENABLED=0`, `GOMAXPROCS=2`.
- PCM16 mono, 16 kHz: deterministic nonzero samples (`pcm[i] = byte(i)`), allocated and filled outside timing. There is no audio file, model or network service dependency.
- Three baseline → candidate → candidate → baseline blocks, fresh process per run: six samples per configuration, each Go benchmark calibrated for 250 ms. HTTP connections get one excluded warm-up upload per audio size.
- The table is the median of the six reported ns/op or B/op values, not an end-to-end dictation percentile or a significance claim. Small differences on the shortest inputs may be noise. Runs used a shared Mac; each process's starting load is recorded.
- See [summary.json](summary.json) for every sample and computed median, and the twelve numbered logs beside this report for raw output. The manifest records source and binary fingerprints.

## Multipart construction

| Audio | Before µs/op | After µs/op | Before allocated bytes/op | After allocated bytes/op |
|---|---:|---:|---:|---:|
| 1 s | 9.91 | 7.30 | 82,741 | 50,047 |
| 2 s | 13.88 | 9.12 | 140,091 | 74,626 |
| 5 s | 28.37 | 16.18 | 336,730 | 172,940 |
| 10 s | 55.50 | 29.92 | 664,470 | 336,810 |
| 16 s | 88.35 | 43.76 | 1,041,364 | 525,248 |
| 17 s | 87.58 | 4.13 | 1,106,885 | 9,081 |
| 30 s | 115.77 | 4.21 | 1,942,494 | 9,081 |
| 120 s | 283.82 | 3.95 | 7,693,478 | 9,080 |
| 600 s | 1356.02 | 3.83 | 38,413,539 | 9,080 |

This phase only constructs the body. It does not transfer PCM, so no bandwidth metric is reported here. The 16/17-second cases bracket the 512 KiB buffering threshold. Short bodies retain net/http's recognized in-memory path; large bodies avoid recording-sized upload allocations.

## Production client and HTTP upload

| Audio | Before ms/op | After ms/op | Reduction | Before allocated bytes/op | After allocated bytes/op |
|---|---:|---:|---:|---:|---:|
| 1 s | 0.115 | 0.112 | 2.5% | 190,498 | 157,656 |
| 2 s | 0.138 | 0.133 | 3.7% | 248,282 | 182,394 |
| 5 s | 0.234 | 0.225 | 3.8% | 448,480 | 282,167 |
| 10 s | 0.404 | 0.375 | 7.1% | 782,828 | 448,386 |
| 16 s | 0.612 | 0.548 | 10.5% | 1,161,340 | 641,173 |
| 17 s | 0.637 | 0.566 | 11.2% | 1,229,894 | 150,438 |
| 30 s | 1.020 | 0.904 | 11.3% | 2,067,740 | 150,793 |
| 120 s | 3.543 | 3.257 | 8.1% | 7,824,908 | 150,099 |
| 600 s | 18.241 | 15.783 | 13.5% | 38,541,626 | 151,913 |

These timings include constructing the request, transferring its complete body over loopback and parsing the fixed SSE answer. They do not measure ASR model speed. The request-size memory reduction is also used by file-VAD uploads through the shared builder; VAD latency is not separately measured in this table.

## Fresh-process peak memory

Eight fresh processes, baseline → candidate → candidate → baseline twice, each with a 600-second PCM input, one excluded warm-up and one timed production-client upload. `/usr/bin/time -l` on Darwin reports maximum resident bytes for this isolated Go test process, including its loopback receiver.

| Configuration | Median maximum resident bytes | MiB |
|---|---:|---:|
| Baseline | 94,232,576 | 89.87 |
| Candidate | 36,790,272 | 35.09 |

Raw results and exact scope are in [peak-memory.json](peak-memory.json) and the eight `peak-*.log` files. This is not total Voxt or model memory, and it does not establish long-session memory behavior.

## Reproduce

From the repository root at the candidate commit, create a clean baseline and copy only the benchmark into it:

```sh
git worktree add --detach /tmp/voxt-upload-baseline 479d023174d5e3eaf4ae17b516d684725f139722
cp Voxt/internal/omni/upload_bench_test.go /tmp/voxt-upload-baseline/Voxt/internal/omni/
(cd /tmp/voxt-upload-baseline/Voxt && CGO_ENABLED=0 go test -c -o /tmp/voxt-upload-baseline.test ./internal/omni)
(cd Voxt && CGO_ENABLED=0 go test -c -o /tmp/voxt-upload-candidate.test ./internal/omni)
```

Run the order three times, preserving every run's output:

```sh
for block in 1 2 3; do
  for sample in baseline candidate candidate baseline; do
    GOMAXPROCS=2 /tmp/voxt-upload-$sample.test \
      -test.run='^$' -test.bench='^BenchmarkFinalMultipart(HTTP)?$' \
      -test.benchtime=250ms -test.count=1 -test.benchmem
  done
done
```

For the fresh-process memory check, repeat this command in the same alternating order, replacing `baseline` with `candidate` as appropriate:

```sh
GOMAXPROCS=2 /usr/bin/time -l /tmp/voxt-upload-baseline.test \
  -test.run='^$' -test.bench='^BenchmarkFinalMultipartHTTP/audio_600s$' \
  -test.benchtime=1x -test.count=1 -test.benchmem
```

Correctness checks cover fixed WAV-header bytes, audio/field equivalence on both sides of the buffering boundary, fresh replay readers and a real HTTP 307 redirect. The ASR provider and Omni suites exercise normal requests, cancellation, VAD, streaming results and failures. No new model-quality score is claimed; model inputs and generation options are preserved.
