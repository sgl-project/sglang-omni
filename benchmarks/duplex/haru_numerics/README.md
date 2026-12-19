# Haru numerical reproduction

These Haru pipeline settings reproduce the isolated Haru-4B H20 diagnosis (originally diagnosed on SGLang commit `297e54fd105e974cdf401e5b4d20253a22c16f90` and adapted to Omni's pinned SGLang `1.0.0` backend structure). The defaults leave both settings off.

## FA3 decode

In the Haru pipeline config, set `fa3_single_split_decode: true` on a CUDA deployment using the FA3 decode backend. Haru fixes both the decode kernel and the decode scheduler metadata to one split before generation graph capture. Prefill keeps its configured split policy.

## GDN gated RMSNorm

Set `gdn_single_row_decode_norm: true` with unquantized Haru on CUDA. The GDN gated RMSNorm launch uses one row per block during decode, keeping the same reduction layout across batch sizes. Haru's prompt path uses the standard kernel selection.

## Triton codec

Omni pins `haru-speech==0.1.1`. For isolated verification, apply `03-haru-codec-0.1.1.patch` to the official 0.1.1 source distribution and build the `0.1.1+haru.p26` local wheel. The distribution keeps the release's dependency metadata. The kernel change is proposed upstream in [higurashi-ai/Haru#27](https://github.com/higurashi-ai/Haru/pull/27), which also adds the repeated-reset regression test.

Run these commands in a temporary directory with `OMNI_WORKTREE` set to this checkout.

```bash
curl -fL https://files.pythonhosted.org/packages/c9/8b/b7a1c89e7ce101d4c39dd48c5d9849957fb8c31890819eb3f397b46e798f/haru_speech-0.1.1.tar.gz -o haru_speech-0.1.1.tar.gz
echo 'e4fc803add6c9082c562849d4a8a46f994d9d88956d8fca1f6349f04c77bcf68  haru_speech-0.1.1.tar.gz' | sha256sum -c -
tar -xf haru_speech-0.1.1.tar.gz
git -C haru_speech-0.1.1 apply "$OMNI_WORKTREE/benchmarks/duplex/haru_numerics/03-haru-codec-0.1.1.patch"
uv build --wheel --out-dir wheels haru_speech-0.1.1
uv pip install --no-deps --target codec-override 'wheels/haru_speech-0.1.1+haru.p26-py3-none-any.whl'
```

Prepend the absolute path to `codec-override` to `PYTHONPATH` for the isolated server. Set `fa3_single_split_decode: true` and `gdn_single_row_decode_norm: true` for the combined Haru check. Production dependency updates can use the published Haru release that includes the codec fix.
