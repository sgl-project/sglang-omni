#!/bin/bash
# Inside the container: MiniCPM-o duplex on cards 0,1; Qwen3.8-27B TP4 on 2-5; Qwen3-ASR on 6. Loopback only.
# SGLIVE_DEVICE=xpu: Qwen3.8-27B TP4 from card LLM_BASE_GPU (0); MiniCPM-o thinker on FRONT_GPU (4); its other stages on SHARED_GPU (5); Qwen3-ASR on ASR_GPU (SHARED_GPU).
W=${WORK_DIR:?set WORK_DIR to the folder with venv/, src/sglang-omni, models/ and hf/}; L=${LOG_DIR:-$W/logs}; V=$W/venv; REPO=$W/src/sglang-omni
# Note (Jiaxin Deng): LLM_PYTHON may point at an sglang >= 1.0.1 env: 1.0.0 gets no prefix hits on screenshot requests,
# and the omni venv must stay on its pinned sglang for the ASR.
LLM_PY=${LLM_PYTHON:-$V/bin/python}
# Note (Jiaxin Deng): drafting with the MTP head is measured on sglang 1.0.1 only, in the env LLM_PYTHON points at.
LLM_SPEC=; [ -n "$LLM_PYTHON" ] && LLM_SPEC="--speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --max-running-requests 16"
# Note (Yanchuan Tang): sglang 1.0.1 at its default level 2 can drop the cached system prompt after a step on an unchanged
# screen (sgl-project/sglang#55741, fixed after 1.0.1); level 3 keeps it.
LLM_CACHE=; [ -n "$LLM_PYTHON" ] && LLM_CACHE="--hybrid-cache-checkpoints-level 3"
# Note (XXXXRT666): sglang 1.0.1 records the linear-attention prefill in its CUDA graphs only with the Triton kernel, and
# without an error leaves it out with the default one.
LLM_FAST= LLM_ENV=
[ -n "$LLM_PYTHON" ] && LLM_FAST="--linear-attn-prefill-backend triton" \
  LLM_ENV="SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND=1 SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS=16"
mkdir -p $L
export PATH=$V/bin:$PATH HF_HOME=$W/hf HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID SGLANG_OMNI_STARTUP_TIMEOUT=3600 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd $REPO
case ${SGLIVE_DEVICE:=cuda} in cuda|xpu) ;; *) echo "serve_models.sh: SGLIVE_DEVICE must be cuda or xpu, got '$SGLIVE_DEVICE'" >&2; exit 1;; esac
if [ "$SGLIVE_DEVICE" = xpu ]; then
  LLM=${LLM_BASE_GPU:-0}; FRONT=${FRONT_GPU:-4}; SHARED=${SHARED_GPU:-5}; ASR=${ASR_GPU:-$SHARED}
  CARDS=$($V/bin/python -c "import torch; print(torch.xpu.device_count())") || { echo "serve_models.sh: torch in $V cannot count XPU cards" >&2; exit 1; }
  for G in $LLM $FRONT $SHARED $ASR; do
    case $G in ''|*[!0-9]*) echo "serve_models.sh: card index '$G' is not a non-negative integer" >&2; exit 1;; esac
    [ $G -lt $CARDS ] || { echo "serve_models.sh: card $G is not among the $CARDS visible XPU cards" >&2; exit 1; }
  done
  [ $((LLM + 3)) -lt $CARDS ] || { echo "serve_models.sh: Qwen3.8-27B needs cards $LLM-$((LLM + 3)), but only $CARDS XPU cards are visible" >&2; exit 1; }
  for G in $FRONT $SHARED $ASR; do
    [ $G -lt $LLM ] || [ $G -gt $((LLM + 3)) ] || { echo "serve_models.sh: card $G overlaps Qwen3.8-27B on cards $LLM-$((LLM + 3))" >&2; exit 1; }
  done
  # sglang 1.0.0 cannot keep the prefix cache of this model with the intel_xpu attention backend; 1.0.1 can.
  LLM_XPU=--disable-radix-cache; [ -n "$LLM_PYTHON" ] && LLM_XPU="$LLM_SPEC $LLM_CACHE"
  # CUDA_VISIBLE_DEVICES does not select XPU cards, so each launcher gets its placement flags.
  ( exec $LLM_PY -m sglang.launch_server --model-path Qwen/Qwen3.8-27B --tp 4 --base-gpu-id $LLM --host 127.0.0.1 --port 28903 --mem-fraction-static 0.85 --cuda-graph-backend-decode full --attention-backend intel_xpu --enable-priority-scheduling $LLM_XPU ) > $L/llm.log 2>&1 &
  echo $! > $L/llm.pid
  ( exec $V/bin/sgl-omni serve --model-path Qwen/Qwen3-ASR-1.7B --asr.gpu $ASR --asr.engine.disable_speculative_decoding true --host 127.0.0.1 --port 28902 --mem-fraction-static 0.25 ) > $L/asr.log 2>&1 &
  echo $! > $L/asr.pid
  ( PYTHONPATH=$REPO exec $V/bin/python -m sglang_omni.cli serve --model-path $W/models/MiniCPM-o-4_5 --variant session --max_sessions 1 --thinker.gpu $FRONT --perception.gpu $SHARED --talker.gpu $SHARED --speech.gpu $SHARED --thinker.engine.attention_backend intel_xpu --talker.engine.attention_backend intel_xpu --enable-realtime --host 127.0.0.1 --port 28900 ) > $L/minicpmo.log 2>&1 &
  echo $! > $L/minicpmo.pid
  wait
  exit
fi
# Note (XXXXRT666): cuda_ipc keeps the screenshots on the first GPU, and every rank opens them there. Without peer access
# between the cards, as on the RTX 4090, the first screenshot would end the server, so they go through the host there.
LLM_CARDS=2,3,4,5
[ -n "$LLM_PYTHON" ] && CUDA_VISIBLE_DEVICES=$LLM_CARDS $LLM_PY -c "import sys, torch
sys.exit(not all(torch.cuda.can_device_access_peer(i, 0) for i in range(1, torch.cuda.device_count())))" && LLM_FAST="$LLM_FAST --mm-feature-transport cuda_ipc"
( CUDA_VISIBLE_DEVICES=$LLM_CARDS exec env $LLM_ENV $LLM_PY -m sglang.launch_server --model-path Qwen/Qwen3.8-27B --tp 4 --host 127.0.0.1 --port 28903 --mem-fraction-static 0.85 --enable-priority-scheduling $LLM_SPEC $LLM_CACHE $LLM_FAST ) > $L/llm.log 2>&1 &
echo $! > $L/llm.pid
( CUDA_VISIBLE_DEVICES=6 exec $V/bin/sgl-omni serve --model-path Qwen/Qwen3-ASR-1.7B --host 127.0.0.1 --port 28902 --mem-fraction-static 0.25 ) > $L/asr.log 2>&1 &
echo $! > $L/asr.pid
( CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=$REPO exec $V/bin/python -m sglang_omni.cli serve --model-path $W/models/MiniCPM-o-4_5 --variant session --max_sessions 1 --perception.gpu 1 --talker.gpu 1 --speech.gpu 1 --enable-realtime --host 127.0.0.1 --port 28900 ) > $L/minicpmo.log 2>&1 &
echo $! > $L/minicpmo.pid
wait
