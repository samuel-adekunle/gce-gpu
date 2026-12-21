#!/usr/bin/env bash
# vllm-run: launcher behind vllm.service.
#   vllm-run net-env      resolve the Tailscale IPv4 into /run/vllm-net.env (ExecStartPre)
#   vllm-run exec         exec the pinned vllm/vllm-openai container (ExecStart)
#   vllm-run check-model [path]  validate /etc/vllm/model.env (or path) against the pinned image
set -euo pipefail

readonly NET_ENV=/run/vllm-net.env
readonly CONF_DIR=/etc/vllm
readonly CACHE_ROOT=/srv/vllm
readonly CONTAINER=vllm

die() { echo "vllm-run: $*" >&2; exit 1; }

is_tailscale_ipv4() {
  local ip=$1 a b c d
  [[ $ip =~ ^([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})$ ]] || return 1
  a=${BASH_REMATCH[1]} b=${BASH_REMATCH[2]} c=${BASH_REMATCH[3]} d=${BASH_REMATCH[4]}
  (( a == 100 && b >= 64 && b <= 127 && c <= 255 && d <= 255 ))
}

net_env() {
  local ip=""
  for _ in $(seq 1 60); do
    ip="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
    if is_tailscale_ipv4 "$ip"; then
      break
    fi
    ip=""
    sleep 2
  done
  [[ -n $ip ]] || die "no Tailscale IPv4 after 120 s; refusing to start without the tailnet bind"
  umask 022
  printf 'TS_IP=%s\n' "$ip" >"${NET_ENV}.tmp"
  mv -f "${NET_ENV}.tmp" "$NET_ENV"
  echo "vllm-run: bound to Tailscale ${ip} and 127.0.0.1"
}

load_model_env() {
  local model_file="${1:-$CONF_DIR/model.env}"
  [[ -r $model_file ]] || die "$model_file missing; run 'vllm-lab switch <model>'"
  MODEL="" SERVED_NAME="" MIN_GPUS=1 CHAT_TEMPLATE=""
  VLLM_ARGS=()
  VLLM_EXTRA_ARGS=()
  # shellcheck source=/dev/null
  . "$model_file"
  [[ -n $MODEL ]] || die "MODEL is empty in $model_file"
  [[ -n $SERVED_NAME ]] || die "SERVED_NAME is empty in $model_file"
  [[ $MIN_GPUS =~ ^[1-9][0-9]*$ ]] || die "MIN_GPUS must be a positive integer"
  local arg
  for arg in "${VLLM_ARGS[@]}" "${VLLM_EXTRA_ARGS[@]}"; do
    case $arg in
      --api-key | --api-key=*) die "--api-key must not appear in model.env; it is injected from api.env" ;;
      --host | --host=* | --port | --port=*) die "$arg is fixed by vllm-run (container listens on 0.0.0.0:8000)" ;;
    esac
  done
}

load_image_env() {
  [[ -r $CONF_DIR/image.env ]] || die "$CONF_DIR/image.env missing; rerun bootstrap"
  VLLM_IMAGE=""
  # shellcheck source=/dev/null
  . "$CONF_DIR/image.env"
  [[ $VLLM_IMAGE == *@sha256:* ]] || die "VLLM_IMAGE must be pinned by digest, got '${VLLM_IMAGE}'"
}

gpu_count() {
  nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true
}

check_model() {
  load_image_env
  load_model_env "${1:-$CONF_DIR/model.env}"
  local gpus
  gpus="$(gpu_count)"
  (( gpus >= MIN_GPUS )) || die "$SERVED_NAME needs ${MIN_GPUS} GPU(s); this VM has ${gpus}"
  if [[ -n $CHAT_TEMPLATE ]]; then
    docker run --rm --entrypoint test "$VLLM_IMAGE" -f "$CHAT_TEMPLATE" \
      || die "chat template ${CHAT_TEMPLATE} not found inside ${VLLM_IMAGE}"
  fi
  echo "vllm-run: model.env OK (${MODEL} as ${SERVED_NAME}, ${gpus} GPU(s))"
}

run() {
  [[ -r $NET_ENV ]] || die "$NET_ENV missing; ExecStartPre 'vllm-run net-env' did not run"
  TS_IP=""
  # shellcheck source=/dev/null
  . "$NET_ENV"
  is_tailscale_ipv4 "$TS_IP" || die "refusing to bind non-Tailscale address '${TS_IP}'"
  load_image_env
  load_model_env

  [[ -r $CONF_DIR/api.env ]] || die "$CONF_DIR/api.env missing; push it with 'vllm-lab create'"
  VLLM_API_KEY="" HF_TOKEN=""
  set -a
  # shellcheck source=/dev/null
  . "$CONF_DIR/api.env"
  set +a
  [[ ${#VLLM_API_KEY} -ge 32 ]] || die "VLLM_API_KEY in $CONF_DIR/api.env is missing or shorter than 32 chars"

  local gpus
  gpus="$(gpu_count)"
  (( gpus >= MIN_GPUS )) || die "$SERVED_NAME needs ${MIN_GPUS} GPU(s); this VM has ${gpus}"

  local -a chat_template_args=()
  if [[ -n $CHAT_TEMPLATE ]]; then
    chat_template_args=(--chat-template "$CHAT_TEMPLATE")
  fi
  local -a env_args=(-e VLLM_API_KEY)
  if [[ -n $HF_TOKEN ]]; then
    env_args+=(-e HF_TOKEN)
  else
    unset HF_TOKEN
  fi

  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

  # The API key travels as an inherited environment variable (vLLM reads
  # VLLM_API_KEY) so it never appears in /proc/*/cmdline or `ps` output.
  exec docker run --rm --name "$CONTAINER" \
    --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -p "${TS_IP}:8000:8000" -p "127.0.0.1:8000:8000" \
    -v "${CACHE_ROOT}/hf:/root/.cache/huggingface" \
    -v "${CACHE_ROOT}/vllm-cache:/root/.cache/vllm" \
    -v "${CACHE_ROOT}/flashinfer:/root/.cache/flashinfer" \
    "${env_args[@]}" \
    "$VLLM_IMAGE" \
    "$MODEL" \
    --host 0.0.0.0 --port 8000 \
    --served-model-name "$SERVED_NAME" \
    "${chat_template_args[@]}" \
    "${VLLM_ARGS[@]}" \
    "${VLLM_EXTRA_ARGS[@]}"
}

case "${1:-}" in
  net-env) net_env ;;
  exec) run ;;
  check-model) check_model "${2:-}" ;;
  *) die "usage: vllm-run {net-env|exec|check-model [path]}" ;;
esac
