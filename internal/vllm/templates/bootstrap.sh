#!/usr/bin/env bash
# Idempotent first-boot provisioning for the vllm-lab GPU VM.
# Invoked by `vllm-lab create` over IAP SSH as:
#   sudo bash /tmp/vllm-lab-bootstrap/bootstrap.sh --model <key> --gpus <n> [--image-tag <tag>]
# Never receives secrets: api.env and the Tailscale auth key are pushed separately over stdin.
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly BUNDLE_DIR
readonly LIB_DIR=/usr/local/lib/vllm-lab
readonly CONF_DIR=/etc/vllm
readonly CACHE_ROOT=/srv/vllm
readonly MIN_DRIVER_MAJOR=580
readonly APT_OPTS=(-y -q -o DPkg::Lock::Timeout=600 -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold)

MODEL_KEY=""
EXPECTED_GPUS=""
IMAGE_TAG="v0.35.0"
IMAGE_REPO="vllm/vllm-openai"

log() { printf '[bootstrap] %s\n' "$*"; }
die() { printf '[bootstrap] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
  cat >&2 <<'EOF'
usage: bootstrap.sh --model <key> --gpus <n> [--image-tag <tag>]
EOF
  exit 2
}

parse_args() {
  while (($#)); do
    case $1 in
      --model) MODEL_KEY=${2:?}; shift 2 ;;
      --gpus) EXPECTED_GPUS=${2:?}; shift 2 ;;
      --image-tag) IMAGE_TAG=${2:?}; shift 2 ;;
      -h | --help) usage ;;
      *) die "unknown argument: $1" ;;
    esac
  done
  [[ -n $MODEL_KEY ]] || usage
  [[ $MODEL_KEY =~ ^[a-z0-9][a-z0-9._-]*$ ]] || die "invalid model key '$MODEL_KEY'"
  [[ $EXPECTED_GPUS =~ ^[1-9][0-9]*$ ]] || die "--gpus must be a positive integer"
  [[ $IMAGE_TAG =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid --image-tag '$IMAGE_TAG'"
  [[ -r $BUNDLE_DIR/models/$MODEL_KEY.env ]] || die "unknown model '$MODEL_KEY' (no models/$MODEL_KEY.env in bundle)"
}

wait_for_cloud_init() {
  if command -v cloud-init >/dev/null 2>&1; then
    log "waiting for cloud-init to finish"
    cloud-init status --wait >/dev/null 2>&1 || log "cloud-init reported a non-zero status; continuing"
  fi
}

apt_install() {
  DEBIAN_FRONTEND=noninteractive apt-get install "${APT_OPTS[@]}" --no-install-recommends "$@"
}

apt_update() {
  DEBIAN_FRONTEND=noninteractive apt-get update -q -o DPkg::Lock::Timeout=600
}

check_driver() {
  command -v nvidia-smi >/dev/null 2>&1 \
    || die "nvidia-smi not found; use the ubuntu-accelerator-2404-amd64-with-nvidia-580 image family"
  local driver major count
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d ' ')"
  major="${driver%%.*}"
  [[ $major =~ ^[0-9]+$ ]] || die "could not parse NVIDIA driver version '$driver'"
  ((major >= MIN_DRIVER_MAJOR)) \
    || die "NVIDIA driver $driver is older than R${MIN_DRIVER_MAJOR}; vllm ${IMAGE_TAG} ships CUDA 13.2"
  count="$(nvidia-smi -L | grep -c '^GPU ' || true)"
  ((count == EXPECTED_GPUS)) || die "expected ${EXPECTED_GPUS} GPU(s), nvidia-smi sees ${count}"
  log "driver ${driver}, ${count} GPU(s): $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)"
}

pin_driver_packages() {
  # An unattended driver upgrade without a reboot breaks every new container with
  # "Failed to initialize NVML: Driver/library version mismatch".
  cat >/etc/apt/apt.conf.d/51vllm-lab-nvidia-hold <<'EOF'
Unattended-Upgrade::Package-Blacklist {
    "nvidia-";
    "libnvidia-";
    "linux-modules-nvidia-";
};
EOF
  mkdir -p /etc/needrestart/conf.d
  cat >/etc/needrestart/conf.d/51vllm-lab.conf <<'EOF'
# List services needing a restart; never restart docker or vLLM mid-session.
$nrconf{restart} = 'l';
EOF
}

ensure_base_packages() {
  local missing=()
  local pkg
  for pkg in ca-certificates curl gnupg iputils-ping; do
    dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q 'install ok installed' || missing+=("$pkg")
  done
  if ((${#missing[@]})); then
    apt_update
    apt_install "${missing[@]}"
  fi
}

ensure_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    log "installing docker.io"
    apt_update
    apt_install docker.io
  fi
  systemctl enable --now docker.service >/dev/null
}

ensure_nvidia_container_toolkit() {
  if ! command -v nvidia-ctk >/dev/null 2>&1; then
    log "installing NVIDIA Container Toolkit"
    local keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor --yes -o "$keyring"
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed "s#deb https://#deb [signed-by=${keyring}] https://#g" \
        >/etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt_update
    apt_install nvidia-container-toolkit
  fi
  local before after
  before="$(sha256sum /etc/docker/daemon.json 2>/dev/null || true)"
  nvidia-ctk runtime configure --runtime=docker >/dev/null
  after="$(sha256sum /etc/docker/daemon.json 2>/dev/null || true)"
  if [[ $before != "$after" ]]; then
    log "docker runtime config changed; restarting docker"
    systemctl restart docker.service
  fi
}

ensure_tailscale() {
  if ! command -v tailscale >/dev/null 2>&1; then
    log "installing Tailscale from pkgs.tailscale.com"
    local codename
    codename="$(. /etc/os-release && echo "${VERSION_CODENAME:?}")"
    curl -fsSL "https://pkgs.tailscale.com/stable/ubuntu/${codename}.noarmor.gpg" \
      -o /usr/share/keyrings/tailscale-archive-keyring.gpg
    curl -fsSL "https://pkgs.tailscale.com/stable/ubuntu/${codename}.tailscale-keyring.list" \
      -o /etc/apt/sources.list.d/tailscale.list
    apt_update
    apt_install tailscale
  fi
  systemctl enable --now tailscaled.service >/dev/null
}

install_files() {
  install -d -m 0755 "$LIB_DIR" "$CONF_DIR"
  install -d -m 0755 "$CACHE_ROOT" "$CACHE_ROOT/hf" "$CACHE_ROOT/vllm-cache" "$CACHE_ROOT/flashinfer"
  install -m 0755 "$BUNDLE_DIR/vllm-run.sh" "$LIB_DIR/vllm-run"
  [[ -x /usr/local/bin/vllm-idle-watch ]] || die "/usr/local/bin/vllm-idle-watch missing; upload it before running bootstrap.sh"
  install -m 0644 "$BUNDLE_DIR/vllm.service" /etc/systemd/system/vllm.service
  install -m 0644 "$BUNDLE_DIR/vllm-idle-watch.service" /etc/systemd/system/vllm-idle-watch.service
  install -m 0644 "$BUNDLE_DIR/vllm-idle-watch.timer" /etc/systemd/system/vllm-idle-watch.timer
  if [[ ! -e $CONF_DIR/idle-watch.env ]]; then
    install -m 0644 "$BUNDLE_DIR/idle-watch.env" "$CONF_DIR/idle-watch.env"
  fi
  {
    cat "$BUNDLE_DIR/models/$MODEL_KEY.env"
    printf 'VLLM_EXTRA_ARGS=()\n'
  } >"$CONF_DIR/model.env.new"
  chmod 0644 "$CONF_DIR/model.env.new"
  mv -f "$CONF_DIR/model.env.new" "$CONF_DIR/model.env"
  log "model.env set to ${MODEL_KEY}"
}

image_env_field() {
  (
    # Defaults in case image.env omits a field; the sourced file overrides them.
    # shellcheck disable=SC2034
    VLLM_IMAGE="" VLLM_IMAGE_TAG=""
    # shellcheck source=/dev/null
    . "$CONF_DIR/image.env"
    printf '%s\n' "${!1}"
  )
}

pin_image() {
  local tag_ref="${IMAGE_REPO}:${IMAGE_TAG}" current="" current_tag="" digest_ref
  if [[ -r $CONF_DIR/image.env ]]; then
    current="$(image_env_field VLLM_IMAGE)"
    current_tag="$(image_env_field VLLM_IMAGE_TAG)"
  fi
  if [[ -n $current && $current_tag == "$IMAGE_TAG" ]] \
    && docker image inspect "$current" >/dev/null 2>&1; then
    log "image already pinned: $current"
    return
  fi
  log "pulling ${tag_ref} (about 10 GB compressed)"
  docker pull -q "$tag_ref" >/dev/null
  digest_ref="$(docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$tag_ref" \
    | grep "^${IMAGE_REPO}@sha256:" | head -n1)"
  [[ -n $digest_ref ]] || die "could not resolve a registry digest for ${tag_ref}"
  printf 'VLLM_IMAGE=%s\nVLLM_IMAGE_TAG=%s\n' "$digest_ref" "$IMAGE_TAG" >"$CONF_DIR/image.env.new"
  chmod 0644 "$CONF_DIR/image.env.new"
  mv -f "$CONF_DIR/image.env.new" "$CONF_DIR/image.env"
  log "pinned ${digest_ref}"
}

smoke_test_gpu_container() {
  local image seen
  image="$(image_env_field VLLM_IMAGE)"
  seen="$(docker run --rm --gpus all --entrypoint nvidia-smi "$image" -L | grep -c '^GPU ' || true)"
  ((seen == EXPECTED_GPUS)) || die "container sees ${seen} GPU(s), expected ${EXPECTED_GPUS}; check nvidia-container-toolkit"
  log "container GPU access OK (${seen} GPU(s))"
}

enable_units() {
  systemctl daemon-reload
  systemctl enable vllm.service >/dev/null
  systemctl enable --now vllm-idle-watch.timer >/dev/null
  log "vllm.service enabled (started by vllm-lab after secrets land); idle watchdog timer active"
}

main() {
  [[ $EUID -eq 0 ]] || die "run as root"
  parse_args "$@"
  wait_for_cloud_init
  ensure_base_packages
  check_driver
  pin_driver_packages
  ensure_docker
  ensure_nvidia_container_toolkit
  ensure_tailscale
  install_files
  pin_image
  smoke_test_gpu_container
  "$LIB_DIR/vllm-run" check-model
  enable_units
  log "bootstrap complete"
}

main "$@"
