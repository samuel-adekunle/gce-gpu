package vllm

import "embed"

// TemplatesFS bundles bootstrap.sh, vllm-run.sh, systemd units,
// idle-watch.env, and model preset env files.
//
//go:embed all:templates
var TemplatesFS embed.FS
