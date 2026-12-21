package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/samuel-adekunle/gce-gpu/internal/vllm"
	"github.com/samuel-adekunle/gce-gpu/internal/whisper"
)

type deps struct {
	runVLLM         func(ctx context.Context, args []string) int
	runWhisper      func(ctx context.Context, args []string) int
	runIdleWatch    func(ctx context.Context, args []string) int
	runWhisperServe func(ctx context.Context, args []string) int
	stdout          io.Writer
	stderr          io.Writer
}

func defaultDeps() deps {
	return deps{
		runVLLM: func(ctx context.Context, args []string) int {
			return vllm.Run(ctx, args, vllm.Options{})
		},
		runWhisper: func(ctx context.Context, args []string) int {
			return whisper.Run(ctx, args, whisper.Options{})
		},
		runIdleWatch: func(ctx context.Context, args []string) int {
			return vllm.RunIdleWatch(ctx, args, os.Stdout, os.Stderr)
		},
		runWhisperServe: func(ctx context.Context, args []string) int {
			return whisper.RunServe(ctx, args, os.Stdout, os.Stderr)
		},
		stdout: os.Stdout,
		stderr: os.Stderr,
	}
}

func printUsage(w io.Writer) {
	fmt.Fprint(w, `gce-gpu: unified CLI for GCE GPU lab (vllm-lab) and Storyteller Whisper (whisper-gpu)

Usage:
  gce-gpu vllm <subcommand> [args...]     Run the vllm-lab CLI
  gce-gpu whisper <subcommand> [args...]  Run the whisper-gpu CLI
  gce-gpu idle-watch [flags...]           Run the vllm-idle-watch oneshot watchdog
  gce-gpu whisper-serve [flags...]        Run the OpenAI-compatible whisper.cpp HTTP adapter
  gce-gpu help                            Show this help

When invoked via symlink named 'vllm-lab', 'whisper-gpu', 'vllm-idle-watch',
or 'whisper-serve', dispatches directly.
`)
}

func dispatch(ctx context.Context, argv []string, d deps) int {
	var base string
	var rest []string
	if len(argv) > 0 {
		base = filepath.Base(argv[0])
		rest = argv[1:]
	}
	switch base {
	case "vllm-lab":
		return d.runVLLM(ctx, rest)
	case "whisper-gpu":
		return d.runWhisper(ctx, rest)
	case "vllm-idle-watch":
		return d.runIdleWatch(ctx, rest)
	case "whisper-serve":
		return d.runWhisperServe(ctx, rest)
	}
	if len(rest) == 0 {
		printUsage(d.stdout)
		return 0
	}
	switch rest[0] {
	case "vllm":
		return d.runVLLM(ctx, rest[1:])
	case "whisper":
		return d.runWhisper(ctx, rest[1:])
	case "idle-watch":
		return d.runIdleWatch(ctx, rest[1:])
	case "whisper-serve":
		return d.runWhisperServe(ctx, rest[1:])
	case "help", "-h", "--help":
		printUsage(d.stdout)
		return 0
	default:
		fmt.Fprintf(d.stderr, "ERROR: unknown target '%s' (expected 'vllm', 'whisper', 'idle-watch', or 'whisper-serve')\n", rest[0])
		printUsage(d.stderr)
		return 1
	}
}

func main() {
	os.Exit(dispatch(context.Background(), os.Args, defaultDeps()))
}
