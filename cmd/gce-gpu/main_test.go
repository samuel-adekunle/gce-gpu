package main

import (
	"bytes"
	"context"
	"reflect"
	"testing"
)

func TestDispatchArgv0AndSubcommands(t *testing.T) {
	cases := []struct {
		name        string
		argv        []string
		wantTarget  string
		wantArgs    []string
		wantCode    int
	}{
		{
			name:       "symlink vllm-lab",
			argv:       []string{"/usr/local/bin/vllm-lab", "status"},
			wantTarget: "vllm",
			wantArgs:   []string{"status"},
			wantCode:   0,
		},
		{
			name:       "symlink whisper-gpu",
			argv:       []string{"whisper-gpu", "up", "--spot"},
			wantTarget: "whisper",
			wantArgs:   []string{"up", "--spot"},
			wantCode:   0,
		},
		{
			name:       "explicit vllm",
			argv:       []string{"gce-gpu", "vllm", "quotas"},
			wantTarget: "vllm",
			wantArgs:   []string{"quotas"},
			wantCode:   0,
		},
		{
			name:       "explicit whisper",
			argv:       []string{"gce-gpu", "whisper", "down"},
			wantTarget: "whisper",
			wantArgs:   []string{"down"},
			wantCode:   0,
		},
		{
			name:       "argv0 vllm-idle-watch",
			argv:       []string{"/usr/local/bin/vllm-idle-watch"},
			wantTarget: "idle-watch",
			wantArgs:   []string{},
			wantCode:   0,
		},
		{
			name:       "explicit idle-watch",
			argv:       []string{"gce-gpu", "idle-watch", "--help"},
			wantTarget: "idle-watch",
			wantArgs:   []string{"--help"},
			wantCode:   0,
		},
		{
			name:       "argv0 whisper-serve",
			argv:       []string{"/tmp/whisper-app/whisper-serve", "--port", "8080"},
			wantTarget: "whisper-serve",
			wantArgs:   []string{"--port", "8080"},
			wantCode:   0,
		},
		{
			name:       "explicit whisper-serve",
			argv:       []string{"gce-gpu", "whisper-serve", "--upstream", "http://127.0.0.1:8081"},
			wantTarget: "whisper-serve",
			wantArgs:   []string{"--upstream", "http://127.0.0.1:8081"},
			wantCode:   0,
		},
		{
			name:     "no args prints help",
			argv:     []string{"gce-gpu"},
			wantCode: 0,
		},
		{
			name:     "help flag",
			argv:     []string{"gce-gpu", "--help"},
			wantCode: 0,
		},
		{
			name:     "unknown target",
			argv:     []string{"gce-gpu", "bogus"},
			wantCode: 1,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var gotTarget string
			var gotArgs []string
			var out, errBuf bytes.Buffer
			code := dispatch(context.Background(), tc.argv, deps{
				runVLLM: func(_ context.Context, args []string) int {
					gotTarget = "vllm"
					gotArgs = args
					return 0
				},
				runWhisper: func(_ context.Context, args []string) int {
					gotTarget = "whisper"
					gotArgs = args
					return 0
				},
				runIdleWatch: func(_ context.Context, args []string) int {
					gotTarget = "idle-watch"
					gotArgs = args
					return 0
				},
				runWhisperServe: func(_ context.Context, args []string) int {
					gotTarget = "whisper-serve"
					gotArgs = args
					return 0
				},
				stdout: &out,
				stderr: &errBuf,
			})
			if code != tc.wantCode {
				t.Fatalf("code = %d, want %d (stderr=%q)", code, tc.wantCode, errBuf.String())
			}
			if gotTarget != tc.wantTarget {
				t.Fatalf("target = %q, want %q", gotTarget, tc.wantTarget)
			}
			if !reflect.DeepEqual(gotArgs, tc.wantArgs) {
				t.Fatalf("args = %v, want %v", gotArgs, tc.wantArgs)
			}
		})
	}
}
