//go:build !linux && !darwin

package vllm

import "os"

func statAtimeSeconds(info os.FileInfo) float64 {
	return float64(info.ModTime().UnixNano()) / 1e9
}
