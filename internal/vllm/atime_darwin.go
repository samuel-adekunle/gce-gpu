//go:build darwin

package vllm

import (
	"os"
	"syscall"
)

func statAtimeSeconds(info os.FileInfo) float64 {
	st, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return float64(info.ModTime().UnixNano()) / 1e9
	}
	return float64(st.Atimespec.Sec) + float64(st.Atimespec.Nsec)/1e9
}
