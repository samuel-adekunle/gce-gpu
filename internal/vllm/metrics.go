package vllm

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

var (
	promLineRe  = regexp.MustCompile(`^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{([^}]*)\})?\s+(\S+)`)
	promLabelRe = regexp.MustCompile(`(\w+)="([^"]*)"`)
)

type promSample struct {
	labels map[string]string
	value  float64
}

func parsePrometheus(body string) map[string][]promSample {
	series := make(map[string][]promSample)
	for _, raw := range strings.Split(body, "\n") {
		if raw == "" || strings.HasPrefix(raw, "#") {
			continue
		}
		m := promLineRe.FindStringSubmatch(raw)
		if m == nil {
			continue
		}
		val, err := strconv.ParseFloat(m[4], 64)
		if err != nil {
			continue
		}
		labels := make(map[string]string)
		if m[3] != "" {
			for _, lm := range promLabelRe.FindAllStringSubmatch(m[3], -1) {
				labels[lm[1]] = lm[2]
			}
		}
		series[m[1]] = append(series[m[1]], promSample{labels: labels, value: val})
	}
	return series
}

func seriesTotal(series map[string][]promSample, name string) float64 {
	var sum float64
	for _, s := range series[name] {
		sum += s.value
	}
	return sum
}

func histogramQuantiles(series map[string][]promSample, name string, qs []float64) ([]float64, int, bool) {
	buckets := make(map[float64]float64)
	for _, s := range series[name+"_bucket"] {
		le, ok := s.labels["le"]
		if !ok {
			continue
		}
		var bound float64
		if le == "+Inf" {
			bound = math.Inf(1)
		} else {
			v, err := strconv.ParseFloat(le, 64)
			if err != nil {
				continue
			}
			bound = v
		}
		buckets[bound] += s.value
	}
	if len(buckets) == 0 {
		return nil, 0, false
	}
	type pair struct {
		bound float64
		count float64
	}
	ordered := make([]pair, 0, len(buckets))
	for b, c := range buckets {
		ordered = append(ordered, pair{bound: b, count: c})
	}
	sort.Slice(ordered, func(i, j int) bool {
		return ordered[i].bound < ordered[j].bound
	})
	count := ordered[len(ordered)-1].count
	if count <= 0 {
		return nil, 0, false
	}
	out := make([]float64, 0, len(qs))
	for _, q := range qs {
		rank := q * count
		prevB, prevC := 0.0, 0.0
		var val float64
		for _, p := range ordered {
			if p.count >= rank {
				if math.IsInf(p.bound, 1) {
					val = prevB
				} else {
					frac := 0.0
					if p.count != prevC {
						frac = (rank - prevC) / (p.count - prevC)
					}
					val = prevB + (p.bound-prevB)*frac
				}
				break
			}
			prevB, prevC = p.bound, p.count
		}
		out = append(out, val)
	}
	return out, int(count), true
}

// FormatMetrics formats a summary of vLLM Prometheus metrics matching vllm-lab's output.
func FormatMetrics(body string) string {
	series := parsePrometheus(body)
	var b strings.Builder

	fmt.Fprintf(&b, "running %.0f   waiting %.0f   KV cache used %.1f%%   preemptions %.0f\n",
		seriesTotal(series, "vllm:num_requests_running"),
		seriesTotal(series, "vllm:num_requests_waiting"),
		seriesTotal(series, "vllm:kv_cache_usage_perc")*100,
		seriesTotal(series, "vllm:num_preemptions_total"),
	)
	fmt.Fprintf(&b, "requests ok %.0f   prompt tokens %.0f   generated tokens %.0f\n",
		seriesTotal(series, "vllm:request_success_total"),
		seriesTotal(series, "vllm:prompt_tokens_total"),
		seriesTotal(series, "vllm:generation_tokens_total"),
	)
	q := seriesTotal(series, "vllm:prefix_cache_queries_total")
	h := seriesTotal(series, "vllm:prefix_cache_hits_total")
	if q > 0 {
		fmt.Fprintf(&b, "prefix cache hit rate %.1f%% (%.0f/%.0f tokens)\n", h/q*100, h, q)
	} else {
		b.WriteString("prefix cache: no queries yet\n")
	}
	drafts := seriesTotal(series, "vllm:spec_decode_num_draft_tokens_total")
	acc := seriesTotal(series, "vllm:spec_decode_num_accepted_tokens_total")
	if drafts > 0 {
		fmt.Fprintf(&b, "spec decode acceptance %.1f%% (%.0f/%.0f draft tokens)\n", acc/drafts*100, acc, drafts)
	}
	quantiles := []float64{0.5, 0.9, 0.99}
	for _, spec := range []struct {
		label string
		name  string
	}{
		{"TTFT", "vllm:time_to_first_token_seconds"},
		{"ITL ", "vllm:inter_token_latency_seconds"},
		{"E2E ", "vllm:e2e_request_latency_seconds"},
	} {
		if vals, n, ok := histogramQuantiles(series, spec.name, quantiles); ok {
			fmt.Fprintf(&b, "%s p50 %.0f ms  p90 %.0f ms  p99 %.0f ms  (n=%d, bucket-interpolated)\n",
				spec.label, vals[0]*1000, vals[1]*1000, vals[2]*1000, n)
		}
	}
	return b.String()
}
