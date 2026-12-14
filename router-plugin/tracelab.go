// Package routerplugin implements an llm-d-router latency predictor plugin
// calibrated from TraceLab v0.0.2 agent session traces, along with an HTTP
// proxy handler that attaches cross-plane advisory headers.
package routerplugin

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// DefaultDatasetPath is the default location of the TraceLab replay JSONL corpus.
// Override with DATASET_PATH or TRACELAB_PATH.
var DefaultDatasetPath = defaultDatasetPath()

func defaultDatasetPath() string {
	if p := strings.TrimSpace(os.Getenv("DATASET_PATH")); p != "" {
		return p
	}
	if p := strings.TrimSpace(os.Getenv("TRACELAB_PATH")); p != "" {
		return p
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		return filepath.Join(home, "projects", "benchmarks", "run-20261208-kv-demotion-poc", "data", "replay_sessions.jsonl")
	}
	return "data/replay_sessions.jsonl"
}

const (
	// Modeled H200 Qwen3-32B analytical LLM latency constants (aligned with
	// bench/run_tracelab_ablation.py):
	// baseTTFT = 120ms, prefill = 1000/12000 ms/tok (12,000 tok/s),
	// prefix hit = 0.002ms/tok, autoregressive decode = 20ms/tok (50 tok/s).
	analyticalBaseTTFTMs       = 120.0
	analyticalPrefillMsPerTok  = 1000.0 / 12000.0
	analyticalPrefixMsPerTok   = 0.002
	analyticalDecodeMsPerToken = 20.0

	scannerInitialBufBytes = 64 * 1024
	scannerMaxLineBytes    = 16 * 1024 * 1024
)

// Sentinel errors returned at package boundaries.
var (
	ErrEmptyPath       = errors.New("routerplugin: dataset path must not be empty")
	ErrEmptySessions   = errors.New("routerplugin: at least one training session is required")
	ErrInvalidSession  = errors.New("routerplugin: invalid TraceLab session record")
	ErrInvalidSplit    = errors.New("routerplugin: trainRatio must be in (0, 1)")
	ErrInvalidConfig   = errors.New("routerplugin: invalid configuration")
	ErrInvalidPayload  = errors.New("routerplugin: invalid request payload")
	ErrNilPredictor    = errors.New("routerplugin: predictor must not be nil")
	ErrUpstreamMissing = errors.New("routerplugin: upstream URL is not configured")
)

// ToolCall represents a single tool invocation inside a TraceLab round.
type ToolCall struct {
	ToolName          string `json:"tool_name"`
	ToolWallLatencyMs int64  `json:"tool_wall_latency_ms"`
}

// Round represents one LLM turn and its resulting tool invocations in TraceLab.
type Round struct {
	RoundPK             int64      `json:"round_pk"`
	RoundIndex          int        `json:"round_index"`
	InputTokensTotal    int        `json:"input_tokens_total"`
	PrefixTokens        int        `json:"prefix_tokens"`
	NewlyAppendTokens   int        `json:"newly_append_tokens"`
	OutputTokens        int        `json:"output_tokens"`
	RoundToolWallSpanMs int64      `json:"round_tool_wall_span_ms"`
	ToolCalls           []ToolCall `json:"tool_calls"`
}

// Session represents a multi-round agent session from TraceLab replay_sessions.jsonl.
type Session struct {
	SessionID           string  `json:"session_id"`
	Provider            string  `json:"provider"`
	Model               string  `json:"model"`
	NumRounds           int     `json:"num_rounds"`
	TotalToolCalls      int     `json:"total_tool_calls"`
	TotalToolWallSpanMs int64   `json:"total_tool_wall_span_ms"`
	TotalOutputTokens   int     `json:"total_output_tokens"`
	MaxInputTokensTotal int     `json:"max_input_tokens_total"`
	Rounds              []Round `json:"rounds"`
}

// LoadSessions reads all TraceLab sessions from a JSONL or gzipped JSONL
// (.jsonl.gz) file at path.
func LoadSessions(path string) ([]Session, error) {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return nil, ErrEmptyPath
	}

	f, err := os.Open(trimmed)
	if err != nil {
		return nil, fmt.Errorf("routerplugin: open %q: %w", trimmed, err)
	}
	defer f.Close()

	br := bufio.NewReader(f)
	hdr, _ := br.Peek(2)
	isGzip := strings.HasSuffix(strings.ToLower(trimmed), ".gz") ||
		(len(hdr) == 2 && hdr[0] == 0x1f && hdr[1] == 0x8b)

	var reader io.Reader = br
	if isGzip {
		gz, err := gzip.NewReader(br)
		if err != nil {
			return nil, fmt.Errorf("routerplugin: gzip open %q: %w", trimmed, err)
		}
		defer gz.Close()
		reader = gz
	}

	var sessions []Session
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 0, scannerInitialBufBytes), scannerMaxLineBytes)

	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var s Session
		if err := json.Unmarshal([]byte(line), &s); err != nil {
			return nil, fmt.Errorf("%w: line %d: %v", ErrInvalidSession, lineNum, err)
		}
		if strings.TrimSpace(s.SessionID) == "" {
			return nil, fmt.Errorf("%w: line %d: missing session_id", ErrInvalidSession, lineNum)
		}
		sessions = append(sessions, s)
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("routerplugin: scan %q: %w", trimmed, err)
	}
	if len(sessions) == 0 {
		return nil, fmt.Errorf("%w: file %q contained 0 sessions", ErrEmptySessions, trimmed)
	}
	return sessions, nil
}

// SplitTrainTest partitions sessions into strictly disjoint train and test slices
// deterministically, stratified by provider so both halves preserve the provider mix.
func SplitTrainTest(sessions []Session, trainRatio float64) (train []Session, test []Session, err error) {
	if len(sessions) < 2 {
		return nil, nil, fmt.Errorf("%w: need at least 2 sessions to split, got %d", ErrEmptySessions, len(sessions))
	}
	if trainRatio <= 0 || trainRatio >= 1 {
		return nil, nil, fmt.Errorf("%w: got %v", ErrInvalidSplit, trainRatio)
	}

	// Group by provider and sort by SessionID for deterministic, zero-leakage splits.
	byProvider := make(map[string][]Session)
	for _, s := range sessions {
		byProvider[s.Provider] = append(byProvider[s.Provider], s)
	}
	providers := make([]string, 0, len(byProvider))
	for p := range byProvider {
		providers = append(providers, p)
	}
	sort.Strings(providers)

	for _, p := range providers {
		group := byProvider[p]
		sort.Slice(group, func(i, j int) bool {
			return group[i].SessionID < group[j].SessionID
		})
		cut := int(math.Round(float64(len(group)) * trainRatio))
		if cut < 1 && len(group) > 1 {
			cut = 1
		}
		if cut >= len(group) && len(group) > 1 {
			cut = len(group) - 1
		}
		train = append(train, group[:cut]...)
		test = append(test, group[cut:]...)
	}
	return train, test, nil
}

// AnalyticalLLMLatencyMs computes the baseline physical prefill + decode latency
// in milliseconds from token counts.
func AnalyticalLLMLatencyMs(inputTokens, prefixTokens, appendTokens, outputTokens int) float64 {
	if inputTokens < 0 {
		inputTokens = 0
	}
	if prefixTokens < 0 {
		prefixTokens = 0
	}
	if appendTokens < 0 {
		appendTokens = 0
	}
	if outputTokens < 0 {
		outputTokens = 0
	}
	if prefixTokens == 0 && inputTokens > appendTokens {
		prefixTokens = inputTokens - appendTokens
	}
	ms := analyticalBaseTTFTMs +
		float64(appendTokens)*analyticalPrefillMsPerTok +
		float64(prefixTokens)*analyticalPrefixMsPerTok +
		float64(outputTokens)*analyticalDecodeMsPerToken
	return round2(ms)
}

// EstimateRoundLLMLatencyMs computes the calibrated LLM turn duration for a
// TraceLab round.
func EstimateRoundLLMLatencyMs(r Round) float64 {
	outTok := r.OutputTokens
	if len(r.ToolCalls) > 0 && outTok == 0 {
		outTok = 1
	}
	return AnalyticalLLMLatencyMs(r.InputTokensTotal, r.PrefixTokens, r.NewlyAppendTokens, outTok)
}

// IsStatefulTool reports whether toolName executes against local actor state
// (filesystem, shell, workspace) rather than stateless control/network APIs.
func IsStatefulTool(toolName string) bool {
	switch normalizeToolName(toolName) {
	case "bash",
		"edit",
		"write",
		"read",
		"multiedit",
		"notebookedit",
		"shell",
		"shell_command",
		"apply_patch",
		"grep",
		"glob",
		"exec_command",
		"write_stdin",
		"exec",
		"run",
		"view_image":
		return true
	default:
		return false
	}
}

func normalizeToolName(name string) string {
	return strings.ToLower(strings.TrimSpace(name))
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}

func percentileSorted(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[len(sorted)-1]
	}
	idx := p * float64(len(sorted)-1)
	lo := int(math.Floor(idx))
	hi := int(math.Ceil(idx))
	if lo == hi {
		return sorted[lo]
	}
	weight := idx - float64(lo)
	return sorted[lo]*(1-weight) + sorted[hi]*weight
}
