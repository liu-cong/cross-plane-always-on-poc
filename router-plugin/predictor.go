package routerplugin

import (
	"fmt"
	"math"
	"sort"
)

const (
	defaultLLMQueueStepMs   = 350.0
	minBucketSamples3D      = 3
	minBucketSamples2D      = 3
	defaultMultiToolFactor  = 1.14
	defaultUnseenToolWaitMs = 250.0
)

// LLMPrediction holds the empirical latency prediction and provenance for an
// LLM inference request.
type LLMPrediction struct {
	EstimatedMs float64 `json:"estimated_ms"`
	P50Ms       float64 `json:"p50_ms"`
	P75Ms       float64 `json:"p75_ms"`
	P90Ms       float64 `json:"p90_ms"`
	BucketKey   string  `json:"bucket_key"`
	SampleCount int     `json:"sample_count"`
}

// ToolPrediction holds the empirical tool-wait latency prediction for one or
// more tool calls emitted in an LLM response.
type ToolPrediction struct {
	EstimatedMs  float64 `json:"estimated_ms"`
	P50Ms        float64 `json:"p50_ms"`
	P75Ms        float64 `json:"p75_ms"`
	P90Ms        float64 `json:"p90_ms"`
	DominantTool string  `json:"dominant_tool"`
	SampleCount  int     `json:"sample_count"`
}

// QuantileStats captures empirical quantiles for a single bucket or tool name.
type QuantileStats struct {
	Count int     `json:"count"`
	P50Ms float64 `json:"p50_ms"`
	P75Ms float64 `json:"p75_ms"`
	P90Ms float64 `json:"p90_ms"`
}

// ToolQuantileStats exports per-tool empirical latency stats for inspection.
type ToolQuantileStats struct {
	ToolName string  `json:"tool_name"`
	Count    int     `json:"count"`
	P50Ms    float64 `json:"p50_ms"`
	P75Ms    float64 `json:"p75_ms"`
	P90Ms    float64 `json:"p90_ms"`
	Stateful bool    `json:"stateful"`
}

// PredictorStats summarizes the fitted TraceLab tables.
type PredictorStats struct {
	FittedSessions      int                          `json:"fitted_sessions"`
	FittedRounds        int                          `json:"fitted_rounds"`
	FittedToolCalls     int                          `json:"fitted_tool_calls"`
	LLMBucketCount3D    int                          `json:"llm_bucket_count_3d"`
	LLMBucketCount2D    int                          `json:"llm_bucket_count_2d"`
	LLMBucketCount1D    int                          `json:"llm_bucket_count_1d"`
	ToolTableSize       int                          `json:"tool_table_size"`
	MultiToolSpanFactor float64                      `json:"multi_tool_span_factor"`
	GlobalLLMP50Ms      float64                      `json:"global_llm_p50_ms"`
	GlobalLLMP90Ms      float64                      `json:"global_llm_p90_ms"`
	GlobalToolP50Ms     float64                      `json:"global_tool_p50_ms"`
	GlobalToolP75Ms     float64                      `json:"global_tool_p75_ms"`
	GlobalToolP90Ms     float64                      `json:"global_tool_p90_ms"`
	Tools               map[string]ToolQuantileStats `json:"tools"`
}

// RegressionMetrics summarizes absolute error statistics on a holdout set.
type RegressionMetrics struct {
	SampleCount int     `json:"sample_count"`
	MAE         float64 `json:"mae_ms"`
	MedianAE    float64 `json:"median_ae_ms"`
	P90AE       float64 `json:"p90_ae_ms"`
}

// BinaryMetrics summarizes classification accuracy for a threshold decision.
type BinaryMetrics struct {
	ThresholdMs float64 `json:"threshold_ms"`
	TP          int     `json:"tp"`
	FP          int     `json:"fp"`
	TN          int     `json:"tn"`
	FN          int     `json:"fn"`
	Precision   float64 `json:"precision"`
	Recall      float64 `json:"recall"`
	F1          float64 `json:"f1"`
	Accuracy    float64 `json:"accuracy"`
}

// HoldoutReport contains out-of-sample evaluation metrics for both predictors.
type HoldoutReport struct {
	TrainSessions  int               `json:"train_sessions"`
	TestSessions   int               `json:"test_sessions"`
	LLMRegression  RegressionMetrics `json:"llm_regression"`
	LLMDecision    BinaryMetrics     `json:"llm_suspend_decision"`
	ToolRegression RegressionMetrics `json:"tool_regression"`
	ToolDecision   BinaryMetrics     `json:"tool_kv_offload_decision"`
}

type bucketKey3D struct {
	inputBucket  int
	appendBucket int
	outputBucket int
}

type bucketKey2D struct {
	appendBucket int
	outputBucket int
}

// TraceLabPredictor is an immutable empirical latency predictor fitted strictly
// from TraceLab replay sessions. All prediction methods are lock-free and safe
// for concurrent HTTP handlers.
type TraceLabPredictor struct {
	fittedSessions int
	fittedRounds   int
	fittedTools    int

	llm3D     map[bucketKey3D]QuantileStats
	llm2D     map[bucketKey2D]QuantileStats
	llm1D     map[int]QuantileStats
	llmGlobal QuantileStats

	toolStats           map[string]ToolQuantileStats
	toolGlobal          QuantileStats
	multiToolSpanFactor float64
}

// LoadTraceLabPredictor loads sessions from jsonlPath and fits a TraceLabPredictor.
func LoadTraceLabPredictor(jsonlPath string) (*TraceLabPredictor, error) {
	sessions, err := LoadSessions(jsonlPath)
	if err != nil {
		return nil, err
	}
	return FitTraceLabPredictor(sessions)
}

// FitTraceLabPredictor fits the 3D/2D/1D LLM empirical quantile tables and
// per-tool quantile tables strictly from the provided training sessions.
func FitTraceLabPredictor(sessions []Session) (*TraceLabPredictor, error) {
	if len(sessions) == 0 {
		return nil, ErrEmptySessions
	}

	llm3DSamples := make(map[bucketKey3D][]float64)
	llm2DSamples := make(map[bucketKey2D][]float64)
	llm1DSamples := make(map[int][]float64)
	var llmAll []float64

	toolSamples := make(map[string][]float64)
	var toolAll []float64
	var multiToolRatios []float64

	fittedRounds := 0
	fittedTools := 0

	for _, sess := range sessions {
		for _, r := range sess.Rounds {
			llmMs := EstimateRoundLLMLatencyMs(r)
			if llmMs < 0 {
				llmMs = 0
			}
			inB := bucketInputTokens(r.InputTokensTotal)
			appB := bucketAppendTokens(r.NewlyAppendTokens)
			outB := bucketOutputTokens(r.OutputTokens)

			k3 := bucketKey3D{inputBucket: inB, appendBucket: appB, outputBucket: outB}
			k2 := bucketKey2D{appendBucket: appB, outputBucket: outB}

			llm3DSamples[k3] = append(llm3DSamples[k3], llmMs)
			llm2DSamples[k2] = append(llm2DSamples[k2], llmMs)
			llm1DSamples[outB] = append(llm1DSamples[outB], llmMs)
			llmAll = append(llmAll, llmMs)
			fittedRounds++

			if len(r.ToolCalls) > 0 {
				var maxSingle int64
				for _, tc := range r.ToolCalls {
					norm := normalizeToolName(tc.ToolName)
					if norm == "" {
						continue
					}
					lat := float64(tc.ToolWallLatencyMs)
					if lat < 0 {
						lat = 0
					}
					if tc.ToolWallLatencyMs > maxSingle {
						maxSingle = tc.ToolWallLatencyMs
					}
					toolSamples[norm] = append(toolSamples[norm], lat)
					toolAll = append(toolAll, lat)
					fittedTools++
				}
				if len(r.ToolCalls) > 1 && maxSingle > 0 && r.RoundToolWallSpanMs > 0 {
					ratio := float64(r.RoundToolWallSpanMs) / float64(maxSingle)
					if ratio >= 1.0 && ratio <= float64(len(r.ToolCalls)) {
						multiToolRatios = append(multiToolRatios, ratio)
					}
				}
			}
		}
	}

	if fittedRounds == 0 {
		return nil, fmt.Errorf("%w: provided sessions contained 0 rounds", ErrEmptySessions)
	}

	p := &TraceLabPredictor{
		fittedSessions:      len(sessions),
		fittedRounds:        fittedRounds,
		fittedTools:         fittedTools,
		llm3D:               make(map[bucketKey3D]QuantileStats, len(llm3DSamples)),
		llm2D:               make(map[bucketKey2D]QuantileStats, len(llm2DSamples)),
		llm1D:               make(map[int]QuantileStats, len(llm1DSamples)),
		toolStats:           make(map[string]ToolQuantileStats, len(toolSamples)),
		multiToolSpanFactor: defaultMultiToolFactor,
	}

	for k, vals := range llm3DSamples {
		p.llm3D[k] = computeQuantiles(vals)
	}
	for k, vals := range llm2DSamples {
		p.llm2D[k] = computeQuantiles(vals)
	}
	for k, vals := range llm1DSamples {
		p.llm1D[k] = computeQuantiles(vals)
	}
	p.llmGlobal = computeQuantiles(llmAll)

	for name, vals := range toolSamples {
		q := computeQuantiles(vals)
		p.toolStats[name] = ToolQuantileStats{
			ToolName: name,
			Count:    q.Count,
			P50Ms:    q.P50Ms,
			P75Ms:    q.P75Ms,
			P90Ms:    q.P90Ms,
			Stateful: IsStatefulTool(name),
		}
	}
	if len(toolAll) > 0 {
		p.toolGlobal = computeQuantiles(toolAll)
	}
	if len(multiToolRatios) > 0 {
		sort.Float64s(multiToolRatios)
		p.multiToolSpanFactor = round2(percentileSorted(multiToolRatios, 0.50))
		if p.multiToolSpanFactor < 1.0 {
			p.multiToolSpanFactor = 1.0
		}
	}

	return p, nil
}

// PredictLLMLatency predicts LLM turn latency using 3D empirical quantile lookup
// over (input_bucket, append_bucket, output_bucket) with backoff to 2D, 1D, and
// global median, falling back to the analytical model only when unseen.
func (p *TraceLabPredictor) PredictLLMLatency(inputTokens, prefixTokens, appendTokens, estOutputTokens, queueDepth int) LLMPrediction {
	if inputTokens < 0 {
		inputTokens = 0
	}
	if prefixTokens < 0 {
		prefixTokens = 0
	}
	if appendTokens < 0 {
		appendTokens = 0
	}
	if estOutputTokens < 0 {
		estOutputTokens = 0
	}
	if queueDepth < 0 {
		queueDepth = 0
	}

	queueWaitMs := float64(queueDepth) * defaultLLMQueueStepMs
	inB := bucketInputTokens(inputTokens)
	appB := bucketAppendTokens(appendTokens)
	outB := bucketOutputTokens(estOutputTokens)

	if p == nil || p.fittedRounds == 0 {
		est := AnalyticalLLMLatencyMs(inputTokens, prefixTokens, appendTokens, estOutputTokens) + queueWaitMs
		return LLMPrediction{
			EstimatedMs: round2(est),
			P50Ms:       round2(est),
			P75Ms:       round2(est),
			P90Ms:       round2(est),
			BucketKey:   "analytical",
			SampleCount: 0,
		}
	}

	var q QuantileStats
	var bucketKey string

	k3 := bucketKey3D{inputBucket: inB, appendBucket: appB, outputBucket: outB}
	k2 := bucketKey2D{appendBucket: appB, outputBucket: outB}

	switch {
	case p.llm3D[k3].Count >= minBucketSamples3D:
		q = p.llm3D[k3]
		bucketKey = fmt.Sprintf("3d:in=%d,app=%d,out=%d", inB, appB, outB)
	case p.llm2D[k2].Count >= minBucketSamples2D:
		q = p.llm2D[k2]
		bucketKey = fmt.Sprintf("2d:app=%d,out=%d", appB, outB)
	case p.llm1D[outB].Count > 0:
		q = p.llm1D[outB]
		bucketKey = fmt.Sprintf("1d:out=%d", outB)
	case p.llmGlobal.Count > 0:
		q = p.llmGlobal
		bucketKey = "global"
	default:
		est := AnalyticalLLMLatencyMs(inputTokens, prefixTokens, appendTokens, estOutputTokens) + queueWaitMs
		return LLMPrediction{
			EstimatedMs: round2(est),
			P50Ms:       round2(est),
			P75Ms:       round2(est),
			P90Ms:       round2(est),
			BucketKey:   "analytical",
			SampleCount: 0,
		}
	}

	return LLMPrediction{
		EstimatedMs: round2(q.P50Ms + queueWaitMs),
		P50Ms:       round2(q.P50Ms + queueWaitMs),
		P75Ms:       round2(q.P75Ms + queueWaitMs),
		P90Ms:       round2(q.P90Ms + queueWaitMs),
		BucketKey:   bucketKey,
		SampleCount: q.Count,
	}
}

// PredictToolLatency predicts total tool wall-span latency for the requested
// tool calls. Single-tool rounds return the tool's empirical P75 estimate (with
// P50/P75/P90 quantiles); multi-tool rounds combine per-tool quantiles using
// the fitted TraceLab multi-tool concurrency factor clamped within [max, sum].
func (p *TraceLabPredictor) PredictToolLatency(toolNames []string) ToolPrediction {
	if len(toolNames) == 0 {
		return ToolPrediction{}
	}

	var (
		maxEst, sumEst float64
		maxP50, sumP50 float64
		maxP75, sumP75 float64
		maxP90, sumP90 float64
		dominantTool   string
		dominantCount  int
		validTools     int
	)

	for _, rawName := range toolNames {
		norm := normalizeToolName(rawName)
		if norm == "" {
			continue
		}
		validTools++

		var p50, p75, p90 float64
		var count int
		if p != nil {
			if st, ok := p.toolStats[norm]; ok {
				p50, p75, p90, count = st.P50Ms, st.P75Ms, st.P90Ms, st.Count
			} else if p.toolGlobal.Count > 0 {
				p50, p75, p90, count = p.toolGlobal.P50Ms, p.toolGlobal.P75Ms, p.toolGlobal.P90Ms, p.toolGlobal.Count
			} else {
				p50, p75, p90 = defaultUnseenToolWaitMs, defaultUnseenToolWaitMs, defaultUnseenToolWaitMs
			}
		} else {
			p50, p75, p90 = defaultUnseenToolWaitMs, defaultUnseenToolWaitMs, defaultUnseenToolWaitMs
		}

		est := p75
		if est <= 0 {
			est = p50
		}

		sumEst += est
		sumP50 += p50
		sumP75 += p75
		sumP90 += p90

		if est >= maxEst {
			maxEst = est
			dominantTool = norm
			dominantCount = count
		}
		if p50 > maxP50 {
			maxP50 = p50
		}
		if p75 > maxP75 {
			maxP75 = p75
		}
		if p90 > maxP90 {
			maxP90 = p90
		}
	}

	if validTools == 0 {
		return ToolPrediction{}
	}
	if validTools == 1 {
		return ToolPrediction{
			EstimatedMs:  round2(maxEst),
			P50Ms:        round2(maxP50),
			P75Ms:        round2(maxP75),
			P90Ms:        round2(maxP90),
			DominantTool: dominantTool,
			SampleCount:  dominantCount,
		}
	}

	factor := defaultMultiToolFactor
	if p != nil && p.multiToolSpanFactor >= 1.0 {
		factor = p.multiToolSpanFactor
	}

	combine := func(mx, sm float64) float64 {
		scaled := mx * factor
		if scaled > sm {
			return sm
		}
		return scaled
	}

	return ToolPrediction{
		EstimatedMs:  round2(combine(maxEst, sumEst)),
		P50Ms:        round2(combine(maxP50, sumP50)),
		P75Ms:        round2(combine(maxP75, sumP75)),
		P90Ms:        round2(combine(maxP90, sumP90)),
		DominantTool: dominantTool,
		SampleCount:  dominantCount,
	}
}

// EvaluateHoldout evaluates the fitted predictor on held-out testSessions,
// returning MAE/MedianAE/P90AE and binary decision precision/recall/F1 for both
// actor suspension (T_llm > suspendThresholdMs) and KV offload
// (T_tool > kvOffloadThresholdMs).
func (p *TraceLabPredictor) EvaluateHoldout(testSessions []Session, suspendThresholdMs, kvOffloadThresholdMs float64) HoldoutReport {
	report := HoldoutReport{
		TrainSessions: p.fittedSessions,
		TestSessions:  len(testSessions),
		LLMDecision:   BinaryMetrics{ThresholdMs: suspendThresholdMs},
		ToolDecision:  BinaryMetrics{ThresholdMs: kvOffloadThresholdMs},
	}

	var llmAbsErrs []float64
	var toolAbsErrs []float64

	for _, sess := range testSessions {
		for _, r := range sess.Rounds {
			actualLLM := EstimateRoundLLMLatencyMs(r)
			predLLM := p.PredictLLMLatency(r.InputTokensTotal, r.PrefixTokens, r.NewlyAppendTokens, r.OutputTokens, 0)
			llmAbsErrs = append(llmAbsErrs, math.Abs(predLLM.EstimatedMs-actualLLM))
			updateConfusion(&report.LLMDecision, predLLM.EstimatedMs > suspendThresholdMs, actualLLM > suspendThresholdMs)

			if len(r.ToolCalls) > 0 {
				names := make([]string, 0, len(r.ToolCalls))
				for _, tc := range r.ToolCalls {
					names = append(names, tc.ToolName)
				}
				actualTool := float64(r.RoundToolWallSpanMs)
				if actualTool < 0 {
					actualTool = 0
				}
				predTool := p.PredictToolLatency(names)
				toolAbsErrs = append(toolAbsErrs, math.Abs(predTool.EstimatedMs-actualTool))
				updateConfusion(&report.ToolDecision, predTool.EstimatedMs > kvOffloadThresholdMs, actualTool > kvOffloadThresholdMs)
			}
		}
	}

	report.LLMRegression = summarizeErrors(llmAbsErrs)
	report.ToolRegression = summarizeErrors(toolAbsErrs)
	finalizeConfusion(&report.LLMDecision)
	finalizeConfusion(&report.ToolDecision)
	return report
}

// Stats returns a snapshot of the fitted predictor tables and counts.
func (p *TraceLabPredictor) Stats() PredictorStats {
	if p == nil {
		return PredictorStats{}
	}
	toolsCopy := make(map[string]ToolQuantileStats, len(p.toolStats))
	for k, v := range p.toolStats {
		toolsCopy[k] = v
	}
	return PredictorStats{
		FittedSessions:      p.fittedSessions,
		FittedRounds:        p.fittedRounds,
		FittedToolCalls:     p.fittedTools,
		LLMBucketCount3D:    len(p.llm3D),
		LLMBucketCount2D:    len(p.llm2D),
		LLMBucketCount1D:    len(p.llm1D),
		ToolTableSize:       len(p.toolStats),
		MultiToolSpanFactor: p.multiToolSpanFactor,
		GlobalLLMP50Ms:      p.llmGlobal.P50Ms,
		GlobalLLMP90Ms:      p.llmGlobal.P90Ms,
		GlobalToolP50Ms:     p.toolGlobal.P50Ms,
		GlobalToolP75Ms:     p.toolGlobal.P75Ms,
		GlobalToolP90Ms:     p.toolGlobal.P90Ms,
		Tools:               toolsCopy,
	}
}

func computeQuantiles(vals []float64) QuantileStats {
	if len(vals) == 0 {
		return QuantileStats{}
	}
	sorted := make([]float64, len(vals))
	copy(sorted, vals)
	sort.Float64s(sorted)
	return QuantileStats{
		Count: len(sorted),
		P50Ms: round2(percentileSorted(sorted, 0.50)),
		P75Ms: round2(percentileSorted(sorted, 0.75)),
		P90Ms: round2(percentileSorted(sorted, 0.90)),
	}
}

func summarizeErrors(errs []float64) RegressionMetrics {
	if len(errs) == 0 {
		return RegressionMetrics{}
	}
	sorted := make([]float64, len(errs))
	copy(sorted, errs)
	sort.Float64s(sorted)
	var sum float64
	for _, e := range sorted {
		sum += e
	}
	return RegressionMetrics{
		SampleCount: len(sorted),
		MAE:         round2(sum / float64(len(sorted))),
		MedianAE:    round2(percentileSorted(sorted, 0.50)),
		P90AE:       round2(percentileSorted(sorted, 0.90)),
	}
}

func updateConfusion(m *BinaryMetrics, predPos, actualPos bool) {
	switch {
	case predPos && actualPos:
		m.TP++
	case predPos && !actualPos:
		m.FP++
	case !predPos && !actualPos:
		m.TN++
	default:
		m.FN++
	}
}

func finalizeConfusion(m *BinaryMetrics) {
	total := m.TP + m.FP + m.TN + m.FN
	if total == 0 {
		return
	}
	if m.TP+m.FP > 0 {
		m.Precision = round2(float64(m.TP) / float64(m.TP+m.FP))
	}
	if m.TP+m.FN > 0 {
		m.Recall = round2(float64(m.TP) / float64(m.TP+m.FN))
	}
	if m.Precision+m.Recall > 0 {
		m.F1 = round2(2 * m.Precision * m.Recall / (m.Precision + m.Recall))
	}
	m.Accuracy = round2(float64(m.TP+m.TN) / float64(total))
}

func bucketInputTokens(tok int) int {
	switch {
	case tok < 16000:
		return 0
	case tok < 32000:
		return 1
	case tok < 64000:
		return 2
	case tok < 128000:
		return 3
	default:
		return 4
	}
}

func bucketAppendTokens(tok int) int {
	switch {
	case tok < 1000:
		return 0
	case tok < 4000:
		return 1
	case tok < 12000:
		return 2
	default:
		return 3
	}
}

func bucketOutputTokens(tok int) int {
	switch {
	case tok < 50:
		return 0
	case tok < 150:
		return 1
	case tok < 300:
		return 2
	case tok < 600:
		return 3
	case tok < 1200:
		return 4
	default:
		return 5
	}
}
