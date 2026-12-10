package main

import (
	"net/http"
	"strconv"
	"strings"
	"sync"
)

func (s *server) gatewayUsage(w http.ResponseWriter, r *http.Request) error {
	obj, err := s.namedModel(r)
	if err != nil {
		return err
	}
	span, err := window(r)
	if err != nil {
		return err
	}
	source := r.URL.Query().Get("source")
	if source == "" {
		source = "business"
	}
	switch source {
	case "business", "probe", "playground", "benchmark":
	default:
		return problem(400, "INVALID_SOURCE", "choose business, probe, playground or benchmark")
	}
	labels := []string{"route=" + strconv.Quote(modelNamespace+"/"+obj.GetName()+"-kserve-route"), "tf_source=" + strconv.Quote(source)}
	if key := r.URL.Query().Get("keyId"); key != "" {
		if !personalKeyID.MatchString(key) {
			return problem(400, "INVALID_KEY_ID", "invalid personal Key ID")
		}
		labels = append(labels, "tf_key_id="+strconv.Quote(key))
	}
	counterDelta := func(metric, extra string) string {
		selector := metric + "{" + strings.Join(labels, ",") + extra + "}"
		latest := "last_over_time(" + selector + "[" + span + "])"
		earlier := "last_over_time(" + selector + "[" + span + "] offset " + span + ")"
		return "sum(clamp_min(" + latest + " - (" + earlier + " or " + latest + " * 0), 0))"
	}
	requests := counterDelta("agentgateway_requests_total", "")
	queries := []string{requests,
		counterDelta("agentgateway_requests_total", `,tf_status=~"[45].."`) + " or (" + requests + " * 0)",
		counterDelta("agentgateway_gen_ai_client_token_usage_sum", `,gen_ai_token_type="input"`),
		counterDelta("agentgateway_gen_ai_client_token_usage_sum", `,gen_ai_token_type="output"`),
	}
	values := make([]*float64, len(queries))
	failures := make([]error, len(queries))
	var queriesRunning sync.WaitGroup
	for index, query := range queries {
		queriesRunning.Go(func() { values[index], failures[index] = s.promNumber(r.Context(), query) })
	}
	queriesRunning.Wait()
	for _, err := range failures {
		if err != nil {
			return err
		}
	}
	jsonReply(w, 200, map[string]any{"source": source, "window": span, "requests": values[0], "errors": values[1], "inputTokens": values[2], "outputTokens": values[3]})
	return nil
}
