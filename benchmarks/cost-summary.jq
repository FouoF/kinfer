if ($node_hourly_usd <= 0 or $physical_gpu_count != 1) then
  error("The PoC price requires exactly one physical GPU on the priced node")
else
  .benchmarks[]
  | .duration as $seconds
  | .metrics.output_token_count.successful.total_sum as $tokens
  | if ($seconds <= 0 or $tokens <= 0) then
      error("The report contains no successful token production")
    else
      {
        seconds: $seconds,
        requests: .metrics.request_totals,
        generated_output_tokens_successful: $tokens,
        successful_output_tokens_per_second: ($tokens / $seconds),
        ttft_p95_ms: .metrics.time_to_first_token_ms.successful.percentiles.p95,
        tpot_p95_ms: .metrics.time_per_output_token_ms.successful.percentiles.p95,
        physical_gpu_hours: ($physical_gpu_count * $seconds / 3600),
        node_list_price_usd_per_hour: $node_hourly_usd,
        estimated_node_compute_cost_usd: ($node_hourly_usd * $seconds / 3600),
        estimated_node_usd_per_million_successful_output_tokens:
          ($node_hourly_usd * $seconds / 3600 / $tokens * 1000000)
      }
    end
end
