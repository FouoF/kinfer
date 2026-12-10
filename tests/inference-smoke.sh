#!/usr/bin/env bash
set -euo pipefail

base_url=${1:?Usage: inference-smoke.sh BASE_URL [AUTH_HEADER_FILE]}
auth_file=${2:-}
headers=(-H 'Content-Type: application/json')
if [[ -n "$auth_file" ]]; then
  headers+=(-H "@$auth_file")
fi

request=$(jq -n '{
  model: "Qwen/Qwen2.5-0.5B-Instruct",
  messages: [{role:"user", content:"Reply with a short greeting."}],
  max_tokens: 16, temperature: 0
}')
curl --fail-with-body --silent --show-error --max-time 60 "${headers[@]}" \
  --data-binary "$request" "$base_url/v1/chat/completions" |
  jq -e '{model, finish_reason:.choices[0].finish_reason, usage}
         | select(.usage.prompt_tokens > 0 and .usage.completion_tokens > 0)'

jq '. + {stream:true,stream_options:{include_usage:true}}' <<< "$request" |
  curl --fail-with-body --silent --show-error --max-time 60 "${headers[@]}" \
    --data-binary @- "$base_url/v1/chat/completions" |
  awk '/^data: / {sub(/^data: /,""); sub(/\r$/,""); print}' |
  jq -eRs 'split("\n") | map(select(length > 0)) as $events
    | select($events[-1] == "[DONE]")
    | $events[:-1] | map(fromjson) | map(select(.usage != null)) | last
    | {stream_completed:true,usage}
    | select(.usage.completion_tokens > 0)'
