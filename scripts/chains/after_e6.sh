#!/bin/bash
# Resume E4 (chain4) once E6's chain has finished successfully. E4 and E6 must not overlap:
# together they exceed the 14.3 GB memory limit (E4 PROTOCOL, "E4 paused for E6").
cd "$(dirname "$0")/../.."
while pgrep -f "e6_chain.sh" > /dev/null; do sleep 30; done
if tail -1 experiments/e6_qwen_replay/chain.log | grep -q "E6 done"; then
  echo "=== E4 resumed after E6 finished $(date -u +%H:%M:%S)" >> experiments/e4_gpt2_replay/chain.log
  exec ./scripts/chains/e4_chain4.sh
else
  echo "=== E6 chain ended without 'E6 done'; E4 not resumed $(date -u +%H:%M:%S)" >> experiments/e4_gpt2_replay/chain.log
fi
