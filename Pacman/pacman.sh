#!/usr/bin/env bash
# Interactive train/test or inference for baseline Pacman (ApproximateQAgent).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_ACTIVATE="$REPO_ROOT/.venv/bin/activate"

epoch_s() { date +%s; }

# Extract last "Average Score:" value from pacman stdout log
extract_average_score() {
  sed -n 's/^Average Score: *\([0-9.-]*\).*/\1/p' "$1" | tail -n 1
}

# Extract last full Win Rate line from log
extract_win_rate_line() {
  grep '^Win Rate:' "$1" | tail -n 1
}

if [[ ! -f "$VENV_ACTIVATE" ]]; then
  echo "Error: venv not found at $VENV_ACTIVATE"
  exit 1
fi

# shellcheck source=/dev/null
source "$VENV_ACTIVATE"
cd "$SCRIPT_DIR"

echo "=== Pacman (baseline) ==="
echo "1) Train + test"
echo "2) Inference only (load weights)"
read -r -p "Choose option [1/2]: " opt

case "$opt" in
  1)
    read -r -p "Training episodes: " train_eps
    read -r -p "Testing episodes: " test_eps
    read -r -p "Saved weights file name (e.g. my_run — .json added if missing): " weight_name
    ;;
  2)
    read -r -p "Testing episodes: " test_eps
    echo "Show graphics?"
    echo "  1) yes"
    echo "  2) no"
    read -r -p "Choose [1/2]: " gfx_opt
    ;;
  *)
    echo "Invalid option."
    exit 1
    ;;
esac

is_int() { [[ "$1" =~ ^[0-9]+$ ]] && [[ "$1" -gt 0 ]]; }

if [[ "$opt" == "1" ]]; then
  if ! is_int "$train_eps" || ! is_int "$test_eps"; then
    echo "Training and testing episodes must be positive integers."
    exit 1
  fi
  weight_name="${weight_name%.json}.json"
  log_train="$(mktemp)"
  log_test="$(mktemp)"
  trap 'rm -f "$log_train" "$log_test"' EXIT

  echo ""
  echo "========== TRAINING ($train_eps episodes) =========="
  t0=$(epoch_s)
  set +e
  python pacman.py -p ApproximateQAgent \
    -a "extractor=SimpleExtractor,weightsFile=$weight_name" \
    -l mediumClassic -k 4 -x "$train_eps" -n "$train_eps" -q 2>&1 | tee "$log_train"
  train_rc=${PIPESTATUS[0]}
  set -e
  t1=$(epoch_s)
  train_sec=$((t1 - t0))
  if [[ "$train_rc" -ne 0 ]]; then
    echo "Training exited with code $train_rc"
    exit "$train_rc"
  fi

  echo ""
  echo "========== TESTING ($test_eps episodes) =========="
  t2=$(epoch_s)
  set +e
  python pacman.py -p ApproximateQAgent \
    -a "extractor=SimpleExtractor,weightsFile=$weight_name" \
    -l mediumClassic -k 4 -x 0 -n "$test_eps" -q 2>&1 | tee "$log_test"
  test_rc=${PIPESTATUS[0]}
  set -e
  t3=$(epoch_s)
  test_sec=$((t3 - t2))
  if [[ "$test_rc" -ne 0 ]]; then
    echo "Testing exited with code $test_rc"
    exit "$test_rc"
  fi

  avg_score=$(extract_average_score "$log_test")
  win_line=$(extract_win_rate_line "$log_test")

  echo ""
  echo "================== TRAIN+TEST SUMMARY =================="
  echo "Total training time:  ${train_sec}s"
  echo "Total testing time:   ${test_sec}s"
  if [[ -n "$avg_score" ]]; then
    echo "Average Score:        $avg_score  (test episodes only)"
  else
    echo "Average Score:        (not found in test output)"
  fi
  if [[ -n "$win_line" ]]; then
    echo "$win_line  (test episodes only)"
  else
    echo "Win Rate:             (not found in test output)"
  fi
  echo "Weights saved as:     $SCRIPT_DIR/$weight_name"
  echo "========================================================"

elif [[ "$opt" == "2" ]]; then
  if ! is_int "$test_eps"; then
    echo "Testing episodes must be a positive integer."
    exit 1
  fi
  mapfile -t json_files < <(find "$SCRIPT_DIR" -maxdepth 1 -name '*.json' -type f -printf '%f\n' | sort)
  if [[ ${#json_files[@]} -eq 0 ]]; then
    echo "No .json weight files found in $SCRIPT_DIR"
    exit 1
  fi
  echo "Weight files:"
  for i in "${!json_files[@]}"; do
    echo "  $((i + 1))) ${json_files[$i]}"
  done
  read -r -p "Choose file number: " file_idx
  if ! [[ "$file_idx" =~ ^[0-9]+$ ]] || (( file_idx < 1 || file_idx > ${#json_files[@]} )); then
    echo "Invalid selection."
    exit 1
  fi
  chosen="${json_files[$((file_idx - 1))]}"
  quiet=()
  if [[ "$gfx_opt" == "2" ]]; then
    quiet=(-q)
  elif [[ "$gfx_opt" != "1" ]]; then
    echo "Invalid graphics option."
    exit 1
  fi

  log_inf="$(mktemp)"
  trap 'rm -f "$log_inf"' EXIT

  echo "Running inference: episodes=$test_eps, weights=$chosen, graphics=$gfx_opt"
  t0=$(epoch_s)
  set +e
  python pacman.py -p ApproximateQAgent \
    -a "extractor=SimpleExtractor,weightsFile=$chosen" \
    -l mediumClassic -k 4 -x 0 -n "$test_eps" --frameTime 0.05 "${quiet[@]}" 2>&1 | tee "$log_inf"
  inf_rc=${PIPESTATUS[0]}
  set -e
  t1=$(epoch_s)
  total_sec=$((t1 - t0))
  if [[ "$inf_rc" -ne 0 ]]; then
    echo "Inference exited with code $inf_rc"
    exit "$inf_rc"
  fi

  avg_score=$(extract_average_score "$log_inf")
  win_line=$(extract_win_rate_line "$log_inf")
  avg_per_game=$(awk -v t="$total_sec" -v n="$test_eps" 'BEGIN { if (n > 0) printf "%.3f", t / n; else print "n/a" }')

  echo ""
  echo "================== INFERENCE SUMMARY =================="
  echo "Total wall time:      ${total_sec}s"
  echo "Average time / game:  ${avg_per_game}s"
  if [[ -n "$avg_score" ]]; then
    echo "Average Score:        $avg_score"
  else
    echo "Average Score:        (not found in output)"
  fi
  if [[ -n "$win_line" ]]; then
    echo "$win_line"
  else
    echo "Win Rate:             (not found in output)"
  fi
  echo "========================================================"
fi

echo "Done."
