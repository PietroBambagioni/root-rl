#!/usr/bin/env bash
# Avvia N istanze headless del gioco in parallelo (una per bottle: root-oracle, root-oracle-2 …)
# usando HeadlessRunner (-batchmode -nographics, ~15 partite/min per istanza a 4 giocatori Hard).
# I log .jsonl compatibili con oracle_replay.py e oracle_to_replay.py finiscono in <out_dir>.
#
# Uso:
#   tools/oracle/run_oracle_headless.sh <N> <partite_per_istanza> <modello.json> [out_dir] [ai_level] [random_suits]
# Esempio:
#   tools/oracle/run_oracle_headless.sh 4 50 oracle/match_templates/marquise_eyrie_alliance_vagabond_fall_thief.json \
#       extracted/oracle_runs/hard_4p_fall 2 true
set -euo pipefail
cd "$(dirname "$0")/../.."

N="${1:?uso: $0 N partite_per_istanza modello.json [out_dir] [ai_level=2] [random_suits=]}"
GAMES="${2:?uso: $0 N partite_per_istanza modello.json [out_dir] [ai_level=2] [random_suits=]}"
TEMPLATE="${3:?uso: $0 N partite_per_istanza modello.json [out_dir] [ai_level=2] [random_suits=]}"
OUT_DIR="${4:-extracted/oracle_runs/headless_$(date +%Y%m%d_%H%M%S)}"
AI_LEVEL="${5:-2}"
RANDOM_SUITS="${6:-}"

[[ -f "$TEMPLATE" ]] || { echo "modello non trovato: $TEMPLATE"; exit 1; }
mkdir -p "$OUT_DIR"

# Percorsi assoluti in formato Windows (Z:\...) per Wine
ABS_TEMPLATE="$(cd "$(dirname "$TEMPLATE")" && pwd)/$(basename "$TEMPLATE")"
ABS_OUT="$(cd "$OUT_DIR" && pwd)"
WIN_TEMPLATE="Z:${ABS_TEMPLATE//\//\\}"
WIN_OUT="Z:${ABS_OUT//\//\\}"

CX="$HOME/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin"
BOTTLES="$HOME/Library/Application Support/CrossOver/Bottles"
PLUGIN="$BOTTLES/root-oracle/drive_c/Root/BepInEx/plugins/RootOracle"

dotnet build oracle/RootOracle -c Release

PIDS=()
for i in $(seq 1 "$N"); do
  name=$([[ $i -eq 1 ]] && echo root-oracle || echo "root-oracle-$i")
  [[ -d "$BOTTLES/$name" ]] || { echo "manca la bottle $name: tools/oracle/clone_oracle_bottles.sh $N"; exit 1; }
  if [[ $i -gt 1 ]]; then
    cp -R "$PLUGIN" "$BOTTLES/$name/drive_c/Root/BepInEx/plugins/"
  fi
  ROOT_HEADLESS=1 \
  ROOT_HEADLESS_GAMES="$GAMES" \
  ROOT_HEADLESS_AILEVEL="$AI_LEVEL" \
  ROOT_HEADLESS_TEMPLATE="$WIN_TEMPLATE" \
  ROOT_HEADLESS_OUT="$WIN_OUT" \
  ROOT_HEADLESS_RANDOM_SUITS="$RANDOM_SUITS" \
    "$CX/wine" --bottle "$name" --cx-app 'C:\Root\Root.exe' -batchmode -nographics &
  PIDS+=($!)
  echo "avviata $name headless ($GAMES partite, aiLevel=$AI_LEVEL, pid $!)"
  [[ $i -lt $N ]] && sleep 2
done

for pid in "${PIDS[@]}"; do
  wait "$pid"
done

COUNT=$(find "$OUT_DIR" -maxdepth 1 -name '*.jsonl' | wc -l | tr -d ' ')
echo "completate: $COUNT partite salvate in $OUT_DIR"
