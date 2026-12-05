#!/usr/bin/env bash
# Crea le bottle root-oracle-2 … root-oracle-N copiando "root-oracle" (già configurata con
# tools/oracle/setup_oracle_bottle.sh e avviata almeno una volta, così l'interop di BepInEx è già pronto).
# Ogni copia ha salvataggi, config e log propri: le istanze parallele non si disturbano.
# Uso: tools/oracle/clone_oracle_bottles.sh N        (il gioco nella bottle root-oracle deve essere chiuso)
set -euo pipefail

N="${1:?uso: $0 N (numero totale di istanze, root-oracle compresa)}"
CX="$HOME/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin"
BOTTLES="$HOME/Library/Application Support/CrossOver/Bottles"

for p in $(pgrep -f '^C:\\Root\\Root\.exe' || true); do
  if lsof -p "$p" 2>/dev/null | grep -q 'Bottles/root-oracle'; then
    echo "Chiudi prima il gioco nelle bottle root-oracle (pid $p)"; exit 1
  fi
done

for i in $(seq 2 "$N"); do
  name="root-oracle-$i"
  if [[ -d "$BOTTLES/$name" ]]; then echo "$name esiste già"; continue; fi
  "$CX/cxbottle" --bottle "$name" --copy root-oracle
  # Nessuno stato ereditato dalla bottle di partenza
  rm -rf "$BOTTLES/$name/drive_c/users/crossover/AppData/LocalLow/Dire Wolf Digital/Root/savedgames" \
         "$BOTTLES/$name/drive_c/Root/BepInEx/oracle_logs" \
         "$BOTTLES/$name/drive_c/Root/BepInEx/LogOutput.log"
  echo "OK: $name"
done
