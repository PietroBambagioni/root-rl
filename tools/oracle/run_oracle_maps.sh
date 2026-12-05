#!/usr/bin/env bash
# Come run_oracle_pool.sh, ma con una mappa per bottle: copia oracle/match_templates/
# <TEMPLATE>_<mappa>.json nella bottle i-esima e imposta il numero di partite.
# Il plugin deve essere già installato (tools/oracle/run_oracle_pool.sh lo compila).
# Uso: caffeinate -ims tools/oracle/run_oracle_maps.sh 38 lake mountain winter mountain
# Altro modello: TEMPLATE=marquise_eyrie_alliance tools/oracle/run_oracle_maps.sh 25 fall fall
# (copia oracle/match_templates/<TEMPLATE>_<mappa>.json; predefinito marquise_vs_eyrie).
# I log finiscono in <bottle>/drive_c/Root/BepInEx/oracle_logs/.
set -euo pipefail
cd "$(dirname "$0")/../.."

GAMES="${1:?uso: $0 PARTITE MAPPA...}"
TEMPLATE="${TEMPLATE:-marquise_vs_eyrie}"
shift
CX="$HOME/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin"
BOTTLES="$HOME/Library/Application Support/CrossOver/Bottles"
i=0
for map in "$@"; do
  i=$((i + 1))
  name=$([[ $i -eq 1 ]] && echo root-oracle || echo "root-oracle-$i")
  cfg="$BOTTLES/$name/drive_c/Root/BepInEx/config"
  [[ -d "$cfg" ]] || { echo "manca la bottle $name: tools/oracle/clone_oracle_bottles.sh $#"; exit 1; }
  cp "oracle/match_templates/${TEMPLATE}_$map.json" "$cfg/rootagent.oracle.match.json"
  sed -i '' "s/^Games = .*/Games = $GAMES/" "$cfg/rootagent.oracle.cfg"
  "$CX/wine" --bottle "$name" --cx-app 'C:\Root\Root.exe' >/dev/null 2>&1 &
  echo "avviata $name: $map"
  sleep 5   # avvii scaglionati, come in run_oracle_pool.sh
done
wait
echo "tutte le istanze chiuse"
