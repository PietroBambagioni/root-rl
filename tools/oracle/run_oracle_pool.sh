#!/usr/bin/env bash
# Avvia N istanze del gioco in parallelo, una per bottle: root-oracle, root-oracle-2 … root-oracle-N
# (create con tools/oracle/clone_oracle_bottles.sh). Compila il plugin una volta e lo installa in tutte.
# Config e modello di partita sono per bottle: BepInEx/config/rootagent.oracle.{cfg,match.json}.
# Uso: tools/oracle/run_oracle_pool.sh N     (resta in primo piano finché tutte le istanze sono chiuse)
set -euo pipefail
cd "$(dirname "$0")/../.."

N="${1:?uso: $0 N}"
CX="$HOME/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin"
BOTTLES="$HOME/Library/Application Support/CrossOver/Bottles"
PLUGIN="$BOTTLES/root-oracle/drive_c/Root/BepInEx/plugins/RootOracle"

dotnet build oracle/RootOracle -c Release   # installa il plugin in root-oracle
for i in $(seq 1 "$N"); do
  name=$([[ $i -eq 1 ]] && echo root-oracle || echo "root-oracle-$i")
  [[ -d "$BOTTLES/$name" ]] || { echo "manca la bottle $name: tools/oracle/clone_oracle_bottles.sh $N"; exit 1; }
  if [[ $i -gt 1 ]]; then
    # Nel modello e nella config di root-oracle ci sono le impostazioni di riferimento
    cp -R "$PLUGIN" "$BOTTLES/$name/drive_c/Root/BepInEx/plugins/"
    cp "$BOTTLES/root-oracle/drive_c/Root/BepInEx/config/rootagent.oracle."{cfg,match.json} \
       "$BOTTLES/$name/drive_c/Root/BepInEx/config/"
  fi
  "$CX/wine" --bottle "$name" --cx-app 'C:\Root\Root.exe' &
  echo "avviata $name (pid $!)"
  sleep 5   # avvii scaglionati: evita picchi di disco/GPU nella generazione delle finestre
done
wait
