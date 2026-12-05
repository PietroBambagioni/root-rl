#!/usr/bin/env bash
# Crea la bottle CrossOver "root-oracle": copia del gioco + BepInEx 6 IL2CPP.
# La bottle normale dell'utente ("games") NON viene toccata.
#
# Prerequisiti: CrossOver in ~/Applications, copia del gioco in game/Root.
# Uso: tools/oracle/setup_oracle_bottle.sh   poi   tools/oracle/run_oracle.sh
# Verifica: BepInEx/LogOutput.log contiene "Chainloader startup complete".
set -euo pipefail
cd "$(dirname "$0")/../.."

CX="$HOME/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin"
BOTTLE="root-oracle"
GAME_DIR="$HOME/Library/Application Support/CrossOver/Bottles/$BOTTLE/drive_c/Root"
BEPINEX_ZIP="tools/bin/bepinex/bepinex-be793.zip"
BEPINEX_URL="https://builds.bepinex.dev/projects/bepinex_be/793/BepInEx-Unity.IL2CPP-win-x64-6.0.0-be.793%2Bdbc82f0.zip"

if [[ ! -f "$BEPINEX_ZIP" ]]; then
  mkdir -p "$(dirname "$BEPINEX_ZIP")"
  curl -sL -o "$BEPINEX_ZIP" "$BEPINEX_URL"
fi

"$CX/cxbottle" --bottle "$BOTTLE" --create --template win10_64 --description "Root oracle (BepInEx)"
cp -Rp game/Root "$GAME_DIR"
unzip -q -o "$BEPINEX_ZIP" -d "$GAME_DIR"
# Doorstop (winhttp.dll) deve essere caricato al posto della DLL di Wine
"$CX/wine" --bottle "$BOTTLE" reg add 'HKCU\Software\Wine\DllOverrides' /v winhttp /d native,builtin /f
echo "OK: bottle $BOTTLE pronta in $GAME_DIR"
