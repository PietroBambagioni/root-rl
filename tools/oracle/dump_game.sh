#!/usr/bin/env bash
# Rigenera extracted/cpp2il-cs: struttura del codice del gioco (classi, metodi, campi).
# Corpi dei metodi NON inclusi (IL2CPP = codice macchina). Output solo locale, mai nel repo.
#
# Prerequisito: copia del gioco in game/Root (vedi PLAN.md, T0).
# Uso: tools/oracle/dump_game.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

VERSION="2022.1.0-pre-release.21"
BIN="tools/bin/cpp2il/Cpp2IL-${VERSION}-OSX-ARM64"

if [[ ! -x "$BIN" ]]; then
  mkdir -p tools/bin/cpp2il
  gh release download "$VERSION" -R SamboyCoding/Cpp2IL -p "Cpp2IL-${VERSION}-OSX-ARM64" -D tools/bin/cpp2il
  chmod +x "$BIN"
  codesign -s - -f "$BIN"   # firma ad-hoc, altrimenti macOS termina il processo (exit 137)
fi

mkdir -p extracted
cd extracted
"../$BIN" --game-path ../game/Root --exe-name Root --output-as diffable-cs --output-to cpp2il-cs
echo "OK: extracted/cpp2il-cs/DiffableCs  (regole: tuber-canis/, framework: Canis/)"
