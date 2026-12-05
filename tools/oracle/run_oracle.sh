#!/usr/bin/env bash
# Compila il plugin RootOracle, lo installa nella bottle e avvia il gioco.
# Il primo avvio genera l'interop di BepInEx (alcuni minuti).
# Log: <bottle>/drive_c/Root/BepInEx/LogOutput.log
set -euo pipefail
cd "$(dirname "$0")/../.."

CX="$HOME/Applications/CrossOver.app/Contents/SharedSupport/CrossOver/bin"
dotnet build oracle/RootOracle -c Release
"$CX/wine" --bottle root-oracle --cx-app 'C:\Root\Root.exe'
