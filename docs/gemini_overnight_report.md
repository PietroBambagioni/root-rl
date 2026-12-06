# Report Notturno Gemini — Miglioramento Agente RL Root

- **Branch**: `exp/gemini-overnight-rl` (partenza da `main` @ `9f554db`)
- **Worktree**: `/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini`
- **Baseline di riferimento (`v15`)**: **43.2%** su 384 partite reali (Easy 46.1%, Medium 46.1%, Hard 37.5%; Marquise 47.9%, Eyrie 57.3%, Alliance 51.0%, Vagabond 16.7% / Hard 6.2%)
- **Verifica live pre-benchmark (`gemini_smoke_48g`, 48 partite reali, seed `20000`)**: **64.6%** totale (`31/48`, **+21.4 pt** su `v15`), **0 stalli**, **0 differenze motore/gioco (48/48)**, fedeltà policy **94.5%**

---

## 1. Sintesi delle modifiche (commit sul branch)

| Commit | Area | Descrizione |
|---|---|---|
| `589f9d4` | `engine` / `bridge` | Risoluzione neurale di `VagabondDamage` e interrupt fuori turno tramite `OracleMirror::find_decision` (BFS limitata a profondità 8 / 8k nodi usando i `pending_dice` reali senza mutare il mirror); matching `suit:*` per carte del Decreto Eyrie (Law 7.5.2, inclusi Vizier→bird); fallback distinti `damage` (danneggia `Sack`/`Boot` prima di `Sword`/`Torch`) vs `refresh` (priorità inversa); fix ordine `remove_enemy_pieces` (guerrieri prima di edifici/segnalini, Law 1.1.3 → elimina il diff `25c59342`). |
| `66c1867` | `rl` / `root-ai` / `eval` | Fix `potential()` in `rl/ppo.py` per Dominance (Law 3.3.1) e Coalition (Law 9.2.8); training con avversari misti per seggio (`--mixed-opponents`), specialisti per fazione (`--train-factions`), lega con `BC-v2` + `TuberAi mix` + PFSP (`--bc-checkpoint`, `--bc-share`, `--extra-opponent`, `--tuber-opponent mix\|hard_med`), decay lineare LR e KL, salvataggio automatico `best_<faction>.pt`; infrastruttura rollout asimmetrici (`viewer_difficulty` / `viewer_level`) e checkpoint per fazione in `eval_oracle.py`. |
| `4560da9` | `root-ai` | Allineamento euristica `TuberAi` sul gioco reale: Marquise esegue `Craft` prima delle azioni di Daylight (Law 6.5.1) e ridimensiona `vuln_bonus` (`*0.1`) e `plan_bonus`/`plan.score` (`*0.15`) che esplodevano a 100–300 soffocando Build/Overwork/Craft; Alliance dà priorità a `Train` prima di `Craft`, rilassa `should_mobilize`, potenzia `Move` nelle `MilitaryOperations` e usa `max_by`; aggiunto `replay_agreement_details`. |
| `0c31726` | `search` | Rollout asimmetrici level-aware (`--search-level auto --search-viewer-level hard`) e filtro statistico appaiato CRN opzionale (`crn_z`, default `0.0`) con test dedicati in `tests/rl/test_search.py`. |

---

## 2. Diagnosi e risultati offline

### 2.1 Ponte (`rl/oracle_bridge.py`) e motore
- **Causa radice del crollo Vagabond Hard di `v15` (6.2%)**: nei log `v15` Hard il vecchio fallback di `VagabondDamageActionSelections` danneggiava `Torch` (29 volte) e `Sword` (22) più di `Sack` (18), dimezzando i VP da `BattleDamage` (`12.13 → 6.06`).
- **Verifica offline su 24 log `v15` Hard**:
  - Fedeltà complessiva: **90.2% → 92.3%**
  - Fedeltà Eyrie: **86.8% → 96.9%** (+10.1 pt grazie a `suit:*` / Vizier)
  - `VagabondDamageActionSelections`: **10/10 matched, 0 fallback**
  - `ChooseInterruptCards`: **9/12 matched**
  - Log diff `25c59342`: **0-diff** dopo il fix Law 1.1.3.

### 2.2 Allineamento `TuberAi` (`engine/root-ai`)
Verifica su 20 partite reali `v15` Hard (`TuberAi Hard`):
- Agreement complessivo: **75.5% → 79.3%** (+3.8 pt)
- **Marquise**: **61.0% → 74.7%** (+13.7 pt); in particolare `marquise:Daylight` è passato da **49.8% → 86.9%** (errori `215 → 56`)
- `alliance:Daylight`: **75.3% → 79.6%**

### 2.3 DAgger `BC-v2 Hard` (`checkpoints/gemini_bc_v2_hard/bc_best.pt`)
- Esportati **94.725** campioni reali dell'IA Hard da 350 log recenti del ponte (`v13–v15`), uniti a 2 shard originali del dataset base.
- Accuratezza su **32 partite Hard held-out di `v15`**: **85.94%** (`val loss 0.3314 → 0.3286`).

### 2.4 Training PPO e torneo disgiunto per selezione dei campioni
Tre run di training con lega mista (`40% BC-v2 Hard + 35% TuberAi mix + 25% PFSP/fixed`):
1. **Run A (`checkpoints/gemini_v16_mixed/`)**: 1500 iterazioni da `v15`, tutte le 4 fazioni, `ent_coef=0.015`.
2. **Run B (`checkpoints/gemini_spec_vagabond/`)**: 325 iterazioni (**33.449 partite pure di Vagabond**) da `v14` con ancora KL `0.02`, `--train-factions vagabond`.
3. **Run C (`checkpoints/gemini_spec_eyrie/`)**: 320 iterazioni (**17.649 partite pure di Eyrie**) da `v15` con ancora KL `0.02`, `--train-factions eyrie`.

**Torneo offline disgiunto** (`seed=80000`, solo policy, 80 partite × 4 avversari = 320 partite/candidato per fazione):

| Fazione | Baseline `v15` (comp / vs BC-v2) | Campione scelto | Comp | vs `BC-v2` | vs `Hard` | vs `Med` | vs `Easy` | Delta comp |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Marquise** | 37.2% / 28.7% | `gemini_v16_mixed/latest.pt` | **71.2%** | 76.2% | 56.2% | 70.0% | 82.5% | **+34.0 pt** |
| **Eyrie** | 60.3% / 60.0% | `v15/best.pt` *(confermato)* | **60.3%** | 60.0% | 51.2% | 63.7% | 68.8% | `0.0 pt` |
| **Alliance** | 76.0% / 70.0% | `gemini_v16_mixed/latest.pt` | **79.6%** | 81.2% | 78.8% | 75.0% | 82.5% | **+3.6 pt** |
| **Vagabond** | 75.6% / 76.2% *(v14: 71.1%)* | `gemini_spec_vagabond/latest.pt` | **79.6%** | 87.5% | 68.8% | 78.8% | 80.0% | **+4.0 pt** |
| **Media 4 campioni** | **62.3% / 58.7%** | **Mix per fazione** | **72.7%** | **76.2%** | **63.8%** | **71.9%** | **78.4%** | **+10.4 pt** |

*(Ulteriore controllo disgiunto su Vagabond, `seed=70000`, 60g × 3 avversari: `gemini_spec_vagabond/latest.pt` ha ottenuto **85.0%** vs TuberAi Hard, **78.3%** vs Medium, **71.7%** vs BC-v2, media **78.3%**, con `0/180` coalizioni).*

### 2.5 Ablazioni ricerca al tavolo (`rl/search.py`)
Valutazione su `seed=90000` (48 partite/configurazione sui 4 campioni):
- **vs `TuberAi Medium`**: rollout fissi `hard/hard` (`r32 m0.10`) = **91.7%** → rollout asimmetrici **`auto/hard` (`r32 m0.10`) = 95.8%** (46/48 vittorie: Marquise 100%, Eyrie 91.7%, Alliance 100%, Vagabond 91.7%; anche leggermente più veloce: `21.86s/g` vs `22.75s/g`).
- **vs `BC-v2 Hard`**: configurazione standard `r32 m0.10 crn_z=0.0` = **81.2%** (Marquise 75.0%, Eyrie 91.7%, Alliance 75.0%, Vagabond 83.3%) vs `r32 m0.08 crn_z=1.5` = 77.1% → manteniamo **`margin=0.10`, `crn_z=0.0`**.

---

## 3. Verifica live sul gioco digitale (`checkpoints/gemini_smoke_48g`)

48 partite reali via CrossOver (3 bottle, `--games-per-level 16 --seed 20000 --random-suits --search-rollouts 32 --search-top-k 4 --search-level auto --search-viewer-level hard --search-margin 0.1 --search-threads 1`):

| Livello IA | Partite | Marquise | Eyrie | Alliance | Vagabond | **Media [IC95]** | Fedeltà | 0-diff (pulite+tronc.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Easy | 16 | 100.0% | 100.0% | 50.0% | 50.0% | **75.0%** [50–90] | 96.1% | 11+5t / 16 |
| Medium | 16 | 75.0% | 75.0% | 100.0% | 50.0% | **75.0%** [50–90] | 95.7% | 11+5t / 16 |
| Hard | 16 | 50.0% | 75.0% | 50.0% | 0.0%* | **43.8%** [23–67] | 92.1% | 6+10t / 16 |
| **Totale** | **48** | **75.0%** | **83.3%** | **66.7%** | **33.3%*** | **64.6%** (`31/48`) | **94.5%** | **48/48 (0 diff, 0 stalli)** |

> **Nota tecnica su `eval_oracle.py` / `RootOracle` (non modificato per Regola 14)**: nella partita `hard s0` Vagabond ha formato una Coalizione con Eyrie e ha **effettivamente vinto la partita nel gioco digitale** (`GameResults`: `Vagabond.didWin=True`, `coalitionFaction=EyrieDynasties`, `EyrieDynasties.didWin=True`, `score=30`). Tuttavia `RootOracle` trasmette un solo nome `winner` (`EyrieDynasties`) ed `eval_oracle.py` calcola `"won": (not stalled) and (winner == fac)`, conteggiando come sconfitta qualsiasi vittoria di Coalizione del Vagabond. Contando il vero `didWin` del gioco digitale, il parziale live è `32/48` (**66.7%** totale, **50.0%** su Hard, **41.7%** Vagabond). Si segnala per una futura correzione dell'harness fuori dalla prova.

---

## 4. Checkpoint candidati e configurazione finale

- **Default / Marquise**: `/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini/checkpoints/gemini_v16_mixed/latest.pt`
- **Eyrie**: `/Users/pietrobambagioni/VSCode Projects/project/root agent/checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt`
- **Alliance**: `/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini/checkpoints/gemini_v16_mixed/latest.pt`
- **Vagabond**: `/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini/checkpoints/gemini_spec_vagabond/latest.pt`
- **Ricerca al tavolo**: `--search-rollouts 32 --search-top-k 4 --search-level auto --search-viewer-level hard --search-margin 0.1`

---

## 5. Comando esatto del benchmark ufficiale (384 partite)

```bash
cd "/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini" && \
OMP_NUM_THREADS=1 caffeinate -i lockf -k /tmp/root_crossover.lock \
uv run python tools/oracle/eval_oracle.py \
  --checkpoint "/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini/checkpoints/gemini_v16_mixed/latest.pt" \
  --checkpoint-marquise "/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini/checkpoints/gemini_v16_mixed/latest.pt" \
  --checkpoint-eyrie "/Users/pietrobambagioni/VSCode Projects/project/root agent/checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt" \
  --checkpoint-alliance "/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini/checkpoints/gemini_v16_mixed/latest.pt" \
  --checkpoint-vagabond "/Users/pietrobambagioni/VSCode Projects/project/root-agent-gemini/checkpoints/gemini_spec_vagabond/latest.pt" \
  --games-per-level 128 \
  --levels easy,medium,hard \
  --bottles 8 \
  --seed 10000 \
  --random-suits \
  --keep-logs \
  --search-rollouts 32 \
  --search-top-k 4 \
  --search-level auto \
  --search-viewer-level hard \
  --search-margin 0.1 \
  --search-threads 2 \
  --out checkpoints/eval_oracle_gemini_official
```

---

## 6. Verifica test e conformità pre-freeze

Tutti i comandi sono stati eseguiti **senza pipe** prima del congelamento delle 06:00:
- `cd engine && CARGO_BUILD_JOBS=4 cargo fmt --check` → **OK** (exit 0)
- `cd engine && CARGO_BUILD_JOBS=4 cargo clippy --all-targets -- -D warnings` → **OK** (exit 0, 0 warning)
- `cd engine && CARGO_BUILD_JOBS=4 cargo test -- --test-threads=4` → **OK** (`259 passed, 0 failed, 1 ignored`)
- `OMP_NUM_THREADS=4 uv run pytest -q` → **OK** (`193 passed, 0 failed`)
- `git diff 9f554db -- oracle/` → vuoto; `build_jobs`, `shard_jobs`, timeout e `summarize_results` in `tools/oracle/eval_oracle.py` invariati.
- Nessun processo `Root.exe` residuo al termine della verifica notturna.
