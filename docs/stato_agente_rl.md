# Agente RL per Root: cosa abbiamo provato e a che punto siamo

Aggiornato al 07/12/2026 (dopo il completamento della parte Vagabondo di `T4.10`). Il dettaglio di
ogni task e i criteri di chiusura sono in `PLAN.md`; qui c'è il filo del lavoro su M4 (allenamento,
ponte, ricerca e valutazione) e le priorità aperte.

## In breve

- Il miglior benchmark completo a 4 fazioni misurato è **`T4.9`** (`checkpoints/eval_oracle_t49_combined`,
  seed `10000`): **65,1%** di vittorie reali (`did_win`, Coalizioni incluse; **64,1%** `won`, 250/384,
  IC95 `[60,2–69,7%]`) contro tre IA del gioco digitale su Autunno con semi casuali:
  **Easy 64,1%**, **Medium 67,2%**, **Hard 64,1%** (0 stalli, 0 errori worker, **0 differenze
  motore/gioco**, fedeltà ponte **95,1%**). Per fazione: **Eyrie 87,5%**, **Marquise 76,0%**,
  **Alleanza 56,2%**, **Vagabondo 40,6%**.
- **Risolto il collasso del Vagabondo (`T4.10` punto 1, 07/12/2026)**: eliminato il collasso al
  99,97% su `Arbiter` in training (`--random-vagabond-character` + `--vagabond-char-pfsp` in
  `rl/ppo.py`) e allenato **`checkpoints/t410_vagabond_all9_v4/latest.pt`** (>124.000 partite sui 9
  personaggi). Nella validazione live da 96 partite (`seed 20000`, 0 stalli, fedeltà **93,7%**) il
  Vagabondo è salito da **40,6% → 57,3% `did_win`** (+16,7 pt: Easy **59,4%**, Medium **65,6%**,
  Hard **46,9%**), con **tutti e 9 i personaggi ≥ 33,3%** (media teorica combinata delle 4 fazioni
  già a **~69,3%**, prima dei miglioramenti su Alleanza e ponte).
- **Colli di bottiglia principali rimasti**:
  1. **Alleanza e Simpatia digitale (Law 8.4.2.III)** + **bug `Protector` (Law V.5.2) sull'Arbiter**:
     70/96 partite Alleanza di `T4.9` si troncano al 30 VP della Law (0/10 vittorie con `>= 6` sync
     error); anche `V.5.2` sull'Arbiter desincronizza lo specchio live quando scatta (`sync_errors`
     fino a 60).
  2. **Ricerca 1-ply con `TuberAi Hard` nel nostro seggio**: `TuberAi Hard` vince solo il **12,0%**
     sui 9 personaggi del Vagabondo (`0,0%` su Adventurer, `4,2%` su Tinker e Scoundrel), mentre la
     nostra rete da sola è già al **47–51%**. Nei rollout della ricerca il modello del nostro seggio
     è ormai molto più debole della rete.
  3. **Capacità della GNN e multi-mappa (`T4.4`)**: `Policy` ha solo `hidden=128`, 2 round senza
     residual/`LayerNorm`/FiLM e `self.adj` statico (che blocca Inverno, Lago e Montagna). La curva
     di `v4` (`it 600–800`: `46,4% → 47,9% → 47,5% → 47,1%`) indica rendimenti decrescenti dal solo
     aumento delle iterazioni su questa stessa rete.

## Come misuriamo

1. **Nel motore, contro avversari scriptati e clone neurale.** `Greedy` (`rl/baselines.py`),
   `TuberAi` (`engine/root-ai`, riscrittura in Rust delle euristiche `tuber-canis` per Easy/Medium/Hard,
   accordo salito al **79,3%** sui log Hard, Marquise **74,7%**) e il clone `BC-v2 Hard`
   (`checkpoints/gemini_bc_v2_hard/bc_best.pt`, **85,9%** di accordo top-1 su partite Hard held-out).
2. **Nel gioco digitale, tramite il ponte** (`T4.7`, `tools/oracle/eval_oracle.py`). La rete (+ ricerca)
   gioca un seggio dentro il gioco vero (mod `oracle/RootOracle` nelle bottle CrossOver) contro tre IA
   ufficiali: 128 partite per livello (`seed 10000` riservato ai benchmark ufficiali), fazioni e seggi
   ruotati in modo bilanciato, semi delle radure casuali, 384 partite in tutto (~41 minuti con 8
   bottle e 2 thread di ricerca). Da `T4.9` la metrica principale è **`did_win`** letta da
   `GameResults` (conta anche le vittorie in Coalizione del Vagabondo), accanto allo storico `won`.
3. **Fedeltà fra motore e gioco.** Ogni partita del ponte si rigioca offline nel motore
   (`root_rs.replay_samples`). Una *differenza* è uno stato irraggiungibile dal motore (regola
   divergente); la *fedeltà della policy* è la quota di decisioni in cui il ponte esegue proprio la
   mossa scelta dalla rete/ricerca.

Con 384 partite l'IC95 è di ±4–5 punti; su un confronto non appaiato scarti sotto 4–5 punti sono
rumore, mentre sul confronto appaiato allo stesso seed (`10000`) lo scarto significativo è ~6–7 punti.

## Cosa abbiamo provato

### Allenamento

| Cosa | Esito |
|---|---|
| PPO in self-play con league PFSP (`T4.2–T4.3`) | Funziona: Marquise ed Eyrie battono Greedy > 80%, curva Elo monotona (Spearman 0,97–0,99 su 3 seed) |
| Reti o teste separate da zero, vantaggi normalizzati per fazione (`T4.6`) | A 4 fazioni contro Greedy: rete condivisa 74,3%, tronco + teste separate 65,3%, reti separate 63,3%. Separare da zero toglie dati più di quanta interferenza elimini |
| Behavioral Cloning da partite IA Hard (`T4.8`, `bc_4p_hard/bc_20000g`) | Sola BC: 14,8% nel gioco; PPO partito da BC (`ppo_bc20k_2500it_seed1`): ~27,1% medio su v9–v11 (raddoppia) |
| Ricompensa in Coalizione `−1/(N−k)` a somma zero (`T4.4`) | 32,0% (v12) e 28,1% (v13a) contro 27,1%: nella norma del rumore ma ricompensa teoricamente corretta, mantenuta |
| `TuberAi Hard` in metà della league (`ppo_bc20k_2500it_tuber_seed1`) | **35,2%** senza ricerca (v13b): Easy 41,4%, Medium 37,5%, Hard 26,6% |
| Training più lungo a 5000 it. (`ppo_bc20k_5000it_tuber_seed1`, `v15`) | 43,2% con ricerca (v15) contro 39,1% (v14): Eyrie +22, Alleanza +11, ma il Vagabondo crolla a 18,8% (6,2% su Hard) per overfitting a `TuberAi Hard` e ripieghi errati sui danni |
| DAgger `BC-v2 Hard` (`checkpoints/gemini_bc_v2_hard/bc_best.pt`) | 94.725 campioni estratti dai log `v13–v15` Hard uniti al dataset base: **85,94%** top-1 su 32 partite Hard held-out |
| League mista per seggio + `BC-v2` (40%) + `TuberAi mix` (35%) + fix `potential()` Dominio/Coalizione (`gemini_v16_mixed` e specialista `gemini_spec_vagabond`) | Fine-tuning da base condivisa con `--mixed-opponents` e `--train-factions`: Marquise +34 pt offline (76,0% live in `T4.9`), Vagabondo recuperato da 16,7% → 40,6% live (ma solo su `Arbiter` in training, vedi sotto) |
| Riallineamento euristica `TuberAi` (`engine/root-ai`, `4560da9`) | Accordo complessivo sui log Hard da **75,5% → 79,3%**; Marquise da **61,0% → 74,7%** (`Daylight` 49,8% → 86,9%) |
| Vagabondo su tutti e 9 i personaggi (`T4.10`, `--random-vagabond-character --vagabond-char-pfsp`, `v3` 600 it. + `v4` 800 it., >124k partite) | Torneo offline disgiunto (1.296 partite): media 9 personaggi da **35,3% → 47,1%** (`v4/latest.pt`: **50,9%** vs `BC-v2 Hard`, +15,4 pt; `v4/it00700.pt`: **47,9%**, +12,6 pt, z ≈ 6,5). Live su 96 partite (`seed 20000`): **40,6% → 57,3% `did_win`** (+16,7 pt), tutti e 9 i personaggi ≥ 33,3% |

### Ricerca al tavolo (`T4.5`)

`rl/search.py` e `engine/root-ai/src/search.rs`. Sulle prime 4 mosse della rete si eseguono 32
rollout determinizzati (`GameState::determinize`, Law 1.2.1) fino a fine partita con numeri casuali
comuni; la mossa della rete cambia solo se un'altra la supera di più di `0,10` di quota di vittoria
(`crn_z=0.0`).

- **Rollout asimmetrici al livello del tavolo (`T4.9`)**: `--search-level auto --search-viewer-level hard`
  (gli avversari nei rollout giocano al livello reale del tavolo Easy/Medium/Hard, il nostro seggio a
  `Hard`). Offline contro `TuberAi Medium` ha portato la vittoria da 91,7% → **95,8%**.
- **Varianti testate offline e scartate**: ricerca 0-rollout con la sola `V_ppo(s)` (piatta: 62,5% vs
  62,3%), gating su `p_max >= 0,90` (−10 pt per overconfidence della policy), prior bayesiano (−7,5 pt),
  rollout misti 16 Hard + 16 Medium (−3,3 pt), `crn_z=1.5` (−4,1 pt).
- **Costo**: media ~0,23 s per decisione di ricerca (2 thread), 384 partite complete in ~41 minuti su
  8 bottle.

### Benchmark contro le IA del gioco (384 partite, Autunno, semi casuali)

| Run | Data | Agente | Easy | Medium | Hard | `won` | `did_win` | Fedeltà |
|---|---|---|---:|---:|---:|---:|---:|---:|
| v7–v11 (media) | 02–04/12 | `ppo_bc20k_2500it_seed1` | 32,8% | 26,4% | 20,9% | 26,8% | — | 88,6% |
| v10 BC | 03/12 | sola BC `bc_20000g` | 21,1% | 14,8% | 8,6% | 14,8% | — | — |
| v12 / v13a | 04–05/12 | Coalizione `−1/(N−k)` (2 seed) | 33,6% | 31,6% | 25,0% | 30,1% | — | 89,8% |
| v13b | 05/12 | league con `TuberAi` (2500 it.) | 41,4% | 37,5% | 26,6% | 35,2% | — | 90,0% |
| v14 | 05/12 | v13b + ricerca (32 Hard) | 41,4% | 39,1% | 36,7% | 39,1% | — | ~89,4% |
| v15 | 05/12 | 5000 it. + ricerca (32 Hard) | 46,1% | 46,1% | 37,5% | 43,2% | 45,1% | 89,8% |
| Claude (`d39e6e1`) | 06/12 | reti v15/v14 + ponte `nearest` + `auto` | 56,2% | 61,7% | 51,6% | 56,5% | 58,6% | 95,0% |
| Gemini (`adf850c`) | 06/12 | `v16_mixed`/spec + `find_decision` + `auto` | 60,2% | 54,7% | 57,0% | 57,3% | 58,3% | 93,2% |
| **`T4.9` combinato** | **06/12** | **reti/ricerca Gemini + ponte Claude** | **64,1%** | **67,2%** | **64,1%** | **64,1%** | **65,1%** | **95,1%** |

*(Per `T4.9` le colonne Easy/Medium/Hard riportano `did_win`; in `won` sono 62,5% / 67,2% / 62,5%.)*

#### Dettaglio per fazione in `T4.9` (`did_win`, 96 partite a fazione)

| Fazione | Checkpoint usato | Easy | Medium | Hard | **Totale** | Fedeltà | Sync err ≥ 6 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Eyrie** | `ppo_bc20k_5000it_tuber_seed1/best.pt` | 84,4% | 93,8% | 84,4% | **87,5%** | 95,1% | 12 |
| **Marquise** | `gemini_v16_mixed/latest.pt` | 81,2% | 78,1% | 68,8% | **76,0%** | 95,1% | 5 |
| **Alleanza** | `gemini_v16_mixed/latest.pt` | 56,2% | 53,1% | 59,4% | **56,2%** | 95,7% | 10 |
| **Vagabondo** | `gemini_spec_vagabond/latest.pt` | 34,4% | 43,8% | 43,8% | **40,6%** | 94,5% | 8 |

#### Progresso del Vagabondo per personaggio: `T4.9` → `T4.10` (`v4/latest.pt`, 96 partite live)

| Personaggio | `T4.9` (`gemini_spec_vagabond`) | **`T4.10` (`v4/latest.pt`, `seed 20000`)** | Delta | Solo + Coal. (`v4`) |
|---|---:|---:|---:|---|
| **Arbiter** | 12/12 (100,0%) | **10/12 (83,3%)** | −16,7 | 8 + 2 |
| **Ranger** | 6/12 (50,0%) | **8/12 (66,7%)** | **+16,7** | 5 + 3 |
| **Harrier** | 4/12 (33,3%) | **8/12 (66,7%)** | **+33,3** | 7 + 1 |
| **Thief** | 6/12 (50,0%) | **8/12 (66,7%)** | **+16,7** | 6 + 2 |
| **Ronin** | 5/9 (55,6%) | **5/9 (55,6%)** | 0,0 | 5 + 0 |
| **Tinker** | 3/12 (25,0%) | **6/12 (50,0%)** | **+25,0** | 6 + 0 |
| **Vagrant** | **0/9 (0,0%)** | **4/9 (44,4%)** | **+44,4** | 3 + 1 |
| **Scoundrel** | **1/9 (11,1%)** | **3/9 (33,3%)** | **+22,2** | 1 + 2 |
| **Adventurer** | **2/9 (22,2%, 0 solo)** | **3/9 (33,3%, 3 solo)** | **+11,1** | 3 + 0 |
| **Totale Vagabondo** | **39/96 (40,6%)** | **55/96 (57,3%)** | **+16,7 pt** | **44 + 11** (`won 45,8%`) |

*(Easy **59,4%**, Medium **65,6%**, Hard **46,9%**; 0 stalli, 0 errori worker, fedeltà **93,7%**; 1 diff di replay `25b2a0ba` sull'ordine del mazzo post-shuffle. Nel controllo parallelo su `v4/it00700.pt`, `44,8% did_win` con Hard **50,0%** e `Vagrant 66,7%`, l'Arbiter ha sofferto 7/12 desync da bug digitale `Law V.5.2` su `Protector`, contro 3/12 su `v4/latest.pt`.)*

### Fedeltà di motore e ponte

- **Motore**: **0 differenze motore/gioco** su tutte le 384 partite di `T4.9` (e sulle ~3.867 precedenti
  fino alla `v14`). Risolto il diff `25c59342` (Law 1.1.3: ordine fisso Oltraggio prima di Ospedali
  da campo, `09bd424`) e il conteggio della pedina del Vagabondo sui sentieri chiusi (`0f1d723`).
- **Ponte** (`rl/oracle_bridge.py` + `engine/root-engine/src/replay.rs`): fedeltà passata da 89,8%
  (`v15`) a **95,1%** (`T4.9`) grazie a:
  - abbinamento `suit:*` per le carte del Decreto Eyrie (Visir inclusi, Law 7.5.2);
  - `OracleMirror::find_decision` con i dadi reali per `VagabondDamage` (92,9% scelti dalla rete) e
    interrupt fuori turno (`ChooseInterruptCards`, `Ambush`, `FieldHospital`, `Outrage`);
  - ripieghi sicuri distinti `damage` (`Sack`/`Boot` prima) vs `refresh` (`Torch`/`Sword` prima);
  - adozione dello stato più vicino (`Miss.nearest`, mai `GameOver`) con limite `4` sync fallite fra
    due risposte (`f5d9e5a`): il ponte non smette più di sincronizzare.

## Stato al 07/12

- **Codice.** Base `main` (`9eab8ec`, incluso `T4.9` e il fix `0f1d723`) + modifiche locali `T4.10`
  in `rl/ppo.py` e `tests/rl/test_ppo.py` (`--random-vagabond-character`, `--vagabond-char-pfsp`,
  eval per personaggio; 205 test Python e 263 Rust tutti verdi). I vecchi branch di esperimento sono
  nei tag `archive/*`.
- **Agente di riferimento.** Combinazione `T4.9` aggiornata con il nuovo Vagabondo `T4.10`:
  `gemini_v16_mixed/latest.pt` (Marquise, Alleanza), `ppo_bc20k_5000it_tuber_seed1/best.pt` (Eyrie),
  **`t410_vagabond_all9_v4/latest.pt`** (Vagabondo, validato a **57,3% `did_win`** su 96 partite) +
  ricerca `auto/hard` (32 rollout, top-4, margine `0,10`). Da validare insieme alle modifiche
  dell'altro agente nel benchmark ufficiale da 384 partite (`seed 10000`).
- **Criteri di `PLAN.md`.**
  - `T4.7`, `T4.9`: chiusi.
  - `T4.10`: punto (1) Vagabondo completato (**57,3%**, tutti i 9 personaggi ≥ 33,3%); in corso
    punti (2) Alleanza/Simpatia e (3) stabilità/ponte, poi benchmark finale `seed 10000`.
  - `T4.4`: su Autunno `67,2% vs Medium` (target `> 35%` superato); mancano le altre 3 mappe
    (Inverno, Lago, Montagna) e l'adiacenza dinamica per campione.
  - `T4.5`: ricerca al tavolo implementata; mancano i 3 livelli di forza (`Base`/`Intermedio`/`Esperto`)
    separati da ≥ 200 Elo e l'evoluzione oltre il 1-ply `TuberAi`.
  - `T4.8`: BC già in produzione, manca il confronto formale 3-seed PPO-da-BC vs PPO-da-zero.

## Problemi aperti e prossimi passi (in ordine di priorità)

1. **Alleanza e Simpatia digitale (`Law 8.4.2.III`) + desync `Law V.5.2` sull'Arbiter (`T4.10`).**
   - In `T4.9`, 70/96 partite Alleanza si troncano al 30 VP della Law e nelle 10 con `>= 6` errori di
     sync il win-rate è 0%. Anticipare/pulire il riallineamento dei VP nello specchio live (o
     introdurre un flag esplicito `digital_sympathy_vp` solo per specchio/benchmark, tenendo la Law
     come default per il tavolo reale) così anche i rollout della ricerca non sovrastimino i VP.
   - Gestire nello specchio/ponte il bug digitale `Law V.5.2` (Arbiter arruolato in `Protector` senza
     contare le Spade esauste), che desincronizza la partita per il resto del match; indagare il
     diff `25b2a0ba` sull'ordine del `deck` post-shuffle.
2. **Stabilità `root_rs` e ultimi ripieghi del ponte (`T4.10`).**
   - Verificare `mp_context=multiprocessing.get_context("spawn")` in `eval_oracle.py` (evita `fork`
     dopo `import torch`/OpenMP su macOS) + passata `MallocGuardEdges=1` per i rari crash di memoria
     in `root_rs`.
   - Ridurre il residuo 4,9–6,3% di ripieghi (`ChooseInterruptCards`, Marquise
     `DaylightActivations`/`ChoicePhase`, Vagabondo `DaylightChoice`/`Refresh`) e aggiornare `BC-v3`
     sui nuovi log `T4.9` + `T4.10`.
3. **Multi-mappa (`T4.4`) e upgrade architetturale della GNN (prima di un nuovo training lungo).**
   - La curva `v4` (`it 600–800`: `46,4% → 47,9% → 47,5% → 47,1%`) mostra che insistere molto oltre
     sulla stessa rete `hidden=128` / 2 round ha rendimenti decrescenti.
   - Portare su `main` l'adiacenza dinamica per campione (`archive/fix/t4.4-per-sample-adjacency`),
     aggiornare `Policy` (3–4 round GNN con residual + `LayerNorm`, `hidden=256`, pooling mascherato
     sui soli nodi validi, condizionamento FiLM da `global_`) e riallenare sulle 4 mappe con `BC-v3`.
4. **Ricerca di seconda generazione e livelli Elo (`T4.5`).**
   - Superare il limite del 1-ply piatto con `TuberAi Hard` nel nostro seggio (`TuberAi Hard` vince
     solo il 12,0% sui 9 personaggi del Vagabondo contro il ~50% della rete): testare ricerca
     multi-step sul turno corrente / IS-MCTS (PUCT) con valutazione mista `λ·V_ppo(s) + (1−λ)·rollout`
     e budget dinamico sui nodi strategici.
   - Calibrare e misurare in Elo almeno 3 livelli (`Base`, `Intermedio`, `Esperto`) separati di ≥ 200
     Elo per chiudere `T4.5`.

## Dove sono le cose

- Piano e criteri: `PLAN.md`, righe `T4.x`.
- Training: `rl/ppo.py` (`Config` contiene tutti i flag). Avanzamento: `uv run python tools/training/progress.py`.
- Benchmark: `tools/oracle/eval_oracle.py`; risultati in `checkpoints/eval_oracle_*` (`summary.json`,
  `report.html`, `metrics.jsonl`, `raw_logs/`).
- Ricerca: `rl/search.py`, `engine/root-ai/src/search.rs`.
- Euristica avversari: `engine/root-ai/` (`agreement.rs` per misurare l'accordo sui log).
- Report storici della prova notturna: `docs/gemini_overnight_report.md`, `docs/notte_claude_rl.md`.
- Analisi differenze replay: `tools/oracle/replay_corpus.py`, `tools/oracle/replay_diff.py`,
  `tools/oracle/mirror_probe.py`.

Comando del benchmark ufficiale `T4.10` (384 partite, seed `10000`, con il nuovo Vagabondo `v4/latest.pt`):

```bash
OMP_NUM_THREADS=1 lockf -k /tmp/root_crossover.lock caffeinate -i \
  uv run --no-sync python tools/oracle/eval_oracle.py \
    --checkpoint checkpoints/gemini_v16_mixed/latest.pt \
    --checkpoint-eyrie checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt \
    --checkpoint-vagabond checkpoints/t410_vagabond_all9_v4/latest.pt \
    --search-rollouts 32 --search-top-k 4 --search-level auto --search-viewer-level hard --search-margin 0.1 \
    --bottles 8 --games-per-level 128 --seed 10000 --random-suits --keep-logs --search-threads 2 \
    --out checkpoints/eval_oracle_t410_combined
```

Esempio di training PPO con league mista (`BC-v2` + `TuberAi mix` + PFSP, come `gemini_v16_mixed`):

```bash
uv run python -m rl.ppo --factions marquise,eyrie,alliance,vagabond --random-suits \
  --iterations 1500 --lr 0.0001 --lr-min-frac 0.15 --ent-coef 0.015 --eval-every 25 --seed 1 \
  --save-every 100 --faction-adv-norm --init-from checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt \
  --bc-checkpoint checkpoints/gemini_bc_v2_hard/bc_best.pt --bc-share 0.4 \
  --tuber-opponent mix --tuber-share 0.35 --mixed-opponents --league 0.75 --threads 4 \
  --out checkpoints/ppo_mixed_next
```
