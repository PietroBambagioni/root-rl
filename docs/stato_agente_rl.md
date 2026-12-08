# Agente RL per Root: cosa abbiamo provato e a che punto siamo

Aggiornato al 08/12/2026 (dopo la chiusura di `T4.4`: architettura `PolicyV2` GNN + 4 mappe). Il dettaglio di
ogni task e i criteri di chiusura sono in `PLAN.md`; qui c'è il filo del lavoro su M4 (allenamento,
ponte, ricerca e valutazione) e le priorità aperte.

## In breve

- Il nuovo agente di riferimento è una **singola rete condivisa multi-mappa `PolicyV2` (`hidden=192`, 4 round GNN con residual/`LayerNorm`/FiLM, 4 canali d'arco)** (`checkpoints/t44_v2_h192_4maps_3000it/best.pt`, `T4.4`, 08/12/2026):
  - **Benchmark ufficiale Autunno (`seed 10000`, `384` partite, ricerca `auto/hard`)** (`checkpoints/eval_oracle_t44_v2_fall_384g`): **`69,3% did_win`** (`266/384`, IC95 `[64,5–73,7%]`, **`+4,17 pt`**, `z=+1,36` rispetto al combinato a 3 reti `T4.9` `65,1%`; **`67,4% won`**): **Easy `71,9%`**, **Medium `71,9%`**, **Hard `64,1%`**. Per fazione (`did_win`): **Eyrie `81,2%`**, **Marquise `75,0%`** (Hard `78,1%`), **Alleanza `65,6%`** (`+9,4 pt`), **Vagabondo `55,2%`** (`+14,6 pt`, Hard `53,1%`, Arbiter/Harrier `91,7%`, Adventurer `55,6%`). Fedeltà ponte salita al **`99,2%`** (vs `95,1%` in `T4.9`), **`0` differenze motore/gioco** (`375` pulite + `7` troncate su `382` completate; `2` stalli Wine da timeout contati nel denominatore, `0` errori worker), `sync_errors` ridotti di 3× (`532` vs `1.609`).
  - **Benchmark live sulle 4 mappe contro `Medium` (`512` partite = `128`/mappa, ricerca `auto/hard`)**: **Autunno `71,9%`**, **Inverno `71,9%`**, **Lago `78,1%`**, **Montagna `75,0%`** (`did_win`; media 4 mappe **`74,2% did_win` / `72,3% won`**, `M 78,9% | E 84,4% | A 69,5% | V 64,1% did_win`, fedeltà **`99,2%`**, `0` stalli, `0` diff su Autunno/Inverno/Montagna e `1` diff noto `aa82b08e` su Lago per la pesca dell'Alleato al Traghetto Law 9.2.9.IIb/M.3.5).
  - **Offline 4 mappe contro `Greedy`** (`1.728` partite, `seed 88000`, `0` troncate): **`88,5%`** medio, **16/16 celle fazione×mappa `> 60%`** (Autunno `90,5%`, Inverno `89,6%`, Lago `89,8%`, Montagna `84,0%`). Su Autunno offline la sola rete multi-mappa batte i 3 teacher specialisti `v1` di **`+7,99 pt` (`z=+4,88`, `70,31%` vs `62,33%`)**.
- **Risolto il collasso del Vagabondo (`T4.10` punto 1, 07/12/2026)**: eliminato il collasso al
  99,97% su `Arbiter` in training (`--random-vagabond-character` + `--vagabond-char-pfsp` in
  `rl/ppo.py`), prima sullo specialista `v1` `t410_vagabond_all9_v4/latest.pt` (`57,3% did_win` live su 96 partite) e ora integrato nativamente nella rete unica `PolicyV2(192)` (`55,2%` su Autunno, `64,1%` medio sulle 4 mappe vs `Medium`).
- **Colli di bottiglia principali rimasti**:
  1. **Ricerca 1-ply con `TuberAi Hard` nel nostro seggio (`T4.5`)**: `TuberAi Hard` vince solo il **12,0%**
     sui 9 personaggi del Vagabondo (`0,0%` su Adventurer, `4,2%` su Tinker e Scoundrel), mentre la
     nostra rete da sola è già al **51,4%** su Autunno. Nei rollout della ricerca il modello del nostro seggio
     è ormai molto più debole della rete.
  2. **Alleanza e Simpatia digitale (`Law 8.4.2.III`) + bug `Protector` (`Law V.5.2`) sull'Arbiter (`T4.10`)** e verifica del diff Lago `aa82b08e` (`vagabond.rs:841`, pesca Alleato al Traghetto Law 9.2.9.IIb + M.3.5).
  3. **Scoundrel / Ronin / Tinker / Vagrant** restano le fasce più basse del Vagabondo (`22–33%` live su Autunno, `8–21%` offline su Montagna).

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
| **`T4.9` combinato** | 06/12 | reti/ricerca Gemini + ponte Claude (3 reti `v1`) | 64,1% | 67,2% | 64,1% | 64,1% | 65,1% | 95,1% |
| **`T4.4` `PolicyV2(192)` 4 mappe** | **08/12** | **singola rete `v2(192)` + ricerca `auto/hard`** | **71,9%** | **71,9%** | **64,1%** | **67,4%** | **69,3%** | **99,2%** |

*(Per `T4.9` e `T4.4` le colonne Easy/Medium/Hard riportano `did_win`; in `won` per `T4.4` sono `69,5% / 70,3% / 62,5%`.)*

#### Benchmark live sulle 4 mappe contro `Medium` (`T4.4`, `128` partite/mappa, `PolicyV2(192)` + ricerca `auto/hard`)

| Mappa | Partite | Marquise | Eyrie | Alleanza | Vagabondo (`won`/`did`) | **`won` [IC95]** | **`did_win` [IC95]** | Fedeltà | 0-diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autunno** (`6c`) | 128 | 62,5% | 81,2% | 78,1% | 59,4 / 65,6% | **70,3%** `[62–78]` | **71,9%** `[64–79]` | 99,1% | 128/128 |
| **Inverno** (`6d`) | 128 | 81,2% | 90,6% | 53,1% | 56,2 / 62,5% | **70,3%** `[62–78]` | **71,9%** `[64–79]` | 99,3% | 128/128 |
| **Lago** (`6d`) | 128 | 81,2% | 84,4% | 78,1% | 59,4 / 68,8% | **75,8%** `[68–82]` | **78,1%** `[70–84]` | 99,1% | 127/128* |
| **Montagna** (`6d`) | 128 | 90,6% | 81,2% | 68,8% | 50,0 / 59,4% | **72,7%** `[64–80]` | **75,0%** `[67–82]` | 99,3% | 128/128 |
| **Totale 4 mappe** | **512** | **78,9%** | **84,4%** | **69,5%** | **56,2 / 64,1%** | **72,3%** | **74,2%** | **99,2%** | **511/512** |

*(\* L'unico diff su Lago `aa82b08e` nasce in `vagabond.rs:841`: su movimento Alleato col Traghetto, Law 9.2.9.IIb + M.3.5, il motore fa pescare 1 carta anche all'Alleato mentre il gioco digitale fa pescare solo al Vagabondo.)*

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

## Stato al 08/12

- **Codice.** Branch `feat/t4.4-gnn-policy-v2` (include `PolicyV2`, `--update-device auto|cpu`, `rl/distill.py`, `rl/tournament.py`, adiacenza a 4 canali `EDGE_CHANNELS = 4` per campione in `root-engine`/`root-py`, `--maps` multi-mappa in `rl/ppo.py`, 27 nuovi template 4p, `--map` in `eval_oracle.py` e supporto `ClosedPath` Law M.4.3 in `rl/oracle_bridge.py`).
- **Agente di riferimento.** Singola rete condivisa multi-mappa **`checkpoints/t44_v2_h192_4maps_3000it/best.pt`** (`PolicyV2`, `hidden=192`, `gnn_rounds=4`) + ricerca `auto/hard` (32 rollout, top-4, margine `0,10`), validata live su tutte e 4 le mappe (`69,3% did_win` su Autunno 384g `seed 10000`, `74,2% did_win` medio sulle 4 mappe vs `Medium` su 512g).
- **Criteri di `PLAN.md`.**
  - `T4.4`, `T4.7`, `T4.9`: **chiusi `[x]`**.
  - `T4.10`: punto (1) Vagabondo completato; restano (2) Alleanza/Simpatia digitale (`Law 8.4.2.III`) e (3) gestione `Law V.5.2` + audit del diff Lago `aa82b08e` (`vagabond.rs:841`).
  - `T4.5`: ricerca al tavolo implementata; mancano i 3 livelli di forza (`Base`/`Intermedio`/`Esperto`)
    separati da ≥ 200 Elo e l'evoluzione oltre il 1-ply `TuberAi`.
  - `T4.8`: BC già in produzione, manca il confronto formale 3-seed PPO-da-BC vs PPO-da-zero.

## Problemi aperti e prossimi passi (in ordine di priorità)

1. **Ricerca di seconda generazione e livelli Elo (`T4.5`).**
   - Superare il limite del 1-ply piatto con `TuberAi Hard` nel nostro seggio (`TuberAi Hard` vince
     solo il 12,0% sui 9 personaggi del Vagabondo contro il >50% della rete `PolicyV2`): testare ricerca
     multi-step sul turno corrente / IS-MCTS (PUCT) con valutazione mista `λ·V_ppo(s) + (1−λ)·rollout`
     e budget dinamico sui nodi strategici.
   - Calibrare e misurare in Elo almeno 3 livelli (`Base`, `Intermedio`, `Esperto`) separati di ≥ 200
     Elo per chiudere `T4.5`.
2. **Alleanza/Simpatia digitale (`Law 8.4.2.III`), `Law V.5.2` e diff Lago `aa82b08e` (`T4.10`).**
   - Decidere se `vagabond.rs:841` (pesca Alleato al Traghetto, Law 9.2.9.IIb + M.3.5) resta come Law con eccezione nel replay o va allineato al gioco digitale (che fa pescare solo al Vagabondo).
   - Valutare `digital_sympathy_vp` per lo specchio/rollout live e gestione del bug `Law V.5.2` sull'Arbiter.
3. **Nuove fazioni (`T3.9–T3.12`)** o **Visione (`T5.1–T5.3`)**.
   - `PolicyV2` (4 canali d'arco + pooling mascherato + FiLM) è già pronta ad accogliere le prossime fazioni e mappe.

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
