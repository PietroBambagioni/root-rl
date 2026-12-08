# Agente RL per Root: cosa abbiamo provato e a che punto siamo

Aggiornato al 08/12/2026 (dopo la chiusura di `T4.4`: architettura `PolicyV2` GNN + 4 mappe). Il dettaglio di
ogni task e i criteri di chiusura sono in `PLAN.md`; qui c'è il filo del lavoro su M4 (allenamento,
ponte, ricerca e valutazione) e le priorità aperte.

## In breve

- **Quadro live su Autunno a parità di ponte (`T4.10` `9fb50f3` + `ca189bc`, fattoriale 2×2 su `4 × 384` partite, `seed 10000`, fedeltà `99,1–99,2%`):**
  - La configurazione migliore misurata dal vivo su Autunno restano i **3 specialisti `v1 + T4.10` con ricerca `auto/hard`** (`checkpoints/eval_oracle_teachers_bridge_t44_384g`): **`72,4% did_win`** (`278/384`, IC95 `[67,7–76,6%]`, `70,6% won`, Easy `70,3%`, Medium `78,9%`, Hard `68,0%`, `0` stalli, `1` diff `088af094` ordine `deck` post-shuffle come il noto `25b2a0ba`). Questo run supera tutte le soglie numeriche di `T4.10` (`did_win ≥ 70%`, Vagabondo `63,5% ≥ 55%`, tutti i 9 personaggi ≥ `33,3%`), mancando solo lo "0 diff" sul replay post-shuffle.
  - La **singola rete condivisa multi-mappa `PolicyV2(192)`** (`checkpoints/t44_v2_h192_4maps_3000it/best.pt`, `T4.4`) è l'**unica scelta sulle 4 mappe** (Autunno, Inverno, Lago, Montagna; gli specialisti sono addestrati solo su Autunno): **senza ricerca batte gli specialisti su Autunno (`66,4%` vs `61,7%`, `+4,7 pt, z=+1,45`)**, soprattutto su Marchesa (`83,3%` vs `67,7%`, `+15,6 pt z=+2,61`) e Alleanza (`74,0%` vs `60,4%`, `+13,5 pt z=+2,14`), ma **con la ricerca 1-ply attuale (`TuberAi Hard`) scende dietro (`69,3%` vs `72,4%`, `−3,1 pt, z=−1,07, p=0,285`)** perché i rollout aiutano molto gli specialisti (`+10,7 pt, z=+3,27`) e Aquile/Vagabondo, mentre **tolgono `−8,3 pt` ciascuna a Marchesa e Alleanza di `PolicyV2`** (insieme `z=−1,94`).
  - **Sulle 4 mappe contro `Medium` (`512` partite = `128`/mappa, ricerca `auto/hard`, `seed 10000/60000/61000/62000`)**: **Autunno `71,9%`**, **Inverno `71,9%`**, **Lago `78,1%`**, **Montagna `75,0%`** (`did_win`; media **`74,2% did_win` [`380/512`] / `72,3% won` [`370/512`]**, `503` pulite + `8` troncate + `1` diff su `512`, `0` stalli; differenze fra mappe nel rumore `z ≤ 1,16`).
  - **Offline 4 mappe contro `Greedy`** (`1.728` partite, `seed 88000`, `0` troncate): **`88,5%`** medio, **16/16 celle `> 60%`** (Autunno `90,5%`, Inverno `89,6%`, Lago `89,8%`, Montagna `84,0%`; verifica ad alta potenza su Montagna/Vagabondo, `seed 98000` disgiunto: **`490/720 = 68,1%`** `[64,6–71,4%]`, combinato `556/828 = 67,1%` `[63,9–70,3%]`).
- **Colli di bottiglia dimostrati dal fattoriale 2×2**:
  1. **Ricerca 1-ply con `TuberAi Hard` nel nostro seggio (`T4.5`)**: aiuta fortemente Aquile (`+24,0` / `+16,7 pt`) e scopre vittorie in Coalizione del Vagabondo (`0 → 7` su entrambe le reti), ma su Marchesa e Alleanza scavalca le mosse migliori di `PolicyV2` (`−8,3 pt` su ciascuna). Va rivista usando la rete o `λ·V_ppo + (1−λ)·rollout` nel nostro seggio.
  2. **Vagabondo di `PolicyV2` live (`42/96` vs `53/96` di `T4.10 v4` senza ricerca, `−11,5 pt`)**: unica fazione dove offline (`+8,0 pt` su `72`g, `+4,3 pt` rispetto al `47,1%` vero di `v4` su `360`g) e live vanno in senso opposto (`z = 2,72`). Non dipende da `sync_errors` (`0` partite con `sync ≥ 6` per `v2_0` vs `2` per `t_0`); `10` delle `11` partite di scarto sono contro `Easy`/`Medium` (`−5`/`−5`, su `Hard` `15` vs `16/32`), soprattutto su `Arbiter`, `Ranger`, `Tinker` e `Adventurer`.
  3. **Ordine del mazzo post-shuffle nel replay (`T4.10`)**: `088af094` è lo stesso caso di `25b2a0ba` (`36b2662` ha corretto lo specchio live ma non ancora il replay offline).
  4. **Hard sulle 3 nuove mappe**: resta da misurare `Hard` su Inverno, Lago e Montagna (`128`g/mappa).
  5. **Diff Lago `aa82b08e` (`vagabond.rs:841`)**: ha ragione il motore per la **Law M.3.5** (*"If pieces of multiple factions move at the same time, each of their players draws a card"*); `vagabond.rs` non va cambiato (al massimo opzione digitale solo per specchio/replay come `d29c348`).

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
| **`T4.10` specialisti (stesso ponte)** | **08/12** | **3 specialisti `v1+T4.10` + ricerca `auto/hard`** | **70,3%** | **78,9%** | **68,0%** | **70,6%** | **72,4%** | **99,1%** |
| **`T4.10` specialisti (senza ricerca)** | 08/12 | 3 specialisti `v1+T4.10`, `--search-rollouts 0` | 69,5% | 60,9% | 54,7% | 61,7% | 61,7% | 99,2% |
| **`T4.4` `PolicyV2(192)` (con ricerca)** | 08/12 | 1 rete 4-mappe `v2(192)` + ricerca `auto/hard` | 71,9% | 71,9% | 64,1% | 67,4% | 69,3% | 99,2% |
| **`T4.4` `PolicyV2(192)` (senza ricerca)** | 08/12 | 1 rete 4-mappe `v2(192)`, `--search-rollouts 0` | 72,7% | 64,1% | 62,5% | 66,4% | 66,4% | 99,2% |

*(Le colonne Easy/Medium/Hard riportano `did_win`; i quattro run del 08/12 girano esattamente sullo stesso ponte `T4.10` `9fb50f3` + `ca189bc` e sugli stessi 384 semi `10000`.)*

#### Esperimento fattoriale 2×2 su Autunno (`384` partite, `seed 10000`, `did_win`, stesso ponte)

| Modello | Con ricerca (`auto/hard`) | Senza ricerca (`rollouts=0`) | Effetto della ricerca |
|---|---:|---:|---:|
| **Specialisti `v1+T4.10`** | **`278` (`72,4%`)** | `237` (`61,7%`) | **`+10,7 pt` (`z=+3,27, p=0,001`)** |
| **`PolicyV2(192)` 4 mappe** | `266` (`69,3%`) | **`255` (`66,4%`)** | `+2,9 pt` (`z=+0,91`) |
| **`PolicyV2 − Specialisti`** | `−3,1 pt` (`z=−1,07, p=0,285`) | **`+4,7 pt` (`z=+1,45`)** | interazione `+7,8 pt` (`z=+1,78, p≈0,08`) |

| Fazione (su `96`g) | Specialisti con ricerca | Specialisti senza | `PolicyV2` con ricerca | `PolicyV2` senza | Note |
|---|---:|---:|---:|---:|---|
| **Marchesa** | `67` (`69,8%`) | `65` (`67,7%`) | `72` (`75,0%`) | **`80` (`83,3%`)** | senza ricerca `+15,6 pt` (`z=+2,61`), coincide con offline (`+14,2`); la ricerca toglie `−8,3 pt` a `v2` |
| **Aquile** | **`84` (`87,5%`)** | `61` (`63,5%`) | `78` (`81,2%`) | `62` (`64,6%`) | la ricerca aiuta entrambe (`+24,0` e `+16,7 pt`, `z=3,78` e `2,60`) |
| **Alleanza** | `66` (`68,8%`) | `58` (`60,4%`) | `63` (`65,6%`) | **`71` (`74,0%`)** | senza ricerca `+13,5 pt` (`z=+2,14`); la ricerca toglie `−8,3 pt` a `v2` (con Marchesa `z=−1,94`) |
| **Vagabondo** | **`61` (`63,5%`)** | `53` (`55,2%`) | `53` (`55,2%`) | `42` (`43,8%`) | unica fazione peggiore anche senza ricerca (`−11,5 pt`, `z` disaccordo offline `2,72`); la ricerca aggiunge `7` Coalizioni (`0 → 7`) a entrambe le reti |

*(Su `Easy` la ricerca non cambia nulla per nessuna delle due reti: `70,3%` vs `69,5%` per gli specialisti, `71,9%` vs `72,7%` per `PolicyV2`. Con la sola `PolicyV2` attivando la ricerca solo su Aquile e Vagabondo, su questi stessi dati si otterrebbe `282/384 = 73,4%`, stima ottimistica da confermare su `seed 20000`.)*

#### Benchmark live sulle 4 mappe contro `Medium` (`T4.4`, `128` partite/mappa, `PolicyV2(192)` + ricerca `auto/hard`)

| Mappa (seed) | Partite | Marquise | Eyrie | Alleanza | Vagabondo (`won`/`did`) | **`won` [IC95]** | **`did_win` [IC95]** | Fedeltà | 0-diff (pulite+tronc.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autunno** (`6c`, `10000`) | 128 | 62,5% | 81,2% | 78,1% | 59,4 / 65,6% | **70,3%** `[62–78]` | **71,9%** `[64–79]` | 99,1% | `126+2t/128` |
| **Inverno** (`6d`, `60000`) | 128 | 81,2% | 90,6% | 53,1% | 56,2 / 62,5% | **70,3%** `[62–78]` | **71,9%** `[64–79]` | 99,3% | `126+2t/128` |
| **Lago** (`6d`, `61000`) | 128 | 81,2% | 84,4% | 78,1% | 59,4 / 68,8% | **75,8%** `[68–82]` | **78,1%** `[70–84]` | 99,1% | `124+3t/128` + `1` diff\* |
| **Montagna** (`6d`, `62000`) | 128 | 90,6% | 81,2% | 68,8% | 50,0 / 59,4% | **72,7%** `[64–80]` | **75,0%** `[67–82]` | 99,3% | `127+1t/128` |
| **Totale 4 mappe** | **512** | **78,9%** | **84,4%** | **69,5%** | **56,2 / 64,1%** | **72,3%** | **74,2%** | **99,2%** | **`503+8t/512` + `1` diff** |

*(\* L'unico diff su Lago `aa82b08e` nasce in `vagabond.rs:841`: su movimento Alleato col Traghetto il motore fa pescare sia l'Alleato sia il Vagabondo mentre il gioco digitale fa pescare solo il Vagabondo. **Ha ragione il motore per la Law M.3.5**: "If pieces of multiple factions move at the same time, each of their players draws a card"; `vagabond.rs` resta invariato, al massimo opzione digitale per specchio/replay come `d29c348`. Le differenze fra mappe sono dentro il rumore: rispetto ad Autunno, Lago `+6,2 z=+1,16`, Montagna `+3,1 z=+0,57`, Inverno `0`.)*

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
- **Ponte** (`rl/oracle_bridge.py` + `engine/root-engine/src/replay.rs`): fedeltà passata da `89,8%` (`v15`) a `95,1%` (`T4.9`), poi a **`99,2%`** grazie ai fix di **`T4.10` (`9fb50f3`)** (`c610e9b` Simpatia digitale che elimina le 127 troncature, `7bb8399` meno fallback da `1.481 → 246`, `d4762eb` Arbiter, `f8324b6`, `36b2662`, `0b1a4c8`) e `noRoosts` (`ca189bc`), riducendo i `sync_errors` di 3× (`1.609 → 532`).

## Stato al 08/12

- **Codice.** Branch `feat/t4.4-gnn-policy-v2` (basato su `main` post-merge `T4.10` `9fb50f3`; include `PolicyV2`, `--update-device auto|cpu`, `rl/distill.py`, `rl/tournament.py`, adiacenza a 4 canali `EDGE_CHANNELS = 4` per campione in `root-engine`/`root-py`, `--maps` multi-mappa in `rl/ppo.py`, 27 nuovi template 4p, `--map` in `eval_oracle.py` e supporto `ClosedPath` Law M.4.3 in `rl/oracle_bridge.py`).
- **Agente di riferimento.** Su **Autunno live** la configurazione migliore misurata restano i **3 specialisti `v1 + T4.10` con ricerca `auto/hard`** (`72,4% did_win`, `278/384`). Per l'**agente unico sulle 4 mappe** (Inverno, Lago e Montagna non sono mai stati coperti dagli specialisti) la scelta è **`checkpoints/t44_v2_h192_4maps_3000it/best.pt`** (`PolicyV2`, `hidden=192`, `gnn_rounds=4`), che senza ricerca supera gli specialisti su Autunno (`66,4%` vs `61,7%`) e sulle 4 mappe vs `Medium` fa `74,2% did_win`.
- **Criteri di `PLAN.md`.**
  - `T4.4`, `T4.7`, `T4.9`: **chiusi `[x]`**.
  - `T4.10`: il run `eval_oracle_teachers_bridge_t44_384g` (`72,4% did_win`, Vagabondo `63,5%`, tutti i 9 personaggi ≥ `33,3%`, nessuna fazione sotto `T4.9` oltre il rumore) soddisfa tutte le soglie numeriche; manca solo il fix lato replay per il diff post-shuffle sull'ordine del `deck` (`088af094` / `25b2a0ba`, poiché `36b2662` ha coperto solo lo specchio live).
  - `T4.5`: ricerca al tavolo implementata; il fattoriale 2×2 dimostra che la ricerca 1-ply con `TuberAi Hard` nel nostro seggio frena Marchesa e Alleanza di `PolicyV2` (`−8,3 pt` ciascuna); priorità a rollout con la rete / `λ·V_ppo + (1−λ)·rollout` e poi calibrazione dei 3 livelli (`Base`/`Intermedio`/`Esperto`) separati da ≥ 200 Elo.
  - `T4.8`: BC già in produzione, manca il confronto formale 3-seed PPO-da-BC vs PPO-da-zero.

## Problemi aperti e prossimi passi (in ordine di priorità)

1. **Ricerca di seconda generazione (`T4.5`).**
   - Sostituire `TuberAi Hard` nel nostro seggio con la rete o con una valutazione mista `λ·V_ppo(s) + (1−λ)·rollout` (e/o ricerca selettiva per fazione): il fattoriale 2×2 dimostra che la ricerca attuale toglie `−8,3 pt` a Marchesa e Alleanza di `PolicyV2` mentre porta `+16,7–24,0 pt` ad Aquile e `+7` Coalizioni al Vagabondo.
   - Calibrare e misurare in Elo almeno 3 livelli (`Base`, `Intermedio`, `Esperto`) separati di ≥ 200 Elo.
2. **Conferma `--search-factions` su `seed 20000` (diagnostica `T4.5`) e `Hard` sulle 3 nuove mappe.**
   - Aggiungere `--search-factions` in `eval_oracle.py` per confermare su seed disgiunti (`20000`) se `PolicyV2` con ricerca solo su `eyrie,vagabond` conferma il `~73%` stimato; misurare anche `Hard` su Inverno, Lago e Montagna (`128`g/mappa).
3. **Analisi Vagabondo `PolicyV2` e chiusura `T4.10` (`088af094`/`25b2a0ba`).**
   - Capire perché il Vagabondo di `PolicyV2` perde `−11,5 pt` live senza ricerca (`42` vs `53/96`, soprattutto contro `Easy`/`Medium` e su `Arbiter`/`Ranger`/`Tinker`/`Adventurer`) nonostante `0` partite con `sync ≥ 6`.
   - Portare lato replay il riallineamento del `deck` post-shuffle (`36b2662` è solo nello specchio live) per eliminare `088af094`/`25b2a0ba` e chiudere `T4.10` a `0` diff.
4. **Opzione digitale opzionale per il diff Lago `aa82b08e` (solo specchio/replay).**
   - `vagabond.rs:841` rispetta la Law M.3.5 e non va cambiato; valutare un flag digitale solo per specchio/replay (stile `d29c348`) se ricapitasse.
5. **Nuove fazioni (`T3.9–T3.12`)** o **Visione (`T5.1–T5.3`)**.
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
