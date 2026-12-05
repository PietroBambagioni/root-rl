# Agente RL per Root: cosa abbiamo provato e a che punto siamo

Aggiornato al 06/12/2026, notte. Il dettaglio di ogni task e i criteri di chiusura sono in `PLAN.md`;
qui c'è il filo del lavoro su M4 (allenamento e valutazione dell'agente) e lo stato a fine giornata.

## In breve

- Il miglior agente misurato è `ppo_bc20k_5000it_tuber_seed1/best.pt` con la ricerca al tavolo:
  **43,2%** di vittorie contro tre IA del gioco digitale (Easy 46,1%, Medium 46,1%, Hard 37,5%;
  benchmark v15, 384 partite). La stessa ricetta allenata per 2500 iterazioni faceva 39,1% (v14):
  +4 punti, al limite del rumore. A quattro giocatori la parità è il 25%.
- Il motore Rust e il gioco digitale coincidono su tutte le 3867 partite registrate dal ponte
  fino alla v14. La v15 ha una differenza nuova (`25c59342`, l'ordine fra Oltraggio e Ospedale da
  campo), più `ca93124f` dalla prima partenza a 4 bottle.
- Il collo di bottiglia è il trasferimento: quello che la rete guadagna nel motore contro TuberAi
  arriva al gioco solo in parte, fra un quarto e metà. La causa principale è il modello
  dell'avversario: TuberAi coincide con l'IA del gioco sul 70–75% delle decisioni (Marquise 56–62%).
  Per fazione il motore non predice il gioco: nella v15 il Vagabondo vince l'84% contro TuberAi nel
  motore e il 19% contro le IA del gioco.

## Come misuriamo

1. **Nel motore, contro avversari scriptati.** `Greedy` (1-ply più rollout di turno,
   `rl/baselines.py`) e `TuberAi` (`engine/root-ai`), la nostra riscrittura in Rust delle euristiche
   dell'IA del gioco (`tuber-canis`) con i livelli Easy, Medium e Hard. Il training valuta la rete
   ogni 25 iterazioni contro Greedy e contro TuberAi Hard negli altri tre seggi.
2. **Nel gioco digitale, tramite il ponte** (T4.7, `tools/oracle/eval_oracle.py`). La rete gioca un seggio
   dentro il gioco vero (mod `oracle/RootOracle` nelle bottle CrossOver) contro tre IA ufficiali:
   128 partite per livello, fazioni e seggi ruotati, semi delle radure casuali, 384 partite in tutto.
   Con 8 bottle ci vuole circa un'ora (70 minuti con 4). Lo specchio `root_rs.OracleMirror` tiene il
   motore allineato al gioco per tradurre le mosse della rete.
3. **Fedeltà fra motore e gioco.** Ogni partita del ponte si rigioca nel motore
   (`root_rs.replay_samples`). Una *differenza* è uno stato del gioco che il motore non sa
   raggiungere, quindi una regola implementata in modo diverso. La *fedeltà della policy* è invece
   la quota di decisioni in cui il ponte gioca proprio la mossa scelta dalla rete; il resto sono
   ripieghi.

Con 384 partite l'intervallo al 95% è di ±4–5 punti, e due seed della stessa ricetta (v12 e v13a)
distano 4 punti: fra due benchmark, differenze sotto i 4–5 punti sono rumore.

## Cosa abbiamo provato

### Allenamento

| Cosa | Esito |
|---|---|
| PPO in self-play con league PFSP (T4.2–T4.3) | Funziona: Marquise ed Eyrie battono Greedy oltre l'80%, la curva Elo cresce in modo monotono (Spearman 0,97–0,99 su 3 seed) |
| Reti o teste separate per fazione, vantaggi normalizzati per fazione (T4.6) | Con 4 fazioni contro Greedy: rete condivisa 74,3%, tronco con teste separate 65,3%, reti separate 63,3%. Separare toglie dati più di quanta interferenza elimini; resta la rete condivisa |
| PPO a 4 fazioni (Marquise, Eyrie, Alleanza, Vagabondo) | Contro 3 Greedy dopo 1000 iterazioni: Marquise 80%, Eyrie 43%, Alleanza 90%, Vagabondo 84% |
| Behavioral Cloning dalle partite dell'IA Hard registrate in headless (T4.8, `bc_4p_hard/bc_20000g`) | La sola BC fa 14,8% contro le IA del gioco, il PPO partito dalla BC (`ppo_bc20k_2500it_seed1`) circa il doppio (27,1% di media su v9–v11). Tutte le run successive partono dalla BC, con un'ancora KL verso di lei e il clone BC come avversario fisso della league |
| Ricompensa in Coalizione −1/(N−k) agli sconfitti, così resta a somma zero (T4.4) | 32,0% (v12) e 28,1% (v13a, secondo seed) contro il 27,1% di prima: segno positivo ma dentro il rumore. Tenuta perché è la ricompensa corretta |
| TuberAi Hard come avversario in metà delle partite di league, `best.pt` scelto contro TuberAi (`ppo_bc20k_2500it_tuber_seed1`) | **35,2%** nel gioco (v13b), il salto più grande senza ricerca: Easy 41,4%, Medium 37,5%, Hard ferma al 26,6% |
| Training più lungo: stessa ricetta, 5000 iterazioni (`ppo_bc20k_5000it_tuber_seed1`) | Nel motore contro TuberAi 0,627 contro 0,572 (media delle ultime 500 iterazioni), quasi tutto dall'Alleanza (+16 punti). Il plateau della run da 2500 dipendeva dal learning rate che scende linearmente a zero, non da una convergenza. Nel gioco 43,2% contro 39,1% (v15 contro v14, entrambe con la ricerca): +4 punti, al limite del rumore. Per fazione: Eyrie +22, Alleanza +11, Marquise −5, Vagabondo −11 |
| DAgger | Mai usato; c'è solo la guida (`docs/study/guida_dagger.pdf`, solo in locale). Per l'agente non serve, perché ha come tetto l'esperto e la rete gioca già almeno alla pari con l'IA Hard. Può servire per il modello dell'avversario (vedi i prossimi passi) |

### Ricerca al tavolo (T4.5)

`rl/search.py` e `engine/root-ai/src/search.rs`. Per le prime 4 mosse della rete si giocano 32
partite fino in fondo con TuberAi Hard in tutti i seggi, su mondi campionati in modo compatibile con
quello che vede chi decide (`GameState::determinize`). La mossa della rete cambia solo se un'altra
vince più di 0,1 di quota.

- **Nel motore, contro 3 TuberAi Hard:** rete sola 60,8%, ricerca senza soglia 66,2% (il Vagabondo
  perdeva 20 punti per scarti di 2 mondi su 32), con soglia 0,1 **78,1%**.
- **Nel gioco (v14):** 39,1% contro il 35,2% della stessa rete senza ricerca. Hard sale di 10 punti,
  Easy e Medium restano fermi: il guadagno passa dove gli avversari somigliano al modello dei rollout.
- **Costo:** circa 19 s di ricerca per partita.

### Benchmark contro le IA del gioco

| Run | Data | Agente | Easy | Medium | Hard | Totale |
|---|---|---|---|---|---|---|
| v7 | 02/12 | `ppo_bc20k_2500it_seed1` | 39,1% | 27,3% | 22,8% | 29,8% |
| v8 | 03/12 | stesso | 27,3% | 25,0% | 15,6% | 22,7% |
| v9 | 03/12 | stesso, ponte con piano residuo | 35,9% | 25,0% | 22,7% | 27,9% |
| v10 | 03/12 | stesso, motore corretto | 28,1% | 34,4% | 20,3% | 27,6% |
| v10 BC | 03/12 | sola BC `bc_20000g` | 21,1% | 14,8% | 8,6% | 14,8% |
| v11 | 04/12 | stesso di v10 | 33,6% | 20,3% | 23,4% | 25,8% |
| v12 | 04/12 | Coalizione −1/(N−k), seed 1 | 37,5% | 33,6% | 25,0% | 32,0% |
| v13a | 05/12 | Coalizione −1/(N−k), seed 2 | 29,7% | 29,7% | 25,0% | 28,1% |
| v13b | 05/12 | league con TuberAi | 41,4% | 37,5% | 26,6% | 35,2% |
| v14 | 05/12 | v13b più ricerca | 41,4% | 39,1% | 36,7% | 39,1% |
| v15 | 05/12 | 5000 iterazioni più ricerca | 46,1% | 46,1% | 37,5% | **43,2%** |

v7–v11 usano lo stesso checkpoint: la loro dispersione (22,7–29,8%) dà un'idea del rumore fra un
benchmark e l'altro.

Per fazione la v15 si muove molto più che in totale (tutti i livelli, 96 partite a fazione):
Marquise 46,9% → 41,7%, Eyrie 35,4% → 57,3%, Alleanza 43,8% → 55,2%, Vagabondo 30,2% → 18,8%
(contro Hard 2 partite su 32). Nel motore contro TuberAi gli stessi due checkpoint fanno Marquise
39% → 51%, Eyrie 61% → 57%, Alleanza 68% → 79%, Vagabondo 83% → 84%: le variazioni nel motore non
anticipano quelle nel gioco.

### Fedeltà del motore

È stato il lavoro più lungo di questi giorni (T4.7). Ogni benchmark ha fatto emergere differenze fra
le nostre regole e il gioco, corrette una per una con un test e la sezione della Law: 16 nella v6,
poi da 0 a 4 per benchmark. Le ultime, del 05/12:

- un'officina già usata nel turno viene distrutta per prima (Law 4.1.1 e 4.3.6);
- i punti di chi ha un Dominio attivo non si confrontano più: il gioco li tiene e li cala nel
  Tumulto, mentre per la Law 3.3.1 non contano;
- la vittoria per Dominio si controlla prima della Banca della tana a inizio Alba (Law 1.1.3).

Dove il gioco si discosta dalla Law (punti Simpatia dell'Alleanza, Arbitro, Carismatico, Ostilità
istigata e altri casi) il replay si tronca invece di copiare il gioco.

## Stato al 06/12

- **Codice.** Tutto su `main`: ponte, ricerca, root-ai, correzioni del motore e report di audit.
  Dal 05/12 sera `tools/` e `tests/` sono divisi per area e gli script di analisi delle differenze
  stanno in `tools/oracle/`. Resta solo il worktree principale. Non è stato fatto push.
- **Agenti.** Il migliore misurato è `checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt`
  (iterazione 4550) con la ricerca: 43,2% nella v15. Segue `ppo_bc20k_2500it_tuber_seed1/best.pt`
  con il 39,1% della v14. Il `best.pt` è il massimo fra 200 valutazioni rumorose nel motore (100
  nella run da 2500), quindi il suo numero contro TuberAi è ottimista; il benchmark nel gioco non
  ha questo difetto.
- **Fedeltà.** 0 differenze sulle 3867 partite rigiocate fino alla v14. La v15 ne ha una,
  `25c59342`: l'Eyrie gioca il Favore dei Topi e in radura 8 toglie Simpatia, Base e 3 guerrieri
  della Marquise. Il gioco risolve prima l'Oltraggio e poi l'Ospedale da campo, il motore il
  contrario, perché `remove_enemy_pieces` mette l'Ospedale in pila sopra l'Oltraggio. Lo stato
  finale è lo stesso, ma il punto di controllo preso alla domanda dell'Ospedale il motore lo
  raggiunge solo rinunciando all'Ospedale. Per la Law 1.1.3 l'ordine lo sceglie chi è di turno,
  quindi seguire il gioco è lecito. Resta aperta `ca93124f`, dalla prima partenza a 4 bottle
  della v15: al seq 9454 il gioco concede alla Marquise (IA Medium) ancora una Marcia dopo
  Battaglia e Reclutamento, mentre il motore crede che abbia finito le azioni. Va capito se dipende
  dal percorso scelto dalla ricerca del replay, che non confronta le azioni rimaste, o da una
  regola: nella battaglia c'erano un'imboscata e l'Ospedale da campo.
- **Ponte.** I ripieghi sono il 10,2% delle decisioni nella v15 e il 10,6% nella v14 al netto degli
  stalli; il 93% di fedeltà riportato per la v14 era gonfiato dalle decisioni in ciclo delle sue 8
  partite in stallo. Gli stalli sono rari (1 nella v15) e vengono dal gioco, per esempio l'IA
  Vagabondo che resta in ciclo sull'Aiuto con l'opzione Annulla (`f611d0e7`). Lo specchio live
  perde l'aggancio 2–3 volte a partita (940 errori di sincronizzazione in 290 partite su 384) anche
  su partite che il replay offline rigioca per intero, e si riaggancia al punto successivo.
- **Criteri di PLAN.** Il criterio di T4.4 "> 35% contro Medium" è raggiunto su Autunno (37,5% senza
  ricerca, 46,1% con la ricerca nella v15), ma mancano le altre 3 mappe. T4.5 è a metà: c'è la ricerca, mancano i livelli
  di forza misurati in Elo. La riga di T4.8 non è chiusa: manca il confronto formale fra PPO da BC e
  PPO da zero sugli stessi 3 seed.
- **Branch non portati su main.** `fix/t4.4-per-sample-adjacency` (vedi sotto); `feat/t4.6` di
  Gemini, superato da `feat/t4.6-faction-split`; `fix/t4.4-zero-sum-coalition-reward`, il cui
  contenuto è già su main.

## Problemi aperti e prossimi passi

1. **Fedeltà di TuberAi.** È la leva che vale di più: TuberAi è l'avversario del training e il modello
   dei rollout della ricerca, quindi ogni punto di accordo con l'IA del gioco migliora entrambi. Si
   parte dalla Marquise (56–62%), misurando con `engine/root-ai/src/agreement.rs` sui log del ponte.
2. **Clone neurale dell'IA Hard.** La rete BC concorda con l'IA del gioco più di TuberAi (79–87%). I
   circa 3.840 log del ponte (circa 1.280 contro Hard) contengono le mosse dell'IA vera negli stati che
   nascono contro la nostra rete: esportarli e riaddestrare il clone equivale a un primo giro di
   DAgger per l'avversario. Prima conviene una misura: l'accordo del clone sui seggi IA dei log del
   ponte, confrontato con quello sulle partite IA contro IA.
3. **Differenze della v15.** Per `25c59342` la correzione è chiara: in `remove_enemy_pieces`
   (Favori e Terra bruciata del Furfante, Law V.6.2) le reazioni ai guerrieri tolti vanno in pila
   sotto quelle a Simpatia e Basi. `ca93124f` è ancora da analizzare.
4. **Vagabondo.** Nel motore vince l'84% contro TuberAi, nel gioco il 19% (v15; 30% nella v14) e
   contro Hard 2 partite su 32. È il divario di trasferimento più grande. Non dipende da più ripieghi
   del ponte (12% sia nella v14 sia nella v15): va capito da dove viene prima di allenare ancora.
5. **Multi-mappa (T4.4).** Il branch `fix/t4.4-per-sample-adjacency` passa alla rete l'adiacenza di
   ogni campione; serve quando i sentieri si aprono a metà partita (Law M.4.3) e quando nello stesso
   batch ci sono più mappe. Non è su main perché cambia la firma della rete usata da ponte e ricerca,
   quindi va adattato.
6. **Training ancora più lungo.** La curva della run da 5000 sale fino a circa 4750 iterazioni, ma
   nel gioco la v15 guadagna solo 4 punti, al limite del rumore, e per fazione le variazioni nel
   gioco non seguono quelle nel motore. Da solo non è la priorità: prima vengono la fedeltà di
   TuberAi (punto 1) e il divario del Vagabondo (punto 4).

## Dove sono le cose

- Piano e criteri: `PLAN.md`, righe T4.x.
- Training: `rl/ppo.py` (`Config` contiene tutti i flag). Avanzamento dei job lunghi:
  `uv run python tools/training/progress.py`.
- Benchmark: `tools/oracle/eval_oracle.py`; i risultati sono in `checkpoints/eval_oracle_*`
  (`summary.json`, `report.html` e, con `--keep-logs`, i log in `raw_logs/`).
- Ricerca: `rl/search.py`, `engine/root-ai/src/search.rs`.
- TuberAi: `engine/root-ai/`.
- Solo in locale: `checkpoints/`, `extracted/` (log dell'oracolo e dataset BC), `docs/study/` (guide
  a PPO e DAgger).
- Analisi delle differenze, con K l'indice del punto di controllo nell'errore del replay:
  `tools/oracle/replay_corpus.py` rigioca un corpus di log e riassume errori e troncature,
  `tools/oracle/replay_diff.py` mostra cosa cambia fra i punti K-1 e K con i messaggi in mezzo,
  `tools/oracle/mirror_probe.py` mostra le azioni legali del motore prima del punto K.

Comando della run `ppo_bc20k_2500it_tuber_seed1`; quella da 5000 cambia solo `--iterations` e
`--out`:

```bash
uv run python -m rl.ppo --factions marquise,eyrie,alliance,vagabond --random-suits \
  --iterations 2500 --lr 0.00015 --eval-every 25 --seed 1 --save-every 100 --faction-adv-norm \
  --init-from checkpoints/bc_4p_hard/bc_20000g/bc_best.pt --critic-warmup 20 --kl-coef 0.05 \
  --bc-opponent --threads 4 --tuber-opponent hard --tuber-share 0.5 \
  --out checkpoints/ppo_bc20k_2500it_tuber_seed1
```

Benchmark con la ricerca, come v14 e v15:

```bash
caffeinate -i uv run python tools/oracle/eval_oracle.py --checkpoint <checkpoint> --games-per-level 128 \
  --bottles 8 --random-suits --keep-logs --out checkpoints/eval_oracle_<nome> \
  --search-rollouts 32 --search-top-k 4
```
