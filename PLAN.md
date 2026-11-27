# Root RL Agent — Piano di implementazione (v2, 2026-11-26)

> Chi esegue i task (umano, Claude, Gemini…) legge prima `AGENTS.md`.
> Ogni task ha un ID, i file da toccare e un criterio **"fatto quando"** verificabile.
> Colonna **Gemini**: ✅ = delegabile seguendo le istruzioni; ⚠️ = solo con revisione; ❌ = no.

---

## 1. Obiettivo

Un agente RL che **gioca o consiglia** a Root, con pezzi fisici sul tavolo. La fotocamera
(iPhone) inquadra la partita, il **computer** ricostruisce lo stato e suggerisce **una mossa
alla volta**. Qualcuno muove i pezzi. Più livelli di forza (base, esperto…).

**Ambito delle regole:** le 10 fazioni del gioco digitale (Marchesa, Aquile, Alleanza,
Vagabondo, Lucertole, Compagnia del Fiume, Ducato, Corvi, Centurie, Custodi), più Hirelings
e Landmarks, da 2 a 5 giocatori. **Esclusi** Lilypad Diaspora, Twilight Council e Knaves
(sono nella Law di ottobre 2025 ma non nel gioco digitale).

## 2. Architettura

```
                ┌──────────────────────── TRAINING (Mac M4 Pro) ────────────────────────┐
 Law of Root ─► │ engine/ (Rust)  ◄── confronto ──  oracle/ (mod nel gioco ufficiale)    │
 (PDF)          │   GameState, legal_actions,        registra partite IA-vs-IA in JSONL   │
                │   apply, clone, chance nodes                                             │
                │      │ PyO3                                                              │
                │      ▼                                                                   │
                │ rl/ (Python, PyTorch): PPO self-play + league ─► checkpoint per livello  │
                └──────────────────────────────────────────────────────────────────────────┘
                ┌──────────────────────── AL TAVOLO ─────────────────────────────────────┐
 iPhone video ─►│ vision/: mappa → pezzi per radura → carte ─► stato ─► conferma utente  │
                │      ▼                                                                  │
                │ engine (validazione) + policy ─► "muovi 3 gatti da Volpe-5 a Topo-2"    │
                └──────────────────────────────────────────────────────────────────────────┘
```

**Decisioni prese**
- Motore in **Rust**, scritto da noi a partire dalla Law. Il gioco ufficiale serve **come
  oracolo** e come riferimento per le regole ambigue. Non traduciamo il codice decompilato.
- Training **solo sul motore Rust**. Il gioco ufficiale è lento e serve solo a validare.
- RL: **PPO in self-play con action masking e una league** di avversari (opzione A).
- Il calcolo gira sul **computer**. Il telefono fa solo da telecamera.

### 2.1 Cosa sappiamo del gioco digitale (ricognizione T1.1)

| Fatto | Fonte | Conseguenza |
|---|---|---|
| Unity 2022.3.62f2, build **IL2CPP**, metadati **non cifrati** (v31) | `GameAssembly.dll`, `global-metadata.dat` | Abbiamo nomi di classi, metodi e campi (116.720 metodi). I corpi sono codice macchina: per leggerli serve Ghidra |
| **Regole separate dal client**: `tuber-canis` (regole Root) e `Canis` (framework) da una parte, `tuber-client` (grafica) dall'altra | struttura del dump | Possiamo agganciarci al livello delle regole e ignorare la grafica |
| Le regole sono **macchine a stati di abilità** che producono `Action` (es. `MarchAbility`, `OverworkAbility`) | `tuber-canis/tuber/canis/abilities/` | Le azioni sono discrete e registrabili una per una |
| `TuberMatch` ha undo, game log, uno stack di abilità e un thread dedicato (`matchThread`) | `TuberMatch.cs`, `Canis/canis/` | Lo stato della partita è un oggetto unico da esportare |
| RNG proprio, `CanisRandom` | `Canis` | Probabilmente con seed. Ci permette di registrare i lanci di dado e le pescate |
| Azioni serializzabili (`Serialized*Action`, `SerializeGameState`) | `tuber-canis/.../actions/` | Formato pronto per il log dell'oracolo |
| **IA e Clockwork già implementati**: valutatori per fazione e Rootbot da Easy a Nightmare | `tuber-canis/tuber/canis/ai/`, `RootbotDifficultyArchetypes/` | Avversari di valutazione e dati per l'imitation learning, gratis |

### 2.2 Salvataggi del gioco (T1.5)
Percorso nella bottle: `drive_c/users/crossover/AppData/LocalLow/Dire Wolf Digital/Root/savedgames/<gameID>.json`.
Copia locale in `extracted/saves/`.

- `currentState.value.entities`: **stato completo** come albero di entità (`TuberPlaymat` →
  `Board` → `BoardNode_i` (radure e foreste), `BoardPath_i,j`, `Deck`, `Discard`, giocatori…).
  Ogni entità ha `attributes: [{name: <ID numerico>, value}]`.
- `playerStates.<account>.displayActions`: **log degli eventi** (`AttributeModified`,
  `EntityMoved`, `EntityAdded`, `EffectPlayed`, `StartSequence`…). 794 eventi in 11 turni.
- `orderedPlayers`: fazioni, umano/IA, `aiLevel`. Metadati in `_GameMetaData` (mappa, `RandomSuits`).

ID già decodificati: `500000` tipo di nodo, `500001` seme, `500002` indice della radura,
`500003` slot edificabili, `500004` angolo, `500006` vicini, `500016` costo di crafting,
`500017` VP, `500014` oggetti, `500018` tipo di crafting, `500024` tratti della carta,
`500023` dettagli della battaglia (dadi), `500189` nome della mappa.

**Conseguenze**
1. **Dati di mappe e carte dai salvataggi** a inizio partita, senza estrarre asset (gli asset
   servono solo per la visione).
2. **Oracolo più semplice**: la mod (M2) può bastare che chiami la serializzazione dopo ogni
   azione, nello stesso formato.
3. ⚠️ **La mappa Autunno del prototipo è sbagliata**: ha 20 sentieri e 20 slot contro i
   **18 sentieri e 22 slot** del gioco. Il prototipo non va usato come fonte di dati.

### 2.3 Mappe
Tutte e 4 (Autunno, Inverno, Lago, Montagna). Si parte dall'**Autunno per i test**.
L'**addestramento** usa i **semi delle radure casuali** e tutte le mappe, per evitare
l'overfitting su una configurazione. Conseguenza: l'osservazione dev'essere
**indipendente dalla mappa**. Si usa una rete a grafo (GNN) sulle radure al posto del vettore
flat del prototipo.

- **Semi casuali come nodo di caso (`Chance::SetupSuits`)**: su Inverno (`suit: null` nel JSON) e in
  training con `random_suits`, l'assegnazione iniziale dei 12 segnalini seme (4 Volpe, 4 Coniglio,
  4 Topo; Law 5.1.2 / Appendice M) dev'essere un evento casuale esplicito nello stato del motore.
- **Adiacenza dinamica e multi-canale per la GNN**: la matrice di adiacenza non va fissata come
  buffer statico della rete (`Policy`), ma passata nell'osservazione a ogni passo con più canali
  d'arco (`sentiero aperto`, `sentiero chiuso` su Montagna che si apre in partita, `fiume/lago`,
  `adiacenza via foresta`), perché il grafo cambia tra le 4 mappe e durante la partita (Law M.4.2).

**Torre (Montagna) e Traghetto (Lago)**: per regola sono **sempre** presenti, nella posizione
indicata dai JSON (Law M.3.1, M.4.1). **Solo se si giocano i Landmarks** il gruppo può
ignorarli o spostarli (Law A.5). Nel motore: `map_pieces: default | none | custom`, dove
`none` e `custom` sono ammessi solo con i Landmarks attivi.

## 3. Principio chiave del motore: i *chance node*

Il nostro RNG non riprodurrà mai quello del gioco. Per confrontare partita per partita, tutti
gli eventi casuali (dadi, pescate, mescolate) sono **nodi espliciti** nel motore Rust: possono
essere estratti dal RNG con seed oppure **iniettati** da un log. L'oracolo registra gli esiti,
e il nostro motore li riceve in replay. Lo stesso meccanismo serve dopo per MCTS e per la
partita reale, dove i dadi veri li inserisce l'utente o li legge la telecamera.

---

### 3.1 Azioni: micro-decisioni in sequenza (decisione del 26/11/2026)

Una mossa completa si costruisce con **più decisioni piccole**, come fa il gioco digitale:
"quale azione?" → "da quale radura?" → "verso quale radura?" → "quanti guerrieri?".
- A ogni passo il motore espone le **opzioni legali** di quella domanda, e l'agente ne sceglie una.
- Perché: le teste della rete restano piccole, le scelte di radura sono un punteggio per nodo del
  grafo (stessa rete su tutte le mappe e con semi casuali). Alternativa scartata: un'uscita per ogni
  mossa completa, con decine di migliaia di uscite legate a una mappa.
- **Confronto con l'oracolo per proiezione dello stato visibile (non 1:1 sulle domande)**: i
  protocolli delle micro-decisioni del gioco digitale e del nostro motore non sono identici (es.
  selezione parziale nel menu della Marchesa, riordino nel Decreto). Il replay (`tools/oracle_to_replay.py`
  e `engine/root-engine/src/replay.rs`) registra una **proiezione dello stato visibile** a ogni
  decisione dell'oracolo e verifica che nel motore esista una sequenza di micro-decisioni legali che
  porta da una proiezione alla successiva.
- **Prevalenza della Law sull'oracolo**: dove il gioco digitale devia dalla Law (es. fine partita a
  30 VP non immediata contro Law 3.1, rimescolamento pigro degli scarti contro Law 2.1, `Cancel`
  sulle carte Muovi del Decreto contro Law 7.5.2), il motore segue **sempre la Law** e il validatore
  di replay gestisce esplicitamente queste eccezioni note.

---

## 4. Milestone e task

### M0 — Setup ✅
- [x] **T0** Repo, `.gitignore`, uv, prototipo Python congelato in `prototype/`, smoke test.

### M1 — Ricognizione ed estrazione dati
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [x] T1.1 | Dump della struttura con Cpp2IL (`tools/dump_game.sh`) | `extracted/cpp2il-cs/DiffableCs/tuber-canis` esiste | — |
| [x] T1.2 | Indice delle regole: mappa fazione/regola → classi in `tuber-canis` (`docs/code_index.md`, capitoli 1–3, 4–15 e appendici A, H, L, M, V verificati contro il dump Cpp2IL) | Ogni capitolo della Law, dal 4 al 15, ha le sue classi elencate | ✅ |
| [x] T1.3 | `tools/save_reader.py`: dai salvataggi a inizio partita (vedi §2.2) → `data/maps/*.json` (radure, semi, slot, sentieri, fiumi, foreste, rovine) e `data/cards/*.json` (seme, costo, oggetto, VP, tipo) | JSON delle 4 mappe e del mazzo base caricati da un test Python | ⚠️ |
| [x] T1.4 | Verifica dei dati contro la Law (Appendice M) | Test: 12 radure, 4 per seme, slot e sentieri come da salvataggio | ✅ |
| [x] T1.5 | Formato dei salvataggi: **analizzato** (vedi §2.2). Tabella completa ID attributo → nome in `docs/save_format.md` (130 ID osservati nei salvataggi/log + catalogo completo dei 355 attributi di `GameAssembly.dll`) | Tabella in `docs/save_format.md` che copre tutti gli ID presenti nei salvataggi | ⚠️ |

### M2 — Oracolo (mod nel gioco ufficiale)
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [x] T2.1 | Bottle CrossOver dedicata `root-oracle` con il gioco e **BepInEx 6 (IL2CPP)** | Il gioco si avvia e il log di BepInEx mostra il plugin "hello" caricato | ❌ |
| [x] T2.2 | Accelerazione: `Time.timeScale` da config (`BepInEx/config/rootagent.oracle.cfg`) | ×10 verificato a occhio senza rotture; il gioco non reimposta la velocità. Durata di una partita: da misurare in T2.4 | ❌ |
| [x] T2.3 | **Opzione A, dai salvataggi**: `tools/oracle_replay.py` (snapshot + eventi successivi = snapshot seguente) e watcher a 0,2 s | Replay **esatto** su tutti i tratti con azioni delle IA, sulle 4 mappe (test `test_oracle_replay.py`) | ✅ |
| [x] T2.4a | Partite solo IA, **esperimento senza codice**: `isHuman: false` al giocatore umano nel salvataggio | **No.** `TuberCanisMatch.Configure` cerca l'umano locale con `.First(...)`, va in `InvalidOperationException` e `match.start.failure`, poi **il gioco cancella il salvataggio** (backup in `extracted/t24a_backup/`) | ❌ |
| [x] T2.4b | Mod **autoplay** + **partite in serie** + **istanze parallele** (dettagli in `docs/oracle_hooks.md`): tutti i seggi a IA (`AutoplayPatch`), avvio da modello JSON (`AutoStart`, modelli in `oracle/match_templates/`), chiusura dei risultati e partita successiva, intro saltata, una bottle per istanza (`tools/clone_oracle_bottles.sh`, `tools/run_oracle_pool.sh`). **Risultato:** 100 partite Marchesa vs Aquile in 38 min (4 istanze, ×20), 0 interventi, 0 errori della mod. Aquile 89 vittorie su 102 | 100 partite Marchesa vs Aquile senza intervento | ✅ |
| [x] T2.5a | **Opzione B, hook**: trovare dove il motore emette i messaggi verso i client (`Canis/canis/messageRouters`, `networking`). Sono gli stessi messaggi di `displayActions`, ma per **tutti** i giocatori, umano compreso | Documento con classe/metodo e prova (log di 1 messaggio intercettato) | ❌ |
| [x] T2.5b | Logger per partita (`oracle_logs/<gameID>.jsonl`) con **istantanee** dello stato completo del motore (`SerializeGameState(Match.Playmat, …).GetState()`) prima di ogni `PlayerTurn` e di `GameResults`; `tools/oracle_replay.py --log` le verifica. **Risultato:** partita intera (20 istantanee) ricostruita senza differenze; **convalida su 100 partite: 100/100 esatte, 1.755 istantanee** (`extracted/oracle_runs/validation_20261126/`, 1 GB). Nel confronto: lista vuota ≡ attributo assente (il gioco non serializza gli attributi vuoti). Il flusso senza destinatario contiene tutto: mani di tutti i giocatori e ordine del mazzo | Replay di 1 partita intera (setup compreso) dal primo all'ultimo stato senza differenze, con `oracle_replay.py` | ✅ |
| [x] T2.5c | Log delle **decisioni** nello stesso `.jsonl`: richiesta (`TuberMatch.GetPreAIDecisionAction`, per l'umano `Match.SetPlayerSelectionMessage`) e risposta (`MatchThreadV2.ConsumeCounter`), abbinate per `counter`; `oracle_replay.py --log` le verifica (`check_decisions`). Tre tipi: `SelectionWithTargetsRequired`, `IntChoiceRequired`, `ArchetypeCustomChoiceRequired`. **Risultato:** 243/243 decisioni abbinate e legali in 1 partita | In 1 partita ogni risposta ha la sua richiesta (stesso `counter`) e la risposta è tra le opzioni legali | ✅ |

**Limiti dell'opzione A** (motivo dell'opzione B): (1) le azioni dell'**umano** non compaiono
tra gli eventi, quindi di quei tratti si vede solo il prima e il dopo; (2) senza un umano il
gioco non salva, quindi in modalità autoplay serve B; (3) un salvataggio perso spezza la catena.

### M3 — Motore Rust (fazione per fazione)
Struttura: `engine/` workspace Cargo con `root-engine` (regole) e, da T3.5, `root-py` (binding PyO3 via maturin).
Scelta (26/11/2026): **macchina a stati esplicita**. Lo stato è solo dati, quindi `Clone` costa poco e la velocità è massima. L'alternativa scartata era la riesecuzione del turno a ogni decisione, più leggibile ma 10–20 volte più lenta.

| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [x] T3.1 | Scheletro (`engine/root-engine`): `GameState` come **macchina a stati esplicita** (pila di passi, `Pending::Decision`/`Pending::Chance`), mappe e mazzo da JSON, RNG SplitMix64 nello stato, mescolata come nodo di caso (estratta o iniettata), `legal_actions`/`apply`/`resolve_chance`/`clone`, setup Law 5.1.3, turno Law 1.4.1 | `cargo test` verde; partita vuota fino a fine turno | ✅ |
| [x] T3.2 | Regole comuni, una alla volta (pezzi piazzati a mano nei test interni, `src/testutil.rs`): ✅ governo (Law 2.5) e movimento (Law 4.2, micro-decisioni partenza → arrivo → numero); ✅ battaglia (Law 4.3: radura → difensore → imboscata → sventa → dadi come evento casuale; effetti di carte e fazioni rinviati); ✅ crafting e oggetti (Law 4.1: costo per seme, "?" = seme qualsiasi scelto radura per radura, una attivazione per turno, riserva oggetti, niente doppioni; effetti delle singole carte rinviati alle fazioni); ✅ pesca a mazzo vuoto (Law 2.1: rimescolamento immediato degli scarti come evento casuale) e limite di mano (scarto a scelta fino a 5); ✅ vittoria (Law 3.1, a 30 punti immediata, parità in senso orario) e Dominio (Law 3.3: attivazione dal Giorno con ≥ 10 punti, vittoria all'inizio dell'Alba, Dominio scartato disponibile e prendibile; angoli opposti nei dati delle mappe, verificati con l'oracolo) | ≥ 1 test per regola, ognuno con la sezione della Law in commento | ✅ |
| [x] T3.3 | Marchesa (Law 6). Base: ✅ pezzi tipizzati (liste proprietario/tipo, come le entità del gioco), fazioni in `Config` (`Generic` solo per i test), scelta dei pezzi da togliere in battaglia (4.3.6); ✅ setup (6.3: Mastio, guarnigione, edifici iniziali; ordine delle domande come nell'oracolo, rovine occupano uno spazio); ✅ Alba (legno), Giorno a menu unico come nel gioco (crafting prima delle azioni, Battaglia, Marcia, Reclutamento, uccello per azione extra), Sera (pesca + bonus dei reclutatori, scarto a 5); riserve limitate con scelta del giocatore; ✅ Costruzione (tracciati dai dati del gioco, legno dalle radure collegate governate, scelta del legno solo quando conta) e Straordinari; ✅ Ospedali da campo (6.2.3, anche dopo un'imboscata, prima del tiro); ✅ divieto di piazzare nella radura del Mastio (6.2.2); ✅ Straordinari: carta scartata prima della radura, Ospedali da campo a battaglia finita (come nel gioco); ✅ 0 differenze contro l'oracolo (vedi T3.4) | Test delle regole verdi; **0 differenze** contro 100 log dell'oracolo | ⚠️ |
| [x] T3.4 | Aquile (Law 7). ✅ setup (angolo opposto, posatoio + 6, leader e Visir), Signori della Foresta, Disprezzo del commercio, divieto nel Mastio, Alba (Emergenza, Decreto, nuovo posatoio), Giorno (crafting, Decreto per seme, Carismatico, Comandante, Despota una volta per battaglia), Tumulto (punti minimo 0, Nuova covata), Sera; 200 partite casuali Marquise–Eyrie senza errori; ✅ replay dei log nel motore: `tools/oracle_to_replay.py` registra lo stato visibile a ogni decisione dell'oracolo, `replay.rs` cerca le azioni tra un punto e il successivo (test `--ignored oracle`); ✅ effetti del mazzo base (Armerie, Genieri, Tattiche brutali, Pattuglia, Esattore, Banca della tana, Covo di comando, Calzolaio, Pretesa reale, Imboscata ai viandanti; menu delle abilità fra le carte del Decreto come nel gioco); ✅ **0 differenze su 105 partite Marquise–Eyrie** (26 nov 2026). Dove il gioco si allontana dalla Law il motore segue la Law (decisione dell'utente): fine a 30 punti immediata (3.1, il replay accetta lo stesso vincitore), rimescolamento appena il mazzo è vuoto (2.1) e niente Cancel dell'Eyrie sulle carte Muovi (7.5.2); per questi due il replay si tronca (9 partite su 105) | come sopra | ⚠️ |
| [x] T3.5 | Binding Python + env PettingZoo; il prototipo viene sostituito. ✅ codifica in `root-engine/src/encoding.rs` (spazio piatto di 119 azioni con maschera: bottoni per tipo, copie di una carta con lo stesso indice, giocatori relativi; osservazione 12 radure × 49 più 565 globali dal seggio di chi osserva, senza mani altrui né ordine del mazzo); ✅ binding `engine/root-py` (PyO3 + maturin, modulo `root_rs`, compilato da `uv sync`); ✅ env AEC `rl/env.py` (passa `api_test` di PettingZoo; +1/−1 a fine partita); ✅ 231k passi/s sul binding, 165k con le osservazioni (`tools/bench_env.py`). Il prototipo resta in `prototype/` solo come riferimento | Smoke test equivalente a `tests/test_prototype_smoke.py` sul motore Rust; ≥ 30k step/s/core | ⚠️ |
| [ ] T3.6+ | Alleanza → Vagabondo → Lucertole e Fiume → Ducato e Corvi → Centurie e Custodi → Hirelings, Landmarks e mappe (inclusi fiumi, foreste, sentieri chiusi in `Map`). ✅ semi casuali (Law A.1: `Config::random_suits`, evento casuale `SuitMarkers` prima del setup, sempre attivo sulle mappe senza semi stampati) | Per ogni fazione: test della Law più 0 differenze non spiegate contro l'oracolo | ⚠️ |

### M4 — Reinforcement learning
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [x] T4.1 | Baseline: Random, Greedy e, via ponte socket nella mod `oracle/RootOracle` (hook su `GetPreAIDecisionAction`) o regole Clockwork, IA ufficiali/Rootbot; arena con win-rate per seggio e Elo (`rl/baselines.py`, `rl/arena.py`: Greedy batte Random 97,0% come Marquise e 98,5% come Eyrie su 200 partite/seggio, +649 Elo) | Greedy batte Random > 90% su entrambi i seggi | ✅ |
| [x] T4.2 | PPO MVP Marchesa vs Aquile (GNN sulle radure con matrice d'adiacenza per osservazione, embedding di fazione, maschera, shaping potential-based con bootstrap anche su troncamento `max_decisions`); Autunno con semi casuali. ✅ `rl/ppo.py`: una rete per entrambe le fazioni, GAE lungo le catene di ciascun giocatore, logit delle radure dai nodi della GNN con testa non lineare (con una lineare il contesto globale si cancellava nel softmax); ✅ osservazione Markoviana: i parametri del passo corrente (carta scelta prima della colonna del Decreto, colonna/seme/carte usate, colpi e pezzi residui, dadi) sono osservati, con test di proprietà sugli stati fratelli; ✅ league PFSP per seggio (T4.3); ✅ **contro Greedy dopo 1000 iterazioni (~1 h), semi casuali, 400 partite per seggio: Marquise 100/100/99,8%, Eyrie 83,3/81,0/85,5%** (seed 0/1/2; a 300 iterazioni l'Eyrie si fermava a ~60%: mancava addestramento). Riferimento: Greedy contro Greedy, Marquise 82% / Eyrie 18%. ⏳ adiacenza ancora fissa e una sola mappa (le 4 mappe dopo T3.6); la Marquise gioca sempre per prima (ordine di turno da alternare) | Batte Greedy > 60% su entrambi i seggi, su 3 seed, **anche con semi casuali** | ⚠️ |
| [~] T4.3 | League (snapshot passati + bot fissi + warm-start opzionale con Behavioral Cloning dai log dell'oracolo), logging TensorBoard. ✅ pool con Random, Greedy e snapshot ogni 10 iterazioni; PFSP per seggio (peso p(1−p) sul win-rate del learner, più partite al seggio in ritardo), quota fissa del 25% ai bot, esce lo snapshot inutile a entrambi i seggi, `best.pt` su seed disgiunti; ✅ `metrics.jsonl` + partite registrate + viewer HTML (`tools/train_viewer.py`) al posto di TensorBoard; ⏳ Elo | Elo monotono su 3 seed | ⚠️ |
| [ ] T4.4 | Estensione a più fazioni e 3–5 giocatori (reward basato sul piazzamento) | Batte i Rootbot "Normal" in partite a 4 | ⚠️ |
| [ ] T4.5 | Livelli: base, esperto, ecc. (checkpoint a Elo diversi e temperatura) | Elo dei livelli separati di almeno 200 punti | ✅ |

### M5 — Visione
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [~] T5.1 | Registrazione della mappa: omografia della plancia (keypoint o marker) da video tenuto in mano (`vision/board.py`, DLT + RANSAC + LM + raffinamento NCC sub-pixel, coordinate radure calibrate sulle immagini delle 4 plance). ✅ errore < 0,06% sulle immagini delle plance (render del PDF print-and-play) e < 0,4% su video sintetici con occlusioni; ⏳ da validare su riprese reali da iPhone | Ogni radura localizzata con errore < 2% della larghezza della plancia | ⚠️ |
| [~] T5.2 | Dataset: immagini sintetiche dai modelli 3D del gioco più foto reali annotate. ✅ parte sintetica (`vision/dataset.py`, `tools/build_vision_dataset.py`: 27/27 mesh 3D dai bundle Unity + pezzi da tavolo, 2.200 immagini in `extracted/vision_dataset/` con label YOLO e conteggi per radura); ⏳ foto reali annotate da iPhone (le immagini "reali" di ora sono render del PDF print-and-play) | Dataset ≥ 2k immagini reali + sintetiche | ✅ |
| [ ] T5.3 | Rilevamento dei pezzi (YOLO): guerrieri, edifici e segnalini per fazione, con conteggio per radura | mAP@0.5 > 0.9 su un test set reale | ⚠️ |
| [ ] T5.4 | Riconoscimento delle carte (mano del giocatore assistito, scarti pubblici e carte persistenti/Decreto) | Accuratezza > 98% | ⚠️ |
| [ ] T5.5 | Calibrazione setup (lettura dei 12 segnalini seme a inizio partita prima che i pezzi li coprano), aggregazione su più frame e stato finale validato dal motore (stato illegale o transizione incoerente col turno precedente → chiede conferma) | 20 posizioni reali ricostruite senza errori dopo conferma | ⚠️ |
| [ ] T5.6 | Estensione ai pezzi stampati in 3D (ulteriore dataset e fine-tuning) | come T5.3, con i pezzi stampati | ✅ |

### M6 — Applicazione
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [ ] T6.1 | App desktop (Mac): iPhone come webcam via **Continuity Camera**, quindi senza scrivere un'app iOS nella prima versione | Mostra la mossa consigliata su una partita reale | ⚠️ |
| [ ] T6.2 | Dialogo per eventi e informazioni non visibili dalla plancia: propria mano (se non inquadrata), conteggio carte avversarie ed eventuali carte viste (es. Oltraggio/Stand and Deliver — le mani altrui restano ignote anche all'utente, Law 1.2.1), dadi, conferme | Partita completa giocata con l'assistente | ⚠️ |
| [ ] T6.3 | (Opzionale) App iOS nativa collegata al Mac | — | ⚠️ |

**Ordine di lavoro:** M1 → M2 → M3 (Marchesa e Aquile) → M4 MVP. Poi M3 (altre fazioni) e
M5/M6 procedono in parallelo.

---

## 5. Rischi
- **Mod sotto CrossOver/Wine**: BepInEx IL2CPP può non funzionare. Piano B: analisi statica
  (Ghidra) più i salvataggi come oracolo parziale.
- **Bug di regola sfruttati dall'agente**: per questo ci sono i test, l'oracolo e il controllo
  delle partite vinte.
- **Asimmetria**: i win-rate si leggono sempre per seggio e per fazione.
- **Visione su pezzi impilati o coperti**: per questo l'aggregazione su più frame, le foto
  mirate e la conferma dell'utente.
- **Accordo d'uso**: niente gioco online con lo strumento, progetto non pubblico (accordo
  autori/Dire Wolf).
