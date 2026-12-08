# Root RL Agent — Piano di implementazione (v3, 2026-11-27)

> Chi esegue i task (umano, Claude, Gemini…) legge prima `AGENTS.md`.
> Ogni task ha un ID, i file da toccare e un criterio **"fatto quando"** verificabile.
> Colonna **Gemini**: ✅ = delegabile seguendo le istruzioni; ⚠️ = solo con revisione; ❌ = no.

---

## 1. Obiettivo

Un agente RL che **gioca o consiglia** a Root, con pezzi fisici sul tavolo. La fotocamera
(iPhone) inquadra la partita, il **computer** ricostruisce lo stato e suggerisce **una mossa
alla volta**. Qualcuno muove i pezzi. Più livelli di forza (base, esperto…).

**Ambito delle regole:**
- **Fazioni e moduli**: le 10 fazioni del gioco digitale (Marchesa, Aquile, Alleanza, Vagabondo,
  Lucertole, Compagnia del Fiume, Ducato, Corvi, Centurie, Custodi), più Hirelings (Appendice H)
  e Landmarks (Appendice L), da 2 a 5 giocatori.
- **Mazzi e componenti**: mazzo **Base** (`data/cards/base.json`), mazzo **Esuli e Partigiani**
  (`data/cards/exiles.json`), le 15 carte **Missione** del Vagabondo (`data/cards/quests.json`) e
  i 4 oggetti `"R"` sotto le rovine (Law 5.1.4).
- **Setup**: **Standard Setup** (Law 5.1) per ogni fazione man mano che entra in M3, poi
  **Advanced Setup (ADSET)** (Law 5.2 / Appendice A) in T3.12. In entrambi i casi l'**ordine di
  turno** al tavolo è indipendente dall'ordine di setup per lettera (Law 5.1.1 vs 5.1.7) e va
  casualizzato/alternato in addestramento e valutazione.
- **Esclusi**: Lilypad Diaspora, Twilight Council e Knaves (nella Law di ottobre 2025 ma non nel
  gioco digitale), e i **Clockwork Rootbots** (usano un regolamento diverso, *Law of Rootbotics*,
  senza mano di carte: per il confronto esterno usiamo le IA ufficiali del gioco digitale, vedi M4).

## 2. Architettura

```
                ┌──────────────────────── TRAINING (Mac M4 Pro) ────────────────────────┐
 Law of Root ─► │ engine/ (Rust)  ◄── confronto ──  oracle/ (mod nel gioco ufficiale)    │
 (PDF)          │   GameState, legal_actions,        registra partite IA-vs-IA in JSONL   │
                │   apply, clone, chance nodes       + ponte socket verso IA ufficiali    │
                │      │ PyO3                                                              │
                │      ▼                                                                   │
                │ rl/ (Python, PyTorch): PPO self-play + league ─► checkpoint per livello  │
                └──────────────────────────────────────────────────────────────────────────┘
                ┌──────────────────────── AL TAVOLO ─────────────────────────────────────┐
 iPhone video ─►│ vision/: mappa → pezzi per radura → carte ─► tracking col motore       │
                │      ▼                                                                  │
                │ engine + policy (+ ricerca IS-MCTS) ─► "muovi 3 gatti da Volpe-5 a 2"   │
                └──────────────────────────────────────────────────────────────────────────┘
```

**Decisioni prese**
- Motore in **Rust**, a partire dalla Law. Il gioco ufficiale serve **come
  oracolo**, come avversario esterno di benchmark e come riferimento per le regole ambigue.
- Training **solo sul motore Rust**. Il gioco ufficiale è lento e serve a validare e valutare.
- RL: **PPO in self-play con action masking e una league PFSP** di avversari; a tempo d'inferenza
  al tavolo il livello più alto può affiancare una ricerca leggera (**IS-MCTS** sui nodi di caso).
- Il calcolo gira sul **computer**. Il telefono fa solo da telecamera.

### 2.1 Cosa sappiamo del gioco digitale (ricognizione T1.1)

| Fatto | Fonte | Conseguenza |
|---|---|---|
| Unity 2022.3.62f2, build **IL2CPP**, metadati **non cifrati** (v31) | `GameAssembly.dll`, `global-metadata.dat` | Abbiamo nomi di classi, metodi e campi (116.720 metodi). I corpi sono codice macchina: per leggerli serve Ghidra |
| **Regole separate dal client**: `tuber-canis` (regole Root) e `Canis` (framework) da una parte, `tuber-client` (grafica) dall'altra | struttura del dump | Possiamo agganciarci al livello delle regole e ignorare la grafica |
| Le regole sono **macchine a stati di abilità** che producono `Action` (es. `MarchAbility`, `OverworkAbility`) | `tuber-canis/tuber/canis/abilities/` | Le azioni sono discrete e registrabili una per una |
| `TuberMatch` ha undo, game log, uno stack di abilità e un thread dedicato (`matchThread`) | `TuberMatch.cs`, `Canis/canis/` | Lo stato della partita è un oggetto unico da esportare |
| RNG proprio, `CanisRandom` | `Canis` | Con seed: ci permette di registrare i lanci di dado, le mescolate e le pescate |
| Azioni serializzabili (`Serialized*Action`, `SerializeGameState`) | `tuber-canis/.../actions/` | Formato pronto per il log dell'oracolo |
| **IA ufficiali per fazione** (`Easy`, `Medium`, `Hard`) distinte dai **Rootbot Clockwork** | `tuber/canis/ai/evaluators/`, `entities/ai/*AIProfile.cs` vs `RootboticClasses/` | Le IA ufficiali giocano le regole umane della Law → benchmark diretto via `GetPreAIDecisionAction` senza reimplementare Clockwork |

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
`500023` dettagli della battaglia (dadi), `500189` nome della mappa (tabella completa in `docs/save_format.md`).

**Conseguenze**
1. **Dati di mappe e carte dai salvataggi** a inizio partita (`tools/oracle/save_reader.py`), senza estrarre
   asset (gli asset servono solo per la visione). Lo script va esteso anche a `exiles.json` e `quests.json`.
2. **Oracolo più semplice**: la mod (M2) serializza lo stato e le decisioni nello stesso formato.
3. ⚠️ **La mappa Autunno del prototipo è sbagliata**: ha 20 sentieri e 20 slot contro i
   **18 sentieri e 22 slot** del gioco. Il prototipo non va usato come fonte di dati.

### 2.3 Mappe e topologia del grafo
Tutte e 4 (Autunno, Inverno, Lago, Montagna). La **fetta verticale MVP** (`T4.2`–`T4.3`, M5/M6 MVP)
usa la mappa **Autunno con semi casuali**; l'addestramento sulle **4 mappe** entra in `T4.4`, dopo
che `T3.6` avrà aggiunto nel motore gli elementi specifici di Inverno, Lago e Montagna.
L'osservazione è progettata fin da subito per essere indipendente dalla mappa tramite una rete a
grafo (GNN) sulle radure al posto del vettore flat del prototipo.

- **Semi casuali come nodo di caso (`Chance::SuitMarkers`)**: su Inverno (`suit: null` nel JSON) e
  in training con `random_suits`, l'assegnazione iniziale dei 12 segnalini seme (4 Volpe, 4 Coniglio,
  4 Topo; Law 5.1.2 / A.1) è un evento casuale esplicito nello stato del motore.
- **Oggetti sotto le rovine come nodo di caso (`Chance::RuinItems`, da T3.8)**: i 4 oggetti `"R"`
  (Stivale, Sacca, Martello, Spada; Law 9.3.4) sono mescolati e posti coperti sotto le rovine al
  setup del Vagabondo (o delle Centurie), e rivelati solo quando esplorati (Vagabondo, Law 9.5.3) o rasi al suolo (Centurie, Law 14.4.1).
- **Adiacenza dinamica e multi-canale per la GNN (da T3.6 / T4.4)**: quando si passa da Autunno
  alle 4 mappe, la matrice di adiacenza non resta un buffer statico di `Policy`, ma viene passata
  nell'osservazione a ogni passo con più canali d'arco (`sentiero aperto`, `sentiero chiuso` su
  Montagna che si apre spendendo una carta +1 VP in Law M.4.2, `fiume/lago`, `adiacenza via foresta`,
  `collegamento via Tunnel`).
- **Luoghi fuori dalle 12 radure (da T3.8 / T3.10)**: con Vagabondo (Law 9.4.2, `Slip`/riparazione
  in foresta), Custodi di Ferro (Law 15.3, 12 Reliquie nelle foreste, fino a `MAX_FORESTS = 10` su
  Montagna) e Ducato (Law 12.2.2, **La Tana / Burrow** collegata a ogni radura con `Tunnel`), `Map`,
  `Observation` e spazio delle azioni includeranno le **foreste** e la **Tana**.
- **Stabilità dello schema di codifica**: prenotare in `encoding.rs` (o esporre dinamicamente via
  `root_rs`) i descrittori di fazioni, edifici e segnalini così l'aggiunta di fazioni in M3 non
  rompe silenziosamente strumenti a valle (es. `tools/training/train_viewer.py`).

**Torre (Montagna) e Traghetto (Lago)**: per regola sono **sempre** presenti, nella posizione
indicata dai JSON (Law M.3.1, M.4.1). **Solo se si giocano i Landmarks** il gruppo può
ignorarli o spostarli (Law A.5). Nel motore: `map_pieces: default | none | custom`, dove
`none` e `custom` sono ammessi solo con i Landmarks attivi.

## 3. Principio chiave del motore: i *chance node*

Il nostro RNG non riprodurrà mai quello del gioco. Per confrontare partita per partita, tutti
gli eventi casuali (dadi, pescate, mescolate, segnalini seme, oggetti nelle rovine) sono **nodi
espliciti** nel motore Rust: possono essere estratti dal RNG con seed oppure **iniettati** da un
log. L'oracolo registra gli esiti, e il nostro motore li riceve in replay. Lo stesso meccanismo
serve in T4.5 per **IS-MCTS** e in M6 per la partita reale, dove dadi e pescate vere li inserisce
l'utente o li legge la telecamera.

---

### 3.1 Azioni e osservazioni: micro-decisioni Markoviane (decisione del 26/11/2026, affinata in T4.2)

Una mossa completa si costruisce con **più decisioni piccole**, come fa il gioco digitale:
"quale azione?" → "da quale radura?" → "verso quale radura?" → "quanti guerrieri?".
- A ogni passo il motore espone le **opzioni legali** di quella domanda, e l'agente ne sceglie una.
- Perché: le teste della rete restano piccole, le scelte di radura sono un punteggio per nodo del
  grafo (stessa rete su tutte le mappe e con semi casuali). Alternativa scartata: un'uscita per ogni
  mossa completa, con decine di migliaia di uscite legate a una mappa.
- **Invariante di Markov sull'osservazione**: poiché la policy è feedforward (senza memoria tra
  micro-passi), **tutto il contesto pendente sulla pila `stack`** che condiziona la domanda attuale
  deve comparire in `Observation` (es. carta appena scelta prima della colonna del Decreto, colonna
  e seme in risoluzione, colpi o pezzi residui, dadi tirati; verificato da test di proprietà su
  stati fratelli in `encoding.rs`).
- **Teste per-nodo non lineari**: ogni testa che combina embedding del nodo $h_c$ e contesto
  globale $z$ (es. `clearing_logit`, e in futuro `forest_logit`) dev'essere un **MLP non lineare**
  su $[h_c, z]$; uno strato puramente lineare somma una costante uguale a tutti i nodi che si
  cancella nel `softmax`, impedendo alla rete di condizionare la scelta del nodo alla domanda,
  alla fazione o ai semi del Decreto/mano.
- **Informazione parziale e carte note (`known_cards`)**: le mani altrui e l'ordine del mazzo non
  sono osservati (Law 1.2.1), ma gli effetti che mostrano o trasferiscono carte specifiche
  (`Decifratori/Codebreakers`, `Imboscata ai viandanti`, `Oltraggio` dell'Alleanza, rituali e
  rivelazioni di Lucertole e Ducato) aggiornano un insieme di **carte note per osservatore**
  esposto in `observe(viewer)` e azzerato quando la carta viene giocata/scartata o rimescolata.
- **Confronto con l'oracolo per proiezione dello stato visibile (non 1:1 sulle domande)**: i
  protocolli delle micro-decisioni del gioco digitale e del nostro motore non sono identici (es.
  selezione parziale nel menu della Marchesa, riordino nel Decreto). Il replay (`tools/oracle/oracle_to_replay.py`
  e `engine/root-engine/src/replay.rs`) registra una **proiezione dello stato visibile** a ogni
  decisione dell'oracolo e verifica che nel motore esista una sequenza di micro-decisioni legali che
  porta da una proiezione alla successiva.
- **Prevalenza della Law sull'oracolo**: dove il gioco digitale devia dalla Law (es. fine partita a
  30 VP non immediata contro Law 3.1, rimescolamento pigro degli scarti contro Law 2.1, `Cancel`
  sulle carte Muovi del Decreto contro Law 7.5.2), il motore segue **sempre la Law** e il validatore
  di replay gestisce esplicitamente queste eccezioni note. Unica eccezione nel motore: il
  rimescolamento pigro, con il flag `delayed_refill` attivo solo in replay e specchio (T4.7); il
  training resta sulla Law 2.1.

---

## 4. Milestone e task

### M0 — Setup ✅
- [x] **T0** Repo, `.gitignore`, uv, prototipo Python congelato in `prototype/`, smoke test.

### M1 — Ricognizione ed estrazione dati ✅
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [x] T1.1 | Dump della struttura con Cpp2IL (`tools/oracle/dump_game.sh`) | `extracted/cpp2il-cs/DiffableCs/tuber-canis` esiste | — |
| [x] T1.2 | Indice delle regole: mappa fazione/regola → classi in `tuber-canis` (`docs/code_index.md`, capitoli 1–3, 4–15 e appendici A, H, L, M, V verificati contro il dump Cpp2IL) | Ogni capitolo della Law, dal 4 al 15, ha le sue classi elencate | ✅ |
| [x] T1.3 | `tools/oracle/save_reader.py`: dai salvataggi a inizio partita (vedi §2.2) → `data/maps/*.json` (radure, semi, slot, sentieri, sentieri chiusi, fiumi, foreste, rovine, angoli opposti) e `data/cards/base.json` (seme, costo, oggetto, VP, tipo) | JSON delle 4 mappe e del mazzo base caricati da un test Python | ⚠️ |
| [x] T1.4 | Verifica dei dati contro la Law (Appendice M) | Test: 12 radure, 4 per seme, slot e sentieri come da salvataggio | ✅ |
| [x] T1.5 | Formato dei salvataggi: **analizzato** (vedi §2.2). Tabella completa ID attributo → nome in `docs/save_format.md` (130 ID osservati nei salvataggi/log + catalogo completo dei 355 attributi di `GameAssembly.dll`) | Tabella in `docs/save_format.md` che copre tutti gli ID presenti nei salvataggi | ⚠️ |

### M2 — Oracolo (mod nel gioco ufficiale) ✅
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [x] T2.1 | Bottle CrossOver dedicata `root-oracle` con il gioco e **BepInEx 6 (IL2CPP)** | Il gioco si avvia e il log di BepInEx mostra il plugin "hello" caricato | ❌ |
| [x] T2.2 | Accelerazione: `Time.timeScale` da config (`BepInEx/config/rootagent.oracle.cfg`) | ×10 verificato a occhio senza rotture; il gioco non reimposta la velocità. Durata di una partita: da misurare in T2.4 | ❌ |
| [x] T2.3 | **Opzione A, dai salvataggi**: `tools/oracle/oracle_replay.py` (snapshot + eventi successivi = snapshot seguente) e watcher a 0,2 s | Replay **esatto** su tutti i tratti con azioni delle IA, sulle 4 mappe (test `test_oracle_replay.py`) | ✅ |
| [x] T2.4a | Partite solo IA, **esperimento senza codice**: `isHuman: false` al giocatore umano nel salvataggio | **No.** `TuberCanisMatch.Configure` cerca l'umano locale con `.First(...)`, va in `InvalidOperationException` e `match.start.failure`, poi **il gioco cancella il salvataggio** (backup in `extracted/t24a_backup/`) | ❌ |
| [x] T2.4b | Mod **autoplay** + **partite in serie** + **istanze parallele** (dettagli in `docs/oracle_hooks.md`): tutti i seggi a IA (`AutoplayPatch`), avvio da modello JSON (`AutoStart`, modelli in `oracle/match_templates/`), chiusura dei risultati e partita successiva, intro saltata, una bottle per istanza (`tools/oracle/clone_oracle_bottles.sh`, `tools/oracle/run_oracle_pool.sh`). **Risultato:** 100 partite Marchesa vs Aquile in 38 min (4 istanze, ×20), 0 interventi, 0 errori della mod. Aquile 89 vittorie su 102 | 100 partite Marchesa vs Aquile senza intervento | ✅ |
| [x] T2.5a | **Opzione B, hook**: trovare dove il motore emette i messaggi verso i client (`Canis/canis/messageRouters`, `networking`). Sono gli stessi messaggi di `displayActions`, ma per **tutti** i giocatori, umano compreso | Documento con classe/metodo e prova (log di 1 messaggio intercettato) | ❌ |
| [x] T2.5b | Logger per partita (`oracle_logs/<gameID>.jsonl`) con **istantanee** dello stato completo del motore (`SerializeGameState(Match.Playmat, …).GetState()`) prima di ogni `PlayerTurn` e di `GameResults`; `tools/oracle/oracle_replay.py --log` le verifica. **Risultato:** partita intera (20 istantanee) ricostruita senza differenze; **convalida su 100 partite: 100/100 esatte, 1.755 istantanee** (`extracted/oracle_runs/validation_20261126/`, 1 GB). Nel confronto: lista vuota ≡ attributo assente (il gioco non serializza gli attributi vuoti). Il flusso senza destinatario contiene tutto: mani di tutti i giocatori e ordine del mazzo | Replay di 1 partita intera (setup compreso) dal primo all'ultimo stato senza differenze, con `oracle_replay.py` | ✅ |
| [x] T2.5c | Log delle **decisioni** nello stesso `.jsonl`: richiesta (`TuberMatch.GetPreAIDecisionAction`, per l'umano `Match.SetPlayerSelectionMessage`) e risposta (`MatchThreadV2.ConsumeCounter`), abbinate per `counter`; `tools/oracle/oracle_replay.py --log` le verifica (`check_decisions`). Tre tipi: `SelectionWithTargetsRequired`, `IntChoiceRequired`, `ArchetypeCustomChoiceRequired`. **Risultato:** 243/243 decisioni abbinate e legali in 1 partita | In 1 partita ogni risposta ha la sua richiesta (stesso `counter`) e la risposta è tra le opzioni legali | ✅ |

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
| [x] T3.4 | Aquile (Law 7). ✅ setup (angolo opposto, posatoio + 6, leader e Visir), Signori della Foresta, Disprezzo del commercio, divieto nel Mastio, Alba (Emergenza, Decreto, nuovo posatoio), Giorno (crafting, Decreto per seme, Carismatico, Comandante, Despota una volta per battaglia), Tumulto (punti minimo 0, Nuova covata), Sera; 200 partite casuali Marquise–Eyrie senza errori; ✅ replay dei log nel motore (`tools/oracle/oracle_to_replay.py` + `replay.rs`, test `--ignored oracle`); ✅ effetti del mazzo base tranne `Decifratori` (3 Favori, Armerie, Genieri, Tattiche brutali, Pattuglia, Esattore, Banca della tana, Covo di comando, Calzolaio, Pretesa reale, Imboscata ai viandanti; menu delle abilità fra le carte del Decreto come nel gioco; `mouse_codebreakers` rinviata a T3.6 perché richiede `known_cards`); ✅ **0 differenze su 105 partite Marquise–Eyrie** (26 nov 2026; 9 troncate dove la Law prevale sull'oracolo: 3.1, 2.1, 7.5.2) | come sopra | ⚠️ |
| [x] T3.5 | Binding Python + env PettingZoo; il prototipo viene sostituito. ✅ codifica in `root-engine/src/encoding.rs` (spazio piatto di 119 azioni con maschera: bottoni per tipo, copie di una carta con lo stesso indice, giocatori relativi; 12 radure × 50 feature + vettore globale col contesto dello `Step` corrente dal seggio di chi osserva, senza mani altrui né ordine del mazzo); ✅ binding `engine/root-py` (PyO3 + maturin, modulo `root_rs`, compilato da `uv sync`); ✅ env AEC `rl/env.py` (passa `api_test` di PettingZoo; +1/−1 a fine partita); ✅ >200k passi/s sul binding, >150k con le osservazioni (`tools/training/bench_env.py`). Il prototipo resta in `prototype/` solo come riferimento | Smoke test equivalente a `tests/test_prototype_smoke.py` sul motore Rust; ≥ 30k step/s/core | ⚠️ |
| [x] T3.6 | Completamento mazzo base e mappe (Law 4.1, Appendice M): ✅ semi casuali (`Chance::SuitMarkers`, Law A.1); ✅ `Map` completa (`8d04afc`: sentieri chiusi, fiumi, foreste, Torre, Traghetto); ✅ nomi delle azioni esposti in `root_rs` (`f4a7e7a`: Greedy non usa più offset scritti a mano); ✅ Montagna (`436729d`: rimozione dei sentieri chiusi con una carta +1 VP una volta nel Giorno, anche fra le carte del Decreto, Law M.4.3; +1 VP a chi governa il Passo a fine Sera, Law M.4.4); ✅ Lago (`0c11ba5`: Traghetto, Law M.3.5); ✅ `known_cards` per osservatore + `Decifratori` (`ece25b3`: anche Imboscata ai viandanti e Dominio preso dal tavolo); ✅ replay dell'oracolo su Lago/Montagna/Inverno (`d262673`, `tools/oracle/run_oracle_maps.sh`): prime 6 partite a 0 differenze (nelle 2 del Lago le IA non usano il Traghetto); ✅ **0 differenze su 223 partite Marquise–Eyrie** su Lago, Montagna e Inverno (27 nov 2026; `DecreeMovePatch` nell'oracolo impedisce all'IA dell'Eyrie di saltare le carte Movimento del Decreto con 0 guerrieri; Favore risolto radura per radura come nel gioco, `60c5ab0`; il replay vede le vittorie del motore oltre `SLACK`, `fc392d6`; 5 troncate al rimescolamento, Law 2.1); ↪ il Traghetto è verificato solo dai test della Law, perché le IA del gioco non lo usano mai; ↪ gli oggetti `"R"` sotto le rovine non sono del gioco base (Law 5.1.4 piazza solo le rovine; li mettono Vagabondo 9.3.4 e Centurie): `Chance::RuinItems` passa a T3.8 | Test della Law per ogni elemento di mappa e `Codebreakers`; replay esatto su log dell'oracolo sulle 4 mappe | ⚠️ |
| [x] T3.7 | Alleanza dei Boschi (Law 8): Sostenitori, Guerriglia (8.2.2), Legge Marziale e Oltraggio (8.2.3, 8.2.6), Rivolta, Simpatia, Mobilitazione, Addestramento, Operazioni Militari. ✅ motore riordinato in `factions/` e `rules/`, stato di fazione in `FactionState` (`0e683ca`, `03a1ea0`); ✅ pezzi, setup e Sostenitori (`b371431`); ✅ Alba: Rivolta e Simpatia con tracciato e Legge Marziale (`c4d9244`); ✅ Giorno: crafting con la Simpatia, Mobilitazione, Addestramento (`7adc30e`); ✅ Sera: Operazioni Militari (`7dce023`); ✅ Guerriglia, Oltraggio, rimozione delle Basi (`363c3f5`); ✅ osservazione, 200 partite casuali a 3 fazioni sulle 4 mappe, `"alliance"` nel binding (`d3e0b0e`); ✅ modello dell'oracolo `marquise_eyrie_alliance_fall.json` (`aa25d98`); ✅ replay con Basi, Simpatia, Sostenitori e ufficiali (`38a9bae`); punti Simpatia dalla plancia (Law 8.4.2.III: 1,1,1,2,2,3,4,4,4,4), il gioco digitale dà alla n-esima simpatia quelli della casella n−1 e il convertitore compensa; carte "in Alba" offerte anche prima dei passi di fazione (`fa0a1ba`); ricerca del replay (`2c0df05`, `8e87805`); ✅ **0 differenze su 52 partite dell'oracolo a 3 giocatori** (Autunno) e ancora 0 su 223 a 2 | Test della Law + 0 differenze non spiegate su ≥ 50 log dell'oracolo a 3–4 giocatori | ⚠️ |
| [x] T3.8 | Vagabondo (Law 9, Appendice V): estrazione `data/cards/quests.json` in `save_reader.py`, oggetti `"R"` sotto le rovine come nodo di caso (`Chance::RuinItems`, Law 9.3.4), nodi Foresta in stato/codifica, 9 personaggi, oggetti (esausti/danneggiati/riparati), Relazioni (Alleato, Ostile, Coalizione 9.2.8), `Explore` delle rovine, `Aid`, `Quest`, secondo Vagabondo. ✅ pezzi, setup, Alba/Giorno/Sera, Strike, Aid, Quest, Craft, battaglia, alleati, coalizione (`d3d64e8`…`b40006d`); ✅ 9 personaggi: Ladro, Calderaio, Ranger (`3cca390`), Harrier, Ronin (`c16726b`), Avventuriero (`a245fcc`), Arbitro (`43f8457`), Furfante (`e3f072b`), Vagrant (`4f139b4`); ✅ secondo Vagabondo (Law 9.7): ordine di setup casuale, due oggetti per rovina con flag R per oggetto, scelta all'Esplorazione (`cf4bf0a`, `5d1b7d6`, `31bb56c`); ✅ replay con i dadi del log e il numero di tiri in ogni punto di controllo (`a6c85e0`): **0 differenze su 684 partite** (153 Vagabondo a 3, 110 a 4, 41 con due Vagabondi, più le 380 già validate; 28 nov 2026), troncando dove il gioco si allontana dalla Law: Instigate che rende Ostile per i guerrieri (V.4.2), rivolta sul Vagabondo senza danni (9.2.3.I), Nascondiglio con 4 riparazioni (V.3.2), Arbitro che non conta le S esauste (V.5.2), scarto oggetti corto (9.6.4), coalizione con i punti Simpatia digitali (9.2.8); ✅ la pedina è un pezzo di fazione per Furto e Aiuto, il partner di coalizione non è un nemico in battaglia e Colpo (glossario, `1f43e75`); ✅ Favori e Terra bruciata risparmiano il partner di coalizione (Law G.8, T4.7); ✅ anche la Rivolta (8.4.1.III), e nella Terra bruciata il partner non piazza più nulla: legno, reclutamento, Costruire, Straordinari, Ospedali da campo, Rivolta (V.6.2; audit A1 e A6); ↪ la radura isolata della Marquise (6.5.4.II) lo conta ancora come nemico | come T3.7 | ⚠️ |
| [ ] T3.9 | Culto delle Lucertole (Law 10: Vendetta, Giardini, Anime Perdute, `Outcast`, Cospirazioni e Rituali con carte rivelate) e Compagnia del Fiume (Law 11: Servizi acquistabili all'inizio dell'Alba altrui, Fondi, Dividendi, Stazioni Commerciali, fiumi come sentieri) | come T3.7 | ⚠️ |
| [ ] T3.10 | Ducato Sotterraneo (Law 12: Tana/`Burrow` collegata ai `Tunnel`, 9 Ministri, Prezzo del Fallimento) e Congiura dei Corvi (Law 13: 4 tipi di Complotto coperti/scoperti, `Exposure` in Sera avversaria, `Plot`/`Trick`/`Exert`) | come T3.7 | ⚠️ |
| [ ] T3.11 | Signore delle Centurie (Law 14: Warlord, `Hoard` Command/Prowess, `Looting`, `Mob` e dado `Raze` con rovine, 8 `Mood`, `Oppress`) e Custodi di Ferro (Law 15: 12 Reliquie nelle foreste come nodo di caso, Stazioni di Posta, `Retinue`, `Delve` e `Recover`) | come T3.7 | ⚠️ |
| [ ] T3.12 | Mazzo Esuli e Partigiani (`data/cards/exiles.json` + 14 effetti in `effects.rs`), Landmarks (Appendice L, `map_pieces: default | none | custom`), Hirelings (Appendice H, 26 archetipi Promoted/Demoted e dado controllo) e **Advanced Setup (ADSET)** (Law 5.2 / Appendice A) | Test della Law + replay contro log dell'oracolo per ogni modulo | ⚠️ |

### M4 — Reinforcement learning
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [x] T4.1 | Baseline locali ed Elo: `Random` e `Greedy` (1-ply + rollout di turno senza sbirciare nodi di caso né carte coperte) e arena con win-rate per seggio ed Elo (`rl/baselines.py`, `rl/arena.py`: Greedy batte Random 97,0% come Marquise e 98,5% come Eyrie su 200 partite/seggio, +649 Elo; Greedy contro Greedy con semi casuali: Marquise 82%, Eyrie 18%) | Greedy batte Random > 90% su entrambi i seggi | ✅ |
| [x] T4.2 | PPO MVP Marchesa vs Aquile su Autunno (`docs/ripasso_t4.md`): ✅ `rl/ppo.py` (una rete condivisa, GAE lungo le catene di ciascun giocatore, shaping potential-based con bootstrap su troncamento `max_decisions`, testa radure MLP non lineare `6204f79`, osservazione Markoviana dei parametri dello `Step` corrente `731b98c`); ✅ contro Random a 300 it.: Autunno Marquise 98% / Eyrie 91%, semi casuali (3 seed) Marquise `100 / 100 / 99%`, Eyrie `100 / 99 / 86%` (Random vs Random: Marquise 35%, Eyrie 65%); ✅ contro Greedy a 300 it. (400 partite/seggio, semi casuali, `docs/ripasso_t4.md` §4): self-play puro Marquise `91–99%` / Eyrie `55 / 62 / 12%` (media 43%), + league uniforme Marquise `94–99%` / Eyrie `71 / 55 / 55%` (60%), + fix testa/osservazione Marquise `94–98%` / Eyrie `59 / 59 / 72%` (63%), + league PFSP Marquise `96–99%` / Eyrie `59 / 58 / 65%` (61%); ✅ **contro Greedy dopo 1000 iterazioni (~1 h), semi casuali, 400 partite/seggio: Marquise `100 / 100 / 99,8%`, Eyrie `83,3 / 81,0 / 85,5%`** (`eb38182`); ✅ **ordine di turno casuale** (Law 5.1.1; il setup resta in ordine di lettera, Law 5.1.7) in addestramento e alternato in valutazione (`baadaa7`): dopo 1000 iterazioni, 400 partite per fazione metà da primi, **Marquise `100 / 99,5 / 100%`, Eyrie `84,3 / 87,3 / 89,2%`** (normalizzazione di `adv` per fazione solo come esperimento opzionale) | Batte Greedy > 60% per fazione su 3 seed, **su Autunno con semi casuali e ordine di turno alternato** | ⚠️ |
| [x] T4.3 | League e diagnostica di training: ✅ pool di snapshot con **PFSP per seggio** ($w \propto p(1-p)$), quota fissa `fixed_share` (25%) riservata a Random/Greedy, assegnazione più frequente al seggio in ritardo, espulsione dello snapshot meno informativo e salvataggio di `best.pt` su seed disgiunti (`a6d3ff8`); ✅ logging `metrics.jsonl` + partite registrate + viewer HTML statico (`tools/training/train_viewer.py`, senza dipendenza TensorBoard); ✅ curva Elo (`rl/elo.py`, `bc66a32`: ogni checkpoint `itNNNNN.pt` contro Random, Greedy e i due precedenti, 40 partite per coppia bilanciate per fazione e ordine di turno, massima verosimiglianza con Random a 0): con 160 partite per coppia e l'ordine di turno casuale, **Spearman(iterazione, Elo) 0,99 / 0,97 / 0,98**; ✅ Elo per fazione come diagnostica (`e31d695`: un Elo da Marquise e uno da Eyrie per giocatore, ancora Random da Marquise): Spearman Marquise 0,93 / 0,88 / 0,96, Eyrie 0,94 / 0,92 / 0,86 — crescita netta fino a ~400 iterazioni, poi lenta con oscillazioni (la Marquise è già al 100% contro Greedy); stabilità oltre le 400 iterazioni (LR con minimo, entropia, run più lunghe) e warm-start con Behavioral Cloning rinviati a quando servirà alzare il tetto (T4.5) | Elo complessivo monotono su 3 seed: Spearman(iterazione, Elo) ≥ 0,9 (Elo per fazione riportato come diagnostica) | ⚠️ |
| [x] T4.4 | Multi-mappa (dopo T3.6), ponte IA ufficiali e 3–5 giocatori: (1) **estensione alle 4 mappe** con adiacenza dinamica multi-canale nell'osservazione e upgrade della GNN in `rl/ppo.py` (`PolicyV2`: 4 round con residual + `LayerNorm`, `hidden=192`, pooling mascherato sui nodi validi e condizionamento FiLM da `global_`); ✅ **Fase 1 `PolicyV2`** (07/12/2026): implementata `PolicyV2` (`--arch v2 --gnn-rounds 4`, 4 canali d'arco, FiLM a init identità, pooling `mean`/`max` mascherati con guardia su riga vuota, `ReLU` invariata fuori dai blocchi GNN, `assert` rete condivisa T4.6) in `rl/ppo.py` e `rl/bc.py` con 9 test unitari (`tests/rl/test_ppo.py`, `tests/rl/test_bc.py`); ✅ **Fase 2 `PolicyV2`** (07/12/2026): sanity check BC a 2 seed (`338.665` campioni `bc_4p_hard`, 5 epoche su MPS, `best_by_val_loss`) superato su tutte le 4 fazioni — `v1(128)` `val 0,5586 / 76,26%` (`bridge 0,5960 / 74,62%`), `v2(128)` `0,4930 / 78,98%` (`+2,72 pt`; `bridge 0,5381 / 77,80%`), **`v2(192)` `0,4875 / 79,43%` (`+3,17 pt`; entrambi i seed > `128`; `bridge 0,5289 / 78,20%`)**, `v2(256)` `0,4856 / 79,58%` (scartato per costo/guadagno). Benchmark PPO reale (`64×128`, 4 ep. × 8 mb, `kl=0,02`, 4 thread): `update()` su MPS è `2,04–2,29×` più veloce (`v2(192)` `-39%`); misura dedicata su `pool_size` (`5`: `3,46 s`, `10`: `3,56 s`, `30`: `3,44 s`): default `pool_size=30` e `fixed_share=0,25` invariati; ✅ **Fase 3 `PolicyV2` — SUPERATA** (07/12/2026): implementati `--update-device auto|cpu` (`rl/ppo.py`), torneo appaiato 4p (`rl/tournament.py`) e distillazione DAgger su Autunno (`rl/distill.py`). Distillazione DAgger (`15.000` partite, `round_00` condiviso) verificata su `5.760` partite (`--games-per-opp 360`, `student_latest.pt`) contro i 3 teacher combinati (`63,47%`): `v1(128)` `65,16%` (`z=+2,52`), `v2(192)` `64,84%` (`z=+2,14`, `val_kl 0,0670` vs `0,0790`). **Cancello PPO su Autunno** (`3 seed × 500 it.` per braccio su MPS; torneo appaiato `latest.pt`, `3.456` partite/braccio, `checkpoints/gate_v2_vs_v1_latest_72.json`): **`v2(192)` `66,12%` vs `v1(128)` `62,85%`** (**`Δ = +3,27 pt`, `SE = 0,93`, `z = +3,52` — supera sia non-inferiorità che superiorità `z > +2`**; tutte le 4 fazioni, tutti e 4 gli avversari e tutti e 3 i seed positivi; miglior checkpoint singolo `checkpoints/gate_v2_h192_seed2/latest.pt` `68,32%`); ✅ **Fase 4 `PolicyV2` — 4 canali & `--maps`** (07/12/2026): `EDGE_CHANNELS = 4` in `engine/root-engine/src/encoding.rs` (`0` sentieri aperti Law 2.2.1, `1` foreste Law 2.4.1, `2` sentieri chiusi Montagna Law M.4.2, `3` lago/fiumi col Traghetto Law M.3.2/M.3.5) e `engine/root-py/src/lib.rs`; `adj` obbligatorio per campione su tutti gli 8 call-site; `--maps fall,winter,lake,mountain` con campionamento bilanciato, `bc_share` solo su Autunno, `evaluate_maps()` per mappa e guardia in `train_bc` contro mappe ad adiacenza dinamica (Law M.4.3); ✅ **Fase 5 `PolicyV2` + 6b offline 4 mappe — SUPERATE** (08/12/2026): training PPO multi-mappa `3.000 it.` (`144.425` partite, `5 h 18 min` su MPS, `5,41 s/it`) da `gate_v2_h192_seed2/latest.pt` (`checkpoints/t44_v2_h192_4maps_3000it/best.pt`, `best.pt == latest.pt == it03000.pt`; norme L2 canali GNN `2–3` cresciute da `0,000` a `2,61–2,93` su tutti e 4 i round). **Criterio 6b vs `Greedy`** (`seed 88000`, `108` partite/fazione/mappa = `1.728` partite, `0` troncate): **passato su 16/16 celle (`> 60%`)** — Autunno `90,5%` (`M 100,0 | E 90,7 | A 98,1 | V 73,1`), Inverno `89,6%` (`98,1 | 91,7 | 89,8 | 78,7`), Lago `89,8%` (`98,1 | 91,7 | 93,5 | 75,9`), Montagna `84,0%` (`99,1 | 85,2 | 90,7 | 61,1`). **Torneo appaiato offline 4 mappe** (`72` partite/avversario, `seed 88000`, `0` troncate): Autunno **`70,31%`** vs `65,45%` init (`z=+3,09`) e vs `62,33%` 3 teacher `v1` (**`Δ=+7,99 pt, z=+4,88`**), Inverno **`68,52%`** (`+3,47 pt`), Lago **`68,29%`** vs `55,44%` (**`+12,85 pt, z=+6,35`**, Marquise `48,6 → 89,4%`), Montagna **`64,47%`** (`+4,17 pt, z=+2,29`); ✅ **Fase 6 live 4 mappe — SUPERATA** (08/12/2026): **(6a)** 27 nuovi template 4p (`winter`/`lake`/`mountain` × 9 Vagabondi), `--map` in `tools/oracle/eval_oracle.py`, supporto `ClosedPath`/`TrailblazingAbility` (Law M.4.3) e `build.turmoil.noRoosts` in `rl/oracle_bridge.py`; smoke live `48/48` partite 0-diff pulite (`0` stalli, fedeltà `99,3–99,9%`), con `48` aperture sentieri chiusi giocate dall'agente su Montagna (Law M.4.3), `16/16` Torre contesa (Law M.4.4) e `29` viaggi col Traghetto su Lago (Law M.3.5, prima verifica live); **(6c) benchmark ufficiale live Autunno** (`384` partite, `seed 10000`, `8` bottle, ricerca `auto/hard`, `checkpoints/eval_oracle_t44_v2_fall_384g`, rete unica `best.pt`): **`69,3% did_win`** (`266/384`, IC95 `[64,5–73,7%]`, **`+4,17 pt` `z=+1,36` sul combinato a 3 reti `T4.9` `65,1%`**; `won 67,4%`; Easy `71,9%`, Medium `71,9%`, Hard `64,1%`; Eyrie `81,2%`, Marquise `75,0%` [Hard `78,1%`], Alleanza `65,6%` [+9,4], Vagabondo `55,2%` [+14,6, Hard `53,1%`]), fedeltà **`99,2%`**, **`0` diff** (`375+7t/382`, `2` stalli Wine da timeout riavviati e contati nel denominatore, `0` errori worker); **(6d) benchmark live 4 mappe vs `Medium`** (`128` partite/mappa = `512` partite totali, ricerca `auto/hard`): Autunno **`71,9% did_win`** (`70,3% won`, `0` diff), Inverno **`71,9%`** (`70,3% won`, `0` diff, `checkpoints/eval_oracle_t44_v2_winter_med_128g`), Lago **`78,1%`** (`75,8% won`, `checkpoints/eval_oracle_t44_v2_lake_med_128g`, `1` diff noto `aa82b08e` su pesca Alleato al Traghetto Law 9.2.9.IIb/M.3.5 in `vagabond.rs:841`), Montagna **`75,0%`** (`72,7% won`, `0` diff, `checkpoints/eval_oracle_t44_v2_mountain_med_128g`) — **media 4 mappe vs `Medium` `74,2% did_win` (`72,3% won`, `M 78,9% | E 84,4% | A 69,5% | V 64,1% did_win`, fedeltà `99,2%`, `0` stalli, ogni mappa ≥ `71,9%`, oltre 2× la soglia `> 35%`)**; (2) ponte socket in `oracle/RootOracle` (`GetPreAIDecisionAction`) completo e validato; (3) PPO + league a somma zero (Coalizione Law 9.2.8, `potential()` Dominio/Coalizione, `BC-v2` + `TuberAi mix` + PFSP) completo sulle 4 fazioni base e pronto a estendersi quando entreranno le fazioni di `T3.9–T3.12` | Batte Greedy > 60% per fazione **sulle 4 mappe** (dopo T3.6); **> 35% di vittorie medie su 4 seggi** contro le IA ufficiali "Medium" in partite a 4 | ⚠️ |
| [~] T4.5 | Livelli di forza e ricerca al tavolo: livelli `Base` e `Intermedio` tramite checkpoint a Elo diversi + temperatura; livello `Esperto` affiancando alla rete una ricerca **IS-MCTS / rollout determinizzati** in Rust (campionando mani altrui e mazzo compatibili con `known_cards` e sfruttando i >200k step/s del motore in 0,5–2 s per mossa). ✅ Ricerca al tavolo, opzione A (05–06/12/2026): `GameState::determinize` (Law 1.2.1), `root_ai::search::rollout_values`/`rollout_matrix` (32 mondi per candidata con numeri casuali comuni, rollout asimmetrici al livello del tavolo `--search-level auto --search-viewer-level hard` aggiunti in `T4.9`, deterministico con qualunque numero di thread) e `rl/search.py` (prime 4 mosse della rete, margine `0,10`, cache per stato). In `T4.9` porta l'agente combinato a **65,1% `did_win`** (Easy 64,1%, Medium 67,2%, Hard 64,1%) in ~41 min su 8 bottle (~0,23 s per decisione di ricerca). ⏳ Prossimi passi per la chiusura: (a) superare il 1-ply piatto con `TuberAi` nel nostro seggio tramite ricerca multi-step sul turno / **IS-MCTS (PUCT)** con valutazione `λ·V_ppo + (1−λ)·rollout` e budget dinamico sui nodi strategici; (b) costruire e misurare in Elo i **3 livelli** (`Base`, `Intermedio`, `Esperto`) separati di ≥ 200 punti ciascuno | Elo di almeno 3 livelli separati di ≥ 200 punti ciascuno; `Esperto` supera la sola rete di ≥ 150 Elo | ✅ |
| [x] T4.6 | Interferenza fra fazioni nella rete condivisa (esperimento, `docs/ripasso_t4.md` §8; codice sul branch `feat/t4.6-faction-split`): baseline contro (a) vantaggi normalizzati per fazione dentro il minibatch e (b) tronco condiviso con teste di azioni, radure e valore separate per fazione; 1000 iterazioni, semi casuali, 3 seed, 400 partite per fazione contro Greedy. ✅ **nessun effetto con 2 fazioni**: Eyrie, media di `latest.pt`, baseline 89,4%, (a) 86,9%, (b) 86,9% (`best.pt`: 89,8 / 86,9 / 89,8%), dentro il rumore; la rete resta condivisa. ✅ **Rifatto con 4 fazioni** (Marquise, Eyrie, Alleanza, Vagabondo; `docs/ripasso_t4.md` §8.1), contro 3 Greedy, media delle 4 fazioni su `latest.pt`: condivisa **74,3%**, tronco + teste 65,3%, reti separate 63,3% (Marquise 80 / 54 / 47%): separare toglie dati più che interferenza, la rete resta condivisa | Tabella baseline / (a) / (b) per fazione e seed, con la decisione su cosa tenere per T4.4 | ⚠️ |
| [x] T4.7 | Valutazione contro le IA del gioco digitale (solo locale, mai online): usa il ponte di T4.4(2) per giocare checkpoint del nostro agente contro i profili `Easy` (`aiLevel` 0), `Medium` (1) e `Hard` (2), con conversione azione del motore → selezione del gioco e controllo che lo stato resti allineato al replay dell'oracolo; script che lancia N partite per livello e scrive % di vittorie per fazione, seggio e livello (`metrics.jsonl` + viewer). ✅ ponte TCP locale (`oracle/RootOracle/BridgeClient.cs` + `HeadlessRunner.cs`, timeout I/O `30 s`/`300 s`, validazione `agent_faction`, `VagabondDiscardPatch` Law 9.6.4 solo in modalità bridge), specchio incrementale `root_rs.OracleMirror` (con `vp_adjustments` Law 8.4.2.III, `find_decision` per danni Vagabondo e interrupt, `Miss.nearest` su divergenza), traduttore `rl/oracle_bridge.py` (fedeltà reale `policy_matches`/`fallbacks`, Decreto `suit:*`, ripieghi sicuri `damage`/`refresh`, `tests/oracle/test_oracle_bridge.py`) e runner parallelo incrementale `tools/oracle/eval_oracle.py` (`did_win` da `GameResults` accanto a `won`, seggi ruotati bilanciati, IC95 di Wilson, riavvio automatico bottle, `metrics.jsonl` + `summary.json` + `report.html`). ✅ Progressione su 384 partite (Autunno, semi casuali): v7–v11 `~27%` → v12 `32,0%` (Coalizione a somma zero) → v13b `35,2%` (`TuberAi` in league) → v14 `39,1%` (+ ricerca) → v15 `43,2%` (5000 it.) → **`T4.9` `65,1% did_win`** (`384/384`, 0 stalli, 0 errori worker, **0 differenze motore/gioco**, fedeltà **95,1%**; storia completa dei benchmark v6–v15 e `T4.9` in `docs/stato_agente_rl.md`) | Almeno 128 partite per livello su Autunno con un checkpoint fissato e seggi ruotati in modo bilanciato (ogni fazione in ogni seggio), tabella % vittorie per fazione, seggio e livello con IC95 da un comando, riproducibile in senso statistico (il gioco digitale non è deterministico: ordine di turno, rovine e IA non dipendono da `randomSeed`, verificato il 01/12/2026); 0 differenze motore/gioco nelle partite giocate | ⚠️ |
| [ ] T4.8 | Pre-allenamento per imitazione (Behavioral Cloning) dai replay dell'oracolo: esportare dalla ricerca del replay le coppie (osservazione, azione) del percorso trovato per ogni seggio delle partite già registrate (solo partite con 0 differenze; si scartano i tratti troncati), dataset numpy versionato fuori dal repo; BC della rete PPO con cross-entropy sulle azioni legali mascherate, poi PPO dal checkpoint BC (warm-start rinviato in T4.3). Opzionale: registrare partite IA `Hard` per un dataset più forte | Accuratezza top-1 su un set di validazione per fazione riportata; il checkpoint BC batte Random > 90% senza PPO; PPO da BC raggiunge il win-rate contro Greedy di T4.2 in meno iterazioni del PPO da zero (stessi 3 seed) | ⚠️ |
| [x] T4.9 | Agente combinato dalla prova notturna del 5–6/12/2026 (branch `exp/claude-overnight-rl` ed `exp/gemini-overnight-rl`, report in `docs/gemini_overnight_report.md` e `docs/notte_claude_rl.md`): base Gemini (reti `gemini_v16_mixed` per Marquise e Alleanza, `gemini_spec_vagabond` per il Vagabondo, `v15` per l'Eyrie; `OracleMirror::find_decision` per danni del Vagabondo e interruzioni; rollout con gli avversari al livello del tavolo) più il ponte di Claude: lo specchio passa allo stato più vicino quando il gioco diverge, con al massimo 4 sync fallite fra due risposte; test della ricerca per livello. Law 1.1.3: ordine fisso del gioco digitale, Oltraggio prima di Ospedali da campo (deciso il 06/12/2026). `eval_oracle.py`: `did_win` da `GameResults` accanto a `won` (conta le vittorie in Coalizione), checkpoint per fazione in `summary.json` e `report.html`, `--factions`; `root-ai` nelle `cache-keys` di `root-rs`. ✅ **Fatto il 06/12/2026** (`checkpoints/eval_oracle_t49_combined`): 384 partite, 0 stalli, 0 errori dei worker, 0 differenze motore/gioco; vittorie 64,1%, con le Coalizioni (`didWin`) **65,1%** [60–70], contro 58,6% del run di Claude e 58,3% di quello di Gemini (appaiato, z +2,05 e +2,04). Per fazione contro il migliore dei due run: Marquise 76,0% (+9,3, z +1,37), Eyrie 87,5% (+9,4, z +1,67), Alleanza 56,2% (−2,1, z −0,29), Vagabondo 40,6% (−1,1, z −0,17). La rete sceglie il 92,9% dei danni del Vagabondo (rigioco di 48 partite), quindi `fbe7998` non è stato portato. I due branch notturni sono nei tag `archive/exp/*` | Test verdi; benchmark ufficiale (384 partite, seed 10000) senza errori dei worker e nessuna fazione sotto il migliore dei due run oltre il rumore (confronto appaiato, z > −2) | ⚠️ |
| [~] T4.10 | Miglioramenti post-`T4.9` su Vagabondo, Alleanza e affidabilità del ponte (`docs/stato_agente_rl.md`): ✅ (1) **tutti i 9 personaggi del Vagabondo** (07/12/2026): aggiunti `--random-vagabond-character` (Law 9.3.1 / ADSET) e `--vagabond-char-pfsp` in `rl/ppo.py` con valutazione per-personaggio (`tests/rl/test_ppo.py`, 205 Python + 263 Rust verdi) e allenato lo specialista su tutti e 9 i personaggi (`v3` 600 it. + `v4` 800 it., >124k partite → `checkpoints/t410_vagabond_all9_v4/latest.pt`): nel torneo offline disgiunto (1.296 partite, `seed 88000`) passa da `35,3%` (`gemini_spec_vagabond`) a **`47,1%`** (`50,9%` contro `3× BC-v2 Hard`, +15,4 pt; `v4/it00700.pt` `47,9%`, +12,6 pt, z ≈ 6,5); nella validazione live da 96 partite (`checkpoints/eval_oracle_t410_vag_v4_it800_96g`, `seed 20000`, 0 stalli, fedeltà 93,7%) sale da `40,6%` (`T4.9`) a **`57,3% did_win`** (`Easy 59,4%`, `Medium 65,6%`, `Hard 46,9%`; tutti i 9 personaggi ≥ 33,3%: Arbiter 83,3%, Ranger/Harrier/Thief 66,7%, Ronin 55,6%, Tinker 50,0%, Vagrant 44,4%, Scoundrel/Adventurer 33,3%; 1 diff replay `25b2a0ba` su ordine `deck` post-shuffle; emerso che il bug digitale `Law V.5.2` sull'Arbiter desincronizza lo specchio quando scatta); ⏳ (2) **Alleanza e Simpatia digitale (Law 8.4.2.III)**: riallineare in anticipo i VP nello specchio/ricerca live (o opzione `digital_sympathy_vp` per benchmark/specchio, mantenendo la Law come default) per eliminare i blocchi di sync (0/10 vittorie quando `sync_errors >= 6`) e i VP falsati nei rollout; ⏳ (3) **stabilità e residui del ponte**: gestire `Law V.5.2` nello specchio live, verificare `spawn` nei worker di `eval_oracle.py` + stress test `MallocGuardEdges=1` per il raro crash di memoria in `root_rs`, e ridurre i ripieghi residui (`ChooseInterruptCards`, Marquise `DaylightActivations`/`ChoicePhase`, Vagabondo `DaylightChoice`/`Refresh`) | Test verdi; sul benchmark ufficiale da 384 partite (seed 10000, 0 diff, 0 errori worker): `did_win` ≥ 70%, Vagabondo ≥ 55% con nessun personaggio sotto il 25% medio su 9 personaggi, e nessuna fazione sotto `T4.9` oltre il rumore | ⚠️ |

### M5 — Visione
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [~] T5.1 | Registrazione della mappa: omografia della plancia (keypoint o marker) da video tenuto in mano (`vision/board.py`, DLT + RANSAC + LM + raffinamento NCC sub-pixel, coordinate radure calibrate sulle immagini delle 4 plance). ✅ errore < 0,06% sulle immagini delle plance (render del PDF print-and-play) e < 0,4% su video sintetici con occlusioni; ⏳ da validare su riprese reali da iPhone (prima su Autunno per l'MVP) | Ogni radura localizzata con errore < 2% della larghezza della plancia su video reale da iPhone | ⚠️ |
| [~] T5.2 | Dataset ibrido: ✅ prima pipeline sintetica (`vision/dataset.py`, `tools/vision/build_vision_dataset.py`, 2.200 immagini in `extracted/vision_dataset/`); ⚠️ **correzioni necessarie prima di T5.3**: (1) correggere le mesh Unity mappate su asset sbagliati (`eyrie_warrior`, `lizard_garden`, `riverfolk_tradepost`, verificare `ruin`) e rimuovere il percorso assoluto hardcoded `MAIN_REPO`, più aggiungere con l'avanzamento delle fazioni le classi mancanti (`Centurie`, `Reliquie` Custodi, tipi di Complotto scoperto Corvi, **12 segnalini seme** per T5.5); (2) colmare il **domain gap** fisico generando nel sintetico anche **tessere piatte di cartone 2.5D** testurizzate dai countersheet PDF locali (`docs/Root PNP...pdf`, indispensabili perché Segheria/Officina/Reclutatore hanno identica sagoma quadrata) e **meeple di legno** in piedi/sdraiati; (3) raccogliere foto reali annotate da iPhone (partendo dal sottoinsieme MVP Marchesa + Aquile) | Dataset ≥ 2k immagini sintetiche corrette + ≥ 300 foto reali da iPhone annotate | ✅ |
| [ ] T5.3 | Rilevamento dei pezzi (YOLO): guerrieri, edifici e segnalini per fazione, con assegnazione alla radura/foresta tramite omografia (prima MVP 8 classi Marchesa/Aquile su Autunno, poi tutte le fazioni e mappe) | mAP@0.5 > 0.9 e accuratezza conteggio per radura > 95% su un test set di foto reali | ⚠️ |
| [ ] T5.4 | Riconoscimento delle carte (mano del giocatore assistito, scarti pubblici e carte persistenti/Decreto) | Accuratezza > 98% su foto reali | ⚠️ |
| [ ] T5.5 | Tracking stateful della partita: lettura dei 12 segnalini seme a inizio setup (prima che i pezzi li coprano), aggregazione temporale su più frame e **inferenza della transizione legale** nel motore Rust a partire dallo stato del turno precedente (così VP, tracciati delle plance di fazione, Decreto, Leader e oggetti restano coerenti senza dover leggere ogni plancia a ogni frame; stato illegale, transizione ambigua o ingresso a partita già iniziata → chiede conferma/sincronizzazione all'utente) | 20 posizioni/transizioni reali ricostruite senza errori dopo conferma | ⚠️ |
| [ ] T5.6 | Estensione ai pezzi stampati in 3D (ulteriore dataset e fine-tuning) | come T5.3, con i pezzi stampati | ✅ |

### M6 — Applicazione
| ID | Task | Fatto quando | Gemini |
|---|---|---|---|
| [ ] T6.1 | App desktop (Mac): iPhone come webcam via **Continuity Camera** (senza scrivere un'app iOS nella prima versione) e **aggregatore di micro-decisioni** che esegue in avanti i passi deterministici della policy/ricerca fino al prossimo nodo di caso o risposta avversaria per mostrare un'unica istruzione in italiano (*"Muovi 3 gatti da Volpe-5 a Topo-2"*) | Mostra la mossa consigliata completa su una partita fisica reale (MVP Marchesa vs Aquile su Autunno) | ⚠️ |
| [ ] T6.2 | Dialogo per eventi e informazioni non visibili dalla plancia: propria mano (se non inquadrata), conteggio carte avversarie ed eventuali carte viste (`known_cards` da `Decifratori`/`Imboscata ai viandanti`/`Oltraggio` — le mani altrui restano ignote anche all'utente, Law 1.2.1), esiti di dadi e pescate (iniettati nei nodi di caso del motore), conferme e undo | Partita fisica completa giocata dall'inizio alla fine con l'assistente | ⚠️ |
| [ ] T6.3 | (Opzionale) App iOS nativa collegata al Mac | — | ⚠️ |

**Ordine di lavoro** (decisione del 27/11/2026: prima tutto il motore, poi la prova su una partita fisica):
1. ✅ **MVP di addestramento (2 giocatori, Marchesa vs Aquile su Autunno + semi casuali)**: M1 → M2 → M3 (`T3.1–T3.5`) → `T4.1–T4.3`.
2. **Motore completo**: `T3.6` (mappe complete + `Codebreakers`/`known_cards`) → `T3.7–T3.12` (8 fazioni rimanenti, Exiles, Landmarks, Hirelings, ADSET), ognuna con test della Law e replay contro l'oracolo; `T4.4` (4 mappe con adiacenza dinamica, ponte IA ufficiali, 3–5 giocatori) segue man mano.
3. **Al tavolo**: `T5.1–T5.6` e `T6.1–T6.2` su una partita fisica reale, poi `T4.5` (livelli e IS-MCTS). Il dataset di visione (`T5.2`) può avanzare in parallelo.

---

## 5. Rischi
- **Mod sotto CrossOver/Wine**: BepInEx IL2CPP può rompersi a un aggiornamento del gioco; la bottle `root-oracle` va tenuta offline e congelata alla versione validata.
- **Bug di regola o cecità dell'osservazione sfruttati/subiti dall'agente**: per questo ci sono i test della Law, il replay contro l'oracolo, il test d'invarianza Markoviana su `encoding.rs` e l'ispezione delle partite nel `train_viewer`.
- **Asimmetria e non-transitività in self-play**: i win-rate si leggono sempre per fazione e ordine di turno; la league mantiene sempre una quota fissa di avversari di riferimento e PFSP per seggio.
- **Domain gap e occlusioni nella visione**: le tessere piatte di cartone e i pezzi impilati richiedono rendering 2.5D dai PDF print-and-play, foto reali da iPhone, aggregazione multi-frame e il vincolo di transizione legale dallo stato del turno precedente.
- **Accordo d'uso**: niente gioco online con lo strumento, progetto non pubblico (accordo autori/Dire Wolf) e nessun file derivato dal gioco nel repository (`AGENTS.md` regola 2).
