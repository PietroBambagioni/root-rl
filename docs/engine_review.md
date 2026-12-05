# Review del Motore Rust (`engine/`) e dell'Integrazione RL

**Data**: 27/11/2026  
**Base analizzata**: `main` (`88694db`, 8.377 righe Rust) + verifica comparativa sul branch in corso `feat/t3.7-woodland-alliance` (`16e6d87`, 9.893 righe Rust)  
**Riferimento normativo**: *Law of Root* (ottobre 2025) e specifiche di progetto (`PLAN.md`, `GEMINI.md`)

---

## 1. Sintesi esecutiva

Il motore `root-engine` ha fondamenta molto solide:
- **Test e qualità statica**: tutti i test passano senza errori (`114` test su `main`, `137` su `feat/t3.7-woodland-alliance`), `cargo clippy --all-targets -- -D warnings` produce **0 warning** e `cargo fmt --check` è pulito.
- **Determinismo e gestione del caso**: `Rng` (`SplitMix64` con rejection sampling `below()` esatto e Fisher-Yates in `rng.rs`) rispetta rigorosamente l'invariante `stesso seed ⇒ stessa partita`, e l'isolamento degli eventi casuali in `Pending::Chance` rende il motore già predisposto sia al replay contro l'oracolo sia a IS-MCTS (`T4.5`).
- **Separazione setup / ordine di turno**: `GameState::new` distingue già correttamente l'ordine di turno (`Config::factions`, Law 5.1.1) dall'ordine di setup per lettera (Law 5.1.7).
- **Validazione empirica**: su 2 giocatori (Marchesa vs Aquile) le regole base e le 4 mappe sono già state validate contro 105 partite dell'oracolo digitale (`T3.4` + `T3.6`).

Dall'analisi sistematica del codice riga per riga rispetto alla *Law of Root* e ai consumatori Python (`root-py`, `rl/env.py`, `rl/ppo.py`, `tools/training/train_viewer.py`) emergono tuttavia **17 rilievi** (bug latenti in partite a 3+ giocatori, violazioni dell'invariante Markoviano nell'osservazione, una rottura già attiva del `train_viewer` su `feat/t3.7`, un leak informativo sulle carte viste e colli di bottiglia per le future fazioni e per IS-MCTS), molti dei quali sono rimasti invisibili finora perché i log dell'oracolo erano solo a **2 giocatori** (dove le carte Dominio sono rimosse per **Law 5.1.3** e non esistono scelte di bersaglio multi-avversario né reazioni incrociate con una terza fazione).

---

## 2. Tabella riassuntiva dei rilievi

| ID | Gravità | Branch | Area / File principali | Riferimento Law / Piano | Sintesi del problema |
|---|---|---|---|---|---|
| **R1** | **ALTA** | `main`, `t3.7` | `effects.rs`, `victory.rs`, `state.rs` | Law 3.3.1, 3.3.4 | `decree_menu` delle Aquile omette `ActivateDominance` e `TakeDominance` dopo l'avvio/fine del Decreto |
| **R2** | **ALTA** | `t3.7` *(latente `main`)* | `effects.rs`, `battle.rs`, `alliance.rs` | Law 4.1.2, 8.2.4, 8.2.6, 7.8.4, 1.5.4 | I `Favor` rimuovono pezzi con `.retain()` saltando *Outrage* e *Removing Bases*; `remove_piece` assegna il punto del Despota senza verificare se si è in battaglia |
| **R3** | **MEDIA-ALTA** | `main`, `t3.7` | `battle.rs` | Law 1.5.4, 4.3.1, 6.2.3 | `deal_hits` (imboscata) impila `FieldHospital` *prima* di `RemovePieces`, invertendo l'ordine rispetto a `finish_battle` |
| **R4** | **MEDIA** | `main`, `t3.7` | `eyrie.rs` | Law 7.4.3, 1.5.4 | `new_roost_options` salta *A New Roost* se la riserva guerrieri delle Aquile è `< 3` |
| **R5** | **MEDIA** | `main`, `t3.7` | `marquise.rs` | Law 6.5 | `!t.crafted` blocca un secondo `Craft` pre-azione della Marchesa dopo `TaxCollector` / `Codebreakers` / `Craft -> Pass` |
| **R6** | **MEDIA** | `main`, `t3.7` | `state.rs` | Law 3.3.1, 7.4.2, 1.1.3 | Carte persistenti di Birdsong offerte solo a *fine* Birdsong; `BetterBurrowBank` gira prima del check vittoria Dominio |
| **R7** | **BASSA-MEDIA** | `main`, `t3.7` | `state.rs`, `victory.rs`, `rl/ppo.py` | Law 3.3.1, 9.2.8, H.1.2 | Attivare Dominio lascia `vp` sul tracciato (modificabile da `lose_vp` e letto dallo shaping RL $\Phi$) |
| **R8** | **BASSA-MEDIA** | `t3.7` | `rules/movement.rs`, `rules/battle.rs` | Law 1.1.3, M.3.5, 8.2.6, 6.2.3 | Ordine fisso senza scelta del giocatore di turno tra reazioni simultanee (`Ferry` vs `Outrage`, `Outrage` vs `FieldHospital`) |
| **R9** | **BASSA** | `main`, `t3.7` | `state.rs`, `map.rs`, `marquise.rs` | Law 5.1, 6.2.2, V.6.2, 13.7.2 | Fazioni duplicate non rifiutate in `GameState::new`; possibili panic in `Map::from_json`; `can_place` non usato in `marquise.rs` |
| **R10** | **CRITICA** | `main`, `t3.7` | `encoding.rs` | Law 3.3.1, PLAN §2.3 | `Observation` codifica Dominio attivo con un solo bit (`is_some()`), nascondendo **quale seme** (o angoli opposti) faccia vincere |
| **R11** | **ALTA** | `t3.7` *(già rotto)* | `encoding.rs`, `tools/training/train_viewer.py` | PLAN §2.3 | `CLEARING_FEATURES` passa da `50` a `70` su `t3.7`, corrompendo la decodifica dei giocatori `p >= 1` in `train_viewer.py` |
| **R12** | **ALTA** | `main`, `t3.7` | `encoding.rs`, `board.rs`, `state.rs` | Proprietà di Markov, PLAN §2.3 | Mancano nell'osservazione `defender` nei sotto-passi battaglia, `crafters_used`, 6 flag di `TurnState` e le reazioni accodate nello `stack`; il test di osservabilità ha punti ciechi |
| **R13** | **MEDIA-ALTA** | `main`, `t3.7` | `knowledge.rs`, `encoding.rs`, `alliance.rs` | Law 1.2.1, T4.5 IS-MCTS | Leak informativo quando si gioca una copia di carta con duplicato noto/ignoto; assenza di `known_supporters` dopo `Outrage` |
| **R14** | **ALTA** | `main`, `t3.7` | `rl/env.py`, `engine/root-py/src/lib.rs` | Law M.4.3, PLAN T4.4 | `RootEnv` mette in cache `self._adjacency` a inizio partita e ignora i sentieri aperti con `OpenPath` su Montagna |
| **R15** | **ALTA (T3.7)** | `main`, `t3.7` | `replay.rs`, `tools/oracle/oracle_to_replay.py` | PLAN T3.7 | `Projection` non confronta `dominance` / `available_dominance` (necessari a 3+ giocatori) né i campi Alleanza; `"Alliance"` va in panic in `replay.rs` |
| **R16** | **MEDIA** | `main`, `t3.7` | `board.rs`, `state.rs`, `map.rs`, `root-py` | Performance RL / T4.5 IS-MCTS | ~40+ allocazioni `Vec` per `GameState::clone()`, tripla `legal_actions()` per step PyO3 e stato dinamico dentro `Arc<Map>` |
| **R17** | **MEDIA** | `main`, `t3.7` | `state.rs`, `encoding.rs` | Scalabilità T3.8–T3.12 | `state.rs` monolitico (`2.090` → `2.432` righe con 3 fazioni) e `action_names()` accoppiato al formato `Debug` di Rust |

---

## 3. Sezione A — Regole di gioco ed edge case (*Law of Root*)

### R1. [ALTA] Le Aquile non possono attivare né reclamare carte Dominio dopo `ResolveDecree`
- **File**:
  - `main`: `engine/root-engine/src/effects.rs:279-305`, `victory.rs:95-130`, `state.rs:1090-1133`
  - `feat/t3.7`: `engine/root-engine/src/rules/effects.rs:279-305`, `rules/victory.rs:95-130`, `state.rs:1188-1231`
- **Regola**: **Law 3.3.1** (*Activating a Card*: *"During your Daylight, if you have at least 10 victory points, you may activate a dominance card..."*) e **Law 3.3.4** (*Taking Available Cards*: *"During your Daylight, you may spend a card of matching suit to take an available dominance card into your hand"*).
- **Problema**: per le Aquile, `daylight_buttons` offre `ActivateDominance` e `TakeDominance` **solo prima** di cliccare `ResolveDecree`. Una volta entrati nel Decreto (`Step::EyrieDecree`), `decree_menu` (anche quando `finished == true`, prima di `EndDaylight`) offre `TaxCollector`, `OpenPath` e `Codebreakers`, ma **non** `ActivateDominance` né `TakeDominance`, e `Step::EyrieDecree` in `state.rs` non gestisce quei due bottoni.
- **Impatto**: in partita reale le Aquile attivano o prelevano quasi sempre il Dominio *dopo* aver risolto il Decreto (dopo aver raggiunto i 10 VP in Battaglia, conquistato il governo delle 3 radure / angoli opposti con Movimento + Costruzione, o pescato una carta Dominio con `TaxCollector`). Il bug non è emerso finora solo perché i 105 log dell'oracolo di T3.4 e T3.6 erano a 2 giocatori (dove le carte Dominio sono rimosse dal mazzo per **Law 5.1.3**); emergerà subito nei log a 3+ giocatori di T3.7.
- **Soluzione**: aggiungere `dominance_activatable(player)` e `dominance_takeable(player)` a `decree_menu` (almeno a `finished == true`, o tra le colonne come per `TaxCollector` / `Codebreakers`, verificando la finestra esatta nel gioco digitale) e gestire `Button::ActivateDominance` / `Button::TakeDominance` in `Step::EyrieDecree`.

---

### R2. [ALTA] Le carte `Favor` bypassano tutti i trigger di rimozione pezzi + `remove_piece` confonde rimozione generica e punti Despota in battaglia
- **File**:
  - `main`: `engine/root-engine/src/effects.rs:118-145`, `battle.rs:191-227`, `state.rs:986`
  - `feat/t3.7`: `engine/root-engine/src/rules/effects.rs:118-145`, `rules/battle.rs:196-233`, `factions/alliance.rs:189-203`, `state.rs:1084`
- **Regola**: **Law 4.1.2** (effetti immediati), **Law 8.2.6** (*Outrage*: *"Whenever another player removes a sympathy token..."*), **Law 8.2.4** (*Removing Bases*), **Law 7.8.4** (*Despot*: *"in battle"*), **Law 1.5.4** (rimuovere tutti i pezzi prima di innescare gli effetti).
- **Problema**:
  1. `favor()` rimuove guerrieri, edifici e pedine nemiche manipolando direttamente i vettori con `clearing.buildings.retain(...)` e `clearing.tokens.retain(...)`, e chiama esplicitamente solo `self.warriors_removed(owner, c, lost)` e `self.check_eyrie_turmoil()`.
  2. Su `feat/t3.7`, fabbricare *Favor of the Foxes / Rabbits / Mice* contro una radura con Simpatia o Base dell'Alleanza **salta silenziosamente sia `Outrage` (Law 8.2.6) sia `alliance_base_removed` (Law 8.2.4)**: l'Alleanza non riceve carte di Outrage, non scarta i sostenitori del seme/uccello, non dimezza gli ufficiali e non verifica il limite di 5 sostenitori! Lo stesso pattern romperà Giardini delle Lucertole (**Law 10.2.5**), Stazioni della Compagnia del Fiume (**Law 11.2.5.I**), *Price of Failure* del Ducato (**Law 12.2.3**), Raid dei Corvi (**Law 13.7.4**) e Reliquie dei Custodi (**Law 15.2.5**).
  3. Allo stesso tempo, non basta chiamare l'attuale `remove_piece` da `favor()`: in `battle.rs:223-226` (`229-232` su `t3.7`), `remove_piece` assegna +1 VP al `Leader::Despot` senza controllare se siamo **in battaglia** (**Law 7.8.4**), e `turn_state.despot_scored` viene azzerato solo in `Step::BattleDefender` (`state.rs:986` / `1084`). Su `t3.7` `revolt()` chiama già `remove_piece` fuori dalla battaglia (innocuo solo perché l'Alleanza non è le Aquile), ma se le Aquile col Despota giocassero un `Favor` che usa `remove_piece`, otterrebbero illegalmente +1 VP del Despota fuori dalla battaglia (o non lo otterrebbero nella battaglia successiva se non resettato).
- **Soluzione**: estrarre un helper centralizzato di rimozione pezzi con parametro esplicito `in_battle: bool` (oppure spostare il bonus Despota nella risoluzione dei colpi di battaglia), raccogliendo prima tutti i pezzi rimossi simultaneamente e poi impilando tutti i trigger post-rimozione secondo **Law 1.5.4**.

---

### R3. [MEDIA-ALTA] Nell'imboscata (`deal_hits`), `FieldHospital` viene risolto *prima* di `RemovePieces` anziché dopo
- **File**:
  - `main`: `engine/root-engine/src/battle.rs:123-130` vs `battle.rs:154-160`
  - `feat/t3.7`: `engine/root-engine/src/rules/battle.rs:128-135` vs `rules/battle.rs:159-165`
- **Regola**: **Law 1.5.4** (*"If multiple pieces are removed simultaneously and that would trigger effects, remove all pieces before triggering effects"*), **Law 4.3.1** (Imboscata), **Law 6.2.3** (*Field Hospitals*).
- **Problema**:
  - In `finish_battle` (`battle.rs:123-130`), `self.warriors_removed(...)` viene messo sullo stack *prima* di `self.push_remove_pieces(...)`: poiché lo stack è LIFO, `RemovePieces` sta in cima e viene risolto **prima** di `FieldHospital`. Se i colpi in eccesso distruggono il Keep nello stesso colpo, `FieldHospital` vede `keep_clearing == None` e si annulla correttamente (comportamento coperto dal test `marquise.rs:717`).
  - In `deal_hits` (`battle.rs:154-160`, usato da `resolve_ambush`), l'ordine di `push` è **invertito**: prima `push_remove_pieces` e poi `warriors_removed` (in cima allo stack). Se la Marchesa attacca nella radura del proprio Keep avendo solo `1` guerriero + il Keep (senza altri edifici/legno) e subisce `2` colpi di imboscata, `FieldHospital` scatta mentre il Keep è ancora in gioco, salva il guerriero nel Keep e *solo dopo* il 2° colpo dell'imboscata rimuove il Keep!
- **Soluzione**: allineare l'ordine di `push` in `deal_hits` a quello di `finish_battle` (`warriors_removed` sotto, `push_remove_pieces` in cima).

---

### R4. [MEDIA] *A New Roost* delle Aquile viene saltato se i guerrieri in riserva sono meno di 3
- **File**: `engine/root-engine/src/eyrie.rs:201-205` (`factions/eyrie.rs:201-205` su `t3.7`)
- **Regola**: **Law 7.4.3** (*A New Roost*: *"If you have no roosts on the map, place a roost and three warriors in the clearing with the fewest total warriors where all those pieces can be placed"*) combinata con **Law 1.5.4** (*"If you are prompted to place ... pieces, but you cannot do so fully, you must place ... the maximum number possible"*).
- **Problema**: `new_roost_options` controlla `if self.eyrie_roosts_on_map(player) > 0 || self.eyrie_warrior_supply(player) < 3 { return Vec::new(); }`. Se l'ultimo posatoio delle Aquile viene distrutto mentre le Aquile hanno già 18–20 guerrieri sulla mappa (riserva `0..=2`), `new_roost_options` restituisce vuoto: le Aquile non piazzano alcun posatoio e finiscono bloccate in Turmoil automatico ad ogni turno finché qualcuno non uccide i loro guerrieri altrove. Nella Law, la clausola *"where all those pieces can be placed"* distingue le radure bloccate da Keep/Snare o senza slot edificio libero da quelle valide; l'esaurimento parziale della riserva ricade sotto **Law 1.5.4** (`supply.min(3)` guerrieri + 1 Roost).
- **Azione consigliata**: verificare contro `PerformRestoreEyrie.cs` nell'oracolo digitale e piazzare `1` Roost + `eyrie_warrior_supply(player).min(3)` guerrieri.

---

### R5. [MEDIA] Il crafting pre-azione della Marchesa è bloccato da `turn_state.crafted`
- **File**: `engine/root-engine/src/marquise.rs:178` (`factions/marquise.rs:178` su `t3.7`) vs `victory.rs:126` (`rules/victory.rs:126` su `t3.7`)
- **Regola**: **Law 6.5** (*Daylight*: *"First, you may activate craft pieces to craft cards from your hand. Then, you may take up to three actions..."*).
- **Problema**: per le Aquile (`victory.rs:126`), il motore ignora volutamente `turn_state.crafted` prima del Decreto in modo da consentire `Craft -> TaxCollector / Codebreakers / TakeDominance -> Craft` (allineato al gioco digitale, testato in `eyrie.rs:603`). Per la Marchesa invece `marquise.rs:178` controlla `if !t.acted && !t.crafted && !self.craftable(player).is_empty()`. Questo impedisce sequenze legali prima dell'inizio delle 3 azioni (`!t.acted`), come usare `TaxCollector` per pescare una carta fabbricabile dopo aver già fabbricato una carta (o annullare `Craft -> Pass` e poi usare `Codebreakers` prima di fabbricare).
- **Nota anti-stallo**: rimuovere `!t.crafted` (mantenendo `!t.acted && !self.craftable(player).is_empty()`) non può reintrodurre lo stallo infinito `Craft -> Pass`, perché `Step::Craft { first: true }` non ha `Pass` ed esaurisce almeno un laboratorio o scarta/gioca una carta a costo zero.

---

### R6. [MEDIA] Finestra delle carte persistenti di Birdsong e ordine tra `BetterBurrowBank` e vittoria Dominio
- **File**:
  - `main`: `engine/root-engine/src/state.rs:1825-1850, 1881-1905`
  - `feat/t3.7`: `engine/root-engine/src/state.rs:2150-2175, 2206-2230`
- **Regola**: **Law 3.3.1.I–II** (*"win the game immediately ... at the start of your Birdsong"*), **Law 7.4.2** (*Add to the Decree*), **Law 1.1.3** (ordine di effetti simultanei scelto dal giocatore di turno).
- **Problema**:
  1. `Step::BirdsongCards` (`Stand and Deliver!` e `Royal Claim`, il cui testo dice *"In Birdsong, may..."*) viene messo sullo stack **solo dopo** i passi di Birdsong della fazione (`state.rs:1887` / `2212`). Di conseguenza le Aquile non possono usare `Stand and Deliver!` *prima* di `Add to the Decree` per rubare una carta a un avversario e inserirla nel Decreto nello stesso turno (né l'Alleanza può farlo prima di *Revolt* / *Spread Sympathy*).
  2. A inizio turno (`Step::NextTurn`), `Step::BirdsongStart` (`BetterBurrowBank`: *"At start of Birdsong..."*) viene eseguito **prima** di `Step::Birdsong`, che è il passo dove viene controllato `self.dominance_win(self.current)`. In partite a 3+ giocatori, un giocatore che soddisfa già la vittoria immediata di inizio Birdsong per Dominio è costretto a scegliere prima un bersaglio per `BetterBurrowBank` (con potenziale rimescolamento del mazzo) prima che il motore dichiari la vittoria; per **Law 1.1.3**, entrambi gli effetti avvengono *"at the start of your Birdsong"* e il giocatore di turno sceglierebbe sempre di vincere immediatamente.
- **Azione consigliata**: anticipare il check `dominance_win` prima di `BirdsongStart` e verificare su `BirdsongActivations.cs` dell'oracolo se `Stand and Deliver!` / `Royal Claim` siano attivabili anche prima delle azioni di Birdsong di fazione.

---

### R7. [BASSA-MEDIA] Il Dominio attivo non rimuove realmente il segnalino punti dal tracciato (`vp`)
- **File**:
  - `main`: `engine/root-engine/src/state.rs:859-862`, `victory.rs:25-28`, `encoding.rs:251`, `rl/ppo.py:124`, `rl/baselines.py:42`
- **Regola**: **Law 3.3.1** (*"Remove your score marker from the score track. You can no longer score victory points"*), **Law 9.2.8** (Coalizione del Vagabondo: giocatore col minor numero di VP), **Law H.1.2** (tiro controllo Hirelings).
- **Problema**: quando `p.dominance` diventa `Some(suit)`, `score()` blocca correttamente nuovi punti, ma `players[p].vp` conserva il valore precedente (`>= 10`) e `lose_vp()` (`state.rs:859`) continua a decrementarlo (es. durante il Turmoil delle Aquile). Inoltre `game.vp(p)` e `observe()` espongono ancora quel `vp`:
  - in `rl/ppo.py` il potenziale di shaping $\Phi = 0{,}5 \cdot (\text{VP}_{\text{propri}} - \max \text{VP}_{\text{opp}})/30$ e il `greedy_bot` continuano a trattare un giocatore in Dominio come se fosse in corsa ai 30 VP;
  - in T3.8 (**Law 9.2.8**, Coalizione) e T3.12 (**Law H.1.2**, Hirelings) un giocatore in Dominio non ha segnalino sul tracciato punti e non va confrontato tramite il vecchio `vp`.

---

### R8. [BASSA-MEDIA — `feat/t3.7`] Reazioni simultanee risolte in ordine fisso senza scelta del giocatore di turno
- **File**: `engine/root-engine/src/rules/movement.rs:43-46`, `engine/root-engine/src/rules/battle.rs:128-135` (su `feat/t3.7-woodland-alliance`)
- **Regola**: **Law 1.1.3** (effetti simultanei ordinati dal giocatore di turno), **Law M.3.5** (*Ferry*), **Law 8.2.6** (*Outrage*), **Law 6.2.3** (*Field Hospitals*).
- **Problema**:
  1. **Traghetto + Outrage (`movement.rs:43-46`)**: muovendo col Traghetto sulla mappa Lago in una radura con Simpatia, `move_along` chiama prima `use_ferry` (che fa `push(Step::Draw)`) e poi `check_outrage` (che fa `push(Step::Outrage)` sopra `Draw`). Così `Outrage` si risolve **sempre prima** della pesca del Traghetto: cambia chi pesca la prima carta del mazzo e impedisce che la carta pescata col Traghetto sia soggetta a Outrage (o viceversa), senza dare scelta al giocatore di turno.
  2. **Battaglia Marchesa vs Alleanza (`battle.rs:128-135`)**: quando nello stesso combattimento muoiono sia guerrieri della Marchesa sia un gettone Simpatia dell'Alleanza, `RemovePieces` del difensore mette `Step::Outrage` in cima allo stack sopra `Step::FieldHospital`. Se la Marchesa è il giocatore di turno e ha in mano una sola carta del seme della radura, è costretta a cederla a `Outrage` prima di poterla spendere per `FieldHospital`.
- **Azione consigliata**: verificare il comportamento esatto dell'oracolo digitale nei 50 log a 3 giocatori di T3.7 (incluso il caso `OutrageNoCardDraw` quando l'Alleanza è già a `5/5` sostenitori senza Base, `alliance.rs:413-432`).

---

### R9. [BASSA] Validazioni difensive mancanti (`GameState::new`, `Map::from_json`) e `can_place` in `marquise.rs`
- **File**: `state.rs:602-615` (`695-708` su `t3.7`), `map.rs:132, 157`, `marquise.rs` (`factions/marquise.rs`)
- **Dettagli**:
  1. `GameState::new` non rifiuta fazioni duplicate (eccetto `Faction::Generic` per i test): passare `[Faction::Eyrie, Faction::Eyrie]` rompe silenziosamente `lords_of_the_forest()` (che usa `.find()` restituendo solo la prima Aquila); due `Marquise` violano l'unicità del Keep (**Law 6.2.2**).
  2. `Map::from_json` usa `id - first` (`usize`) e indicizza `clearings[a]` senza bounds check: un JSON malformato con ID non contigui o fuori range causa panic invece di un errore gestito.
  3. `marquise.rs` non chiama `self.can_place(player, c)` quando piazza legno in Birdsong, guerrieri in `Recruit` / `FieldHospital` o edifici in `Build`. Finché solo un Keep nemico blocca il piazzamento è innocuo (esiste una sola Marchesa), ma diventerà un bug non appena verranno aggiunti *Scorched Earth* (**Law V.6.2**, T3.8) e *Snare* dei Corvi (**Law 13.7.2**, T3.10).

---

## 4. Sezione B — Osservazioni RL, Proprietà di Markov, Information Leak e Tooling

### R10. [CRITICA] Il seme della carta Dominio attiva è invisibile in `Observation`
- **File**: `engine/root-engine/src/encoding.rs:252` (`main`) / `encoding.rs:273` (`feat/t3.7`)
- **Problema**: lo stato pubblico del Dominio attivo di ciascun giocatore è codificato con:
  ```rust
  f.push(f32::from(u8::from(p.dominance.is_some())));
  ```
  Viene emesso **un singolo float booleano** (`0.0` o `1.0`) anziché il seme (`Fox`, `Rabbit`, `Mouse`, `Bird`). Una volta attivata (**Law 3.3.1**), la carta Dominio non è più né in `hand`, né in `discard`, né in `crafted`, né in `available_dominance`.
- **Impatto**: in qualsiasi partita a 3–5 giocatori (`T4.4`), non appena un giocatore attiva una carta Dominio, **né chi l'ha attivata né gli avversari possono distinguere dall'osservazione se l'obiettivo di vittoria immediata sia governare 3 radure Volpe, 3 Coniglio, 3 Topo o 2 angoli opposti (Uccello)**! La politica RL è letteralmente cieca alla condizione di vittoria della partita.
- **Soluzione**: sostituire il booleano con `f.one_hot(SUITS, p.dominance.map(suit_index))` (4 float: tutti `0.0` se inattivo, `1.0` sul seme attivo).

---

### R11. [ALTA] `feat/t3.7` rompe già `tools/training/train_viewer.py` per disallineamento di `CLEARING_FEATURES`
- **File**: `engine/root-engine/src/encoding.rs:29` (`50` su `main` → `70` su `feat/t3.7`) vs `tools/training/train_viewer.py:52-113`
- **Riferimento**: `PLAN.md` §2.3 (*"per non rompere a ogni task i consumatori come `tools/training/train_viewer.py`, riserviamo fin da ora gli slot o esponiamo un descrittore dei campi da `root_rs`"*).
- **Problema**:
  - Su `feat/t3.7-woodland-alliance`, `BUILDINGS` passa da 4 a 7 e `TOKENS` da 2 a 3: lo stride per giocatore dentro ogni radura passa da `8` (`1 + 1 + 4 + 2`) a `12` (`1 + 1 + 7 + 3`), portando `CLEARING_FEATURES` da `50` a `70`.
  - `tools/training/train_viewer.py:66-111` (`decode_clearings_from_obs`) ha ancora cablati `BUILDING_NAMES` da 4 elementi, `TOKEN_NAMES` da 2 elementi e `base = 9 + p * 8`. Aprendo nel viewer qualsiasi partita generata col motore di `feat/t3.7`, per i giocatori `p >= 1` il viewer legge come `warriors` e `ruler` gli edifici del giocatore `0`, producendo uno stato plancia completamente corrotto.
  - Anche su `main` il commento di `train_viewer.py:69` (`# Indice 49: placed`) è già obsoleto rispetto a `T3.6` (che ha aggiunto `tower`, `ferry`, `closed_paths` agli indici `49..52`, spostando `placed` all'indice `52`, o `72` su `t3.7`).
- **Soluzione**: esporre da `root_rs` un descrittore strutturato (es. `Game.observation_layout()` con offset, `building_names`, `token_names`, `max_players`) letto dinamicamente da `train_viewer.py`, eliminando gli offset magici cablati in Python.

---

### R12. [ALTA] Omissioni non-Markoviane in `Observation` e punti ciechi del test `the_current_step_is_observable`
- **File**:
  - `main`: `engine/root-engine/src/encoding.rs:288-349, 550-583`, `board.rs:52`, `state.rs:518-538`
  - `feat/t3.7`: `engine/root-engine/src/encoding.rs:314-376, 585-618`, `board.rs:58`, `state.rs:609-631`
- **Problema**: l'architettura PPO usa una rete **feedforward** senza memoria ricorrente (`rl/ppo.py`), quindi ogni decisione deve essere strettamente Markoviana rispetto a `Observation`. Mancano invece quattro informazioni essenziali:
  1. **`defender` (e `attacker`) nei sotto-passi di battaglia**: in `Step::BattleEffects` (scelta di *Armorers* o *Brutal Tactics* — che regala +1 VP al difensore!), `Step::BattleFoil` e `Step::RemovePieces`, `step_encoding()` espone solo `clearing` (`[Some(clearing), None]`), ma **non** chi siano `attacker` e `defender`. In partite a 3+ giocatori con 2 o più fazioni nemiche nella stessa radura, la rete non può sapere contro quale nemico stia combattendo!
  2. **`ClearingState::crafters_used` (`board.rs:52` / `58`)**: `Observation` non codifica mai quanti pezzi di crafting di ciascuna radura sono già stati spesi nel turno corrente. Durante `Step::CraftPayAny` (es. *Royal Claim*, costo `4` qualsiasi) o quando Aquile/Alleanza alternano `Craft` con `TaxCollector` / `Mobilize` / `Train`, due stati con laboratori/simpatie identiche sulla mappa ma diverso `crafters_used` producono **esattamente la stessa `Observation`** pur avendo transizioni future diverse.
  3. **Flag di `TurnState` (`state.rs:518-538`)**: `encoding.rs` codifica solo `actions_left`, `extra_actions`, `evening_draws`, `crafted` e `turmoiled`, omettendo `acted`, `recruited`, `tax_collected`, `codebroken`, `stood_and_delivered` e `despot_scored`. Ad esempio, mentre la Marchesa sta risolvendo `Build` o `SpendBird`, la rete non vede se `Recruit` (`turn_state.recruited`) è già stato usato in quel turno.
  4. **Reazioni multiple accodate sotto la cima di `stack`**: quando un `Favor` o una battaglia rimuove guerrieri in più radure e impila più `Step::FieldHospital` (o più `Step::Outrage` su `t3.7`), i pezzi sono **già stati rimossi da `board`**, e `encode_step` codifica solo `self.stack.last()`. La rete non sa se dopo la decisione corrente la attendano altri 0 o 5 `FieldHospital` / `Outrage` già sullo stack (cruciale per decidere dove spendere le proprie carte).
- **Perché `the_current_step_is_observable` non ha intercettato questi casi (`encoding.rs:550-583`)**:
  - la riga `567` (`let Pending::Decision { player: q, .. } = child.pending() else { continue }; if q != p { continue; }`) **scarta qualsiasi transizione che attraversa un nodo `Chance` o una decisione altrui** (es. `BattleDefender -> BattleDice -> BattleEffects`, motivo per cui la perdita di `defender` non viene mai testata!);
  - la riga `574` confronta solo `top_step(&child) == first_step`, ignorando stati che hanno lo stesso `Step` in cima (es. `CraftPayAny`) ma stato interno diverso (`crafters_used`, `turn_state` o profondità dello `stack`) e quindi insiemi `legal_actions()` diversi al passo successivo!
- **Soluzione**: aggiungere `crafters_used` per radura/giocatore, i flag mancanti di `TurnState`, `attacker`/`defender` one-hot durante i passi di battaglia e un contatore/riassunto delle reazioni pendenti nello `stack`; rafforzare il test confrontando anche `(child.legal_actions(), stack.len())` e risolvendo un lancio deterministico fisso attraverso `Pending::Chance`.

---

### R13. [MEDIA-ALTA] Leak informativo sulle carte duplicate (`knowledge.rs`) e assenza di `known_supporters` dopo `Outrage`
- **File**:
  - `main`: `engine/root-engine/src/knowledge.rs:33-38`, `encoding.rs:125-129`
  - `feat/t3.7`: `engine/root-engine/src/rules/knowledge.rs:33-38`, `encoding.rs:146-150`, `factions/alliance.rs:417-420`
- **Regola**: **Law 1.2.1** (informazione privata delle mani e del mazzo Sostenitori), `PLAN.md` §2.3 e `T4.5` (IS-MCTS).
- **Problema 1 — Leak su copie duplicate**:
  - `Player::known` memorizza la coppia `(CardId, [bool; MAX_PLAYERS])` legata all'ID della **carta fisica** (`0..54`), mentre `decode_action` (`encoding.rs:125`) quando traduce `card_kind` seleziona sempre il **primo** `CardId` corrispondente in `hand`.
  - Esempio concreto: il Giocatore 0 ha in mano due copie di *Armorers*: `CardId(5)` (pescata coperta dal mazzo, **ignota** a P1) e `CardId(6)` (rubata a P1 con `Stand and Deliver!`, quindi **nota** a P1). Quando P0 fabbrica *Armorers*, `decode_action` scarta `CardId(5)` e lascia `CardId(6)` in mano a P0. `forget_left_hands` vede che `CardId(6)` è ancora in mano a P0 e continua a mostrarla come nota a P1! Dal punto di vista di un umano al tavolo (**Law 1.2.1**), P0 ha mostrato una copia di *Armorers* e non è lecito dedurre che ne avesse una seconda copia segreta; il motore invece regala a P1 l'informazione illegale che P0 possiede ancora un'altra *Armorers*.
  - **Fix**: quando un giocatore gioca/rivela pubblicamente una carta di tipo `K`, consumare con priorità un `CardId` in mano già noto agli osservatori (o tracciare la conoscenza come conteggio noto per `(observer, kind_index)` limitato dalle copie effettivamente rimaste in mano).
- **Problema 2 — Amnesia sui Sostenitori ceduti per `Outrage` (`feat/t3.7`)**:
  - In `factions/alliance.rs:417-420`, quando il giocatore `p` cede una carta dalla propria mano ai `supporters` dell'Alleanza per `Outrage`, la carta esce dalle mani (`forget_left_hands` la cancella) e `AllianceState` non ha un campo `known_supporters`. Nell'istante successivo `observe(p)` dimentica la carta che `p` stesso ha appena consegnato all'Alleanza (informazione pubblica per `p` e fondamentale sia per prevedere una *Revolt* imminente sia per campionare mondi coerenti in `T4.5` IS-MCTS).

---

### R14. [ALTA] `RootEnv` mantiene in cache una matrice di adiacenza statica sulla mappa Montagna
- **File**: `rl/env.py:35, 76`, `engine/root-py/src/lib.rs:158-166`
- **Regola**: **Law M.4.3** (*Removing Closed Path Markers*), `PLAN.md` `T4.4`.
- **Problema**: in `RootEnv.__init__` (`rl/env.py:35`), `self._adjacency = self.game.adjacency()` viene letta **una sola volta** a inizio episodio e restituita invariata da `observe()` per tutta la partita. Sulla mappa Montagna, quando un giocatore apre un sentiero chiuso con `OpenPath`, il motore Rust aggiorna `self.map.adjacent`, ma la GNN Python continua a fare message passing sul grafo iniziale coi 6 sentieri chiusi!
- **Soluzione**: leggere `self.game.adjacency()` dinamicamente (o aggiornarla quando cambia `closed_paths`), e in vista di `T4.4` esporre il tensore di archi a più canali `(12, 12, E)` (`open_path`, `closed_path`, `river`, `coastal`).

---

## 5. Sezione C — Replay dell'Oracolo (`replay.rs` e `tools/oracle/oracle_to_replay.py`)

### R15. [ALTA per T3.7] Campi mancanti in `Projection` per partite a 3+ giocatori e per l'Alleanza
- **File**: `engine/root-engine/src/replay.rs:55-71, 458-464` (`462-468` su `t3.7`), `tools/oracle/oracle_to_replay.py`
- **Dettagli**:
  1. **Dominio in partite a 3+ giocatori**: `Projection` confronta `hand_size`, `discard_size`, `persistent`, `vp`, `items`, `board` e `decree`, ma **non** confronta `active_dominance` (`player.dominance`) né `available_dominance`. Nei log a 3+ giocatori una carta Dominio giocata o scartata non va né in `discard` né in `persistent`: senza questi due campi il BFS di `replay.rs` perde il vincolo esatto sulla destinazione della carta o non distingue quale Dominio sia stato attivato.
  2. **Alleanza (`feat/t3.7`)**: per chiudere il criterio *"fatto quando"* di `T3.7` (50 partite a 3 giocatori rigiocate fino a fine partita), `replay.rs` deve ancora mappare `"Alliance" => Faction::Alliance` in `faction()` (oggi cade in `panic!("fazione non supportata")` a riga `466`) ed estendere `Projection` con `supporters_count` (o multiset per l'oracolo a informazione completa), `officers`, `Base` e `Sympathy`.

---

## 6. Sezione D — Architettura, Performance (`Clone` / IS-MCTS) e Scalabilità M3

### R16. [MEDIA] Allocazioni heap nel percorso caldo (`GameState::clone`, tripla `legal_actions`, `Arc<Map>`)
- **File**: `board.rs:42-56`, `state.rs:283-310, 560-585, 926`, `map.rs:26-49`, `engine/root-py/src/lib.rs:108-145`
- **Analisi**:
  1. **Costo di `GameState::clone()`**: ogni chiamata a `clone()` (usata intensivamente da `greedy_bot` per ogni azione legale, dal BFS di `replay.rs` fino a `MAX_NODES = 12_000` e dal futuro `IS-MCTS` di `T4.5`) esegue **~40+ allocazioni heap separate**: `board: Vec<ClearingState>` contiene 12 radure ciascuna con `buildings: Vec<Building>` e `tokens: Vec<Token>` (24 `Vec`), `Pending::Decision` contiene `Vec` dentro `Question` (`Buttons(Vec<Button>)`, `Clearings(Vec<usize>)`, ecc.), `EyrieState` usa due `Vec<Leader>` di lunghezza massima `4` (`available`, `deposed`), `available_dominance` è un `Vec<CardId>` di lunghezza massima `4`.
     - **Miglioramento**: usare `[ClearingState; MAX_CLEARINGS]`, piccoli array inline / bitmask per collezioni a cardinalità fissa minima (`Leader` come bitmask `u8`, `available_dominance` come `[Option<CardId>; 4]`, slot edifici max 3 per radura) ridurrà drasticamente il traffico sull'allocatore in MCTS e self-play.
  2. **Tripla generazione di `legal_actions()` ad ogni step Python**: in un singolo passo di rollout (`env.py` + `root-py`), `legal_actions()` viene allocata e ricalcolata **3 volte**: in `action_mask()`, in `decode_action()` e dentro `GameState::apply()` (`if !self.legal_actions().contains(&action)` in `state.rs:926`).
     - **Miglioramento**: introdurre un controllo diretto `Pending::contains(&Action) -> bool` in $O(n)$ sul `Question` già memorizzato in `self.pending` elimina la riallocazione in `apply()`, e `decode_action` può leggere direttamente `self.pending` senza rigenerare il vettore.
  3. **Stato dinamico dentro `Arc<Map>`**: `ferry: Option<usize>`, `closed_paths: Vec<[usize; 2]>` e `Clearing::suit` (quando `random_suits == true`) vivono dentro `Map` condivisa via `Arc<Map>`, costringendo a `Arc::make_mut(&mut self.map)` (deep-clone dell'intera mappa e di `adjacent: Vec<Vec<usize>>`) a ogni partita con semi casuali, a ogni mossa col Traghetto e a ogni `OpenPath`, oltre a cancellare la memoria topologica di quali archi fossero originariamente sentieri chiusi.
     - **Miglioramento**: mantenere `Arc<Map>` puramente statico/immutabile (topologia fissa della plancia) e spostare su `GameState` i soli campi dinamici (`clearing_suits: [Suit; MAX_CLEARINGS]`, `ferry_clearing: Option<u8>`, `open_closed_paths: u8` bitmask). Questo semplificherà anche `map_pieces` (Landmark/Traghetto in `T3.12`) e i canali d'arco di `T4.4`.

---

### R17. [MEDIA] Monoliticità di `state.rs` e fragilità dei nomi azione basati su `Debug`
- **File**: `engine/root-engine/src/state.rs` (`2.090` righe su `main` → `2.432` su `feat/t3.7`), `encoding.rs:100-116`
- **Analisi**:
  1. **Crescita di `state.rs`**: il branch `feat/t3.7` ha già estratto con successo `factions/` e `rules/`, ma `Step`, `apply()` e `advance()` restano concentrati in un unico `match` gigante dentro `state.rs` (+342 righe per una sola fazione). Con 10 fazioni + Esuli e Partigiani + Landmarks + Hirelings + ADSET (`T3.8–T3.12`), `state.rs` supererà facilmente le 5.000–6.000 righe.
     - **Miglioramento**: raggruppare i passi specifici in sotto-enum per fazione (`Step::Marquise(MarquiseStep)`, `Step::Eyrie(EyrieStep)`, `Step::Alliance(AllianceStep)`, `Step::Battle(BattleStep)`) delegando `advance_step` e `apply_step` ai rispettivi moduli in `factions/` e `rules/`.
  2. **`action_names()` legato a `Debug` (`encoding.rs:100-116`)**: `action_names()` costruisce le stringhe con `format!("button:{b:?}")`, `format!("piece:{b:?}")`, ecc. Su `feat/t3.7`, `BuildingKind::Base(Suit)` produce `"piece:Base(Fox)"` (con parentesi), mentre gli altri pezzi sono parole singole (`"piece:Sawmill"`). Usare metodi `as_str()` espliciti e stabili evita rotture silenziose nei parser/log Python quando si rinomina o ristruttura una variante Rust.

---

## 7. Piano d'intervento consigliato (per priorità di milestone)

1. **Subito (nell'ambito di `T3.7` / prima dei 50 replay a 3 giocatori)**:
   - **R2**: unificare la rimozione pezzi con `in_battle: bool` e far passare `favor()` / `revolt()` da lì (attivando *Outrage* e *Removing Bases* sui `Favor`, senza dare VP del Despota fuori battaglia).
   - **R1**: abilitare `ActivateDominance` e `TakeDominance` in `decree_menu` delle Aquile.
   - **R10**: codificare il seme di `p.dominance` come one-hot a 4 valori in `encoding.rs` (4 righe di modifica, impatto critico a 3+ giocatori).
   - **R11**: esporre il layout di `Observation` da `root_rs` e aggiornare `tools/training/train_viewer.py` per ripristinare il funzionamento a 70 feature.
   - **R15** & **R8**: estendere `Projection` e `faction()` in `replay.rs` (Dominio + Alleanza) e verificare sui 50 log dell'oracolo l'ordine esatto di `Ferry`+`Outrage`, `Outrage`+`FieldHospital` e `Stand and Deliver!` in Birdsong (**R6**, **R4**).
2. **Prima di `T4.4` (training RL su 4 mappe e 3–5 giocatori)**:
   - **R12**: completare l'osservabilità Markoviana (`defender` in battaglia, `crafters_used`, flag `TurnState`, reazioni pendenti nello `stack`) e potenziare il test `the_current_step_is_observable`.
   - **R14**: aggiornare dinamicamente l'adiacenza in `rl/env.py` dopo `OpenPath` e introdurre i canali d'arco tipizzati.
   - **R3**, **R5**, **R7**: allineare l'ordine dello stack in `deal_hits`, sbloccare il secondo `Craft` pre-azione della Marchesa e gestire l'uscita dal tracciato `vp` in caso di Dominio attivo.
3. **Prima di `T3.8–T3.12` e `T4.5` (nuove fazioni e IS-MCTS)**:
   - **R13**: correggere il leak informativo sulle copie duplicate in `knowledge.rs` e aggiungere `known_supporters` all'Alleanza.
   - **R9**, **R16**, **R17**: aggiungere `can_place` in `marquise.rs`, spostare lo stato dinamico fuori da `Arc<Map>`, ridurre le allocazioni `Vec` in `GameState::clone()` e spezzare il dispatch di `Step` per fazione.
