# Audit del motore Rust (`engine/`), 02/12/2026

**Branch:** `docs/engine-audit` (da `main` @ `6444f6e`).
**Codice auditato:** `feat/t4.7-oracle-agent-bridge` @ `c3f21c0` unito a `main` @ `6444f6e`. Il
merge cambia solo `AGENTS.md` e `PLAN.md`, quindi i numeri di riga citati valgono per
`feat/t4.7-oracle-agent-bridge`. I percorsi senza prefisso sono relativi a
`engine/root-engine/src/`.
**Perché quel codice e non `main`:** `main` non contiene i 21 commit di T4.7, che hanno già corretto
alcuni bug del motore (sezione 2). Fare l'audit su `main` avrebbe riportato problemi già risolti.

**Metodo:**
1. Lettura completa di `state.rs`, `rules/*`, `factions/*`, `encoding.rs`, `board.rs`, `map.rs`,
   `cards.rs`, `rng.rs` e delle parti rilevanti di `replay.rs` e `root-py/src/lib.rs`.
2. Confronto con la Law di ottobre 2025, capitoli 1–9 e appendici M e V. Il testo è stato estratto
   dal PDF in `docs/`.
3. Verifica dei rilievi della review precedente (`docs/goldfish_review_report.md`, 01/12) sul
   codice attuale.
4. Prove eseguite davvero (sezione 3): test, clippy, fmt, replay dell'oracolo, fuzz a 4–5 giocatori
   e test di riproduzione dei bug nuovi.

Il fuzz e i test di riproduzione sono stati eseguiti in un worktree temporaneo e **non sono nel
repository**. Il codice è in appendice.

**Non coperto:**
- prestazioni (i >200k step/s di `PLAN.md` non sono stati misurati);
- test Python;
- fazioni non ancora implementate (T3.9–T3.12).

---

## 1. Sintesi

- **Il motore è solido sul percorso principale.**
  - Test, clippy e fmt sono verdi.
  - I 105 replay locali dell'oracolo hanno 0 differenze.
  - 720 partite casuali a 4–5 giocatori, con due Vagabondi e coalizioni, finiscono senza panic.
  - La codifica delle azioni resta coerente a ogni passo.
- **Il problema più urgente è di processo, non di regole.** Cinque branch di fix sono pronti ma
  non uniti, e `main` non ha nemmeno le correzioni di T4.7. Chi parte da `main` lavora su un motore
  con bug già corretti altrove.
- **2 bug nuovi confermati da test:**
  - **A1:** con una coalizione (4–5 giocatori), la Rivolta danneggia il Vagabondo partner
    dell'Alleanza. Senza coalizione il comportamento è corretto.
  - **A6:** la Terra bruciata non ferma i piazzamenti del partner di coalizione.
- **3 problemi aperti pesano su T4.5 (IS-MCTS) e T6:**
  - le pescate non sono nodi di caso (A3);
  - le domande saltate rivelano la mano (A2);
  - l'osservazione ha ancora buchi per il Vagabondo (A4).
- **La tabella VP della Simpatia nel motore è corretta.** La plancia ufficiale print-and-play riporta
  +1, +1, +1, +2, +2, +3, +4, +4, +4, +4, come `SYMPATHY_VP`. È il gioco digitale a divergere. Il
  rilievo M4 della review precedente si chiude a favore del motore (sezione 6).
- **4 punti della Law sono ambigui** e serve una tua decisione (sezione 5).

---

## 2. Stato del codice e dei branch

| Branch | Commit motore non in `main` | Cosa corregge | Merge di prova sul codice auditato |
|---|---|---|---|
| `feat/t4.7-oracle-agent-bridge` | 21 commit, tra cui `660263c`, `89022e7`, `8750d6f`, `2d2deef`, `699ed4d`, `c338b4a` | Favori e Terra bruciata risparmiano il partner, ordine delle radure nel Favore, Refresh e danni del Vagabondo, torcia del Falco, rimescolamento ritardato solo nei replay | è la base dell'audit |
| `fix/t3.4-eyrie-emergency-orders-after-stand-and-deliver` | `e9fd133` | Ordini d'Emergenza dopo le carte d'Alba (M5) | pulito |
| `fix/t3.8-vagabond-pawn-opens-closed-paths` | `608b78f` | la pedina apre i sentieri chiusi (M6) | pulito |
| `fix/t3.8-observability-test-with-vagabond` | `a063883` | giocatori coinvolti nei passi del Vagabondo (parte di M1) | pulito |
| `fix/t4.4-per-sample-adjacency` | `27b967f` (Python) | adiacenza per campione nella GNN (M2) | pulito |
| `fix/t3.8-coalition-partner-not-enemy` | `558b973` | partner risparmiato da Favori, Terra bruciata **e Rivolta** | **conflitto** su `factions/alliance.rs`, `rules/effects.rs`, `PLAN.md` |

Con i quattro merge puliti uniti al codice auditato, `cargo test --release` dà 216 test superati e
1 ignorato. I test Python di `27b967f` non sono stati eseguiti.

Il conflitto dell'ultimo branch nasce dal fatto che T4.7 ha riscritto la stessa correzione
(`660263c`), ma solo per Favori e Terra bruciata. **La Rivolta è rimasta scoperta** (A1).

---

## 3. Verifiche eseguite

| Verifica | Risultato |
|---|---|
| `cargo test --release` su `main` | 203 + 4 + 15 superati, 1 ignorato |
| `cargo test --release` sul codice auditato | 214 + 4 + 15 superati, 1 ignorato (il test dei replay, che richiede file locali) |
| `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check` | verdi su entrambi |
| Replay dell'oracolo (`--ignored oracle`, 105 file in `extracted/oracle_replays`) | **105/105 senza differenze**, nessun troncamento, 235 s. **Limite:** sono tutte partite Marchesa–Aquile sull'Autunno, quindi non provano Alleanza, Vagabondo e le altre mappe |
| Fuzz di audit: 3 formazioni (M/E/A/V, M/E/A/V/V, V/M/V/E) × 4 mappe × 60 seed, ordine di turno ruotato | 720/720 partite finite, 107 vinte in coalizione, nessun panic. A ogni decisione: maschera e codifica di tutte le azioni legali, `decode(encode(a))` coerente, `observe` finita per ogni seggio, limiti dei guerrieri rispettati (Law 1.5.3) |
| Unicità degli indici `Step::kind` (`state.rs:751-859`) | 105 indici, nessun doppione |
| Test di riproduzione A1 e A6 | **entrambi falliscono** sul codice auditato: bug confermati |

I test esistenti in `tests/random_games.rs` arrivano al massimo a 3 giocatori. Coalizioni (Law
9.2.8) e due Vagabondi (9.7) oggi non sono mai provati in partite intere.

---

## 4. Rilievi

Gravità:
- **Maggiore:** regola sbagliata in partite reali, oppure blocca un task del piano.
- **Minore:** caso raro con effetto reale.
- **Nit:** solo pulizia o osservazione.

La colonna "Rif." rimanda all'ID della review precedente.

### Maggiori

#### A1. Con una coalizione, la Rivolta danneggia il Vagabondo partner (confermato da test)
- **Rif.:** M3, residuo.
- **Dove:** `factions/alliance.rs:184` e `:187`, funzione `revolt`. I due cicli usano
  `filter(|&p| p != player)` invece di `self.enemies(player)`.
- **Law:**
  - 8.4.1.III: "Remove all *enemy* pieces".
  - Glossario, "Enemy": "Any other player that you are not in a coalition with (9.2.8)".
  - 9.2.2.I: la Full Removal vale "whenever an enemy player uses an effect ... (such as Alliance
    revolts...)".
- **Quando vale:** solo se il Vagabondo è in coalizione (9.2.8, possibile solo a 4+ giocatori).
  Senza coalizione ogni altro giocatore è nemico: la Rivolta colpisce giustamente tutte le altre
  fazioni, Vagabondo compreso, e il codice attuale è corretto.
- **Effetto:** in partite a 4–5 giocatori con il Vagabondo in coalizione con l'Alleanza, la Rivolta
  nella radura della pedina mette in pila `VagabondDamage { player: 3, left: 3 }`. Il partner perde
  3 oggetti. Se fosse in coalizione con un altro giocatore, la Rivolta rimuoverebbe anche quei pezzi
  e quei guerrieri, con i relativi punti.
- **Prova:** test `audit_revolt_spares_the_coalition_partner` in appendice. La pila risulta
  `[..., VagabondDamage { player: 3, left: 3 }, FieldHospital { .. }]`.
- **Correzione:** nel merge di `fix/t3.8-coalition-partner-not-enemy` tenere solo la parte della
  Rivolta, oppure riscrivere i due cicli con `self.enemies(player)`. Aggiungere il test.

#### A2. Le domande saltate rivelano le carte in mano
- **Rif.:** M8, ancora presente.
- **Dove:** `state.rs:2238-2266` (imboscata: si chiede al difensore solo se ha un'imboscata
  adatta). Lo stesso schema c'è per il contro-agguato, gli Ospedali da campo
  (`state.rs:2186-2202`) e l'Oltraggio (`outrage_choices`).
- **Law:** 1.2.1 (le mani sono nascoste).
- **Effetto:** chi vede che la battaglia salta subito ai dadi sa che il difensore non ha imboscate
  del seme. Non conta in self-play con osservazioni separate, ma conta per IS-MCTS (T4.5) e per
  l'app al tavolo (T6), dove l'avversario umano non rivela nulla.
- **Correzione:** prima di toccare il motore, verificare sui log dell'oracolo come si comporta il
  gioco. Poi scegliere: chiedere sempre (con `Pass`) quando la domanda dipende da carte private,
  oppure dichiarare il salto come informazione pubblica e tenerne conto nel campionatore.

#### A3. Le pescate non sono nodi di caso: chi clona lo stato vede le carte future
- **Rif.:** M9, ancora presente.
- **Dove:** `state.rs:3388-3391` (`draw_one` prende `deck[0]`) e `state.rs:2935-2951`. Dopo un
  `Shuffle` l'ordine del mazzo fa parte dello stato.
- **Effetto:** ogni ricerca su una copia dello stato conosce le pescate future. Il bot Greedy
  (`rl/baselines.py`) lo fa già nei rollout (Esattore, Traghetto, pescate delle missioni), mentre
  la docstring dice che non sbircia. Contraddice `PLAN.md` §3 ("tutti gli eventi casuali sono nodi
  espliciti").
- **Correzione (da decidere prima di T4.5), due strade:**
  1. ogni pescata diventa un nodo di caso;
  2. un'API `determinize(viewer)` che ricampiona mazzo, carte ignote, Sostenitori, oggetti delle
     rovine e missioni, coerenti con `known`.

  Intanto correggere la docstring di `rl/baselines.py:10-12`.

#### A4. L'osservazione non è ancora markoviana in alcuni passi del Vagabondo
- **Rif.:** M1, parziale.
- **Già corretto su un branch non unito:** `a063883` aggiunge i giocatori coinvolti (bersaglio di
  Aiuto e Colpo, Alleato, Arbitro, Vagrant).
- **Manca ancora:**
  - il contatore `left` di `VagabondDamage`, `VagabondAllyHits` e `VagabondRefresh`
    (`encoding.rs:555-566`): la rete non sa quanti oggetti deve ancora danneggiare o scoprire;
  - `TurnState.arbiter_offered` e `arbiter`;
  - le radure `from`/`to` in `Step::kind` per `VagabondAllyMove` e `VagabondAllyCount`;
  - l'id della missione in `VagabondImprovise`;
  - con due Vagabondi, quanti oggetti restano sotto ogni rovina: si vede solo il flag `ruin`.
- **Correzione:** estendere i `match` esistenti, senza nuova infrastruttura. Va fatto **insieme** ad
  A10 e al resto di R7, perché ogni modifica dell'osservazione invalida i checkpoint e i dataset di
  behavioral cloning.

#### A5. Tre correzioni pronte non sono nel codice in uso
Non sono nuovi bug: sono rilievi già risolti su branch non uniti. Finché `main` non li contiene, il
training e T4.8 girano con le regole sbagliate.
- **M5:** le Aquile pescano con gli Ordini d'Emergenza anche dopo aver ricevuto una carta da *Stand
  and Deliver!* (`state.rs:3226-3232`: la mano vuota si controlla prima della finestra
  `BirdsongCards`). Law 7.4.1. Corretto in `e9fd133`.
- **M6:** il Vagabondo non può mai aprire un sentiero chiuso (`rules/map_rules.rs:8-11` non conta la
  pedina). Law M.4.3, G.10. Corretto in `608b78f`.
- **M2:** la GNN di PPO vede sempre il grafo iniziale. Corretto in `27b967f`.

### Minori

#### A6. Terra bruciata: il partner di coalizione può ancora piazzare nella radura (nuovo, confermato da test)
- **Dove:**
  - piazzamenti della Marchesa senza `can_place`: `start_placement` (`factions/marquise.rs:132`),
    `build_clearings` (`:259`), `overwork_clearings` (`:353`), `field_hospital` (`:398`, se il
    Mastio è nella radura bruciata);
  - `revolt_options` (`factions/alliance.rs:163`) non controlla `scorched` né `can_place`.
- **Law:** V.6.2 ("Pieces cannot be placed in or moved into the clearing with the F").
- **Effetto:** *Terra bruciata* toglie solo i pezzi nemici. Se lo Scoundrel è in coalizione con la
  Marchesa, la segheria resta e all'Alba successiva il motore ci piazza il legno. Valgono lo stesso
  ragionamento per Costruire, Straordinari e Ospedali da campo, e per l'Alleanza partner (Rivolta
  nella radura bruciata). Il rilievo R9.3 della review precedente ("solo latente") quindi non è più
  latente.
- **Prova:** test `audit_scorched_earth_blocks_placement_by_the_partner` in appendice. Il legno
  nella radura passa da 1 a 2.
- **Correzione:** filtrare con `can_place` nelle quattro funzioni della Marchesa e in
  `revolt_options`. Così si chiude anche il caso del Mastio (Law 6.2.2) per T3.10.

#### A7. `replay.rs` legge `quests.json` dal disco a ogni nodo di ricerca
- **Rif.:** M7, ancora presente.
- **Dove:** `replay.rs:180-188` (`quest_ids`), chiamata da `project_vagabond` (`:331`) e
  `:604`/`:1077`. `data()` (`:811`) usa il percorso fissato a compile time e va in panic.
- **Effetto:** I/O ripetuto nella BFS (fino a 200k nodi per checkpoint, 6k nel mirror live). Una
  wheel `root_rs` usata su un'altra macchina va in panic appena compare un Vagabondo.
- **Correzione:** riusare `quests()` (`factions/vagabond.rs:167`), che usa già `OnceLock` +
  `include_str!`.

#### A8. Il Despota segna punti nelle battaglie istigate dal Vagrant
- **Rif.:** N1, ancora presente.
- **Dove:** `rules/battle.rs:322` usa `dealer`. Due righe sopra, `remover` tiene già conto
  dell'istigatore.
- **Law:** V.4.2 (i pezzi li rimuove il Vagrant), 7.8.4 ("whenever *you* remove").
- **Correzione:** usare `remover` e aggiungere un test.

#### A9. Scelta del partner di coalizione
- **Rif.:** N3, ancora presente.
- **Dove:** `factions/vagabond.rs:416-429`.
- **Problemi:**
  1. Un altro Vagabondo che ha già formato una coalizione resta candidato: `in_coalition` controlla
     solo chi è *partner*, non chi ha *formato* la coalizione. Law 9.2.8: "cannot be in a
     coalition".
  2. Il minimo dei VP considera anche il `vp` congelato di chi ha attivato un Dominio (Law 3.3.1).
- **Correzione:** il punto 1 è certo. Il punto 2 dipende da come si legge la Law: vedi Q5.

#### A10. Il layout di azioni e osservazioni non è stabile
- **Rif.:** M10, ancora presente.
- **Stato:** gli indici `Step::kind` sono unici (verificato), ma nessun test lo garantisce. Gli
  offset si spostano con ogni `Button`, `Step` o `Piece` nuovo. I nomi delle azioni e la proiezione
  dell'oracolo dipendono ancora da `Debug`.
- **Correzione:**
  - aggiungere un test di unicità di `Step::kind`;
  - raccogliere A4, R7 e questo punto in un **unico** cambio di layout, prima del prossimo
    checkpoint di riferimento.

### Nit

| ID | Dove | Rilievo |
|---|---|---|
| A11 | `rules/battle.rs:63`, `encoding.rs:467` | `turn_state.instigator` non si azzera a fine battaglia: la feature osservata resta a 1 per il resto del turno (N2) |
| A12 | `factions/mod.rs:77` | `crafting_piece` raggiunge `unreachable!` per il Vagabondo. Oggi i chiamanti escono prima; con un effetto di carta futuro il motore andrebbe in panic (N5) |
| A13 | `state.rs:2935-2951` | Law 2.1 "If the deck is ever empty, shuffle the discard pile immediately": se mazzo e scarti sono vuoti e poi si scarta una carta, il motore rimescola solo alla pescata successiva. Nel frattempo quella carta resta negli scarti, dove il Tinker potrebbe prenderla (V.2.2). Caso rarissimo (nuovo) |
| A14 | `map.rs:132`, `map.rs:157` | Nessun controllo sui limiti degli indici, e `id - first` può andare in underflow con un JSON malformato. I JSON sono generati dai nostri strumenti (R9.2) |
| A15 | `rl/env.py:88-91` (fuori dal motore) | La ricompensa legge solo `winner`, non `winners`: il Vagabondo in coalizione vincente riceve −1 (N4). Il trainer PPO usa già `winners` |

---

## 5. Domande sulla Law (AGENTS.md regola 4)

Su questi punti il motore ha fatto una scelta che la Law non decide in modo netto. Non li ho
cambiati: serve una tua decisione, meglio se verificata sull'oracolo.

| ID | Dove | Domanda |
|---|---|---|
| Q1 | `rules/effects.rs:229` (`evening_start`) e `rules/movement.rs:27` | *Cobbler* ("at start of Evening, you may take a move") con il Vagabondo: `move_origins` guarda solo i guerrieri, quindi il Vagabondo non può mai usarlo. La Law 4.2 dice che un movimento sposta "warriors **and pawns**". Il Vagabondo può muovere la pedina con il Cobbler? Se sì, deve esaurire uno stivale (9.5.1 parla dell'*azione* Move, non di "un movimento")? |
| Q2 | `factions/vagabond.rs:1092` (`arbiter_for`) | Il motore offre l'Arbitro solo se ha almeno una S integra. La Law V.5.2 non lo richiede, e arruolarlo dà comunque 1 VP all'Arbitro (rilevante in coalizione). L'opzione va offerta anche con 0 S? |
| Q3 | `factions/vagabond.rs:1110`, `BattleMods.swift_strike` | *Swift Strike* (V.9.2: "You may exhaust a S to deal an extra hit") si usa al massimo una volta per lato per battaglia. Il testo non dice "once": si può usare più volte, una S per colpo? |
| Q4 | `factions/eyrie.rs:205` | Nuovo posatoio (7.4.3) con meno di 3 guerrieri nella riserva: oggi nessuna opzione. La 1.5.4 ("place the maximum number possible") direbbe di piazzare il posatoio con i guerrieri rimasti, ma "where all those pieces can be placed" va nella direzione opposta (R4) |
| Q5 | `factions/vagabond.rs:416` | Per la coalizione (9.2.8), chi ha attivato un Dominio va escluso dal confronto "fewer victory points than each other player"? Il suo segnalino non è più sul tracciato (3.3.1) |

---

## 6. Rilievi chiusi e verifiche positive

**M4 (tabella VP della Simpatia): il motore ha ragione.** La plancia ufficiale (`docs/Root PNP
(Final) Faction Boards (Fronts).pdf`, p. 3) riporta i costi 1/1/1, 2/2/2, 3/3/3/3 e i VP +1, +1,
+1, +2, +2, +3, +4, +4, +4, +4. Coincidono con `SYMPATHY_COST` e `SYMPATHY_VP`
(`factions/alliance.rs:16-17`). Quindi `OracleMirror::adjust_vp` (`replay.rs:1248`) non nasconde un
bug del motore: compensa una deviazione del gioco digitale. Proposta:
- registrarla in `PLAN.md` §3.1 tra le eccezioni note, accanto alla fine a 30 VP e al
  rimescolamento ritardato;
- nel benchmark, contare le riconciliazioni dovute a questa eccezione separatamente dalle altre.

**Già chiusi nel codice auditato:**
- M3, Favori e Terra bruciata (`660263c`). La Rivolta resta aperta: vedi A1.

**Regole lette e confrontate con la Law, senza problemi trovati:**
- governo e Signori della Foresta (2.5, 7.2.2);
- sequenza della battaglia: imboscata, sventare, tiro, massimo dei colpi, indifeso, colpi extra
  e ignorati, ordine di rimozione (4.3.1–4.3.6);
- Guerriglia (8.2.2);
- crafting con semi jolly, oggetti esauriti e doppioni (4.1.1–4.1.4);
- punti, parità a 30 e Dominio (3.1–3.3.4, compreso il Dominio uccello preso solo con un uccello);
- Marchesa: Mastio, Ospedali da campo, Costruire con il legno delle radure collegate, Reclutare una
  volta per turno, Straordinari;
- Aquile: Decreto, Tumulto con Nuova covata, Carismatico, Comandante, Disprezzo del commercio;
- Alleanza: Rivolta (a parte A1), Simpatia con Legge Marziale, Oltraggio con mano mostrata,
  rimozione delle Basi, limite dei Sostenitori;
- Vagabondo: Refresh, Slip, Riposo, limite degli oggetti, Aiuto e tracciato delle relazioni,
  Infamia, Esplorazione con due Vagabondi, missioni e Improvvisare, personaggi V.1–V.9;
- mappe: Traghetto (M.3.5), sentieri chiusi (M.4.2–M.4.3), Passo (M.4.4).

Dove la Law rimanda alla plancia, i valori dei tracciati sono stati confrontati con la plancia solo
per l'Alleanza.

---

## 7. Piano consigliato

1. **Unire il lavoro già pronto.** Ordine:
   1. `feat/t4.7-oracle-agent-bridge` in `main`;
   2. i quattro branch puliti (`e9fd133`, `608b78f`, `a063883`, `27b967f`);
   3. per `fix/t3.8-coalition-partner-not-enemy`, risolvere il conflitto tenendo la versione di T4.7
      per Favori e Terra bruciata e aggiungendo solo la Rivolta (A1).

   Verifica: `cargo test`, `uv run pytest -q` e il test dei replay dell'oracolo, tutti verdi.
2. **A1 e A6**, con i due test dell'appendice trasformati in test veri (test prima, poi codice).
3. **Coprire 4–5 giocatori:** aggiungere a `tests/random_games.rs` il fuzz dell'appendice (circa
   12 s in release). È l'unica prova automatica su coalizioni e due Vagabondi.
4. **A7, A8, A9 (punto 1), A11:** correzioni piccole, ciascuna con un test.
5. **Un solo cambio di layout dell'osservazione** (A4, A10, il resto di R7), seguito da un nuovo
   checkpoint di riferimento.
6. **Prima di T4.5:** decidere su A3 (determinizzazione) e A2 (domande che dipendono dalla mano).
7. **Replay dell'oracolo per Alleanza, Vagabondo e le altre 3 mappe** in `extracted/oracle_replays`.
   Oggi la verifica locale copre solo Marchesa–Aquile sull'Autunno, mentre `PLAN.md` cita 684
   partite di T3.8 che qui non sono presenti.

---

## Appendice: test di audit (non nel repository)

Da aggiungere in `mod tests` di `factions/vagabond.rs`. Usano `with_the_alliance()`, già presente:
Marchesa 0, Aquile 1, Alleanza 2, Vagabondo 3, Autunno.

```rust
#[test]
fn revolt_spares_the_coalition_partner() {
    // Law 8.4.1.III, G.8
    let mut g = with_the_alliance();
    g.vagabond_mut(3).coalition = Some(2);
    g.vagabond_mut(3).pawn = Some(3);
    g.board[3].tokens.push(Token { owner: 2, kind: TokenKind::Sympathy });
    g.revolt(2, 3);
    assert!(!g.stack.iter().any(|s| matches!(s, Step::VagabondDamage { player: 3, .. })));
}

#[test]
fn scorched_earth_blocks_placement_by_the_partner() {
    // Law V.6.2
    let mut g = with_the_alliance();
    g.vagabond_mut(3).coalition = Some(0);
    g.vagabond_mut(3).character = Some(Character::Scoundrel);
    let sawmill = (0..12)
        .find(|&c| g.board[c].buildings.iter().any(|b| b.owner == 0 && b.kind == BuildingKind::Sawmill))
        .unwrap();
    g.vagabond_mut(3).pawn = Some(sawmill);
    g.special_action(3);
    let wood = |g: &GameState| g.board[sawmill].tokens.iter().filter(|t| t.kind == TokenKind::Wood).count();
    let before = wood(&g);
    g.start_placement(0, crate::factions::marquise::Placement::Wood);
    assert_eq!(wood(&g), before);
}
```

Fuzz a 4–5 giocatori, da affiancare ai test di `tests/random_games.rs`:
- formazioni `[M, E, A, V]`, `[M, E, A, V, V]` e `[V, M, V, E]`, ruotate di `seed % n`;
- 4 mappe × 60 seed, metà con semi casuali;
- a ogni decisione:
  - ogni azione legale ha un indice con maschera a 1;
  - `decode_action(encode_action(a))` dà lo stesso indice;
  - `observe(v)` ha valori finiti per ogni `v`;
  - guerrieri sulla mappa entro 25 per la Marchesa, 20 per le Aquile e 10 meno gli ufficiali per
    l'Alleanza.
