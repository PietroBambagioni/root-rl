# Ripasso: PPO, league e il problema dell'Eyrie (T4.1–T4.3)

Stato al 27/11/2026. Riassunto di cosa abbiamo fatto, perché, e cosa resta aperto.

## 1. Il setup di addestramento

- **Gioco**: Marchesa contro Aquile (Eyrie), mappa Autunno, **semi delle radure casuali** a ogni
  partita (Law A.1). Motore Rust deterministico dato il seed, binding PyO3 (`root_rs`).
- **Azioni**: spazio piatto di 119 indici con maschera. Ogni mossa è una sequenza di
  **micro-decisioni** (bottone → radura → numero…), una per passo della pila del motore.
- **Osservazione**: solo informazione pubblica, dal punto di vista di chi decide.
  12 radure × 50 feature (nodi del grafo) più un vettore globale.
- **Rete** (`rl/ppo.py`, `Policy`): GNN a 2 round sulle radure (media dei vicini lungo i
  sentieri) + MLP sul vettore globale → tronco `z`. Due uscite: logit delle azioni e valore.
  I logit delle azioni "radura" escono dai nodi del grafo.
- **PPO** (stile CleanRL, scritto da noi):
  - una sola rete per entrambe le fazioni (la fazione è nell'osservazione);
  - **GAE lungo la catena di ciascun giocatore**: la "transizione successiva" di una decisione è la
    prossima decisione dello *stesso* giocatore, non quella dell'avversario;
  - ricompensa ±1 a fine partita + **shaping potential-based** Φ = 0,5 · (VP propri − VP del
    miglior avversario)/30, con Φ = 0 a fine partita (Ng et al. 1999: non cambia la policy ottima);
  - **troncamento** a 3000 decisioni con bootstrap del valore (non è un pareggio: altrimenti
    l'agente impara a stallare, come l'exploit Craft → Pass che avevamo trovato).

## 2. Le baseline (T4.1, Gemini)

- `rl/baselines.py`: **Random** e **Greedy** (per ogni azione legale clona lo stato, completa il
  proprio turno con mosse semplici senza risolvere eventi casuali, massimizza la differenza di VP).
- `rl/arena.py`: win-rate per seggio ed Elo. Greedy batte Random ~97–99% su entrambi i seggi.
- **Greedy contro Greedy** (400 partite/seggio, semi casuali): **Marquise 82%, Eyrie 18%**.
  Il matchup, giocato "di corto respiro", favorisce molto la Marquise.
- Ma nei 102 log dell'oracolo le **IA ufficiali** vincono con le Aquile 89 volte: l'Eyrie è forte
  se giocata con un piano lungo sul Decreto.

## 3. Il problema: l'Eyrie impara male

Criterio T4.2: battere Greedy > 60% **su entrambi i seggi**, su 3 seed, con semi casuali.
La Marquise ci arriva subito (94–99%); l'Eyrie no. Tre cause trovate, in ordine di scoperta.

### 3.1 Dinamica del self-play → league (T4.3)
In self-play la Marquise vince ~95%: l'Eyrie impara quasi solo da sconfitte, segnale povero.
**League**: metà delle partite il learner gioca contro un avversario congelato preso da un
**pool** (Random, Greedy, snapshot passati della rete). Le mosse dell'avversario non entrano nel
batch: per il learner sono parte dell'ambiente.

**PFSP** (Prioritized Fictitious Self-Play, AlphaStar, Vinyals et al. 2019):
- si tiene il win-rate p del learner contro ogni avversario, **per seggio** (media mobile);
- l'avversario si sceglie con peso **p(1 − p)**: massimo dove il learner vince metà delle volte
  (avversari né banali né impossibili);
- il learner siede più spesso sul seggio dove vince meno (in pratica ~80% delle partite di league
  da Eyrie);
- una quota fissa (25%) resta a Random e Greedy, così non si diluiscono quando il pool cresce;
- a pool pieno esce lo snapshot inutile per entrambi i seggi (battuto sempre o mai), non il più
  vecchio;
- `best.pt` si sceglie su seed **diversi** da quelli della valutazione finale (altrimenti la
  selezione gonfia il risultato).

### 3.2 Testa delle radure lineare (bug di architettura, `6204f79`)
Con `clearing_logit = Linear([h_c, z])` il logit della radura c è `w_hᵀh_c + w_zᵀz + b`.
Il termine `w_zᵀz` è **uguale per tutte le radure** e nel softmax si cancella: la scelta della
radura non poteva dipendere da *che domanda* era (muovere, combattere, costruire), dalla fazione,
dalla mano o dal Decreto. Correzione: un piccolo **MLP non lineare** su `[h_c, z]`.
Test: cambiando solo il vettore globale cambia l'ordine relativo delle radure (fallisce con la
testa vecchia).

**Lezione generale**: una testa per-nodo che combina embedding locale e contesto globale deve
avere una non-linearità *dopo* la combinazione.

### 3.3 Osservazione non Markoviana (bug di codifica, `731b98c`)
La rete è feedforward, senza memoria tra micro-passi. Ma parte del contesto viveva solo nella pila
del motore e non nell'osservazione: es. in `DecreeAddColumn` la carta scelta è ancora in mano,
quindi la rete sceglieva la **colonna del Decreto senza sapere quale carta** stava piazzando.
Mancavano anche colonna/seme/carte usate in risoluzione del Decreto, colpi o pezzi residui, dadi
tirati, pezzi già piazzati in questo passo.
Correzione: segmento "contesto del passo" nel vettore globale + una feature per radura.

**Invariante di Markov** (test di proprietà in `encoding.rs`): se due stati fratelli (azioni
diverse dalla stessa decisione) sembrano uguali a chi decide, allora sono nello stesso passo.
Con la codifica vecchia il test fallisce proprio sul Decreto.

## 4. Risultati (Eyrie contro Greedy, 400 partite/seggio, 300 iterazioni)

| Variante | Eyrie seed 0 / 1 / 2 | Media | Marquise |
|---|---|---|---|
| Self-play puro | 55 / 62 / 12% | 43% | 91–99% |
| + league uniforme | 71 / 55 / 55% | 60% | 94–99% |
| + correzioni 3.2 e 3.3 | 59 / 59 / 72% | 63% | 94–98% |
| + league PFSP | 59 / 58 / 65% | 61% | 96–99% |

La league ha tolto il crollo (seed 2: 12% → 55%+). Le correzioni e la PFSP sono giuste ma,
a 300 iterazioni, l'Eyrie si ferma intorno al 60%, nel rumore (±2,5% con 400 partite).

## 5. Ipotesi attuale e prossimi passi

**Ipotesi**: manca addestramento, non la league. 300 iterazioni ≈ 2,5 M decisioni; il learning
rate scende linearmente a 0 entro l'ultima iterazione; l'Eyrie saliva ancora verso l'it. 270.

1. **Run lunghe** (1000 iterazioni × 3 seed, ~1 ora in parallelo, Mac acceso e alla corrente:
   col coperchio chiuso a batteria il Mac va in stop e le run si fermano).
2. Se l'Eyrie si ferma ancora: **warm-start con Behavioral Cloning** dai log dell'oracolo
   (l'Eyrie ufficiale vince ~87%), tenendo conto che le micro-decisioni non sono 1:1 (PLAN §3.1).

## 6. Decisioni in sospeso

- Run lunghe (consigliata) vs BC warm-start.
- Merge di `feat/plan-review-v3` con 4 correzioni:
  1. T4.2 dice "batte Random > 95% su entrambi i seggi": falso, Eyrie seed 2 era 86%;
  2. T4.2 esteso alle 4 mappe dipenderebbe da T3.6 (fiumi, sentieri chiusi, Torre, Traghetto non
     sono nel motore): tenere T4.2 su Autunno + semi casuali + ordine di turno alternato;
  3. T4.4 "> 25% in partite a 4" è la parità, non "battere": alzare la soglia (es. > 35%);
  4. normalizzare i vantaggi per fazione: esperimento, non requisito.
- Viewer (`tools/train_viewer.py`): l'HTML pesa ~0,5 MB per partita registrata (una run da 300
  iterazioni ≈ 57 MB). Correzione proposta a Gemini: opzione `--games-every N` / `--last N`.
- Pannello "salute della rete" nel viewer (norme di pesi e gradienti per strato, rapporto
  aggiornamento/peso ~1e-3, ReLU morte, varianza spiegata del valore), poi interpretabilità nei
  replay (salienza per radura, stessa posizione con checkpoint diversi).
- Ordine di turno: oggi la Marquise gioca sempre per prima. Il motore separa già ordine di turno
  (`Config.factions`) e ordine di setup per lettera (Law 5.1.7): basta mescolarlo in `ppo.py` e
  leggere i risultati per fazione.

## 7. Dove trovare le cose

- Codice: `rl/ppo.py` (PPO, league, valutazione), `rl/baselines.py`, `rl/arena.py`,
  `engine/root-engine/src/encoding.rs` (osservazione e azioni), `tools/train_viewer.py`.
- Checkpoint (non in git): `checkpoints/{league,fix,pfsp}_rs_seed{0,1,2}/` con `latest.pt`,
  `best.pt` (solo PFSP), `metrics.jsonl`, `games/`.
- Viewer: `uv run python -m tools.train_viewer checkpoints/pfsp_rs_seed0 -o viewer.html`,
  poi `open viewer.html`.
- Valutazione contro Greedy: `rl.ppo.evaluate(model, cfg, greedy_bot, games=400)`.
