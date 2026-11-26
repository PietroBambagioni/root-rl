# Root RL Agent — Piano di implementazione

> Stato: bozza v1 (2026-11-26). Decisioni prese: **PPO self-play + action masking** (opzione A),
> MVP **Marchesato vs Aquile, 2 giocatori, mappa Autunno**, motore headless in Python.

---

## 0. Stato attuale (`engine.py`, 872 righe)

**Cosa c'è:** ambiente PettingZoo AEC con mappa Autunno (12 radure, 20 archi), Marchesato (march,
battle, build, recruit, overwork, tracciati edifici, legna connessa via BFS), Aquile (Decreto,
4 leader, Turmoil, Nidi, Nuovo Nido), battaglia con dadi, mazzo ridotto ai soli semi,
spazio azioni flat da 209 con action mask, osservazione flat da 229, reward shaping sui VP.

**Smoke test** (500 partite random, seed 0..499, invarianti su pezzi/legna/slot/mani):

| Metrica | Valore |
|---|---|
| Crash / maschere vuote / invarianti violati | **0** |
| Esito | 472 terminate a 30 VP, 28 troncate (80 turni) |
| Turni medi / VP medi Gatti–Aquile | 45.7 / 25.3 – 20.7 |
| Throughput (1 core, `observe` incluso) | **~3.7k step/s, ~18 partite/s** |

Base solida: struttura corretta, nessun crash. I problemi sono di **fedeltà alle regole** e
di **decisioni hardcoded** che l'agente dovrebbe prendere.

### Gap e bug trovati (in ordine di priorità)

| # | Problema | Dove | Impatto |
|---|---|---|---|
| 1 | **Rovine assenti**: nel setup base occupano slot anche senza Vagabondo → slot sovrastimati | `AUTUMN_CLEARINGS`, `_empty_slots` | Alto (economia edifici/nidi) |
| 2 | **Dati mappa da verificare** (slot, adiacenze, posizione rovine) contro la plancia ufficiale | `engine.py:49-77` | Alto (tutto dipende da qui) |
| 3 | **Field Hospitals** (Gatti) mancanti | `_apply_hits` | Alto |
| 4 | **Azione extra con carta Uccello** (Gatti) mancante | `_compute_action_mask`, `_step_cats` | Medio |
| 5 | Decisioni prese dal motore invece che dall'agente: scelta leader Aquile (`:208`, `:438`), allocazione colpi su edifici/segnalini (`:326-343`), scarto a fine turno (`:240-246`), tie-break Nuovo Nido (`:406`) | vari | Medio-alto: l'agente non impara parti strategiche |
| 6 | Reward shaping **non potential-based** e asimmetrico (+0.05 / −0.02) → può cambiare la policy ottima | `step`, `:642-649` | Medio |
| 7 | Quantità di movimento discretizzata a {1, metà, tutti}: manca es. "tutti tranne 1" (mantenere il governo) | `_decode_move` | Medio |
| 8 | Mazzo = solo semi → niente **crafting, oggetti, imboscate, dominio, carte persistenti**; Officine e leader Builder senza effetto | mazzo / mani | Alto, ma è Fase 4 |
| 9 | Carisma con 1 solo guerriero in riserva: caso limite non gestito | `:761-762` | Basso |
| 10 | Maschera calcolata 2–3 volte per step (`step`, `observe`, `_advance_eyrie_decree`) | `:455`, `:632`, `:855` | Perf |
| 11 | Osservazione senza info pubbliche: pila degli scarti, leader disponibili | `observe` | Basso-medio |
| 12 | Nessun `clone()` / stato separato dall'env → niente test puntuali, niente ricerca futura | architettura | Medio |
| 13 | `render` stampa due volte | `:872-873` | Banale |

---

## 1. Architettura target (minima)

```
root-agent/
  pyproject.toml          # deps: numpy, gymnasium, pettingzoo, torch, pytest
  root/
    engine.py             # stato + regole PURE (no gym): GameState, legal_mask(), apply(), clone()
    env.py                # wrapper PettingZoo sottile: observe, reward, terminazione
    bots.py               # RandomBot, GreedyBot, (poi) Clockwork
    model.py              # rete policy/value con masking
    ppo.py                # training self-play (stile CleanRL, file singolo)
    league.py             # pool di snapshot avversari + selezione
    evaluate.py           # arena: win-rate per seggio, Elo
  tests/
    test_rules_cats.py  test_rules_eyrie.py  test_battle.py  test_fuzz.py
```

Separare **motore** e **env** serve a tre cose concrete: test delle regole su stati costruiti a
mano, bot a regole fisse che non passano dal wrapper RL, e un `clone()` per una futura ricerca
(MCTS). Spezzo `engine.py` per fazione solo se supera ~1500 righe.

---

## 2. Fasi

### Fase 0 — Setup (½ giornata)
- `git init`, `pyproject.toml`, venv (`uv` o `venv`), `pytest`.
  → verifica: `pytest` gira; lo smoke test sopra diventa `tests/test_fuzz.py`.

### Fase 1 — Motore corretto, livello 1 (3–5 giorni)
1. Estrarre `GameState` (dataclass con array numpy) + `clone()`; RNG nello stato.
   → verifica: stesso seed ⇒ stessa partita bit-a-bit; `clone()` indipendente.
2. Verificare i dati della mappa Autunno (slot, adiacenze, rovine) sulla plancia ufficiale.
   → verifica: test che controlla 12 radure, 4 per seme, numero di slot e archi attesi.
3. Correggere i gap #1, #3, #4, #9, #13.
   → verifica: un test di regola per ciascuno, su uno stato costruito a mano.
4. Trasformare le decisioni hardcoded (#5) in **micro-decisioni dell'agente** (nuove fasi:
   `CHOOSE_LEADER`, `ALLOCATE_HITS`, `DISCARD`, `CHOOSE_ROOST_CLEARING`).
   → verifica: in ogni fase la maschera è esattamente l'insieme delle scelte legali.
5. Cache della maschera per versione di stato (#10).
   → verifica: ≥ 3.5k step/s mantenuti nonostante le regole aggiunte.
- **Done quando:** ~40 test di regole verdi, 100k partite random senza errori né invarianti violati.

### Fase 2 — Baseline e arena (2–3 giorni)
- `RandomBot`; `GreedyBot` (massimizza i VP immediati, tie-break casuale).
- Bot **Clockwork** ufficiali (Gatti e Aquile automa): mi servono le regole Clockwork
  (PDF/testo) da te. **Non le ricostruisco a memoria.**
- `evaluate.py`: N partite per ogni accoppiamento, **entrambi i seggi** separati (il gioco è
  asimmetrico), intervallo di confidenza al 95% sul win-rate.
  → verifica: Greedy batte Random > 90% delle volte su entrambi i seggi.

### Fase 3 — PPO MVP (1–2 settimane)
1. **Env**: osservazione invariata più le info pubbliche (#11). Reward = ±1 terminale più
   shaping potential-based `F = γΦ(s') − Φ(s)`, con `Φ = (VP_me − VP_opp)/30` (#6),
   attenuato fino a 0 durante il training.
2. **Modello**: MLP (2×256 o 3×256) con trunk condiviso, embedding della fazione e due teste
   (policy con logit mascherati a −∞, value). Una sola rete per entrambe le fazioni, perché
   scala meglio quando arrivano altre fazioni.
3. **PPO**: GAE, clip 0.2, entropia annealed, ~12 worker env in multiprocessing (M4 Pro,
   14 core), inferenza su CPU (per un MLP piccolo l'MPS di solito non conviene: va misurato).
4. **Self-play con league**: 70% avversario = policy corrente, 20% snapshot passati
   (uno ogni K update), 10% Greedy/Clockwork. Così si evita il collasso e l'oblio.
5. **Logging**: TensorBoard o W&B con win-rate per seggio contro i bot fissi, Elo tra
   snapshot, lunghezza delle partite e distribuzione delle azioni per fazione.
- **Done quando:** l'agente batte Greedy (e Clockwork, se disponibile) > 60% su **entrambi**
  i seggi, con trend monotono su ≥ 3 seed.
- Stima: 3.7k step/s × 12 core ≈ 40k step/s lordi, quindi 50M step in poche ore inclusa
  l'inferenza. Il collo di bottiglia iniziale è la correttezza, non il calcolo.

### Fase 4 — Carte reali, livello 2 (1–2 settimane)
- Mazzo base da 54 carte **identificate** (non solo semi): crafting (Officine, Nidi),
  oggetti e VP, imboscate in battaglia, carte persistenti principali, dominio.
- Ambito delle carte persistenti da decidere (sono molte): si parte dalle più frequenti.
  → verifica: test per ogni carta implementata; si riaddestra e si confronta contro lo
  snapshot di Fase 3.

### Fase 5 — Scala (dopo)
- Alleanza dei Boschi, Vagabondo, partite a 3–4 giocatori, reward basato sul piazzamento.
- Osservazione a **grafo (GNN)** se si introducono altre mappe (Inverno, Lago, Montagna).
- Opzionale: IS-MCTS a inferenza sopra la rete (opzione B, ora possibile grazie a `clone()`).
- Opzionale: interfaccia per giocare contro l'agente (CLI o web).

---

## 3. Decisioni aperte (2 opzioni ciascuna)

| Decisione | Opzione 1 | Opzione 2 | Raccomandazione |
|---|---|---|---|
| **Linguaggio motore** | Python + profiling mirato (eventualmente Numba sugli hot path) | Core in Rust + PyO3 | **1**: 3.7k step/s bastano per l'MVP. Rivalutare se in Fase 4 si scende sotto ~1k step/s/core |
| **Framework RL** | PPO custom stile CleanRL (~400 righe) | RLlib / TorchRL / Tianshou | **1**: controllo totale su masking e league, debug semplice; con RLlib il multi-agent asimmetrico è macchinoso |
| **Azioni di movimento** | Tenere il flat 209 aggiungendo la modalità "tutti tranne 1" | Micro-decisione in 2 step: arco → quantità esatta (1..N) | **2**: esatta e scalabile; costa più step per partita, ma la maschera resta piccola |
| **Rete per fazione** | Una rete condivisa + embedding della fazione | Una rete separata per fazione | **1** per scalabilità; la 2 solo se la condivisa mostra interferenza |

---

## 4. Rischi

- **Bug di regola sfruttati dall'agente** (reward hacking sul motore). Mitigazione: test,
  replay leggibili (`render`) delle partite vinte, allarme sulle distribuzioni di azioni anomale.
- **Asimmetria**: con il gioco random i Gatti fanno più punti. Il win-rate va sempre letto
  **per seggio**, mai aggregato.
- **Non transitività del self-play**: per questo la league e i bot fissi come ancora di valutazione.
- **Fedeltà delle regole**: le fonti sono la *Law of Root* e i dati ufficiali (che hai il
  permesso di usare). Ogni regola implementata va legata a un test.
