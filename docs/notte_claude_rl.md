# Notte del 5-6 dicembre 2026: agente di Claude

> Report storico, entrato in main con T4.9. Il branch è archiviato nel tag
> `archive/exp/claude-overnight-rl` e il worktree `../root-agent-claude` non c'è più: i dati dei run
> citati qui sono in `checkpoints/` del repo principale. Di questo lavoro T4.9 ha portato solo lo
> specchio di `d39e6e1` (commit `f5d9e5a`). Il resto è coperto dal branch di Gemini o non serve: con
> `find_decision` la rete sceglie già il 92,9% dei danni del Vagabondo, quindi `fbe7998` non è stato
> portato.

Branch `exp/claude-overnight-rl` (worktree `../root-agent-claude`), base comune `9f554db`.
Obiettivo: migliorare il 43,2% della `v15` nel benchmark sul gioco digitale (384 partite, protocollo `v15`).

## Agente candidato

Commit `d39e6e1` del branch `exp/claude-overnight-rl`.

- Rete: `checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt` (la `v15`) per Marquise, Eyrie e Alleanza.
- Vagabondo: `checkpoints/ppo_bc20k_2500it_tuber_seed1/best.pt` (la rete della `v14`).
- Ricerca al tavolo invariata nei parametri (32 rollout, top-4, margine 0,1, nostro seggio Hard), ma nei
  rollout le IA avversarie giocano al livello della partita (`--search-match-level`).
- Ponte: i danni del Vagabondo e le carte del Decreto dell'Eyrie li sceglie la rete.
- Ponte: quando il gioco va dove il motore non arriva, lo specchio passa allo stato più vicino invece di
  restare fermo, e il ponte non smette più di sincronizzare.

## Comando del benchmark ufficiale

Dalla cartella del worktree (`root-agent-claude`, accanto a `root agent`), a macchina ferma, sotto il
lock condiviso:

```bash
lockf -k /tmp/root_crossover.lock caffeinate -i uv run --no-sync python tools/oracle/eval_oracle.py \
  --checkpoint "../root agent/checkpoints/ppo_bc20k_5000it_tuber_seed1/best.pt" \
  --faction-checkpoint "vagabond=../root agent/checkpoints/ppo_bc20k_2500it_tuber_seed1/best.pt" \
  --search-rollouts 32 --search-top-k 4 --search-match-level \
  --bottles 8 --games-per-level 128 --seed 10000 --random-suits --keep-logs --search-threads 2 \
  --out checkpoints/claude_bench_final
```

Il `.venv` del worktree ha già `root_rs` compilato dal codice di `d39e6e1`. Se l'ambiente si ricrea, o
dopo una modifica Rust, serve `uv sync --reinstall-package root-rs` (vedi "Problemi notati").

## Benchmark ufficiale

### Primo tentativo (12:14-12:26, interrotto)

Si è fermato a 128 partite su 384: un worker è crashato con un segfault in `root_rs` durante una sync
dello specchio (`search_with_budget` → `gap_of` → `memcmp`), e un worker che cade rompe il pool e ferma
tutte le bottle. L'indirizzo non valido era testo di un nome di carta ("protection racket"): memoria
riusata dopo essere stata liberata. Nel nostro Rust non c'è `unsafe` e il processo aveva un solo thread.
Rigiocando offline le sync delle 8 partite in corso nessuna crasha. Alle 00:17 un altro processo Python,
con un'altra build di `root_rs`, era caduto per memoria corrotta (malloc, `nanov2_guard_corruption_detected`)
nel codice dell'IA della Marquise: il bug sembra precedente a `d39e6e1`, ma non è trovato né corretto.
Dati in `checkpoints/claude_bench_final` (72 vittorie su 128, 56,2%).

### Secondo tentativo (12:40-13:25, completo)

Stesso comando e stesso agente congelato (`d39e6e1`), con uscita in `checkpoints/claude_bench_final_rerun`.
383 partite completate, 1 stallo, 0 errori dei worker, 2 differenze motore/gioco, fedeltà 95,0%. Gemini
dal suo report (`gemini_v16_mixed/latest.pt`), `v15` dal suo run; tutti con gli stessi job per seed.

| | Easy | Medium | Hard | Claude | Gemini | `v15` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Marquise | 59,4% | 56,2% | 59,4% | 58,3% | 66,7% | 41,7% |
| Eyrie | 78,1% | 84,4% | 71,9% | 78,1% | 68,8% | 57,3% |
| Alleanza | 56,2% | 62,5% | 56,2% | 58,3% | 56,2% | 55,2% |
| Vagabondo | 31,2% | 43,8% | 18,8% | 31,2% | 37,5% | 18,8% |
| **Totale** | 56,2% | 61,7% | 51,6% | **56,5%** (217/384) | **57,3%** (220/384) | 43,2% (166/384) |

- Contro Gemini −0,8 punti (z≈−0,2), sotto la soglia di ~7 punti: pareggio. Sulle 200 partite elencate
  nel report di Gemini: 118 vittorie contro 119; vince solo Claude in 43 partite, solo Gemini in 44.
- Contro la `v15` +13,3 punti (z≈3,7); sulle stesse 384 partite vince solo Claude in 104, solo la `v15`
  in 53.
- Gemini ha migliorato la rete, io ponte e ricerca con le reti di `v14` e `v15`: le due strade sono
  indipendenti e si possono sommare.
- Lo stallo (seed 10334, Alleanza, Hard) è come quello del controllo 2: watchdog della mod senza
  messaggi, ponte in attesa, un solo errore di sync.
- Differenze nella verifica offline: seed 10044 (ordine del mazzo dopo un rimescolamento) e seed 10227
  (guerrieri nella radura 5). Anche Gemini ne ha 2, la `v15` nessuna.

## Cosa ho cambiato

### `0dc9d05` Rollout al livello del tavolo e checkpoint per fazione (`T4.5`)

- `RolloutConfig.opponent_difficulty` in `engine/root-ai/src/search.rs`: nei rollout il nostro seggio
  gioca a `difficulty` (Hard), gli altri seggi al livello indicato. Esposto come
  `Game.rollout_values(..., opponent_level=)` e `SearchConfig.opponent_level`.
- `eval_oracle.py --search-match-level`: in ogni partita i rollout usano il livello delle IA del tavolo.
  `--faction-checkpoint vagabond=PERCORSO` sceglie la rete per fazione dell'agente.
- Perché: dalla `v13b` alla `v14` la ricerca ha dato +10,1 punti su Hard, +1,6 su Medium e 0 su Easy, cioè
  ha aiutato solo dove i rollout (tutti Hard) somigliavano al tavolo. Il Vagabondo della `v15` (5000 it.)
  ha fatto 18,8% contro il 30,2% della `v14` (2500 it.), con Hard 6,2% contro 34,4%.

### `fbe7998` Danni del Vagabondo scelti dalla rete (`T4.7`)

- In battaglia lo specchio resta fermo a prima del tiro e il piano si ferma ai dadi: il ponte rispondeva a
  `VagabondDamageActionSelections` col ripiego, cioè il primo oggetto valido. Nei log `v15` gli oggetti più
  danneggiati erano Torcia e Spada.
- `GameState::push_vagabond_damage_order` (Law 9.2.7) mette in cima alla pila i danni per tutti gli oggetti
  integri tranne uno; sul clone la policy dà l'ordine di preferenza. Il ponte lo allinea agli oggetti del
  gioco (stesso stato se c'è, altrimenti stesso tipo) e lo usa per tutti i colpi della battaglia.
- Il gioco a volte chiede due oggetti nella stessa richiesta (`numberToSelect: 2`): gestito.

### `620b556` Carte del Decreto dell'Eyrie abbinate al seme scelto dalla rete (`T4.7`)

- Nel motore l'Eyrie sceglie il seme della carta del Decreto da risolvere (`suit:Fox`, Law 7.5.2), nel gioco
  la carta da esaurire insieme alla radura. Il ponte non abbinava `suit:*` e prendeva la prima carta valida;
  la radura del piano poi spesso non andava più bene per quel seme. L'Eyrie era la fazione con più ripieghi
  (13,8% nella `v15`).
- Ora `suit:*` corrisponde alle carte del seme (i Visir Leali sono uccelli, Law 7.3.4 e 7.7.1), mai alle
  radure. La stessa correzione esiste nel commit `8e02929` del branch
  `feat/t4.4-t4.5-bridge-fidelity-and-mixed-league`, posteriore alla base comune: non l'ho usato, l'ho
  riscritta dalla Law.
- Scritta prima delle 06:00 ma committata alle 09:50: la sessione si è fermata alle 02:36 e l'utente ha
  concesso 3 ore e 30 minuti di lavoro dalla ripresa (09:45).

### `d39e6e1` Lo specchio segue lo stato più vicino quando il gioco diverge (`T4.7`)

Fatta dopo le 06:00, nelle 3 ore e 30 minuti concesse (commit alle 10:41).

- Quando nessun candidato raggiunge la proiezione del gioco (una regola che diverge, o una richiesta del
  gioco dove il motore non si ferma), lo specchio restava all'ultimo stato agganciato. Dopo 6 errori di fila
  il ponte smetteva di sincronizzare per il resto della partita e l'agente decideva da uno stato vecchio.
- Quanto pesa: le partite con almeno 6 errori di sync erano il 17% nella `v15` (6,2% di vittorie) e il
  12,5% nel controllo 1 (24 partite, 1 vittoria), contro circa il 50% di vittorie nelle altre.
- Ora `OracleMirror::sync` (`engine/root-engine/src/replay.rs`), se non aggancia nemmeno ripartendo dalla
  storia, passa al nodo più vicino trovato dalla ricerca e restituisce comunque l'errore. I nodi di prima
  restano in storia, quindi un checkpoint saltato si recupera come prima. Uno stato a partita finita non si
  adotta, perché il ponte smetterebbe di sincronizzare. Il ponte non si arrende più dopo 6 errori.
- Limite: la mod manda i checkpoint delle IA senza aspettare, ma aspetta la risposta a una nostra
  richiesta al massimo 30 s (`DecisionTimeoutMs`), poi chiude la partita. Senza limite, nel rigioco
  l'attesa di una risposta arrivava a 33 s. Ora fra due risposte si tentano al massimo 4 sync fallite
  (`MAX_FAILED_SYNCS_PER_REPLY`); la sync della decisione si fa sempre.

## Numeri

### Controllo in gioco 2 (commit `d39e6e1`, agente finale)

192 partite, `--seed 30000`, 3 bottle, `--search-threads 1`, sotto lock, con lo stesso comando del
benchmark ufficiale tranne bottle, partite, seed e thread. 0 differenze motore/gioco, 0 errori dei
worker, 1 stallo, fedeltà del ponte 94,7%.

| | Easy | Medium | Hard | Totale | Ripieghi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marquise | 37,5% | 56,2% | 37,5% | 43,8% (21/48) | 6,4% |
| Eyrie | 75,0% | 81,2% | 68,8% | **75,0%** (36/48) | **4,5%** |
| Alleanza | 75,0% | 56,2% | 43,8% | 58,3% (28/48) | 4,5% |
| Vagabondo | 37,5% | 31,2% | 31,2% | 33,3% (16/48) | 6,0% |
| **Totale** | 56,2% | 56,2% | 45,3% | **52,6%** (101/192) | **5,3%** |

- 52,6% contro il 42,7% del controllo 1 (z≈1,9) e il 43,2% della `v15` (z≈2,1). I seed sono diversi
  (30000, 20000, 10000) e le bottle 3 invece di 8: per il confronto conta solo il benchmark ufficiale.
- Eyrie 75,0% contro 39,6% nel controllo 1 (z≈3,5) e 57,3% nella `v15` (z≈2,1), con i ripieghi dal 13,4%
  al 4,5%. La correzione del Decreto (`620b556`) è la novità per l'Eyrie rispetto al controllo 1.
- Partite con almeno 6 errori di sync: 20 (10,4%), di cui 6 vinte (30%), contro 1 su 24 (4,2%) nel
  controllo 1 e 4 su 65 (6,2%) nella `v15`. Il conteggio non è identico, perché prima la resa fermava gli
  errori a 6 di fila, ma queste partite ora si giocano. Nelle altre partite: 55,6%, contro 48,2% e 50,9%.
- Vagabondo 33,3% contro 43,8% nel controllo 1: stessa rete e stesso ponte salvo lo specchio, differenza
  dentro il rumore di 48 partite (z≈−1,0).
- Durata media 48,3 s a partita contro 51,0 s nel controllo 1, massimo 100 s: lo specchio che segue il
  gioco non allunga le partite.
- Lo stallo (seed 30078, Alleanza, Medium) è del gioco: la mod segnalava "nessun messaggio da 15s" con
  l'Eyrie avversaria ferma sulla scelta dei Decreti, mentre il ponte era in attesa di messaggi, con un solo
  errore di sync in quella partita. Non è un timeout di una nostra risposta. La `v15` ne aveva 1 su 384.

### Controllo in gioco 1 (commit `fbe7998`, senza la correzione del Decreto)

192 partite, `--seed 20000` (diverso dai 10000 del benchmark ufficiale), 3 bottle, `--search-threads 1`,
sotto lock. 0 stalli, 0 differenze motore/gioco, 0 errori dei worker, fedeltà del ponte 90,7%.

| | Easy | Medium | Hard | Totale | Ripieghi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marquise | 43,8% | 43,8% | 37,5% | 41,7% (20/48) | 8,1% |
| Eyrie | 56,2% | 25,0% | 37,5% | 39,6% (19/48) | 13,4% |
| Alleanza | 31,2% | 75,0% | 31,2% | 45,8% (22/48) | 7,7% |
| Vagabondo | 56,2% | 31,2% | 43,8% | **43,8%** (21/48) | **6,3%** |
| **Totale** | 46,9% | 43,8% | 37,5% | **42,7%** (82/192) | 9,3% |

Confronto con la `v15` (384 partite, seed 10000, 8 bottle, `--search-threads 2`):

- Vagabondo 43,8% contro 18,8% (z≈3,5) e ripieghi 6,3% contro 12,0%: rete da 2500 iterazioni e danni
  scelti dalla rete.
- Marquise, Eyrie e Alleanza insieme 42,4% contro 51,4%. Su Hard per queste tre fazioni l'agente è identico
  alla `v15` (stessa rete, stessa ricerca, `opponent_level="hard"` equivale a prima), eppure il calo lì è
  −12,5 punti, contro −7,3 su Easy/Medium: è ambiente (seed, carico) o rumore, non le modifiche. Usando Hard
  come controllo, i rollout al livello del tavolo valgono circa +5 punti su Easy/Medium, con un errore di
  circa 9: nessun segno di danno.
- Due seed della stessa configurazione distano 3-4 punti su 384 partite (PLAN, `T4.7`), quindi differenze
  sotto i ~7 punti fra benchmark completi sono rumore.

### Specchio bloccato: rigioco delle 24 partite del controllo 1

Le 24 partite del controllo 1 con almeno 6 errori di sync, rigiocate offline dai log con la sola rete
(senza ricerca): 1832 decisioni dell'agente. "Piano disponibile" vuol dire che lo specchio aspettava una
decisione del nostro seggio, quindi la rete poteva proporre una mossa.

| Variante | Piano disponibile | Ripieghi | Errori di sync | Tempo nelle sync | Attesa massima |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prima (resa dopo 6 errori) | 75,5% | 22,8% (417) | 169 | 221 s | non misurata |
| **Limite 4 (scelto)** | **82,1%** | **16,9% (309)** | 586 | 375 s | 9,1 s |
| Limite 6 | 84,1% | 15,4% (282) | 716 | 417 s | 10,9 s |

- Senza limite, sulle prime 6 partite, i ripieghi passano da 145 a 73, ma l'attesa massima di una
  risposta arriva a 33 s, oltre il timeout della mod.
- In 0bb72f11 lo specchio si riaggancia: 2 errori in tutta la partita invece del blocco, ripieghi da 19 a 6.
- Una sync fallita dura al massimo 2,2 s. Il tempo in più è di circa 6 s per partita bloccata, su partite
  di 40-70 s.
- Ho scelto 4 e non 6 perché il guadagno in più è piccolo (27 ripieghi su 1832 decisioni), mentre un
  timeout costa la partita e il riavvio della bottle. Con 8 bottle e 2 thread di ricerca ciascuna le sync
  sono più lente che nel rigioco.

### Tempo di una decisione della ricerca

32 rollout × 4 candidate su 2 thread, stati di metà partita: media 0,23 s e massimo 0,48 s, uguali con
avversari Hard, Medium ed Easy. Il rilevatore di stallo del gioco scatta dopo 45 s senza progressi
(`ROOT_HEADLESS_TIMEOUT`), quindi i rollout al livello del tavolo non aggiungono rischio di stalli.

## Problemi notati e non corretti

- **Memoria corrotta in `root_rs`**, che fa cadere un worker e interrompe tutto il benchmark (vedi
  "Benchmark ufficiale"). Non riprodotto; due casi in 12 ore, in punti diversi del codice.
- **`root_rs` non si ricompilava da solo.** Le `cache-keys` di uv per `engine/root-py` non coprivano i
  sorgenti di `root-ai`: dopo una modifica lì `uv sync` lasciava il modulo vecchio e serviva
  `uv sync --reinstall-package root-rs`. Corretto in T4.9 (`df179d6`).
- **La DLL della mod cambia a ogni run.** `_sync_plugin` in `eval_oracle.py` lancia `dotnet build` a ogni
  esecuzione e l'md5 della DLL cambia perché dentro ci sono l'hash del commit e il percorso del PDB. Il
  codice è lo stesso, ma un controllo "ambiente identico" basato sull'md5 fallisce.
- **Carte di interruzione in difesa** (`ChooseInterruptCards`, Zappatori e Armaioli, effetti dopo il tiro della Law 4.3.4): in
  battaglia lo specchio è fermo e il ripiego le salta sempre. Nel rigioco dei log del controllo 1 sono
  130 ripieghi, la categoria più grande dopo la correzione del Decreto.
- **Altri ripieghi rimasti** (stesso rigioco): Marquise `DaylightActivations` (92) e `ChoicePhase` (61),
  Vagabondo `DaylightChoice` (88) e `Refresh` (83).
- **I log del ponte contengono le richieste di tutti e quattro i seggi.** Per sapere di chi è una
  richiesta si guarda la fazione (attributo 500011) dell'entità `sourceID`; le richieste senza
  `sourceID` vanno al seggio della richiesta precedente. Uno script che conta i ripieghi su tutte le
  richieste mescola l'agente con le IA del gioco.
- **Variabilità fra run più alta del previsto.** Nel controllo 1, su Hard l'agente di Marquise, Eyrie e
  Alleanza è identico alla `v15` ma ha perso 12,5 punti: con 48 partite per cella il rumore è di ±7
  punti per cella, quindi i confronti fra celle singole vanno presi con cautela.
- **Stallo del gioco sui Decreti dell'Eyrie** (controllo 2, seed 30078): l'IA Eyrie del gioco avanza di
  una decisione ogni 15 s, solo quando scatta il watchdog della mod. I messaggi della mod a Python partono
  solo con una richiesta o a buffer pieno (64 KB, `BridgeClient`), quindi Python non riceve nulla e dopo
  75 s registra lo stallo. Il log
  BepInEx è in `checkpoints/claude_check_final/raw_logs/bottle_3/stalls/`.
- Nel commento di `Miss` in `engine/root-engine/src/replay.rs` la prima riga di documentazione è
  finita sopra `MAX_SKIPPED`: solo estetica.
