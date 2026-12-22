# Istruzioni per agenti AI (Gemini, ChatGPT, Claude…)

Leggi questo file **per intero** prima di toccare il codice. `GEMINI.md` è un link a questo file.

## Il progetto in 5 righe
Agente di reinforcement learning per il gioco da tavolo **Root** (Leder Games).
1. **Motore regole in Rust** (`engine/`): veloce, deterministico, testato.
2. **Oracolo**: il gioco digitale ufficiale (in `game/`, solo locale), con una mod che registra le partite. Confrontiamo il nostro motore con quelle partite.
3. **Training RL in Python** (PPO in self-play) sul motore Rust.
4. **Visione**: il telefono inquadra il tavolo e l'agente dice la mossa.

Il piano completo e lo stato dei task sono in `PLAN.md`.

## Regole non negoziabili
1. **Fai solo il task che ti è stato assegnato** (ID tipo `T1.3` in `PLAN.md`). Non aggiungere funzioni, refactoring o "miglioramenti" non richiesti. Se noti un problema altrove, **scrivilo nella risposta**, non correggerlo.
2. **Non committare mai** `game/`, `extracted/`. Il motore Rust è scritto da noi a partire dalla *Law of Root*. 
3. **Ogni regola implementata cita la sezione della Law** in un commento, es. `// Law 6.4.2: Overwork`. Il PDF è in `docs/Root_Base_Law_Oct_2025.pdf`.
4. **Se una regola è ambigua, fermati e chiedi.** Non inventare. Scrivi la domanda citando la sezione della Law.
5. **Prima i test, poi il codice.** Il task è finito solo quando i test passano.
6. **Un commit per ogni task funzionante e testato.** Mai committare con test rossi.
7. **Registra le decisioni in `docs/decisioni.md`** (il formato è in testa al file): ogni scelta che il codice da solo non spiega, cioè alternative scartate, parametri scelti dai dati, esperimenti abbandonati, cose rimosse e deviazioni da quanto concordato. Una decisione che spetta a Pietro va scritta come proposta con lo **Stato** aperto. Quando arriva l'esito, aggiorna la voce esistente invece di aprirne una nuova.

## Come si esegue un task
1. Leggi il task in `PLAN.md`: obiettivo, file da toccare, criterio "fatto quando".
2. Scrivi prima i test che descrivono il comportamento atteso.
3. Implementa il minimo indispensabile per farli passare.
4. Lancia **tutti** i test (comandi sotto). Devono essere tutti verdi.
5. Fai il commit con il formato qui sotto e segna il task come `[x]` in `PLAN.md`.

## Comandi
```bash
uv sync                 # installa l'ambiente Python
uv run pytest -q        # test Python
cd engine && cargo test                                          # test Rust
cd engine && cargo clippy --all-targets -- -D warnings && cargo fmt --check
```
⚠️ Prima di un commit lancia i test **senza pipe** (`uv run pytest -q`, non `uv run pytest -q | tail`):
la pipe nasconde l'exit code e si rischia di committare con test rossi.

## Convenzioni
- **Nomi** (variabili, funzioni, tipi) in **inglese**. **Commenti e documentazione** in **italiano**.
- Rust: niente `unsafe`, niente `unwrap()` fuori dai test, stato del gioco in un'unica struct `GameState` con `Clone`.
- Python: type hints ovunque, `numpy` per gli array, niente dipendenze nuove senza chiedere.
- Casualità: **sempre** tramite il RNG con seed presente nello stato. Stesso seed ⇒ stessa partita.

## Formato dei commit
```
<area>: <cosa fa, all'imperativo>  [T<id task>]

<perché, 1-3 righe se serve>
```
Esempio: `engine: implement Marquise overwork action [T2.4]`

## Nomi dei branch
Formato: `<tipo>/<descrizione-in-kebab-case>`, con `tipo` tra `feat`, `fix`, `exp` (esperimenti), `docs`.
Il nome deve dire **cosa contiene** il branch: l'ID del task da solo non basta.
Se c'è un task, mettilo davanti alla descrizione.
- ✅ `feat/t4.6-per-faction-ppo-networks`, `fix/t5.2-vagabond-ruin-search`, `exp/shared-vs-split-value-head`
- ❌ `feat/t4.1`, `feat/t1.2-t5.2`, `feat/fix`

## Struttura delle cartelle
| Cartella | Contenuto | Nel repo? |
|---|---|---|
| `prototype/` | Primo motore Python (congelato, solo riferimento) | sì |
| `engine/` | Motore Rust: `root-engine` (regole, macchina a stati) | sì |
| `table/` | Assistente al tavolo (`uv run python -m table`, `--lan` per il telefono): segue una partita vera inserita a mano e consiglia le mosse | sì |
| `tests/` | Test Python, divisi per area: `engine/`, `oracle/`, `rl/`, `table/`, `vision/` | sì |
| `tools/` | Script: `oracle/` (gioco digitale, log della mod, replay e benchmark), `training/` (BC, avanzamento, viewer), `vision/` | sì (tranne `tools/bin/`) |
| `data/` | Dati di gioco **fattuali** in JSON (grafo delle mappe, semi, slot, costi e VP delle carte) generati da `tools/oracle/save_reader.py`. Niente testi delle carte né immagini | sì |
| `docs/` | PDF delle regole e note in Markdown, fra cui `decisioni.md` (registro delle decisioni) e `stato_agente_rl.md` | solo i `.md` (i PDF restano locali) |
| `saves/` | Partite salvate dall'assistente al tavolo | **no** |
| `game/` | Copia del gioco digitale | **no** |
| `extracted/` | Dump del codice e degli asset del gioco | **no** |
