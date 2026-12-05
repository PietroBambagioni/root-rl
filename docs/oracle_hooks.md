# Oracolo: punti di aggancio nel gioco digitale

Riferimento per chi lavora sulla mod `oracle/RootOracle` (BepInEx 6 IL2CPP, HarmonyX).
Classi e firme vengono dal dump Cpp2IL (`tools/oracle/dump_game.sh` → `extracted/cpp2il-cs/DiffableCs`).

## Uscita dei messaggi verso i giocatori (T2.5a) ✅

`Canis.Match.DispatchMessage(AccountID accountID, DWDEvent message, bool shouldStoreDisplayAction = true)`
(assembly `Canis.dll`, file `Canis/canis/Match.cs`).

- È il punto unico in cui il motore delle regole invia un messaggio a **un** giocatore.
  Da qui passa anche `StoreDisplayAction`, che produce le `displayActions` dei salvataggi.
- Serializzazione nel formato del gioco: `Canis.json.JSON.ToJSON(object, bool prettyPrint)`
  (`DwdJson.dll`). Il formato è identico a quello dei salvataggi:
  `{"name":"SequenceMessage","value":{"msg":{"name":"<Tipo>","value":{...}}}}`.
- **Ogni messaggio è inviato 3 volte** in una partita a 2 giocatori: all'umano, all'IA e a un
  destinatario con `AccountID` vuoto (probabile flusso osservatore/server). Da verificare se
  quest'ultimo è senza offuscamento (`Canis/canis/messages/*Obfuscator.cs` nasconde le
  informazioni private per destinatario).
- Il primo messaggio per ogni destinatario è `SerializedGameState`, cioè lo stato completo
  iniziale. Dopo arrivano `AttributeModified`, `EntityMoved`, `EntityAdded`,
  `StartSequence`/`StopSequence` (nome dell'azione), `EffectPlayed` (log testuale),
  `SelectionWithTargetsRequired` (richiesta di scelta all'umano).

Prova: `BepInEx/oracle_logs/20261126_164624.jsonl`, 52 messaggi nel setup di Marchesa vs Aquile.

## Gestione umano/IA (per T2.4b)

Sempre in `Canis.Match`:
- `HumanAccountIDs` (setter protetto), `AIAccountIDs` (setter privato), `IsAIOnly`.
- `GetPreAIDecisionAction(SelectionMessage)`, `StoreAISelectionForLog(string)`, `SelectionRandom`.
- `TuberCanisMatch.Configure(TuberMatchInitData)` (client, `tuber-client`) richiede un umano
  locale: con `isHuman: false` per tutti fallisce (T2.4a).
- Le risposte del client entrano da `MainMessageRouter.handle(object response, string messageName, AccountID)`.

## Partite in serie senza intervento (T2.4b) ✅

Config `BepInEx/config/rootagent.oracle.cfg` nella bottle `root-oracle`:

| Sezione | Chiave | Effetto |
|---|---|---|
| `[Speed]` | `TimeScale` | moltiplicatore di velocità (usato: 10) |
| `[Speed]` | `SkipIntro` | salta le animazioni di apertura (`TuberSplashBehaviour.introAnimations` svuotato) |
| `[Autoplay]` | `Enabled`, `AiLevel` | tutti i seggi a IA: `isHuman=false` all'ingresso di `TuberMatch.Configure`, **dopo** che il client ha trovato il suo umano |
| `[AutoStart]` | `Enabled`, `Games`, `Seed`, `DelaySeconds`, `PostMatchDelaySeconds` | partite in serie dal modello |
| `[Oracle]` | `LogMessages` | log dei messaggi + dump dei dati di partita (`oracle_logs/matchinit_*.json`) |

Modello di partita: `BepInEx/config/rootagent.oracle.match.json`, copia di un file in
`oracle/match_templates/`. È un `TuberMatchInitData` nel formato del gioco (ottenuto con
`MatchInitDump` da una partita creata dal menu). Campi utili: `ChosenMap` (Fall, Winter, Lake,
Mountain), `options.RandomSuits`, `TuberPlayers[].Faction`/`isHuman`/`aiLevel`, `Hirelings`,
`NumLandmarks`. La mod assegna a ogni partita un nuovo `gameID`, `randomSeed` e `createdAt`.

Catena osservata:
1. Avvio: `RunLandingFlow.execute` e `LandingPromptBehaviour.initialize` → dopo `DelaySeconds`
   la mod esegue `CommandUtil.Execute(new PlayOfflineMatch(mid, false))`.
2. Fine partita: messaggio `GameResults` → `GameResultsPromptBehaviour.initialize` (la mod chiama
   `Event_Close()`) → `RunPostMatchFlow.execute`.
3. Il ritorno al menu **non** richiama i due punti di (1): si riparte dopo
   `DelaySeconds + PostMatchDelaySeconds` dall'inizio di `RunPostMatchFlow`.

Tutte le partite di una sessione finiscono nello stesso `oracle_logs/<avvio>.jsonl`:
si separano per `gameID` (T2.5b).

## Istanze parallele (T2.4b) ✅

Una bottle per istanza: `root-oracle`, `root-oracle-2` … `root-oracle-N`.
- `tools/oracle/clone_oracle_bottles.sh N`: copia `root-oracle` (con `cxbottle --copy`, ~13 s per copia,
  1,3 GB l'una), poi azzera salvataggi e log della copia.
- `tools/oracle/run_oracle_pool.sh N`: compila il plugin, lo copia con config e modello di `root-oracle`
  in tutte le bottle, avvia le istanze a 5 s di distanza.
- Con `Seed = 0` ogni istanza sceglie seed casuali. Un seed fisso darebbe la stessa partita in
  tutte le istanze.

Misure (Mac M4 Pro, 48 GB, ×20): circa 1,1 core e 1,35 GB di RAM per istanza, circa 1,35 min a
partita, e 4 istanze non si rallentano a vicenda. Il limite pratico è la RAM libera. Le istanze
mostrano in console una `NullReferenceException` del client in `PlayerTurnSequence`, nei turni
del seggio umano convertito a IA: è solo grafica, il motore e i log non ne risentono.

## Log per partita con istantanee (T2.5b) ✅

`BepInEx/oracle_logs/<gameID>.jsonl`, circa 20.000 righe e 5 MB per una partita a 2:
- `{"seq": n, "to": "<accountID>|''", "store": bool, "msg": {...}}`: ogni messaggio del motore,
  ripetuto per ogni destinatario. Il flusso con `to == ""` è **completo**: contiene le mani di
  tutti i giocatori e l'ordine del mazzo (`Deck`, figli in ordine di pescata).
- `{"seq": n, "snapshot": {...}}`: stato completo del motore prima del messaggio `n`, preso con
  `new SerializeGameState(Match.Playmat, accounts, match).GetState()`, prima di ogni
  `StartSequence "PlayerTurn"` e prima di `GameResults`.

Verifica: `uv run python tools/oracle/oracle_replay.py --log <file>.jsonl`, che applica i messaggi
`to == ""` dallo stato iniziale e confronta a ogni istantanea. Il test
`tests/oracle/test_oracle_replay.py::test_real_game_logs_replay_exactly` controlla i log copiati in
`extracted/oracle_logs/`.

## Decisioni (T2.5c) ✅

Righe aggiuntive nel `.jsonl` della partita, con `seq` uguale a quello del prossimo messaggio:
- `{"seq": n, "request": {...}}`: richiesta all'IA, da `TuberMatch.GetPreAIDecisionAction(SelectionMessage)`.
  `request_player` è la stessa cosa per l'umano, da `Match.SetPlayerSelectionMessage`, e non
  compare in autoplay.
- `{"seq": n, "response": {"counter": c, "msg": {...}}}`: risposta, da `MatchThreadV2.ConsumeCounter`.

| Richiesta | Risposta | Opzioni legali |
|---|---|---|
| `SelectionWithTargetsRequired` | `SelectionWithTargets` | `targetMap`: voce (entità) → `validTargets`, `numberToSelect`, `minimumToSelect` |
| `IntChoiceRequired` (es. `MoveNumber`) | `GameCustomChoice` | numero tra `min` e `amount` |
| `ArchetypeCustomChoiceRequired` (es. leader delle Aquile) | `GameCustomChoice` | indice in `buttons` |

Protocollo osservato:
- Risposta senza scelta, cioè senza `selection` o con lista vuota: vale **"passa"** ed è ammessa
  solo con `forced: false`. Esempi: chiudere il Decreto, `NoActions`.
- Nei **menu** con più voci, per esempio `MarquiseDeCatChoicePhase` (muovi/recluta/combatti),
  l'IA indica la voce con una selezione anche parziale e il motore completa l'azione: Recruit con
  1 radura indicata mette guerrieri in tutte le radure con reclutatore (Law 6.5.3).
- Voci senza bersagli, per esempio `DaylightActivations`: si sceglie l'entità della voce.

## Modalità headless (`HeadlessRunner.cs`, T4.8)

Per raccogliere partite IA-vs-IA (es. dataset `Hard` per Behavioral Cloning / DAgger) senza
il collo di bottiglia di `tuber-client` (animazioni, menu, GPU), `HeadlessRunner` istanzia
direttamente `TuberMatch` dentro `Root.exe -batchmode -nographics`:

- **Attivazione**: `[Headless] Enabled = true` in `rootagent.oracle.cfg`, oppure variabile
  d'ambiente `ROOT_HEADLESS=1` (override via `ROOT_HEADLESS_GAMES`, `ROOT_HEADLESS_SEED`,
  `ROOT_HEADLESS_AILEVEL`, `ROOT_HEADLESS_TEMPLATE`, `ROOT_HEADLESS_OUT`,
  `ROOT_HEADLESS_RANDOM_SUITS`, `ROOT_HEADLESS_LOG`, `ROOT_HEADLESS_TIMEOUT`).
- **Script parallelo**: `tools/oracle/run_oracle_headless.sh <N> <partite_per_istanza> <modello.json> [out_dir] [ai_level] [random_suits]`.
  Avvia `N` processi headless separati (`root-oracle`, `root-oracle-2` …), perché più `TuberMatch`
  nello stesso processo Unity si serializzano sul main thread (~3,5 s/partita con 8 slot contro
  ~4,0 s/partita con 1 slot), mentre processi separati scalano linearmente sui core.
- **Dettagli IL2CPP/Unity**:
  1. `Canis.Match.AIDecisionDelayForSelection` inserisce ~300 ms di attesa artificiale prima di
     ogni decisione IA (~85 s a partita): `HeadlessHooks` la azzera (`null`), portando la partita
     a velocità CPU.
  2. Il delegate passato a `SetMessageDispatcher` è salvato in un campo `static` per evitare che
     il GC .NET lo raccolga mentre il match gira.
  3. In `-batchmode -nographics` il client può chiamare `Application.Quit()` durante splash/landing:
     `HeadlessHooks` lo blocca finché `HeadlessRunner` non ha finito tutte le partite e chiuso
     `MessageLogger`.
  4. In headless `MessageLogger` registra solo il flusso osservatore (`to == ""`, `ObserverOnly`),
     usa un buffer da 64 KB (`Buffered`) e salta gli snapshot completi (`ROOT_HEADLESS_SNAPSHOTS=1`
     per riattivarli): file ~3,5–5 MB invece di ~20 MB e overhead minimo.
- **Prestazioni misurate** (Mac M4 Pro, 4 giocatori, Autunno, IA `Hard`, con logging JSONL attivo):
  **~5 s/partita** per istanza (~11–14 partite/min, **~16×** rispetto alla modalità grafica ×20).
  Con 4–8 istanze headless: ~45–100 partite/min. I log `.jsonl` prodotti hanno lo stesso formato
  di T2.5b/c e passano `oracle_replay.py` e `oracle_to_replay.py` + `replay.rs` a 0 differenze.

## Ponte TCP agente ↔ gioco digitale (`BridgeClient.cs`, T4.4(2) / T4.7)

Attivato in modalità headless impostando `ROOT_BRIDGE_PORT=<porta>` su `127.0.0.1`:
- `HeadlessRunner` mantiene il processo `Root.exe` attivo tra più partite e riceve comandi JSON
  (`start` / `quit`) dal server Python (`tools/oracle/eval_oracle.py`), impostando `isHuman = true` sul
  solo seggio controllato dall'agente e `aiLevel` (`0=Easy`, `1=Medium`, `2=Hard`) sugli altri 3.
- `MessageLogger` inoltra in tempo reale il flusso osservatore (`to == ""`, filtrato per `gameID`)
  e `GetPreAIDecisionAction` invia un `checkpoint` prima di ogni scelta IA avversaria così
  `root_rs.OracleMirror` avanza incrementalmente (`~1 ms/checkpoint`).
- Le richieste al seggio umano arrivano in `OnMessage` incapsulate in `SequenceMessage.Msg`
  (`SelectionMessage`); le risposte JSON (`SelectionWithTargets` / `GameCustomChoice`) vengono
  deserializzate con `Canis.json.JSON.Deserialize` e iniettate in `Update()` tramite
  `_match.Write(respObj, _humanAccount)`. I prompt solo-UI `tuber.canis.undo.*` non vengono
  registrati come `"request"` nel `.jsonl` di replay.
- `VagabondDiscardPatch` (`DecreeMovePatch.cs`) completa la risposta dell'IA del Vagabondo su
  `DiscardItems` fino a `minimumToSelect` (Law 9.6.4, stesso principio di `DecreeMovePatch`), ma
  viene installata **solo in modalità bridge** (`ROOT_BRIDGE_PORT > 0`) per lasciare intatta l'IA
  ufficiale nella raccolta dataset BC (T4.8).
- `BridgeClient` imposta timeout I/O espliciti (`DecisionTimeoutMs = 30 s` su `RequestDecision`,
  `CommandTimeoutMs = 300 s` su `ReadCommand`, `SendTimeoutMs = 30 s`) e `HeadlessRunner` valida
  che `agent_faction` corrisponda a un seggio del template (altrimenti segnala errore su `done`
  senza lanciare 4 IA).
- Il gioco digitale **non è deterministico**: `randomSeed` fissa semi, mazzo e missioni, ma
  ordine di turno, oggetti delle rovine e mosse dell'IA usano altra casualità (verificato con due
  bottle allo stesso seed, 01/12/2026). Per questo il comando `start` accetta `seat_order`
  (fazioni nell'ordine di turno) che `HeadlessRunner` scrive in `PlayerStartingOrder`
  (= posizione nel giro), e `tools/oracle/eval_oracle.py` ruota i seggi in modo bilanciato
  (ogni fazione in ogni seggio, `--games-per-level` multiplo di 16) riportando l'IC95 di Wilson.
