# Oracolo: punti di aggancio nel gioco digitale

Riferimento per chi lavora sulla mod `oracle/RootOracle` (BepInEx 6 IL2CPP, HarmonyX).
Classi e firme vengono dal dump Cpp2IL (`tools/dump_game.sh` → `extracted/cpp2il-cs/DiffableCs`).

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
