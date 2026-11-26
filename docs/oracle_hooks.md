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
