# Formato dei salvataggi del gioco digitale (T1.5)

Documentazione della struttura dei file di salvataggio di **Root** (Dire Wolf Digital, Unity IL2CPP)
e tabella completa degli ID numerici degli attributi (`AttributeDefinition`).

## 1. Posizione e struttura dei file

Nella bottle CrossOver i salvataggi delle partite offline si trovano in:

```text
drive_c/users/crossover/AppData/LocalLow/Dire Wolf Digital/Root/savedgames/
├── _GameMetaData
└── <gameID>.json
```

Copie locali di riferimento (escluse dal repository tramite `.gitignore`) sono archiviate in `extracted/saves/`.

### 1.1 `_GameMetaData`

File JSON con l'elenco degli account offline (`offlineIDs`) e il dizionario `gamesMeta[<gameID>]`:
- `options.ChosenMap`: mappa scelta (`"Fall"`, `"Winter"`, `"Lake"`, `"Mountain"`);
- `options.RandomSuits`: `"True"` o `"False"` (semi delle radure casuali o stampati);
- `options.scenario`: es. `"StandardSolo"`;
- `players`: dizionario `AccountID -> { faction, color, isHuman, aiLevel }`.

### 1.2 `<gameID>.json`

Ogni salvataggio contiene le seguenti chiavi principali:

| Chiave | Tipo | Descrizione |
|---|---|---|
| `gameID` | `str` | UUID della partita |
| `createdAt` | `int` | Timestamp Unix (ms) di creazione della partita |
| `lastPlayed` | `int` | Timestamp Unix (ms) dell'ultimo aggiornamento |
| `turnNumber` | `int` | Numero del turno corrente (`0` al setup) |
| `activePlayer` | `str` | `AccountID` del giocatore di turno |
| `selectionPlayers` | `list[str]` | `AccountID` dei giocatori a cui è richiesta una scelta |
| `scenarioKey` | `str` | Scenario della partita (es. `"StandardSolo"`) |
| `matchType` | `int` | Tipo di partita (`1` = locale/offline) |
| `orderedPlayers` | `list[dict]` | Giocatori nell'ordine di turno (`accountID`, `faction`, `isHuman`, `aiLevel`, `turnOrder`) |
| `currentState` | `dict` | Istantanea completa dell'albero delle entità (`currentState.value.entities`) |
| `playerStates` | `dict` | Per ciascun `AccountID` umano: `displayActions`, cioè la coda di messaggi (`SequenceMessage`) avvenuti dopo il salvataggio precedente |

## 2. Albero delle entità (`currentState.value.entities`)

Ogni nodo dell'albero ha la forma:

```json
{
  "entityID": "<uuid>",
  "entityName": "BoardNode_0",
  "attributes": [
    {"name": 500000, "value": "Clearing", "modValue": null}
  ],
  "children": [ ... ]
}
```

- **Nota sulla serializzazione**: il motore omette gli attributi con valore vuoto o nullo; nel confronto
  tra stati (`tools/oracle/oracle_replay.py`), una lista vuota `[]` equivale all'assenza dell'attributo.
- **Gerarchia principale sotto `TuberPlaymat` (radice)**:
  - `Board`: contiene `BoardNode_0..11` (radure), `BoardNode_12..` (foreste), `BoardPath_i,j` (sentieri) ed eventuali `ClosedPath`;
    i pezzi in gioco (`Warrior`, edifici, segnalini, `Ruin`, `Ferry`, `Tower`, pedina `Vagabond`) sono figli del rispettivo `BoardNode`;
  - `Deck`, `Discard`: mazzo condiviso (figli ordinati in ordine di pescata nel flusso completo) e pila degli scarti;
  - `ItemArea`, `CraftedItemArea`, `RuinsItemArea`: riserva degli oggetti sulla plancia;
  - `DominanceArea`: carte Dominio scartate e disponibili per essere reclamate (Law 3.3.4);
  - `QuestDeck`, `ActiveQuests`, `DiscardQuests`: mazzo e missioni attive del Vagabondo;
  - `<Faction>Player` (es. `MarquiseDeCatPlayer`, `EyrieDynastiesPlayer`): nell'ordine dei figli di `TuberPlaymat` corrispondente all'ordine di turno;
    contengono `Hand`, `ItemArea`, `PersistentArea`, `Supporters`, `Officers`, `BuildingsArea` (`Sawmills`, `Workshops`, `Recruiters`, `Roosts`, `Bases`),
    `SupplyArea`, `ActiveLeader`, `RecruitDecree`, `MoveDecree`, `BattleDecree`, `BuildDecree`, ecc.;
  - `Abilities`: abilità globali di turno e regole base (`MarchAbility`, `BattleAbility`, `CraftAbility`, ecc.);
  - `LogHolder`: contiene l'attributo `600003` (`GameLogs`);
  - `UndoStack`: contiene l'attributo `190088` con i punti di ripristino per il comando Annulla.

## 3. Tabella degli attributi presenti nei salvataggi e nei log (`T1.5`)

Tutti i **130 ID** osservati nei salvataggi (`extracted/saves/`, `extracted/saves_root-oracle/`, `extracted/t24a_backup/`)
e nei log dell'oracolo (`extracted/oracle_logs/`), decodificati dai costruttori statici di
`CoreAttributes`, `TCAttributes` e `TuberAttributes` in `GameAssembly.dll`.

| ID | Attributo C# (`Classe.Campo`) | Tipo C# | Tipo JSON | Entità in cui compare | Descrizione |
|---|---|---|---|---|---|
| `10020` | `TuberAttributes.CardImage` | `String` | `str` | `Playable` | Chiave univoca dell'illustrazione/archetipo della carta o leader (es. `bird_brutaltactics`). Usata in `save_reader.py` e `oracle_to_replay.py`. |
| `10140` | `CoreAttributes.Name / TCAttributes.Name` | `LocalizableText` | `dict` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `Playable`, `TuberPlaymat`, `+2` | Chiave di localizzazione del nome dell'entità (`{"id": "root.cardname..."}`, o `root.eyrie.loyalvizier` per i Visir). |
| `10330` | `TCAttributes.Level` | `Nullable`1<Int32>` | `int` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Livello del giocatore o dell'IA (`TCAttributes.Level`). |
| `10362` | `CoreAttributes.ClientPlatform` | `String` | `str` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Piattaforma client del giocatore (es. `WindowsPlayer`). |
| `10363` | `CoreAttributes.ClientVersion` | `String` | `str` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Versione del client di gioco (es. `2.1.5.2761`). |
| `100080` | `CoreAttributes.BadSelections` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer` | Conteggio di selezioni non valide (`BadSelections`). |
| `100082` | `CoreAttributes.PlayerTurnTimer` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `+1` | Timer del turno del giocatore in secondi (`PlayerTurnTimer`). |
| `100083` | `CoreAttributes.IsSetupPhase` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `TuberPlaymat` | Indica se la partita è ancora nella fase di setup iniziale (`IsSetupPhase`). |
| `100085` | `TCAttributes.PendingSelections` | `List`1<PendingSelection>` | `list` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Selezioni dell'interfaccia in attesa per il giocatore (`PendingSelections`, ignorato nel diff di `oracle_replay.py`). |
| `100086` | `TCAttributes.LastPendingSelections` | `List`1<PendingSelection>` | `list` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Ultime selezioni in attesa (`LastPendingSelections`, ignorato nel diff di `oracle_replay.py`). |
| `100087` | `TCAttributes.LastCompletedSelection` | `PendingSelection` | `dict` | `(UndoStack)` | Ultima selezione completata salvata dentro un record di undo (`LastCompletedSelection`). |
| `100088` | `CoreAttributes.PlayerTurnTimerPadding` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `+1` | Margine extra in secondi per il timer di turno (`PlayerTurnTimerPadding`). |
| `100100` | `TCAttributes.Hidden` | `Visibility` | `dict` | `BlackMarketPilesArea`, `Box`, `Deck`, `Discard`, `+6` | Visibilità dell'entità contenitore (`Hidden`, es. `{"DefaultVisibility": false}`). |
| `100101` | `TCAttributes.DescendantsHidden` | `DescendantsHidden` | `dict` | `BlackMarketPilesArea`, `Box`, `Deck`, `Discard`, `+5` | Regola di visibilità dei figli (`DescendantsHidden`, es. `AllDescendantsHidden` per mazzo, o `HiddenExceptOwner` per la mano). |
| `190088` | `TCAttributes.UndoStack` | `List`1<UndoableSelection>` | `list` | `UndoStack` | Pila delle selezioni annullabili con Undo (`UndoStack`, ignorato nel diff di `oracle_replay.py`). |
| `190089` | `TCAttributes.UndoEffects` | `List`1<UndoableEffect>` | `list` | `(UndoStack)` | Lista degli effetti annullabili dentro un nodo `UndoStack` (`UndoEffects`). |
| `300093` | `TCAttributes.IsAIPlayer` | `Nullable`1<Boolean>` | `bool` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Indica se il giocatore è controllato dall'IA (`IsAIPlayer`). |
| `500000` | `TuberAttributes.NodeType` | `Nullable`1<NodeTypes>` | `str` | `BoardNode` | Tipo di nodo della mappa: `"Clearing"` (radura) o `"Forest"` (foresta). Usato in `save_reader.py`. |
| `500001` | `TuberAttributes.Suit` | `Nullable`1<Suits>` | `str` | `Base`, `BoardNode`, `Playable` | Seme (`"Fox"`, `"Rabbit"`, `"Mouse"`, `"Bird"`) di radura, carta o base. Usato in `save_reader.py`. |
| `500002` | `TuberAttributes.Index` | `Nullable`1<Int32>` | `int` | `BoardNode`, `Playable`, `UndoNode` | Indice numerico della radura (`0..11`) o della foresta (`12..`). Usato in `save_reader.py`. |
| `500003` | `TuberAttributes.BuildableSpots` | `Nullable`1<Int32>` | `int` | `BoardNode` | Numero di slot edificabili nella radura (`1..3`, incluse eventuali rovine). Usato in `save_reader.py`. |
| `500004` | `TuberAttributes.StartingLocation` | `Nullable`1<Boolean>` | `bool` | `BoardNode` | Indica se la radura è una radura d'angolo (`StartingLocation` / corner). Usato in `save_reader.py`. |
| `500005` | `TuberAttributes.ItemType` | `Nullable`1<ItemTypes>` | `str` | `TuberItem` | Tipo di oggetto (`"Sack"`, `"Boot"`, `"Crossbow"`, `"Hammer"`, `"Sword"`, `"Teapot"`, `"Coins"`). |
| `500006` | `TuberAttributes.Neighbors` | `EntityID[]` | `list` | `BoardNode`, `BoardPath` | Lista degli `entityID` dei nodi adiacenti via sentiero (radure e foreste). Usato in `save_reader.py`. |
| `500007` | `TuberAttributes.Phase` | `Nullable`1<Phases>` | `str` | `(AttributeModified)`, `BattleAbility`, `CraftAbility`, `MobilizeAbility`, `+6` | Fase corrente del turno o dell'abilità (`"Setup"`, `"Birdsong"`, `"Daylight"`, `"Evening"`). |
| `500008` | `TuberAttributes.BuildingType` | `Nullable`1<BuildingTypes>` | `str` | `Base`, `Recruiter`, `Roost`, `Ruin`, `+2` | Tipo di edificio (`"Sawmill"`, `"Workshop"`, `"Recruiter"`, `"Roost"`, `"Base"`, `"Ruin"`...). |
| `500009` | `TuberAttributes.PieceType` | `Nullable`1<PieceTypes>` | `str` | `Base`, `Keep`, `Playable`, `Recruiter`, `+9` | Categoria del pezzo/entità (`"Warrior"`, `"Building"`, `"Token"`, `"Item"`, `"Card"`, `"Pawn"`). |
| `500010` | `TuberAttributes.TokenType` | `Nullable`1<TokenTypes>` | `str` | `Keep`, `Sympathy`, `Wood` | Tipo di segnalino (`"Keep"`, `"Wood"`, `"Sympathy"`, `"Tunnel"`, `"Plot"`...). |
| `500011` | `TuberAttributes.Faction` | `Nullable`1<Factions>` | `str` | `Base`, `EyrieDynastiesPlayer`, `Keep`, `MarquiseDeCatPlayer`, `+13` | Fazione proprietaria dell'entità o del giocatore (`"MarquiseDeCat"`, `"EyrieDynasties"`, `"WoodlandAlliance"`, `"Vagabond"`...). |
| `500012` | `TuberAttributes.DecreeList` | `DecreeTypes[]` | `list` | `BattleDecree`, `BuildDecree`, `MoveDecree`, `Playable`, `+1` | Colonne del Decreto o azioni associate (`["Recruit", "Move", "Battle", "Build"]`). |
| `500013` | `TuberAttributes.StatusList` | `Statuses[]` | `list` | `(AttributeModified)`, `ClosedPath`, `Ferry`, `Playable`, `+4` | Stati attivi sul pezzo o oggetto (es. `["Exhausted"]`, `["Damaged"]`). |
| `500014` | `TuberAttributes.ItemList` | `ItemTypes[]` | `list` | `Playable` | Oggetti conferiti dal crafting della carta (`ItemList`). Usato in `save_reader.py`. |
| `500015` | `TuberAttributes.AbilityType` | `Nullable`1<AbilityTypes>` | `str` | `ActivateDominanceAbility`, `CardCraftAbility`, `ClaimDominanceAbility`, `CodeBreakersAbility`, `+10` | Categoria dell'abilità (`"PlayAbility"`, `"CraftAbility"`, `"PersistentAbility"`...). |
| `500016` | `TuberAttributes.CraftCost` | `Suits[]` | `list` | `Playable` | Costo di crafting della carta come lista di semi (`CraftCost`, `"Bird"` = jolly). Usato in `save_reader.py`. |
| `500017` | `TuberAttributes.VictoryPoints` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `Playable`, `+3` | Punti vittoria (VP) del giocatore o punti ottenuti dal crafting della carta. Usato in `save_reader.py`. |
| `500018` | `TuberAttributes.CraftingType` | `Nullable`1<CraftingTypes>` | `str` | `Playable` | Tipo di effetto di crafting della carta (`"Immediate"`, `"Persistent"`, `"Dominance"`, `"Item"`). Usato in `save_reader.py`. |
| `500019` | `TuberAttributes.RemainingActions` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `UndoNode`, `+2` | Azioni rimanenti nella fase corrente (`RemainingActions`). |
| `500020` | `TuberAttributes.Winner` | `AccountID` | `str` | `(AttributeModified)`, `TuberPlaymat` | `AccountID` del vincitore della partita (`Winner`). |
| `500021` | `TuberAttributes.AbilityIDs` | `List`1<AbilityID>` | `list` | `Playable` | Lista degli `AbilityID` associati a una carta o entità (`AbilityIDs`). |
| `500022` | `TuberAttributes.GameText` | `LocalizableText` | `dict` | `Playable` | Chiave di localizzazione del testo della carta (`GameText`). |
| `500023` | `TuberAttributes.CombatDetails` | `CombatInfo` | `dict` | `(AttributeModified)`, `TuberPlaymat` | Dettagli dell'ultima battaglia: tiri di dado (`Roll1`, `Roll2`), colpi assegnati e colpi extra (`CombatDetails`). |
| `500024` | `TuberAttributes.CardTraits` | `List`1<CardTrait>` | `list` | `ArmorersAbility`, `BetterBurrowBankAbility`, `BrutalTacticsAbility`, `CobblerAbility`, `+3` | Tratti della carta o abilità (`"AmbushCard"`, `"DominanceCard"`, `"ItemCard"`, `"AttackInterrupt"`...). Usato in `save_reader.py`. |
| `500025` | `TuberAttributes.TuberArchID` | `ArchetypeID` | `str` | `Playable` | ID dell'archetipo Root della carta/entità (`TuberArchID`). |
| `500026` | `TuberAttributes.AidInformation` | `AidInfo` | `dict` | `(AttributeModified)`, `TuberPlaymat` | Dati dello scambio Aiuto del Vagabondo (`AidInformation`: carte date e oggetti presi). |
| `500027` | `TuberAttributes.AidGivenThisTurn` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `RelationshipMarker` | Contatore degli aiuti dati dal Vagabondo a una fazione nel turno corrente (`AidGivenThisTurn`). |
| `500031` | `TuberAttributes.HasRecruited` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer` | Indica se il giocatore ha già effettuato il reclutamento nel turno (`HasRecruited`). |
| `500032` | `TuberAttributes.MoveInformation` | `MoveInfo` | `dict` | `(AttributeModified)`, `TuberPlaymat`, `UndoNode` | Stato temporaneo di un movimento in corso (`MoveInformation`: `NumberToMove`, `BonusBoots`). |
| `500033` | `TuberAttributes.RelationshipStatus` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `RelationshipMarker`, `UndoNode` | Livello di relazione con il Vagabondo sul tracciato relazioni (`RelationshipStatus`). |
| `500034` | `TuberAttributes.PossibleAvailableSelections` | `List`1<EntityID>` | `list` | `ClosedPath`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `+1` | Lista delle entità selezionabili nel passo corrente (`PossibleAvailableSelections`). |
| `500035` | `TuberAttributes.TrackInfo` | `TrackPositionInfo[]` | `list` | `BuildingsArea`, `Recruiters`, `Roosts`, `Sawmills`, `+2` | Dati delle caselle di un tracciato sulla plancia fazione (`TrackInfo`: costo, VP, tasso pesca/reclutamento). |
| `500037` | `TuberAttributes.PlayerTurnLocation` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `TuberPlaymat`, `+4` | Indice del passo corrente all'interno del turno del giocatore (`PlayerTurnLocation`). |
| `500038` | `TuberAttributes.Cost` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `UndoNode` | Costo numerico di un'azione o abilità (`Cost`). |
| `500039` | `TuberAttributes.ChosenAbility` | `EntityID` | `str` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `UndoNode`, `+2` | `EntityID` dell'abilità scelta dal giocatore (`ChosenAbility`). |
| `500040` | `TuberAttributes.TuberCurrentTurnPlayer` | `AccountID` | `str` | `(AttributeModified)`, `TuberPlaymat` | `AccountID` del giocatore di turno in Root (`TuberCurrentTurnPlayer`). |
| `500042` | `TuberAttributes.SelectionPhase` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `TuberPlaymat` | Sotto-fase di selezione corrente (`SelectionPhase`). |
| `500043` | `TuberAttributes.InTurmoil` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `EyrieDynastiesPlayer` | Indica se le Aquile sono cadute in Tumulto nel turno (`InTurmoil`). |
| `500044` | `TuberAttributes.EndDaylight` | `Nullable`1<Boolean>` | `bool` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Flag di fine fase Giorno (`EndDaylight`). |
| `500047` | `TuberAttributes.RulingFaction` | `Nullable`1<Factions>` | `str` | `(AttributeModified)`, `BoardNode` | Fazione che governa la radura (`RulingFaction`). |
| `500048` | `TCAttributes.AILevel` | `Nullable`1<Int32>` | `int` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Livello di difficoltà dell'IA (`TCAttributes.AILevel`). |
| `500058` | `TuberAttributes.StartingOrder` | `Nullable`1<Int32>` | `int` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Ordine di turno iniziale del giocatore (`StartingOrder`). |
| `500060` | `TuberAttributes.VFXTags` | `List`1<String>` | `list` | `Vagabond`, `VagabondPlayer` | Tag per effetti visivi dell'entità (`VFXTags`, es. personaggio del Vagabondo). |
| `500062` | `TuberAttributes.NonSelectionPromptText` | `LocalizableTextVariables` | `dict` | `(AttributeModified)`, `TuberPlaymat` | Testo di prompt mostrato agli altri giocatori durante l'attesa (`NonSelectionPromptText`). |
| `500066` | `TuberAttributes.CardValue` | `Nullable`1<Int32>` | `int` | `Playable` | Valore euristico base della carta per l'IA (`CardValue`). |
| `500067` | `TuberAttributes.HaveMarched` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `MarquiseDeCatPlayer` | Indica se la Marchesa ha completato una Marcia (`HaveMarched`). |
| `500069` | `TuberAttributes.MidMarch` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `MarquiseDeCatPlayer` | Indica se la Marchesa è a metà di una Marcia (tra il primo e il secondo movimento, `MidMarch`). |
| `500070` | `TuberAttributes.HasDrawnForReconnect` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `TuberPlaymat` | Flag interno di riconnessione rete (`HasDrawnForReconnect`). |
| `500071` | `TuberAttributes.ChosenCardForExhausting` | `EntityID` | `str` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `UndoNode` | `EntityID` della carta scelta nell'azione corrente (`ChosenCardForExhausting`). |
| `500073` | `TuberAttributes.AidedThisGame` | `List`1<Factions>` | `list` | `(AttributeModified)`, `VagabondPlayer` | Fazioni aiutate dal Vagabondo nella partita (`AidedThisGame`). |
| `500074` | `TuberAttributes.HasTurmoiledThisGame` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `EyrieDynastiesPlayer` | Indica se le Aquile sono già andate in Tumulto nella partita (`HasTurmoiledThisGame`). |
| `500075` | `TuberAttributes.LastOverworkRound` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `MarquiseDeCatPlayer`, `UndoNode` | Ultimo turno in cui la Marchesa ha usato Straordinari (`LastOverworkRound`). |
| `500076` | `TuberAttributes.OutrageLocation` | `EntityID` | `str` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer` | `EntityID` della radura che ha innescato Oltraggio dell'Alleanza (`OutrageLocation`). |
| `500077` | `TuberAttributes.RiverNeighbors` | `EntityID[]` | `list` | `BoardNode` | Lista degli `entityID` delle radure collegate via fiume o lago (`RiverNeighbors`). Usato in `save_reader.py`. |
| `500083` | `TuberAttributes.PerFactionCardValue` | `Dictionary`2<Factions, Int32>` | `dict` | `Playable` | Modificatori per fazione del valore euristico della carta per l'IA (`PerFactionCardValue`). |
| `500085` | `TuberAttributes.RememberedDominanceCards` | `HashSet`1<Suits>` | `list` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Semi delle carte Dominio ricordati dall'IA (`RememberedDominanceCards`). |
| `500090` | `TuberAttributes.DecreesAssignedThisTurn` | `List`1<EntityID>` | `list` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `UndoNode` | Carte assegnate al Decreto delle Aquile nel turno corrente (`DecreesAssignedThisTurn`). |
| `500091` | `TuberAttributes.ConfirmedDecreeSelection` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `EyrieDynastiesPlayer` | Conferma della selezione del Decreto delle Aquile (`ConfirmedDecreeSelection`). |
| `500092` | `TuberAttributes.VagabondCharacter` | `Nullable`1<VagabondCharacters>` | `str` | `Playable`, `VagabondPlayer` | Personaggio scelto per il Vagabondo (`VagabondCharacter`, es. `"Ranger"`, `"Thief"`, `"Tinker"`). |
| `500098` | `TuberAttributes.AnalyticsGameID` | `GameID` | `str` | `TuberPlaymat` | UUID della partita per la telemetria (`AnalyticsGameID`). |
| `500101` | `TuberAttributes.ZoomArea` | `EntityID` | `str` | `(GameLog)` | `EntityID` della radura/area su cui zoomare dal log di gioco (`ZoomArea`). |
| `500102` | `TuberAttributes.PassedToPlayerID` | `AccountID` | `str` | `(AttributeModified)`, `TuberPlaymat` | `AccountID` del giocatore a cui passa la priorità (`PassedToPlayerID`). |
| `500103` | `TuberAttributes.LogHeaderType` | `Nullable`1<LogHeaders>` | `str` | `(GameLog)` | Stile di intestazione della riga del log di gioco (`LogHeaderType`, es. `"Header"`, `"SubHeader"`). |
| `500107` | `TuberAttributes.ChosenTargets` | `List`1<EntityID>` | `list` | `(AttributeModified)`, `UndoNode` | Lista degli `EntityID` bersaglio scelti nell'azione (`ChosenTargets`). |
| `500112` | `TuberAttributes.FirstPlayer` | `AccountID` | `str` | `(AttributeModified)`, `TuberPlaymat` | `AccountID` del primo giocatore della partita (`FirstPlayer`). |
| `500114` | `TuberAttributes.RuinLocation` | `Nullable`1<Boolean>` | `bool` | `BoardNode` | Indica se la radura ospita una rovina al setup (`RuinLocation`). Usato in `save_reader.py`. |
| `500117` | `TuberAttributes.ChosenEntity` | `EntityID` | `str` | `(AttributeModified)`, `UndoNode` | `EntityID` dell'entità selezionata (`ChosenEntity`). |
| `500120` | `TuberAttributes.ChosenCraftCard` | `EntityID` | `str` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `UndoNode`, `+1` | `EntityID` della carta scelta per il crafting (`ChosenCraftCard`). |
| `500122` | `TuberAttributes.ScenarioName` | `String` | `str` | `TuberPlaymat` | Nome dello scenario della partita (`ScenarioName`, es. `"StandardSolo"`). |
| `500124` | `TuberAttributes.ItemSource` | `Nullable`1<ItemSources>` | `str` | `(AttributeModified)`, `TuberItem` | Provenienza di un oggetto (`ItemSource`, es. `"Ruins"` o riserva oggetti). |
| `500150` | `TuberAttributes.PlacedWoodThisTurnAtSawmills` | `List`1<EntityID>` | `list` | `(AttributeModified)`, `MarquiseDeCatPlayer` | Segherie che hanno già prodotto legno in questo turno (`PlacedWoodThisTurnAtSawmills`). |
| `500152` | `TuberAttributes.PlayerMatchInitData` | `TuberPlayerMatchInitData` | `dict` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Configurazione iniziale del giocatore nella partita (`PlayerMatchInitData`: fazione, skin, livello IA). |
| `500153` | `TuberAttributes.ActionLogCard` | `EntityID` | `str` | `(GameLog)` | `EntityID` della carta mostrata in una voce del log di gioco (`ActionLogCard`). |
| `500155` | `TuberAttributes.SkipEveningDraw` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `+1` | Indica se saltare la pescata serale (`SkipEveningDraw`). |
| `500156` | `TuberAttributes.FieldHospitalLocationsAndDestinations` | `Dictionary`2<EntityID, List`1<Dictionary`2<EntityID, Int32>>>` | `dict` | `UndoNode` | Mappa delle radure e destinazioni per Ospedali da Campo della Marchesa (`FieldHospitalLocationsAndDestinations`). |
| `500157` | `TuberAttributes.ImprovisedQuest` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `VagabondPlayer` | Flag per missione improvvisata del Vagabondo (`ImprovisedQuest`). |
| `500159` | `TuberAttributes.WithGlidePath` | `EntityID` | `str` | `BoardNode` | Sentiero di planata usato nel movimento (`WithGlidePath`). |
| `500160` | `TuberAttributes.RequiredAbility` | `Nullable`1<Boolean>` | `bool` | `BetterBurrowBankAbility` | Indica se l'abilità è obbligatoria (`RequiredAbility`). |
| `500180` | `TuberAttributes.PassLocation` | `Nullable`1<Boolean>` | `bool` | `BoardNode` | Indica se la radura è il Passo con la Torre sulla mappa Montagna (`PassLocation`, Law M.4). |
| `500181` | `TuberAttributes.BlockedNeighbors` | `EntityID[]` | `list` | `BoardNode`, `ClosedPath` | Coppia/lista di `EntityID` delle radure separate da un sentiero chiuso (`BlockedNeighbors`, Law M.4.2). Usato in `save_reader.py`. |
| `500182` | `TuberAttributes.CanGainVP` | `Nullable`1<Boolean>` | `bool` | `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `WoodlandAlliancePlayer` | Indica se il giocatore può guadagnare punti vittoria (`CanGainVP`, diventa `false` attivando una carta Dominio). |
| `500184` | `TuberAttributes.EdgeLocation` | `Nullable`1<Boolean>` | `bool` | `BoardNode` | Indica se la radura si trova sul bordo esterno della mappa (`EdgeLocation`). |
| `500186` | `TuberAttributes.TowerPassRounds` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `+1` | Numero di turni in cui il giocatore ha controllato il Passo della Torre (`TowerPassRounds`). |
| `500189` | `TuberAttributes.MapLayout` | `Nullable`1<MapLayout>` | `str` | `Board` | Nome del layout della mappa (`"Fall"`, `"Winter"`, `"Lake"`, `"Mountain"`). Usato in `save_reader.py`. |
| `500192` | `TuberAttributes.CompletedSetup` | `Nullable`1<Boolean>` | `bool` | `EyrieDynastiesPlayer`, `Ferry`, `MarquiseDeCatPlayer`, `Tower`, `+2` | Indica se la fazione o il landmark ha completato il proprio setup (`CompletedSetup`). |
| `500198` | `TuberAttributes.IgnoredHitThisBattle` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `+1` | Indica se è già stato ignorato il primo colpo subito in questa battaglia (`IgnoredHitThisBattle`). |
| `500220` | `TuberAttributes.AnalyticsAbilityID` | `AnalyticsActionID` | `str` | `(AttributeModified)`, `TuberPlaymat`, `UndoNode` | UUID dell'azione per telemetria (`AnalyticsAbilityID`, ignorato nel diff di `oracle_replay.py`). |
| `500224` | `TuberAttributes.AllianceSelectedSupporters` | `List`1<EntityID>` | `list` | `(AttributeModified)`, `WoodlandAlliancePlayer` | Sostenitori selezionati dall'Alleanza (`AllianceSelectedSupporters`). |
| `500227` | `TuberAttributes.HirelingMarkers` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `UndoNode` | Numero di segnalini controllo sull'Hireling (`HirelingMarkers`). |
| `500229` | `TuberAttributes.SetupInProgress` | `Nullable`1<Boolean>` | `bool` | `Vagabond` | Indica che il setup dell'entità è in corso (`SetupInProgress`). |
| `500232` | `TuberAttributes.LandmarkType` | `Nullable`1<Landmarks>` | `str` | `Ferry`, `Tower` | Tipo di Landmark (`"Ferry"`, `"Tower"`, `"LostCity"`, `"BlackMarket"`, `"LegendaryForge"`, `"ElderTreetop"`). |
| `500233` | `TuberAttributes.Paths` | `EntityID[]` | `list` | `BoardNode` | Lista degli `EntityID` delle entità `BoardPath` incidenti nella radura (`Paths`). |
| `500238` | `TuberAttributes.FactionsMovedHereThisTurn` | `List`1<Factions>` | `list` | `(AttributeModified)`, `BoardNode` | Lista delle fazioni che si sono già mosse in questa radura nel turno (`FactionsMovedHereThisTurn`, es. per il Traghetto). |
| `500239` | `TuberAttributes.LandmarkLookup` | `Dictionary`2<Landmarks, EntityID>` | `dict` | `TuberPlaymat` | Dizionario `Landmark -> EntityID` sul tavolo (`LandmarkLookup`). |
| `500240` | `TuberAttributes.RecoverableWarriorSources` | `List`1<RecoverWarriorsInfo>` | `list` | `(AttributeModified)`, `MarquiseDeCatPlayer`, `UndoNode` | Sorgenti di guerrieri caduti recuperabili tramite Ospedali da Campo (`RecoverableWarriorSources`). |
| `500241` | `TuberAttributes.ElderTreeTopBuilding` | `Nullable`1<Boolean>` | `bool` | `(AttributeModified)`, `Recruiter`, `Roost`, `Sawmill`, `+1` | Indica se l'edificio è in cima all'Elder Treetop (`ElderTreeTopBuilding`). |
| `500244` | `TuberAttributes.NumPlayers` | `Nullable`1<Int32>` | `int` | `TuberPlaymat` | Numero totale di giocatori nella partita (`NumPlayers`). |
| `500253` | `TuberAttributes.OutrageHandArchetypes` | `Dictionary`2<AccountID, List`1<ArchetypeID>>` | `dict` | `(AttributeModified)`, `PrivateInformation` | Archetipi delle carte pescate per Oltraggio (`OutrageHandArchetypes`). |
| `510000` | `TuberAttributes.LastDynastyBattleCount` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `+1` | Contatore battaglie per l'Hireling Last Dynasty (`LastDynastyBattleCount`). |
| `510001` | `TuberAttributes.LostCityControlledTurns` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `VagabondPlayer`, `+1` | Turni di controllo del Landmark Lost City (`LostCityControlledTurns`). |
| `510004` | `TuberAttributes.NumCardsCrafted` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `EyrieDynastiesPlayer`, `MarquiseDeCatPlayer`, `WoodlandAlliancePlayer` | Numero di carte create (crafted) dal giocatore nella partita (`NumCardsCrafted`). |
| `520002` | `TuberAttributes.BluffEnabled` | `Nullable`1<Boolean>` | `bool` | `TuberPlaymat` | Indica se l'opzione di bluff è attiva (`BluffEnabled`). |
| `600002` | `TCAttributes.SelectionCounter` | `Nullable`1<Int32>` | `int` | `TuberPlaymat` | Contatore progressivo delle richieste di decisione (`SelectionCounter`, ignorato nel diff di `oracle_replay.py`). |
| `600003` | `TCAttributes.GameLogs` | `List`1<SerializedGameLog>` | `list` | `LogHolder` | Lista completa delle voci del registro di partita (`GameLogs` in `LogHolder`, ignorato nel diff di `oracle_replay.py`). |
| `600004` | `TCAttributes.LogText` | `LocalizableTextVariables` | `dict` | `(GameLog)` | Testo localizzato e variabili di una singola voce del log di partita (`LogText`). |
| `600005` | `TCAttributes.LogIndex` | `Nullable`1<Int32>` | `int` | `(GameLog)` | Indice numerico progressivo di una voce del log di partita (`LogIndex`). |
| `610032` | `TCAttributes.UndoAbility` | `EntityID` | `str` | `(AttributeModified)`, `UndoNode` | `EntityID` dell'abilità associata a un nodo di undo (`UndoAbility`). |
| `979797` | `CoreAttributes.EntityIDAttribute` | `EntityID` | `str` | `(AttributeModified)`, `UndoNode` | `EntityID` di riferimento generico (`CoreAttributes.EntityIDAttribute`). |
| `989898` | `CoreAttributes.AbilityIDAttribute` | `AbilityID` | `str` | `ActivateDominanceAbility`, `ArmorersAbility`, `BattleAbility`, `BetterBurrowBankAbility`, `+36` | `AbilityID` univoco dell'abilità (`CoreAttributes.AbilityIDAttribute`). |
| `1200070` | `TCAttributes.OnTurn` | `Nullable`1<Int32>` | `int` | `(AttributeModified)`, `TuberPlaymat` | Numero del turno corrente (`TCAttributes.OnTurn`). |
| `1200105` | `TCAttributes.LogIndices` | `List`1<Int32>` | `list` | `(AttributeModified)`, `UndoNode` | Indici delle voci di log associate a un nodo di undo (`LogIndices`). |
| `1200106` | `TCAttributes.ActionUndoID` | `ActionUndoID` | `str` | `(AttributeModified)`, `UndoNode` | UUID dell'azione di undo (`ActionUndoID`). |

## 4. Catalogo completo degli attributi del motore (`GameAssembly.dll`)

Per completezza, la tabella seguente elenca tutti i **355 ID** registrati da `CoreAttributes` (55),
`TCAttributes` (39, di cui 3 condivisi con `CoreAttributes`) e `TuberAttributes` (264), inclusi
quelli specifici delle fazioni non ancora presenti nei salvataggi base (Lucertole, Compagnia del Fiume,
Ducato, Corvi, Centurie, Custodi, Hirelings, Landmarks e Clockwork).

| ID | Attributo C# (`Classe.Campo`) | Tipo C# | Presente nei salvataggi attuali |
|---|---|---|---|
| `10000` | `CoreAttributes.ArchID` | `ArchetypeID` | no |
| `10001` | `CoreAttributes.ReferencedArchetypeIDs` | `ArchetypeID[]` | no |
| `10020` | `TuberAttributes.CardImage` | `String` | sì |
| `10140` | `CoreAttributes.Name / TCAttributes.Name` | `LocalizableText` | sì |
| `10141` | `TCAttributes.Description` | `LocalizableText` | no |
| `10230` | `TCAttributes.AccountSettings` | `Dictionary`2<Int32, Int32>` | no |
| `10330` | `TCAttributes.Level` | `Nullable`1<Int32>` | sì |
| `10360` | `CoreAttributes.ScreenName / TCAttributes.ScreenName` | `String` | no |
| `10361` | `CoreAttributes.ScreenNameID / TCAttributes.ScreenNameID` | `String` | no |
| `10362` | `CoreAttributes.ClientPlatform` | `String` | sì |
| `10363` | `CoreAttributes.ClientVersion` | `String` | sì |
| `10367` | `CoreAttributes.IsOfflineAccount` | `Nullable`1<Boolean>` | no |
| `10497` | `CoreAttributes.ClientStorageVersion` | `Nullable`1<Int32>` | no |
| `10571` | `TuberAttributes.OLDClientVersion` | `String` | no |
| `10572` | `TuberAttributes.OLDClientPlatform` | `String` | no |
| `10630` | `CoreAttributes.Rewards` | `RewardDefinition[]` | no |
| `100050` | `CoreAttributes.ForceSelectionStepOne` | `EntityID` | no |
| `100051` | `CoreAttributes.ForceSelectionStepTwo` | `EntityID` | no |
| `100052` | `CoreAttributes.FilterSelectionStepOne` | `EntityID` | no |
| `100053` | `CoreAttributes.FilterSelectionStepTwo` | `EntityID` | no |
| `100054` | `CoreAttributes.ForceIntChoice` | `Nullable`1<Int32>` | no |
| `100055` | `CoreAttributes.FilterIntChoice` | `Nullable`1<Int32>` | no |
| `100056` | `CoreAttributes.FilterDone` | `Nullable`1<Boolean>` | no |
| `100057` | `CoreAttributes.ForceDone` | `Nullable`1<Boolean>` | no |
| `100058` | `CoreAttributes.TutorialScriptType` | `String` | no |
| `100059` | `CoreAttributes.DialogType` | `String` | no |
| `100060` | `CoreAttributes.Blocking` | `Nullable`1<Boolean>` | no |
| `100061` | `CoreAttributes.TutorialVisualHighlight` | `String` | no |
| `100062` | `CoreAttributes.TutorialID` | `Nullable`1<Int32>` | no |
| `100063` | `CoreAttributes.TutorialEventTriggers` | `List`1<Int32>` | no |
| `100065` | `CoreAttributes.SteamID` | `String` | no |
| `100067` | `CoreAttributes.SteamItemID` | `Nullable`1<Int32>` | no |
| `100068` | `CoreAttributes.IAPOfferID` | `String` | no |
| `100069` | `CoreAttributes.IABOfferID` | `String` | no |
| `100070` | `CoreAttributes.UWPStoreID` | `String` | no |
| `100071` | `CoreAttributes.NintendoItemID` | `String` | no |
| `100072` | `CoreAttributes.ProductName` | `LocalizableText` | no |
| `100073` | `CoreAttributes.ProductDescription` | `LocalizableText` | no |
| `100074` | `CoreAttributes.ProductImage` | `String` | no |
| `100075` | `CoreAttributes.ProductPricing` | `Dictionary`2<String, Int32>` | no |
| `100076` | `CoreAttributes.Claimable` | `Nullable`1<Boolean>` | no |
| `100077` | `CoreAttributes.ProductTags` | `List`1<String>` | no |
| `100080` | `CoreAttributes.BadSelections` | `Nullable`1<Int32>` | sì |
| `100081` | `CoreAttributes.AITakesPlayerTurn` | `Nullable`1<Boolean>` | no |
| `100082` | `CoreAttributes.PlayerTurnTimer` | `Nullable`1<Int32>` | sì |
| `100083` | `CoreAttributes.IsSetupPhase` | `Nullable`1<Boolean>` | sì |
| `100084` | `CoreAttributes.Cancelled` | `Nullable`1<Boolean>` | no |
| `100085` | `TCAttributes.PendingSelections` | `List`1<PendingSelection>` | sì |
| `100086` | `TCAttributes.LastPendingSelections` | `List`1<PendingSelection>` | sì |
| `100087` | `TCAttributes.LastCompletedSelection` | `PendingSelection` | sì |
| `100088` | `CoreAttributes.PlayerTurnTimerPadding` | `Nullable`1<Int32>` | sì |
| `100089` | `CoreAttributes.TargetEntityIDs` | `List`1<EntityID>` | no |
| `100090` | `CoreAttributes.SourceEntityIDs` | `List`1<EntityID>` | no |
| `100092` | `CoreAttributes.StateName` | `String` | no |
| `100093` | `CoreAttributes.UndoSequenceAttributesToRemove` | `List`1<Int32>` | no |
| `100094` | `CoreAttributes.NotIntroduced` | `Nullable`1<Boolean>` | no |
| `100100` | `TCAttributes.Hidden` | `Visibility` | sì |
| `100101` | `TCAttributes.DescendantsHidden` | `DescendantsHidden` | sì |
| `100105` | `CoreAttributes.FilterSelectionStepOneList` | `List`1<EntityID>` | no |
| `100106` | `CoreAttributes.FilterSelectionStepTwoList` | `List`1<EntityID>` | no |
| `190087` | `CoreAttributes.NumChildren` | `Nullable`1<Int32>` | no |
| `190088` | `TCAttributes.UndoStack` | `List`1<UndoableSelection>` | sì |
| `190089` | `TCAttributes.UndoEffects` | `List`1<UndoableEffect>` | sì |
| `190090` | `TCAttributes.ActionToUndo` | `SerializedAction` | no |
| `190100` | `CoreAttributes.OwningPlayerID` | `AccountID` | no |
| `300035` | `TCAttributes.TriggerPhases` | `Nullable`1<Int32>` | no |
| `300037` | `TCAttributes.ModifierStack` | `List`1<StackModifier>` | no |
| `300075` | `TCAttributes.Synergies` | `List`1<IntentFitness>` | no |
| `300076` | `TCAttributes.Reactions` | `List`1<OpponentReaction>` | no |
| `300090` | `TCAttributes.ModifierMap` | `Dictionary`2<EntityID, StackModifier>` | no |
| `300093` | `TCAttributes.IsAIPlayer` | `Nullable`1<Boolean>` | sì |
| `300104` | `TCAttributes.Triggers` | `List`1<Trigger>` | no |
| `500000` | `TuberAttributes.NodeType` | `Nullable`1<NodeTypes>` | sì |
| `500001` | `TuberAttributes.Suit` | `Nullable`1<Suits>` | sì |
| `500002` | `TuberAttributes.Index` | `Nullable`1<Int32>` | sì |
| `500003` | `TuberAttributes.BuildableSpots` | `Nullable`1<Int32>` | sì |
| `500004` | `TuberAttributes.StartingLocation` | `Nullable`1<Boolean>` | sì |
| `500005` | `TuberAttributes.ItemType` | `Nullable`1<ItemTypes>` | sì |
| `500006` | `TuberAttributes.Neighbors` | `EntityID[]` | sì |
| `500007` | `TuberAttributes.Phase` | `Nullable`1<Phases>` | sì |
| `500008` | `TuberAttributes.BuildingType` | `Nullable`1<BuildingTypes>` | sì |
| `500009` | `TuberAttributes.PieceType` | `Nullable`1<PieceTypes>` | sì |
| `500010` | `TuberAttributes.TokenType` | `Nullable`1<TokenTypes>` | sì |
| `500011` | `TuberAttributes.Faction` | `Nullable`1<Factions>` | sì |
| `500012` | `TuberAttributes.DecreeList` | `DecreeTypes[]` | sì |
| `500013` | `TuberAttributes.StatusList` | `Statuses[]` | sì |
| `500014` | `TuberAttributes.ItemList` | `ItemTypes[]` | sì |
| `500015` | `TuberAttributes.AbilityType` | `Nullable`1<AbilityTypes>` | sì |
| `500016` | `TuberAttributes.CraftCost` | `Suits[]` | sì |
| `500017` | `TuberAttributes.VictoryPoints` | `Nullable`1<Int32>` | sì |
| `500018` | `TuberAttributes.CraftingType` | `Nullable`1<CraftingTypes>` | sì |
| `500019` | `TuberAttributes.RemainingActions` | `Nullable`1<Int32>` | sì |
| `500020` | `TuberAttributes.Winner` | `AccountID` | sì |
| `500021` | `TuberAttributes.AbilityIDs` | `List`1<AbilityID>` | sì |
| `500022` | `TuberAttributes.GameText` | `LocalizableText` | sì |
| `500023` | `TuberAttributes.CombatDetails` | `CombatInfo` | sì |
| `500024` | `TuberAttributes.CardTraits` | `List`1<CardTrait>` | sì |
| `500025` | `TuberAttributes.TuberArchID` | `ArchetypeID` | sì |
| `500026` | `TuberAttributes.AidInformation` | `AidInfo` | sì |
| `500027` | `TuberAttributes.AidGivenThisTurn` | `Nullable`1<Int32>` | sì |
| `500028` | `TuberAttributes.QuestInformation` | `QuestInfo` | no |
| `500029` | `TuberAttributes.ActivatedDominance` | `Nullable`1<Suits>` | no |
| `500030` | `TuberAttributes.CoalitionWith` | `Nullable`1<Factions>` | no |
| `500031` | `TuberAttributes.HasRecruited` | `Nullable`1<Boolean>` | sì |
| `500032` | `TuberAttributes.MoveInformation` | `MoveInfo` | sì |
| `500033` | `TuberAttributes.RelationshipStatus` | `Nullable`1<Int32>` | sì |
| `500034` | `TuberAttributes.PossibleAvailableSelections` | `List`1<EntityID>` | sì |
| `500035` | `TuberAttributes.TrackInfo` | `TrackPositionInfo[]` | sì |
| `500036` | `TuberAttributes.FieldHospitalLocations` | `Dictionary`2<EntityID, List`1<Int32>>` | no |
| `500037` | `TuberAttributes.PlayerTurnLocation` | `Nullable`1<Int32>` | sì |
| `500038` | `TuberAttributes.Cost` | `Nullable`1<Int32>` | sì |
| `500039` | `TuberAttributes.ChosenAbility` | `EntityID` | sì |
| `500040` | `TuberAttributes.TuberCurrentTurnPlayer` | `AccountID` | sì |
| `500041` | `CoreAttributes.Disabled` | `Nullable`1<Boolean>` | no |
| `500042` | `TuberAttributes.SelectionPhase` | `Nullable`1<Int32>` | sì |
| `500043` | `TuberAttributes.InTurmoil` | `Nullable`1<Boolean>` | sì |
| `500044` | `TuberAttributes.EndDaylight` | `Nullable`1<Boolean>` | sì |
| `500045` | `TuberAttributes.AnimationSourceOverrides` | `Dictionary`2<EntityID, EntityID>` | no |
| `500046` | `TuberAttributes.VfxSequenceNameOverrides` | `Dictionary`2<EntityID, String>` | no |
| `500047` | `TuberAttributes.RulingFaction` | `Nullable`1<Factions>` | sì |
| `500048` | `TCAttributes.AILevel` | `Nullable`1<Int32>` | sì |
| `500049` | `TuberAttributes.AnimationDestinationOverrides` | `Dictionary`2<EntityID, EntityID>` | no |
| `500050` | `TuberAttributes.OverridePossibleAvailableSelections` | `List`1<AbilityID>` | no |
| `500051` | `TuberAttributes.Objectives` | `Objective[]` | no |
| `500052` | `TuberAttributes.CompletedObjectives` | `Int32[]` | no |
| `500053` | `TuberAttributes.CompletedScenarioTasks` | `Nullable`1<Boolean>` | no |
| `500054` | `TuberAttributes.TutorialDisabledActions` | `List`1<String>` | no |
| `500055` | `TuberAttributes.OverrideRollAmount` | `Nullable`1<Int32>` | no |
| `500056` | `TuberAttributes.HiddenVisualElements` | `List`1<String>` | no |
| `500057` | `TuberAttributes.SelectionStepOneOnly` | `Nullable`1<Boolean>` | no |
| `500058` | `TuberAttributes.StartingOrder` | `Nullable`1<Int32>` | sì |
| `500059` | `TuberAttributes.SelectionStepTwoOnly` | `Nullable`1<Boolean>` | no |
| `500060` | `TuberAttributes.VFXTags` | `List`1<String>` | sì |
| `500061` | `TuberAttributes.DrawRate` | `Nullable`1<Int32>` | no |
| `500062` | `TuberAttributes.NonSelectionPromptText` | `LocalizableTextVariables` | sì |
| `500063` | `TuberAttributes.StartingCameraAnchor` | `String` | no |
| `500064` | `TuberAttributes.SkipCameraIntro` | `Nullable`1<Boolean>` | no |
| `500065` | `TuberAttributes.ShowSkipButton` | `Nullable`1<Boolean>` | no |
| `500066` | `TuberAttributes.CardValue` | `Nullable`1<Int32>` | sì |
| `500067` | `TuberAttributes.HaveMarched` | `Nullable`1<Boolean>` | sì |
| `500069` | `TuberAttributes.MidMarch` | `Nullable`1<Boolean>` | sì |
| `500070` | `TuberAttributes.HasDrawnForReconnect` | `Nullable`1<Boolean>` | sì |
| `500071` | `TuberAttributes.ChosenCardForExhausting` | `EntityID` | sì |
| `500072` | `TuberAttributes.DamageThreeItems` | `Nullable`1<Boolean>` | no |
| `500073` | `TuberAttributes.AidedThisGame` | `List`1<Factions>` | sì |
| `500074` | `TuberAttributes.HasTurmoiledThisGame` | `Nullable`1<Boolean>` | sì |
| `500075` | `TuberAttributes.LastOverworkRound` | `Nullable`1<Int32>` | sì |
| `500076` | `TuberAttributes.OutrageLocation` | `EntityID` | sì |
| `500077` | `TuberAttributes.RiverNeighbors` | `EntityID[]` | sì |
| `500078` | `TuberAttributes.OutrageHand` | `List`1<EntityID>` | no |
| `500080` | `TuberAttributes.ShowDecreeMinimize` | `Nullable`1<Boolean>` | no |
| `500081` | `TuberAttributes.ThisWillEndTurnIfPassed` | `Nullable`1<Boolean>` | no |
| `500082` | `TuberAttributes.DisabledMoveTags` | `List`1<String>` | no |
| `500083` | `TuberAttributes.PerFactionCardValue` | `Dictionary`2<Factions, Int32>` | sì |
| `500084` | `TuberAttributes.FirePostQuest` | `Nullable`1<Boolean>` | no |
| `500085` | `TuberAttributes.RememberedDominanceCards` | `HashSet`1<Suits>` | sì |
| `500086` | `TuberAttributes.HighestLevelReached` | `Nullable`1<Boolean>` | no |
| `500087` | `TuberAttributes.CanActivateDominance` | `Nullable`1<Boolean>` | no |
| `500088` | `TuberAttributes.GeneralPhaseButton` | `Nullable`1<PhaseButtonTypes>` | no |
| `500089` | `TuberAttributes.StepTwoSelectionPhaseButton` | `Dictionary`2<EntityID, PhaseButtonTypes>` | no |
| `500090` | `TuberAttributes.DecreesAssignedThisTurn` | `List`1<EntityID>` | sì |
| `500091` | `TuberAttributes.ConfirmedDecreeSelection` | `Nullable`1<Boolean>` | sì |
| `500092` | `TuberAttributes.VagabondCharacter` | `Nullable`1<VagabondCharacters>` | sì |
| `500093` | `TuberAttributes.GameTextWithVars` | `LocalizableTextVariables` | no |
| `500094` | `TuberAttributes.RootbotDifficulty` | `Nullable`1<RootbotDifficulty>` | no |
| `500095` | `TuberAttributes.RootbotTrait` | `Nullable`1<Boolean>` | no |
| `500096` | `TuberAttributes.PriorityMarker` | `Nullable`1<Int32>` | no |
| `500097` | `TuberAttributes.CoopWinners` | `List`1<AccountID>` | no |
| `500098` | `TuberAttributes.AnalyticsGameID` | `GameID` | sì |
| `500099` | `TuberAttributes.IsEscalatedDaylight` | `Nullable`1<Boolean>` | no |
| `500100` | `TuberAttributes.FieldHospitalAtKeep` | `Nullable`1<Boolean>` | no |
| `500101` | `TuberAttributes.ZoomArea` | `EntityID` | sì |
| `500102` | `TuberAttributes.PassedToPlayerID` | `AccountID` | sì |
| `500103` | `TuberAttributes.LogHeaderType` | `Nullable`1<LogHeaders>` | sì |
| `500104` | `TuberAttributes.ElectricEyrieExtraHit` | `Nullable`1<Boolean>` | no |
| `500105` | `TuberAttributes.ForceLost` | `Nullable`1<Boolean>` | no |
| `500106` | `TuberAttributes.ElectricEyrieSuitsProcessed` | `List`1<Suits>` | no |
| `500107` | `TuberAttributes.ChosenTargets` | `List`1<EntityID>` | sì |
| `500108` | `TuberAttributes.MechMarquiseBuiltThisTurn` | `Nullable`1<Boolean>` | no |
| `500109` | `TuberAttributes.MechMarquiseMovedThisTurn` | `Nullable`1<Boolean>` | no |
| `500110` | `TuberAttributes.VagabotDaylightIndex` | `Nullable`1<Int32>` | no |
| `500111` | `TuberAttributes.ActiveOrderSuit` | `Suits` | no |
| `500112` | `TuberAttributes.FirstPlayer` | `AccountID` | sì |
| `500113` | `TuberAttributes.DecreeType` | `Nullable`1<DecreeTypes>` | no |
| `500114` | `TuberAttributes.RuinLocation` | `Nullable`1<Boolean>` | sì |
| `500115` | `TuberAttributes.DeliveryChallengePresents` | `Nullable`1<Int32>` | no |
| `500116` | `TuberAttributes.RecentlyOutragedBy` | `HashSet`1<AccountID>` | no |
| `500117` | `TuberAttributes.ChosenEntity` | `EntityID` | sì |
| `500118` | `TuberAttributes.SlippedLocation` | `EntityID` | no |
| `500119` | `TuberAttributes.MoveInformation2` | `MoveInfo` | no |
| `500120` | `TuberAttributes.ChosenCraftCard` | `EntityID` | sì |
| `500121` | `TuberAttributes.PendingFavorClearings` | `List`1<EntityID>` | no |
| `500122` | `TuberAttributes.ScenarioName` | `String` | sì |
| `500123` | `TuberAttributes.RiverfolkServicePrices` | `Dictionary`2<RiverfolkService, Int32>` | no |
| `500124` | `TuberAttributes.ItemSource` | `Nullable`1<ItemSources>` | sì |
| `500125` | `TuberAttributes.OutcastType` | `Nullable`1<OutcastTypes>` | no |
| `500126` | `TuberAttributes.FundsPaidForCurrentAction` | `List`1<EntityID>` | no |
| `500127` | `TuberAttributes.ScoredSuits` | `List`1<Suits>` | no |
| `500128` | `TuberAttributes.ExhaustedCraftingSuits` | `Dictionary`2<Suits, Int32>` | no |
| `500129` | `TuberAttributes.FearFaithfulLocations` | `List`1<EntityID>` | no |
| `500130` | `TuberAttributes.ContentsSeenByPlayers` | `List`1<EntityID>` | no |
| `500131` | `TuberAttributes.RemainingBuyableRiverfolkServices` | `Nullable`1<Int32>` | no |
| `500132` | `TuberAttributes.RiverfolkService` | `Nullable`1<RiverfolkService>` | no |
| `500133` | `TuberAttributes.BoughtRiverfolkServices` | `List`1<RiverfolkService>` | no |
| `500134` | `TuberAttributes.RiverfolkServiceInformation` | `ServiceInfo` | no |
| `500135` | `TuberAttributes.RiverfolkLostTradePosts` | `List`1<EntityID>` | no |
| `500136` | `TuberAttributes.CurrentRiverFish` | `Dictionary`2<PathSegment, Suits>` | no |
| `500137` | `TuberAttributes.CollectedFish` | `Dictionary`2<Suits, Int32>` | no |
| `500138` | `TuberAttributes.ForcePricesChoice` | `Dictionary`2<RiverfolkService, Int32>` | no |
| `500139` | `TuberAttributes.FilterPricesChoice` | `Dictionary`2<RiverfolkService, Int32>` | no |
| `500140` | `TuberAttributes.ConspiraciesThisTurn` | `Nullable`1<Int32>` | no |
| `500141` | `TuberAttributes.RevealedHand` | `List`1<EntityID>` | no |
| `500142` | `TuberAttributes.TurnsSinceLastDoubleFish` | `Nullable`1<Int32>` | no |
| `500143` | `TuberAttributes.MidInstigateBattle` | `Nullable`1<Boolean>` | no |
| `500144` | `TuberAttributes.TargetEntityName` | `String` | no |
| `500145` | `TuberAttributes.TuberHinting` | `Dictionary`2<EntityID, ReadOnlyAttributes>` | no |
| `500146` | `TuberAttributes.WillCauseOutrage` | `Nullable`1<Boolean>` | no |
| `500147` | `TuberAttributes.ForceBlockCameraMove` | `Nullable`1<Boolean>` | no |
| `500149` | `TuberAttributes.RecordedBoughtServicesThisGame` | `Dictionary`2<Int32, Dictionary`2<RiverfolkService, Int32>>` | no |
| `500150` | `TuberAttributes.PlacedWoodThisTurnAtSawmills` | `List`1<EntityID>` | sì |
| `500151` | `TuberAttributes.DialogScope` | `String` | no |
| `500152` | `TuberAttributes.PlayerMatchInitData` | `TuberPlayerMatchInitData` | sì |
| `500153` | `TuberAttributes.ActionLogCard` | `EntityID` | sì |
| `500154` | `TuberAttributes.EscalatedBattleClearings` | `List`1<EntityID>` | no |
| `500155` | `TuberAttributes.SkipEveningDraw` | `Nullable`1<Boolean>` | sì |
| `500156` | `TuberAttributes.FieldHospitalLocationsAndDestinations` | `Dictionary`2<EntityID, List`1<Dictionary`2<EntityID, Int32>>>` | sì |
| `500157` | `TuberAttributes.ImprovisedQuest` | `Nullable`1<Boolean>` | sì |
| `500158` | `TuberAttributes.GlideMove` | `Nullable`1<Boolean>` | no |
| `500159` | `TuberAttributes.WithGlidePath` | `EntityID` | sì |
| `500160` | `TuberAttributes.RequiredAbility` | `Nullable`1<Boolean>` | sì |
| `500161` | `TuberAttributes.UnusableByFactions` | `Factions[]` | no |
| `500162` | `TuberAttributes.UnusablePrompt` | `String` | no |
| `500163` | `TuberAttributes.ConditionalCardValuations` | `List`1<ConditionalCardValuation>` | no |
| `500164` | `TuberAttributes.PlotType` | `Nullable`1<PlotTypes>` | no |
| `500165` | `TuberAttributes.IsSwayedMinister` | `Nullable`1<Boolean>` | no |
| `500166` | `TuberAttributes.MinisterType` | `Nullable`1<MinisterTypes>` | no |
| `500167` | `TuberAttributes.DuchyLostBuildings` | `Nullable`1<Boolean>` | no |
| `500168` | `TuberAttributes.TokenFace` | `Nullable`1<TokenFace>` | no |
| `500169` | `TuberAttributes.PlotsPlacedThisTurn` | `Nullable`1<Int32>` | no |
| `500170` | `TuberAttributes.RecruitRate` | `Nullable`1<Int32>` | no |
| `500171` | `TuberAttributes.RaidLocations` | `List`1<EntityID>` | no |
| `500172` | `TuberAttributes.OverrideExtortionArchetype` | `ArchetypeID` | no |
| `500180` | `TuberAttributes.PassLocation` | `Nullable`1<Boolean>` | sì |
| `500181` | `TuberAttributes.BlockedNeighbors` | `EntityID[]` | sì |
| `500182` | `TuberAttributes.CanGainVP` | `Nullable`1<Boolean>` | sì |
| `500183` | `TuberAttributes.AdvancedSetupFactionList` | `List`1<AdvancedSetupFactionOption>` | no |
| `500184` | `TuberAttributes.EdgeLocation` | `Nullable`1<Boolean>` | sì |
| `500185` | `TuberAttributes.LastFerryRound` | `Nullable`1<Int32>` | no |
| `500186` | `TuberAttributes.TowerPassRounds` | `Nullable`1<Int32>` | sì |
| `500187` | `TuberAttributes.KeeperThreeRelicColumns` | `Nullable`1<Boolean>` | no |
| `500188` | `TuberAttributes.KeeperLiveOffTheLandLosses` | `Nullable`1<Int32>` | no |
| `500189` | `TuberAttributes.MapLayout` | `Nullable`1<MapLayout>` | sì |
| `500190` | `TuberAttributes.AdvancedSetup` | `Nullable`1<Boolean>` | no |
| `500191` | `TuberAttributes.SelectionAffectedBySnare` | `Nullable`1<Boolean>` | no |
| `500192` | `TuberAttributes.CompletedSetup` | `Nullable`1<Boolean>` | sì |
| `500193` | `TuberAttributes.RetinueList` | `RetinueTypes[]` | no |
| `500194` | `TuberAttributes.RelicList` | `RelicTypes[]` | no |
| `500195` | `TuberAttributes.RelicType` | `Nullable`1<RelicTypes>` | no |
| `500196` | `TuberAttributes.KeeperEncampedThisTurn` | `Nullable`1<Boolean>` | no |
| `500197` | `TuberAttributes.KeeperDecampedThisTurn` | `Nullable`1<Boolean>` | no |
| `500198` | `TuberAttributes.IgnoredHitThisBattle` | `Nullable`1<Boolean>` | sì |
| `500199` | `TuberAttributes.KeeperLostRelics` | `List`1<EntityID>` | no |
| `500200` | `TuberAttributes.KeeperLostRelicPlayer` | `AccountID` | no |
| `500201` | `TuberAttributes.KeepersRetinueSources` | `Dictionary`2<EntityID, EntityID>` | no |
| `500202` | `TuberAttributes.KeepersRetinueThisTurn` | `List`1<EntityID>` | no |
| `500203` | `TuberAttributes.BonusVictoryPoints` | `Nullable`1<Int32>` | no |
| `500204` | `TuberAttributes.HundredsPreviousMood` | `EntityID` | no |
| `500205` | `TuberAttributes.HundredsCraftMode` | `Nullable`1<CraftMode>` | no |
| `500206` | `TuberAttributes.HundredsLootThisBattle` | `Nullable`1<Boolean>` | no |
| `500207` | `TuberAttributes.ControlMarkers` | `Nullable`1<Int32>` | no |
| `500208` | `TuberAttributes.PublicAbility` | `Nullable`1<Boolean>` | no |
| `500209` | `TuberAttributes.HundredsMobDieRoll` | `Nullable`1<Suits>` | no |
| `500210` | `TuberAttributes.HundredsCommandActionsTaken` | `Nullable`1<Int32>` | no |
| `500211` | `TuberAttributes.HundredsProwessActionsTaken` | `Nullable`1<Int32>` | no |
| `500212` | `TuberAttributes.HundredsOppressPoints` | `Nullable`1<Int32>` | no |
| `500213` | `TuberAttributes.HundredsOppressClearings` | `Nullable`1<Int32>` | no |
| `500214` | `TuberAttributes.OtherHoardItems` | `List`1<EntityID>` | no |
| `500215` | `TuberAttributes.HoardType` | `Nullable`1<HoardTypes>` | no |
| `500216` | `TuberAttributes.StartingNodeEntityID` | `EntityID` | no |
| `500217` | `TuberAttributes.OverrideMobDieRoll` | `Nullable`1<Suits>` | no |
| `500218` | `TuberAttributes.MoodsThisGame` | `HashSet`1<ArchetypeID>` | no |
| `500219` | `TuberAttributes.HundredsEnemyPiecesRemovedThisTurn` | `Nullable`1<Int32>` | no |
| `500220` | `TuberAttributes.AnalyticsAbilityID` | `AnalyticsActionID` | sì |
| `500221` | `TuberAttributes.MaxWarriorsMove` | `Nullable`1<Int32>` | no |
| `500222` | `TuberAttributes.HundredsStrongholdsRecruited` | `List`1<EntityID>` | no |
| `500223` | `TuberAttributes.KeepersSelectedRetinueCard` | `EntityID` | no |
| `500224` | `TuberAttributes.AllianceSelectedSupporters` | `List`1<EntityID>` | sì |
| `500225` | `TuberAttributes.FidelitySelection` | `Nullable`1<Boolean>` | no |
| `500226` | `TuberAttributes.ShowWarning` | `String` | no |
| `500227` | `TuberAttributes.HirelingMarkers` | `Nullable`1<Int32>` | sì |
| `500228` | `TuberAttributes.HirelingControlRoll` | `Nullable`1<Int32>` | no |
| `500229` | `TuberAttributes.SetupInProgress` | `Nullable`1<Boolean>` | sì |
| `500230` | `TuberAttributes.SpringUprisingDieRolls` | `List`1<Suits>` | no |
| `500231` | `TuberAttributes.ConfirmingStartingHand` | `Nullable`1<Boolean>` | no |
| `500232` | `TuberAttributes.LandmarkType` | `Nullable`1<Landmarks>` | sì |
| `500233` | `TuberAttributes.Paths` | `EntityID[]` | sì |
| `500234` | `TuberAttributes.BattleClearings` | `EntityID[]` | no |
| `500235` | `TuberAttributes.EntangleType` | `Nullable`1<EntangleTypes>` | no |
| `500236` | `TuberAttributes.EntangleLookup` | `Dictionary`2<EntangleTypes, List`1<EntityID>>` | no |
| `500237` | `TuberAttributes.CraftCardReveal` | `Nullable`1<Boolean>` | no |
| `500238` | `TuberAttributes.FactionsMovedHereThisTurn` | `List`1<Factions>` | sì |
| `500239` | `TuberAttributes.LandmarkLookup` | `Dictionary`2<Landmarks, EntityID>` | sì |
| `500240` | `TuberAttributes.RecoverableWarriorSources` | `List`1<RecoverWarriorsInfo>` | sì |
| `500241` | `TuberAttributes.ElderTreeTopBuilding` | `Nullable`1<Boolean>` | sì |
| `500242` | `TuberAttributes.LegendaryForgeItem` | `Nullable`1<Boolean>` | no |
| `500243` | `TuberAttributes.OverrideControlDieRoll` | `Nullable`1<Int32>` | no |
| `500244` | `TuberAttributes.NumPlayers` | `Nullable`1<Int32>` | sì |
| `500245` | `TuberAttributes.PreviousOwnerID` | `AccountID` | no |
| `500246` | `TuberAttributes.TargetViewLayer` | `Nullable`1<Int32>` | no |
| `500247` | `TuberAttributes.IsLeader` | `Nullable`1<Boolean>` | no |
| `500248` | `TuberAttributes.ForestPatrolCannotPlace` | `Boolean` | no |
| `500249` | `TuberAttributes.KeepersLastDelveClearing` | `EntityID` | no |
| `500250` | `TuberAttributes.KeepersLastDelveCard` | `EntityID` | no |
| `500251` | `TuberAttributes.UndoMovePiecesFirst` | `Nullable`1<Boolean>` | no |
| `500252` | `TuberAttributes.RevealedHandArchetypes` | `List`1<ArchetypeID>` | no |
| `500253` | `TuberAttributes.OutrageHandArchetypes` | `Dictionary`2<AccountID, List`1<ArchetypeID>>` | sì |
| `500254` | `TuberAttributes.KeeperLostRelicSource` | `EntityID` | no |
| `500255` | `TuberAttributes.OverrideSpringUprisingDieRoll` | `Nullable`1<Suits>` | no |
| `500256` | `TuberAttributes.HirelingControllerID` | `AccountID` | no |
| `500257` | `TuberAttributes.RevealedHandPlayerID` | `AccountID` | no |
| `500258` | `TuberAttributes.BluebirdNoblesControlledClearings` | `Nullable`1<Int32>` | no |
| `500259` | `TuberAttributes.BandTrapped` | `List`1<EntityID>` | no |
| `500260` | `TuberAttributes.IncorrectPlotGuesses` | `List`1<PlotTypes>` | no |
| `510000` | `TuberAttributes.LastDynastyBattleCount` | `Nullable`1<Int32>` | sì |
| `510001` | `TuberAttributes.LostCityControlledTurns` | `Nullable`1<Int32>` | sì |
| `510002` | `TuberAttributes.NumLegendaryForgeItemsCrafted` | `Nullable`1<Int32>` | no |
| `510003` | `TuberAttributes.NumBlackMarketSwaps` | `Nullable`1<Int32>` | no |
| `510004` | `TuberAttributes.NumCardsCrafted` | `Nullable`1<Int32>` | sì |
| `510100` | `TuberAttributes.DisableHirelingControlLoss` | `Nullable`1<Boolean>` | no |
| `510101` | `TuberAttributes.TemporaryHirelings` | `List`1<Factions>` | no |
| `510102` | `TuberAttributes.TemporaryHirelingChoices` | `Nullable`1<Int32>` | no |
| `510105` | `TuberAttributes.RemovedPiecesThisTurn` | `Nullable`1<Int32>` | no |
| `520000` | `TuberAttributes.IsHirelingsGame` | `Nullable`1<Boolean>` | no |
| `520001` | `TuberAttributes.IsLandmarksGame` | `Nullable`1<Boolean>` | no |
| `520002` | `TuberAttributes.BluffEnabled` | `Nullable`1<Boolean>` | sì |
| `600000` | `TCAttributes.NeighborArchs` | `List`1<ArchetypeID>` | no |
| `600001` | `TCAttributes.NeighborEntities` | `List`1<EntityID>` | no |
| `600002` | `TCAttributes.SelectionCounter` | `Nullable`1<Int32>` | sì |
| `600003` | `TCAttributes.GameLogs` | `List`1<SerializedGameLog>` | sì |
| `600004` | `TCAttributes.LogText` | `LocalizableTextVariables` | sì |
| `600005` | `TCAttributes.LogIndex` | `Nullable`1<Int32>` | sì |
| `610032` | `TCAttributes.UndoAbility` | `EntityID` | sì |
| `700000` | `TCAttributes.AISelectionEvaluator` | `AIEvaluator` | no |
| `700100` | `TCAttributes.PlayerPrefs` | `Dictionary`2<String, String>` | no |
| `979797` | `CoreAttributes.EntityIDAttribute` | `EntityID` | sì |
| `979798` | `CoreAttributes.MultipleEntityIDsAttribute` | `List`1<EntityID>` | no |
| `989898` | `CoreAttributes.AbilityIDAttribute` | `AbilityID` | sì |
| `1200070` | `TCAttributes.OnTurn` | `Nullable`1<Int32>` | sì |
| `1200100` | `TCAttributes.Points` | `Nullable`1<Int32>` | no |
| `1200101` | `TCAttributes.GeneralEvents` | `List`1<String>` | no |
| `1200105` | `TCAttributes.LogIndices` | `List`1<Int32>` | sì |
| `1200106` | `TCAttributes.ActionUndoID` | `ActionUndoID` | sì |
| `1200107` | `TCAttributes.ActionLogUndoIndex` | `Nullable`1<Int32>` | no |
| `1200110` | `TCAttributes.CurrentTurnPlayer` | `AccountID` | no |
| `1200140` | `TCAttributes.ChallengeProgress` | `Dictionary`2<Int32, Int32>` | no |
