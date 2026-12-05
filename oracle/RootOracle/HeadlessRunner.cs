using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Threading;
using BepInEx;
using Canis;
using Canis.json.events;
using Canis.messages.sequence;
using Canis.utils.ids;
using HarmonyLib;
using Il2CppInterop.Runtime;
using Networking.selection.messages;
using tuber.canis;
using UnityEngine;

namespace RootOracle;

// Modalità headless (T4.8 / T4.7): istanzia TuberMatch direttamente senza tuber-client,
// lanciando Root.exe con `-batchmode -nographics`. Gira ~20x più veloce della modalità grafica
// (~4 s/partita a 4 giocatori con IA Hard) e produce gli stessi log .jsonl compatibili con
// `tools/oracle/oracle_replay.py` e `tools/oracle/oracle_to_replay.py`.
//
// Attivazione: [Headless] Enabled=true in rootagent.oracle.cfg oppure ROOT_HEADLESS=1.
// Override via variabili d'ambiente: ROOT_HEADLESS_TEMPLATE, ROOT_HEADLESS_GAMES,
// ROOT_HEADLESS_SEED, ROOT_HEADLESS_AILEVEL, ROOT_HEADLESS_OUT, ROOT_HEADLESS_LOG,
// ROOT_HEADLESS_RANDOM_SUITS, ROOT_HEADLESS_TIMEOUT.
public class HeadlessRunner : MonoBehaviour
{
    private static string? _json;
    private static int _gamesTarget;
    private static int _seedBase;
    private static int _aiLevel;
    private static string? _randomSuits;
    private static double _stallTimeout;
    private static int _gameIndex;
    private static int _completed;
    private static int _stalled;
    private static float _nextTryAt;
    private static int _tries;

    // Riferimenti statici: impediscono al GC .NET di raccogliere match o delegate IL2CPP.
    private static TuberMatch? _match;
    private static Il2CppSystem.Action<AccountID, DWDEvent>? _dispatcher;
    private static Stopwatch? _gameSw;
    private static Stopwatch? _totalSw;
    private static int _decBefore;
    private static int _msgBefore;
    private static volatile bool _finished;
    // Secondi di partita in cui è comparso il vincitore (-1 = non ancora)
    private static double _winnerSeenAt = -1;
    private static int _lastProgressCount = -1;
    private static double _lastProgressAt;
    private static readonly Dictionary<string, int> WinsByFaction = new();
    private static readonly Dictionary<string, string> AccountToFaction = new();

    private static int _decisions;
    private static int _messages;
    private static volatile bool _allowQuit;

    // Stato bridge TCP (T4.7): attivo quando ROOT_BRIDGE_PORT > 0
    // Massimo di richieste umane drenate in un singolo Update() prima di verificare timeout/stallo.
    private const int MaxBridgeStepsPerFrame = 16;
    // Tetto di sicurezza anti-loop per singola partita in modalità bridge (~250-500 decisioni tipiche).
    private const int MaxBridgeDecisionsPerGame = 2000;
    // Attesa massima di GameResults dopo il vincitore in modalità bridge (vedi Update)
    private const double WinnerGraceSeconds = 5.0;
    private static int _bridgePort;
    private static AccountID? _humanAccount;
    private static string _humanAccountId = "";
    private static string _currentGameId = "";
    private static readonly object SelectionLock = new();
    private static string? _pendingSelectionJson;
    private static int _lastHumanCounter = -1;

    // Watchdog (T4.7): negli stalli rari (~0,3% delle partite col ponte) il thread principale del
    // gioco si blocca, Update non gira più (niente rilevatore di stallo) e la coda del log resta nel
    // buffer da 64 KB, persa quando Python uccide la bottle. Un thread a parte svuota il log dopo
    // WatchdogIdleSeconds senza messaggi, così su disco c'è l'ultimo messaggio prima del blocco.
    private const int WatchdogIdleSeconds = 15;
    private static System.Threading.Timer? _watchdog;
    private static int _watchdogLastCount = -1;
    private static DateTime _watchdogLastAt = DateTime.UtcNow;
    private static bool _watchdogFired;

    public HeadlessRunner(IntPtr ptr) : base(ptr) { }

    private static void WatchdogTick(object? _)
    {
        int count = Volatile.Read(ref _messages) + Volatile.Read(ref _decisions);
        if (count != _watchdogLastCount)
        {
            _watchdogLastCount = count;
            _watchdogLastAt = DateTime.UtcNow;
            _watchdogFired = false;
            return;
        }
        if (_watchdogFired || _match == null || (DateTime.UtcNow - _watchdogLastAt).TotalSeconds < WatchdogIdleSeconds)
            return;
        _watchdogFired = true;
        MessageLogger.FlushCurrent();
        Plugin.Logger.LogWarning(
            $"HeadlessRunner watchdog: nessun messaggio da {WatchdogIdleSeconds}s nella partita {_currentGameId} " +
            $"(messaggi={_messages}, decisioni={_decisions}): log della partita svuotato su disco");
    }

    internal static void Install(Harmony harmony, bool logMessages)
    {
        _bridgePort = EnvInt("ROOT_BRIDGE_PORT", 0);
        if (_bridgePort > 0) logMessages = true;
        if (logMessages)
        {
            MessageLogger.ObserverOnly = Environment.GetEnvironmentVariable("ROOT_HEADLESS_ALL_RECIPIENTS") != "1";
            MessageLogger.WriteSnapshots = Environment.GetEnvironmentVariable("ROOT_HEADLESS_SNAPSHOTS") == "1";
            MessageLogger.Buffered = true;
            string? outDir = Environment.GetEnvironmentVariable("ROOT_HEADLESS_OUT");
            if (!string.IsNullOrWhiteSpace(outDir))
                MessageLogger.OpenDir(outDir);
            else
                MessageLogger.Open(Paths.BepInExRootPath);
            harmony.PatchAll(typeof(MessageLogger));
            harmony.PatchAll(typeof(DecisionLogger));
            _watchdog = new System.Threading.Timer(WatchdogTick, null, 5000, 5000);
        }
        harmony.PatchAll(typeof(DecreeMovePatch));
        // Law 9.6.4: installa la patch di sicurezza sugli scarti del Vagabondo solo in modalità
        // bridge (T4.7), lasciando invariata l'IA originale per la raccolta dataset BC (T4.8).
        if (_bridgePort > 0)
            harmony.PatchAll(typeof(VagabondDiscardPatch));
        harmony.PatchAll(typeof(HeadlessHooks));
    }

    private static void Finish(int code)
    {
        BridgeClient.Close();
        MessageLogger.Close();
        _allowQuit = true;
        Application.Quit(code);
    }

    private void Update()
    {
        try
        {
            Tick();
        }
        catch (Exception e)
        {
            Plugin.Logger.LogError($"HeadlessRunner Update: {e}");
            Finish(1);
        }
    }

    private static void Tick()
    {
        if (_json == null)
        {
            if (Time.realtimeSinceStartup < _nextTryAt) return;
            _nextTryAt = Time.realtimeSinceStartup + 0.5f;
            _tries++;

            string templatePath = EnvStr("ROOT_HEADLESS_TEMPLATE")
                ?? Path.Combine(Paths.ConfigPath, "rootagent.oracle.match.json");
            string json = File.ReadAllText(templatePath);
            // I converter JSON di Canis si registrano nei primi frame del bootstrap Unity
            if (Canis.json.JSON.Deserialize(json, Il2CppType.Of<TuberMatchInitData>()) == null)
            {
                if (_tries >= 40)
                {
                    Plugin.Logger.LogError("HeadlessRunner: timeout attesa inizializzazione JSON");
                    Finish(1);
                }
                return;
            }
            _json = json;
            _gamesTarget = EnvInt("ROOT_HEADLESS_GAMES", Plugin.HeadlessGames.Value);
            _seedBase = EnvInt("ROOT_HEADLESS_SEED", Plugin.HeadlessSeed.Value);
            _aiLevel = EnvInt("ROOT_HEADLESS_AILEVEL", Plugin.HeadlessAiLevel.Value);
            _randomSuits = EnvStr("ROOT_HEADLESS_RANDOM_SUITS");
            _stallTimeout = EnvInt("ROOT_HEADLESS_TIMEOUT", 60);
            _dispatcher = DelegateSupport.ConvertDelegate<Il2CppSystem.Action<AccountID, DWDEvent>>(
                new Action<AccountID, DWDEvent>(OnMessage));
            Plugin.Logger.LogInfo(
                $"HeadlessRunner: pronto dopo {Time.realtimeSinceStartup:F1}s | " +
                $"template={templatePath}, games={_gamesTarget}, seed={_seedBase}, " +
                $"aiLevel={_aiLevel}, randomSuits={_randomSuits ?? "template"}");
            _totalSw = Stopwatch.StartNew();
            if (_bridgePort > 0)
            {
                BridgeClient.Connect(_bridgePort);
                BridgeClient.SendReady();
                if (!StartNextBridgeGame())
                    Finish(0);
            }
            else
            {
                StartNextGame();
            }
            return;
        }

        if (_match == null) return;

        // In modalità bridge drena le richieste in sospeso del seggio controllato dall'agente Python
        if (_bridgePort > 0)
        {
            for (int step = 0; step < MaxBridgeStepsPerFrame; step++)
            {
                string? selJson;
                lock (SelectionLock)
                {
                    selJson = _pendingSelectionJson;
                    _pendingSelectionJson = null;
                }
                if (selJson == null) break;
                var reply = BridgeClient.RequestDecision(selJson);
                if (reply == null)
                {
                    Plugin.Logger.LogWarning("BridgeClient: connessione chiusa dal server Python");
                    Finish(0);
                    return;
                }
                var respObj = BridgeClient.DeserializeResponse(reply.Value.kind, reply.Value.msgJson);
                if (respObj == null)
                {
                    Plugin.Logger.LogError($"BridgeClient: deserializzazione fallita per {reply.Value.kind}");
                    Finish(1);
                    return;
                }
                Interlocked.Increment(ref _decisions);
                _match.Write(respObj, _humanAccount);
                if (_finished) break;
            }
        }

        int progress = (_decisions - _decBefore) + (_messages - _msgBefore);
        double elapsed = _gameSw!.Elapsed.TotalSeconds;
        if (progress != _lastProgressCount)
        {
            _lastProgressCount = progress;
            _lastProgressAt = elapsed;
        }

        // In modalità bridge, dopo aver fissato il vincitore e prima di GameResults, il gioco può
        // chiedere ancora qualcosa al seggio dell'agente (es. pesca e scarto della Sera): chiudere
        // subito lascerebbe il log senza vincitore e il replay non potrebbe applicare la Law 3.1.
        // Si attende GameResults, con un margine se non arriva.
        bool winnerExists = _match.WinnerExists;
        if (winnerExists && _winnerSeenAt < 0) _winnerSeenAt = elapsed;
        bool done = _finished || (winnerExists && (_bridgePort <= 0 || elapsed - _winnerSeenAt > WinnerGraceSeconds));
        int curDecs = _decisions - _decBefore;
        bool stalled = (elapsed - _lastProgressAt) > _stallTimeout || (_bridgePort > 0 && curDecs > MaxBridgeDecisionsPerGame);
        if (!done && !stalled) return;

        _gameSw.Stop();
        int decs = _decisions - _decBefore;
        string winner = "";
        if (stalled && !done)
        {
            _stalled++;
            Plugin.Logger.LogWarning(
                $"HeadlessRunner game {_gameIndex}: stallo dopo {elapsed:F1}s (decs={decs})");
        }
        else
        {
            _completed++;
            string winnerId = _match.Winner?.ToString() ?? "";
            winner = AccountToFaction.TryGetValue(winnerId, out string? fac) ? fac : winnerId;
            if (!string.IsNullOrEmpty(winner))
                WinsByFaction[winner] = WinsByFaction.TryGetValue(winner, out int c) ? c + 1 : 1;
            Plugin.Logger.LogInfo(
                $"HeadlessRunner game {_gameIndex}: {elapsed:F2}s winner={winner} " +
                $"decs={decs} ({decs / Math.Max(elapsed, 1e-6):F1} dec/s)");
        }

        _match = null;
        if (_bridgePort > 0)
        {
            MessageLogger.FlushCurrent();
            BridgeClient.SendDone(winner, stalled && !done, _currentGameId, decs);
            if (!StartNextBridgeGame())
                Finish(0);
            return;
        }
        if (_gamesTarget == 0 || _gameIndex < _gamesTarget)
        {
            StartNextGame();
            return;
        }

        _totalSw!.Stop();
        double secs = _totalSw.Elapsed.TotalSeconds;
        string summary = string.Join(", ", WinsByFaction);
        Plugin.Logger.LogInfo(
            $"HeadlessRunner TOTALE: {_completed}/{_gameIndex} completate ({_stalled} stalli) in {secs:F2}s " +
            $"({secs / Math.Max(_completed, 1):F2}s/partita, {_completed / Math.Max(secs, 1e-6) * 60.0:F1} partite/min, " +
            $"{_decisions} dec, {_decisions / Math.Max(secs, 1e-6):F1} dec/s) | vittorie: {summary}");
        Finish(0);
    }

    private static void OnMessage(AccountID acc, DWDEvent ev)
    {
        Interlocked.Increment(ref _messages);
        if (ev == null) return;
        string typeName = ev.GetIl2CppType().Name;
        if (typeName == "GameResults")
            _finished = true;
        if (_bridgePort > 0 && !string.IsNullOrEmpty(_humanAccountId) && acc?.ToString() == _humanAccountId)
        {
            var seqMsg = ev.TryCast<SequenceMessage>();
            var sel = seqMsg?.Msg?.TryCast<SelectionMessage>() ?? ev.TryCast<SelectionMessage>();
            if (sel != null)
            {
                int counter = sel.Counter;
                lock (SelectionLock)
                {
                    if (counter != _lastHumanCounter)
                    {
                        _lastHumanCounter = counter;
                        string json = Canis.json.JSON.ToJSON(sel, false);
                        // I prompt di conferma Undo esistono solo nell'UI umana e non sono punti di
                        // controllo della Law: non vanno registrati come "request" nel log replay.
                        string pid = sel.Prompt?.ID ?? "";
                        if (!pid.StartsWith("tuber.canis.undo.", StringComparison.Ordinal))
                            MessageLogger.WriteExtra("request", json);
                        _pendingSelectionJson = json;
                    }
                }
            }
        }
    }

    private static void StartNextGame()
    {
        _gameIndex++;
        var mid = Canis.json.JSON.Deserialize(_json!, Il2CppType.Of<TuberMatchInitData>()).Cast<TuberMatchInitData>();
        mid.gameID = GameID.CreateID(Guid.NewGuid().ToString()).Cast<GameID>();
        mid.randomSeed = _seedBase != 0 ? _seedBase + _gameIndex - 1 : new System.Random().Next(1, int.MaxValue);
        mid.createdAt = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

        if (!string.IsNullOrWhiteSpace(_randomSuits) && mid.options != null)
        {
            bool rs = _randomSuits.Equals("1", StringComparison.OrdinalIgnoreCase)
                || _randomSuits.Equals("true", StringComparison.OrdinalIgnoreCase);
            mid.options["RandomSuits"] = rs ? "True" : "False";
        }

        AccountToFaction.Clear();
        if (mid.TuberPlayers != null)
        {
            for (int i = 0; i < mid.TuberPlayers.Count; i++)
            {
                var p = mid.TuberPlayers[i];
                p.isHuman = false;
                if (_aiLevel >= 0) p.aiLevel = _aiLevel;
                string? acc = p.accountID?.ToString();
                if (!string.IsNullOrEmpty(acc))
                    AccountToFaction[acc] = p.Faction.ToString();
            }
        }
        if (mid.players != null)
        {
            for (int i = 0; i < mid.players.Count; i++)
            {
                mid.players[i].isHuman = false;
                if (_aiLevel >= 0) mid.players[i].aiLevel = _aiLevel;
            }
        }

        _decBefore = _decisions;
        _msgBefore = _messages;
        _finished = false;
        _winnerSeenAt = -1;
        _lastProgressCount = -1;
        _lastProgressAt = 0;
        _gameSw = Stopwatch.StartNew();

        var match = new TuberMatch();
        match.UseTimers = false;
        match.UseTurnTimers = false;
        match.SetMessageDispatcher(_dispatcher);
        match.Configure(mid);
        _match = match;
        match.Start();
    }

    private static bool StartNextBridgeGame()
    {
        using var doc = BridgeClient.ReadCommand();
        if (doc == null) return false;
        var root = doc.RootElement;
        string cmd = root.GetProperty("cmd").GetString() ?? "";
        if (cmd != "start") return false;

        string templateJson = root.TryGetProperty("template", out var tmplProp) && !string.IsNullOrWhiteSpace(tmplProp.GetString())
            ? File.ReadAllText(tmplProp.GetString()!)
            : _json!;
        int seed = root.TryGetProperty("seed", out var seedProp) ? seedProp.GetInt32() : new System.Random().Next(1, int.MaxValue);
        int aiLevel = root.TryGetProperty("ai_level", out var aiProp) ? aiProp.GetInt32() : _aiLevel;
        bool randomSuits = root.TryGetProperty("random_suits", out var rsProp) && rsProp.GetBoolean();
        string agentFaction = root.GetProperty("agent_faction").GetString() ?? "";
        // Ordine di turno imposto da Python (T4.7): il gioco altrimenti lo sceglie con una casualità
        // che non dipende da `randomSeed`. `PlayerStartingOrder` = posizione nel giro di turno.
        var seatOrder = new List<string>();
        if (root.TryGetProperty("seat_order", out var seatProp))
            foreach (var s in seatProp.EnumerateArray())
                seatOrder.Add(s.GetString() ?? "");

        _gameIndex++;
        var mid = Canis.json.JSON.Deserialize(templateJson, Il2CppType.Of<TuberMatchInitData>()).Cast<TuberMatchInitData>();
        string guid = Guid.NewGuid().ToString();
        _currentGameId = guid;
        MessageLogger.ActiveGameFilter = guid;
        mid.gameID = GameID.CreateID(guid).Cast<GameID>();
        mid.randomSeed = seed;
        mid.createdAt = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        if (mid.options != null)
            mid.options["RandomSuits"] = randomSuits ? "True" : "False";

        AccountToFaction.Clear();
        _humanAccount = null;
        _humanAccountId = "";
        lock (SelectionLock) { _pendingSelectionJson = null; }
        _lastHumanCounter = -1;

        var humanIndices = new HashSet<int>();
        var unseated = new List<string>();
        if (mid.TuberPlayers != null)
        {
            for (int i = 0; i < mid.TuberPlayers.Count; i++)
            {
                var p = mid.TuberPlayers[i];
                string fac = p.Faction.ToString();
                if (seatOrder.Count > 0)
                {
                    p.PlayerStartingOrder = seatOrder.IndexOf(fac);
                    if (p.PlayerStartingOrder < 0) unseated.Add(fac);
                }
                bool isAgent = fac == agentFaction;
                p.isHuman = isAgent;
                p.aiLevel = isAgent ? 0 : aiLevel;
                if (isAgent)
                {
                    humanIndices.Add(i);
                    _humanAccount = p.accountID;
                    _humanAccountId = p.accountID?.ToString() ?? "";
                }
                string? acc = p.accountID?.ToString();
                if (!string.IsNullOrEmpty(acc))
                    AccountToFaction[acc] = fac;
            }
        }
        if (mid.players != null)
        {
            for (int i = 0; i < mid.players.Count; i++)
            {
                bool isAgent = humanIndices.Contains(i);
                mid.players[i].isHuman = isAgent;
                mid.players[i].aiLevel = isAgent ? 0 : aiLevel;
            }
        }
        if (_humanAccount == null || string.IsNullOrEmpty(_humanAccountId))
        {
            string avail = string.Join(", ", AccountToFaction.Values);
            string err = $"agent_faction '{agentFaction}' non trovata nel template (disponibili: {avail})";
            Plugin.Logger.LogError($"HeadlessRunner: {err}");
            BridgeClient.SendDone("", stalled: true, guid, 0, err);
            return false;
        }
        if (unseated.Count > 0)
        {
            string err = $"seat_order [{string.Join(", ", seatOrder)}] non contiene: {string.Join(", ", unseated)}";
            Plugin.Logger.LogError($"HeadlessRunner: {err}");
            BridgeClient.SendDone("", stalled: true, guid, 0, err);
            return false;
        }

        _decBefore = _decisions;
        _msgBefore = _messages;
        _finished = false;
        _winnerSeenAt = -1;
        _lastProgressCount = -1;
        _lastProgressAt = 0;
        _gameSw = Stopwatch.StartNew();

        var match = new TuberMatch();
        match.UseTimers = false;
        match.UseTurnTimers = false;
        match.SetMessageDispatcher(_dispatcher);
        match.Configure(mid);
        _match = match;
        match.Start();
        return true;
    }

    private static string? EnvStr(string name)
    {
        string? v = Environment.GetEnvironmentVariable(name);
        return string.IsNullOrWhiteSpace(v) ? null : v;
    }

    private static int EnvInt(string name, int fallback) =>
        int.TryParse(Environment.GetEnvironmentVariable(name), out int v) ? v : fallback;

    [HarmonyPatch]
    private static class HeadlessHooks
    {
        // Senza questa patch Canis inserisce ~300 ms di attesa artificiale prima di ogni scelta
        // dell'IA (~280 decisioni x 0,3 s = ~85 s a partita). Restituendo null/0 gira a velocità CPU.
        [HarmonyPatch(typeof(Canis.Match), nameof(Canis.Match.AIDecisionDelayForSelection))]
        [HarmonyPrefix]
        private static bool NoAiDelay(ref Il2CppSystem.Nullable<int> __result)
        {
            __result = new Il2CppSystem.Nullable<int>();
            return false;
        }

        [HarmonyPatch(typeof(TuberMatch), nameof(TuberMatch.GetPreAIDecisionAction))]
        [HarmonyPrefix]
        private static void CountDecision(SelectionMessage selection)
        {
            Interlocked.Increment(ref _decisions);
            if (_bridgePort > 0 && BridgeClient.Active && selection != null)
            {
                string promptId = selection.Prompt?.ID ?? "";
                BridgeClient.SendCheckpoint(promptId);
            }
        }

        // In `-batchmode -nographics` il client può invocare Application.Quit() allo splash/landing:
        // lo blocchiamo finché HeadlessRunner non ha terminato tutte le partite.
        [HarmonyPatch(typeof(Application), nameof(Application.Quit), new Type[0])]
        [HarmonyPrefix]
        private static bool BlockQuit0() => _allowQuit;

        [HarmonyPatch(typeof(Application), nameof(Application.Quit), new[] { typeof(int) })]
        [HarmonyPrefix]
        private static bool BlockQuit1(int exitCode) => _allowQuit;
    }
}
