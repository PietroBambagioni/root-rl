using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using BepInEx;
using Canis;
using Canis.json.events;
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
// `tools/oracle_replay.py` e `tools/oracle_to_replay.py`.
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
    private static int _lastProgressCount = -1;
    private static double _lastProgressAt;
    private static readonly Dictionary<string, int> WinsByFaction = new();
    private static readonly Dictionary<string, string> AccountToFaction = new();

    private static int _decisions;
    private static int _messages;
    private static volatile bool _allowQuit;

    public HeadlessRunner(IntPtr ptr) : base(ptr) { }

    internal static void Install(Harmony harmony, bool logMessages)
    {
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
        }
        harmony.PatchAll(typeof(DecreeMovePatch));
        harmony.PatchAll(typeof(HeadlessHooks));
    }

    private static void Finish(int code)
    {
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
            StartNextGame();
            return;
        }

        if (_match == null) return;

        int progress = (_decisions - _decBefore) + (_messages - _msgBefore);
        double elapsed = _gameSw!.Elapsed.TotalSeconds;
        if (progress != _lastProgressCount)
        {
            _lastProgressCount = progress;
            _lastProgressAt = elapsed;
        }

        bool done = _match.WinnerExists || _finished;
        bool stalled = (elapsed - _lastProgressAt) > _stallTimeout;
        if (!done && !stalled) return;

        _gameSw.Stop();
        int decs = _decisions - _decBefore;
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
            string winner = AccountToFaction.TryGetValue(winnerId, out string? fac) ? fac : winnerId;
            if (!string.IsNullOrEmpty(winner))
                WinsByFaction[winner] = WinsByFaction.TryGetValue(winner, out int c) ? c + 1 : 1;
            Plugin.Logger.LogInfo(
                $"HeadlessRunner game {_gameIndex}: {elapsed:F2}s winner={winner} " +
                $"decs={decs} ({decs / Math.Max(elapsed, 1e-6):F1} dec/s)");
        }

        _match = null;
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
        if (ev != null && ev.GetIl2CppType().Name == "GameResults")
            _finished = true;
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
