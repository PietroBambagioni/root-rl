using System;
using System.IO;
using Canis.actions;
using Canis.json.events;
using Canis.matchThread;
using Canis.utils.ids;
using HarmonyLib;
using Networking.selection.messages;
using tuber.canis;

namespace RootOracle;

// T2.5: registra OGNI messaggio che il motore delle regole invia ai giocatori.
// Punto di aggancio: Canis.Match.DispatchMessage(AccountID, DWDEvent, bool) = uscita unica
// dei messaggi verso ciascun giocatore (da qui passano anche le displayActions dei salvataggi).
// Output: BepInEx/oracle_logs/<gameID>.jsonl, una riga per messaggio:
//   {"seq": n, "to": "<accountID>", "store": true|false, "msg": <JSON del gioco>}
// più le istantanee di controllo dello stato completo del motore (T2.5b), prima di ogni inizio
// turno (StartSequence "PlayerTurn") e prima di GameResults:
//   {"seq": n, "snapshot": <SerializedGameState>}
// Un'istantanea con seq n = stato dopo i messaggi con seq < n.
// Decisioni (T2.5c, vedi DecisionLogger): richieste {"seq": n, "request": ...} e risposte
// {"seq": n, "response": {"counter": c, "msg": ...}}, con n = seq del prossimo messaggio.
[HarmonyPatch(typeof(Canis.Match), nameof(Canis.Match.DispatchMessage))]
internal static class MessageLogger
{
    private static readonly object Lock = new();
    private static string _dir = "";
    private static string _gameID = "";
    private static StreamWriter? _writer;
    private static long _seq;
    // In modalità headless: registra solo il flusso osservatore (to == ""), evita il flush a ogni
    // riga e (opzionalmente) salta gli snapshot completi che `oracle_to_replay.py` non usa.
    internal static bool ObserverOnly;
    internal static bool WriteSnapshots = true;
    internal static bool Buffered;
    // In modalità bridge: filtra eventuali messaggi tardivi della partita precedente
    internal static string ActiveGameFilter = "";

    internal static void Open(string bepinexDir) => OpenDir(Path.Combine(bepinexDir, "oracle_logs"));

    internal static void OpenDir(string dir)
    {
        _dir = dir;
        Directory.CreateDirectory(_dir);
        Plugin.Logger.LogInfo($"oracle log: {_dir}\\<gameID>.jsonl (observerOnly={ObserverOnly}, snapshots={WriteSnapshots}, buffered={Buffered})");
    }

    internal static void Close()
    {
        lock (Lock)
        {
            _writer?.Flush();
            _writer?.Dispose();
            _writer = null;
            _gameID = "";
        }
    }

    internal static void FlushCurrent()
    {
        lock (Lock)
        {
            _writer?.Flush();
        }
    }

    // Prefix: il messaggio viene registrato prima che il gioco lo elabori.
    private static void Prefix(Canis.Match __instance, AccountID accountID, DWDEvent message, bool shouldStoreDisplayAction)
    {
        if (_dir == "" || message == null) return;
        if (ObserverOnly && accountID != null) return;
        string gid = __instance.GameID._ID.ToString();
        if (!string.IsNullOrEmpty(ActiveGameFilter) && gid != ActiveGameFilter) return;
        try
        {
            string json = Canis.json.JSON.ToJSON(message, false);
            string to = accountID?.ToString() ?? "";
            lock (Lock)
            {
                SwitchGame(gid);
                // Istantanea una sola volta per messaggio: sul flusso senza destinatario
                if (WriteSnapshots && to == "" && IsCheckpoint(json)) WriteSnapshot(__instance);
                _writer!.WriteLine($"{{\"seq\":{_seq++},\"to\":\"{to}\",\"store\":{(shouldStoreDisplayAction ? "true" : "false")},\"msg\":{json}}}");
            }
            if (to == "" && BridgeClient.Active)
                BridgeClient.SendObserverMsg(json);
        }
        catch (Exception e)
        {
            // Mai far crashare il gioco per colpa del logger
            Plugin.Logger.LogWarning($"MessageLogger: {e.GetType().Name}: {e.Message}");
        }
    }

    private static void SwitchGame(string gameID)
    {
        if (gameID == _gameID) return;
        _writer?.Flush();
        _writer?.Dispose();
        _gameID = gameID;
        _seq = 0;
        _writer = new StreamWriter(Path.Combine(_dir, $"{gameID}.jsonl"), append: false, new System.Text.UTF8Encoding(false), 65536)
        {
            AutoFlush = !Buffered
        };
        Plugin.Logger.LogInfo($"MessageLogger: nuova partita {gameID}");
    }

    // Riga extra (decisioni) nel file della partita in corso, senza consumare un seq
    internal static void WriteExtra(string kind, string json)
    {
        lock (Lock)
        {
            _writer?.WriteLine($"{{\"seq\":{_seq},\"{kind}\":{json}}}");
        }
    }

    private static bool IsCheckpoint(string json) =>
        json.Contains("\"name\":\"GameResults\"") ||
        (json.Contains("\"name\":\"StartSequence\"") && json.Contains("\"name\":\"PlayerTurn\""));

    private static void WriteSnapshot(Canis.Match match)
    {
        var accounts = new Il2CppSystem.Collections.Generic.List<AccountID>();
        foreach (AccountID a in match.AIAccountIDs) accounts.Add(a);
        foreach (AccountID a in match.HumanAccountIDs) accounts.Add(a);
        var state = new SerializeGameState(match.Playmat, accounts.Cast<Il2CppSystem.Collections.Generic.IEnumerable<AccountID>>(), match).GetState();
        _writer!.WriteLine($"{{\"seq\":{_seq},\"snapshot\":{Canis.json.JSON.ToJSON(state, false)}}}");
    }
}

// T2.5c: decisioni di ogni giocatore. Richiesta = tipo di scelta + opzioni legali,
// risposta = scelta fatta (stesso counter). Tre punti candidati, da confermare sul campo.
[HarmonyPatch]
internal static class DecisionLogger
{
    // Richiesta passata all'IA prima che decida
    [HarmonyPatch(typeof(TuberMatch), nameof(TuberMatch.GetPreAIDecisionAction)), HarmonyPrefix]
    private static void AIRequest(SelectionMessage selection) => Log("request", selection);

    // Richiesta registrata per un giocatore (umano); in modalità bridge usa "request" così
    // `tools/oracle/oracle_to_replay.py` valida anche le decisioni dell'agente a 0 differenze.
    [HarmonyPatch(typeof(Canis.Match), nameof(Canis.Match.SetPlayerSelectionMessage)), HarmonyPrefix]
    private static void PlayerRequest(SelectionMessage selectionMsg) =>
        Log(BridgeClient.Active ? "request" : "request_player", selectionMsg);

    // Risposta consumata dal thread della partita
    [HarmonyPatch(typeof(MatchThreadV2), nameof(MatchThreadV2.ConsumeCounter)), HarmonyPrefix]
    private static void Response(int counter, Il2CppSystem.Object message)
    {
        if (message == null) return;
        try
        {
            string json = Canis.json.JSON.ToJSON(message, false);
            MessageLogger.WriteExtra("response", $"{{\"counter\":{counter},\"msg\":{json}}}");
        }
        catch (Exception e)
        {
            Plugin.Logger.LogWarning($"DecisionLogger response: {e.GetType().Name}: {e.Message}");
        }
    }

    private static void Log(string kind, SelectionMessage msg)
    {
        if (msg == null) return;
        try
        {
            MessageLogger.WriteExtra(kind, Canis.json.JSON.ToJSON(msg, false));
        }
        catch (Exception e)
        {
            Plugin.Logger.LogWarning($"DecisionLogger {kind}: {e.GetType().Name}: {e.Message}");
        }
    }
}
