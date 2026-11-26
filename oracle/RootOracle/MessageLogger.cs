using System;
using System.IO;
using Canis.actions;
using Canis.json.events;
using Canis.utils.ids;
using HarmonyLib;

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
[HarmonyPatch(typeof(Canis.Match), nameof(Canis.Match.DispatchMessage))]
internal static class MessageLogger
{
    private static readonly object Lock = new();
    private static string _dir = "";
    private static string _gameID = "";
    private static StreamWriter? _writer;
    private static long _seq;

    internal static void Open(string bepinexDir)
    {
        _dir = Path.Combine(bepinexDir, "oracle_logs");
        Directory.CreateDirectory(_dir);
        Plugin.Logger.LogInfo($"oracle log: {_dir}\\<gameID>.jsonl");
    }

    // Prefix: il messaggio viene registrato prima che il gioco lo elabori.
    private static void Prefix(Canis.Match __instance, AccountID accountID, DWDEvent message, bool shouldStoreDisplayAction)
    {
        if (_dir == "" || message == null) return;
        try
        {
            string json = Canis.json.JSON.ToJSON(message, false);
            string to = accountID?.ToString() ?? "";
            lock (Lock)
            {
                SwitchGame(__instance.GameID._ID.ToString());
                // Istantanea una sola volta per messaggio: sul flusso senza destinatario
                if (to == "" && IsCheckpoint(json)) WriteSnapshot(__instance);
                _writer!.WriteLine($"{{\"seq\":{_seq++},\"to\":\"{to}\",\"store\":{(shouldStoreDisplayAction ? "true" : "false")},\"msg\":{json}}}");
            }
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
        _writer?.Dispose();
        _gameID = gameID;
        _seq = 0;
        _writer = new StreamWriter(Path.Combine(_dir, $"{gameID}.jsonl"), append: false) { AutoFlush = true };
        Plugin.Logger.LogInfo($"MessageLogger: nuova partita {gameID}");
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
