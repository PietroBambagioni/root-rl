using System;
using System.IO;
using Canis.json.events;
using Canis.utils.ids;
using HarmonyLib;

namespace RootOracle;

// T2.5: registra OGNI messaggio che il motore delle regole invia ai giocatori.
// Punto di aggancio: Canis.Match.DispatchMessage(AccountID, DWDEvent, bool) = uscita unica
// dei messaggi verso ciascun giocatore (da qui passano anche le displayActions dei salvataggi).
// Output: BepInEx/oracle_logs/<data-ora>.jsonl, una riga per messaggio:
//   {"seq": n, "to": "<accountID>", "store": true|false, "msg": <JSON del gioco>}
[HarmonyPatch(typeof(Canis.Match), nameof(Canis.Match.DispatchMessage))]
internal static class MessageLogger
{
    private static readonly object Lock = new();
    private static StreamWriter? _writer;
    private static long _seq;

    internal static void Open(string bepinexDir)
    {
        string dir = Path.Combine(bepinexDir, "oracle_logs");
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, $"{DateTime.Now:yyyyMMdd_HHmmss}.jsonl");
        _writer = new StreamWriter(path, append: false) { AutoFlush = true };
        Plugin.Logger.LogInfo($"oracle log: {path}");
    }

    // Prefix: il messaggio viene registrato prima che il gioco lo elabori.
    private static void Prefix(AccountID accountID, DWDEvent message, bool shouldStoreDisplayAction)
    {
        if (_writer == null || message == null) return;
        try
        {
            string json = Canis.json.JSON.ToJSON(message, false);
            string to = accountID?.ToString() ?? "";
            lock (Lock)
            {
                long seq = _seq++;
                _writer.WriteLine($"{{\"seq\":{seq},\"to\":\"{to}\",\"store\":{(shouldStoreDisplayAction ? "true" : "false")},\"msg\":{json}}}");
                if (seq < 3) Plugin.Logger.LogInfo($"messaggio #{seq} intercettato: {json.Substring(0, Math.Min(120, json.Length))}");
            }
        }
        catch (Exception e)
        {
            // Mai far crashare il gioco per colpa del logger
            Plugin.Logger.LogWarning($"MessageLogger: {e.GetType().Name}: {e.Message}");
        }
    }
}
