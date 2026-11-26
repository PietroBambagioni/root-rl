using System;
using System.IO;
using BepInEx;
using Canis;
using HarmonyLib;
using tuber.canis;

namespace RootOracle;

// T2.4b, passo di scoperta: salva i dati di inizializzazione della partita creati dal menu
// (BepInEx/oracle_logs/matchinit_<data-ora>.json). Servono a costruire le partite da config.
// Priorità First: deve girare PRIMA di AutoplayPatch, che modifica isHuman.
[HarmonyPatch(typeof(TuberMatch), nameof(TuberMatch.Configure))]
internal static class MatchInitDump
{
    [HarmonyPriority(Priority.First)]
    private static void Prefix(MatchInitData mid)
    {
        if (mid == null) return;
        try
        {
            TuberMatchInitData? tuber = mid.TryCast<TuberMatchInitData>();
            string json = Canis.json.JSON.ToJSON(tuber != null ? tuber : mid, true);
            string path = Path.Combine(Paths.BepInExRootPath, "oracle_logs", $"matchinit_{DateTime.Now:yyyyMMdd_HHmmss}.json");
            File.WriteAllText(path, json);
            Plugin.Logger.LogInfo($"MatchInitDump: {path} ({json.Length} caratteri)");
        }
        catch (Exception e)
        {
            Plugin.Logger.LogWarning($"MatchInitDump: {e.GetType().Name}: {e.Message}");
        }
    }
}
