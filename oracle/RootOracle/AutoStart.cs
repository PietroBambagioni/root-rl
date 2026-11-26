using System;
using System.IO;
using BepInEx;
using Canis.utils.ids;
using dwd.core.commands;
using HarmonyLib;
using Il2CppInterop.Runtime;
using tuber.canis;
using tuber.client.match.commands;
using tuber.client.menus.commands;
using tuber.client.prompt.behaviours;
using UnityEngine;

namespace RootOracle;

// T2.4b: partite in serie senza intervento.
// 1. Quando parte la schermata principale (RunLandingFlow) la mod legge il modello di partita
//    BepInEx/config/rootagent.oracle.match.json (formato del gioco, ricavato da MatchInitDump),
//    gli dà un nuovo gameID e un seed e lancia PlayOfflineMatch.
// 2. A fine partita chiude da sola la schermata dei risultati: il gioco torna alla schermata
//    principale e, dopo PostMatchDelaySeconds, si riparte dal punto 1, fino a [AutoStart] Games partite (0 = senza limite).
public class AutoStarter : MonoBehaviour
{
    internal static float MenuReadyAt = -1f;   // tempo reale in cui è comparsa la schermata principale
    private static int _started;

    public AutoStarter(IntPtr ptr) : base(ptr) { }

    private void Update()
    {
        if (MenuReadyAt < 0f || Time.realtimeSinceStartup - MenuReadyAt < Plugin.AutoStartDelay.Value) return;
        MenuReadyAt = -1f;
        int limit = Plugin.AutoStartGames.Value;
        if (limit > 0 && _started >= limit)
        {
            Plugin.Logger.LogInfo($"AutoStart: {_started} partite avviate, limite raggiunto");
            return;
        }
        try
        {
            TuberMatchInitData mid = LoadTemplate();
            CommandUtil.Execute(new PlayOfflineMatch(mid, false));
            _started++;
            Plugin.Logger.LogInfo($"AutoStart: partita {_started} avviata (gameID {mid.gameID._ID}, seed {mid.randomSeed}, mappa {mid.ChosenMap})");
        }
        catch (Exception e)
        {
            Plugin.Logger.LogError($"AutoStart: {e.GetType().Name}: {e.Message}");
        }
    }

    private static TuberMatchInitData LoadTemplate()
    {
        string path = Path.Combine(Paths.ConfigPath, "rootagent.oracle.match.json");
        string json = File.ReadAllText(path);
        var mid = Canis.json.JSON.Deserialize(json, Il2CppType.Of<TuberMatchInitData>()).Cast<TuberMatchInitData>();
        // Nuovo gameID a ogni partita: il gioco riusa l'ID offline e i log si confonderebbero
        mid.gameID = GameID.CreateID(Guid.NewGuid().ToString()).Cast<GameID>();
        int seed = Plugin.AutoStartSeed.Value;
        mid.randomSeed = seed != 0 ? seed + _started : new System.Random().Next(1, int.MaxValue);
        mid.createdAt = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        return mid;
    }
}

// Schermata principale pronta: segnala ad AutoStarter (che aspetta AutoStartDelay secondi).
// All'avvio scattano RunLandingFlow e LandingPromptBehaviour.initialize.
[HarmonyPatch]
internal static class LandingFlowPatch
{
    [HarmonyPatch(typeof(RunLandingFlow), "execute"), HarmonyPrefix]
    private static void Flow() => Signal("RunLandingFlow");

    [HarmonyPatch(typeof(tuber.client.menus.prompts.LandingPromptBehaviour), "initialize"), HarmonyPrefix]
    private static void Screen() => Signal("LandingPromptBehaviour");

    // Tornando dal fine partita nessuno dei due segnali sopra scatta (il menu viene solo riattivato):
    // dall'inizio di RunPostMatchFlow si aspetta PostMatchDelaySeconds in più.
    [HarmonyPatch(typeof(RunPostMatchFlow), "execute"), HarmonyPrefix]
    private static void PostMatch()
    {
        Signal("RunPostMatchFlow");
        AutoStarter.MenuReadyAt += Plugin.AutoStartPostMatchDelay.Value;
    }

    private static void Signal(string source)
    {
        Plugin.Logger.LogInfo($"AutoStart: schermata principale ({source})");
        AutoStarter.MenuReadyAt = Time.realtimeSinceStartup;
    }
}

// Fine partita: chiude da sola la schermata dei risultati.
[HarmonyPatch(typeof(GameResultsPromptBehaviour), "initialize")]
internal static class GameResultsPatch
{
    private static void Postfix(GameResultsPromptBehaviour __instance)
    {
        Plugin.Logger.LogInfo("AutoStart: risultati mostrati, chiudo la schermata");
        __instance.Event_Close();
    }
}

// Traccia dei flussi del menu: serve solo a capire dove si blocca la catena, se si blocca.
[HarmonyPatch]
internal static class FlowTrace
{
    [HarmonyPatch(typeof(TuberExitMatch), "execute"), HarmonyPrefix]
    private static void ExitMatch() => Plugin.Logger.LogInfo("AutoStart: flusso TuberExitMatch");

    [HarmonyPatch(typeof(PlayOfflineMatch), "establishMatchContext"), HarmonyPrefix]
    private static void Establish() => Plugin.Logger.LogInfo("AutoStart: flusso PlayOfflineMatch.establishMatchContext");
}
