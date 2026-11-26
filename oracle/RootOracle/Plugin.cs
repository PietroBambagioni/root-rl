using System;
using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using BepInEx.Unity.IL2CPP;
using HarmonyLib;
using UnityEngine;

namespace RootOracle;

// Plugin dell'oracolo. Config: BepInEx/config/rootagent.oracle.cfg (creato al primo avvio).
[BepInPlugin("rootagent.oracle", "RootOracle", "0.4.0")]
public class Plugin : BasePlugin
{
    internal static ConfigEntry<float> TimeScale = null!;
    internal static ConfigEntry<bool> LogMessages = null!;
    internal static ConfigEntry<bool> Autoplay = null!;
    internal static ConfigEntry<int> AutoplayAiLevel = null!;
    internal static ConfigEntry<bool> SkipIntro = null!;
    internal static ManualLogSource Logger = null!;

    public override void Load()
    {
        Logger = Log;
        // T2.2: velocità del gioco. 1 = normale; per le partite dell'oracolo es. 10.
        TimeScale = Config.Bind("Speed", "TimeScale", 1f, "Moltiplicatore di velocità del gioco (1 = normale)");
        // T2.5: registra tutti i messaggi del motore in BepInEx/oracle_logs/*.jsonl
        LogMessages = Config.Bind("Oracle", "LogMessages", true, "Registra tutti i messaggi del motore delle regole");

        // T2.4b: tutti i seggi giocati dall'IA (default off: la bottle resta giocabile a mano)
        Autoplay = Config.Bind("Autoplay", "Enabled", false, "Tutti i seggi umani giocati dall'IA del gioco");
        AutoplayAiLevel = Config.Bind("Autoplay", "AiLevel", 1, "Livello IA per i seggi umani convertiti");
        SkipIntro = Config.Bind("Speed", "SkipIntro", true, "Salta l'introduzione all'avvio del gioco");

        AddComponent<SpeedController>();
        var harmony = new Harmony("rootagent.oracle");
        if (LogMessages.Value)
        {
            MessageLogger.Open(Paths.BepInExRootPath);
            harmony.PatchAll(typeof(MessageLogger));
        }
        if (Autoplay.Value) harmony.PatchAll(typeof(AutoplayPatch));
        if (SkipIntro.Value) harmony.PatchAll(typeof(SkipIntroPatch));
        Log.LogInfo($"RootOracle caricato: TimeScale={TimeScale.Value}, LogMessages={LogMessages.Value}, Autoplay={Autoplay.Value}");
    }
}

// Impone Time.timeScale a ogni frame: il gioco potrebbe reimpostarlo (pause, menu).
public class SpeedController : MonoBehaviour
{
    private int _overrides;

    public SpeedController(IntPtr ptr) : base(ptr) { }

    private void Update()
    {
        float target = Plugin.TimeScale.Value;
        if (Mathf.Approximately(Time.timeScale, target)) return;
        // Logga solo le prime volte: serve a capire se il gioco reimposta la velocità.
        if (_overrides++ < 5)
            Plugin.Logger.LogInfo($"TimeScale {Time.timeScale} -> {target}");
        Time.timeScale = target;
    }
}
