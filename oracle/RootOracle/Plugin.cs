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
    internal static ConfigEntry<bool> AutoStart = null!;
    internal static ConfigEntry<int> AutoStartGames = null!;
    internal static ConfigEntry<int> AutoStartSeed = null!;
    internal static ConfigEntry<float> AutoStartDelay = null!;
    internal static ConfigEntry<float> AutoStartPostMatchDelay = null!;
    internal static ConfigEntry<bool> Headless = null!;
    internal static ConfigEntry<int> HeadlessGames = null!;
    internal static ConfigEntry<int> HeadlessSeed = null!;
    internal static ConfigEntry<int> HeadlessAiLevel = null!;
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
        // T2.4b: partite in serie dal modello config/rootagent.oracle.match.json (richiede Autoplay)
        AutoStart = Config.Bind("AutoStart", "Enabled", false, "Avvia da solo le partite dal modello rootagent.oracle.match.json");
        AutoStartGames = Config.Bind("AutoStart", "Games", 0, "Numero di partite da avviare (0 = senza limite)");
        AutoStartSeed = Config.Bind("AutoStart", "Seed", 0, "Seed della prima partita, poi +1 per partita (0 = casuale)");
        AutoStartDelay = Config.Bind("AutoStart", "DelaySeconds", 3f, "Attesa sulla schermata principale prima di avviare");
        AutoStartPostMatchDelay = Config.Bind("AutoStart", "PostMatchDelaySeconds", 8f, "Attesa in più dopo il fine partita, prima della partita successiva");

        // T4.8: esecuzione headless di TuberMatch senza client grafico (-batchmode -nographics)
        Headless = Config.Bind("Headless", "Enabled", false, "Esegue TuberMatch senza grafica (oppure env ROOT_HEADLESS=1)");
        HeadlessGames = Config.Bind("Headless", "Games", 10, "Numero di partite headless da eseguire (0 = senza limite)");
        HeadlessSeed = Config.Bind("Headless", "Seed", 0, "Seed iniziale headless (0 = casuale)");
        HeadlessAiLevel = Config.Bind("Headless", "AiLevel", 2, "Livello IA headless (0=Easy, 1=Medium, 2=Hard, -1=dal modello)");

        var harmony = new Harmony("rootagent.oracle");
        bool headless = Headless.Value || Environment.GetEnvironmentVariable("ROOT_HEADLESS") == "1";
        if (headless)
        {
            string? logEnv = Environment.GetEnvironmentVariable("ROOT_HEADLESS_LOG");
            bool log = logEnv != null ? logEnv != "0" : LogMessages.Value;
            HeadlessRunner.Install(harmony, log);
            AddComponent<HeadlessRunner>();
            Log.LogInfo($"RootOracle caricato in modalità Headless (LogMessages={log})");
            return;
        }

        AddComponent<SpeedController>();
        if (LogMessages.Value)
        {
            MessageLogger.Open(Paths.BepInExRootPath);
            harmony.PatchAll(typeof(MessageLogger));
            harmony.PatchAll(typeof(MatchInitDump));
            harmony.PatchAll(typeof(DecisionLogger));
        }
        if (Autoplay.Value)
        {
            harmony.PatchAll(typeof(AutoplayPatch));
            harmony.PatchAll(typeof(DecreeMovePatch));
        }
        if (SkipIntro.Value) harmony.PatchAll(typeof(SkipIntroPatch));
        if (AutoStart.Value)
        {
            AddComponent<AutoStarter>();
            harmony.PatchAll(typeof(LandingFlowPatch));
            harmony.PatchAll(typeof(GameResultsPatch));
            harmony.PatchAll(typeof(FlowTrace));
        }
        Log.LogInfo($"RootOracle caricato: TimeScale={TimeScale.Value}, LogMessages={LogMessages.Value}, Autoplay={Autoplay.Value}, AutoStart={AutoStart.Value}");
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
