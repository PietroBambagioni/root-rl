using BepInEx;
using BepInEx.Unity.IL2CPP;

namespace RootOracle;

// T2.1: plugin minimo. Verifica che BepInEx carichi il nostro codice dentro il gioco.
// Le funzioni dell'oracolo (velocità, log delle partite) arrivano nei task T2.2–T2.4.
[BepInPlugin("rootagent.oracle", "RootOracle", "0.1.0")]
public class Plugin : BasePlugin
{
    public override void Load()
    {
        Log.LogInfo("RootOracle hello: plugin caricato");
    }
}
