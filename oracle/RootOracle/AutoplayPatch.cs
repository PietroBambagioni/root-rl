using Canis;
using HarmonyLib;
using tuber.canis;

namespace RootOracle;

// T2.4b: partite solo IA.
// Il client (TuberCanisMatch.Configure) ha bisogno di un umano locale (T2.4a), il motore delle
// regole invece decide chi è IA da isHuman in TuberMatch.Configure(MatchInitData).
// Il motore viene configurato dopo il client: qui, all'ingresso di TuberMatch.Configure,
// marchiamo tutti i seggi come IA, così nessuna scelta viene più chiesta all'umano.
// NB: niente mid.Clone(): via interop chiama la versione base e restituisce un MatchInitData
// "nudo", che fa fallire il cast a TuberMatchInitData nel motore.
[HarmonyPatch(typeof(TuberMatch), nameof(TuberMatch.Configure))]
internal static class AutoplayPatch
{
    private static void Prefix(MatchInitData mid)
    {
        if (!Plugin.Autoplay.Value || mid == null) return;

        int converted = 0;
        TuberMatchInitData? tuber = mid.TryCast<TuberMatchInitData>();
        if (tuber?.TuberPlayers != null)
            for (int i = 0; i < tuber.TuberPlayers.Count; i++) converted += MakeAI(tuber.TuberPlayers[i], "TuberPlayers", i);
        if (mid.players != null)
            for (int i = 0; i < mid.players.Count; i++) converted += MakeAI(mid.players[i], "players", i);
        Plugin.Logger.LogInfo($"Autoplay: {converted} seggi umani passati a IA (TuberMatchInitData: {tuber != null})");
    }

    private static int MakeAI(PlayerMatchInitData p, string list, int i)
    {
        if (p == null) return 0;
        Plugin.Logger.LogInfo($"  {list}[{i}] {p.name} isHuman={p.isHuman} aiLevel={p.aiLevel}");
        if (!p.isHuman) return 0;
        p.isHuman = false;
        if (p.aiLevel <= 0) p.aiLevel = Plugin.AutoplayAiLevel.Value;
        return 1;
    }
}
