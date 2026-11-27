using Canis.attributes;
using Canis.matchThread;
using dwd.core.match.messages.outgoing;
using HarmonyLib;
using Networking.selection.messages;
using tuber.canis;

namespace RootOracle;

// Law 7.5.2: ogni carta del Decreto va risolta; se non si può, Tumulto. Il gioco invece lascia
// all'Eyrie, sul numero di guerrieri di una carta Muovi (dopo la scelta della radura di partenza),
// un bottone "Cancel" (attributo GeneralPhaseButton) e accetta anche 0 guerrieri: in entrambi i
// casi la risposta è GameCustomChoice 0 e la carta risulta risolta senza muovere, quindi il replay
// nel motore va troncato (tools/oracle_to_replay.py). L'IA lo fa a volte anche senza il bottone.
// Qui togliamo il bottone dalla richiesta prima che l'IA decida e correggiamo una risposta 0 in 1
// guerriero: mossa legale sia per il gioco sia per la Law. Cambia solo la scelta dell'IA, non le
// regole del gioco. Priorità First: il DecisionLogger registra richiesta e risposta già corrette.
[HarmonyPatch]
internal static class DecreeMovePatch
{
    private const int Faction = 500011;            // TuberAttributes.Faction
    private const int GeneralPhaseButton = 500088; // TuberAttributes.GeneralPhaseButton

    // counter dell'ultima richiesta MoveNumber dell'Eyrie (-1 = nessuna)
    private static volatile int _pending = -1;

    [HarmonyPatch(typeof(TuberMatch), nameof(TuberMatch.GetPreAIDecisionAction))]
    [HarmonyPrefix, HarmonyPriority(Priority.First)]
    private static void Request(SelectionMessage selection)
    {
        IntChoiceRequired? req = selection?.TryCast<IntChoiceRequired>();
        if (req == null || req.Kind != "MoveNumber") return;
        // l'Eyrie muove solo con il Decreto (Law 7.5.2)
        if (req.Attributes.GetAttribute(Faction)?.Value?.ToString() != "EyrieDynasties") return;
        _pending = req.Counter;
        if (!req.Attributes.HasAttribute(GeneralPhaseButton)) return;
        var attrs = new MutableAttributes(req.Attributes.Cast<Il2CppSystem.Collections.Generic.IEnumerable<IAttribute>>(), 8);
        attrs.RemoveAttribute(GeneralPhaseButton);
        req.Attributes = attrs.AsReadOnly;
        req.forced = true;
    }

    [HarmonyPatch(typeof(MatchThreadV2), nameof(MatchThreadV2.ConsumeCounter))]
    [HarmonyPrefix, HarmonyPriority(Priority.First)]
    private static void Response(int counter, Il2CppSystem.Object message)
    {
        if (counter != _pending) return;
        _pending = -1;
        GameCustomChoice? choice = message?.TryCast<GameCustomChoice>();
        if (choice == null) return;
        // il Nullable<int> letto via interop dà sempre 0: si legge dal JSON, come il DecisionLogger
        string json = Canis.json.JSON.ToJSON(choice, false);
        if (!json.Contains("\"selection\":0,") && !json.Contains("\"selection\":0}")) return;
        choice.Selection = new Il2CppSystem.Nullable<int>(1);
        Plugin.Logger.LogInfo($"DecreeMovePatch: 0 guerrieri -> 1 nella risposta {counter}");
    }
}
