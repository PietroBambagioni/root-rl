using System.Collections.Generic;
using System.Text.Json;
using Canis.attributes;
using Canis.matchThread;
using dwd.core.match.messages.outgoing;
using HarmonyLib;
using Il2CppInterop.Runtime;
using Networking.selection.messages;
using Networking.selection.messages.outgoing;
using tuber.canis;

namespace RootOracle;

// Law 7.5.2: ogni carta del Decreto va risolta; se non si può, Tumulto. Il gioco invece lascia
// all'Eyrie, sul numero di guerrieri di una carta Muovi (dopo la scelta della radura di partenza),
// un bottone "Cancel" (attributo GeneralPhaseButton) e accetta anche 0 guerrieri: in entrambi i
// casi la risposta è GameCustomChoice 0 e la carta risulta risolta senza muovere, quindi il replay
// nel motore va troncato (tools/oracle/oracle_to_replay.py). L'IA lo fa a volte anche senza il bottone.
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

// Law 9.6.4: a fine Sera il Vagabondo deve scartare fino al limite della bisaccia (`minimumToSelect`).
// L'UI umana impone la selezione completa, ma l'IA del gioco a volte invia 1 solo oggetto e il
// server non la rifiuta. Qui completiamo la risposta dell'IA fino a `minimumToSelect` scegliendo
// fra i `validTargets` legali (stesso principio di DecreeMovePatch: corregge solo l'IA illegale).
[HarmonyPatch]
internal static class VagabondDiscardPatch
{
    private const string DiscardPrompt = "tuber.canis.actions.VagabondActions.DiscardItems";
    private static volatile int _pendingCounter = -1;
    private static int _minSelect;
    private static List<string> _validTargets = new();

    [HarmonyPatch(typeof(TuberMatch), nameof(TuberMatch.GetPreAIDecisionAction))]
    [HarmonyPrefix, HarmonyPriority(Priority.First)]
    private static void Request(SelectionMessage selection)
    {
        if (selection == null || selection.Prompt?.ID != DiscardPrompt) return;
        string json = Canis.json.JSON.ToJSON(selection, false);
        using var doc = JsonDocument.Parse(json);
        if (!doc.RootElement.TryGetProperty("value", out var val)) return;
        if (!val.TryGetProperty("targetMap", out var tm)) return;
        foreach (var entry in tm.EnumerateObject())
        {
            foreach (var ti in entry.Value.EnumerateArray())
            {
                int minSel = ti.TryGetProperty("minimumToSelect", out var mp) ? mp.GetInt32() : 0;
                if (minSel <= 1) return;
                var targets = new List<string>();
                if (ti.TryGetProperty("validTargets", out var vts))
                {
                    foreach (var t in vts.EnumerateArray())
                    {
                        string? s = t.GetString();
                        if (!string.IsNullOrEmpty(s)) targets.Add(s);
                    }
                }
                _minSelect = minSel;
                _validTargets = targets;
                _pendingCounter = selection.Counter;
                return;
            }
        }
    }

    [HarmonyPatch(typeof(MatchThreadV2), nameof(MatchThreadV2.ConsumeCounter))]
    [HarmonyPrefix, HarmonyPriority(Priority.First)]
    private static void Response(int counter, ref Il2CppSystem.Object message)
    {
        if (counter != _pendingCounter) return;
        _pendingCounter = -1;
        SelectionWithTargets? swt = message?.TryCast<SelectionWithTargets>();
        if (swt == null || _minSelect <= 1) return;
        string json = Canis.json.JSON.ToJSON(swt, false);
        using var doc = JsonDocument.Parse(json);
        if (!doc.RootElement.TryGetProperty("value", out var val)) return;
        if (!val.TryGetProperty("selection", out var sel)) return;
        string gameId = val.GetProperty("gameID").GetString() ?? "";
        string entityId = sel.GetProperty("entityID").GetString() ?? "";
        var chosen = new List<string>();
        foreach (var tr in sel.GetProperty("targetResponses").EnumerateArray())
        {
            if (tr.TryGetProperty("entityList", out var el))
            {
                foreach (var x in el.EnumerateArray())
                {
                    string? s = x.GetString();
                    if (!string.IsNullOrEmpty(s)) chosen.Add(s);
                }
            }
            break;
        }
        if (chosen.Count >= _minSelect) return;
        int orig = chosen.Count;
        var seen = new HashSet<string>(chosen);
        foreach (string cand in _validTargets)
        {
            if (chosen.Count >= _minSelect) break;
            if (seen.Add(cand)) chosen.Add(cand);
        }
        string patched = JsonSerializer.Serialize(new
        {
            gameID = gameId,
            selection = new
            {
                entityID = entityId,
                targetResponses = new[] { new { entityList = chosen, name = "EntityListTargetResponse" } },
            },
            counter,
        });
        var rebuilt = Canis.json.JSON.Deserialize(patched, Il2CppType.Of<SelectionWithTargets>());
        if (rebuilt != null)
        {
            message = rebuilt;
            Plugin.Logger.LogInfo($"VagabondDiscardPatch: completati {orig} -> {chosen.Count} oggetti scartati (counter {counter})");
        }
    }
}
