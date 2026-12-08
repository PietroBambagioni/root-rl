"""Ponte live fra il motore Rust / policy PPO e il gioco digitale (T4.7, T4.4(2)).

Riceve il flusso di messaggi osservatore (`to == ""`) da `RootOracle` (via socket TCP),
mantiene sincronizzato lo specchio incrementale `root_rs.OracleMirror` con le stesse proiezioni
di `tools/oracle/oracle_to_replay.py` e traduce le azioni scelte dalla policy (sulla sola osservazione
legale `observe(seat)`, senza sbirciare mani altrui né mazzo, Law 1.2.1) nei messaggi di risposta
del gioco (`SelectionWithTargets` e `GameCustomChoice`).
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import root_rs

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
if str(ROOT / "tools" / "oracle") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "oracle"))

from oracle_replay import _state_value, apply_in_place, flatten  # noqa: E402
from oracle_to_replay import (  # noqa: E402
    FACTIONS as ORACLE_FACTIONS,
    battle_roll,
    project,
    quest_setup,
    ruin_items,
    seats,
    suits as oracle_suits,
    update_stale_crafters,
)

PolicyFn = Callable[[Any], int]

# Prompt intermedi dove il gioco digitale ha già applicato metà passo (es. danni Vagabondo
# Law 4.3.3 o oggetti esausti prima della scelta Draw2/GainVP nella Quest): saltiamo la sync
# live e riusiamo il piano già calcolato allo stato immediatamente precedente.
# Sui prompt di Tumulto dell'Eyrie (Law 7.7) succede il contrario: il gioco lo annuncia e si ferma
# prima di applicarlo, il motore lo applica subito e si ferma alla scelta del nuovo leader. Lì non
# c'è uno stato del motore da agganciare: la sync fallisce o aggancia uno stato con la stessa
# proiezione ma una carta del Decreto ancora da risolvere, e lo specchio non si riaggancia più.
SKIP_SYNC_PROMPTS: frozenset[str] = frozenset(
    {
        "tuber.canis.actions.VagabondActions.VagabondDamageActionSelections",
        "tuber.canis.actions.VagabondActions.ChooseQuestOption",
        "recruit.trumoil.notEnoughWarriors",
        "build.turmoil.noBuildableSpots",
        "build.turmoil.noRoosts",
        "build.turmoil.noControl",
        "tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightActionTurmoil_Recruit",
        "tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightActionTurmoil_Move",
        "tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightActionTurmoil_Battle",
    }
)
# Massimo di micro-azioni pianificate in avanti sul clone Rust prima del prossimo nodo di caso.
MAX_PLAN_STEPS: int = 16
# Finestra di micro-azioni esaminate in `plan` per abbinare chiavi/bottoni/numeri del prompt.
# 6: nel Decreto dell'Eyrie il piano parte ancora da `ResolveDecree` + seme, passi del motore che
# nel gioco non sono richieste, e la quantità da muovere è la quinta voce
PLAN_LOOKAHEAD: int = 6
# Sync fallite al massimo fra due nostre risposte. La mod manda i checkpoint senza aspettare e
# aspetta la risposta a una richiesta al massimo 30 s (`DecisionTimeoutMs`, poi chiude la partita);
# una sync fallita costa fino a ~2,4 s. Oltre il limite i checkpoint non si sincronizzano fino alla
# prossima decisione, che sincronizza sempre
MAX_FAILED_SYNCS_PER_REPLY: int = 4

# Mappa nome abilità del gioco digitale -> azione/bottone del motore Rust
ABILITY_TO_RUST: dict[str, tuple[str, ...]] = {
    "BattleAbility": ("button:Battle",),
    "VagabondBattleAbility": ("button:Battle",),
    "BuildAbility": ("button:Build",),
    "MarchAbility": ("button:March",),
    "WoodlandAllianceMoveAbility": ("button:Move",),
    "VagabondMoveAbility": ("button:Move",),
    "OverworkAbility": ("button:Overwork",),
    "RecruitAbility": ("button:Recruit",),
    "WoodlandAllianceRecruitAbility": ("button:Recruit",),
    "SpendBirdForAction": ("button:SpendBird",),
    "SpendBirdForActionAbility": ("button:SpendBird",),
    "CraftAbility": ("button:Craft",),
    "CardCraftAbility": ("button:Craft",),
    "ActivateDominanceAbility": ("button:ActivateDominance",),
    "ClaimDominanceAbility": ("button:TakeDominance",),
    "CodeBreakersAbility": ("button:Codebreakers",),
    "TaxCollectorAbility": ("button:TaxCollector",),
    "RoyalClaimAbility": ("button:RoyalClaim",),
    "StandAndDeliverAbility": ("button:StandAndDeliver",),
    "MobilizeAbility": ("button:Mobilize",),
    "TrainAbility": ("button:Train",),
    "OrganizeAbility": ("button:Organize",),
    "VagabondAidAbility": ("button:Aid",),
    "VagabondExploreAbility": ("button:Explore",),
    "VagabondQuestAbility": ("button:Quest",),
    "VagabondRepairAbility": ("button:Repair",),
    "VagabondStrikeAbility": ("button:Strike",),
    "StealAbility": ("button:Special",),
    "InstigateAbility": ("button:Special",),
    "ScorchedEarthAbility": ("button:Special",),
    "TinkerAbility": ("button:Special",),
    "HideoutAbility": ("button:Special",),
    "GlideAbility": ("button:Special",),
    # Carte persistenti attivate come interrupt o a inizio fase
    "ArmorersAbility": ("card:bird_armorers",),
    "BrutalTacticsAbility": ("card:bird_brutaltactics",),
    "SappersAbility": ("card:bird_sappers",),
    "CobblerAbility": ("clearing:",),
    "CommandWarrenAbility": ("clearing:",),
    "BetterBurrowBankAbility": ("player:",),
    # Law M.4.3: su Montagna `TrailblazingAbility` usa direttamente l'entità `ClosedPath` come chiave
    "ClosedPath": ("button:OpenPath",),
}

DECREE_AREA_TO_COLUMN: dict[str, str] = {
    "RecruitDecree": "column:Recruit",
    "MoveDecree": "column:Move",
    "BattleDecree": "column:Battle",
    "BuildDecree": "column:Build",
}

PASS_ACTIONS = {
    "pass",
    "button:EndDaylight",
    "button:EndBirdsong",
    "button:EndOperations",
    "button:ResolveDecree",
}
# Chiusure di fase: se il piano ci arriva prima di ogni abilità offerta, passare è la mossa della
# rete anche dopo voci che il gioco risolve da solo (es. la radura del legno della Costruzione)
END_PHASE_ACTIONS = frozenset({"button:EndBirdsong", "button:EndDaylight", "button:EndOperations"})
# Richieste del gioco prima del menu delle azioni (Dominio, carte da attivare), che nel motore
# stanno nello stesso menu: passarle porta al menu, non chiude la fase
ACTIVATION_PROMPTS = frozenset(
    {"tuber.canis.actions.BirdsongActivations", "tuber.canis.actions.DaylightActivations"}
)

# Sotto-prompt di un'azione già avviata dove `forced=False` nel gioco digitale significa solo
# "tasto Indietro/Cancel dell'UI" e NON "passa il turno": annullare riporterebbe al menu in loop.
NEVER_CANCEL_PROMPTS = {
    "tuber.canis.actions.MovePieces.SelectDestination",
    "tuber.canis.actions.MovePieces.SelectSource",
    "tuber.canis.actions.MovePiece.NumberToMove",
    "tuber.canis.actions.VagabondActions.AidActions.ChooseCardForAiding",
    "tuber.canis.actions.CostActions.ExhaustSelectedItem",
    "tuber.canis.abilities.MarquiseDeCatAbilities.ChooseBuilding",
    "tuber.canis.abilities.MarquiseDeCatAbilities.OverworkAbility",
    "tuber.canis.abilities.WoodlandAllianceAbilities.MobilizeAbility",
    "tuber.canis.abilities.VagabondAbilities.InstigateAbility.SelectDefender",
    "tuber.canis.actions.MarquiseDeCatActions.MarquiseDeCatBirdsongAction.ChooseWhereToPutWoodWithCount",
    "tuber.canis.abilities.MarquiseDeCatAbilities.RecruitAbilityWithCount",
    "tuber.canis.actions.tuber.canis.actions.WoodlandAllianceActions.Outrage",
    "tuber.canis.actions.VagabondActions.AidActions.ChooseItemToTake",
    "vagabond.improvise.item.quest",
    "vagabond.improvise.item",
    # Prompt obbligatori secondo la Law in cui Canis imposta `forced=False` top-level per l'UI:
    # rimozione colpi in battaglia (Law 4.3.4), scarto mano a fine Sera (Law 2.2) e setup iniziale.
    "tuber.canis.entities.PlayableClasses.ChoosePiecesToRemove",
    "tuber.canis.actions.DrawThenDiscard",
    "tuber.canis.actions.MarquiseDeCatActions.MarquiseDeCatSetup.ChooseStarting",
    "tuber.canis.actions.MarquiseDeCatActions.MarquisePlaceStartingBuildings.Sawmill",
    "tuber.canis.actions.MarquiseDeCatActions.MarquisePlaceStartingBuildings.Workshop",
    # Nuovo posatoio dell'Eyrie senza posatoi sulla mappa (Law 7.4.3)
    "tuber.canis.actions.EyrieDynastiesActions.RestoreEyrieChoice",
    "tuber.canis.actions.MarquiseDeCatActions.MarquisePlaceStartingBuildings.Recruiter",
    "tuber.canis.actions.VagabondActions.VagabondSetup.ChooseStartingLocation",
    # Dominio scelto dopo la carta già spesa: un'unica azione (Law 3.3.4)
    "tuber.canis.abilities.ClaimDominanceAbility.PickDominanceCard",
}

NEVER_CANCEL_KINDS = {
    "ChooseClearingToMoveTo",
    "MoveNumber",
    "AidExhaustChoice",
    "AidTradeChoice",
    "OutrageSelection",
    "MarquiseBuildingSelection",
    "VagabondImprovisedChoice",
    "AssignBattleDamange",
    "MarquiseKeepPlacement",
}

# Bottoni di uscita fase senza effetto visibile sulla proiezione (usati per allineare il clone
# del motore Rust alla fase corrente del gioco digitale prima di interrogare la policy).
PHASE_ADVANCE_BUTTONS = (
    "pass",
    "button:EndBirdsong",
    "button:EndDaylight",
    "button:ResolveDecree",
)

# Per i prompt di fase principali, quali bottoni del motore Rust indicano che siamo entrati
# proprio in quella fase (altrimenti lo specchio è ancora fermo alla fase precedente).
PROMPT_PHASE_MARKERS: dict[str, set[str]] = {
    "WoodlandAllianceEveningAction": {"button:EndOperations", "button:Organize", "button:Move", "button:Recruit"},
    "WoodlandAllianceDaylightAction": {"button:EndDaylight", "button:Mobilize", "button:Train"},
    "DaylightChoice": {"button:EndDaylight", "button:Explore", "button:Aid", "button:Quest", "button:Repair", "button:Strike"},
    "MarquiseDeCatChoicePhase": {"button:EndDaylight", "button:March", "button:Build", "button:Overwork", "button:Recruit"},
}

QUEST_IDS: list[str] = [
    str(q.get("id") or q.get("name"))
    for q in json.loads((DATA / "cards/quests.json").read_text())
]

CARD_SUITS: dict[str, str] = {
    str(c["id"]): str(c["suit"]).lower()
    for c in json.loads((DATA / "cards/base.json").read_text())
}
CARD_SUITS["vizier"] = "bird"

# Ordine degli oggetti nel Refresh del motore (`vagabond::slot_index`: tipo come `cards.rs::Item`,
# poi stato come `ItemState::index`, che è anche l'ordine delle azioni `item:`). Law 9.4.1: il
# motore fa scegliere il primo oggetto e scopre da solo i successivi in questo ordine
REFRESH_ITEM_ORDER: tuple[str, ...] = ("boot", "sack", "crossbow", "hammer", "sword", "teapot", "goldstack", "torch")
REFRESH_STATE_ORDER: tuple[str, ...] = ("ready", "exhausted", "damaged", "damaged_exhausted")

# Priorità di ripiego sicuro per danneggiare oggetti del Vagabondo (Law 9.2.7 / 4.3.6): usata solo
# se lo specchio non riesce a raggiungere `Step::VagabondDamage`, così non si spaccano mai
# `Torch` e `Sword` per primi (mantiene `matched=False` per onestà della metrica di fedeltà).
VAGABOND_DAMAGE_FALLBACK_ORDER: dict[str, int] = {
    "sack": 0,
    "boot": 1,
    "goldstack": 2,
    "teapot": 3,
    "crossbow": 4,
    "hammer": 5,
    "sword": 6,
    "torch": 7,
}


def _seat_order(state: dict[str, Any], root: str) -> list[str]:
    return [c for c in state[root].children if state[c].attrs.get(500011) in ORACLE_FACTIONS]


def _faction_to_seat(state: dict[str, Any], root: str) -> dict[str, int]:
    return {state[p].attrs[500011]: i for i, p in enumerate(_seat_order(state, root))}


def _entity_node(state: dict[str, Any], eid: str) -> tuple[str | None, int | None]:
    """Restituisce `("clearing", idx)` o `("forest", idx - 12)` per un nodo o un pezzo su di esso."""
    cur: str | None = eid
    for _ in range(4):
        if cur is None or cur not in state:
            return None, None
        a = state[cur].attrs
        kind = a.get(500000)
        if kind == "Clearing" and 500002 in a:
            return "clearing", int(a[500002])
        if kind == "Forest" and 500002 in a:
            return "forest", int(a[500002]) - 12
        cur = state[cur].parent
    return None, None


def _entity_item_tag(state: dict[str, Any], eid: str) -> tuple[str, str] | None:
    """Restituisce `(tipo_lower, stato)` es. `("teapot", "exhausted")` per un `TuberItem`."""
    if eid not in state:
        return None
    a = state[eid].attrs
    raw_item = a.get(500005)
    if not raw_item:
        return None
    flags = a.get(500013) or []
    damaged = "Damaged" in flags
    exhausted = "Exhausted" in flags
    if damaged and exhausted:
        st = "damaged_exhausted"
    elif damaged:
        st = "damaged"
    elif exhausted:
        st = "exhausted"
    else:
        st = "ready"
    return str(raw_item).lower(), st


def _entity_piece_tag(state: dict[str, Any], eid: str) -> str | None:
    """Restituisce il nome pezzo del motore Rust (`Sawmill`, `Base(Fox)`, `Sympathy`, `Wood`, ...)."""
    if eid not in state:
        return None
    a = state[eid].attrs
    kind = a.get(500009)
    if kind == "Building":
        b = a.get(500008)
        if b == "Base":
            return f"Base({a.get(500001)})"
        return str(b) if b else None
    if kind == "Token":
        t = a.get(500010)
        return str(t) if t else None
    return None


def _entity_card_kind(state: dict[str, Any], eid: str) -> str | None:
    if eid not in state:
        return None
    a = state[eid].attrs
    if a.get(10140, {}).get("id") == "root.eyrie.loyalvizier":
        return "vizier"
    v = a.get(10020)
    return str(v) if v is not None else None


def _entity_matches_action(
    state: dict[str, Any],
    eid: str,
    action: str,
    fac_to_seat: dict[str, int],
    seat: int,
    *,
    strict_item_state: bool = True,
) -> bool:
    """True se l'entità `eid` del gioco corrisponde all'azione del motore Rust `action`."""
    if eid not in state:
        return False
    ent = state[eid]
    a = ent.attrs

    if action.startswith("clearing:"):
        want = int(action.split(":", 1)[1])
        kind, idx = _entity_node(state, eid)
        return kind == "clearing" and idx == want

    if action.startswith("forest:"):
        want = int(action.split(":", 1)[1])
        kind, idx = _entity_node(state, eid)
        return kind == "forest" and idx == want

    if action.startswith("card:"):
        return _entity_card_kind(state, eid) == action.split(":", 1)[1]

    if action.startswith("suit:"):
        # Law 7.5.2: match per seme SOLO su entità carta (es. Decreto Eyrie, incluso Visir -> bird),
        # mai sulle radure
        card_kind = _entity_card_kind(state, eid)
        if card_kind is None:
            return False
        want_suit = action.split(":", 1)[1].lower()
        card_suit = CARD_SUITS.get(card_kind)
        if card_suit is not None:
            return card_suit == want_suit
        raw_suit = str(a.get(500001, "")).lower()
        if raw_suit == "bunny":
            raw_suit = "rabbit"
        return raw_suit == want_suit

    if action.startswith("quest:"):
        idx = int(action.split(":", 1)[1])
        return 0 <= idx < len(QUEST_IDS) and _entity_card_kind(state, eid) == QUEST_IDS[idx]

    if action.startswith("player:"):
        # `encoding.rs`: `Action::Player(p)` è codificato in modo RELATIVO a chi decide (`seat`)
        rel = int(action.split(":", 1)[1])
        n_players = max(1, len(fac_to_seat))
        want = (seat + rel) % n_players
        fac = a.get(500011)
        return fac in fac_to_seat and fac_to_seat[fac] == want

    if action.startswith("column:"):
        return DECREE_AREA_TO_COLUMN.get(ent.name) == action

    if action.startswith("piece:"):
        want = action.split(":", 1)[1]
        return _entity_piece_tag(state, eid) == want

    if action.startswith("item:"):
        parts = action.split(":")
        want_type = parts[1].lower()
        want_state = parts[2] if len(parts) > 2 else ""
        tag = _entity_item_tag(state, eid)
        if tag is None or tag[0] != want_type:
            return False
        return (not strict_item_state) or (not want_state) or (tag[1] == want_state)

    return False


def align_game_to_prompt(game: Any, seat: int, req: dict[str, Any]) -> Any:
    """Se il gioco digitale è già avanzato nella fase successiva (es. Birdsong -> Daylight o
    Daylight -> Evening) senza cambiare la proiezione visibile, avanza un clone del motore Rust
    attraverso i soli bottoni di uscita fase così la policy osserva lo `Step` esatto."""
    rval = req.get("value", {})
    prompt = str((rval.get("prompt") or {}).get("id") or "")
    short = prompt.split(".")[-1]
    markers = PROMPT_PHASE_MARKERS.get(short)
    if not markers:
        return game

    names = game.action_names

    def _in_phase(g: Any) -> bool:
        if g.winner is not None or g.decider != seat:
            return False
        mask = g.action_mask()
        return any(names[i] in markers for i in mask.nonzero()[0])

    if _in_phase(game):
        return game

    # Prova al massimo 3 passi di sola chiusura fase (senza cambiare stato visibile)
    cur = game.clone()
    for _ in range(3):
        if cur.winner is not None or cur.decider != seat or cur.is_chance:
            break
        mask = cur.action_mask()
        legal = {names[i]: int(i) for i in mask.nonzero()[0]}
        step_idx = next((legal[b] for b in PHASE_ADVANCE_BUTTONS if b in legal), None)
        if step_idx is None:
            break
        cur.step(step_idx)
        if _in_phase(cur):
            return cur
    return game


def decline_other_players(game: Any, seat: int, max_steps: int = 4) -> Any | None:
    """Clone dello specchio in cui decide `seat`, rifiutando (`pass`) le scelte facoltative degli
    altri giocatori su cui è rimasto fermo: rifiutarle non cambia nulla di visibile (es. Ospedali
    da campo, Law 6.2.3), quindi lo specchio non sa che il gioco le ha già chiuse. None se serve
    una scelta che non sia un rifiuto."""
    names = game.action_names
    cur = game
    for _ in range(max_steps):
        if cur.winner is not None or cur.is_chance or cur.decider is None:
            return None
        if cur.decider == seat:
            return cur
        decline = next((int(i) for i in cur.action_mask().nonzero()[0] if names[i] == "pass"), None)
        if decline is None:
            return None
        if cur is game:
            cur = game.clone()
        cur.step(decline)
    return cur if cur.decider == seat else None


def plan_rust_actions(
    game: Any,
    seat: int,
    policy_fn: PolicyFn,
    max_steps: int = MAX_PLAN_STEPS,
) -> list[str]:
    """Esegue in avanti un clone del motore Rust usando solo la policy legale del giocatore `seat`,
    raccogliendo fino a `max_steps` micro-azioni consecutive prima del prossimo nodo di caso o turno
    altrui."""
    g = game.clone()
    names = g.action_names
    plan: list[str] = []
    for _ in range(max_steps):
        if g.winner is not None or g.decider != seat:
            break
        idx = int(policy_fn(g))
        plan.append(names[idx])
        g.step(idx)
        # Ci fermiamo a un nodo di caso (es. dadi/pescata) o cambio giocatore: non inventiamo il caso
        if g.is_chance:
            break
    return plan


def _pick_targets(
    valid_targets: list[str],
    state: dict[str, Any],
    plan: list[str],
    fac_to_seat: dict[str, int],
    seat: int,
    need: int,
    min_sel: int,
    forced_ti: bool,
    item_fallback_mode: str = "",
) -> tuple[list[str], bool]:
    """Sceglie `need` (o `min_sel..need`) bersagli da `valid_targets` seguendo `plan`.
    Restituisce `(chosen, matched_policy)` dove `matched_policy` è False se almeno uno slot
    è stato riempito da un fallback euristico anziché dal piano della policy."""
    if not valid_targets:
        return [], True
    target_count = max(1, need) if need > 0 else len(valid_targets)
    target_count = min(target_count, len(valid_targets))
    # Se tutte le opzioni devono essere selezionate (es. RecruitAbility con tutti i reclutatori)
    if min_sel >= len(valid_targets) or (forced_ti and min_sel == target_count == len(valid_targets)):
        return list(valid_targets), True

    # Caso speciale Battaglia / Colpo: abbiamo sia `clearing:C` sia `player:P` in `plan`
    # e i validTargets sono pezzi nemici su una radura -> preferisci match congiunto (radura + fazione)
    clearing_want = next((a for a in plan if a.startswith("clearing:")), None)
    player_want = next((a for a in plan if a.startswith("player:")), None)
    chosen: list[str] = []
    used: set[str] = set()

    if clearing_want and player_want and target_count == 1:
        for vt in valid_targets:
            if (
                _entity_matches_action(state, vt, clearing_want, fac_to_seat, seat)
                and _entity_matches_action(state, vt, player_want, fac_to_seat, seat)
            ):
                return [vt], True

    explicit_pass = False
    # Match in ordine di `plan` (prima match esatto sullo stato degli oggetti, poi rilassato)
    for strict in (True, False):
        for act in plan:
            if len(chosen) >= target_count:
                break
            if act in PASS_ACTIONS:
                # Se il piano passa prima di riempire un bersaglio opzionale (min_sel <= 0), fermati
                if min_sel <= 0 and not forced_ti:
                    explicit_pass = True
                    return chosen, True
                continue
            for vt in valid_targets:
                if vt in used:
                    continue
                if _entity_matches_action(state, vt, act, fac_to_seat, seat, strict_item_state=strict):
                    chosen.append(vt)
                    used.add(vt)
                    break

    # Riempi eventuali slot obbligatori rimasti per evitare risposte corte illegali (Law 9.6.4)
    min_required = target_count if forced_ti else max(0, min_sel)
    if min_required == 0 and len(chosen) == 0 and need > 0 and min_sel != 0:
        # `minimumToSelect == -1` significa "esattamente numberToSelect se non passi"
        min_required = target_count
    if item_fallback_mode == "refresh" and chosen and len(chosen) < min_required:
        # Law 9.4.1: dopo l'ultima scelta il motore scopre da solo gli oggetti seguenti nel suo ordine
        last = _refresh_slot(state, chosen[-1])
        following = sorted(
            (vt for vt in valid_targets if vt not in used and _refresh_slot(state, vt) >= last),
            key=lambda vt: _refresh_slot(state, vt),
        )
        for vt in following[: min_required - len(chosen)]:
            chosen.append(vt)
            used.add(vt)
    matched_from_plan = len(chosen)
    filled_by_fallback = 0
    fallback_candidates = valid_targets
    if len(chosen) < min_required and item_fallback_mode in ("damage", "refresh"):
        item_tags = [(vt, _entity_item_tag(state, vt)) for vt in valid_targets]
        if item_tags and all(tag is not None for _, tag in item_tags):
            if item_fallback_mode == "damage":
                # Danneggia prima oggetti esausti e a minor impatto (Sack/Boot prima di Sword/Torch)
                fallback_candidates = [
                    vt
                    for vt, _ in sorted(
                        item_tags,
                        key=lambda pair: (
                            0 if pair[1] and pair[1][1] == "exhausted" else 1,
                            VAGABOND_DAMAGE_FALLBACK_ORDER.get(pair[1][0] if pair[1] else "", 99),
                        ),
                    )
                ]
            else:
                # Ripristina prima oggetti ad alto impatto (Torch/Sword/Boot/Hammer prima di Sack)
                fallback_candidates = [
                    vt
                    for vt, _ in sorted(
                        item_tags,
                        key=lambda pair: -VAGABOND_DAMAGE_FALLBACK_ORDER.get(
                            pair[1][0] if pair[1] else "", -1
                        ),
                    )
                ]
    for vt in fallback_candidates:
        if len(chosen) >= min_required:
            break
        if vt not in used:
            chosen.append(vt)
            used.add(vt)
            filled_by_fallback += 1

    # Nessuna scelta reale se c'è un solo bersaglio valido e va selezionato per forza
    trivial_forced = min_required >= len(valid_targets)
    if filled_by_fallback > 0 and not trivial_forced:
        return chosen, False
    if matched_from_plan == 0 and len(chosen) == 0:
        # Restituiamo lista vuota (pass): fedele alla policy solo se `plan` conteneva un pass
        return chosen, explicit_pass
    return chosen, True


def _refresh_slot(state: dict[str, Any], eid: str) -> tuple[int, int]:
    """Posizione di un oggetto del gioco nell'ordine del Refresh del motore (`REFRESH_ITEM_ORDER`)."""
    tag = _entity_item_tag(state, eid)
    if tag is None or tag[0] not in REFRESH_ITEM_ORDER:
        return (len(REFRESH_ITEM_ORDER), 0)
    return REFRESH_ITEM_ORDER.index(tag[0]), REFRESH_STATE_ORDER.index(tag[1])


def _plan_passes_here(plan: list[str], prompt: str) -> bool:
    """Il piano, che non usa nessuna abilità offerta, passa da questa richiesta: chiude la fase prima
    di ogni altra scelta, o (nelle attivazioni) sceglie un'azione del menu che viene dopo."""
    for act in plan[:PLAN_LOOKAHEAD]:
        if act in PASS_ACTIONS:
            return act in END_PHASE_ACTIONS
        if prompt in ACTIVATION_PROMPTS and act.startswith("button:"):
            return True
    return False


def _pass_swtr(game_id: str, counter: int) -> tuple[str, dict[str, Any]]:
    return "SelectionWithTargets", {"gameID": game_id, "counter": counter}


def _make_swtr(game_id: str, counter: int, entity_id: str, target_lists: list[list[str]]) -> tuple[str, dict[str, Any]]:
    responses = [{"entityList": lst, "name": "EntityListTargetResponse"} for lst in target_lists]
    if not responses:
        responses = [{"entityList": [], "name": "EntityListTargetResponse"}]
    return (
        "SelectionWithTargets",
        {
            "gameID": game_id,
            "selection": {"entityID": entity_id, "targetResponses": responses},
            "counter": counter,
        },
    )


def _match_craft_card(state: dict[str, Any], key: str, plan: list[str]) -> int | None:
    """Indice in `plan` della fabbricazione se la carta è quella di `key`: nel gioco ogni carta
    fabbricabile ha la sua `CardCraftAbility`, figlia della carta (Law 4.1). Il piano nomina la carta
    dopo `button:Craft`, o per prima se il motore ha già aperto la scelta della carta."""
    cur = state[key].parent
    card = None
    for _ in range(3):
        if cur is None or cur not in state:
            return None
        card = _entity_card_kind(state, cur)
        if card is not None:
            break
        cur = state[cur].parent
    want = f"card:{card}"
    if plan[:1] == [want]:
        return 0
    if plan[:2] == ["button:Craft", want]:
        return 0
    return None


def _match_closed_path(state: dict[str, Any], key: str, plan: list[str]) -> tuple[int, int] | None:
    """Indice `(pos, card_start)` in `plan` per aprire il sentiero chiuso `key` (Law M.4.3).
    Nel gioco la chiave è l'entità `ClosedPath` (estremi in `attrs[500181]`) e i bersagli sono le
    carte in mano; nel motore la sequenza è `button:OpenPath, clearing:a, clearing:b, card:c`."""
    raw_ends = state[key].attrs.get(500181) or []
    ends = {
        idx
        for eid in raw_ends
        for node_kind, idx in (_entity_node(state, eid),)
        if node_kind == "clearing" and idx is not None
    }
    if len(ends) != 2:
        return None

    def _pair_matches(i: int) -> bool:
        if i + 1 >= len(plan):
            return False
        a, b = plan[i], plan[i + 1]
        if not (a.startswith("clearing:") and b.startswith("clearing:")):
            return False
        return {int(a.split(":", 1)[1]), int(b.split(":", 1)[1])} == ends

    # Specchio già dentro `Step::OpenPathFrom`: `[clearing:a, clearing:b, card:...]`
    if len(plan) >= 3 and _pair_matches(0) and plan[2].startswith("card:"):
        return 0, 2
    for idx, act in enumerate(plan[:PLAN_LOOKAHEAD]):
        if act in PASS_ACTIONS:
            return None
        if act == "button:OpenPath" and _pair_matches(idx + 1):
            return idx, idx + 3
    return None


def _match_ability_key(
    key_name: str,
    plan: list[str],
) -> int | None:
    """Restituisce l'indice in `plan` in cui compare l'azione corrispondente a `key_name`, o None."""
    prefixes = ABILITY_TO_RUST.get(key_name)
    if not prefixes:
        return None
    for idx, act in enumerate(plan[:PLAN_LOOKAHEAD]):
        for pref in prefixes:
            if pref.endswith(":"):
                if act.startswith(pref):
                    return idx
            elif act == pref:
                return idx
        if act in PASS_ACTIONS:
            return None
    return None


def translate_request(
    req: dict[str, Any],
    state: dict[str, Any],
    root: str,
    seat: int,
    plan: list[str],
) -> tuple[str, dict[str, Any]]:
    """Traduce una `SelectionMessage` del gioco digitale usando la sequenza `plan` di azioni
    scelte dalla policy nel motore Rust. Restituisce `(response_type, payload_dict)`."""
    kind, payload, _ = translate_request_with_meta(req, state, root, seat, plan)
    return kind, payload


def translate_request_with_meta(
    req: dict[str, Any],
    state: dict[str, Any],
    root: str,
    seat: int,
    plan: list[str],
    continued: bool = False,
) -> tuple[str, dict[str, Any], bool]:
    """Come `translate_request`, ma restituisce `(response_type, payload_dict, matched_policy)`.
    `matched_policy` è True se la mossa corrisponde al piano della policy (o a una scelta forzata
    banale con una sola opzione), False se si è usato un fallback euristico o un pass da disallineamento.
    `continued`: `plan` è il residuo della decisione precedente, quindi è già avanzato e le
    correzioni per lo specchio rimasto indietro non vanno applicate."""
    rname = req["name"]
    rval = req["value"]
    game_id = rval.get("gameID", "")
    counter = int(rval["counter"])
    kind = str(rval.get("kind") or rval.get("targetType") or "")
    prompt = str((rval.get("prompt") or {}).get("id") or "")
    forced = bool(rval.get("forced", False)) or prompt in NEVER_CANCEL_PROMPTS or kind in NEVER_CANCEL_KINDS
    fac_to_seat = _faction_to_seat(state, root)
    # Su SelectDestination, se `plan` parte ancora da [origin, dest, ...] (lo specchio non è
    # avanzato perché il movimento non è ancora stato applicato), preferiamo la destinazione!
    if not continued and (kind == "ChooseClearingToMoveTo" or prompt == "tuber.canis.actions.MovePieces.SelectDestination"):
        clearings_in_plan = [a for a in plan[: PLAN_LOOKAHEAD + 1] if a.startswith("clearing:")]
        if len(clearings_in_plan) >= 2:
            plan = [clearings_in_plan[1], *plan]
    # Su SympathyAction: se lo specchio era ancora fermo su Revolt (passa Revolt senza cambio
    # visibile), `plan` inizia con `["pass", "clearing:X", ...]`: salta quel `pass` di Revolt.
    if (
        not continued
        and prompt.endswith("SympathyAction")
        and len(plan) >= 2
        and plan[0] == "pass"
        and plan[1].startswith("clearing:")
    ):
        plan = plan[1:]
    first = plan[0] if plan else ""

    # 1. Scelta intera (`MoveNumber`, Law 4.2)
    if rname == "IntChoiceRequired":
        lo = int(rval.get("min", 1))
        hi = int(rval.get("amount", lo))
        chosen_num: int | None = None
        for act in plan[:PLAN_LOOKAHEAD]:
            if act.startswith("number:"):
                n = int(act.split(":", 1)[1])
                chosen_num = max(lo, min(hi, n))
                break
        if chosen_num is not None:
            return "GameCustomChoice", {"gameID": game_id, "selection": chosen_num, "counter": counter}, True
        if not forced and first in PASS_ACTIONS and kind != "MoveNumber":
            return "GameCustomChoice", {"gameID": game_id, "selection": None, "counter": counter}, True
        chosen_num = max(lo, 1) if kind == "MoveNumber" else lo
        return "GameCustomChoice", {"gameID": game_id, "selection": chosen_num, "counter": counter}, (lo == hi)

    # 2. Scelta da lista bottoni (`ArchetypeCustomChoiceRequired` / `CustomChoiceRequired`)
    if rname in ("ArchetypeCustomChoiceRequired", "CustomChoiceRequired"):
        buttons = rval.get("buttons") or []
        idx, matched_btn = _match_custom_button(buttons, kind, plan, forced)
        return "GameCustomChoice", {"gameID": game_id, "selection": idx, "counter": counter}, matched_btn

    # 3. `SelectionWithTargetsRequired`
    raw_tm: dict[str, list[dict[str, Any]]] = rval.get("targetMap") or {}

    def _is_undo_entity(eid: str) -> bool:
        return eid in state and "undo" in state[eid].name.lower()

    def _is_undo_key(k: str, tis: list[dict[str, Any]]) -> bool:
        if _is_undo_entity(k):
            return True
        return any(
            isinstance(ti.get("targetPrompt"), dict)
            and str(ti["targetPrompt"].get("id", "")).lower().startswith("undoability")
            for ti in (tis or [])
        )

    # I giocatori umani ricevono un bottone `UndoAbility` (e prompt di conferma con solo Undo):
    # lo rimuoviamo da chiavi e bersagli così l'agente non annulla mai le proprie mosse.
    # Su SympathySelection/RevoltSelection l'UI umana espone anche le carte Sostenitori (`Playable`)
    # come toggle di pre-selezione che non eseguono l'azione: le rimuoviamo dalle chiavi.
    ignore_playable_keys = kind in ("SympathySelection", "RevoltSelection")
    tm: dict[str, list[dict[str, Any]]] = {}
    for k, tis in raw_tm.items():
        if _is_undo_key(k, tis or []):
            continue
        if ignore_playable_keys and k in state and state[k].name == "Playable":
            continue
        cleaned_tis: list[dict[str, Any]] = []
        for ti in tis or []:
            vts = ti.get("validTargets")
            if isinstance(vts, list):
                ti = {**ti, "validTargets": [vt for vt in vts if not _is_undo_entity(vt)]}
            cleaned_tis.append(ti)
        tm[k] = cleaned_tis

    if not tm:
        return (*_pass_swtr(game_id, counter), True)

    # Se il prompt è un `NoActions` o il piano comincia con un pass esplicito e la scelta non è forzata
    if not forced and (prompt.endswith(".NoActions") or first in PASS_ACTIONS):
        return (*_pass_swtr(game_id, counter), True)

    keys = list(tm.keys())

    # 3a. `EyrieAddToDecree`: chiave = carta in mano, target = colonna del Decreto
    if kind == "EyrieAddToDecree" or prompt.endswith("ChooseDecrees"):
        card_act = next((a for a in plan[:3] if a.startswith("card:")), None)
        col_act = next((a for a in plan[:3] if a.startswith("column:")), None)
        if card_act and col_act:
            for k in keys:
                if _entity_matches_action(state, k, card_act, fac_to_seat, seat):
                    tis = tm[k] or []
                    for ti in tis:
                        for vt in ti.get("validTargets") or []:
                            if _entity_matches_action(state, vt, col_act, fac_to_seat, seat):
                                return (*_make_swtr(game_id, counter, k, [[vt]]), True)
        if not forced:
            # Conferma del Decreto (le carte aggiunte, con la mano come bersaglio): se il piano è
            # già oltre, a un'azione del Giorno, passare è la sua mossa
            return (*_pass_swtr(game_id, counter), plan[:1] != [] and plan[0].startswith("button:"))

    # 3b. Menu di abilità (chiavi con nome in `ABILITY_TO_RUST`)
    ability_keys = [k for k in keys if k in state and state[k].name in ABILITY_TO_RUST]
    if ability_keys:
        best_match: tuple[int, str, int] | None = None
        for k in ability_keys:
            k_name = state[k].name
            if k_name == "CardCraftAbility":
                pos = _match_craft_card(state, k, plan)
                sub_start = (pos + 1) if pos is not None else 0
            elif k_name == "ClosedPath":
                matched_cp = _match_closed_path(state, k, plan)
                pos, sub_start = matched_cp if matched_cp is not None else (None, 0)
            else:
                pos = _match_ability_key(k_name, plan)
                sub_start = (
                    pos
                    if pos is not None and k_name in ("CobblerAbility", "CommandWarrenAbility", "BetterBurrowBankAbility")
                    else ((pos + 1) if pos is not None else 0)
                )
            if pos is not None and (best_match is None or pos < best_match[0]):
                best_match = (pos, k, sub_start)
        if best_match is not None:
            _pos, chosen_key, sub_start = best_match
            tis = tm[chosen_key] or []
            sub_plan = plan[sub_start:]
            tlists: list[list[str]] = []
            all_matched = True
            for ti in tis:
                vts = ti.get("validTargets") or []
                if not vts:
                    tlists.append([])
                    continue
                picked, ok_t = _pick_targets(
                    vts,
                    state,
                    sub_plan,
                    fac_to_seat,
                    seat,
                    int(ti.get("numberToSelect", 1)),
                    int(ti.get("minimumToSelect", 1)),
                    bool(ti.get("forced", False)),
                )
                all_matched = all_matched and ok_t
                tlists.append(picked)
            return (*_make_swtr(game_id, counter, chosen_key, tlists), all_matched)
        if not forced and _plan_passes_here(plan, prompt):
            return (*_pass_swtr(game_id, counter), True)
        # Law M.4.3: a fine colonna del Decreto su Montagna il gioco può offrire solo `ClosedPath`
        # facoltativi prima della colonna successiva; se il piano procede senza aprire sentieri, passa
        if (
            not forced
            and kind == "EyrieResolveDecree"
            and len(ability_keys) == len(keys)
            and all(state[k].name == "ClosedPath" for k in keys)
            and bool(plan)
            and plan[0] != "button:OpenPath"
            and plan[0].startswith(("suit:", "clearing:", "button:"))
        ):
            return (*_pass_swtr(game_id, counter), True)
        if not forced and len(ability_keys) == len(keys):
            return (*_pass_swtr(game_id, counter), False)

    # 3c. Scelta diretta fra chiavi che sono radure, foreste, guerrieri o pezzi nemici
    # (es. SympathySelection, RevoltSelection, VagabondSlip, EyrieResolveDecree)
    non_ability_keys = [k for k in keys if k not in ability_keys]
    if len(non_ability_keys) >= 1 and all(not (tm[k] or []) for k in non_ability_keys):
        clearing_want = next((a for a in plan[:PLAN_LOOKAHEAD] if a.startswith("clearing:") or a.startswith("forest:")), None)
        player_want = next((a for a in plan[:PLAN_LOOKAHEAD] if a.startswith("player:")), None)
        if clearing_want and player_want:
            for k in non_ability_keys:
                if (
                    _entity_matches_action(state, k, clearing_want, fac_to_seat, seat)
                    and _entity_matches_action(state, k, player_want, fac_to_seat, seat)
                ):
                    return (*_make_swtr(game_id, counter, k, [[]]), True)
        for act in plan[:PLAN_LOOKAHEAD]:
            if act in PASS_ACTIONS and not forced:
                return (*_pass_swtr(game_id, counter), True)
            for k in non_ability_keys:
                if _entity_matches_action(state, k, act, fac_to_seat, seat):
                    return (*_make_swtr(game_id, counter, k, [[]]), True)
        if not forced:
            return (*_pass_swtr(game_id, counter), False)
        return (*_make_swtr(game_id, counter, non_ability_keys[0], [[]]), len(non_ability_keys) == 1)

    # 3d. Singola chiave (tipicamente PlayerEntity) con `validTargets` in `targetMap[k]`
    # (es. ChooseClearingToMoveTo, PlayAmbush, FieldHospital, Outrage, RefreshChoice, Discard, ...)
    if len(keys) == 1:
        k = keys[0]
        tis = tm[k] or []
        tlists = []
        all_matched = True
        if kind == "AssignBattleDamange" or prompt.endswith("VagabondDamageActionSelections"):
            item_fb = "damage"
        elif kind == "RefreshChoice" or "Refresh" in prompt:
            item_fb = "refresh"
        else:
            item_fb = ""
        for ti in tis:
            vts = ti.get("validTargets") or []
            if not vts:
                tlists.append([])
                continue
            picked, ok_t = _pick_targets(
                vts,
                state,
                plan,
                fac_to_seat,
                seat,
                int(ti.get("numberToSelect", 1)),
                int(ti.get("minimumToSelect", 1)),
                bool(ti.get("forced", False)) or forced,
                item_fallback_mode=item_fb,
            )
            all_matched = all_matched and ok_t
            if not picked and not forced and int(ti.get("minimumToSelect", 1)) <= 0:
                return (*_pass_swtr(game_id, counter), all_matched)
            tlists.append(picked)
        return (*_make_swtr(game_id, counter, k, tlists), all_matched)

    # 3e. Chiavi multiple con target (es. EyrieResolveDecree misto con abilità opzionali)
    clearing_want = next((a for a in plan[:PLAN_LOOKAHEAD] if a.startswith("clearing:") or a.startswith("forest:")), None)
    player_want = next((a for a in plan[:PLAN_LOOKAHEAD] if a.startswith("player:")), None)
    for k in non_ability_keys:
        if clearing_want and player_want:
            if (
                _entity_matches_action(state, k, clearing_want, fac_to_seat, seat)
                and _entity_matches_action(state, k, player_want, fac_to_seat, seat)
            ):
                tis = tm[k] or []
                tlists = []
                all_matched = True
                for ti in tis:
                    picked, ok_t = _pick_targets(
                        ti.get("validTargets") or [],
                        state,
                        plan,
                        fac_to_seat,
                        seat,
                        int(ti.get("numberToSelect", 1)),
                        int(ti.get("minimumToSelect", 1)),
                        bool(ti.get("forced", False)),
                    )
                    all_matched = all_matched and ok_t
                    tlists.append(picked)
                return (*_make_swtr(game_id, counter, k, tlists), all_matched)
    for act in plan[:PLAN_LOOKAHEAD]:
        for k in non_ability_keys:
            if _entity_matches_action(state, k, act, fac_to_seat, seat):
                tis = tm[k] or []
                tlists = []
                all_matched = True
                for ti in tis:
                    picked, ok_t = _pick_targets(
                        ti.get("validTargets") or [],
                        state,
                        plan,
                        fac_to_seat,
                        seat,
                        int(ti.get("numberToSelect", 1)),
                        int(ti.get("minimumToSelect", 1)),
                        bool(ti.get("forced", False)),
                    )
                    all_matched = all_matched and ok_t
                    tlists.append(picked)
                return (*_make_swtr(game_id, counter, k, tlists), all_matched)

    if not forced:
        return (*_pass_swtr(game_id, counter), False)

    # Fallback legale sicuro (solo su prompt forced se nessun match è scattato)
    k0 = non_ability_keys[0] if non_ability_keys else keys[0]
    tis0 = tm[k0] or []
    tlists0 = []
    for ti in tis0:
        vts = ti.get("validTargets") or []
        need = max(1, int(ti.get("numberToSelect", 1))) if vts else 0
        tlists0.append(vts[:need])
    return (*_make_swtr(game_id, counter, k0, tlists0), False)


def used_plan_prefix(
    req: dict[str, Any],
    state: dict[str, Any],
    root: str,
    seat: int,
    plan: list[str],
    response: dict[str, Any],
    continued: bool = False,
) -> int:
    """Voci di `plan` consumate da `response`: il prefisso più corto che, tradotto, dà la stessa
    risposta presa dal piano (non da un ripiego che per caso coincide)."""
    for j in range(len(plan) + 1):
        _, payload, matched = translate_request_with_meta(req, state, root, seat, plan[:j], continued)
        if matched and payload == response:
            return j
    return len(plan)


def _match_custom_button(
    buttons: list[Any],
    kind: str,
    plan: list[str],
    forced: bool,
) -> tuple[int | None, bool]:
    if not buttons:
        return None, True
    first = plan[0] if plan else ""
    if not forced and first in PASS_ACTIONS and kind not in ("InBattleBoolChoice", "ActivateImproviseChoice"):
        return None, True

    # Bottoni booleani (es. `[{"id": "button.no"}, {"id": "button.yes"}]`)
    if kind in ("InBattleBoolChoice", "ActivateImproviseChoice"):
        if not plan:
            for i, b in enumerate(buttons):
                if isinstance(b, dict) and b.get("id") == "button.no":
                    return i, False
            return 0, False
        want_yes = first not in PASS_ACTIONS
        want_id = "button.yes" if want_yes else "button.no"
        for i, b in enumerate(buttons):
            if isinstance(b, dict) and b.get("id") == want_id:
                return i, True
        return (1 if want_yes and len(buttons) > 1 else 0), True

    def btn_attrs(btn: Any) -> dict[int, Any]:
        if isinstance(btn, list):
            return {int(a["name"]): a["value"] for a in btn if isinstance(a, dict) and "name" in a}
        return {}

    # Filtra i bottoni disabilitati nell'UI (attributo 500041=True, es. edificio Marquise con legno
    # insufficiente, Law 6.5.3): Canis accetterebbe anche l'indice disabilitato generando mosse illegali!
    enabled = [
        (i, btn_attrs(b))
        for i, b in enumerate(buttons)
        if not btn_attrs(b).get(500041, False)
    ]
    if not enabled:
        enabled = [(i, btn_attrs(b)) for i, b in enumerate(buttons)]

    for act in plan[:PLAN_LOOKAHEAD]:
        for i, attrs in enabled:
            # MarquiseBuildingSelection: 500008 = Sawmill/Workshop/Recruiter
            if act.startswith("piece:") and attrs.get(500008) == act.split(":", 1)[1]:
                return i, True
            # EyrieLeaderSelection: 10020 = Builder/Charismatic/Commander/Despot
            if act.startswith("leader:") and attrs.get(10020) == act.split(":", 1)[1]:
                return i, True
            # VagabondIdentitySelection: 10020 = Thief/Tinker/Ranger/...
            if act.startswith("character:") and str(attrs.get(10020, "")).lower() == act.split(":", 1)[1].lower():
                return i, True
            # CompleteQuestOptions: 500060 = ["QuestOption", "Draw2"|"GainVP"]
            tags = attrs.get(500060) or []
            if act == "button:QuestDraw" and "Draw2" in tags:
                return i, True
            if act == "button:QuestScore" and "GainVP" in tags:
                return i, True

    if not forced:
        return None, False
    return enabled[0][0], (len(enabled) == 1)


@dataclass
class OracleSession:
    """Sessione live di una partita contro il gioco digitale: riceve i messaggi osservatore,
    sincronizza `root_rs.OracleMirror` e risponde alle richieste del seggio controllato."""

    policy_fn: PolicyFn
    state: dict[str, Any] | None = None
    game_id: str = ""
    root: str = ""
    map_name: str = ""
    factions: list[str] = field(default_factory=list)
    faction_to_seat: dict[str, int] = field(default_factory=dict)
    mirror: Any = None
    deck_eid: str = ""
    discard_eid: str = ""
    pending_dice: list[list[int]] = field(default_factory=list)
    total_rolls: int = 0
    pending_refills: list[list[str]] = field(default_factory=list)
    # Carte pescate dopo l'ultima sincronizzazione, una lista per mazzo: dal mazzo di allora, poi
    # dal mazzo di ogni rimescolamento in `pending_refills`
    drawn_since_sync: list[list[str]] = field(default_factory=lambda: [[]])
    seen_refill: bool = False
    rolled_in_battle: bool = False
    vagabond_quests_set: bool = False
    vagabond_ruins_set: bool = False
    sync_ok: int = 0
    sync_errors: list[str] = field(default_factory=list)
    failed_syncs_since_reply: int = 0
    decisions: int = 0
    plan_hits: int = 0
    policy_matches: int = 0
    fallbacks: int = 0
    # Esito ufficiale per fazione dal messaggio `GameResults` di fine partita (`didWin` conta anche
    # le vittorie in Coalizione, Law 9.2.8)
    game_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_proj: dict[str, Any] | None = None
    # Pezzi di crafting rientrati in mappa dalla riserva con `Exhausted` stantio (Law 4.1.1)
    stale_crafters: set[str] = field(default_factory=set)
    # Piano della policy non ancora usato: dentro una sequenza di micro-scelte senza cambi
    # visibili (es. origine, destinazione e quantità di un movimento) lo specchio resta fermo e la
    # decisione successiva prosegue da qui; si azzera quando lo specchio si sincronizza
    plan_rest: list[str] | None = None

    @property
    def ready(self) -> bool:
        return self.state is not None and self.mirror is not None

    def feed_message(self, raw_msg: dict[str, Any]) -> None:
        """Applica un messaggio osservatore (`to == ""`) allo stato locale e traccia dadi/pescate."""
        msg = raw_msg["value"]["msg"] if raw_msg.get("name") == "SequenceMessage" else raw_msg
        mname = msg.get("name")
        if mname == "SerializedGameState":
            if self.state is None:
                self.game_id = str(msg.get("value", {}).get("gameID", ""))
                self.state = flatten(_state_value(msg)["entities"])
                self.root = next(e for e, v in self.state.items() if v.parent is None)
                board_eid = next(c for c in self.state[self.root].children if self.state[c].name == "Board")
                self.map_name = str(self.state[board_eid].attrs[500189]).lower()
                p_eids = seats(self.state, self.root)
                self.factions = [ORACLE_FACTIONS[self.state[p].attrs[500011]] for p in p_eids]
                self.faction_to_seat = {self.state[p].attrs[500011]: i for i, p in enumerate(p_eids)}
                self.deck_eid = next(c for c in self.state[self.root].children if self.state[c].name == "Deck")
                self.discard_eid = next(c for c in self.state[self.root].children if self.state[c].name == "Discard")
                suit_list = oracle_suits(self.state, self.root)
                init_deck = project(self.state, self.root)["deck"]
                map_json = (DATA / "maps" / f"{self.map_name}.json").read_text()
                cards_json = (DATA / "cards/base.json").read_text()
                self.mirror = root_rs.OracleMirror(
                    map_json, cards_json, self.factions, suit_list, init_deck
                )
            return

        if self.state is None:
            return
        msg_gid = msg.get("value", {}).get("gameID") if isinstance(msg.get("value"), dict) else None
        if self.game_id and msg_gid and msg_gid != self.game_id:
            return

        if mname == "EffectPlayed":
            roll = battle_roll(msg)
            if roll is not None:
                self.pending_dice.append(list(roll))
                self.total_rolls += 1
        elif mname == "StartSequence" and msg["value"].get("name") == "BattleFight":
            self.rolled_in_battle = True
        elif mname == "StartSequence" and msg["value"].get("name") == "BattleResolved":
            self.rolled_in_battle = False
        elif mname == "EntityMoved":
            val = msg["value"]
            eid = val["entityID"]
            dst = val["destinationID"]
            if eid in self.state and dst in self.state:
                # Carta pescata dal mazzo dopo un rimescolamento
                if self.seen_refill and self.state[eid].parent == self.deck_eid and dst != self.deck_eid:
                    kind = _entity_card_kind(self.state, eid)
                    if kind is not None:
                        self.drawn_since_sync[-1].append(kind)
        elif mname == "GameResults":
            results = msg["value"].get("results") or []
            self.game_results = {str(r.get("faction")): r for r in results if isinstance(r, dict)}

        apply_in_place(self.state, [msg])
        update_stale_crafters(self.state, msg, self.stale_crafters)

        if mname == "StopSequence" and str(msg["value"].get("name", "")).startswith("Refill"):
            refill_cards = project(self.state, self.root)["deck"]
            self.pending_refills.append(refill_cards)
            self.drawn_since_sync.append([])
            self.seen_refill = True

    def _current_projection(self) -> dict[str, Any]:
        assert self.state is not None
        proj = (
            project(self.state, self.root, self.stale_crafters)
            if self.stale_crafters
            else project(self.state, self.root)
        )
        proj["rolls"] = self.total_rolls
        if "Vagabond" in self.factions and self.mirror is not None:
            q = quest_setup(self.state, self.root) if not self.vagabond_quests_set else None
            r = ruin_items(self.state, self.root, self.factions.count("Vagabond")) if not self.vagabond_ruins_set else None
            if q is not None or r is not None:
                self.mirror.set_vagabond_setup(q, r)
                if q is not None:
                    self.vagabond_quests_set = True
                if r is not None:
                    self.vagabond_ruins_set = True
        return proj

    def _synced(self) -> None:
        """Lo stato visibile è cambiato: lo specchio riparte da lì e il piano residuo è vecchio."""
        self.plan_rest = None

    def sync_to_current(self) -> bool:
        """Sincronizza `OracleMirror` allo stato corrente; True se agganciato."""
        if not self.ready or self.rolled_in_battle:
            return False
        # Se il motore ha già chiuso la partita, evita ricerche inutili. Dopo un errore si riprova
        # sempre: lo specchio è passato allo stato più vicino (`OracleMirror.sync`) e può
        # riagganciarsi più avanti
        st = self.mirror.state(None)
        if st is not None and st.winner is not None:
            return False
        if self.failed_syncs_since_reply >= MAX_FAILED_SYNCS_PER_REPLY:
            return False
        proj = self._current_projection()
        if self.last_proj is not None and proj == self.last_proj and not self.pending_dice and not self.pending_refills:
            return True
        dice = self.pending_dice
        refills = self.pending_refills
        drawn = self.drawn_since_sync
        self.pending_dice = []
        self.pending_refills = []
        self.drawn_since_sync = [[]]
        # Il gioco non manda l'ordine di un mazzo rimescolato (`Refill`, Law 2.1): in cima vanno le
        # carte pescate dopo, nell'ordine (`close_refill` del convertitore). Quelle pescate prima
        # vengono dal mazzo precedente e riallineano solo quello
        for i, after in enumerate(drawn[1:]):
            rest = list(refills[i])
            front: list[str] = []
            for c in after:
                if c in rest:
                    rest.remove(c)
                    front.append(c)
            refills[i] = front + rest
        self._synced()
        try:
            self.mirror.sync(json.dumps(proj), dice, refills, drawn[0])
            self.last_proj = proj
            self.sync_ok += 1
            return True
        except ValueError as err:
            # Lo specchio passa allo stato più vicino: le carte pescate dal mazzo di adesso restano
            # da riallineare finché la sincronizzazione non aggancia
            self.drawn_since_sync[0] = drawn[-1] + self.drawn_since_sync[0]
            self.sync_errors.append(str(err))
            self.failed_syncs_since_reply += 1
            return False

    def _vagabond_clearing(self, seat: int) -> int | None:
        """Radura corrente della pedina del Vagabondo di `seat` nello stato live (None se in foresta)."""
        if self.state is None:
            return None
        # Trova il nome fazione del seggio
        fac_name = next((f for f, s in self.faction_to_seat.items() if s == seat), None)
        if fac_name is None:
            return None
        for eid, ent in self.state.items():
            if ent.attrs.get(500011) == fac_name and ent.attrs.get(500009) == "Pawn":
                kind, idx = _entity_node(self.state, eid)
                return idx if kind == "clearing" else None
        return None

    def _infer_interrupt_step(self, req: dict[str, Any], seat: int) -> tuple[str | None, int | None, int | None]:
        """Deduce `(step_prefix, clearing_hint, hits_hint)` per prompt intermedi o fuori turno
        (danni Vagabondo, imboscate, carte di battaglia, Ospedali da campo, Oltraggio)."""
        rval = req.get("value", {})
        prompt = str((rval.get("prompt") or {}).get("id") or "")
        kind = str(rval.get("kind") or rval.get("targetType") or "")
        raw_tm: dict[str, list[dict[str, Any]]] = rval.get("targetMap") or {}

        # 0. Edifici e segnalini da perdere in battaglia (Law 4.3.6): stesso `AssignBattleDamange`
        # dei danni al Vagabondo, ma il passo del motore è `RemovePieces` nella radura dei bersagli
        if prompt.endswith("ChoosePiecesToRemove"):
            clearing = None
            if self.state is not None:
                nodes = (
                    _entity_node(self.state, vt)
                    for tis in raw_tm.values()
                    for ti in tis or []
                    for vt in ti.get("validTargets") or []
                    if vt in self.state
                )
                clearing = next((idx for node_kind, idx in nodes if node_kind == "clearing"), None)
            return "RemovePieces", clearing, None

        # 1. Danni al Vagabondo durante BattleFight (Law 9.2.7 / 4.3.6)
        if prompt == "tuber.canis.actions.VagabondActions.VagabondDamageActionSelections" or kind == "AssignBattleDamange":
            hits: int | None = None
            for tis in raw_tm.values():
                for ti in tis or []:
                    n = int(ti.get("numberToSelect", 0))
                    if n > 0:
                        hits = n
                        break
                if hits is not None:
                    break
            return "VagabondDamage", self._vagabond_clearing(seat), hits

        # 2. Ospedali da campo (Law 6.2.3)
        if "FieldHospital" in prompt or "FieldHospital" in kind:
            return "FieldHospital", None, None

        # 3. Oltraggio (Law 8.2.6)
        if "Outrage" in prompt or kind == "OutrageSelection":
            return "Outrage", None, None

        # 4. Carte di interruzione in battaglia: Imboscata (Law 4.3.1) o Armerie/Genieri (Law 4.3.4)
        if "ChooseInterruptCards" in prompt or "Ambush" in prompt or "Ambush" in kind:
            if self.state is not None:
                for k, tis in raw_tm.items():
                    cand_ids = [k]
                    for ti in tis or []:
                        cand_ids.extend(ti.get("validTargets") or [])
                    for eid in cand_ids:
                        if eid in self.state:
                            ent = self.state[eid]
                            if ent.name in ("ArmorersAbility", "SappersAbility", "BrutalTacticsAbility"):
                                return "BattleEffects", None, None
                            ck = _entity_card_kind(self.state, eid) or ""
                            if "ambush" in ck:
                                return "BattleAmbush", None, None
            return ("BattleEffects" if self.rolled_in_battle else "BattleAmbush"), None, None

        return None, None, None

    def decide(self, req: dict[str, Any], seat: int) -> tuple[str, dict[str, Any]]:
        """Sincronizza lo specchio, interroga la policy sul seggio `seat` e traduce la scelta."""
        assert self.state is not None and self.mirror is not None
        prompt = str((req.get("value", {}).get("prompt") or {}).get("id") or "")
        # Prompt di conferma Undo umano: non sincronizziamo lo specchio, passiamo subito
        if prompt.startswith("tuber.canis.undo."):
            return _pass_swtr(str(req["value"].get("gameID", "")), int(req["value"]["counter"]))
        self.decisions += 1
        # la risposta precedente è partita: da qui conta l'attesa di questa
        self.failed_syncs_since_reply = 0
        # Prompt intermedi dove il gioco ha già applicato metà passo (es. danni Vagabondo Law 4.3.3
        # o oggetti esausti prima della scelta Draw2/GainVP nella Quest): riusiamo lo stato già
        # sincronizzato subito prima, il cui piano contiene già la micro-azione successiva.
        if prompt not in SKIP_SYNC_PROMPTS:
            self.sync_to_current()
        game = self.mirror.state(seat)
        plan: list[str] = []
        step_prefix, clearing_hint, hits_hint = self._infer_interrupt_step(req, seat)
        if game is not None and game.decider != seat and step_prefix is None:
            game = decline_other_players(game, seat) or game
        if step_prefix in ("VagabondDamage", "RemovePieces"):
            # P0: avanza un clone dello specchio usando i dadi reali fino al passo dei colpi
            # (`VagabondDamage` Law 9.2.7, `RemovePieces` Law 4.3.6): lo specchio può essere fermo
            # prima dei dadi, e anche col suo turno su un'altra domanda della stessa battaglia
            dmg_game = self.mirror.find_decision(
                seat, step_prefix, self.pending_dice, clearing_hint, hits_hint
            )
            if dmg_game is not None:
                plan = plan_rust_actions(dmg_game, seat, self.policy_fn)
                if plan:
                    self.plan_hits += 1
        elif game is not None and game.decider == seat:
            aligned = align_game_to_prompt(game, seat, req)
            plan = plan_rust_actions(aligned, seat, self.policy_fn)
            if plan:
                self.plan_hits += 1
        elif step_prefix is not None:
            # Prompt di interruzione fuori turno (imboscate, Armerie/Genieri, Ospedali, Oltraggio):
            # avanza un clone fino alla decisione di `seat` senza mutare lo specchio
            int_game = self.mirror.find_decision(
                seat, step_prefix, self.pending_dice, clearing_hint, hits_hint
            )
            if int_game is not None:
                plan = plan_rust_actions(int_game, seat, self.policy_fn)
                if plan:
                    self.plan_hits += 1
        # Prima il piano residuo della decisione precedente (lo specchio non è avanzato), poi
        # quello nuovo (non usiamo `plan_rest` su `VagabondDamage`, che ha appena calcolato il piano
        # sullo stato esatto post-tiro)
        continued = False
        if self.plan_rest and step_prefix != "VagabondDamage":
            kind, payload, continued = translate_request_with_meta(
                req, self.state, self.root, seat, self.plan_rest, continued=True
            )
            if continued:
                plan, matched = self.plan_rest, True
        if not continued:
            kind, payload, matched = translate_request_with_meta(req, self.state, self.root, seat, plan)
        self.plan_rest = (
            plan[used_plan_prefix(req, self.state, self.root, seat, plan, payload, continued):] if matched else None
        )
        if matched:
            self.policy_matches += 1
        else:
            self.fallbacks += 1
        return kind, payload


def make_ppo_policy_fn(checkpoint_path: Path, threads: int = 1) -> PolicyFn:
    """Carica un checkpoint PPO/BC (`rl/ppo.py`) e restituisce la funzione `game -> action_idx`
    greedy (argmax sui logit legali, senza usare informazioni nascoste)."""
    import torch
    from rl.ppo import load, tensors

    if threads > 0:
        torch.set_num_threads(threads)
    model, _ = load(checkpoint_path)
    model.eval()

    @torch.no_grad()
    def act(game: Any) -> int:
        seat = game.decider
        assert seat is not None
        logits, _ = model(*tensors([game.observe(seat)], [game.action_mask()], [game.adjacency()]))
        return int(logits.argmax())

    return act
