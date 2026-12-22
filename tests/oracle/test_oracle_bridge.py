"""Test unitari per il ponte live con il gioco digitale (`rl/oracle_bridge.py`, T4.7)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import root_rs

from rl.oracle_bridge import (
    MAX_FAILED_SYNCS_PER_REPLY,
    REFRESH_ITEM_ORDER,
    REFRESH_STATE_ORDER,
    SKIP_SYNC_PROMPTS,
    OracleSession,
    plan_rust_actions,
    translate_request,
    translate_request_with_meta,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


@dataclass
class FakeEntity:
    name: str
    parent: str | None = None
    attrs: dict[int, Any] = field(default_factory=dict)
    children: list[str] = field(default_factory=list)


def _base_state() -> tuple[dict[str, FakeEntity], str]:
    """Stato minimale in stile `oracle_replay.State` con 4 fazioni, radure, carte e oggetti."""
    s: dict[str, FakeEntity] = {}
    root = "root"
    s[root] = FakeEntity("Playmat", None, {}, ["board", "p0", "p1", "p2", "p3"])
    s["board"] = FakeEntity("Board", root, {500189: "Fall"}, [f"c{i}" for i in range(12)] + ["f0", "f1"])
    for i in range(12):
        s[f"c{i}"] = FakeEntity(f"BoardNode_{i}", "board", {500000: "Clearing", 500002: i}, [])
    for j in range(2):
        s[f"f{j}"] = FakeEntity(f"BoardNode_{12 + j}", "board", {500000: "Forest", 500002: 12 + j}, [])
    factions = [
        ("p0", "MarquiseDeCatPlayer", "MarquiseDeCat"),
        ("p1", "EyrieDynastiesPlayer", "EyrieDynasties"),
        ("p2", "WoodlandAlliancePlayer", "WoodlandAlliance"),
        ("p3", "VagabondPlayer", "Vagabond"),
    ]
    for pid, pname, fac in factions:
        s[pid] = FakeEntity(pname, root, {500011: fac}, [])
    # Pezzi e carte di prova
    s["w_mar_3"] = FakeEntity("Warrior", "c3", {500009: "Warrior", 500011: "MarquiseDeCat"})
    s["w_eyr_3"] = FakeEntity("Warrior", "c3", {500009: "Warrior", 500011: "EyrieDynasties"})
    s["sym_3"] = FakeEntity("Sympathy", "c3", {500009: "Token", 500010: "Sympathy", 500011: "WoodlandAlliance"})
    s["wood_2"] = FakeEntity("Wood", "c2", {500009: "Token", 500010: "Wood", 500011: "MarquiseDeCat"})
    s["saw_0"] = FakeEntity("Sawmill", "c0", {500009: "Building", 500008: "Sawmill", 500011: "MarquiseDeCat"})
    s["card_fox"] = FakeEntity("Playable", "p0", {10020: "fox_anvil"})
    s["card_bird"] = FakeEntity("Playable", "p0", {10020: "bird_armorers"})
    s["card_amb"] = FakeEntity("Playable", "p0", {10020: "fox_ambush"})
    s["dec_rec"] = FakeEntity("RecruitDecree", "p1", {})
    s["dec_mov"] = FakeEntity("MoveDecree", "p1", {})
    s["dec_bat"] = FakeEntity("BattleDecree", "p1", {})
    s["dec_bld"] = FakeEntity("BuildDecree", "p1", {})
    s["item_boot"] = FakeEntity("TuberItem", "p3", {500009: "Item", 500005: "Boot", 500013: ["Exhausted"]})
    s["item_sword"] = FakeEntity("TuberItem", "p3", {500009: "Item", 500005: "Sword", 500013: ["Damaged"]})
    s["item_bag"] = FakeEntity("TuberItem", "p3", {500009: "Item", 500005: "Sack", 500013: []})
    s["item_tea"] = FakeEntity("TuberItem", "p3", {500009: "Item", 500005: "TeaPot", 500013: ["Exhausted"]})
    # Abilità
    for ab in (
        "BattleAbility", "BuildAbility", "MarchAbility", "OverworkAbility", "RecruitAbility",
        "CraftAbility", "SpendBirdForAction", "MobilizeAbility", "TrainAbility", "OrganizeAbility",
        "VagabondAidAbility", "VagabondExploreAbility", "VagabondMoveAbility", "VagabondRepairAbility",
        "VagabondStrikeAbility", "VagabondQuestAbility",
    ):
        s[f"ab_{ab}"] = FakeEntity(ab, "p0", {})
    return s, root


def _swtr(target_map: dict[str, list[dict[str, Any]]], *, forced: bool = False, kind: str = "", prompt: str = "", counter: int = 42) -> dict[str, Any]:
    return {
        "name": "SelectionWithTargetsRequired",
        "value": {
            "gameID": "g1",
            "counter": counter,
            "forced": forced,
            "targetType": kind,
            "prompt": {"id": prompt},
            "targetMap": target_map,
        },
    }


def test_translate_marquise_menu_battle_and_pass() -> None:
    s, root = _base_state()
    req = _swtr(
        {
            "ab_BattleAbility": [{"validTargets": ["w_eyr_3", "sym_3"], "numberToSelect": 1, "minimumToSelect": 1}],
            "ab_BuildAbility": [{"validTargets": ["c0", "c2"], "numberToSelect": 1, "minimumToSelect": 1}],
        },
        forced=False,
        kind="BasicEntityList",
        prompt="tuber.canis.actions.MarquiseDeCatActions.MarquiseDeCatChoicePhase",
    )
    # Battaglia nella radura 3 contro player 2 (Alliance -> sym_3)
    kind, msg = translate_request(req, s, root, seat=0, plan=["button:Battle", "clearing:3", "player:2"])
    assert kind == "SelectionWithTargets"
    assert msg["selection"]["entityID"] == "ab_BattleAbility"
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["sym_3"]

    # Passa / termina Giorno
    kind_p, msg_p = translate_request(req, s, root, seat=0, plan=["button:EndDaylight"])
    assert kind_p == "SelectionWithTargets"
    assert "selection" not in msg_p


def test_translate_ignores_human_undo_ability_prompt() -> None:
    s, root = _base_state()
    s["undo_btn"] = FakeEntity("UndoAbility", "p0", {})
    # Prompt di conferma post-setup: unico tasto è UndoAbility (forced=False) -> deve passare
    req_confirm = _swtr(
        {
            "undo_btn": [
                {
                    "validTargets": [],
                    "numberToSelect": 1,
                    "forced": False,
                    "minimumToSelect": 0,
                    "targetPrompt": {"id": "undoAbility.prompt"},
                }
            ]
        },
        forced=False,
    )
    kind, msg = translate_request(req_confirm, s, root, seat=0, plan=["clearing:2"])
    assert kind == "SelectionWithTargets"
    assert "selection" not in msg

    # UndoAbility dentro validTargets va ignorato
    req_with_undo = _swtr(
        {"p0": [{"validTargets": ["undo_btn", "c4"], "numberToSelect": 1, "minimumToSelect": 1, "forced": True}]},
        forced=True,
    )
    kind2, msg2 = translate_request(req_with_undo, s, root, seat=0, plan=[])
    assert kind2 == "SelectionWithTargets"
    assert msg2["selection"]["targetResponses"][0]["entityList"] == ["c4"]


def test_translate_move_destination_and_number() -> None:
    s, root = _base_state()
    req_dst = _swtr(
        {"p0": [{"validTargets": ["c4", "c7"], "numberToSelect": 1, "minimumToSelect": 1}]},
        forced=False,
        kind="ChooseClearingToMoveTo",
        prompt="tuber.canis.actions.MovePieces.SelectDestination",
    )
    kind, msg = translate_request(req_dst, s, root, seat=0, plan=["clearing:7", "number:3"])
    assert kind == "SelectionWithTargets"
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["c7"]

    # Anche se il piano inizia con origin+dest (c4=origin, c7=dest) o con pass, non fa mai Cancel!
    kind2, msg2 = translate_request(req_dst, s, root, seat=0, plan=["clearing:4", "clearing:7", "number:2"])
    assert kind2 == "SelectionWithTargets"
    assert msg2["selection"]["targetResponses"][0]["entityList"] == ["c7"]

    kind3, msg3 = translate_request(req_dst, s, root, seat=0, plan=["pass"])
    assert kind3 == "SelectionWithTargets"
    assert "selection" in msg3 and len(msg3["selection"]["targetResponses"][0]["entityList"]) == 1

    # ChooseCardForAiding (forced=False = Cancel UI): non deve mai fare Cancel
    req_aid_card = _swtr(
        {"p3": [{"validTargets": ["card_fox"], "numberToSelect": 1, "minimumToSelect": -1, "forced": False}]},
        forced=False,
        prompt="tuber.canis.actions.VagabondActions.AidActions.ChooseCardForAiding",
    )
    kind_a, msg_a = translate_request(req_aid_card, s, root, seat=3, plan=["pass"])
    assert kind_a == "SelectionWithTargets"
    assert msg_a["selection"]["targetResponses"][0]["entityList"] == ["card_fox"]

    # SympathySelection con carte Playable in targetMap (pre-selezione UI): ignora Playable
    req_sym = _swtr(
        {"c5": [], "card_fox": []},
        forced=False,
        kind="SympathySelection",
        prompt="tuber.canis.actions.WoodlandAllianceActions.WoodlandAllianceBirdsongAction.SympathyAction",
    )
    kind_s, msg_s = translate_request(req_sym, s, root, seat=2, plan=["card:fox_anvil", "clearing:5"])
    assert kind_s == "SelectionWithTargets"
    assert msg_s["selection"]["entityID"] == "c5"

    # VagabondImprovisedChoice (forced=False = Cancel UI): non annulla mai
    req_imp = _swtr(
        {"p3": [{"validTargets": ["item_boot"], "numberToSelect": 1, "minimumToSelect": -1, "forced": False}]},
        forced=False,
        kind="VagabondImprovisedChoice",
        prompt="vagabond.improvise.item.quest",
    )
    kind_i, msg_i = translate_request(req_imp, s, root, seat=3, plan=["pass"])
    assert kind_i == "SelectionWithTargets"
    assert msg_i["selection"]["targetResponses"][0]["entityList"] == ["item_boot"]

    # AssignBattleDamange (Law 4.3.4) e DrawThenDiscard (Law 2.2): forced=False top-level non è mai pass
    req_dmg = _swtr(
        {"p0": [{"validTargets": ["saw_0", "wood_2"], "numberToSelect": 2, "minimumToSelect": 2, "forced": True}]},
        forced=False,
        kind="AssignBattleDamange",
        prompt="tuber.canis.entities.PlayableClasses.ChoosePiecesToRemove",
    )
    kind_dmg, msg_dmg = translate_request(req_dmg, s, root, seat=0, plan=["pass"])
    assert kind_dmg == "SelectionWithTargets"
    assert msg_dmg["selection"]["targetResponses"][0]["entityList"] == ["saw_0", "wood_2"]

    req_disc = _swtr(
        {"p0": [{"validTargets": ["card_fox", "card_bird"], "numberToSelect": 1, "minimumToSelect": 1, "forced": True}]},
        forced=False,
        prompt="tuber.canis.actions.DrawThenDiscard",
    )
    kind_disc, msg_disc = translate_request(req_disc, s, root, seat=0, plan=["pass"])
    assert kind_disc == "SelectionWithTargets"
    assert len(msg_disc["selection"]["targetResponses"][0]["entityList"]) == 1

    req_num = {
        "name": "IntChoiceRequired",
        "value": {"gameID": "g1", "counter": 43, "min": 1, "amount": 5, "kind": "MoveNumber", "forced": True},
    }
    kind_n, msg_n = translate_request(req_num, s, root, seat=0, plan=["number:3"])
    assert kind_n == "GameCustomChoice"
    assert msg_n["selection"] == 3


def test_translate_custom_choices_building_leader_quest_and_bool() -> None:
    s, root = _base_state()
    req_bld = {
        "name": "ArchetypeCustomChoiceRequired",
        "value": {
            "gameID": "g1", "counter": 10, "kind": "MarquiseBuildingSelection", "forced": False,
            "buttons": [
                [{"name": 500008, "value": "Sawmill"}, {"name": 500041, "value": False}],
                [{"name": 500008, "value": "Workshop"}, {"name": 500041, "value": False}],
                [{"name": 500008, "value": "Recruiter"}, {"name": 500041, "value": False}],
            ],
        },
    }
    kind, msg = translate_request(req_bld, s, root, seat=0, plan=["piece:Workshop"])
    assert kind == "GameCustomChoice" and msg["selection"] == 1

    # Bottone disabilitato (attributo 500041=True, es. legno insufficiente per Workshop): mai scelto!
    req_bld_dis = {
        "name": "ArchetypeCustomChoiceRequired",
        "value": {
            "gameID": "g1", "counter": 10, "kind": "MarquiseBuildingSelection", "forced": True,
            "buttons": [
                [{"name": 500008, "value": "Workshop"}, {"name": 500041, "value": True}],
                [{"name": 500008, "value": "Sawmill"}, {"name": 500041, "value": False}],
                [{"name": 500008, "value": "Recruiter"}, {"name": 500041, "value": False}],
            ],
        },
    }
    kind_d, msg_d, matched_d = translate_request_with_meta(req_bld_dis, s, root, seat=0, plan=[])
    assert kind_d == "GameCustomChoice" and msg_d["selection"] == 1 and matched_d is False
    kind_d2, msg_d2, matched_d2 = translate_request_with_meta(req_bld_dis, s, root, seat=0, plan=["piece:Workshop"])
    assert kind_d2 == "GameCustomChoice" and msg_d2["selection"] == 1 and matched_d2 is False

    req_lead = {
        "name": "ArchetypeCustomChoiceRequired",
        "value": {
            "gameID": "g1", "counter": 11, "kind": "EyrieLeaderSelection", "forced": True,
            "buttons": [
                [{"name": 10020, "value": "Builder"}],
                [{"name": 10020, "value": "Charismatic"}],
                [{"name": 10020, "value": "Commander"}],
                [{"name": 10020, "value": "Despot"}],
            ],
        },
    }
    kind, msg = translate_request(req_lead, s, root, seat=1, plan=["leader:Despot"])
    assert kind == "GameCustomChoice" and msg["selection"] == 3

    req_q = {
        "name": "ArchetypeCustomChoiceRequired",
        "value": {
            "gameID": "g1", "counter": 12, "kind": "CompleteQuestOptions", "forced": True,
            "buttons": [
                [{"name": 500060, "value": ["QuestOption", "Draw2"]}],
                [{"name": 500060, "value": ["QuestOption", "GainVP"]}],
            ],
        },
    }
    kind, msg = translate_request(req_q, s, root, seat=3, plan=["button:QuestScore"])
    assert kind == "GameCustomChoice" and msg["selection"] == 1

    req_bool = {
        "name": "CustomChoiceRequired",
        "value": {
            "gameID": "g1", "counter": 13, "kind": "InBattleBoolChoice",
            "buttons": [{"id": "button.no"}, {"id": "button.yes"}],
        },
    }
    kind, msg = translate_request(req_bool, s, root, seat=3, plan=["pass"])
    assert kind == "GameCustomChoice" and msg["selection"] == 0


def test_translate_eyrie_add_to_decree_and_resolve_decree() -> None:
    s, root = _base_state()
    req_add = _swtr(
        {
            "card_fox": [{"validTargets": ["dec_rec", "dec_mov", "dec_bat", "dec_bld"], "numberToSelect": 1, "minimumToSelect": 1}],
            "card_bird": [{"validTargets": ["dec_rec", "dec_mov", "dec_bat", "dec_bld"], "numberToSelect": 1, "minimumToSelect": 1}],
        },
        forced=True,
        kind="EyrieAddToDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.ChooseDecrees",
    )
    kind, msg = translate_request(req_add, s, root, seat=1, plan=["column:Battle", "card:bird_armorers"])
    assert kind == "SelectionWithTargets"
    assert msg["selection"]["entityID"] == "card_bird"
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["dec_bat"]

    req_res = _swtr(
        {"c0": [], "c5": []},
        forced=True,
        kind="EyrieResolveDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction_Recruit",
    )
    kind, msg = translate_request(req_res, s, root, seat=1, plan=["clearing:5"])
    assert kind == "SelectionWithTargets"
    assert msg["selection"]["entityID"] == "c5"

    # EyrieResolveDecree Battle con target obbligatorio (carta del Decreto da esaurire)
    req_bat = _swtr(
        {
            "sym_3": [
                {
                    "validTargets": ["card_fox"],
                    "numberToSelect": 1,
                    "minimumToSelect": 1,
                    "forced": True,
                    "overrideKind": "EyrieExhaustDecreeCard",
                }
            ],
            "w_mar_3": [
                {
                    "validTargets": ["card_fox"],
                    "numberToSelect": 1,
                    "minimumToSelect": 1,
                    "forced": True,
                    "overrideKind": "EyrieExhaustDecreeCard",
                }
            ],
        },
        forced=True,
        kind="EyrieResolveDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction_Battle",
    )
    # EyrieResolveDecree Battle: da seat=1 (Eyrie), Alliance (seggio 2) è player:1 relativo!
    kind_b, msg_b = translate_request(req_bat, s, root, seat=1, plan=["clearing:3", "player:1"])
    assert kind_b == "SelectionWithTargets"
    assert msg_b["selection"]["entityID"] == "sym_3"
    assert msg_b["selection"]["targetResponses"][0]["entityList"] == ["card_fox"]
    # E Marquise (seggio 0) da seat=1 è player:3 relativo ((1 + 3) % 4 = 0)!
    kind_b2, msg_b2 = translate_request(req_bat, s, root, seat=1, plan=["clearing:3", "player:3"])
    assert msg_b2["selection"]["entityID"] == "w_mar_3"


def test_translate_new_roost_never_passes() -> None:
    # Law 7.4.3: il Nuovo posatoio è obbligatorio; la richiesta non è `forced`, il bersaglio sì.
    # Il `pass` in testa al piano chiude il Decreto, già chiuso nel gioco (599a8605, v7: il gioco
    # rifaceva la domanda all'infinito)
    s, root = _base_state()
    req = _swtr(
        {"p1": [{"validTargets": ["c0", "c5"], "numberToSelect": 1, "minimumToSelect": -1, "forced": True}]},
        prompt="tuber.canis.actions.EyrieDynastiesActions.RestoreEyrieChoice",
    )
    kind, msg = translate_request(req, s, root, seat=1, plan=["pass", "clearing:5", "button:ResolveDecree"])
    assert kind == "SelectionWithTargets"
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["c5"]


def test_translate_dominance_pick_never_cancels() -> None:
    # Law 3.3.4: spendere la carta e prendere il Dominio sono un'unica azione. Il gioco chiede il
    # Dominio dopo la carta spesa con `forced=False` (tasto Indietro): annullare riporta al menu
    # del Giorno e la policy rifà la stessa scelta all'infinito (v14, 8 stalli)
    s, root = _base_state()
    req = _swtr(
        {"p3": [{"validTargets": ["card_fox"], "numberToSelect": 1, "minimumToSelect": -1, "forced": False}]},
        forced=False,
        prompt="tuber.canis.abilities.ClaimDominanceAbility.PickDominanceCard",
    )
    kind, msg = translate_request(req, s, root, seat=3, plan=["button:EndDaylight"])
    assert kind == "SelectionWithTargets"
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["card_fox"]


def test_translate_vagabond_slip_forest_and_multi_item_refresh() -> None:
    s, root = _base_state()
    req_slip = _swtr(
        {"c2": [], "f1": []},
        forced=False,
        kind="VagabondSlip",
        prompt="tuber.canis.actions.VagabondActions.VagabondBirdsongActionSlip",
    )
    kind, msg = translate_request(req_slip, s, root, seat=3, plan=["forest:1"])
    assert kind == "SelectionWithTargets"
    assert msg["selection"]["entityID"] == "f1"

    req_ref = _swtr(
        {"p3": [{"validTargets": ["item_boot", "item_tea"], "numberToSelect": 2, "minimumToSelect": -1}]},
        forced=True,
        kind="RefreshChoice",
        prompt="tuber.canis.actions.VagabondActions.VagabondBirdsongActionRefresh",
    )
    kind, msg = translate_request(req_ref, s, root, seat=3, plan=["item:Teapot:exhausted", "item:Boot:exhausted"])
    assert kind == "SelectionWithTargets"
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["item_tea", "item_boot"]


def test_plan_rust_actions_only_uses_observation_and_returns_legal_names() -> None:
    map_json = (DATA / "maps/fall.json").read_text()
    cards_json = (DATA / "cards/base.json").read_text()
    g = root_rs.Game(map_json, cards_json, ["marquise", "eyrie", "alliance", "vagabond"], 0, True)
    g.resolve_chances()
    seat = g.decider
    assert seat is not None
    # Policy deterministica fittizia: prima azione legale
    plan = plan_rust_actions(g, seat, lambda game: int(game.action_mask().nonzero()[0][0]), max_steps=6)
    assert len(plan) >= 1
    assert all(isinstance(a, str) for a in plan)


def test_oracle_session_handles_initial_state_and_live_sync() -> None:
    """Se esiste almeno un log 4p locale, verifica che OracleSession si sincronizzi sulle
    prime decisioni e produca risposte strutturalmente valide per tutti i prompt."""
    logs_dir = ROOT / "extracted/oracle_logs_vagabond4"
    if not logs_dir.is_dir():
        pytest.skip("nessun log locale in extracted/oracle_logs_vagabond4")
    logs = sorted(logs_dir.glob("*.jsonl"))[:2]
    if not logs:
        pytest.skip("cartella vuota")

    for path in logs:
        session = OracleSession(
            policy_fn=lambda game: int(game.action_mask().nonzero()[0][0]),
        )
        checked = 0
        for raw in path.read_text().splitlines():
            row = json.loads(raw)
            if "msg" in row and row.get("to") == "":
                session.feed_message(row["msg"])
            elif "request" in row and session.ready:
                req = row["request"]
                rval = req.get("value", {})
                prompt = (rval.get("prompt") or {}).get("id", "")
                if prompt not in SKIP_SYNC_PROMPTS:
                    session.sync_to_current()
                attrs = {a["name"]: a["value"] for a in rval.get("attributes", []) if isinstance(a, dict) and "name" in a}
                fac = attrs.get(500011)
                if fac in session.faction_to_seat:
                    seat = session.faction_to_seat[fac]
                    kind, msg = session.decide(req, seat)
                    assert kind in ("SelectionWithTargets", "GameCustomChoice")
                    assert msg["counter"] == rval["counter"]
                    checked += 1
                    if checked >= 30:
                        break
        assert checked >= 15
        assert session.sync_ok >= 30


def test_translate_request_with_meta_distinguishes_policy_match_and_fallback() -> None:
    s, root = _base_state()
    req_menu = _swtr(
        {
            "ab_BattleAbility": [{"validTargets": ["w_eyr_3", "sym_3"], "numberToSelect": 1, "minimumToSelect": 1}],
            "ab_BuildAbility": [{"validTargets": ["c0", "c2"], "numberToSelect": 1, "minimumToSelect": 1}],
        },
        forced=False,
        kind="BasicEntityList",
        prompt="tuber.canis.actions.MarquiseDeCatActions.MarquiseDeCatChoicePhase",
    )
    # Match esatto di abilità + bersaglio -> matched_policy = True
    _, _, matched = translate_request_with_meta(
        req_menu, s, root, seat=0, plan=["button:Battle", "clearing:3", "player:2"]
    )
    assert matched is True

    # Pass esplicito della policy -> matched_policy = True
    _, _, matched_pass = translate_request_with_meta(req_menu, s, root, seat=0, plan=["button:EndDaylight"])
    assert matched_pass is True

    # Piano vuoto su menu opzionale -> fallback pass (matched_policy = False)
    _, _, matched_empty = translate_request_with_meta(req_menu, s, root, seat=0, plan=[])
    assert matched_empty is False

    # Piano vuoto su scelta forzata con 2 opzioni -> fallback euristico (matched_policy = False)
    req_forced = _swtr(
        {"c0": [], "c5": []},
        forced=True,
        kind="EyrieResolveDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction_Recruit",
    )
    _, _, matched_fb = translate_request_with_meta(req_forced, s, root, seat=1, plan=[])
    assert matched_fb is False

    # Scelta forzata con 1 sola opzione legale -> nessuna scelta reale (matched_policy = True)
    req_singleton = _swtr(
        {"c0": []},
        forced=True,
        kind="EyrieResolveDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction_Recruit",
    )
    _, _, matched_single = translate_request_with_meta(req_singleton, s, root, seat=1, plan=[])
    assert matched_single is True

    # Scelta booleana con piano vuoto -> fallback (matched_policy = False)
    req_bool = {
        "name": "CustomChoiceRequired",
        "value": {
            "gameID": "g1",
            "counter": 14,
            "kind": "InBattleBoolChoice",
            "buttons": [{"id": "button.no"}, {"id": "button.yes"}],
        },
    }
    _, _, matched_bool_fb = translate_request_with_meta(req_bool, s, root, seat=3, plan=[])
    assert matched_bool_fb is False
    _, _, matched_bool_ok = translate_request_with_meta(req_bool, s, root, seat=3, plan=["pass"])
    assert matched_bool_ok is True


def test_eval_oracle_summary_and_html_report(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "tools" / "oracle"))
    from eval_oracle import _append_metric, format_markdown_table, render_html, summarize_results

    rows = [
        {
            "level": "easy", "faction": "Marquise", "seat": 0, "seed": 1, "winner": "Marquise",
            "won": True, "stalled": False, "seconds": 5.0, "decisions": 40, "plan_hits": 39,
            "policy_matches": 38, "fallbacks": 2, "sync_ok": 120, "sync_errors": 0,
            "replay_ok": True, "replay_truncated": False, "replay_error": None,
        },
        {
            "level": "easy", "faction": "Eyrie", "seat": 1, "seed": 2, "winner": "",
            "won": False, "stalled": True, "seconds": 45.0, "decisions": 50, "plan_hits": 20,
            "policy_matches": 18, "fallbacks": 32, "sync_ok": 40, "sync_errors": 6,
            "replay_ok": False, "replay_truncated": False, "replay_error": "stalled",
        },
        {
            "level": "hard", "faction": "Alliance", "seat": 2, "seed": 3, "winner": "Alliance",
            "won": True, "stalled": False, "seconds": 7.0, "decisions": 35, "plan_hits": 35,
            "policy_matches": 35, "fallbacks": 0, "sync_ok": 110, "sync_errors": 0,
            "replay_ok": True, "replay_truncated": False, "replay_error": None,
        },
        {
            "level": "hard", "faction": "Vagabond", "seat": 3, "seed": 4, "winner": "Eyrie",
            "won": False, "stalled": False, "seconds": 8.0, "decisions": 60, "plan_hits": 58,
            "policy_matches": 55, "fallbacks": 5, "sync_ok": 140, "sync_errors": 2,
            "replay_ok": True, "replay_truncated": True, "replay_error": None,
        },
    ]
    # Persistenza incrementale su metrics.jsonl
    metrics_path = tmp_path / "metrics.jsonl"
    for r in rows:
        _append_metric(metrics_path, r)
    reloaded = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert len(reloaded) == len(rows)

    summary = summarize_results(rows, "checkpoints/test.pt", ["easy", "hard"])
    # Gli stalli restano nel denominatore del win-rate: su easy 1 vittoria su 2 partite = 50%
    assert summary["total_games"] == 4
    assert summary["total_completed"] == 3
    assert summary["total_stalled"] == 1
    assert summary["total_replay_diffs"] == 0
    assert summary["total_replay_clean"] == 2
    assert summary["total_replay_truncated"] == 1
    assert "total_law21_reconciles" not in summary  # rimescolamento come il gioco (T4.7)
    assert "total_law842_vp_adjustments" not in summary  # punti Simpatia come il gioco (T4.10)
    assert summary["levels"]["easy"]["games"] == 2
    assert summary["levels"]["easy"]["stalled"] == 1
    assert summary["levels"]["easy"]["win_rate"] == 0.5
    assert summary["levels"]["hard"]["win_rate"] == 0.5
    assert summary["levels"]["hard"]["replay_clean"] == 1
    assert summary["levels"]["hard"]["replay_truncated"] == 1
    assert summary["levels"]["hard"]["policy_fidelity"] == round(90 / 95, 4)

    md = format_markdown_table(summary)
    assert "| Easy |" in md and "| Hard |" in md and "Fedeltà" in md
    doc = render_html(summary, rows)
    assert "Valutazione contro le IA" in doc and "0-diff (tronc.)" in doc


def _eval_oracle() -> Any:
    import sys

    sys.path.insert(0, str(ROOT / "tools" / "oracle"))
    import eval_oracle

    return eval_oracle


def test_eval_oracle_jobs_rotate_seats_balanced_per_faction() -> None:
    """Il gioco sceglie l'ordine di turno con una casualità che non dipende da `randomSeed`:
    i seggi li assegnamo noi, con ogni (fazione, seggio) coperto lo stesso numero di volte."""
    eo = _eval_oracle()
    templates = [Path("a.json"), Path("b.json"), Path("c.json")]
    jobs = eo.build_jobs(["easy", "hard"], 32, templates, seed=100)
    assert len(jobs) == 64
    assert [j["seed"] for j in jobs] == list(range(100, 164))
    for lv in ("easy", "hard"):
        cells: dict[tuple[str, int], int] = {}
        for j in (j for j in jobs if j["level"] == lv):
            assert sorted(j["seat_order"]) == sorted(eo.ORACLE_FACTIONS)
            key = (j["faction"], j["seat_order"].index(j["faction"]))
            cells[key] = cells.get(key, 0) + 1
        assert cells == {(f, s): 2 for f in eo.ORACLE_FACTIONS for s in range(4)}


def test_eval_oracle_jobs_reject_unbalanced_game_count() -> None:
    eo = _eval_oracle()
    with pytest.raises(ValueError):
        eo.build_jobs(["easy"], 40, [Path("a.json")], seed=0)


def test_eval_oracle_workers_do_not_inherit_torch_from_the_parent() -> None:
    """`main()` carica torch prima del pool: i worker devono partire da un interprete nuovo
    (`spawn`), non da un `fork` con lo stato di torch/OpenMP del padre (default `fork` su Linux)."""
    import torch  # noqa: F401

    eo = _eval_oracle()
    with eo.worker_pool(1) as pool:
        assert pool.submit(eval, "'torch' in __import__('sys').modules").result(timeout=120) is False


def test_eval_oracle_summary_reports_wilson_ci95() -> None:
    eo = _eval_oracle()
    lo, hi = eo.wilson_ci95(10, 40)
    assert (round(lo, 3), round(hi, 3)) == (0.142, 0.402)
    assert eo.wilson_ci95(0, 0) == (0.0, 1.0)
    rows = [
        {"level": "hard", "faction": f, "seat": s, "seed": i, "winner": "Eyrie", "won": f == "Eyrie",
         "stalled": False, "seconds": 1.0, "decisions": 10, "policy_matches": 9, "fallbacks": 1,
         "replay_ok": True, "replay_truncated": False, "replay_error": None}
        for i, (f, s) in enumerate((f, s) for f in ("Marquise", "Eyrie", "Alliance", "Vagabond") for s in range(4))
    ]
    info = eo.summarize_results(rows, "ckpt.pt", ["hard"])["levels"]["hard"]
    assert info["win_rate_ci95"] == [round(x, 4) for x in eo.wilson_ci95(4, 16)]
    assert info["by_faction"]["Eyrie"]["win_rate_ci95"] == [round(x, 4) for x in eo.wilson_ci95(4, 4)]
    assert info["by_seat"]["0"]["win_rate_ci95"] == [round(x, 4) for x in eo.wilson_ci95(1, 4)]
    assert "IC95" in eo.format_markdown_table(eo.summarize_results(rows, "ckpt.pt", ["hard"]))


def test_eval_oracle_shards_mix_factions_across_bottles() -> None:
    """Con il round-robin semplice e 4 bottle ogni bottle giocava una sola fazione: un crash o una
    bottle lenta cancellava o distorceva un'intera fazione."""
    eo = _eval_oracle()
    jobs = eo.build_jobs(["easy", "hard"], 32, [Path("a.json")], seed=0)
    shards = eo.shard_jobs(jobs, 4, seed=0)
    assert sorted(j["seed"] for s in shards for j in s) == [j["seed"] for j in jobs]
    assert max(len(s) for s in shards) - min(len(s) for s in shards) <= 1
    for s in shards:
        assert {j["faction"] for j in s} == set(eo.ORACLE_FACTIONS)
    assert shards == eo.shard_jobs(jobs, 4, seed=0)


def _game_results_message(game_id: str) -> dict[str, Any]:
    results = [
        {"faction": "Vagabond", "didWin": True, "coalitionFaction": "EyrieDynasties", "score": 18},
        {"faction": "EyrieDynasties", "didWin": True, "coalitionFaction": "Invalid", "score": 30},
        {"faction": "MarquiseDeCat", "didWin": False, "coalitionFaction": "Invalid", "score": 22},
    ]
    inner = {"name": "GameResults", "value": {"gameID": game_id, "actionLog": [], "results": results}}
    return {"name": "SequenceMessage", "value": {"msg": inner}}


def test_session_keeps_the_game_results_of_its_game() -> None:
    s, root = _base_state()
    session = OracleSession(policy_fn=lambda g: 0)
    session.state, session.root, session.game_id = s, root, "g1"
    session.feed_message(_game_results_message("g2"))
    assert session.game_results == {}
    session.feed_message(_game_results_message("g1"))
    assert session.game_results["Vagabond"]["didWin"] is True
    assert session.game_results["MarquiseDeCat"]["didWin"] is False


def test_eval_oracle_did_win_counts_the_coalition_wins() -> None:
    # Law 9.2.8: il Vagabondo in Coalizione vince con il partner, ma `won` guarda solo il vincitore
    eo = _eval_oracle()
    results = {"Vagabond": {"didWin": True}, "EyrieDynasties": {"didWin": True}}
    assert eo.did_win(results, "Vagabond", won=False) is True
    # senza il messaggio del gioco, o senza la fazione, resta `won`
    assert eo.did_win(results, "MarquiseDeCat", won=False) is False
    assert eo.did_win({}, "Vagabond", won=True) is True


def test_eval_oracle_summary_reports_did_win_next_to_won() -> None:
    eo = _eval_oracle()
    base = {"level": "hard", "stalled": False, "seconds": 1.0, "decisions": 10, "policy_matches": 10,
            "fallbacks": 0, "replay_ok": True, "replay_truncated": False, "replay_error": None}
    rows = [
        {**base, "faction": "Vagabond", "seat": 0, "seed": 1, "winner": "Eyrie", "won": False, "did_win": True},
        {**base, "faction": "Eyrie", "seat": 1, "seed": 2, "winner": "Eyrie", "won": True, "did_win": True},
        # righe dei run di prima, senza `did_win`: vale `won`
        {**base, "faction": "Marquise", "seat": 2, "seed": 3, "winner": "Marquise", "won": True},
        {**base, "faction": "Alliance", "seat": 3, "seed": 4, "winner": "Eyrie", "won": False},
    ]
    summary = eo.summarize_results(rows, "ckpt.pt", ["hard"])
    info = summary["levels"]["hard"]
    assert (info["wins"], info["did_wins"], info["did_win_rate"]) == (2, 3, 0.75)
    assert info["did_win_rate_ci95"] == [round(x, 4) for x in eo.wilson_ci95(3, 4)]
    vagabond = info["by_faction"]["Vagabond"]
    assert (vagabond["wins"], vagabond["did_wins"], vagabond["did_win_rate"]) == (0, 1, 1.0)
    assert (summary["total_wins"], summary["total_did_wins"]) == (2, 3)
    assert (summary["win_rate"], summary["did_win_rate"]) == (0.5, 0.75)
    assert "didWin" in eo.format_markdown_table(summary)
    summary["checkpoints_by_faction"] = {"Marquise": "a.pt", "Eyrie": "b.pt", "Alliance": "a.pt", "Vagabond": "c.pt"}
    doc = eo.render_html(summary, rows)
    assert "WIN (coal.)" in doc and "c.pt" in doc


def test_eval_oracle_plays_only_the_chosen_factions_on_the_full_plan_seeds() -> None:
    eo = _eval_oracle()
    jobs = eo.build_jobs(["easy", "hard"], 16, [Path("a.json")], seed=100)
    some = eo.filter_factions(jobs, "vagabond, Alliance")
    assert {j["faction"] for j in some} == {"Vagabond", "WoodlandAlliance"}
    # stessi job (e seed) del piano completo: restano appaiabili con un benchmark su tutte le fazioni
    assert len(some) == 16 and all(j in jobs for j in some)
    assert eo.filter_factions(jobs, "") == jobs
    with pytest.raises(ValueError):
        eo.filter_factions(jobs, "lizards")
    # la media per fazione conta solo le fazioni giocate
    rows = [
        {"level": "easy", "faction": "Vagabond", "seat": 0, "seed": i, "winner": "Vagabond", "won": i < 1,
         "stalled": False, "seconds": 1.0, "decisions": 1, "policy_matches": 1, "fallbacks": 0,
         "replay_ok": True, "replay_truncated": False, "replay_error": None}
        for i in range(4)
    ]
    info = eo.summarize_results(rows, "ckpt.pt", ["easy"])["levels"]["easy"]
    assert info["mean_faction_win_rate"] == 0.25


def test_eval_oracle_parses_faction_names_in_plan_order() -> None:
    eo = _eval_oracle()
    assert eo.faction_names("vagabond, Eyrie", "--search-factions") == ["EyrieDynasties", "Vagabond"]
    assert eo.faction_names("", "--search-factions") == []
    with pytest.raises(ValueError, match="--search-factions"):
        eo.faction_names("eyrie,lizards", "--search-factions")


def test_eval_oracle_searches_only_for_the_chosen_factions() -> None:
    """T4.5, `--search-factions`: la ricerca solo per alcune fazioni dell'agente, le altre giocano
    con la sola rete; `level="auto"` prende il livello dell'IA del tavolo."""
    from rl.search import SearchConfig

    eo = _eval_oracle()
    search = {"rollouts": 32, "top_k": 4, "level": "auto", "viewer_level": "hard", "threads": 2,
              "margin": 0.1, "crn_z": 0.0, "viewer_policy": "net", "depth": 1, "lam": 1.0,
              "factions": ["EyrieDynasties", "Vagabond"]}
    cfg = eo.search_config_for(search, "EyrieDynasties", "medium")
    assert cfg is not None and cfg["level"] == "medium" and "factions" not in cfg
    SearchConfig(**cfg, seed=1)  # nessuna chiave estranea per SearchConfig
    assert eo.search_config_for(search, "MarquiseDeCat", "medium") is None
    assert eo.search_config_for(search, "WoodlandAlliance", "hard") is None
    # senza `factions` la ricerca vale per tutte; un livello fisso resta quello
    every = {k: v for k, v in search.items() if k != "factions"} | {"level": "hard"}
    assert all(eo.search_config_for(every, f, "easy") == every for f in eo.ORACLE_FACTIONS)
    assert eo.search_config_for(None, "Vagabond", "easy") is None
    assert search["level"] == "auto"  # il dizionario condiviso fra i job non viene modificato


def test_eval_oracle_restarts_hung_bottle_and_records_the_game_as_stalled() -> None:
    """Una bottle bloccata non deve far perdere i job rimasti: la partita in corso resta nel
    denominatore come stallo e la bottle riparte con gli altri job."""
    eo = _eval_oracle()
    jobs = [{"seed": s} for s in range(5)]
    played: list[int] = []
    hung: list[int] = []
    calls = {"n": 0}

    def play(pending: list[dict[str, Any]], started: Any) -> None:
        calls["n"] += 1
        while pending:
            started(pending[0])
            if pending[0]["seed"] in (1, 3) and pending[0]["seed"] not in hung:
                raise TimeoutError("timed out")
            played.append(pending.pop(0)["seed"])

    restarts = eo.run_with_restarts(jobs, play, lambda job, exc: hung.append(job["seed"]))
    assert (played, hung, restarts, calls["n"]) == ([0, 2, 4], [1, 3], 2, 3)


def test_eval_oracle_survives_an_engine_panic() -> None:
    """Un panic di Rust arriva come `PanicException`, che deriva da `BaseException` (non da
    `Exception`): la partita va negli stalli e la bottle continua (v7: bottle 1 persa)."""
    eo = _eval_oracle()

    class PanicException(BaseException):
        pass

    jobs = [{"seed": s} for s in range(3)]
    played: list[int] = []
    hung: list[int] = []

    def play(pending: list[dict[str, Any]], started: Any) -> None:
        while pending:
            started(pending[0])
            if pending[0]["seed"] == 1 and 1 not in hung:
                raise PanicException("index out of bounds")
            played.append(pending.pop(0)["seed"])

    eo.run_with_restarts(jobs, play, lambda job, exc: hung.append(job["seed"]))
    assert (played, hung) == ([0, 2], [1])

    def interrupted(pending: list[dict[str, Any]], started: Any) -> None:
        started(pending[0])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        eo.run_with_restarts(jobs, interrupted, lambda job, exc: None)


def test_eval_oracle_gives_up_after_too_many_restarts() -> None:
    eo = _eval_oracle()

    def play(pending: list[dict[str, Any]], started: Any) -> None:
        started(pending[0])
        raise ConnectionResetError("reset")

    hung: list[int] = []
    with pytest.raises(RuntimeError):
        eo.run_with_restarts([{"seed": s} for s in range(10)], play, lambda j, e: hung.append(j["seed"]), max_restarts=2)
    assert hung == [0, 1, 2]


def test_eval_oracle_restart_before_any_start_keeps_all_jobs() -> None:
    eo = _eval_oracle()
    calls = {"n": 0}
    played: list[int] = []

    def play(pending: list[dict[str, Any]], started: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("connessione chiusa prima di ready")
        while pending:
            started(pending[0])
            played.append(pending.pop(0)["seed"])

    assert eo.run_with_restarts([{"seed": s} for s in range(3)], play, lambda j, e: None) == 1
    assert played == [0, 1, 2]


DECREE_MOVE_PLAN = ["button:ResolveDecree", "suit:Bird", "clearing:3", "clearing:0", "number:2"]
DECREE_MOVE_PROMPT = "tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction_Move"


def _move_number_request() -> dict[str, Any]:
    return {
        "name": "IntChoiceRequired",
        "value": {"gameID": "g1", "counter": 44, "min": 1, "amount": 3, "kind": "MoveNumber", "forced": True},
    }


def test_translate_finds_the_decree_move_number_past_the_engine_only_steps() -> None:
    # v8: lo specchio è fermo prima di `ResolveDecree` + seme (passi che nel gioco non sono
    # richieste), quindi la quantità è la quinta voce del piano: va trovata, non ripiegare su 1
    s, root = _base_state()
    kind, msg, matched = translate_request_with_meta(_move_number_request(), s, root, seat=1, plan=DECREE_MOVE_PLAN)
    assert (kind, msg["selection"], matched) == ("GameCustomChoice", 2, True)


@dataclass
class ScriptedGame:
    """Specchio finto: il giocatore `seat` decide finché ci sono azioni nel copione."""

    names: list[str]
    script: list[int]
    seat: int
    pos: int = 0
    winner: Any = None
    is_chance: bool = False

    @property
    def action_names(self) -> list[str]:
        return self.names

    @property
    def decider(self) -> int | None:
        return self.seat if self.pos < len(self.script) else None

    def clone(self) -> ScriptedGame:
        return ScriptedGame(self.names, self.script, self.seat, self.pos)

    def step(self, idx: int) -> None:
        assert idx == self.script[self.pos]
        self.pos += 1


@dataclass
class ScriptedMirror:
    game: ScriptedGame | None

    def state(self, decider: int | None = None) -> ScriptedGame | None:
        return self.game


def test_session_continues_the_plan_while_the_mirror_stands_still() -> None:
    # Dentro una sequenza di micro-scelte senza cambi visibili lo specchio non avanza: la
    # decisione successiva prosegue sul piano residuo, anche se lo specchio non dà più un piano
    s, root = _base_state()
    game = ScriptedGame(DECREE_MOVE_PLAN, list(range(len(DECREE_MOVE_PLAN))), seat=1)
    session = OracleSession(policy_fn=lambda g: g.script[g.pos])
    session.state, session.root, session.mirror = s, root, ScriptedMirror(game)
    session.sync_to_current = lambda: True  # type: ignore[method-assign]
    req_src = _swtr({"c3": [], "c5": []}, forced=True, kind="EyrieResolveDecree", prompt=DECREE_MOVE_PROMPT)
    _, msg = session.decide(req_src, seat=1)
    assert msg["selection"]["entityID"] == "c3"
    req_dst = _swtr(
        {"p1": [{"validTargets": ["c0", "c7"], "numberToSelect": 1, "minimumToSelect": 1}]},
        kind="ChooseClearingToMoveTo",
        prompt="tuber.canis.actions.MovePieces.SelectDestination",
    )
    _, msg = session.decide(req_dst, seat=1)
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["c0"]
    # lo specchio resta indietro e non tocca a noi: senza piano residuo sarebbe un ripiego
    session.mirror = ScriptedMirror(None)
    _, msg = session.decide(_move_number_request(), seat=1)
    assert msg["selection"] == 2
    assert (session.decisions, session.policy_matches, session.fallbacks) == (3, 3, 0)


@dataclass
class FlakyMirror:
    """Specchio finto: le prime `fails` sincronizzazioni falliscono."""

    fails: int
    calls: int = 0

    def state(self, decider: int | None = None) -> ScriptedGame:
        return ScriptedGame([], [], seat=0)

    def sync(self, projection_json: str, dice: Any, refills: Any, drawn: Any) -> int:
        self.calls += 1
        if self.calls <= self.fails:
            raise ValueError("divergenza")
        return 1


def test_session_keeps_syncing_after_mirror_errors_but_bounds_them_between_replies() -> None:
    # T4.9 (da T4.7): dopo un errore lo specchio passa allo stato più vicino e può riagganciarsi
    # più avanti, quindi la sessione non smette di sincronizzare (prima si arrendeva per il resto
    # della partita dopo 6 errori di fila). La mod però manda i checkpoint senza aspettare e aspetta
    # la risposta a una richiesta al massimo 30 s: fra due risposte le sync fallite sono limitate
    limit = MAX_FAILED_SYNCS_PER_REPLY
    s, root = _base_state()
    mirror = FlakyMirror(fails=3 * limit)
    session = OracleSession(policy_fn=lambda g: 0)
    session.state, session.root, session.mirror = s, root, mirror
    steps = iter(range(1000))
    session._current_projection = lambda: {"step": next(steps)}  # type: ignore[method-assign]
    calls = []
    for _ in range(3):
        for _ in range(10):
            session.sync_to_current()
        calls.append(mirror.calls)
        # la decisione sincronizza sempre, e la sua sync conta per l'attesa della risposta
        session.decide(_move_number_request(), seat=1)
    assert calls == [limit, 2 * limit, 3 * limit]
    # finiti gli errori, la sync dell'ultima decisione riaggancia lo specchio
    assert (mirror.calls, len(session.sync_errors), session.sync_ok) == (3 * limit + 1, 3 * limit, 1)


def test_a_mirror_sync_drops_the_remaining_plan() -> None:
    s, root = _base_state()
    session = OracleSession(policy_fn=lambda g: 0)
    session.state, session.root = s, root
    session.plan_rest = ["number:2"]
    session.mirror = ScriptedMirror(None)
    session.last_proj = None
    # una sincronizzazione che avanza lo specchio rende vecchio il piano residuo
    session._synced()
    assert session.plan_rest is None


@dataclass
class RecordingMirror:
    """Specchio finto: registra rimescolamenti e carte pescate di ogni `sync`; le prime `fails`
    falliscono."""

    fails: int = 0
    calls: list[tuple[list[list[str]], list[str]]] = field(default_factory=list)

    def state(self, decider: int | None = None) -> ScriptedGame:
        return ScriptedGame([], [], seat=0)

    def sync(self, projection_json: str, dice: Any, refills: Any, drawn: Any) -> int:
        self.calls.append(([list(r) for r in refills], list(drawn)))
        if len(self.calls) <= self.fails:
            raise ValueError("divergenza")
        return 1


def test_session_tops_a_reshuffled_deck_only_with_the_cards_drawn_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Law 2.1: fra due sincronizzazioni il gioco pesca l'ultima carta del mazzo, rimescola gli
    # scarti e pesca dal mazzo nuovo, di cui non manda l'ordine. In cima al mazzo nuovo vanno solo
    # le carte pescate dopo il rimescolamento, come `close_refill` del convertitore: la prima viene
    # dal mazzo vecchio anche se nel nuovo ce n'è un'altra copia (prima finiva in cima anche lei)
    s, root = _base_state()
    cards = {"old_tax": "fox_taxcollector", "anvil": "fox_anvil", "tax": "fox_taxcollector", "sword": "mouse_sword"}
    s["deck"] = FakeEntity("Deck", root, {}, ["old_tax"])
    s["discard"] = FakeEntity("Discard", root, {}, ["anvil", "tax", "sword"])
    for eid, kind in cards.items():
        s[eid] = FakeEntity("Playable", "deck" if eid == "old_tax" else "discard", {10020: kind})
    deck = lambda state, root: {"deck": [state[c].attrs[10020] for c in state["deck"].children]}  # noqa: E731
    monkeypatch.setattr("rl.oracle_bridge.project", deck)
    mirror = RecordingMirror(fails=1)
    session = OracleSession(policy_fn=lambda g: 0)
    session.state, session.root, session.mirror = s, root, mirror
    session.deck_eid, session.discard_eid, session.seen_refill = "deck", "discard", True

    def move(eid: str, dst: str, pos: int = 0) -> None:
        value = {"entityID": eid, "sourceID": s[eid].parent, "destinationID": dst, "positionInParent": pos}
        session.feed_message({"name": "EntityMoved", "value": value})

    move("old_tax", "p0")
    session.feed_message({"name": "StartSequence", "value": {"name": "RefillDeckFromDiscard"}})
    for pos, eid in enumerate(["anvil", "tax", "sword"]):
        move(eid, "deck", pos)
    session.feed_message({"name": "StopSequence", "value": {"name": "RefillDeckFromDiscard"}})
    move("sword", "p2")
    assert not session.sync_to_current()
    assert mirror.calls[-1] == ([["mouse_sword", "fox_anvil", "fox_taxcollector"]], ["fox_taxcollector"])
    # dopo un errore lo specchio è allo stato più vicino: restano da allineare le carte pescate dal
    # mazzo di adesso, non quella del mazzo vecchio
    move("anvil", "p1")
    assert session.sync_to_current()
    assert mirror.calls[-1] == ([], ["mouse_sword", "fox_anvil"])


def test_session_does_not_sync_on_the_eyrie_turmoil_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    # Law 7.7: il gioco annuncia il Tumulto e si ferma prima di applicarlo, il motore lo applica
    # subito e si ferma alla scelta del nuovo leader. Su questi prompt non c'è uno stato del motore
    # da agganciare: la sync falliva, o agganciava uno stato con la stessa proiezione ma una carta
    # del Decreto ancora da risolvere, e lo specchio non si riagganciava più
    s, root = _base_state()
    monkeypatch.setattr("rl.oracle_bridge.project", lambda state, root: {})

    def syncs(prompt: str) -> int:
        mirror = RecordingMirror()
        session = OracleSession(policy_fn=lambda g: 0)
        session.state, session.root, session.mirror = s, root, mirror
        session.decide(_swtr({}, forced=True, prompt=prompt), seat=1)
        return len(mirror.calls)

    eyrie = "tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction"
    turmoil = [
        "recruit.trumoil.notEnoughWarriors",
        "build.turmoil.noBuildableSpots",
        "build.turmoil.noControl",
        *(f"{eyrie}Turmoil_{action}" for action in ("Recruit", "Move", "Battle")),
    ]
    assert [syncs(p) for p in turmoil] == [0] * len(turmoil)
    assert syncs(f"{eyrie}_Move") == 1


def test_eval_oracle_saves_the_bepinex_log_of_a_hung_bottle(tmp_path: Path) -> None:
    # il riavvio della bottle sovrascrive LogOutput.log (AppendLog = false): lo si copia prima
    import tools.oracle.eval_oracle as eo

    bepinex = tmp_path / "Bottles/root-oracle-3/drive_c/Root/BepInEx"
    bepinex.mkdir(parents=True)
    (bepinex / "LogOutput.log").write_text("watchdog: nessun messaggio da 15s")
    saved = eo.save_hang_log(tmp_path / "Bottles", "root-oracle-3", tmp_path / "stalls", "seed7")
    assert saved is not None and saved.read_text() == "watchdog: nessun messaggio da 15s"
    assert saved.parent == tmp_path / "stalls"
    assert eo.save_hang_log(tmp_path / "Bottles", "root-oracle-9", tmp_path / "stalls", "seed8") is None


def test_translate_eyrie_decree_matches_suit_only_on_cards() -> None:
    # Law 7.5.2: `suit:*` nel piano del Decreto Eyrie deve abbinare le carte (incluso il Visir -> Bird)
    # e MAI una radura dello stesso seme
    s, root = _base_state()
    s["card_vizier"] = FakeEntity("Card", "p1", {10140: {"id": "root.eyrie.loyalvizier"}}, [])
    req = _swtr(
        {
            "c3": [
                {
                    "validTargets": ["card_fox", "card_vizier"],
                    "numberToSelect": 1,
                    "minimumToSelect": 1,
                    "forced": True,
                    "overrideKind": "EyrieExhaustDecreeCard",
                }
            ]
        },
        forced=True,
        kind="EyrieResolveDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction_Move",
    )
    _, msg, matched = translate_request_with_meta(req, s, root, seat=1, plan=["suit:Bird", "clearing:3"])
    assert matched is True
    assert msg["selection"]["entityID"] == "c3"
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["card_vizier"]

    # Verifica che `suit:Fox` non abbini una radura volpe (`c0` ha 500001=Fox)
    s["c0"].attrs[500001] = "Fox"
    req_clearings = _swtr({"c0": [], "c3": []}, forced=True, kind="EyrieResolveDecree")
    _, msg_c, matched_c = translate_request_with_meta(req_clearings, s, root, seat=1, plan=["suit:Fox", "clearing:3"])
    assert matched_c is True
    assert msg_c["selection"]["entityID"] == "c3"


def test_vagabond_damage_fallback_avoids_torch_and_sword() -> None:
    # Law 9.2.7 / 4.3.6: se lo specchio non fornisce il piano su AssignBattleDamange, il ripiego
    # danneggia prima oggetti esausti e a minor impatto (Sack/Boot) anziché Torch/Sword,
    # mantenendo matched=False per onestà della metrica
    s, root = _base_state()
    s["item_torch"] = FakeEntity("TuberItem", "p3", {500005: "Torch", 500013: []}, [])
    s["item_sword"] = FakeEntity("TuberItem", "p3", {500005: "Sword", 500013: []}, [])
    s["item_sack_ex"] = FakeEntity("TuberItem", "p3", {500005: "Sack", 500013: ["Exhausted"]}, [])
    s["item_boot_rd"] = FakeEntity("TuberItem", "p3", {500005: "Boot", 500013: []}, [])
    req = _swtr(
        {
            "p3": [
                {
                    "validTargets": ["item_torch", "item_sword", "item_boot_rd", "item_sack_ex"],
                    "numberToSelect": 2,
                    "minimumToSelect": 2,
                    "forced": True,
                }
            ]
        },
        forced=True,
        kind="AssignBattleDamange",
        prompt="tuber.canis.actions.VagabondActions.VagabondDamageActionSelections",
    )
    _, msg, matched = translate_request_with_meta(req, s, root, seat=3, plan=[])
    assert matched is False
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["item_sack_ex", "item_boot_rd"]


def test_oracle_session_uses_find_decision_for_vagabond_damage() -> None:
    # P0: su VagabondDamageActionSelections lo specchio è fermo durante BattleFight; il ponte usa
    # `mirror.find_decision` con i dadi reali per interrogare la rete neurale
    s, root = _base_state()
    s["item_torch"] = FakeEntity("TuberItem", "p3", {500005: "Torch", 500013: []}, [])
    s["item_boot_rd"] = FakeEntity("TuberItem", "p3", {500005: "Boot", 500013: []}, [])
    s["vb_pawn"] = FakeEntity("Pawn", "c3", {500011: "Vagabond", 500009: "Pawn"}, [])

    class DamageMirror(ScriptedMirror):
        def __init__(self) -> None:
            super().__init__(None)
            self.calls: list[tuple[int, str, list[list[int]], int | None, int | None]] = []

        def find_decision(
            self,
            seat: int,
            step_prefix: str = "",
            extra_dice: list[list[int]] | None = None,
            clearing_hint: int | None = None,
            hits_hint: int | None = None,
        ) -> Any:
            self.calls.append((seat, step_prefix, list(extra_dice or []), clearing_hint, hits_hint))
            return ScriptedGame(["item:Boot:ready"], [0], seat)

    mirror = DamageMirror()
    session = OracleSession(policy_fn=lambda g: 0)
    session.state, session.root = s, root
    session.faction_to_seat = {"MarquiseDeCat": 0, "EyrieDynasties": 1, "WoodlandAlliance": 2, "Vagabond": 3}
    session.mirror = mirror
    session.pending_dice = [[2, 1]]
    req = _swtr(
        {
            "p3": [
                {
                    "validTargets": ["item_torch", "item_boot_rd"],
                    "numberToSelect": 1,
                    "minimumToSelect": 1,
                    "forced": True,
                }
            ]
        },
        forced=True,
        kind="AssignBattleDamange",
        prompt="tuber.canis.actions.VagabondActions.VagabondDamageActionSelections",
    )
    _, msg = session.decide(req, seat=3)
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["item_boot_rd"]
    assert session.policy_matches == 1 and session.fallbacks == 0
    assert mirror.calls == [(3, "VagabondDamage", [[2, 1]], 3, 1)]


def test_oracle_session_uses_find_decision_for_the_pieces_removed_in_battle() -> None:
    # Law 4.3.6: oltre i guerrieri chi subisce i colpi sceglie quali edifici e segnalini perdere.
    # Il gioco lo chiede con lo stesso `AssignBattleDamange` dei danni al Vagabondo, mentre lo
    # specchio è ancora prima dei dadi: il ponte cerca `Step::RemovePieces` nella radura dei bersagli
    s, root = _base_state()
    s["keep_0"] = FakeEntity("Keep", "c0", {500009: "Building", 500008: "Keep", 500011: "MarquiseDeCat"})

    class PiecesMirror(ScriptedMirror):
        def __init__(self) -> None:
            super().__init__(ScriptedGame(["button:Battle"], [0], seat=1))  # tocca all'Eyrie
            self.calls: list[tuple[int, str, list[list[int]], int | None, int | None]] = []

        def find_decision(
            self,
            seat: int,
            step_prefix: str = "",
            extra_dice: list[list[int]] | None = None,
            clearing_hint: int | None = None,
            hits_hint: int | None = None,
        ) -> Any:
            self.calls.append((seat, step_prefix, list(extra_dice or []), clearing_hint, hits_hint))
            return ScriptedGame(["piece:Keep", "piece:Sawmill"], [1], seat)

    mirror = PiecesMirror()
    session = OracleSession(policy_fn=lambda g: g.script[g.pos])
    session.state, session.root, session.mirror = s, root, mirror  # type: ignore[assignment]
    session.sync_to_current = lambda: True  # type: ignore[method-assign]
    session.pending_dice = [[2, 0]]
    req = _swtr(
        {"p0": [{"validTargets": ["keep_0", "saw_0"], "numberToSelect": 1, "minimumToSelect": 1, "forced": True}]},
        forced=True,
        kind="AssignBattleDamange",
        prompt="tuber.canis.entities.PlayableClasses.ChoosePiecesToRemove",
    )
    _, msg = session.decide(req, seat=0)
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["saw_0"]
    assert (session.policy_matches, session.fallbacks) == (1, 0)
    assert mirror.calls == [(0, "RemovePieces", [[2, 0]], 0, None)]


@pytest.mark.parametrize(
    ("ability", "card"),
    [("SappersAbility", "card:bird_sappers"), ("BrutalTacticsAbility", "card:bird_brutaltactics"),
     ("ArmorersAbility", "card:bird_armorers")],
)
def test_translate_plays_the_battle_card_the_policy_chose(ability: str, card: str) -> None:
    # Law 4.3.4: Genieri, Tattiche brutali e Armerie si offrono come abilità nelle carte di
    # interruzione; il piano del motore le nomina con l'id della carta di `data/cards/base.json`
    s, root = _base_state()
    s["ab_card"] = FakeEntity(ability, "p0", {})
    req = _swtr({"ab_card": []}, kind="PlayInterrupt", prompt="tuber.canis.actions.BattleActions.ChooseInterruptCards")
    _, msg, matched = translate_request_with_meta(req, s, root, seat=0, plan=[card, "pass"])
    assert (msg["selection"]["entityID"], matched) == ("ab_card", True)


def _marquise_menu() -> dict[str, Any]:
    return _swtr(
        {
            "ab_MarchAbility": [{"validTargets": ["w_mar_3"], "numberToSelect": 1, "minimumToSelect": 1}],
            "ab_BuildAbility": [{"validTargets": ["c0", "c2"], "numberToSelect": 1, "minimumToSelect": 1}],
        },
        kind="BasicEntityList",
        prompt="tuber.canis.actions.MarquiseDeCatActions.MarquiseDeCatChoicePhase",
    )


def test_translate_ends_daylight_after_a_choice_the_game_makes_alone() -> None:
    # Law 6.5.3: il motore chiede da quale radura prendere il legno, il gioco lo sceglie da solo e
    # torna al menu: dopo quella voce il piano chiude il Giorno, quindi passare è la sua mossa
    s, root = _base_state()
    kind, msg, matched = translate_request_with_meta(
        _marquise_menu(), s, root, seat=0, plan=["clearing:5", "button:EndDaylight"]
    )
    assert ("selection" not in msg, matched) == (True, True)
    # senza la chiusura nel piano il passo resta un ripiego
    _, msg, matched = translate_request_with_meta(_marquise_menu(), s, root, seat=0, plan=["clearing:5"])
    assert ("selection" not in msg, matched) == (True, False)


def test_translate_skips_the_daylight_activations_the_policy_does_not_use() -> None:
    # Nel motore Dominio e azioni stanno in un solo menu del Giorno, nel gioco le attivazioni
    # (Dominio) vengono prima, in una richiesta a parte: se il piano parte da un'azione del menu
    # successivo, passare le attivazioni è la mossa della rete
    s, root = _base_state()
    s["ab_dom"] = FakeEntity("ActivateDominanceAbility", "p0", {})
    req = _swtr({"ab_dom": []}, prompt="tuber.canis.actions.DaylightActivations")
    _, msg, matched = translate_request_with_meta(req, s, root, seat=0, plan=["button:Build", "clearing:5"])
    assert ("selection" not in msg, matched) == (True, True)
    _, msg, matched = translate_request_with_meta(req, s, root, seat=0, plan=["button:ActivateDominance"])
    assert (msg["selection"]["entityID"], matched) == ("ab_dom", True)
    # nel menu delle azioni invece passare chiude il Giorno: un'azione non offerta resta un ripiego
    _, msg, matched = translate_request_with_meta(_marquise_menu(), s, root, seat=0, plan=["button:Craft"])
    assert ("selection" not in msg, matched) == (True, False)


def test_translate_refresh_completes_the_set_in_the_engine_order() -> None:
    # Law 9.4.1: il motore fa scegliere il primo oggetto e scopre da solo i successivi nel suo ordine
    # (tipo, poi stato): il piano nomina solo il martello, gli altri due sono Spada e Torcia
    s, root = _base_state()
    for name, item in (("i_boot", "Boot"), ("i_ham", "Hammer"), ("i_sword", "Sword"), ("i_torch", "Torch"), ("i_xbow", "Crossbow")):
        s[name] = FakeEntity("TuberItem", "p3", {500005: item, 500013: ["Exhausted"]})
    req = _swtr(
        {"p3": [{"validTargets": ["i_boot", "i_torch", "i_ham", "i_sword", "i_xbow"], "numberToSelect": 3,
                 "minimumToSelect": -1, "forced": True}]},
        forced=True,
        kind="RefreshChoice",
        prompt="tuber.canis.actions.VagabondActions.VagabondBirdsongActionRefresh",
    )
    _, msg, matched = translate_request_with_meta(req, s, root, seat=3, plan=["item:Hammer:exhausted", "clearing:2"])
    assert (msg["selection"]["targetResponses"][0]["entityList"], matched) == (["i_ham", "i_sword", "i_torch"], True)


def test_refresh_order_is_the_engine_item_order() -> None:
    # l'ordine del Refresh nel motore (`vagabond::slot_index`) è quello delle azioni `item:`
    game = root_rs.Game((DATA / "maps/fall.json").read_text(), (DATA / "cards/base.json").read_text(),
                        ["marquise", "vagabond"], 0, True)
    plain = [n.split(":")[1:] for n in game.action_names if n.startswith("item:") and not n.endswith(":ruin")]
    assert [(i.lower(), st) for i, st in plain] == [(i, st) for i in REFRESH_ITEM_ORDER for st in REFRESH_STATE_ORDER]


@dataclass
class InterruptedGame:
    """Specchio fermo sulla scelta facoltativa di `other` (es. Ospedali da campo, Law 6.2.3) che il
    gioco ha già rifiutato senza cambi visibili: dopo `pass` decide `seat` col suo copione."""

    names: list[str]
    other: int
    seat: int
    script: list[int]
    declined: bool = False
    pos: int = 0
    winner: Any = None
    is_chance: bool = False

    @property
    def action_names(self) -> list[str]:
        return self.names

    @property
    def decider(self) -> int | None:
        if not self.declined:
            return self.other
        return self.seat if self.pos < len(self.script) else None

    def action_mask(self) -> Any:
        import numpy as np

        mask = np.zeros(len(self.names), dtype=np.uint8)
        if not self.declined:
            mask[[self.names.index("pass"), self.names.index("card:fox_anvil")]] = 1
        elif self.pos < len(self.script):
            mask[self.script[self.pos]] = 1
        return mask

    def clone(self) -> InterruptedGame:
        return InterruptedGame(self.names, self.other, self.seat, self.script, self.declined, self.pos)

    def step(self, idx: int) -> None:
        if not self.declined:
            assert self.names[idx] == "pass"
            self.declined = True
        else:
            assert idx == self.script[self.pos]
            self.pos += 1


def test_session_declines_the_optional_choice_the_game_already_skipped() -> None:
    # Il gioco chiede al Vagabondo la prossima azione del Giorno, ma lo specchio aspetta ancora la
    # Marchesa sugli Ospedali da campo (rifiutarli non cambia nulla di visibile): senza rifiutarli su
    # un clone il piano è vuoto e il ripiego passa, chiudendo il Giorno del Vagabondo
    s, root = _base_state()
    names = ["pass", "card:fox_anvil", "button:Explore"]
    game = InterruptedGame(names, other=0, seat=3, script=[2])
    session = OracleSession(policy_fn=lambda g: g.script[g.pos])
    session.state, session.root, session.mirror = s, root, ScriptedMirror(game)  # type: ignore[arg-type]
    session.sync_to_current = lambda: True  # type: ignore[method-assign]
    req = _swtr({"ab_VagabondExploreAbility": []}, kind="VagabondDaylight", prompt="tuber.canis.actions.VagabondActions.DaylightChoice")
    _, msg = session.decide(req, seat=3)
    assert msg["selection"]["entityID"] == "ab_VagabondExploreAbility"
    assert (session.policy_matches, session.fallbacks) == (1, 0)
    assert not game.declined  # lo specchio non cambia


def test_translate_crafts_the_card_the_policy_chose() -> None:
    # Law 4.1: nel gioco ogni carta fabbricabile ha la sua `CardCraftAbility` (figlia della carta);
    # il piano nomina la carta subito dopo `Craft`, o da sola se il motore ha già aperto la scelta
    s, root = _base_state()
    for card in ("cobbler", "tea"):
        s[f"pl_{card}"] = FakeEntity("Playable", "p1", {10020: f"bunny_{'cobbler' if card == 'cobbler' else 'roottea'}"})
        s[f"abs_{card}"] = FakeEntity("Abilities", f"pl_{card}", {})
        s[f"craft_{card}"] = FakeEntity("CardCraftAbility", f"abs_{card}", {})
    req = _swtr({"craft_cobbler": [], "craft_tea": []}, prompt="tuber.canis.actions.DaylightActivations")
    for plan in (["button:Craft", "card:bunny_roottea"], ["card:bunny_roottea", "button:ResolveDecree"]):
        _, msg, matched = translate_request_with_meta(req, s, root, seat=1, plan=plan)
        assert (msg["selection"]["entityID"], matched) == ("craft_tea", True)


def test_translate_confirms_the_decree_once_the_plan_is_in_daylight() -> None:
    # Law 7.4.2: dopo le carte aggiunte al Decreto il gioco chiede ancora (facoltativo, le carte
    # aggiunte con la mano come bersaglio); se il piano è già al Giorno, passare è la sua mossa
    s, root = _base_state()
    req = _swtr(
        {"card_fox": [{"validTargets": ["p1"], "numberToSelect": 1, "minimumToSelect": 1}]},
        kind="EyrieAddToDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.ChooseDecrees",
    )
    _, msg, matched = translate_request_with_meta(req, s, root, seat=1, plan=["button:Craft", "card:mouse_crossbow"])
    assert ("selection" not in msg, matched) == (True, True)
    _, msg, matched = translate_request_with_meta(req, s, root, seat=1, plan=["suit:Fox"])
    assert ("selection" not in msg, matched) == (True, False)


def test_translate_mountain_closed_path_matches_open_path_and_card() -> None:
    # Law M.4.3: su Montagna `TrailblazingAbility` usa l'entità `ClosedPath` come chiave
    # (estremi in `attrs[500181]`) e le carte in mano come `validTargets`
    s, root = _base_state()
    s["board"].attrs[500189] = "Mountain"
    s["cp_1_4"] = FakeEntity("ClosedPath", "board", {500181: ["c1", "c4"]})
    s["cp_1_2"] = FakeEntity("ClosedPath", "board", {500181: ["c1", "c2"]})
    s["dec_card_fox"] = FakeEntity("Playable", "dec_mov", {10020: "fox_anvil", 500001: "Fox"})
    ti_cards = [
        {
            "validTargets": ["card_fox", "card_bird"],
            "numberToSelect": 1,
            "minimumToSelect": 1,
            "forced": True,
            "targetPrompt": {"id": "tuber.canis.abilities.TrailblazingAbility"},
        }
    ]
    # 1. Menu Marchesa con due sentieri chiusi + Build: ordine radure invertito (4,1 == 1,4)
    req_menu = _swtr(
        {
            "cp_1_2": ti_cards,
            "cp_1_4": ti_cards,
            "ab_BuildAbility": [{"validTargets": ["c0", "c2"], "numberToSelect": 1, "minimumToSelect": 1}],
        },
        kind="BasicEntityList",
        prompt="tuber.canis.actions.MarquiseDeCatActions.MarquiseDeCatChoicePhase",
    )
    _, msg, matched = translate_request_with_meta(
        req_menu, s, root, seat=0, plan=["button:OpenPath", "clearing:4", "clearing:1", "card:bird_armorers"]
    )
    assert matched is True
    assert msg["selection"]["entityID"] == "cp_1_4"
    assert msg["selection"]["targetResponses"][0]["entityList"] == ["card_bird"]

    # Se la policy sceglie Build invece di OpenPath, ignora i ClosedPath e sceglie BuildAbility
    _, msg_b, matched_b = translate_request_with_meta(
        req_menu, s, root, seat=0, plan=["button:Build", "clearing:2"]
    )
    assert matched_b is True
    assert msg_b["selection"]["entityID"] == "ab_BuildAbility"

    # 2. DaylightActivations con solo ClosedPath: se la policy fa un'azione successiva passa fedelmente
    req_act = _swtr({"cp_1_4": ti_cards}, prompt="tuber.canis.actions.DaylightActivations")
    _, msg_a, matched_a = translate_request_with_meta(req_act, s, root, seat=0, plan=["button:March", "clearing:0"])
    assert ("selection" not in msg_a, matched_a) == (True, True)

    # 3. EyrieResolveDecree con ClosedPath + carta del Decreto (Law M.4.3 tra le carte del Decreto)
    req_dec = _swtr(
        {"cp_1_4": ti_cards, "dec_card_fox": []},
        kind="EyrieResolveDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction_Move",
    )
    _, msg_d1, matched_d1 = translate_request_with_meta(
        req_dec, s, root, seat=1, plan=["button:OpenPath", "clearing:1", "clearing:4", "card:fox_anvil"]
    )
    assert matched_d1 is True
    assert msg_d1["selection"]["entityID"] == "cp_1_4"
    assert msg_d1["selection"]["targetResponses"][0]["entityList"] == ["card_fox"]

    _, msg_d2, matched_d2 = translate_request_with_meta(
        req_dec, s, root, seat=1, plan=["suit:Fox", "clearing:0", "clearing:1"]
    )
    assert matched_d2 is True
    assert msg_d2["selection"]["entityID"] == "dec_card_fox"

    # 4. EyrieResolveDecree a fine colonna con solo ClosedPath facoltativo: passa fedelmente
    req_dec_only = _swtr(
        {"cp_1_4": ti_cards},
        kind="EyrieResolveDecree",
        prompt="tuber.canis.actions.EyrieDynastiesActions.EyrieDynastiesDaylightAction_Move",
    )
    _, msg_d3, matched_d3 = translate_request_with_meta(
        req_dec_only, s, root, seat=1, plan=["suit:Rabbit", "clearing:3"]
    )
    assert ("selection" not in msg_d3, matched_d3) == (True, True)
    assert "build.turmoil.noRoosts" in SKIP_SYNC_PROMPTS


def test_eval_oracle_load_map_templates_supports_all_four_maps() -> None:
    eo = _eval_oracle()
    assert eo.VALID_MAPS == ("fall", "winter", "lake", "mountain")
    for map_name in eo.VALID_MAPS:
        templates = eo.load_map_templates(map_name)
        assert len(templates) == 9, f"{map_name}: attesi 9 template (1 per personaggio Vagabondo)"
        expected_title = map_name.capitalize()
        chars = set()
        for t in templates:
            data = json.loads(t.read_text(encoding="utf-8"))
            assert data["ChosenMap"] == expected_title
            assert data["options"]["ChosenMap"] == expected_title
            vag = next(p for p in data["TuberPlayers"] if p["Faction"] == "Vagabond")
            chars.add(vag["StartingCharacter"])
        assert len(chars) == 9
    with pytest.raises(ValueError, match="mappa sconosciuta"):
        eo.load_map_templates("atlantis")


def test_eval_oracle_summary_and_html_include_map_name() -> None:
    eo = _eval_oracle()
    rows = [
        {
            "level": "medium", "faction": "Marquise", "seat": 0, "seed": 1, "winner": "Marquise",
            "won": True, "did_win": True, "stalled": False, "seconds": 5.0,
            "decisions": 10, "policy_matches": 10, "fallbacks": 0, "sync_errors": 0,
            "replay_ok": True, "replay_truncated": False, "replay_error": None,
        }
    ]
    summary = eo.summarize_results(rows, "best.pt", ["medium"], map_name="lake")
    assert summary["map"] == "lake"
    page = eo.render_html(summary, rows)
    assert "lake" in page.lower()


def test_oracle_session_ignores_stale_exhausted_flag_on_rebuilt_crafter() -> None:
    # Law 4.1.1 (T4.10): anche nello specchio live un pezzo di crafting rientrato dalla riserva
    # con `500013 = ["Exhausted"]` stantio non deve risultare usato in `crafters_used`, senza
    # alterare lo stato grezzo delle entità
    from oracle_replay import Entity

    s = {
        "root": Entity("TuberPlaymat", None, children=["board", "deck", "disc", "items", "cat"]),
        "board": Entity("Board", "root", {500189: "Fall"}, ["c0"]),
        "c0": Entity("BoardNode_0", "board", {500000: "Clearing", 500001: "Fox", 500002: "0"}, ["ws"]),
        "ws": Entity("Workshop", "c0", {500009: "Building", 500008: "Workshop", 500011: "MarquiseDeCat"}),
        "deck": Entity("Deck", "root"),
        "disc": Entity("Discard", "root"),
        "items": Entity("ItemArea", "root"),
        "cat": Entity("MarquiseDeCatPlayer", "root", {500011: "MarquiseDeCat", 500017: 0},
                      ["hand", "pitems", "persist", "supply"]),
        "hand": Entity("Hand", "cat"),
        "pitems": Entity("ItemArea", "cat"),
        "persist": Entity("PersistentArea", "cat"),
        "supply": Entity("WorkshopSupply", "cat"),
    }
    session = OracleSession(policy_fn=lambda g: 0)
    session.state = s
    session.root = "root"
    session.game_id = "g1"
    session.factions = ["Marquise"]

    session.feed_message({"name": "AttributeModified", "value": {"gameID": "g1", "entityID": "ws", "attribute": {"name": 500013, "value": ["Exhausted"]}}})
    assert session._current_projection()["crafters_used"] == [[1, 0, 0]]

    # Distrutta e spostata in riserva conservando `Exhausted`
    session.feed_message({"name": "EntityMoved", "value": {"gameID": "g1", "entityID": "ws", "sourceID": "c0", "destinationID": "supply", "positionInParent": 0}})
    assert session._current_projection()["crafters_used"] == [[0, 0, 0]]

    # Ricostruita in mappa con il flag stantio ancora presente: raw state intatto, proiezione 0
    session.feed_message({"name": "EntityMoved", "value": {"gameID": "g1", "entityID": "ws", "sourceID": "supply", "destinationID": "c0", "positionInParent": 0}})
    assert session.state["ws"].attrs[500013] == ["Exhausted"]
    assert session._current_projection()["crafters_used"] == [[0, 0, 0]]

    # Esaurita davvero di nuovo in mappa -> torna a 1
    session.feed_message({"name": "AttributeModified", "value": {"gameID": "g1", "entityID": "ws", "attribute": {"name": 500013, "value": ["Exhausted"]}}})
    assert session._current_projection()["crafters_used"] == [[1, 0, 0]]

    # Fine turno: pulita -> 0
    session.feed_message({"name": "AttributeModified", "value": {"gameID": "g1", "entityID": "ws", "attribute": {"name": 500013, "value": []}}})
    assert session._current_projection()["crafters_used"] == [[0, 0, 0]]
