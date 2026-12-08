"""Test del convertitore log dell'oracolo → replay del motore (tools/oracle/oracle_to_replay.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "oracle"))
from oracle_replay import Entity  # noqa: E402
from oracle_to_replay import canonical_items, convert, project, suits  # noqa: E402
from replay_corpus import replay_log  # noqa: E402

LOG = Path(__file__).resolve().parents[2] / "extracted/oracle_logs/a3fedc4c-23fe-461c-82f9-9d0df39efdd9.jsonl"


def tiny_table():
    """Tavolo con una radura, un giocatore Marquise e una carta in mano."""
    e = {
        "root": Entity("TuberPlaymat", None, children=["board", "deck", "disc", "items", "cat"]),
        "board": Entity("Board", "root", children=["c0"]),
        "c0": Entity("BoardNode_0", "board", {500000: "Clearing", 500002: "0"}, ["w", "saw", "wood", "ruin"]),
        "w": Entity("Warrior", "c0", {500009: "Warrior", 500011: "MarquiseDeCat"}),
        "saw": Entity("Sawmill", "c0", {500009: "Building", 500008: "Sawmill", 500011: "MarquiseDeCat"}),
        "wood": Entity("Wood", "c0", {500009: "Token", 500010: "Wood", 500011: "MarquiseDeCat"}),
        "ruin": Entity("Ruin", "c0", {500009: "Building", 500008: "Ruin"}),
        "deck": Entity("Deck", "root", children=["k2", "k1"]),
        "k1": Entity("Playable", "deck", {10020: "fox_anvil"}),
        "k2": Entity("Playable", "deck", {10020: "bird_ambush"}),
        "disc": Entity("Discard", "root"),
        "items": Entity("ItemArea", "root", children=["it"]),
        "it": Entity("TuberItem", "items", {500005: "GoldStack"}),
        "cat": Entity("MarquiseDeCatPlayer", "root", {500011: "MarquiseDeCat", 500017: 3},
                      ["hand", "pitems", "persist"]),
        "hand": Entity("Hand", "cat", children=["h"]),
        "h": Entity("Playable", "hand", {10020: "mouse_sword"}),
        "pitems": Entity("ItemArea", "cat"),
        "persist": Entity("PersistentArea", "cat"),
    }
    return e


def test_projection_of_a_tiny_table():
    p = project(tiny_table(), "root")
    assert p["vp"] == [3]
    assert p["hands"] == [["mouse_sword"]]
    assert p["board"] == [{"warriors": [1], "buildings": [["Sawmill", 0]], "tokens": [["Wood", 0]], "ruin": True}]
    assert p["deck"] == ["bird_ambush", "fox_anvil"]  # ordine di pesca, non ordinato
    assert p["items"] == ["goldstack"]
    assert p["eyrie"] == [None]


def test_map_pieces_and_suits_are_projected():
    # Law M.4.2: segnalino di sentiero chiuso fra due radure; Law M.3.5: il Traghetto in una radura
    e = tiny_table()
    e["board"].children += ["c1", "cp", "opened"]
    e["c0"].attrs[500001] = "Fox"
    e["c1"] = Entity("BoardNode_1", "board", {500000: "Clearing", 500001: "Mouse", 500002: "1"}, ["ferry"])
    e["ferry"] = Entity("Ferry", "c1")
    e["cp"] = Entity("ClosedPath", "board", {500181: ["c1", "c0"]})
    e["opened"] = Entity("ClosedPath", "board", {500181: []})  # tolto (Law M.4.3)
    p = project(e, "root")
    assert p["closed_paths"] == [[0, 1]] and p["ferry"] == 1
    assert p["board"][1] == {"warriors": [0], "buildings": [], "tokens": [], "ruin": False}
    assert suits(e, "root") == ["fox", "mouse"]
    assert project(tiny_table(), "root")["closed_paths"] == [] and project(tiny_table(), "root")["ferry"] is None


def test_alliance_pieces_supporters_and_officers_are_projected():
    # Law 8.2.3-8.2.4: base del seme della radura, simpatia; sostenitori e ufficiali
    e = tiny_table()
    e["root"].children.append("wa")
    e["c0"].children += ["base", "sym"]
    e["base"] = Entity("Base", "c0", {500009: "Building", 500008: "Base", 500001: "Fox", 500011: "WoodlandAlliance"})
    e["sym"] = Entity("Sympathy", "c0", {500009: "Token", 500010: "Sympathy", 500011: "WoodlandAlliance"})
    e["wa"] = Entity("WoodlandAlliancePlayer", "root", {500011: "WoodlandAlliance", 500017: 1},
                     ["wahand", "waitems", "wapersist", "sup", "off"])
    e["wahand"] = Entity("Hand", "wa")
    e["waitems"] = Entity("ItemArea", "wa")
    e["wapersist"] = Entity("PersistentArea", "wa")
    e["sup"] = Entity("Supporters", "wa", children=["s1", "s2"])
    e["s1"] = Entity("Playable", "sup", {10020: "mouse_ambush"})
    e["s2"] = Entity("Playable", "sup", {10020: "bird_armorers"})
    e["off"] = Entity("OfficerPile", "wa", children=["o1"])
    e["o1"] = Entity("Warrior", "off", {500009: "Warrior", 500011: "WoodlandAlliance"})
    p = project(e, "root")
    assert p["board"][0]["buildings"] == [["Base(Fox)", 1], ["Sawmill", 0]]
    assert p["board"][0]["tokens"] == [["Sympathy", 1], ["Wood", 0]]
    assert p["alliance"] == [None, {"supporters": ["bird_armorers", "mouse_ambush"], "officers": 1}]
    assert p["eyrie"] == [None, None]


def vagabond_table():
    """Il tavolo piccolo con un Vagabondo (il Ladro) in una foresta."""
    e = tiny_table()
    e["root"].children += ["vb", "forest", "avail", "qdeck"]
    e["board"].children.append("forest")
    e["forest"] = Entity("BoardNode_12", "board", {500000: "Forest", 500002: "12"}, ["pawn"])
    e["pawn"] = Entity("Vagabond", "forest", {500009: "Pawn", 500011: "Vagabond"})
    e["avail"] = Entity("AvailableQuests", "root", children=["q1"])
    e["q1"] = Entity("Playable", "avail", {10020: "fox_quest_errand"})
    e["qdeck"] = Entity("QuestsDeck", "root")
    e["vb"] = Entity("VagabondPlayer", "root", {500011: "Vagabond", 500017: 2},
                     ["vhand", "vitems", "vpersist", "tokens", "satchel", "tea", "active", "done"])
    e["vhand"] = Entity("Hand", "vb")
    e["vitems"] = Entity("ItemArea", "vb")
    e["vpersist"] = Entity("PersistentArea", "vb")
    e["tokens"] = Entity("TokensArea", "vb", children=["rel"])
    e["rel"] = Entity("RelationshipMarker", "tokens", {500033: 3, 500011: "MarquiseDeCat"})
    e["satchel"] = Entity("Satchel", "vb", children=["i1", "i2", "i3"])
    e["i1"] = Entity("TuberItem", "satchel", {500005: "Torch", 500013: ["Exhausted"]})
    e["i2"] = Entity("TuberItem", "satchel", {500005: "Sword", 500013: ["Exhausted", "Damaged"]})
    e["i3"] = Entity("TuberItem", "satchel", {500005: "Boot", 500013: ["Damaged"]})
    e["tea"] = Entity("TeaArea", "vb", children=["i4"])
    e["i4"] = Entity("TuberItem", "tea", {500005: "TeaPot", 500013: []})
    e["active"] = Entity("ActiveCardArea", "vb", children=["ch"])
    e["ch"] = Entity("Playable", "active", {10020: "Thief"})
    e["done"] = Entity("QuestDiscard", "vb", children=["q2"])
    e["q2"] = Entity("Playable", "done", {10020: "bunny_quest_errand"})
    return e


def test_vagabond_pawn_items_relationships_and_quests_are_projected():
    # Law 9.2.5-9.2.9: personaggio, pedina (in una foresta: nodo 12+), oggetti per tipo e stato,
    # relazioni (0-3 sul tracciato), missioni scoperte e completate
    p = project(vagabond_table(), "root")
    assert p["vagabond"] == [None, {
        "character": "Thief",
        "pawn": 12,
        "items": ["boot:damaged", "sword:damaged:exhausted", "teapot", "torch:exhausted"],
        "relationships": [2, None],  # nel gioco 3: la casella Indifferente vale 1
        "quests": ["fox_quest_errand"],
        "completed": ["bunny_quest_errand"],
        "coalition": None,
    }]
    # la pedina non è un pezzo della radura
    assert p["board"][0]["warriors"] == [1, 0]
    assert project(tiny_table(), "root")["vagabond"] == [None]


def test_coalition_partner_is_projected_and_its_dominance_is_not_persistent():
    # Law 9.2.8: il gioco mette la carta Dominio fra gli effetti persistenti del Vagabondo e il
    # partner nell'attributo 500030; Law 3.3.1: una carta Dominio non si fabbrica
    e = vagabond_table()
    e["vb"].attrs[500030] = "MarquiseDeCat"
    e["vpersist"].children.append("dom")
    e["dom"] = Entity("Playable", "vpersist", {10020: "bird_dominance"})
    p = project(e, "root")
    assert p["vagabond"][1]["coalition"] == 0
    assert p["persistent"] == [[], []]
    assert p["dominance"] == [None, "bird_dominance"]


def test_discarded_dominance_cards_are_available():
    # Law 3.3.3: le carte Dominio scartate restano vicino alla mappa (DominanceArea)
    e = tiny_table()
    assert project(e, "root")["available_dominance"] == []
    e["root"].children.append("doms")
    e["doms"] = Entity("DominanceArea", "root", children=["d1"])
    e["d1"] = Entity("Playable", "doms", {10020: "mouse_dominance"})
    assert project(e, "root")["available_dominance"] == ["mouse_dominance"]


def test_hostile_relationship_is_minus_one():
    # Law 9.2.9.III: la casella Ostile vale 0 nel gioco
    e = vagabond_table()
    e["rel"].attrs[500033] = 0
    assert project(e, "root")["vagabond"][1]["relationships"] == [-1, None]


def test_rebuilt_crafter_with_stale_exhausted_flag_is_not_counted_as_used(tmp_path: Path):
    # Law 4.1.1 (T4.10, log 25b2a0ba): il gioco digitale pulisce `500013` a fine turno solo sui
    # pezzi in mappa. Un Posatoio/Officina/Simpatia usato per fabbricare, distrutto nello stesso
    # turno e ricostruito in seguito rientra sulla mappa ancora con `500013 = ["Exhausted"]`:
    # quel flag stantio non va contato in `crafters_used` finché il pezzo non viene esaurito
    # di nuovo sulla mappa
    import json

    def node(eid: str, name: str, attrs: dict[int, object] | None = None, children: list[dict] | None = None) -> dict:
        return {
            "entityID": eid,
            "entityName": name,
            "attributes": [{"name": k, "value": v} for k, v in (attrs or {}).items()],
            "children": children or [],
        }

    initial = node("root", "TuberPlaymat", {}, [
        node("board", "Board", {500189: "Fall"}, [
            node("c0", "BoardNode_0", {500000: "Clearing", 500001: "Mouse", 500002: "0"}, [
                node("r1", "Roost", {500009: "Building", 500008: "Roost", 500011: "EyrieDynasties"}),
            ]),
        ]),
        node("deck", "Deck"),
        node("disc", "Discard"),
        node("items", "ItemArea"),
        node("eyrie", "EyrieDynastiesPlayer", {500011: "EyrieDynasties", 500017: 0}, [
            node("hand", "Hand"),
            node("pitems", "ItemArea"),
            node("persist", "PersistentArea"),
            node("active", "ActiveLeader"),
            node("ldeck", "Deck"),
            node("dec_r", "RecruitDecree"),
            node("dec_m", "MoveDecree"),
            node("dec_b", "BattleDecree"),
            node("dec_u", "BuildDecree"),
            node("supply", "RoostSupply"),
        ]),
    ])

    def req_row(seq: int) -> dict:
        return {"seq": seq, "request": {"value": {"prompt": {"id": "step"}, "attributes": []}}}

    def msg_row(seq: int, name: str, value: dict) -> dict:
        return {"seq": seq, "to": "", "msg": {"name": name, "value": value}}

    rows = [
        msg_row(1, "SerializedGameState", {"entities": initial}),
        # Turno 1: r1 viene esaurito in mappa -> crafters_used mouse = 1
        msg_row(2, "AttributeModified", {"entityID": "r1", "attribute": {"name": 500013, "value": ["Exhausted"]}}),
        req_row(3),
        # Turno 1: r1 viene distrutto (torna in riserva conservando 500013 = ["Exhausted"])
        msg_row(4, "EntityMoved", {"entityID": "r1", "sourceID": "c0", "destinationID": "supply", "positionInParent": 0}),
        req_row(5),
        # Turno 2: r1 viene ricostruito in c0 con il vecchio flag stantio -> NON conta come usato
        msg_row(6, "EntityMoved", {"entityID": "r1", "sourceID": "supply", "destinationID": "c0", "positionInParent": 0}),
        req_row(7),
        # Se poi viene davvero esaurito in mappa, torna a contare come usato
        msg_row(8, "AttributeModified", {"entityID": "r1", "attribute": {"name": 500013, "value": ["Exhausted"]}}),
        req_row(9),
        # Fine turno: il gioco pulisce 500013 = [] -> torna a 0
        msg_row(10, "AttributeModified", {"entityID": "r1", "attribute": {"name": 500013, "value": []}}),
        req_row(11),
    ]
    log_path = tmp_path / "stale_crafter.jsonl"
    log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    replay = convert(log_path)
    by_seq = {cp["seq"]: cp["state"]["crafters_used"] for cp in replay["checkpoints"]}
    assert by_seq[3] == [[0, 0, 1]]
    assert by_seq[5] == [[0, 0, 0]]
    assert by_seq[7] == [[0, 0, 0]]
    assert by_seq[9] == [[0, 0, 1]]
    assert by_seq[11] == [[0, 0, 0]]


@pytest.mark.skipif(not LOG.exists(), reason="log dell'oracolo solo in locale")
def test_converts_a_logged_game():
    r = convert(LOG)
    assert r["map"] == "fall" and r["factions"] == ["Eyrie", "Marquise"]
    assert len(r["deck"]) == 50  # due giocatori: senza le carte Dominio
    assert r["winner"] == 0  # l'Eyrie a 32 punti
    assert len(r["checkpoints"]) > 100
    # punti di controllo consecutivi tutti diversi (i doppioni non servono alla ricerca)
    states = [c["state"] for c in r["checkpoints"]]
    assert all(a != b for a, b in zip(states, states[1:]))


LOGS = LOG.parent


@pytest.mark.skipif(not (LOGS / "e88f43c1-1703-407e-bd5a-afdbb3baa6d5.jsonl").exists(), reason="log solo in locale")
def test_refill_order_comes_from_the_draws():
    # il gioco mette le carte nel mazzo in posizioni 0, 1, ... ma pesca la 18ª
    r = convert(LOGS / "e88f43c1-1703-407e-bd5a-afdbb3baa6d5.jsonl")
    assert r["truncated"] is None
    (refill,) = r["refills"]
    assert len(refill) == 37 and refill[0] == "bunny_roottea"


@pytest.mark.skipif(not (LOGS / "7b5e0475-ea81-45b9-b65d-9f990a6a82e5.jsonl").exists(), reason="log solo in locale")
def test_eyrie_cancel_on_a_decree_move_truncates():
    r = convert(LOGS / "7b5e0475-ea81-45b9-b65d-9f990a6a82e5.jsonl")
    assert r["truncated"]["seq"] == 10086
    assert all(c["seq"] <= 10086 for c in r["checkpoints"])


@pytest.mark.skipif(not (LOGS / "66f03ab2-a89e-4292-b058-b8fe00eb5e4f.jsonl").exists(), reason="log solo in locale")
def test_late_refill_with_other_discards_is_kept():
    # Law 2.1: il gioco rimescola alla pesca successiva, con gli scarti di quel momento; il
    # motore del replay fa lo stesso (`delayed_refill`), quindi non si tronca più (T4.7)
    r = convert(LOGS / "66f03ab2-a89e-4292-b058-b8fe00eb5e4f.jsonl")
    assert r["truncated"] is None or "Law 2.1" not in r["truncated"]["reason"]
    assert r["refills"] and any(c["seq"] > 24816 for c in r["checkpoints"])


VAGABOND_LOG = LOG.parent.parent / "oracle_logs_vagabond/12aef9fc-73f0-44ed-b02b-57f31f305cb6.jsonl"


@pytest.mark.skipif(not VAGABOND_LOG.exists(), reason="log solo in locale")
def test_short_item_discard_truncates():
    # Law 9.6.4: tre oggetti oltre il limite, l'IA del gioco ne scarta uno (seq 29616)
    r = convert(VAGABOND_LOG)
    assert r["truncated"]["seq"] == 29616
    assert r["quests"][:3] and len(r["quests"]) == 15 and len(r["ruin_items"]) == 4


THIEF_LOG = VAGABOND_LOG.parent / "d1d5758b-3653-4e1f-92fc-86fd9a786f0a.jsonl"


@pytest.mark.skipif(not THIEF_LOG.exists(), reason="log solo in locale")
def test_no_checkpoint_while_the_vagabond_chooses_damaged_items():
    # Law 4.3.3: colpi simultanei; il gioco chiede gli oggetti prima di togliere i guerrieri
    # nemici, il motore dopo: lo stato a metà battaglia non si confronta (seq 19092)
    r = convert(THIEF_LOG)
    seqs = [c["seq"] for c in r["checkpoints"]]
    assert 19092 not in seqs and 19468 in seqs


TINKER_LOG = VAGABOND_LOG.parent / "d24c6d8f-1e19-4510-a0e4-a48c5debbffe.jsonl"


@pytest.mark.skipif(not TINKER_LOG.exists(), reason="log solo in locale")
def test_card_taken_from_the_discard_with_an_empty_deck_is_kept():
    # Law 2.1: il Tinker prende una carta dagli scarti (Lavoro a giornata) prima che il gioco
    # rimescoli; con `delayed_refill` anche per il motore è ancora negli scarti (T4.7)
    r = convert(TINKER_LOG)
    assert r["truncated"] is None or "Law 2.1" not in r["truncated"]["reason"]


COALITION_LOG = VAGABOND_LOG.parent.parent / "oracle_logs_vagabond4/7402b975-13f3-45a0-be06-726f5a941207.jsonl"


@pytest.mark.skipif(not COALITION_LOG.exists(), reason="log solo in locale")
def test_coalition_partner_is_chosen_with_the_digital_sympathy_points():
    # Law 9.2.8: il partner è chi ha meno punti; al seq 24805 l'Alleanza ne ha 8 nel gioco e 10 con
    # la Law (8.4.2.III). Replay e motore contano i punti del gioco (T4.10): niente troncatura
    out = replay_log(COALITION_LOG)
    assert out.error is None and out.truncation is None


ALLIANCE_LOG = LOG.parent.parent / "oracle_logs_alliance/10e9b7c6-ac9f-46ef-b715-886000cbc7c2.jsonl"


@pytest.mark.skipif(not ALLIANCE_LOG.exists(), reason="log solo in locale")
def test_alliance_vp_are_those_of_the_digital_game():
    # la prima simpatia (seq 988) vale 1 per la Law, 0 nel gioco digitale: il replay usa i punti
    # del gioco, che il motore riproduce con `digital_sympathy_vp` (T4.10)
    r = convert(ALLIANCE_LOG)
    a = r["factions"].index("Alliance")
    first = next(c for c in r["checkpoints"] if any(t == ["Sympathy", a] for b in c["state"]["board"] for t in b["tokens"]))
    assert first["seq"] == 1016 and first["state"]["vp"][a] == 0


T49_LOGS = LOG.parents[2] / "checkpoints/eval_oracle_t49_combined/raw_logs"
LAW_30_LOG = T49_LOGS / "bottle_2/98fa0300-da53-451a-8797-c70567d9b2e2.jsonl"
TENTH_SYMPATHY_LOG = T49_LOGS / "bottle_6/7d06cb17-42ce-4b37-aae8-f8e4faea4a23.jsonl"


@pytest.mark.skipif(not LAW_30_LOG.exists() or not TENTH_SYMPATHY_LOG.exists(), reason="log solo in locale")
def test_digital_sympathy_points_replay_past_30_law_points_and_the_tenth_sympathy():
    # T4.10: con i punti della Law l'Alleanza arrivava a 30 prima del gioco (98fa0300) e la decima
    # Simpatia (7d06cb17) non era nota; con quelli del gioco il motore arriva in fondo
    for path in (LAW_30_LOG, TENTH_SYMPATHY_LOG):
        out = replay_log(path)
        assert out.error is None and out.truncation is None, (path.name, out)


VAGRANT_LOG = VAGABOND_LOG.parent / "3c0fe085-189e-478a-ad03-b4f226aa5b5a.jsonl"


@pytest.mark.skipif(not VAGRANT_LOG.exists(), reason="log solo in locale")
def test_hostility_from_an_instigated_battle_truncates():
    # Law V.4.2: solo edifici e segnalini contano come tolti dal Vagrant; il gioco rende Ostile
    # la Marchesa per i guerrieri tolti dall'imboscata dell'Eyrie nella battaglia istigata
    r = convert(VAGRANT_LOG)
    assert r["truncated"] == {"seq": 18184, "reason": "Ostilità da una battaglia istigata (Law V.4.2)"}


TWO_VAGABONDS_LOG = VAGABOND_LOG.parent.parent / "oracle_logs_vagabond2/14d88815-1548-4d7d-a3cf-1e9a96850620.jsonl"


@pytest.mark.skipif(not TWO_VAGABONDS_LOG.exists(), reason="log solo in locale")
def test_two_vagabonds_are_projected_with_their_ruin_items():
    # Law 9.7.1: due oggetti "R" per rovina; Law 9.2.9: nessuna relazione fra i due Vagabondi;
    # Law 9.7.3: gli oggetti presi dalle rovine hanno il flag R
    r = convert(TWO_VAGABONDS_LOG)
    assert r["factions"].count("Vagabond") == 2
    assert len(r["ruin_items"]) == 8
    first, second = (i for i, f in enumerate(r["factions"]) if f == "Vagabond")
    states = [c["state"] for c in r["checkpoints"]]
    for v, other in ((first, second), (second, first)):
        assert all(s["vagabond"][v]["relationships"][other] is None for s in states)
        assert len({s["vagabond"][v]["pawn"] for s in states}) > 1
    assert any(i.endswith(":ruin") for s in states for v in (first, second) for i in s["vagabond"][v]["items"])
    # Law V.4.2: il Vagrant istiga il Ronin contro la Marchesa, il gioco la rende Ostile al Vagrant
    assert r["truncated"] == {"seq": 41620, "reason": "Ostilità da una battaglia istigata (Law V.4.2)"}


REVOLT_LOG = COALITION_LOG.parent / "d48b48e4-94e2-4b5c-99ce-c3d1cc1aef52.jsonl"


@pytest.mark.skipif(not REVOLT_LOG.exists(), reason="log solo in locale")
def test_revolt_on_the_vagabond_without_damage_truncates():
    # Law 9.2.3.I: la rivolta dell'Alleanza nella radura del Vagrant (4) gli fa danneggiare tre
    # oggetti; il gioco, dopo gli Ospedali da campo della Marchesa (36415), non lo chiede
    r = convert(REVOLT_LOG)
    assert r["truncated"] == {"seq": 36595, "reason": "rivolta nella radura del Vagabondo senza danni (Law 9.2.3.I)"}
    assert r["checkpoints"][-1]["seq"] == 36415


@pytest.mark.skipif(not COALITION_LOG.exists(), reason="log solo in locale")
def test_revolt_on_the_vagabond_with_damage_does_not_truncate():
    # Law 9.2.3.I: qui il gioco chiede il danno subito dopo la rivolta (seq 17820)
    assert convert(COALITION_LOG)["truncated"] is None


def test_ruin_flag_goes_to_the_first_copies_of_its_type():
    # Law 9.7.3: conta quanti oggetti "R" per tipo, non quale copia (come `replay.rs`)
    items = ["boot", "boot:exhausted:ruin", "sword:ruin", "sword:damaged"]
    assert canonical_items(items) == ["boot:exhausted", "boot:ruin", "sword:damaged", "sword:ruin"]


INSTIGATE_SELF_LOG = VAGABOND_LOG.parent / "dd33f6c1-bf11-40b3-9c1e-fbaef5df5f36.jsonl"


@pytest.mark.skipif(not INSTIGATE_SELF_LOG.exists(), reason="log solo in locale")
def test_battle_dice_and_roll_counts_come_from_the_log():
    # Law 4.3.3: i dadi di ogni battaglia (Log.Roll, il più alto prima) e i tiri fatti fino a ogni
    # punto di controllo: la battaglia a vuoto [0, 0] (seq 29204) prima di quella istigata [2, 2]
    r = convert(INSTIGATE_SELF_LOG)
    assert all(0 <= lo <= hi <= 3 for hi, lo in r["dice"])
    at = {c["seq"]: c["state"]["rolls"] for c in r["checkpoints"]}
    assert r["dice"][at[29292] - 1] == [0, 0] and r["dice"][at[29696] - 1] == [2, 2]
    assert at[29696] == at[29292] + 1
    rolls = [c["state"]["rolls"] for c in r["checkpoints"]]
    assert rolls == sorted(rolls) and rolls[-1] <= len(r["dice"])


HIDEOUT_LOG = VAGABOND_LOG.parent / "03185af9-e3ba-462f-84f3-54d5d7568772.jsonl"


@pytest.mark.skipif(not HIDEOUT_LOG.exists(), reason="log solo in locale")
def test_hideout_repairing_more_than_three_items_truncates():
    # Law V.3.2: il Nascondiglio del Ranger ripara tre oggetti, il gioco quattro (seq 15532)
    r = convert(HIDEOUT_LOG)
    assert r["truncated"] == {"seq": 15532, "reason": "Nascondiglio con più di tre riparazioni (Law V.3.2)"}


ARBITER_LOG = COALITION_LOG.parent / "2426b950-8b64-481b-8f6a-ce97bb64704e.jsonl"


BRIDGE_LOGS = ARBITER_LOG.parent.parent / "oracle_logs_bridge"
ARBITER_READY_LOG = BRIDGE_LOGS / "c4544384-45ec-416f-bbe6-8db45f13ca24.jsonl"
ARBITER_TWICE_LOG = BRIDGE_LOGS / "e29f12f5-6686-494f-ace5-8514223f5e1d.jsonl"


@pytest.mark.parametrize("log, battle_seq", [
    # 2 S esauste: dado 2 del difensore, il gioco gli dà 1 colpo (i suoi guerrieri), fra 8155 e 8460
    (ARBITER_LOG, 8460),
    # 2 S scoperte, ignorate lo stesso: dadi 3-2, la Marquise in difesa fa 1 colpo invece di 2
    (ARBITER_READY_LOG, 6710),
    # dadi 1-0 alla 2367 (0 colpi anche per la Law), poi 2-2 con un guerriero in difesa: 1 colpo
    # invece di 2, fra 3397 e 3456
    (ARBITER_TWICE_LOG, 3456),
], ids=["exhausted", "ready", "twice"])
def test_battles_with_the_arbiter_replay_like_the_digital_game(log: Path, battle_seq: int) -> None:
    # Law V.5.2: la Law aggiunge tutte le S integre dell'Arbitro ai colpi massimi del difensore, il
    # gioco nessuna; il motore del replay fa come il gioco (`digital_arbiter`) e va oltre la battaglia
    if not log.exists():
        pytest.skip("log solo in locale")
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(log)
    assert r["truncated"] is None or r["truncated"]["seq"] > battle_seq
    assert any(c["seq"] > battle_seq for c in r["checkpoints"])
    root_rs.replay_samples(
        json.dumps(r), (data / f"maps/{r['map']}.json").read_text(), (data / "cards/base.json").read_text(), True
    )


MID_BATTLE_LOGS = [VAGABOND_LOG.parent.parent / "oracle_logs_alliance" / f for f in (
    "159c83d6-0128-4c16-beb7-7242990f4850.jsonl", "4ca301d2-deec-4498-9f87-fd140b1168f0.jsonl")]


@pytest.mark.skipif(not all(p.exists() for p in MID_BATTLE_LOGS), reason="log solo in locale")
def test_no_checkpoint_between_the_roll_and_the_end_of_the_battle():
    # Law 4.3.3: colpi simultanei, il gioco chiede quale pezzo togliere a metà (26112); e una
    # richiesta di carte dopo il tiro (23932) il motore la raggiunge anche con un'altra battaglia
    for log, seq in zip(MID_BATTLE_LOGS, (26112, 23932)):
        assert seq not in [c["seq"] for c in convert(log)["checkpoints"]]


COALITION_WIN_LOG = TWO_VAGABONDS_LOG.parent / "8ecba404-79cc-4646-b58c-eee684f10bc3.jsonl"


@pytest.mark.skipif(not COALITION_WIN_LOG.exists(), reason="log dell'oracolo solo in locale")
def test_the_coalition_partner_is_the_winner():
    # Law 9.2.8: il gioco dà vincitori l'Harrier (seggio 0) e l'Eyrie (seggio 3), in coalizione;
    # il vincitore è l'Eyrie arrivata a 30 (Law 3.1)
    r = convert(COALITION_WIN_LOG)
    assert r["factions"] == ["Vagabond", "Vagabond", "Marquise", "Eyrie"]
    assert r["winner"] == 3


CRAFT_LOG = BRIDGE_LOGS / "875e8e41-16cb-4bfa-bcbf-8aa749b80175.jsonl"


@pytest.mark.skipif(not CRAFT_LOG.exists(), reason="log solo in locale")
def test_used_crafting_pieces_are_projected_by_suit():
    # Law 4.1.1: Pretesa reale esaurisce quattro Simpatie (seq 7993-7999), il Sentiero dei
    # contrabbandieri una di topo (8059); a fine turno tornano pronte (8190-8200). Per pagare
    # conta solo il seme, quindi si confronta [volpe, coniglio, topo] per giocatore
    r = convert(CRAFT_LOG)
    used = {c["seq"]: c["state"]["crafters_used"] for c in r["checkpoints"]}
    alliance = r["factions"].index("Alliance")
    assert sum(used[8050][alliance]) == 4
    assert sum(used[8095][alliance]) == 5 and used[8095][alliance][2] >= 1
    after = min(s for s in used if s > 8200)
    assert all(sum(p) == 0 for p in used[after])


ROYAL_CLAIM_LOG = BRIDGE_LOGS / "59838bd0-3777-4e11-9ca3-07e9b8f8bfe7.jsonl"


@pytest.mark.skipif(not ROYAL_CLAIM_LOG.exists(), reason="log solo in locale")
def test_crafting_pieces_used_and_restored_within_a_turn_replay():
    # Law 4.1.1: l'Alleanza paga Pretesa reale con quattro Simpatie (seq 3968-3986) e a fine
    # turno tornano pronte (4009-4015) prima del punto di controllo successivo (4091): il motore
    # deve arrivarci anche se a metà turno i pezzi usati si allontanano dal bersaglio
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(ROYAL_CLAIM_LOG)
    root_rs.replay_samples(
        json.dumps(r), (data / "maps/fall.json").read_text(), (data / "cards/base.json").read_text(), True
    )


DISCARD_LOG = BRIDGE_LOGS / "3644a4e9-c9ca-4883-8bb0-a5913160b18e.jsonl"


@pytest.mark.skipif(not DISCARD_LOG.exists(), reason="log solo in locale")
def test_vagabond_discarding_many_items_in_one_response_replays():
    # Law 9.6.4: il Vagabondo ha 12 oggetti e limite 6; il gioco ne toglie sei in una sola
    # risposta (seq 10374), il motore uno alla volta: gli ordini diversi dello stesso scarto
    # non devono esaurire il budget della ricerca
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(DISCARD_LOG)
    root_rs.replay_samples(
        json.dumps(r), (data / "maps/fall.json").read_text(), (data / "cards/base.json").read_text(), True
    )


BIRDSONG_CARD_LOG = BRIDGE_LOGS / "6e0999a1-73b1-4f66-8f88-cc632de58362.jsonl"


@pytest.mark.skipif(not BIRDSONG_CARD_LOG.exists(), reason="log solo in locale")
def test_birdsong_card_between_alliance_steps_replays():
    # Law 1.4.1: l'Alleanza usa Pretesa reale dopo la Rivolta e prima di Diffondere la Simpatia
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(BIRDSONG_CARD_LOG)
    root_rs.replay_samples(
        json.dumps(r), (data / "maps/fall.json").read_text(), (data / "cards/base.json").read_text(), True
    )


WORKSHOP_CHOICE_LOG = BRIDGE_LOGS / "9f986956-8815-449f-83db-7fadb078095d.jsonl"


@pytest.mark.skipif(not WORKSHOP_CHOICE_LOG.exists(), reason="log solo in locale")
def test_marquise_choosing_which_workshops_to_craft_with_replays():
    # Law 4.1.1: la Marquise paga Arms Trader (volpe+volpe) con i due laboratori di una radura
    # volpe a sua scelta; poi una battaglia ne distrugge uno
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(WORKSHOP_CHOICE_LOG)
    root_rs.replay_samples(
        json.dumps(r), (data / "maps/fall.json").read_text(), (data / "cards/base.json").read_text(), True
    )


CHARISMATIC_LOG = BRIDGE_LOGS / "ea8ae021-badc-4190-bf01-6923ca1845c5.jsonl"


@pytest.mark.skipif(not CHARISMATIC_LOG.exists(), reason="log solo in locale")
def test_charismatic_recruiting_a_single_warrior_truncates():
    # Law 7.8.2: il Carismatico piazza due guerrieri; rieletto dopo che i leader sono finiti, il
    # gioco ne piazza uno (Log.Recruit.single, seq 10530) con quattro nella riserva e senza Tumulto
    r = convert(CHARISMATIC_LOG)
    assert r["truncated"]["reason"] == "il Carismatico recluta un solo guerriero (Law 7.8.2)"
    assert 10477 < r["truncated"]["seq"] <= 10539


INSTIGATED_DESPOT_LOG = BRIDGE_LOGS / "80904c14-dc48-4f44-b92a-c08d94480db1.jsonl"


@pytest.mark.skipif(not INSTIGATED_DESPOT_LOG.exists(), reason="log solo in locale")
def test_despot_attacking_for_the_vagrant_scores_nothing_extra():
    # Law V.4.2 e 7.8.4: in una battaglia istigata i segnalini li toglie il Vagrant, quindi il
    # Despota dell'Eyrie attaccante non segna il punto in più (seq 7393)
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(INSTIGATED_DESPOT_LOG)
    root_rs.replay_samples(
        json.dumps(r), (data / "maps/fall.json").read_text(), (data / "cards/base.json").read_text(), True
    )


USED_WORKSHOP_DESTROYED_LOG = BRIDGE_LOGS / "4423b5b7-f323-45fb-93e8-4d803932627e.jsonl"


@pytest.mark.skipif(not USED_WORKSHOP_DESTROYED_LOG.exists(), reason="log solo in locale")
def test_destroying_one_of_two_workshops_removes_the_used_one():
    # Law 4.3.6 e 4.1.1: l'Eyrie distrugge una delle due officine della Marquise nella radura 6,
    # una già usata nel turno; il gioco toglie quella usata (seq 5869)
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(USED_WORKSHOP_DESTROYED_LOG)
    root_rs.replay_samples(
        json.dumps(r), (data / "maps/fall.json").read_text(), (data / "cards/base.json").read_text(), True
    )


DOMINANCE_TURMOIL_LOG = BRIDGE_LOGS / "b2a70b15-0612-44a0-8fbd-c3c60c5658c7.jsonl"


@pytest.mark.skipif(not DOMINANCE_TURMOIL_LOG.exists(), reason="log solo in locale")
def test_the_points_of_an_active_dominance_are_not_compared():
    # Law 3.3.1: l'Eyrie ha attivato il Dominio e tolto il segnalino dal tracciato; il gioco
    # tiene comunque un numero di punti e lo cala nel Tumulto (14 -> 12 al seq 8154)
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(DOMINANCE_TURMOIL_LOG)
    root_rs.replay_samples(
        json.dumps(r), (data / "maps/fall.json").read_text(), (data / "cards/base.json").read_text(), True
    )


DOMINANCE_BEFORE_BURROW_BANK_LOG = BRIDGE_LOGS / "61c82d21-f999-44f8-9ab7-d507b499993d.jsonl"


@pytest.mark.skipif(not DOMINANCE_BEFORE_BURROW_BANK_LOG.exists(), reason="log solo in locale")
def test_dominance_wins_before_the_better_burrow_bank_choice():
    # Law 3.3.1.I e 1.1.3: l'Eyrie ha la Banca della tana e il Dominio topo con le radure 0, 1
    # e 7; il gioco la fa vincere a inizio Alba senza chiedere chi pesca (seq 6931)
    import json

    import root_rs

    data = Path(__file__).resolve().parents[2] / "data"
    r = convert(DOMINANCE_BEFORE_BURROW_BANK_LOG)
    root_rs.replay_samples(
        json.dumps(r), (data / "maps/fall.json").read_text(), (data / "cards/base.json").read_text(), True
    )
