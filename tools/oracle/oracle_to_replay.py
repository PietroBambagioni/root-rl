"""Log dell'oracolo (T2.5b/c) → replay per il motore Rust (T3.3/T3.4, `replay.rs`).

Il motore non riproduce le domande del gioco una per una (protocolli diversi), quindi il replay
confronta lo **stato visibile**: a ogni richiesta di decisione dell'oracolo si registra una
proiezione dello stato (pezzi per radura, punti, mani, mazzo, scarti, oggetti, Decreto,
sostenitori e ufficiali). Il motore cerca le azioni che portano da una proiezione alla
successiva; se non le trova, è una differenza di regole.

Il caso: l'ordine iniziale del mazzo viene dal log; dopo un rimescolamento (sequenza `Refill`) il
gioco non manda l'ordine vero (le carte entrano nel mazzo in posizioni 0, 1, ... ma si pescano in
un altro ordine), quindi lo si ricostruisce dalle carte che escono dal mazzo dopo, più le restanti
in un ordine qualsiasi. I dadi di ogni battaglia vengono dal log (`Log.Roll`, Law 4.3.3), e ogni
punto di controllo conta i tiri fatti fin lì: così il motore non può saltare una battaglia che non
cambia nulla di visibile né inventarsi un tiro. Il gioco rimescola gli scarti alla pescata dopo
che il mazzo si è svuotato, non subito (Law 2.1): il motore del replay fa lo stesso
(`delayed_refill`).

Dove il gioco si allontana dalla Law (e il motore segue la Law) il replay si tronca (`truncated`):
- "Cancel" dell'Eyrie sul numero di guerrieri di una carta Muovi del Decreto: per il gioco la carta
  è risolta senza muovere, per la Law 7.5.2 no;
- scarto degli oggetti oltre il limite del Vagabondo: il gioco chiede quanti ne servono (Law 9.6.4)
  ma accetta dall'IA una scelta più corta;
- battaglia istigata dal Vagrant fra altri due giocatori: il gioco conta come tolti dal Vagrant
  anche i guerrieri (Ostilità e Infamia), la Law V.4.2 solo edifici e segnalini;
- rivolta dell'Alleanza nella radura del Vagabondo: per la Law 9.2.3.I danneggia tre oggetti, il
  gioco a volte non lo chiede (dopo gli Ospedali da campo della Marquise);
- Nascondiglio del Ranger: il gioco ripara più dei tre oggetti della Law V.3.2;
- Arbitro arruolato: il gioco aggiunge ai colpi del difensore solo le S scoperte, la Law V.5.2 tutte
  quelle integre;
- Carismatico rieletto dopo che i leader sono finiti: il gioco a volte recluta un solo guerriero
  senza Tumulto, la Law 7.8.2 ne vuole due.

Punti dell'Alleanza: il gioco digitale dà per la n-esima simpatia i punti della casella n-1 della
plancia (la prima vale 0), la Law 8.4.2.III quelli della casella scoperta (la prima vale 1). Il
convertitore aggiunge la differenza a ogni simpatia piazzata; se con questi punti l'Alleanza arriva
a 30 prima che nel gioco, la partita per la Law è sua (Law 3.1) e il replay si tronca lì.

Uso: uv run python tools/oracle/oracle_to_replay.py <log.jsonl>... --out extracted/oracle_replays
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from oracle_replay import State, _state_value, apply_in_place, flatten

FACTIONS = {"MarquiseDeCat": "Marquise", "EyrieDynasties": "Eyrie", "WoodlandAlliance": "Alliance",
            "Vagabond": "Vagabond", "SecondVagabond": "Vagabond"}
# Law 9.7: nel gioco il secondo Vagabondo è una fazione a parte
VAGABONDS = ("Vagabond", "SecondVagabond")
# Law 9.2.9: nel gioco il marcatore vale 0 nella casella Ostile e 1-4 sul tracciato
# (1 = Indifferente, 4 = Alleato); il motore conta il tracciato da 0
RELATIONSHIP_TRACK = range(1, 5)
DECREE = ["RecruitDecree", "MoveDecree", "BattleDecree", "BuildDecree"]
VIZIER = "root.eyrie.loyalvizier"
NUMBER_TO_MOVE = "tuber.canis.actions.MovePiece.NumberToMove"
DECREE_MOVE = "EyrieDynastiesDaylightAction_Move"
DISCARD_ITEMS = "tuber.canis.actions.VagabondActions.DiscardItems"
# Law 4.3.3: colpi simultanei; qui il gioco non ha ancora tolto i guerrieri nemici, il motore sì.
# Più in generale, dopo il tiro e fino alla fine della battaglia non si prendono punti di controllo
# (`rolled`): l'ordine dei colpi è diverso e una richiesta lì si raggiunge anche con un'altra
# battaglia; il risultato si confronta al punto successivo
VAGABOND_DAMAGE = "tuber.canis.actions.VagabondActions.VagabondDamageActionSelections"
# Law V.4.2: log dell'Instigate (attaccante e difensore) e della nuova Ostilità
INSTIGATE_LOG = "log.vagabond.vagrant.ability"
# Law V.5.2: log dell'Arbitro arruolato dal difensore
ARBITER_LOG = "log.vagabond.arbiter.ability"
# attributo della battaglia in corso (dadi, colpi, fazioni)
BATTLE_ATTR = 500023
ARBITER_TRUNCATION = "Arbitro arruolato, il gioco non aggiunge le sue S ai colpi del difensore (Law V.5.2)"
# Law V.3.2: oggetti che il Nascondiglio ripara
HIDEOUT_REPAIRS = 3
# Law 6.2.3: il gioco li chiede prima del danno al Vagabondo per la rivolta (Law 9.2.3.I)
FIELD_HOSPITAL = "FieldHospitalSelection"
HOSTILE_LOG = "Log.Relationship.Hostile"
# Law 7.8.2: reclutamento dell'Eyrie di un solo guerriero; con il Carismatico il gioco scrive invece
# "Log.Charasmatic.Power" (o il Tumulto se nella riserva ne resta uno)
EYRIE_RECRUIT_SINGLE = ("Log.Recruit.single", "eyrieWithColor")
CHARISMATIC_TRUNCATION = "il Carismatico recluta un solo guerriero (Law 7.8.2)"
# Law 8.4.2.III: punti delle caselle Simpatia (plancia) e quelli che dà il gioco digitale (dai
# log; la decima casella non si è mai vista)
SYMPATHY_VP_LAW = [1, 1, 1, 2, 2, 3, 4, 4, 4, 4]
SYMPATHY_VP_DIGITAL = [0, 1, 1, 1, 2, 2, 3, 4, 4]
WINNING_VP = 30


def sympathy_bonus(on_map: int) -> int | None:
    """Punti da aggiungere a quelli del gioco per una simpatia piazzata con `on_map` già sulla
    mappa; None se il gioco digitale non è noto per quella casella."""
    if on_map >= len(SYMPATHY_VP_DIGITAL):
        return None
    return SYMPATHY_VP_LAW[on_map] - SYMPATHY_VP_DIGITAL[on_map]


def _children(s: State, eid: str, name: str | None = None) -> list[str]:
    return [c for c in s[eid].children if name is None or s[c].name == name]


def _child(s: State, eid: str, name: str) -> str:
    (c,) = _children(s, eid, name)
    return c


def _kind(s: State, eid: str) -> str:
    """Nome della carta come in `data/cards/base.json` (es. `fox_anvil`); Visir: `vizier`."""
    a = s[eid].attrs
    if a.get(10140, {}).get("id") == VIZIER:
        return "vizier"
    return a[10020]


def seats(s: State, root: str) -> list[str]:
    """Entità dei giocatori nell'ordine di turno (= ordine dei figli del tavolo)."""
    return [c for c in s[root].children if s[c].attrs.get(500011) in FACTIONS]


CRAFT_SUITS = ["fox", "rabbit", "mouse"]


def suits(s: State, root: str) -> list[str]:
    """Seme di ogni radura (sull'Inverno lo assegna il gioco al setup)."""
    nodes = [c for c in _children(s, _child(s, root, "Board")) if s[c].attrs.get(500000) == "Clearing"]
    return [s[c].attrs[500001].lower() for c in sorted(nodes, key=lambda c: int(s[c].attrs[500002]))]


def project(s: State, root: str) -> dict[str, Any]:
    """Proiezione dello stato confrontabile con quella del motore (`replay.rs`, `Projection`)."""
    players = seats(s, root)
    seat = {s[p].attrs[500011]: i for i, p in enumerate(players)}
    board = []
    plan = _child(s, root, "Board")
    nodes = [c for c in _children(s, plan) if s[c].attrs.get(500000) == "Clearing"]
    index = {c: int(s[c].attrs[500002]) for c in nodes}
    # Law M.4.2: segnalini dei sentieri chiusi rimasti (le due radure in 500181; tolto il
    # segnalino, Law M.4.3, il gioco lascia l'entità con la lista vuota)
    markers = [s[c].attrs.get(500181) for c in _children(s, plan, "ClosedPath")]
    closed = sorted(sorted(index[n] for n in m) for m in markers if m)
    # Law M.3.5: il Traghetto è un pezzo nella radura
    ferry = next((index[c] for c in nodes if _children(s, c, "Ferry")), None)
    # Law 4.1.1: pezzi di crafting già usati nel turno, per giocatore e seme della radura
    crafters_used = [[0, 0, 0] for _ in players]
    for node in sorted(nodes, key=lambda c: index[c]):
        warriors = [0] * len(players)
        buildings, tokens, ruin = [], [], False
        for piece in s[node].children:
            a = s[piece].attrs
            # solo i pezzi di crafting (Officine, Posatoi, Simpatia): il gioco esaurisce anche
            # il Traghetto e gli oggetti
            crafter = a.get(500008) in ("Workshop", "Roost") or a.get(500010) == "Sympathy"
            if crafter and "Exhausted" in (a.get(500013) or []):
                crafters_used[seat[a[500011]]][CRAFT_SUITS.index(s[node].attrs[500001].lower())] += 1
            kind = a.get(500009)
            if kind == "Warrior":
                warriors[seat[a[500011]]] += 1
            elif kind == "Building" and a.get(500008) == "Ruin":
                ruin = True
            elif kind == "Building" and a.get(500008) == "Base":
                # Law 8.1.1: una base per seme; il motore la scrive `Base(<Seme>)`
                buildings.append([f"Base({a[500001]})", seat[a[500011]]])
            elif kind == "Building":
                buildings.append([a[500008], seat[a[500011]]])
            elif kind == "Token":
                tokens.append([a[500010], seat[a[500011]]])
        board.append({"warriors": warriors, "buildings": sorted(buildings), "tokens": sorted(tokens), "ruin": ruin})

    def kinds(area: str, ordered: bool = False) -> list[str]:
        k = [_kind(s, c) for c in s[area].children]
        return k if ordered else sorted(k)

    def items(area: str) -> list[str]:
        return sorted(s[c].attrs[500005].lower() for c in s[area].children)

    eyrie = []
    for p in players:
        if s[p].attrs[500011] != "EyrieDynasties":
            eyrie.append(None)
            continue
        leader = _children(s, _child(s, p, "ActiveLeader"))
        eyrie.append({
            "leader": s[leader[0]].attrs[10020] if leader else None,
            "available": kinds(_child(s, p, "Deck")),
            "decree": [kinds(_child(s, p, col)) for col in DECREE],
        })
    # Law 8.2.3: sostenitori; ufficiali = guerrieri nella pila degli ufficiali
    alliance = [
        {"supporters": kinds(_child(s, p, "Supporters")), "officers": len(_children(s, _child(s, p, "OfficerPile")))}
        if s[p].attrs[500011] == "WoodlandAlliance" else None
        for p in players
    ]
    return {
        "vagabond": [vagabond(s, root, p, players) if s[p].attrs[500011] in VAGABONDS else None for p in players],
        "vp": [int(s[p].attrs.get(500017, 0)) for p in players],
        "hands": [kinds(_child(s, p, "Hand")) for p in players],
        "board": board,
        "deck": kinds(_child(s, root, "Deck"), ordered=True),
        "discard": kinds(_child(s, root, "Discard")),
        "items": items(_child(s, root, "ItemArea")),
        "player_items": [items(_child(s, p, "ItemArea")) for p in players],
        # Law 3.3.1: una carta Dominio non si fabbrica; il gioco ci mette quella della coalizione
        "persistent": [[k for k in kinds(_child(s, p, "PersistentArea")) if not k.endswith("_dominance")]
                       for p in players],
        # Law 3.3.1: il Dominio attivo; Law 3.3.3: quelli scartati, disponibili
        "dominance": [next((k for k in kinds(_child(s, p, "PersistentArea")) if k.endswith("_dominance")), None)
                      for p in players],
        "available_dominance": sorted(k for a in _children(s, root, "DominanceArea") for k in kinds(a)),
        "eyrie": eyrie,
        "alliance": alliance,
        "closed_paths": closed,
        "ferry": ferry,
        "crafters_used": crafters_used,
    }


def vagabond(s: State, root: str, player: str, players: list[str]) -> dict[str, Any]:
    """Law 9.2: personaggio, pedina (nodo: radura, o 12+ per le foreste), oggetti come
    `tipo[:damaged][:exhausted][:ruin]` (Satchel e tracciati insieme; `:ruin` solo con due
    Vagabondi, Law 9.7.3), relazioni per seggio (0-3 sul tracciato, -1 = Ostile, None per sé e
    per l'altro Vagabondo, Law 9.2.9), missioni scoperte e completate, seggio del partner della
    coalizione."""
    def kinds(eid: str) -> list[str]:
        return sorted(s[c].attrs[10020] for c in s[eid].children)

    active = _children(s, _child(s, player, "ActiveCardArea"))
    pawn = next((int(s[e.parent].attrs[500002]) for e in s.values()
                 if e.attrs.get(500009) == "Pawn" and e.attrs.get(500011) == s[player].attrs[500011]
                 and s[e.parent].attrs.get(500000) in ("Clearing", "Forest")), None)
    two = sum(s[p].attrs[500011] in VAGABONDS for p in players) > 1
    items = []
    for area in s[player].children:
        if s[area].name == "ItemArea":
            continue  # oggetti fabbricati come gli altri giocatori (`player_items`)
        for c in _children(s, area, "TuberItem"):
            flags = s[c].attrs.get(500013) or []
            items.append(s[c].attrs[500005].lower() + ":damaged" * ("Damaged" in flags)
                         + ":exhausted" * ("Exhausted" in flags)
                         + ":ruin" * (two and s[c].attrs.get(500124) == "Ruins"))
    markers = {s[m].attrs[500011]: s[m].attrs.get(500033) for m in _children(s, _child(s, player, "TokensArea"), "RelationshipMarker")}
    relationships = []
    for p in players:
        if p == player or s[p].attrs[500011] in VAGABONDS:
            relationships.append(None)
            continue
        value = markers[s[p].attrs[500011]]
        relationships.append(value - 1 if value in RELATIONSHIP_TRACK else -1)
    # Law 9.2.8: il seggio del partner della coalizione ("Invalid" se non c'è)
    partner = s[player].attrs.get(500030, "Invalid")
    coalition = next((i for i, p in enumerate(players) if s[p].attrs[500011] == partner), None)
    return {
        "character": s[active[0]].attrs[10020] if active else None,
        "pawn": pawn,
        "items": canonical_items(items),
        "relationships": relationships,
        "quests": kinds(_child(s, root, "AvailableQuests")),
        "completed": kinds(_child(s, player, "QuestDiscard")),
        "coalition": coalition,
    }


def canonical_items(items: list[str]) -> list[str]:
    """Law 9.7.3: conta solo quanti oggetti "R" ci sono per tipo, non quale copia lo è (si usano
    allo stesso modo): il flag `:ruin` va alle prime copie in ordine, come in `replay.rs`."""
    out = []
    for kind in sorted({i.split(":")[0] for i in items}):
        same = [i for i in items if i.split(":")[0] == kind]
        ruin = sum(i.endswith(":ruin") for i in same)
        copies = sorted(i.removesuffix(":ruin") for i in same)
        out += [c + ":ruin" * (n < ruin) for n, c in enumerate(copies)]
    return sorted(out)


def quest_setup(s: State, root: str) -> list[str] | None:
    """Law 9.3.3: le tre missioni scoperte, poi il mazzo nell'ordine di pesca."""
    face_up = [s[c].attrs[10020] for c in s[_child(s, root, "AvailableQuests")].children]
    if len(face_up) < 3:
        return None
    return face_up + [s[c].attrs[10020] for c in s[_child(s, root, "QuestsDeck")].children]


def ruin_items(s: State, root: str, per_ruin: int) -> list[str] | None:
    """Law 9.3.4: l'oggetto sotto ogni rovina, in ordine di radura (None finché manca); Law 9.7.1:
    con due Vagabondi due oggetti per rovina."""
    plan = _child(s, root, "Board")
    nodes = sorted((c for c in _children(s, plan) if s[c].attrs.get(500000) == "Clearing"),
                   key=lambda c: int(s[c].attrs[500002]))
    out = []
    for node in nodes:
        for ruin in s[node].children:
            if s[ruin].attrs.get(500008) == "Ruin":
                items = _children(s, ruin, "TuberItem")
                if len(items) < per_ruin:
                    return None
                out += [s[i].attrs[500005].lower() for i in items]
    return out


def battle_roll(msg: dict[str, Any]) -> list[int] | None:
    """Law 4.3.3: i due dadi di un `Log.Roll`, il più alto prima (None se il log è un altro)."""
    log = msg["value"].get("effectMessage", {}).get("value", {}).get("log", {})
    for a in log.get("attributes", []):
        if a["name"] == 600004 and a["value"].get("id") == "Log.Roll":
            dice = a["value"]["textVars"]["varMap"]
            return sorted([int(dice["[X]"]), int(dice["[X2]"])], reverse=True)
    return None


def base_clearings(proj: dict[str, Any]) -> set[int]:
    """Radure con una base dell'Alleanza (Law 8.1.1)."""
    return {i for i, c in enumerate(proj["board"]) if any(b[0].startswith("Base(") for b in c["buildings"])}


def convert(path: Path) -> dict[str, Any]:
    state: State | None = None
    root = ""
    refills: list[list[str]] = []
    checkpoints: list[dict[str, Any]] = []
    out: dict[str, Any] = {"game": path.stem, "winner": None, "truncated": None, "dice": []}
    deck = ""
    decree_move = cancel_counts = False
    discard_items = 0  # oggetti che il gioco chiede di scartare (Law 9.6.4)
    instigated = False  # battaglia istigata dal Vagrant fra altri due giocatori (Law V.4.2)
    revolt_bases: set[int] | None = None  # basi a inizio rivolta (Law 8.4.1)
    damage_due = False  # il Vagabondo deve danneggiare tre oggetti dopo la rivolta (Law 9.2.3.I)
    hideout: int | None = None  # riparazioni del Nascondiglio in corso (Law V.3.2)
    rolled = False  # battaglia fra il tiro e la fine (Law 4.3.3)
    arbiter = False  # Arbitro arruolato nella battaglia in corso (Law V.5.2)
    arbiter_roll: list[int] | None = None  # dadi della battaglia con l'Arbitro, da confrontare
    bonus = 0  # punti della Law in più per l'Alleanza (vedi `sympathy_bonus`)
    drawn: list[str] = []  # carte uscite dal mazzo dopo l'ultimo rimescolamento

    def close_refill() -> None:
        """L'ultimo rimescolamento nell'ordine in cui le carte sono uscite, poi le altre."""
        if not refills:
            return
        rest = list(refills[-1])
        for c in drawn:
            rest.remove(c)
        refills[-1] = drawn + rest

    def checkpoint(seq: int) -> bool:
        """Registra lo stato; True se per la Law l'Alleanza ha appena vinto (Law 3.1)."""
        proj = project(state, root)
        proj["rolls"] = len(out["dice"])
        if bonus:
            a = out["factions"].index("Alliance")
            proj["vp"][a] += bonus
            if proj["vp"][a] >= WINNING_VP > proj["vp"][a] - bonus:
                out["winner"] = a
                out["truncated"] = {"seq": seq, "reason": "l'Alleanza arriva a 30 con i punti Simpatia della Law"}
        for i, v in enumerate(proj["vagabond"]):
            # Law 9.2.8: il partner ha meno punti di ogni altro giocatore, contati con la Law
            if v and v["coalition"] is not None and checkpoints and checkpoints[-1]["state"]["vagabond"][i]["coalition"] is None:
                fewest = min(vp for j, vp in enumerate(proj["vp"]) if j != i)
                if proj["vp"][v["coalition"]] != fewest:
                    out["truncated"] = {"seq": seq, "reason": "coalizione scelta con i punti Simpatia del gioco digitale"}
                    return True
        if "Vagabond" in out["factions"]:
            # il caso del setup del Vagabondo, appena il gioco l'ha preparato
            if out.get("quests") is None:
                out["quests"] = quest_setup(state, root)
            if out.get("ruin_items") is None:
                out["ruin_items"] = ruin_items(state, root, out["factions"].count("Vagabond"))
        if not checkpoints or checkpoints[-1]["state"] != proj:
            checkpoints.append({"seq": seq, "state": proj})
        return out["truncated"] is not None

    def on_map(owner: str) -> int:
        return sum(1 for e in state.values() if e.attrs.get(500010) == "Sympathy"
                   and e.attrs.get(500011) == owner and state[e.parent].attrs.get(500000) == "Clearing")

    for raw in path.read_text().splitlines():
        row = json.loads(raw)
        seq = int(row["seq"])
        if "request" in row and state is not None:
            req = row["request"]["value"]
            prompt = (req.get("prompt") or {}).get("id", "")
            if damage_due and prompt == VAGABOND_DAMAGE:
                damage_due = False
            elif damage_due and not prompt.endswith(FIELD_HOSPITAL):
                out["truncated"] = {"seq": seq, "reason": "rivolta nella radura del Vagabondo senza danni (Law 9.2.3.I)"}
                break
            if prompt != VAGABOND_DAMAGE and not rolled and checkpoint(seq):
                break
            eyrie = any(a["name"] == 500011 and a["value"] == "EyrieDynasties" for a in req.get("attributes", []))
            if prompt != NUMBER_TO_MOVE and not prompt.endswith("SelectDestination"):
                decree_move = prompt.endswith(DECREE_MOVE)
            cancel_counts = prompt == NUMBER_TO_MOVE and eyrie and decree_move
            discard_items = 0
            if prompt == DISCARD_ITEMS:
                (target,) = (t for ts in req["targetMap"].values() for t in ts)
                discard_items = target["minimumToSelect"]
            continue
        if "response" in row and discard_items:
            (chosen,) = row["response"]["msg"]["value"]["selection"]["targetResponses"]
            if len(chosen["entityList"]) < discard_items:
                out["truncated"] = {"seq": seq, "reason": "il gioco accetta meno oggetti scartati del dovuto (Law 9.6.4)"}
                break
            continue
        if "response" in row and cancel_counts:
            cancel_counts = False
            if row["response"]["msg"]["value"].get("selection") == 0:
                out["truncated"] = {"seq": seq, "reason": "Cancel dell'Eyrie su una carta Muovi del Decreto"}
                break
            continue
        if "msg" not in row or row["to"] != "":
            continue
        msg = row["msg"]["value"]["msg"] if row["msg"]["name"] == "SequenceMessage" else row["msg"]
        if msg["name"] == "SerializedGameState":
            if state is None:
                state = flatten(_state_value(msg)["entities"])
                root = next(e for e, v in state.items() if v.parent is None)
                out["map"] = state[_child(state, root, "Board")].attrs[500189].lower()
                out["factions"] = [FACTIONS[state[p].attrs[500011]] for p in seats(state, root)]
                out["suits"] = suits(state, root)
                out["deck"] = project(state, root)["deck"]
                deck = _child(state, root, "Deck")
            continue
        if msg["name"] == "EffectPlayed":
            roll = battle_roll(msg)
            if roll is not None:
                out["dice"].append(roll)
                if arbiter:
                    arbiter_roll = roll
            text = json.dumps(msg["value"])
            if INSTIGATE_LOG in text:
                # i personaggi delle due fazioni in battaglia: se c'è il Vagrant, toglie lui i
                # pezzi (con due Vagabondi può istigare l'altro)
                instigated = "root.vagabond.vagrant" not in text
            elif instigated and HOSTILE_LOG in text:
                out["truncated"] = {"seq": seq, "reason": "Ostilità da una battaglia istigata (Law V.4.2)"}
                break
            elif ARBITER_LOG in text:
                arbiter = True
            elif all(k in text for k in EYRIE_RECRUIT_SINGLE) and any(
                e and e["leader"] == "Charismatic" for e in project(state, root)["eyrie"]
            ):
                out["truncated"] = {"seq": seq, "reason": CHARISMATIC_TRUNCATION}
                break
            elif "Log.Hideout" in text:
                hideout = None
        if msg["name"] == "StartSequence" and msg["value"].get("name") == "Hideout":
            hideout = 0
        if msg["name"] == "StartSequence" and msg["value"].get("name") == "Repair" and hideout is not None:
            hideout += 1
            if hideout > HIDEOUT_REPAIRS:
                out["truncated"] = {"seq": seq, "reason": "Nascondiglio con più di tre riparazioni (Law V.3.2)"}
                break
        if msg["name"] == "StartSequence" and msg["value"].get("name") == "BattleFight":
            rolled = True
        if (arbiter_roll is not None and msg["name"] == "AttributeModified"
                and msg["value"]["attribute"]["name"] == BATTLE_ATTR):
            # Law V.5.2: le S integre dell'Arbitro si aggiungono al massimo dei colpi del
            # difensore; il gioco le ignora (bonus sempre 0) e lo limita ai suoi guerrieri. Il
            # motore diverge quando il dado del difensore supera i colpi che il gioco gli dà. Il
            # difensore tira il dado più basso, l'Alleanza il più alto (Guerriglia, Law 8.2.2)
            battle = msg["value"]["attribute"]["value"]
            die = arbiter_roll[0] if battle["DefenderFaction"] == "WoodlandAlliance" else arbiter_roll[1]
            if die > battle["DefenderRoll"]:
                out["truncated"] = {"seq": seq, "reason": ARBITER_TRUNCATION}
                break
            arbiter_roll = None
        if msg["name"] == "StartSequence" and msg["value"].get("name") == "BattleResolved":
            instigated = rolled = arbiter = False
            arbiter_roll = None
        if msg["name"] == "StartSequence" and msg["value"].get("name") == "Revolt":
            revolt_bases = base_clearings(project(state, root))
        if msg["name"] == "StopSequence" and msg["value"].get("name") == "Revolt" and revolt_bases is not None:
            proj = project(state, root)
            pawns = {v["pawn"] for v in proj["vagabond"] if v}
            damage_due = bool(base_clearings(proj) - revolt_bases & pawns)
            revolt_bases = None
        if msg["name"] == "GameResults":
            won = [r["faction"] for r in msg["value"]["results"] if r["didWin"]]
            # Law 9.2.8: il Vagabondo in coalizione vince con il partner, che per il motore è il
            # vincitore; il seggio dal nome della fazione del gioco (due Vagabondi, Law 9.7)
            won = [f for f in won if f not in VAGABONDS] or won
            raw = [state[p].attrs[500011] for p in seats(state, root)]
            out["winner"] = raw.index(won[0]) if won else None
        if refills and msg["name"] == "EntityMoved" and msg["value"]["sourceID"] == deck:
            drawn.append(_kind(state, msg["value"]["entityID"]))
        if msg["name"] == "EntityMoved":
            piece = state[msg["value"]["entityID"]].attrs
            if piece.get(500010) == "Sympathy" and state[msg["value"]["destinationID"]].attrs.get(500000) == "Clearing":
                extra = sympathy_bonus(on_map(piece[500011]))
                if extra is None:
                    out["truncated"] = {"seq": seq, "reason": "decima simpatia: punti del gioco digitale non noti"}
                    break
                bonus += extra
        apply_in_place(state, [msg])
        if msg["name"] == "StopSequence" and msg["value"]["name"].startswith("Refill"):
            refill = project(state, root)["deck"]
            close_refill()
            drawn = []
            refills.append(refill)
    if not checkpoints:
        raise ValueError(f"{path.name}: nessuna decisione nel log (serve la mod con T2.5c)")
    if out["truncated"] is None:
        checkpoint(seq)  # stato finale
    close_refill()
    out["refills"] = refills
    out["checkpoints"] = checkpoints
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for log in args.logs:
        try:
            replay = convert(log)
        except ValueError as err:
            print(f"saltato: {err}")
            continue
        (args.out / f"{log.stem}.json").write_text(json.dumps(replay))
        cut = f", troncato a {replay['truncated']['seq']}: {replay['truncated']['reason']}" if replay["truncated"] else ""
        print(f"{log.stem}: {replay['map']} {replay['factions']}, {len(replay['checkpoints'])} punti di controllo, {len(replay['refills'])} rimescolamenti{cut}")


if __name__ == "__main__":
    main()
