"""Una partita vera seguita al tavolo (PLAN.md T6.2): eventi, annulla, salvataggio e quello che la
pagina deve mostrare.

La partita è la lista degli eventi: il salvataggio è quella lista in un file, e riprendere vuol dire
rigiocarla. Il motore segue la partita con `root_rs.Table` (D28 in `docs/decisioni.md`).
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import root_rs

from table.words import CARDS, DATA, FACTIONS, MAPS, RELICS, SUITS, Voice, bare, capital, contract, step_of
from vision.board import BOARD_CLEARINGS

# come si rinuncia: al tavolo chi non fa niente non lo dice (`GameState::silent_decline`)
SILENT = {"pass", "button:EndBirdsong", "button:EndServices", "button:ResolveDecree", "button:Decline"}
# il mazzo ipotizzato all'inizio: uno qualsiasi, purché sempre lo stesso quando si rigioca la lista
GUESS_SEED = 1
# quanti eventi si annullano subito; per tornare più indietro si rigioca la lista (circa 3 ms a evento)
SNAPSHOTS = 50
SUIT_MARKERS = ("fox", "rabbit", "mouse")  # Law A.1: quattro segnalini per seme, in quest'ordine
RELIC_MARKERS = ("Figure", "Tablet", "Jewelry")  # Law 15.3.1: quattro reliquie per tipo
# Law 5: partono da un angolo; con più di quattro serve l'Advanced Setup, che il motore non ha
CORNER_FACTIONS = ("marquise", "eyrie", "lizard", "duchy", "hundreds", "keepers")


@dataclass(frozen=True)
class Setup:
    """Il tavolo: mappa, fazioni in ordine di turno e il posto di chi viene assistito."""

    map: str
    factions: list[str]
    viewer: int
    random_suits: bool = False

    def __post_init__(self) -> None:
        if self.map not in MAPS:
            raise ValueError(f"mappa sconosciuta: {self.map!r}")
        unknown = [f for f in self.factions if f not in FACTIONS]
        if unknown:
            raise ValueError(f"fazioni sconosciute: {unknown}")
        if not 0 <= self.viewer < len(self.factions):
            raise ValueError(f"posto {self.viewer} fuori dai {len(self.factions)} giocatori")
        if sum(f in CORNER_FACTIONS for f in self.factions) > 4:
            raise ValueError("cinque fazioni che partono da un angolo vogliono l'Advanced Setup, che qui non c'è")

    def table(self) -> root_rs.Table:
        game = root_rs.Game(
            (DATA / "maps" / f"{self.map}.json").read_text(),
            (DATA / "cards" / "base.json").read_text(),
            self.factions,
            GUESS_SEED,
            self.random_suits,
        )
        return root_rs.Table(game, self.viewer)


@dataclass
class Line:
    """Una riga della cronaca: quello che un giocatore ha fatto, una risposta dopo l'altra."""

    seat: int | None
    text: str
    steps: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)  # che cosa è cambiato sul tavolo

    def add(self, step: str, text: str, noun: str) -> None:
        if self.steps[-1:] == [step]:
            self.text += f", {noun}"  # "col legno di Topo 5, Volpe 1"
        elif step in self.steps:
            # lo stesso passo una seconda volta comincia un'altra cosa: "da... a..., da... a..."
            self.text += f", {text}"
            self.steps = []
        elif text.startswith(":"):
            self.text = self.text.rstrip(":") + text
        else:
            self.text += f" {text}"
        self.steps.append(step)


@dataclass(frozen=True)
class Snapshot:
    """La partita prima di un evento."""

    table: root_rs.Table
    points: list[dict[str, Any]]
    groups: list[list[int]]
    lines: list[Line]
    before: dict[str, Any] | None


class Session:
    def __init__(self, setup: Setup, path: Path | None = None) -> None:
        self.setup = setup
        self.path = path
        self.voice = Voice(setup.factions)
        self.events: list[dict[str, Any]] = []
        self._restart()

    @classmethod
    def load(cls, path: Path) -> Session:
        saved = json.loads(path.read_text())
        session = cls(Setup(**saved["setup"]))
        session._replay(saved["events"])
        session.path = path
        return session

    def _restart(self) -> None:
        self.table = self.setup.table()
        self.names: list[str] = self.table.game(0).action_names
        self.lines: list[Line] = []
        self.snapshots: deque[Snapshot] = deque(maxlen=SNAPSHOTS)
        self._look(None)

    def _look(
        self, before: dict[str, Any] | None, more: bool = False, corrected: dict[str, Any] | None = None
    ) -> None:
        """Dove può essere la partita adesso; `before` è com'era il tavolo prima dell'evento, `more` fa
        cercare più a fondo, `corrected` è com'era prima di una correzione a mano."""
        while True:
            if more:
                self.table.explore_more()
            # chi può solo rinunciare è come se non avesse niente da decidere
            self.points: list[dict[str, Any]] = [
                {**p, "index": i} for i, p in enumerate(json.loads(self.table.view())) if not self._only_silence(p)
            ]
            self._explain(before, corrected)
            only = self.points[0]
            # dopo una correzione si sta fermi: può servirne un'altra, e a metà di una mossa non si può
            if corrected or len(self.points) > 1 or only["unknown"] or len(only["answers"]) != 1:
                break
            # quello che può essere successo in un modo solo non si chiede
            before = only["game"]
            self._act(0, only["answers"][0])
        # a chi guarda, due punti con la stessa domanda e lo stesso tavolo sembrano uguali: si mostrano
        # come uno solo e vale il primo, che non esclude niente di quello che viene dopo (D28)
        groups: dict[str, list[int]] = {}
        for i, p in enumerate(self.points):
            asked = None if p["unknown"] else (_decider(p), step_of(p["steps"][-1])[0])
            groups.setdefault(json.dumps([p["unknown"], asked, p["game"]]), []).append(i)
        self.groups = list(groups.values())

    def decider(self, point: int) -> int | None:
        """Il posto di chi deve rispondere a un punto."""
        return _decider(self.points[point])

    def prompt(self, point: dict[str, Any]) -> str:
        """La domanda di un punto."""
        return self.voice.ask(*step_of(point["steps"][-1])).prompt

    def label(self, point: dict[str, Any], answer: int) -> str:
        """Il testo di una risposta a un punto."""
        step, params = step_of(point["steps"][-1])
        return self.voice.label(point["game"], _decider(point), step, params, self.names[answer])

    def opens_line(self, point: int) -> bool:
        """Se la risposta a un punto comincia una riga della cronaca invece di continuare l'ultima."""
        step, params = step_of(self.points[point]["steps"][-1])
        return self.voice.ask(step, params).head or not self.lines or self.lines[-1].seat != self.decider(point)

    def _only_silence(self, point: dict[str, Any]) -> bool:
        return not point["last"] and not point["unknown"] and all(self.names[a] in SILENT for a in point["answers"])

    # --- eventi ---------------------------------------------------------------------------------

    def apply(self, event: dict[str, Any]) -> None:
        """Un evento del tavolo. Se non può essere successo la partita resta com'era."""
        # un evento cambia solo l'ultima riga della cronaca, o ne aggiunge
        last = [Line(ln.seat, ln.text, list(ln.steps), list(ln.changes)) for ln in self.lines[-1:]]
        before = Snapshot(self.table.clone(), self.points, self.groups, self.lines[:-1] + last, self.before)
        try:
            if event["kind"] == "correct":
                self._correct(event)
            else:
                chosen = self.points[self.groups[int(event.get("point", 0))][0]]
                if self.lines:
                    self.lines[-1].changes += chosen["changes"]  # adesso si sa che è andata così
                self._apply(event)
                self._look(chosen["game"], more=bool(event.get("more")))
        except BaseException:  # anche un panico del motore, che non è una `Exception`
            self._go_back_to(before)
            raise
        self.events.append(event)
        self.snapshots.append(before)
        self._save()

    def fork(self) -> Session:
        """La stessa partita, da portare avanti per conto suo; la cronaca riparte vuota."""
        fork = Session.__new__(Session)
        fork.setup, fork.path, fork.voice, fork.names = self.setup, None, self.voice, self.names
        fork.table, fork.points, fork.groups = self.table.clone(), self.points, self.groups
        fork.before = self.before
        fork.events, fork.lines, fork.snapshots = [], [], deque(maxlen=0)
        return fork

    def _go_back_to(self, before: Snapshot) -> None:
        self.table, self.points, self.groups, self.lines = before.table, before.points, before.groups, before.lines
        self.before = before.before

    def _explain(self, before: dict[str, Any] | None, corrected: dict[str, Any] | None) -> None:
        """Quello che è cambiato in ogni caso va in cronaca; il resto distingue i punti fra loro."""
        self.before = before
        for point in self.points:
            point["changes"] = self.voice.changes(before, point["game"]) if before else []
        common = [c for c in self.points[0]["changes"] if all(c in p["changes"] for p in self.points)]
        for point in self.points:
            point["changes"] = [c for c in point["changes"] if c not in common]
        if corrected:
            common = self.voice.changes(corrected, self.points[0]["game"])
        if self.lines:
            line = self.lines[-1]
            line.changes += [c for c in common if c != line.text]

    def undo(self) -> None:
        if not self.events:
            raise ValueError("non c'è niente da annullare")
        events = self.events[:-1]
        if self.snapshots:
            self._go_back_to(self.snapshots.pop())
            self.events = events
        else:
            self._replay(events)
        self._save()

    def _replay(self, events: list[dict[str, Any]]) -> None:
        path, self.path = self.path, None  # mentre si rigioca non si salva
        self.events = []
        self._restart()
        for event in events:
            self.apply(event)
        self.path = path

    def search_more(self) -> None:
        """È successo qualcosa che non è fra le proposte: si rifà l'ultimo evento cercando più a fondo."""
        if not self.events:
            raise ValueError("non è ancora successo niente")
        last = self.events[-1]
        self.undo()
        self.apply({**last, "more": True})

    def _save(self) -> None:
        if self.path is None:
            return
        text = json.dumps({"setup": asdict(self.setup), "events": self.events}, ensure_ascii=False, indent=1)
        # prima di fianco e poi al suo posto: se si spegne a metà il salvataggio vecchio resta
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(text)
        temporary.replace(self.path)

    def _apply(self, event: dict[str, Any]) -> None:
        kind = event["kind"]
        group = self.groups[int(event.get("point", 0))]
        if kind == "act":
            answer = self.names.index(event["action"])
            points = [i for i in group if answer in self.points[i]["answers"]]
            if not points:
                raise ValueError(f"{event['action']} non è fra le risposte")
            self._act(points[0], answer)
        elif kind == "card":
            self._identify(group, event["card"])
        elif kind == "chance":
            self._chance(group[0], event["value"])
        else:
            raise ValueError(f"evento sconosciuto: {kind!r}")

    def _correct(self, event: dict[str, Any]) -> None:
        """Al tavolo c'è qualcosa di diverso: vale in ogni situazione possibile, che resta da scegliere."""
        seat, shown = int(event["seat"]), self.points[0]["game"]
        if not self.table.can_correct():
            raise ValueError("c'è una mossa a metà: finiscila o annullala, poi correggi")
        try:
            self.table.correct(seat, json.dumps(event["change"]))
        except ValueError:
            raise ValueError("così non può essere: pezzi o carte non bastano, o non ci stanno") from None
        self.lines.append(Line(seat, "Correzione a mano"))
        self._look(self.before, more=bool(event.get("more")), corrected=shown)

    def _act(self, point: int, answer: int) -> None:
        p = self.points[point]
        self.table.act(p["index"], answer)
        step, params = step_of(p["steps"][-1])
        action = self.names[answer]
        if "Decision" not in p["pending"]:
            # la carta presa a caso
            thief = params["player"] if "from" in params else None
            text = f"Prende {self.voice.card(action.removeprefix('card:'))}" if "from" in params else (
                f"Carta a caso negli scarti: {self.voice.card(action.removeprefix('card:'))}")
            self.lines.append(Line(thief, text, [step]))
            return
        player = p["pending"]["Decision"]["player"]
        text = self.voice.tell(p["game"], player, step, params, action)
        if self.opens_line(point):
            self.lines.append(Line(player, capital(text), [step]))
        elif action not in SILENT:
            self.lines[-1].add(step, text, bare(self.voice.noun(p["game"], player, step, action)))

    def _identify(self, group: list[int], kind: str) -> None:
        zone = self.points[group[0]]["unknown"][0]
        card = self.voice.kinds.index(kind)
        for i in group:
            try:
                self.table.identify(self.points[i]["index"], 0, card)
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"non può essere {self.voice.card(kind)}")
        where = zone if isinstance(zone, str) else next(iter(zone))
        if where not in ("Hand", "Supporters"):
            self.lines.append(Line(None, f"{ZONES.get(where, where)}: {self.voice.card(kind)}", []))

    def _chance(self, here: int, value: Any) -> None:
        point, chance = self.points[here]["index"], self.points[here]["pending"]["Chance"]
        name = chance if isinstance(chance, str) else next(iter(chance))
        if name == "Shuffle":
            self.table.shuffle(point)
        elif name == "BattleDice":
            self.table.chance(point, dice=[int(v) for v in value])
            high, low = sorted(value, reverse=True)
            self.lines.append(Line(None, f"Dadi: {high} e {low}", []))
        elif name == "SuitMarkers":
            self.table.chance(point, order=markers(value, SUIT_MARKERS))
        elif name == "Relics":
            # le reliquie che restano fuori non hanno ancora un posto: in coda quelle non nominate
            self.table.chance(point, order=markers(value, RELIC_MARKERS, 12))
        elif name in ("Quests", "RelicForests"):
            # chi non è stato nominato va in fondo, dove non lo vede ancora nessuno
            chosen = [int(v) for v in value]
            total = chance[name]["cards" if name == "Quests" else "forests"]
            self.table.chance(point, order=chosen + [i for i in range(total) if i not in chosen])
        elif name == "MobDie":
            self.table.chance(point, index=SUIT_MARKERS.index(value))
            self.lines.append(Line(None, f"Dado della folla: {SUITS[value]}", []))
        elif name in ("FirstVagabond", "RelicValue"):
            self.table.chance(point, index=int(value))
        else:
            raise ValueError(f"evento casuale senza esito da inserire: {name}")

    # --- per la pagina --------------------------------------------------------------------------

    def view(self) -> dict[str, Any]:
        """Tutto quello che la pagina mostra."""
        game = self.points[0]["game"]
        return {
            "map": self.setup.map,
            "viewer": self.setup.viewer,
            "seats": [
                {
                    "faction": faction,
                    "name": capital(bare(self.voice.seats[seat])),
                    "vp": game["players"][seat]["vp"],
                    "current": seat == game["current"],
                    "facts": self.voice.facts(game, seat),
                    "known": self._cards(game["players"][seat]["hand"]),
                }
                for seat, faction in enumerate(self.setup.factions)
            ],
            "board": self._board(game),
            "deck_size": game["deck_size"],
            "discard": self._cards(game["discard"]),
            "available_dominance": self._cards(game["available_dominance"]),
            "quests": [self.voice.quests[q] for q in game["quests"]],
            "points": [self._point(group) for group in self.groups],
            "lines": [
                {"seat": line.seat, "text": text, "changes": list(line.changes)}
                for line, text in zip(self.lines, self.told())
            ],
            "events": len(self.events),
            "searched": bool(self.events and self.events[-1].get("more")),
            "correctable": self.table.can_correct(),
            "over": "GameOver" in self.points[0]["pending"],
        }

    def _cards(self, cards: list[int]) -> list[dict[str, str]]:
        return [self._card(self.voice.kinds[card]) for card in cards]

    def _card(self, kind: str) -> dict[str, str]:
        title, english = CARDS[kind]
        return {"kind": kind, "name": title, "english": english, "suit": self.voice.suits[kind]}

    def told(self) -> list[str]:
        """Le righe della cronaca."""
        return [contract(ln.text.rstrip(":")) for ln in self.lines]

    def _board(self, game: dict[str, Any]) -> dict[str, Any]:
        """La mappa coi pezzi: i nodi sono le radure e poi le foreste."""
        clearings = game["map"]["clearings"]
        nodes = [
            {"name": capital(bare(self.voice.clearing(game, node))), "pieces": [asdict(p) for p in here.values()]}
            for node, here in enumerate(self.voice.places(game))
        ]
        for node, (x, y) in zip(nodes, node_spots(self.setup.map)):
            node.update(x=x, y=y)
        for node, clearing in zip(nodes, clearings):
            node.update(suit=clearing["suit"], slots=clearing["slots"])
        paths = [[a, b] for a, around in enumerate(game["map"]["adjacent"]) for b in around if a < b]
        return {
            "nodes": nodes,
            "paths": paths,
            **{k: game["map"][k] for k in ("closed_paths", "rivers", "ferry", "tower")},
        }

    def _point(self, group: list[int]) -> dict[str, Any]:
        """Una cosa che può essere successa: la domanda, le risposte, le carte da riconoscere."""
        p = self.points[group[0]]
        pending, game = p["pending"], p["game"]
        point: dict[str, Any] = {"changes": p.get("changes", []), "seat": None, "prompt": "", "choices": []}
        if p["unknown"]:
            zone = p["unknown"][0]
            where, whose = (zone, None) if isinstance(zone, str) else next(iter(zone.items()))
            count = p["unknown"].count(zone)
            if where == "Hand" and whose == self.setup.viewer:
                one, many = "Quale carta ti è arrivata in mano?", "Quali carte ti sono arrivate in mano?"
            else:
                one, many = (f"{self._place(where, whose)}: {what}" for what in ("quale carta?", "quali carte?"))
            point["prompt"] = one if count == 1 else f"{many} Ne mancano {count}"
            cards = sorted({c for i in group for c in self.table.candidates(self.points[i]["index"], 0)})
            point["cards"] = [self._card(self.voice.kinds[c]) for c in cards]
            point["all_cards"] = [self._card(k) for k in dict.fromkeys(self.voice.kinds)]
            return point
        if "GameOver" in pending:
            names = " e ".join(self.voice.seats[w] for w in pending["GameOver"]["winners"])
            point["prompt"] = capital(f"{names}: partita vinta")
            return point
        step, params = step_of(p["steps"][-1])
        if "Chance" in pending:
            chance = pending["Chance"]
            point["chance"] = self._chance_input(chance, game, params)
            point["prompt"] = point["chance"]["prompt"]
            point["choices"] = [self._choice(game, None, step, params, a) for a in p["answers"]]
            return point
        player = _decider(p)
        point["seat"] = player
        point["prompt"] = self.prompt(p)
        answers = sorted({a for i in group for a in self.points[i]["answers"]})
        # la rinuncia di un altro non si dice: si va al punto dopo
        last = any(self.points[i]["last"] for i in group)
        point["choices"] = [
            self._choice(game, player, step, params, a) for a in answers if last or self.names[a] not in SILENT
        ]
        return point

    def _place(self, where: str, whose: int | None) -> str:
        if where in ("Hand", "Supporters", "Crafted", "Shown") and whose is not None:
            what = {"Hand": "In mano", "Supporters": "Fra i Sostenitori", "Crafted": "Fabbricata", "Shown": "Mostrata"}
            return contract(f"{what[where]} a {self.voice.seats[whose]}")
        return ZONES[where]

    def _choice(
        self, game: dict[str, Any], player: int | None, step: str, params: dict[str, Any], answer: int
    ) -> dict[str, Any]:
        action = self.names[answer]
        kind, _, value = action.partition(":")
        choice: dict[str, Any] = {"action": action}
        if kind == "card":
            return {**choice, "card": self._card(value)}
        assert player is not None, f"{action} non è una carta"
        choice["label"] = self.voice.label(game, player, step, params, action)
        if kind in ("clearing", "forest"):
            choice["node"] = int(value) + (len(game["board"]) if kind == "forest" else 0)
        return choice

    def _chance_input(
        self, chance: str | dict[str, Any], game: dict[str, Any], params: dict[str, Any]
    ) -> dict[str, Any]:
        """Che cosa chiedere per un evento casuale. Con `slots` la pagina fa scegliere una delle `options`
        per ognuno, al massimo `each` volte la stessa."""
        name = chance if isinstance(chance, str) else next(iter(chance))
        nodes = [capital(bare(self.voice.clearing(game, node))) for node in range(len(self.voice.places(game)))]
        clearings, forests = nodes[: len(game["board"])], nodes[len(game["board"]) :]
        suits = [{"value": s, "label": capital(SUITS[s])} for s in SUIT_MARKERS]
        match name:
            case "BattleDice":
                return {"kind": name, "prompt": "Che cosa dicono i dadi?"}
            case "RandomCard":
                return {"kind": name, "prompt": "Quale carta è stata presa a caso?"}
            case "Shuffle":
                return {"kind": name, "prompt": "Il mazzo è finito: si rimescolano gli scarti"}
            case "SuitMarkers":
                return {"kind": name, "prompt": "Quale seme ha ogni radura?", "slots": clearings,
                        "options": suits, "each": 4}
            case "MobDie":
                return {"kind": name, "prompt": "Che cosa dice il dado della folla?", "options": suits}
            case "Quests":
                quests = [{"value": i, "label": q} for i, q in enumerate(self.voice.quests)]
                return {"kind": name, "prompt": "Quali tre missioni sono scoperte?", "slots": ["", "", ""],
                        "options": quests, "each": 1}
            case "FirstVagabond":
                return {"kind": name, "prompt": "Quale Vagabondo si prepara per primo?",
                        "options": [{"value": 0, "label": "Quello che gioca prima"}, {"value": 1, "label": "L'altro"}]}
        keepers = game["players"][params["player"]]["state"]["Keepers"]
        match name:
            case "Relics":
                relics = [{"value": r, "label": capital(bare(name))} for r, name in RELICS.items()]
                return {"kind": name, "prompt": "Quale reliquia c'è in ogni foresta?", "slots": forests,
                        "options": relics, "each": 4}
            case "RelicForests":
                far = [
                    forest
                    for forest, place in zip(forests, game["map"]["forests"])
                    if not any(game["board"][c]["warriors"][params["player"]] for c in place["clearings"])
                ]
                return {"kind": name, "prompt": "Dove va ogni reliquia rimasta?",
                        "slots": [capital(bare(RELICS[relic])) for relic in keepers["pile"]][: len(far)],
                        "options": [{"value": i, "label": forest} for i, forest in enumerate(far)], "each": 1}
            case "RelicValue":
                unseen = keepers["unseen"][RELIC_MARKERS.index(params["relic"])]
                return {"kind": name, "prompt": "Quanto vale la reliquia scoperta?",
                        "options": [{"value": sum(unseen[:v]), "label": str(v + 1)} for v, n in enumerate(unseen) if n]}
        raise ValueError(f"evento casuale sconosciuto: {name}")


ZONES = {
    "Discard": "Negli scarti",
    "Available": "Dominio disponibile",
    "Crafted": "Fabbricata",
    "Dominance": "Dominio attivato",
    "Decree": "Nel Decreto",
    "LostSouls": "Fra le Anime Perdute",
    "Shown": "Mostrata",
    "Retinue": "Nel Seguito",
}


def _decider(point: dict[str, Any]) -> int | None:
    decision = point["pending"].get("Decision")
    return decision["player"] if decision else None


@cache
def node_spots(name: str) -> list[tuple[float, float]]:
    """Dove si disegna ogni nodo, da 0 a 1 sulla plancia: le radure dove sono davvero, e ogni foresta nel
    punto fra le sue radure più lontano da radure e sentieri."""
    data = json.loads((DATA / "maps" / f"{name}.json").read_text())
    clearings = [BOARD_CLEARINGS[name][c] for c in range(len(data["clearings"]))]
    at = np.array(clearings)
    axis = np.linspace(0.0, 1.0, 101)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    start, end = np.moveaxis(at[data["paths"] + data["closed_paths"]], 1, 0)
    along = ((grid[:, None] - start) * (end - start)).sum(-1) / ((end - start) ** 2).sum(-1)
    nearest = start + np.clip(along, 0.0, 1.0)[..., None] * (end - start)
    from_paths = np.linalg.norm(grid[:, None] - nearest, axis=-1).min(axis=1)
    # una radura disegnata ha un raggio di circa 0,09, e subito sopra il suo nome
    from_clearings = np.linalg.norm(grid[:, None] - at, axis=-1).min(axis=1) - 0.09
    from_names = np.linalg.norm(grid[:, None] - (at - (0.0, 0.11)), axis=-1).min(axis=1) - 0.03
    room = np.minimum(np.minimum(from_paths, from_clearings), from_names)
    spots = []
    for forest in data["forests"]:
        corners = at[forest["clearings"]]
        middle = corners.mean(axis=0)
        around = corners[np.argsort(np.arctan2(*(corners - middle).T[::-1]))]
        a, b = around, np.roll(around, -1, axis=0)
        crosses = (a[:, 1] > grid[:, None, 1]) != (b[:, 1] > grid[:, None, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            x = a[:, 0] + (grid[:, None, 1] - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
        inside = (crosses & (grid[:, None, 0] < x)).sum(axis=1) % 2 == 1
        x, y = grid[np.where(inside, room, -1.0).argmax()]
        spots.append((float(x), float(y)))
    return clearings + spots


def markers(kinds: list[str], order: tuple[str, ...], total: int | None = None) -> list[int]:
    """La permutazione di segnalini, quattro per tipo in ordine di `order`, che mette `kinds` nell'ordine
    dato; quelli avanzati vanno in fondo."""
    left = {kind: [4 * i + k for k in range(4)] for i, kind in enumerate(order)}
    try:
        chosen = [left[kind].pop(0) for kind in kinds]
    except (KeyError, IndexError):
        raise ValueError("i segnalini sono quattro per tipo") from None
    rest = [marker for kind in order for marker in left[kind]]
    if total is None and rest:
        raise ValueError("manca qualche segnalino")
    return chosen + rest
