"""Che cosa si può correggere a mano di una radura o di un giocatore (PLAN.md T6.2).

Ogni voce ha un numero e le due correzioni che lo portano su e giù, oppure dei pulsanti con la loro
correzione. Le correzioni sono nel JSON di `Correction` (`engine/root-engine/src/correct.rs`); se al tavolo
non può essere così lo dice il motore.
"""
from __future__ import annotations

from typing import Any

from table.session import Session
from table.words import FACTIONS, ITEMS, bare, capital, contract, json_piece

# i pezzi di ogni fazione, come li scrive il motore; la Base è quella del seme della radura
PIECES: dict[str, list[dict[str, Any]]] = {
    "marquise": [
        *({"Building": building} for building in ("Sawmill", "Workshop", "Recruiter")),
        *({"Token": token} for token in ("Wood", "Keep")),
    ],
    "eyrie": [{"Building": "Roost"}],
    "alliance": [{"Building": "Base"}, {"Token": "Sympathy"}],
    "lizard": [{"Building": "Garden"}],
    "riverfolk": [{"Token": "TradePost"}],
    "duchy": [{"Building": "Citadel"}, {"Building": "Market"}, {"Token": "Tunnel"}],
    "corvid": [{"Token": "Plot"}],
    "hundreds": [{"Building": "Stronghold"}, {"Token": "Mob"}],
}
ON_BOARD = {"alliance": "ufficiali", "lizard": "Accoliti", "duchy": "guerrieri nella Tana"}
ITEM_STATES = ("scoperti", "a faccia in giù", "danneggiati", "danneggiati e a faccia in giù")
GOAL = 30  # Law 3.1: a questi punti si è già vinto


def entry(label: str, seat: int, count: int, less: Any = None, more: Any = None) -> dict[str, Any]:
    return {"label": capital(contract(label)), "seat": seat, "count": count, "less": less, "more": more}


def choice(label: str, seat: int, *buttons: tuple[str, Any]) -> dict[str, Any]:
    """Una voce senza numero: per ogni pulsante la sua correzione."""
    return {"label": capital(contract(label)), "seat": seat, "buttons": buttons}


def counter(label: str, seat: int, count: int, name: str, **where: Any) -> dict[str, Any]:
    """Una voce che si corregge dicendo quanti sono."""

    def change(n: int) -> dict[str, Any]:
        return {name: {**where, "count": n}}

    return entry(label, seat, count, change(count - 1) if count else None, change(count + 1))


def node_fixes(session: Session, node: int) -> dict[str, Any]:
    game, voice = session.points[0]["game"], session.voice
    places = voice.places(game)
    here = places[node]
    entries = []
    clearing = node < len(game["board"])
    for seat, faction in enumerate(session.setup.factions):
        name = voice.seats[seat]
        if faction == "vagabond":
            label = f"pedina di {name}"
            if contract(label) not in here:
                entries.append(choice(label, seat, ("Mettila qui", {"Pawn": node})))
            continue
        if not clearing:
            continue
        if faction == "hundreds":
            label = "Signore della Guerra"
            move = ("Toglilo", {"Pawn": None}) if label in here else ("Mettilo qui", {"Pawn": node})
            entries.append(choice(label, seat, move))
        warriors = f"guerrieri di {name}"
        there = here.get(contract(warriors))
        entries.append(counter(warriors, seat, there.count if there else 0, "Warriors", clearing=node))
        suit = game["map"]["clearings"][node]["suit"]
        for piece in PIECES.get(faction, []):
            ((shape, kind),) = piece.items()
            kind = {"Base": suit} if kind == "Base" else kind
            label = bare(voice.piece(json_piece(kind)))
            count = here[label].count if label in here else 0
            entries.append(counter(label, seat, count, "Pieces", piece={shape: kind}, clearing=node))
            if kind == "Plot" and seat == session.setup.viewer:
                entries[-1]["more"] = None  # di un proprio complotto in più servirebbe il tipo
    return {"title": capital(bare(voice.clearing(game, node))), "entries": entries}


def seat_fixes(session: Session, seat: int) -> dict[str, Any]:
    game, voice = session.points[0]["game"], session.voice
    player, faction = game["players"][seat], session.setup.factions[seat]
    state = next(iter(player["state"].values())) if isinstance(player["state"], dict) else {}
    vp, entries = player["vp"], []
    # Law 3.3.1, 9.2.8: con un Dominio attivo, o in coalizione, non si è più sul tracciato
    if player["dominance"] is None and state.get("coalition") is None:
        less, more = ({"Points": n} if 0 <= n < GOAL else None for n in (vp - 1, vp + 1))
        entries.append(entry("punti", seat, vp, less, more))
    if faction in ON_BOARD:
        warriors = {"alliance": "officers", "lizard": "acolytes", "duchy": "burrow"}[faction]
        entries.append(counter(ON_BOARD[faction], seat, state[warriors], "Warriors", clearing=None))

    def cards(label: str, where: str, known: list[int], size: int, supporters: bool) -> None:
        """Una carta in più viene dal mazzo; una in meno ci torna, o è finita negli scarti e lì si nomina."""

        def lose(card: int | None, discarded: bool) -> dict[str, Any]:
            return {"Lose": {"supporters": supporters, "card": card, "discarded": discarded}}

        hidden = size > len(known)
        fewer, more = lose(None, False) if hidden else None, {"Draw": {"supporters": supporters}}
        entries.append(entry(label, seat, size, fewer, more))
        if hidden:
            entries.append(choice(f"{where}: una carta coperta", seat, ("Scarta", lose(None, True))))
        for card in dict.fromkeys(known):
            times = f" ×{known.count(card)}" if known.count(card) > 1 else ""
            name = f"{where}: {voice.card(card)}{times}"
            entries.append(choice(name, seat, ("Nel mazzo", lose(card, False)), ("Scarta", lose(card, True))))

    cards("carte in mano", "in mano", player["hand"], player["hand_size"], False)
    if faction == "alliance":
        cards("Sostenitori", "Sostenitori", state["supporters"], player["supporters_size"], True)
    if faction == "vagabond":
        # prima gli oggetti che ha
        for item, counts in sorted(zip(ITEMS, state["items"]), key=lambda owned: not any(owned[1])):
            for i, count in enumerate(counts):
                exhausted, damaged, ruin = (bool(i & bit) for bit in (1, 2, 4))
                if ruin and not count:
                    continue  # Law 9.7.2: la R sugli oggetti delle rovine conta solo con due Vagabondi
                name = f"{bare(ITEMS[item])}{' (R)' * ruin}: {ITEM_STATES[i % 4]}"
                flags = {"exhausted": exhausted, "damaged": damaged, "ruin": ruin}
                entries.append(counter(name, seat, count, "Items", item=item.lower(), state=flags))
    return {"title": capital(bare(FACTIONS[faction])), "entries": entries}
