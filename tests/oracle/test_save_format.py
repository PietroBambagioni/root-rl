"""Verifica della documentazione del formato dei salvataggi in docs/save_format.md (T1.5)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DOC_PATH = ROOT / "docs" / "save_format.md"

# Tutti i 126 ID attributo osservati nei salvataggi del gioco digitale
# (extracted/saves/, extracted/saves_root-oracle/, extracted/t24a_backup/)
OBSERVED_SAVE_ATTR_IDS: set[int] = {
    10020, 10140, 10330, 10362, 10363,
    100080, 100082, 100083, 100085, 100086, 100087, 100088, 100100, 100101,
    190088, 190089,
    300093,
    500000, 500001, 500002, 500003, 500004, 500005, 500006, 500007, 500008,
    500009, 500010, 500011, 500012, 500013, 500014, 500015, 500016, 500017,
    500018, 500019, 500021, 500022, 500023, 500024, 500025, 500026, 500027,
    500031, 500032, 500033, 500034, 500035, 500037, 500038, 500039, 500040,
    500042, 500044, 500047, 500048, 500058, 500060, 500062, 500066, 500067,
    500069, 500070, 500071, 500073, 500076, 500077, 500083, 500085, 500090,
    500091, 500092, 500098, 500101, 500102, 500103, 500107, 500112, 500114,
    500117, 500120, 500122, 500124, 500150, 500152, 500153, 500155, 500156,
    500157, 500159, 500160, 500180, 500181, 500182, 500184, 500186, 500189,
    500192, 500198, 500220, 500224, 500227, 500229, 500232, 500233, 500238,
    500239, 500240, 500241, 500244, 500253,
    510000, 510001, 510004,
    520002,
    600002, 600003, 600004, 600005,
    610032,
    979797, 989898,
    1200070, 1200105, 1200106,
}


def parse_attribute_table(md_text: str) -> dict[int, dict[str, str]]:
    """Estrae tutte le righe delle tabelle markdown con ID attributo numerico nella prima colonna."""
    table: dict[int, dict[str, str]] = {}
    row_re = re.compile(r"^\|\s*`?(\d+)`?\s*\|(.+)\|\s*$")
    for line in md_text.splitlines():
        m = row_re.match(line.strip())
        if not m:
            continue
        aid = int(m.group(1))
        cols = [c.strip() for c in m.group(2).split("|")]
        if len(cols) >= 2 and cols[0]:
            table.setdefault(aid, {
                "name": cols[0].strip("`"),
                "type": cols[1].strip("`"),
                "rest": " | ".join(cols[2:]),
            })
    return table


def _collect_ids_from_save(data: dict[str, Any]) -> set[int]:
    """Raccoglie ricorsivamente tutti gli ID attributo presenti in un file di salvataggio."""
    found: set[int] = set()

    def walk_entity(entity: dict[str, Any]) -> None:
        for a in entity.get("attributes", []):
            aid = int(a["name"])
            found.add(aid)
            val = a.get("value")
            if aid == 600003 and isinstance(val, list):
                for item in val:
                    for la in item.get("attributes", []):
                        found.add(int(la["name"]))
            elif aid == 190088 and isinstance(val, list):
                for item in val:
                    for ua in item.get("Attributes", []):
                        found.add(int(ua["name"]))
        for child in entity.get("children", []):
            walk_entity(child)

    if data.get("currentState"):
        walk_entity(data["currentState"]["value"]["entities"])

    for ps in data.get("playerStates", {}).values():
        for act in ps.get("displayActions", []):
            msg = act.get("value", {}).get("msg", {})
            kind = msg.get("name")
            v = msg.get("value", {})
            if kind == "AttributeModified":
                found.add(int(v["attribute"]["name"]))
            elif kind == "EntityIntroduced":
                for attr in v.get("attributeMap", []):
                    found.add(int(attr["name"]))
            elif kind == "EffectPlayed":
                for attr in v.get("effect", {}).get("attributes", []):
                    found.add(int(attr["name"]))
    return found


def test_save_format_doc_exists_and_covers_observed_ids() -> None:
    """docs/save_format.md deve esistere e documentare tutti gli ID presenti nei salvataggi."""
    assert DOC_PATH.is_file(), "Manca docs/save_format.md"
    table = parse_attribute_table(DOC_PATH.read_text())
    missing = OBSERVED_SAVE_ATTR_IDS - set(table.keys())
    assert not missing, f"ID osservati nei salvataggi ma assenti in docs/save_format.md: {sorted(missing)}"
    for aid in OBSERVED_SAVE_ATTR_IDS:
        entry = table[aid]
        assert entry["name"], f"Nome vuoto per l'attributo {aid}"
        assert entry["type"], f"Tipo vuoto per l'attributo {aid}"


def test_save_format_matches_tools_constants() -> None:
    """Tutti gli ID usati in tools/oracle/save_reader.py e tools/oracle/oracle_replay.py devono essere nella tabella."""
    import sys
    tools_dir = str(ROOT / "tools" / "oracle")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import oracle_replay
    import save_reader

    table = parse_attribute_table(DOC_PATH.read_text())
    for label, aid in save_reader.ATTR.items():
        assert aid in table, f"save_reader.ATTR[{label!r}] = {aid} non documentato"
    for aid in oracle_replay.BOOKKEEPING:
        assert aid in table, f"oracle_replay.BOOKKEEPING {aid} non documentato"


def test_save_format_covers_local_extracted_saves() -> None:
    """Se extracted/saves/ è presente in locale, ogni ID nei file .json deve essere documentato."""
    saves_dir = ROOT / "extracted" / "saves"
    if not saves_dir.is_dir():
        return
    save_files = sorted(saves_dir.glob("*.json"))
    if not save_files:
        return
    table = parse_attribute_table(DOC_PATH.read_text())
    all_local_ids: set[int] = set()
    for path in save_files:
        all_local_ids |= _collect_ids_from_save(json.loads(path.read_text()))
    missing = all_local_ids - set(table.keys())
    assert not missing, f"ID trovati in extracted/saves/ ma assenti in docs/save_format.md: {sorted(missing)}"
