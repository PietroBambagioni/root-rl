"""Verifica dell'indice delle regole e delle classi di tuber-canis in docs/code_index.md (T1.2).

Criterio "fatto quando" (PLAN.md T1.2):
- Ogni capitolo della Law, dal 4 al 15, ha le sue classi in `tuber-canis` elencate in `docs/code_index.md`.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOC_PATH = ROOT / "docs" / "code_index.md"

# Capitoli 4..15 della Law of Root e classi C# di riferimento in tuber-canis
LAW_CHAPTERS_4_TO_15: dict[int, tuple[str, list[str]]] = {
    4: ("Key Actions", ["CraftAbility", "MovePieces", "PerformBattle", "ChooseAmbushCards", "DiceRoll"]),
    5: ("Setup", ["SetupPlayers", "PlayerSetupActionUtils", "SetupAdvancedPlayers", "StartGamePhase"]),
    6: ("Marquise de Cat", ["MarquiseDeCatPlayer", "FieldHospitalResolution", "OverworkAbility", "BuildAbility", "MarchAbility", "RecruitAbility"]),
    7: ("Eyrie Dynasties", ["EyrieDynastiesPlayer", "ChooseBirdsongDecrees", "EyrieDynastiesDaylightRunDecree", "TurmoilResolution", "LoyalVizier"]),
    8: ("Woodland Alliance", ["WoodlandAlliancePlayer", "Revolt", "SpreadSympathy", "Outrage", "OrganizeAbility", "MobilizeAbility", "TrainAbility"]),
    9: ("Vagabond", ["VagabondPlayer", "SlipAction", "VagabondAidAbility", "VagabondExploreAbility", "VagabondQuestAbility", "VagabondStrikeAbility", "VagabondRepairAbility"]),
    10: ("Lizard Cult", ["LizardCultPlayer", "SetInitialOutcast", "CultConvertAbility", "CultSanctifyAbility", "CultScoreAbility", "CultSacrificeAbility"]),
    11: ("Riverfolk Company", ["RiverfolkCompanyPlayer", "CommitFunds", "SetRiverfolkPrices", "BuyRiverfolkServices", "RiverfolkEstablishTradePostAbility", "RiverfolkExportAbility"]),
    12: ("Underground Duchy", ["UndergroundDuchyPlayer", "DuchyBuildingDestroyed", "DuchySwayMinisterAction", "DuchyDigAbility", "DuchyBuildAbility"]),
    13: ("Corvid Conspiracy", ["CorvidConspiracyPlayer", "ExposureAbility", "CorvidPlotAbility", "CorvidTrickAbility", "FlipPlotAction", "RecruitInMatchingSuit"]),
    14: ("Lord of the Hundreds", ["LordOfTheHundredsPlayer", "HundredsAdvanceAbility", "HundredsAnointAbility", "ChangeMood", "HundredsInciteAbility", "LootItemFromDefender"]),
    15: ("Keepers in Iron", ["KeepersInIronPlayer", "KeepersEncampAbility", "KeepersDecampAbility", "KeepersBattleDelveAbility", "KeepersMoveRecoverAbility", "KeepersSelectRetinueAbility"]),
}


def _split_chapters(md_text: str) -> dict[int, str]:
    """Divide docs/code_index.md per sezioni di capitolo (`## Capitolo <N>` o `## <N>.`)."""
    header_re = re.compile(r"^##\s+(?:Capitolo\s+)?(\d+)[\.\s—:-]", re.MULTILINE)
    matches = list(header_re.finditer(md_text))
    sections: dict[int, str] = {}
    for i, m in enumerate(matches):
        ch_num = int(m.group(1))
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md_text)
        sections[ch_num] = md_text[start:end]
    return sections


def test_code_index_exists_and_has_chapters_4_to_15() -> None:
    """Ogni capitolo della Law dal 4 al 15 deve avere una sezione dedicata con le classi di tuber-canis."""
    assert DOC_PATH.is_file(), "Manca docs/code_index.md"
    text = DOC_PATH.read_text()
    sections = _split_chapters(text)

    for ch, (title_kw, expected_classes) in LAW_CHAPTERS_4_TO_15.items():
        assert ch in sections, f"Manca il Capitolo {ch} ({title_kw}) in docs/code_index.md"
        sec = sections[ch]
        assert title_kw.lower() in sec.lower(), f"Il Capitolo {ch} non cita {title_kw!r}"
        sub_refs = re.findall(rf"\b{ch}\.\d+(?:\.\d+)?\b", sec)
        assert len(sub_refs) >= 3, f"Il Capitolo {ch} deve mappare le sotto-sezioni della Law ({ch}.x)"
        for cls_name in expected_classes:
            assert cls_name in sec, f"Capitolo {ch}: manca riferimento a {cls_name!r}"


def test_code_index_referenced_cs_files_exist_locally() -> None:
    """Se il dump Cpp2IL è presente in locale, ogni percorso `.cs` citato deve esistere davvero."""
    assert DOC_PATH.is_file()
    text = DOC_PATH.read_text()
    candidates = [
        ROOT / "extracted" / "cpp2il-cs" / "DiffableCs" / "tuber-canis",
        Path("/Users/pietrobambagioni/VSCode Projects/project/root agent/extracted/cpp2il-cs/DiffableCs/tuber-canis"),
    ]
    dump_dir = next((p for p in candidates if p.is_dir()), None)
    if dump_dir is None:
        pytest.skip("Dump Cpp2IL non presente in locale")

    all_cs_names = {p.stem for p in dump_dir.rglob("*.cs")}
    cited_cs = re.findall(r"`([A-Za-z0-9_/`]+\.cs)`", text)
    assert len(cited_cs) >= 150, f"Troppo pochi file .cs elencati ({len(cited_cs)})"
    for entry in cited_cs:
        if "/" in entry:
            assert (dump_dir / entry).is_file(), f"Percorso non trovato in tuber-canis: {entry}"
        else:
            stem = entry[:-3]
            assert stem in all_cs_names, f"Classe non trovata in tuber-canis: {entry}"
