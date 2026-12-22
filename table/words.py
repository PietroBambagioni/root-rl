"""Testi in italiano di mosse, carte e pezzi per la pagina del tavolo (PLAN.md T6.2).

Ogni passo del motore che fa una domanda ha qui la domanda e il modo di raccontare la risposta. Le
risposte di una mossa si mettono in fila in una riga sola: "Marcia da Volpe 1 a Topo 5 con 3 guerrieri".
"""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "data"

MAPS = {"fall": "Autunno", "winter": "Inverno", "lake": "Lago", "mountain": "Montagna"}
# i nomi che nelle frasi vogliono l'articolo ce l'hanno già davanti
FACTIONS = {
    "marquise": "la Marchesa",
    "eyrie": "le Aquile",
    "alliance": "l'Alleanza",
    "vagabond": "il Vagabondo",
    "lizard": "le Lucertole",
    "riverfolk": "la Compagnia",
    "duchy": "il Ducato",
    "corvid": "i Corvi",
    "hundreds": "le Centurie",
    "keepers": "i Custodi",
}
SUITS = {"fox": "volpe", "rabbit": "coniglio", "mouse": "topo", "bird": "uccello"}
ITEMS = {
    "Boot": "gli stivali",
    "Sack": "il sacco",
    "Crossbow": "la balestra",
    "Hammer": "il martello",
    "Sword": "la spada",
    "Teapot": "la teiera",
    "Goldstack": "le monete",
    "Torch": "la torcia",
}
# titolo in italiano e quello stampato sulle carte inglesi
CARDS: dict[str, tuple[str, str]] = {
    "bird_royalclaim": ("Pretesa reale", "Royal Claim"),
    "fox_favorofthefoxes": ("Favore delle volpi", "Favor of the Foxes"),
    "bird_armstrader": ("Mercante d'armi", "Arms Trader"),
    "fox_foxfolksteel": ("Acciaio delle volpi", "Foxfolk Steel"),
    "mouse_sword": ("Spada", "Sword"),
    "bird_brutaltactics": ("Tattiche brutali", "Brutal Tactics"),
    "bird_crossbow": ("Balestra", "Crossbow"),
    "fox_anvil": ("Incudine", "Anvil"),
    "mouse_crossbow": ("Balestra", "Crossbow"),
    "bird_armorers": ("Armerie", "Armorers"),
    "mouse_favorofthemice": ("Favore dei topi", "Favor of the Mice"),
    "fox_standanddeliver": ("Imboscata ai viandanti", "Stand and Deliver!"),
    "mouse_scoutingparty": ("Esploratori", "Scouting Party"),
    "bird_birdybindle": ("Fagotto", "Birdy Bindle"),
    "bunny_roottea": ("Tè di radici", "Root Tea"),
    "bunny_smugglerstrail": ("Sentiero dei contrabbandieri", "Smuggler's Trail"),
    "fox_gentlyusedknapsack": ("Zaino usato", "Gently Used Knapsack"),
    "fox_roottea": ("Tè di radici", "Root Tea"),
    "mouse_mouseinasack": ("Topo nel sacco", "Mouse-in-a-Sack"),
    "mouse_roottea": ("Tè di radici", "Root Tea"),
    "bird_sappers": ("Genieri", "Sappers"),
    "mouse_codebreakers": ("Decifratori", "Codebreakers"),
    "fox_taxcollector": ("Esattore", "Tax Collector"),
    "bunny_favoroftherabbits": ("Favore dei conigli", "Favor of the Rabbits"),
    "bunny_bakesale": ("Vendita di dolci", "Bake Sale"),
    "fox_protectionracket": ("Pizzo", "Protection Racket"),
    "mouse_investments": ("Investimenti", "Investments"),
    "bunny_betterburrowbank": ("Banca della tana", "Better Burrow Bank"),
    "bunny_cobbler": ("Calzolaio", "Cobbler"),
    "bunny_commandwarren": ("Covo di comando", "Command Warren"),
    "bird_woodlandrunners": ("Corridori del bosco", "Woodland Runners"),
    "bunny_avisittofriends": ("Visita agli amici", "A Visit to Friends"),
    "fox_travelgear": ("Attrezzi da viaggio", "Travel Gear"),
    "mouse_travelgear": ("Attrezzi da viaggio", "Travel Gear"),
    "bird_ambush": ("Imboscata", "Ambush!"),
    "bird_dominance": ("Dominio", "Dominance"),
    "bunny_ambush": ("Imboscata", "Ambush!"),
    "bunny_dominance": ("Dominio", "Dominance"),
    "fox_ambush": ("Imboscata", "Ambush!"),
    "fox_dominance": ("Dominio", "Dominance"),
    "mouse_ambush": ("Imboscata", "Ambush!"),
    "mouse_dominance": ("Dominio", "Dominance"),
}
QUESTS = {
    "errand": "Commissione",
    "fundraising": "Raccolta fondi",
    "giveaspeech": "Discorso",
    "logisticshelp": "Aiuto con le scorte",
    "repairashed": "Capanno da riparare",
    "escort": "Scorta",
    "expelbandits": "Banditi da cacciare",
    "fendoffabear": "Orso da respingere",
    "guardduty": "Turno di guardia",
}
LEADERS = {"Builder": "Costruttore", "Charismatic": "Carismatico", "Commander": "Comandante", "Despot": "Despota"}
COLUMNS = {"Recruit": "Reclutare", "Move": "Muovere", "Battle": "Combattere", "Build": "Costruire"}
CHARACTERS = {
    "Thief": "Ladro (Thief)",
    "Tinker": "Stagnino (Tinker)",
    "Ranger": "Ranger",
    "Vagrant": "Girovago (Vagrant)",
    "Arbiter": "Arbitro (Arbiter)",
    "Scoundrel": "Canaglia (Scoundrel)",
    "Adventurer": "Avventuriero (Adventurer)",
    "Harrier": "Albanella (Harrier)",
    "Ronin": "Ronin",
}
RELICS = {"Figure": "la statuetta", "Tablet": "la tavoletta", "Jewelry": "il gioiello"}
PIECES = {
    "Sawmill": "la segheria",
    "Workshop": "l'officina",
    "Recruiter": "il reclutatore",
    "Roost": "il posatoio",
    "Base(Fox)": "la Base volpe",
    "Base(Rabbit)": "la Base coniglio",
    "Base(Mouse)": "la Base topo",
    "Keep": "il Mastio",
    "Wood": "il legno",
    "Sympathy": "la Simpatia",
    "Garden": "il giardino",
    "TradePost": "la stazione commerciale",
    "Citadel": "la cittadella",
    "Market": "il mercato",
    "Tunnel": "il tunnel",
    "Plot": "il complotto coperto",
    "Bomb": "la bomba",
    "Snare": "la trappola",
    "Extortion": "l'estorsione",
    "Raid": "l'incursione",
    "Stronghold": "la roccaforte",
    "Mob": "la folla",
}
RELATIONS = ("Indifferente", "Amichevole 1", "Amichevole 2", "Alleato")
SERVICES = {"HandCard": "di una carta", "Riverboats": "delle barche", "Mercenaries": "dei mercenari"}
BUTTONS = {
    "EndDaylight": "Fine del Giorno",
    "ResolveDecree": "Avanti col Decreto",
    "TaxCollector": "Esattore: toglie un guerriero",
    "EndBirdsong": "Fine dell'Alba",
    "RoyalClaim": "Pretesa reale",
    "StandAndDeliver": "Imboscata ai viandanti",
    "ActivateDominance": "Dominio attivato",
    "TakeDominance": "Dominio preso",
    "Craft": "Fabbricazione:",
    "Battle": "Battaglia",
    "March": "Marcia",
    "Recruit": "Reclutamento",
    "Build": "Costruzione",
    "Overwork": "Straordinari",
    "SpendBird": "Un'azione in più spendendo",
    "OpenPath": "Sentiero aperto",
    "Codebreakers": "Decifratori:",
    "Mobilize": "Mobilitazione:",
    "Train": "Addestramento",
    "EndOperations": "Fine delle operazioni",
    "Move": "Movimento",
    "Organize": "Organizzazione",
    "Explore": "Esplorazione",
    "Repair": "Riparazione:",
    "Strike": "Colpo",
    "Aid": "Aiuto",
    "Quest": "Missione:",
    "QuestScore": "per i punti",
    "QuestDraw": "per due carte",
    "Special": "Azione speciale",
    "Crusade": "Crociata, battaglia",
    "CrusadeMove": "Crociata, movimento",
    "Convert": "Conversione",
    "Sanctify": "Santificazione",
    "Score": "Rituale dei punti",
    "Sacrifice": "Sacrificio",
    "EndServices": "Nessun servizio",
    "BuyCard": "Compra una carta:",
    "BuyRiverboats": "Compra le barche",
    "BuyMercenaries": "Compra i mercenari",
    "DrawCard": "Pesca una carta",
    "TradePost": "Stazione commerciale",
    "Export": "esportata",
    "TakeFerry": "col Traghetto",
    "Swim": "a nuoto",
    "Dig": "Scavo",
    "Sway": "Convince",
    "Foremole": "il Capomastro",
    "Captain": "il Capitano",
    "Marshal": "il Maresciallo",
    "Brigadier": "il Brigadiere",
    "Banker": "il Banchiere",
    "Mayor": "il Sindaco",
    "DuchessOfMud": "la Duchessa del Fango",
    "BaronOfDirt": "il Barone della Terra",
    "EarlOfStone": "il Conte di Pietra",
    "Plot": "Complotto",
    "Trick": "Inganno",
    "Expose": "Esposizione",
    "Advance": "Avanzata",
    "Hoard": "nel Tesoro",
    "Scrap": "tolto per i punti",
    "Loot": "Saccheggio",
    "Warlord": "col Signore della Guerra",
    "RollMob": "Tira ancora il dado",
    "Decline": "No",
    "Bitter": "Amareggiato (Bitter)",
    "Grandiose": "Grandioso (Grandiose)",
    "Jubilant": "Giubilante (Jubilant)",
    "Lavish": "Sfarzoso (Lavish)",
    "Relentless": "Implacabile (Relentless)",
    "Rowdy": "Turbolento (Rowdy)",
    "Stubborn": "Testardo (Stubborn)",
    "Wrathful": "Iroso (Wrathful)",
    "Delve": "Battaglia e scavo",
    "LateMove": "Secondo movimento",
    "Recover": "Recupero",
    "Gather": "Carte aggiunte al Seguito:",
    "Shift": "Carta spostata nel Seguito:",
}
RETINUE = {"Move": "la prima colonna", "Delve": "la seconda colonna", "Recover": "la terza colonna"}


@dataclass(frozen=True)
class Ask:
    """Una domanda del motore: come si fa, e come si raccontano la risposta e la rinuncia."""

    prompt: str
    say: str = "{x}"
    decline: str = "No"
    head: bool = False  # apre una riga nuova


STEPS: dict[str, Ask] = {
    # movimento e battaglia (Law 4)
    "MoveOrigin": Ask("Da dove si muove?", "da {the}", "Nessun altro movimento"),
    "MoveDestination": Ask("Verso dove?", "a {the}"),
    "MoveCount": Ask("Con quanti guerrieri?", "con {x} guerrieri"),
    "Crossing": Ask("Come attraversa il lago?"),
    "BattleClearing": Ask("Dove combatte?", "in {x}"),
    "BattleDefender": Ask("Contro chi?", "contro {the}"),
    "BattleAmbush": Ask("Gioca un'imboscata?", "Gioca {x}", "Nessuna imboscata", head=True),
    "BattleFoil": Ask("Annulla l'imboscata?", "Annulla l'imboscata con {x}", "Non la annulla", head=True),
    "BattleEffects": Ask("Usa una carta in battaglia?", "Usa {x}", "Nessuna carta", head=True),
    "RemovePieces": Ask("Quale pezzo toglie per primo?", "Toglie {the}", head=True),
    "Craft": Ask("Quale carta fabbrica?", decline="Basta fabbricare"),
    "CraftPay": Ask("Con quale pezzo paga?", "col pezzo in {x}"),
    "Favor": Ask("Quale radura svuota per prima?", "svuota {x}"),
    "DiscardDown": Ask("Quale carta scarta?", "Scarta {x}", head=True),
    # Dominio e carte con effetto (Law 3.3, 4.1)
    "ActivateDominance": Ask("Quale Dominio?", ": {x}"),
    "TakeDominance": Ask("Quale Dominio?", ": {x}"),
    "SpendForDominance": Ask("Quale carta spende?", "spendendo {x}"),
    "BirdsongCards": Ask("Che cosa fa nell'Alba?", head=True),
    "StandAndDeliver": Ask("A chi prende la carta?", "contro {the}"),
    "CommandWarren": Ask("Covo di comando: dove combatte?", "Covo di comando, battaglia in {x}",
                         "Nessuna battaglia", head=True),
    "BetterBurrowBank": Ask("Banca della tana: chi pesca con lui?", "Banca della tana, pesca anche {the}", head=True),
    "TaxCollector": Ask("Da dove toglie il guerriero?", "da {x}"),
    "Codebreakers": Ask("Di chi guarda la mano?", "guarda la mano di {the}"),
    "OpenPathFrom": Ask("Quale sentiero? Una radura", "fra {x}"),
    "OpenPathTo": Ask("L'altra radura del sentiero", "e {x}"),
    "OpenPathCard": Ask("Quale carta spende?", "spendendo {x}"),
    "Daylight": Ask("Che cosa fa nel Giorno?", head=True),
    # Marchesa (Law 6)
    "MarquiseKeep": Ask("In quale angolo va il Mastio?", "Mastio in {x}", head=True),
    "MarquiseStartingBuilding": Ask("Dove va {the_piece}?", "{piece} in {x}", head=True),
    "MarquisePlace": Ask("Dove va {the_piece}?", "{piece} in {x}", head=True),
    "FieldHospital": Ask("Ospedali da campo: quale carta spende?", "Ospedali da campo con {x}",
                         "Niente ospedali", head=True),
    "SpendBird": Ask("Quale uccello spende?"),
    "MarquiseBuildClearing": Ask("Dove costruisce?", "in {x}"),
    "MarquiseBuildKind": Ask("Che cosa costruisce?", ": {x}"),
    "MarquisePayWood": Ask("Da dove toglie il legno?", "col legno di {x}"),
    "OverworkCard": Ask("Quale carta spende?", "con {x}"),
    "OverworkClearing": Ask("In quale segheria?", "in {x}"),
    # Aquile (Law 7)
    "EyrieCorner": Ask("In quale angolo parte?", "Partenza in {x}", head=True),
    "EyrieLeader": Ask("Quale leader?", "Leader {x}", head=True),
    "EyrieNewRoost": Ask("Dove va il nuovo posatoio?", "Nuovo posatoio in {x}", head=True),
    "DecreeAdd": Ask("Quale carta aggiunge al Decreto?", "Decreto: {x}", "Nessun'altra carta", head=True),
    "DecreeAddColumn": Ask("In quale colonna?", "in {x}"),
    "DecreeResolve": Ask("Decreto, {column}: quale carta risolve?", "Decreto, {column} con {x}", head=True),
    "DecreeTarget": Ask("In quale radura?", "in {x}"),
    # Alleanza (Law 8)
    "AllianceRevolt": Ask("Rivolta: dove?", "Rivolta in {x}", "Nessuna Rivolta", head=True),
    "AllianceSpread": Ask("Simpatia: dove?", "Simpatia in {x}", "Nessun'altra Simpatia", head=True),
    "SpendSupporters": Ask("Quale sostenitore spende?", "spendendo {x}"),
    "DiscardSupporters": Ask("Quale sostenitore scarta?", "Scarta il sostenitore {x}", head=True),
    "Mobilize": Ask("Quale carta va fra i Sostenitori?"),
    "Train": Ask("Quale carta spende?", "con {x}"),
    "MilitaryOperations": Ask("Operazioni militari: che cosa fa?", head=True),
    "AllianceRecruit": Ask("Dove recluta?", "in {x}"),
    "Organize": Ask("Dove?", "in {x}"),
    "Outrage": Ask("Oltraggio: quale carta dà all'Alleanza?", "Oltraggio, dà {x}", head=True),
    # Vagabondo (Law 9)
    "VagabondCharacter": Ask("Quale personaggio?", "Personaggio: {x}", head=True),
    "VagabondForest": Ask("In quale foresta parte?", "Partenza in {the}", head=True),
    "VagabondRefresh": Ask("Quale oggetto scopre?", "Scopre {the}", head=True),
    "VagabondSlip": Ask("Sgattaiola da qualche parte?", "Sgattaiola in {the}", "Resta dov'è", head=True),
    "VagabondCapacity": Ask("Troppi oggetti: quale toglie?", "Toglie {the}", head=True),
    "VagabondMove": Ask("Dove va?", "in {x}"),
    "VagabondRepair": Ask("Quale oggetto ripara?"),
    "VagabondStrike": Ask("Chi colpisce?", "contro {the}"),
    "VagabondStrikePiece": Ask("Quale pezzo toglie?", ": {x}"),
    "VagabondAid": Ask("Chi aiuta?", "a {the}"),
    "VagabondAidCard": Ask("Quale carta dà?", "dando {x}"),
    "VagabondAidExhaust": Ask("Quale oggetto esaurisce?", "esaurendo {the}"),
    "VagabondAidTake": Ask("Quale oggetto prende?", "e prende {the}", "Nessun oggetto"),
    "VagabondAllyMove": Ask("Quale alleato lo segue?", "con {the}", "Nessun alleato"),
    "VagabondAllyCount": Ask("Con quanti guerrieri dell'alleato?", "({x} guerrieri)"),
    "VagabondBattleAlly": Ask("Con quale alleato combatte?", "insieme a {the}", "Da solo"),
    "VagabondAllyHits": Ask("Quanti colpi prende l'alleato?", "{x} colpi all'alleato", head=True),
    "VagabondCoalition": Ask("Con chi forma la coalizione?", "in coalizione con {the}"),
    "VagabondSteal": Ask("A chi ruba?", ": ruba a {the}"),
    "VagabondDayLabor": Ask("Quale carta riprende dagli scarti?", ": riprende {x}"),
    "VagabondImprovise": Ask("Con quale oggetto improvvisa?", "improvvisando con {the}"),
    "VagabondEnlist": Ask("Arruola l'Arbitro?", "Arruola {the}", "Non arruola l'Arbitro", head=True),
    "VagabondGlide": Ask("Dove plana?", ": plana in {x}"),
    "VagabondInstigate": Ask("Chi costringe ad attaccare?", ": fa attaccare {the}"),
    "VagabondInstigateDefender": Ask("Chi si difende?", "contro {the}"),
    "VagabondExplore": Ask("Quale oggetto prende dalla rovina?", ": {x}", "Nessun oggetto"),
    "VagabondSwiftStrike": Ask("Colpo rapido?", "Colpo rapido con {the}", "Nessun colpo rapido", head=True),
    "VagabondDamage": Ask("Quale oggetto danneggia?", "Danneggia {the}", head=True),
    "VagabondQuest": Ask("Quale missione?"),
    "VagabondQuestReward": Ask("Quale ricompensa?"),
    # Lucertole (Law 10)
    "Lizard.Corner": Ask("In quale angolo parte?", "Partenza in {x}", head=True),
    "Lizard.Outcast": Ask("Quale seme è l'Emarginato?", "Emarginato: {x}", head=True),
    "Lizard.Conspiracies": Ask("Quale Cospirazione?", head=True),
    "Lizard.CrusadeBattle": Ask("Dove combatte?", "in {x}"),
    "Lizard.CrusadeMove": Ask("Da dove muove?", "da {x}"),
    "Lizard.CrusadeFollowUp": Ask("Combatte dopo il movimento?", "e battaglia contro {the}", "Nessuna battaglia"),
    "Lizard.ConvertClearing": Ask("Dove converte?", "in {x}"),
    "Lizard.ConvertTarget": Ask("Quale guerriero?", "di un guerriero di {the}"),
    "Lizard.SanctifyClearing": Ask("Dove santifica?", "in {x}"),
    "Lizard.SanctifyTarget": Ask("Quale edificio?", ": {x}"),
    "Lizard.Ritual": Ask("Quale carta mostra o spende?", "con {x}"),
    "Lizard.BuildClearing": Ask("Dove costruisce il giardino?", "in {x}"),
    "Lizard.RecruitClearing": Ask("Dove recluta?", "in {x}"),
    # Compagnia (Law 11)
    "Riverfolk.Setup": Ask("Dove va il guerriero?", "Guerriero in {x}", head=True),
    "Riverfolk.SetPrice": Ask("Prezzo {service}?", "Prezzo {service}: {x}", head=True),
    "Riverfolk.Commit": Ask("Di chi è il fondo che impegna?", "(fondo di {the})"),
    "Riverfolk.SpendToRecruit": Ask("Di chi è il fondo che spende?", "col fondo di {the}"),
    "Riverfolk.Recruit": Ask("Dove va il guerriero?", "in {x}"),
    "Riverfolk.TradePost": Ask("Dove va la stazione commerciale?", "in {x}"),
    "Riverfolk.CraftCard": Ask("Quale carta?"),
    "Riverfolk.CraftOrExport": Ask("La fabbrica o la esporta?"),
    "Riverfolk.CraftTrack": Ask("Su quale tracciato impegna il fondo?", "tracciato {x}"),
    "Riverfolk.CraftFund": Ask("Di chi è il fondo?", "(fondo di {the})"),
    "Riverfolk.Disruption": Ask("Quale fondo toglie?", "Toglie un fondo di {the}", head=True),
    "Riverfolk.Services": Ask("Compra servizi dalla Compagnia?", head=True),
    "Riverfolk.BuyCard": Ask("Quale carta compra?"),
    "Riverfolk.PayItems": Ask("Con quale oggetto paga?", "pagando con {the}"),
    # Ducato (Law 12)
    "Duchy.Corner": Ask("In quale angolo parte?", "Partenza in {x}", head=True),
    "Duchy.BuildCard": Ask("Quale carta mostra?", "mostrando {x}"),
    "Duchy.BuildClearing": Ask("Dove costruisce?", "in {x}"),
    "Duchy.BuildKind": Ask("Che cosa costruisce?", ": {x}"),
    "Duchy.DigCard": Ask("Quale carta spende?", "con {x}"),
    "Duchy.DigRemove": Ask("Quale tunnel toglie?", "togliendo il tunnel di {x}"),
    "Duchy.DigClearing": Ask("Dove scava?", "in {x}"),
    "Duchy.DigMove": Ask("Quanti guerrieri escono dalla Tana?", "con {x} guerrieri"),
    "Duchy.Brigadier": Ask("Il Brigadiere muove o combatte?", ": {x}"),
    "Duchy.SecondBattle": Ask("Dove combatte ancora?", "e battaglia in {x}", "Nessun'altra battaglia"),
    "Duchy.Banker": Ask("Quale carta spende?", "con {x}", "Basta carte"),
    "Duchy.Mayor": Ask("Quale ministro copia?", ": copia {the}"),
    "Duchy.SwayMinister": Ask("Quale ministro convince?", "{the}"),
    "Duchy.SwayCard": Ask("Quale carta mostra?", "con {x}"),
    "Duchy.PriceOfFailure": Ask("Quale ministro perde?", "Perde {the}", head=True),
    # Corvi (Law 13)
    "Corvid.Scatter": Ask("Dove va il guerriero?", "Guerriero in {x}", head=True),
    "Corvid.Flip": Ask("Quale complotto scopre?", "Scopre il complotto in {x}", "Nessun altro complotto", head=True),
    "Corvid.RecruitCard": Ask("Quale carta spende per reclutare?", "Reclutamento con {x}", "Nessun reclutamento",
                              head=True),
    "Corvid.RecruitSuit": Ask("In quale seme recluta?", "nelle radure {x}"),
    "Corvid.Muster": Ask("Dove va il guerriero?", "in {x}"),
    "Corvid.PlotClearing": Ask("Dove va il complotto?", "in {x}"),
    "Corvid.PlotKind": Ask("Quale complotto?", ": {x}"),
    "Corvid.TrickFrom": Ask("Quale complotto scambia?", "fra {x}"),
    "Corvid.TrickTo": Ask("Con quale?", "e {x}"),
    "Corvid.Exert": Ask("Quale azione invece di pescare?", head=True),
    "Corvid.ExposeClearing": Ask("Quale complotto?", "in {x}"),
    "Corvid.ExposeCard": Ask("Quale carta mostra?", "mostrando {x}"),
    "Corvid.ExposeGuess": Ask("Che cosa dice che è?", ": dice {x}"),
    "Corvid.LastExposure": Ask("Esposizione prima della fine del turno?", "Esposizione in {x}", "Nessuna Esposizione",
                               head=True),
    # Centurie (Law 14)
    "Hundreds.Corner": Ask("In quale angolo parte?", "Partenza in {x}", head=True),
    "Hundreds.RazeItem": Ask("Quale oggetto prende dalla rovina?", "Dalla rovina prende {the}", head=True),
    "Hundreds.MobClearing": Ask("Dove va la folla?", "Folla in {x}", head=True),
    "Hundreds.Garrison": Ask("Dove va il guerriero?", "Guerriero in {x}", head=True),
    "Hundreds.Anoint": Ask("Dove va il Signore della Guerra?", "Signore della Guerra in {x}", head=True),
    "Hundreds.Mood": Ask("Quale umore?", "Umore: {x}", head=True),
    "Hundreds.Lavish": Ask("Quale oggetto toglie?", "Toglie {the}", "Nessun altro oggetto", head=True),
    "Hundreds.Overflow": Ask("Tracciato pieno: quale oggetto toglie?", "togliendo {the}"),
    "Hundreds.Trade": Ask("Nel Tesoro o per i punti?"),
    "Hundreds.WarlordMoves": Ask("Il Signore della Guerra va con loro?", decline="senza il Signore della Guerra"),
    "Hundreds.WarlordFalls": Ask("È caduto anche il Signore della Guerra?", "Cade il Signore della Guerra",
                                 "Il Signore della Guerra resta", head=True),
    "Hundreds.BuildClearing": Ask("Dove costruisce?", "in {x}"),
    "Hundreds.BuildCard": Ask("Quale carta spende?", "con {x}"),
    "Hundreds.AdvanceMove": Ask("Dove avanza?", "a {x}", "senza muoversi"),
    "Hundreds.AdvanceCount": Ask("Con quanti guerrieri?", "con {x} guerrieri"),
    "Hundreds.AdvanceBattle": Ask("Contro chi combatte?", "e battaglia contro {the}", "senza battaglia"),
    "Hundreds.LootChoice": Ask("Saccheggia?", decline="Nessun Saccheggio", head=True),
    "Hundreds.Loot": Ask("Quale oggetto prende?", "Saccheggio: {x}", head=True),
    "Hundreds.Bitter": Ask("Amareggiato: da dove toglie una folla?", "Toglie la folla di {x}", "Nessuna folla",
                           head=True),
    "Hundreds.Incite": Ask("Dove incita la folla?", "Folla incitata in {x}", "Nessun'altra folla", head=True),
    "Hundreds.InciteCard": Ask("Quale carta spende?", "con {x}"),
    "Hundreds.Jubilant": Ask("Tira ancora il dado della folla?", decline="Non tira più", head=True),
    # Custodi (Law 15)
    "Keepers.Corner": Ask("In quale angolo parte?", "Partenza in {x}", head=True),
    "Keepers.Outpost": Ask("In quale radura vicina?", "e in {x}"),
    "Keepers.Encamp": Ask("Dove si accampa?", "Accampamento in {x}", "Nessun altro accampamento", head=True),
    "Keepers.EncampKind": Ask("Quale stazione?", ": {x}"),
    "Keepers.Decamp": Ask("Dove leva il campo?", "Leva il campo in {x}", "Nessun altro campo", head=True),
    "Keepers.DecampKind": Ask("Quale stazione?", ": {x}"),
    "Keepers.Recruit": Ask("Dove recluta?", "Reclutamento in {x}", "Nessun altro reclutamento", head=True),
    "Keepers.RecruitCard": Ask("Quale carta spende?", "con {x}"),
    "Keepers.ActClearing": Ask("In quale radura?", "in {x}"),
    "Keepers.ActSuit": Ask("Quale carta del Seguito usa?", "con una carta {x}"),
    "Keepers.DelveForest": Ask("In quale foresta scava?", "scavando in {the}", "senza scavare"),
    "Keepers.DelveRelic": Ask("Quale reliquia?", ": {x}"),
    "Keepers.Recover": Ask("Quale reliquia recupera?", ": {x}", "Nessun'altra reliquia"),
    "Keepers.Carry": Ask("Quale reliquia porta con sé?", "portando {the}", "Nessun'altra reliquia"),
    "Keepers.Trophy": Ask("In quale foresta va la reliquia?", "Reliquia in {the}", head=True),
    "Keepers.Gather": Ask("Seguito: aggiunge carte o ne sposta una?", decline="Seguito com'è", head=True),
    "Keepers.GatherCard": Ask("Quale carta aggiunge?", decline="Nessun'altra carta"),
    "Keepers.GatherColumn": Ask("In quale colonna?", "in {the}"),
    "Keepers.ShiftFrom": Ask("Da quale colonna?", "da {the}"),
    "Keepers.ShiftSuit": Ask("Quale carta?", "carta {x}"),
    "Keepers.ShiftTo": Ask("In quale colonna?", "a {the}"),
}

STARTING_BUILDINGS = ("Sawmill", "Workshop", "Recruiter")
ARTICLES = re.compile(r"^(il|lo|la|i|gli|le) |^l'")
CONTRACTIONS = {"di": "de", "a": "a", "da": "da", "in": "ne", "su": "su"}
PREPOSITIONS = re.compile(r"\b(di|a|da|in|su) (il|lo|la|l'|i|gli|le)(?: |(?<='))")


@dataclass(frozen=True)
class Pieces:
    """Pezzi uguali in una radura o in una foresta."""

    name: str
    count: int
    shape: str  # warriors, building, token, pawn, ruin
    seat: int | None  # di chi sono


def bare(noun: str) -> str:
    """Il nome senza articolo: "la spada" → "spada"."""
    return ARTICLES.sub("", noun)


def capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def contract(text: str) -> str:
    """Preposizioni articolate e singolari: "di le Aquile" → "delle Aquile"."""

    def articulated(match: re.Match[str]) -> str:
        preposition, article = CONTRACTIONS[match[1]], match[2]
        if article == "il":
            return preposition + "l "
        if article == "i":
            return preposition + "i "
        if article == "gli":
            return preposition + "gli "
        return preposition + "l" + article + ("" if article == "l'" else " ")

    text = PREPOSITIONS.sub(articulated, text)
    return re.sub(r"\b1 guerrieri\b", "1 guerriero", text)


def step_of(step: str | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Nome e parametri di un passo del JSON del motore: `{"Corvid": {"player": 1, "step": {"PlotKind":
    {"clearing": 3}}}}` → `("Corvid.PlotKind", {"player": 1, "clearing": 3})`."""
    if isinstance(step, str):
        return step, {}
    ((name, params),) = step.items()
    inner = params.get("step")
    if inner is None:
        return name, params
    if isinstance(inner, str):
        return f"{name}.{inner}", params
    ((kind, more),) = inner.items()
    return f"{name}.{kind}", {**params, **(more if isinstance(more, dict) else {"value": more})}


def card_kinds() -> list[str]:
    """Il tipo di ogni carta del mazzo base, per id."""
    cards = json.loads((DATA / "cards" / "base.json").read_text())
    return [card["id"] for card in cards for _ in range(card["count"])]


def quest_name(quest: dict[str, Any]) -> str:
    items = " e ".join(bare(ITEMS[item.capitalize()]) for item in quest["items"])
    return f"{QUESTS[quest['id'].split('_')[-1]]} ({SUITS[quest['suit']]}: {items})"


class Voice:
    """I nomi delle cose di una partita: servono le fazioni ai posti e i semi delle radure."""

    def __init__(self, factions: list[str]) -> None:
        self.kinds = card_kinds()
        self.suits = {c["id"]: c["suit"] for c in json.loads((DATA / "cards" / "base.json").read_text())}
        self.quests = [quest_name(q) for q in json.loads((DATA / "cards" / "quests.json").read_text())]
        # due Vagabondi si distinguono col posto
        self.seats = [
            f"{FACTIONS[f]} {seat + 1}" if factions.count(f) > 1 else FACTIONS[f] for seat, f in enumerate(factions)
        ]

    def card(self, card: int | str) -> str:
        kind = self.kinds[card] if isinstance(card, int) else card
        return f"{CARDS[kind][0]} ({SUITS[self.suits[kind]]})"

    def clearing(self, game: dict[str, Any], node: int) -> str:
        """Le radure hanno seme e numero, da 1 come sulla mappa della pagina; le foreste una lettera."""
        clearings = game["map"]["clearings"]
        if node >= len(clearings):
            return f"la foresta {chr(ord('A') + node - len(clearings))}"
        suit = clearings[node]["suit"]
        return f"{SUITS[suit].capitalize() if suit else 'Radura'} {node + 1}"

    def piece(self, kind: str) -> str:
        if kind in PIECES:
            return PIECES[kind]
        relics = re.findall("Figure|Tablet|Jewelry", kind)
        if kind.startswith("Waystation"):
            front, back = (bare(RELICS[r]) for r in relics)
            return f"la stazione {front} (dietro {back})"
        relic, value = RELICS[relics[0]], kind[-1]
        covered = " coperto" if relic.startswith("il ") else " coperta"
        return relic + (covered if value == "0" else f" da {value}")

    def noun(self, game: dict[str, Any], player: int, step: str, action: str) -> str:
        """Il nome di una risposta (`clearing:3`, `player:1` relativo a chi decide...), con l'articolo se
        nelle frasi lo vuole."""
        kind, _, value = action.partition(":")
        match kind:
            case "clearing":
                return self.clearing(game, int(value))
            case "forest":
                return self.clearing(game, len(game["map"]["clearings"]) + int(value))
            case "burrow":
                return "la Tana"
            case "number":
                return value
            case "player":
                return self.seats[(player + int(value)) % len(self.seats)]
            case "leader":
                return LEADERS[value]
            case "column":
                return COLUMNS[value]
            case "suit":
                return SUITS[value.lower()]
            case "character":
                return CHARACTERS[value]
            case "quest":
                return self.quests[int(value)]
            case "card":
                return self.card(value)
            case "piece":
                return self.piece(value)
            case "item":
                item, state, *ruin = value.split(":")
                worn = {"exhausted": "a faccia in giù", "damaged": "fra i danneggiati"}
                marks = [text for word, text in worn.items() if word in state] + (["R"] if ruin else [])
                return ITEMS[item] + (f" ({', '.join(marks)})" if marks else "")
            case "button" if step in ("Keepers.GatherColumn", "Keepers.ShiftFrom", "Keepers.ShiftTo"):
                return RETINUE[value]
            case "button":
                return BUTTONS[value]
        raise ValueError(f"azione senza nome: {action!r}")

    def ask(self, step: str, params: dict[str, Any]) -> Ask:
        """La domanda di un passo, con i suoi parametri già al loro posto."""
        ask = STEPS[step]
        words: dict[str, str] = {}
        if step == "MarquiseStartingBuilding":
            words["the_piece"] = PIECES[STARTING_BUILDINGS[params["index"]]]
        elif step == "MarquisePlace":
            words["the_piece"] = "il guerriero" if params["what"] == "Warrior" else PIECES["Wood"]
        elif step == "DecreeResolve":
            words["column"] = COLUMNS[params["column"]]
        elif step == "Riverfolk.SetPrice":
            words["service"] = SERVICES[params["value"]]
        else:
            return ask
        words["piece"] = capital(bare(words.get("the_piece", "")))
        fill = lambda text: text.format(x="{x}", the="{the}", **words)  # noqa: E731
        return Ask(fill(ask.prompt), fill(ask.say), ask.decline, ask.head)

    def label(self, game: dict[str, Any], player: int, step: str, params: dict[str, Any], action: str) -> str:
        """Il testo di un pulsante."""
        if action in ("pass", "button:Decline"):
            return capital(self.ask(step, params).decline)
        return capital(bare(self.noun(game, player, step, action)).rstrip(":"))

    def tell(self, game: dict[str, Any], player: int, step: str, params: dict[str, Any], action: str) -> str:
        """Il pezzo di frase che racconta la risposta."""
        ask = self.ask(step, params)
        if action in ("pass", "button:Decline"):
            return ask.decline
        noun = self.noun(game, player, step, action)
        # nel Decreto si può anche usare una carta invece di risolvere la colonna
        say = "{x}" if step == "DecreeResolve" and action.startswith("button:") else ask.say
        return contract(say.format(x=bare(noun) if "{x}" in say and noun[:1].islower() else noun, the=noun))

    # --- quello che si vede ---------------------------------------------------------------------

    def facts(self, game: dict[str, Any], seat: int) -> dict[str, str]:
        """La plancia di un giocatore, voce per voce."""
        player = game["players"][seat]
        facts = {"punti": str(player["vp"]), "carte in mano": str(player["hand_size"])}
        if player["dominance"] is not None:
            facts["Dominio"] = self.card(player["dominance"])
        if player["faction"] != "Vagabond":
            facts["guerrieri in riserva"] = str(player["warrior_supply"])
        facts["carte fabbricate"] = self._list(self.card(c) for c in player["crafted"])
        facts["oggetti fabbricati"] = self._list(bare(ITEMS[i.capitalize()]) for i in player["items"])
        state = player["state"]
        if isinstance(state, dict):
            ((faction, state),) = state.items()
            facts.update(getattr(self, f"_{faction.lower()}")(game, state, player))
        return {name: value for name, value in facts.items() if value}

    def _list(self, names: Any) -> str:
        """I nomi con quante volte ci sono: "spada, stivali ×2"."""
        counts: dict[str, int] = {}
        for name in names:
            counts[name] = counts.get(name, 0) + 1
        return ", ".join(name if n == 1 else f"{name} ×{n}" for name, n in sorted(counts.items()))

    def _suit_of(self, card: Any) -> str:
        """Il seme di una carta del Decreto o del Seguito: Visir e Servitori fedeli sono uccelli."""
        return SUITS[self.suits[self.kinds[card["Card"]]]] if isinstance(card, dict) else SUITS["bird"]

    def _by_seat(self, warriors: list[int]) -> str:
        return ", ".join(f"{bare(name)} {n}" for name, n in zip(self.seats, warriors) if n)

    def _eyrie(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        facts = {"leader": LEADERS.get(state["leader"] or "", "")}
        for name, cards in zip(COLUMNS.values(), state["decree"]):
            facts[f"Decreto, {name}"] = self._list(self._suit_of(c) for c in cards)
        return facts

    def _alliance(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        return {"Sostenitori": str(player["supporters_size"]), "ufficiali": str(state["officers"])}

    def _vagabond(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        ready, down, damaged = [], [], []
        for item, counts in zip(ITEMS.values(), state["items"]):
            # stati in ordine: scoperto, a faccia in giù, danneggiato, danneggiato a faccia in giù; poi con la R
            for i, n in enumerate(counts):
                name = bare(item) + (" a faccia in giù" if i & 3 == 3 else "")
                (damaged if i & 2 else down if i & 1 else ready).extend([name] * n)
        relations = [
            f"{bare(name)} {'Ostile' if r == 'Hostile' else RELATIONS[r['Track']]}"
            for name, r in zip(self.seats, state["relationships"])
            if r == "Hostile" or r["Track"]
        ]
        return {
            "personaggio": CHARACTERS.get(state["character"] or "", ""),
            "oggetti": self._list(ready),
            "oggetti a faccia in giù": self._list(down),
            "oggetti danneggiati": self._list(damaged),
            "relazioni": ", ".join(relations),
            "missioni fatte": self._list(self.quests[q] for q in state["completed"]),
            "in coalizione con": "" if state["coalition"] is None else self.seats[state["coalition"]],
        }

    def _lizard(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        outcast = SUITS.get(state["outcast"] or "", "")
        return {
            "Accoliti": str(state["acolytes"]),
            "Emarginato": f"{outcast} odiato" if state["hated"] else outcast,
            "Anime Perdute": self._list(self.card(c) for c in state["lost_souls"]),
            "carte mostrate": self._list(self.card(c) for c in state["revealed"]),
        }

    def _riverfolk(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        tracks = [sum(owners) for owners in zip(*state["tracks"])]
        return {
            "prezzi (carta, barche, mercenari)": ", ".join(map(str, state["prices"])),
            "pagamenti": self._by_seat(state["payments"]),
            "fondi": self._by_seat(state["funds"]),
            "fondi impegnati": self._by_seat(state["committed"]),
            "fondi sui tracciati": self._by_seat(tracks),
        }

    def _duchy(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        ministers = list(BUTTONS)[list(BUTTONS).index("Foremole") :]
        swayed = [bare(BUTTONS[m]) for m, there in zip(ministers, state["swayed"]) if there]
        return {
            "guerrieri nella Tana": str(state["burrow"]),
            "ministri": ", ".join(swayed),
            "carte mostrate": self._list(self.card(c) for c in state["revealed"]),
        }

    def _corvid(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        mine = [(node, plot) for node, plot in enumerate(state["hidden"]) if plot]
        return {
            "complotti coperti": ", ".join(f"{bare(PIECES[plot])} in {self.clearing(game, n)}" for n, plot in mine),
            "complotti piazzati nel turno": str(state["placed"]),
        }

    def _hundreds(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        return {"umore": BUTTONS[state["mood"]]}

    def _keepers(self, game: dict[str, Any], state: dict[str, Any], player: dict[str, Any]) -> dict[str, str]:
        facts = {
            f"Seguito, {bare(name)}": self._list(self._suit_of(c) for c in cards)
            for name, cards in zip(RETINUE.values(), state["retinue"])
        }
        recovered = [bare(r) for r, n in zip(RELICS.values(), state["recovered"]) for _ in range(n)]
        return {**facts, "reliquie recuperate": self._list(recovered)}

    def places(self, game: dict[str, Any]) -> list[dict[str, Pieces]]:
        """Che cosa c'è in ogni radura e in ogni foresta, per nome."""
        places: list[dict[str, Pieces]] = [{} for _ in game["map"]["clearings"] + game["map"]["forests"]]

        def put(node: int, name: str, shape: str, seat: int | None = None, count: int = 1) -> None:
            name = contract(name)
            there = places[node].get(name)
            places[node][name] = Pieces(name, (there.count if there else 0) + count, shape, seat)

        # Law 14.2.2: il motore conta il Signore della Guerra fra i guerrieri, ma al tavolo è un'altra pedina
        warlords = [(p["state"]["Hundreds"]["warlord"] if "Hundreds" in p["state"] else None) for p in game["players"]]
        for node, clearing in enumerate(game["board"]):
            for seat, (n, warlord) in enumerate(zip(clearing["warriors"], warlords)):
                n -= warlord == node
                if n:
                    put(node, f"guerrieri di {self.seats[seat]}", "warriors", seat, n)
            for shape in ("building", "token"):
                for piece in clearing[f"{shape}s"]:
                    put(node, bare(self.piece(json_piece(piece["kind"]))), shape, piece["owner"])
            if clearing["ruin"]:
                put(node, "rovina", "ruin")
            if clearing["scorched"]:
                put(node, "Terra bruciata", "ruin")
        for seat, player in enumerate(game["players"]):
            state = player["state"]
            if "Vagabond" in state and state["Vagabond"]["pawn"] is not None:
                put(state["Vagabond"]["pawn"], f"pedina di {self.seats[seat]}", "pawn", seat)
            elif "Hundreds" in state and state["Hundreds"]["warlord"] is not None:
                put(state["Hundreds"]["warlord"], "Signore della Guerra", "pawn", seat)
            elif "Keepers" in state:
                for forest, relics in enumerate(state["Keepers"]["forests"]):
                    for kind, value in relics:
                        put(len(game["board"]) + forest, bare(self.piece(f"Relic{kind}{value}")), "token", seat)
        return places

    def changes(self, before: dict[str, Any], after: dict[str, Any]) -> list[str]:
        """Che cosa è cambiato sul tavolo, in parole: per controllare i pezzi veri, e per distinguere due
        cose che possono essere successe."""
        changes = []
        for node, (old, new) in enumerate(zip(self.places(before), self.places(after))):
            name = capital(bare(self.clearing(after, node)))
            for what in sorted(old | new):
                a, b = (there[what].count if what in there else 0 for there in (old, new))
                if a != b:
                    changes.append(contract(f"{name}: {what} {b} ({b - a:+d})"))
        for seat, name in enumerate(self.seats):
            old, new = self.facts(before, seat), self.facts(after, seat)
            for what in old | new:
                a, b = old.get(what, ""), new.get(what, "")
                # i guerrieri in riserva si contano da soli
                if a == b or what == "guerrieri in riserva":
                    continue
                changes.append(f"{capital(bare(name))}: {what}{difference(a, b)}")
        added = list(after["discard"])
        for card in before["discard"]:
            if card in added:
                added.remove(card)
        if added:
            changes.append(f"Negli scarti: {self._list(self.card(c) for c in added)}")
        for quest in after["quests"]:
            if quest not in before["quests"]:
                changes.append(f"Nuova missione: {self.quests[quest]}")
        if after["current"] != before["current"]:
            changes.append(contract(f"Tocca a {self.seats[after['current']]}"))
        return changes


def difference(before: str, after: str) -> str:
    """Come cambia una voce della plancia: un numero, un elenco come quelli di `Voice._list`, o altro."""
    if before.isdigit() and after.isdigit():
        return f" {after} ({int(after) - int(before):+d})"
    old, new = (Counter(entries(text)) for text in (before, after))
    if len(old) < 2 and len(new) < 2:
        return f": {after or 'niente'}"
    changed = [(sign, name, n) for sign, some in (("+", new - old), ("−", old - new)) for name, n in some.items()]
    return " " + ", ".join(sign + (name if n == 1 else f"{name} ×{n}") for sign, name, n in changed)


def entries(text: str) -> Iterator[str]:
    """Le voci di un elenco: "spada, stivali ×2" → spada, stivali, stivali."""
    for entry in filter(None, text.split(", ")):
        name, _, n = entry.partition(" ×")
        yield from [name] * int(n or 1)


def json_piece(kind: str | dict[str, Any]) -> str:
    """Un pezzo nel JSON del motore col nome che ha fra le azioni: `{"Base": "fox"}` → `Base(Fox)`."""
    if isinstance(kind, str):
        return kind
    ((name, more),) = kind.items()
    if name == "Base":
        return f"Base({more.capitalize()})"
    return name + "".join(str(m) for m in more)
