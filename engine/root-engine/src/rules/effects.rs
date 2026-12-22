//! Effetti delle carte del mazzo base: permanenti (area di gioco, Law 4.1.3) e Favori
//! (immediati, 4.1.2). Le finestre di uso seguono quelle del gioco digitale: interruzioni in
//! battaglia, inizio fase, attivabili nell'Alba o nel Giorno.

use serde::Serialize;

use crate::cards::CardId;
use crate::factions::eyrie::DecreeAction;
use crate::factions::Faction;
use crate::map::Suit;
use crate::state::{Button, GameState, Step};

pub(crate) const ARMORERS: &str = "bird_armorers";
pub(crate) const SAPPERS: &str = "bird_sappers";
pub(crate) const BRUTAL_TACTICS: &str = "bird_brutaltactics";
pub(crate) const SCOUTING_PARTY: &str = "mouse_scoutingparty";
pub(crate) const TAX_COLLECTOR: &str = "fox_taxcollector";
pub(crate) const CODEBREAKERS: &str = "mouse_codebreakers";
pub(crate) const BETTER_BURROW_BANK: &str = "bunny_betterburrowbank";
pub(crate) const COMMAND_WARREN: &str = "bunny_commandwarren";
pub(crate) const COBBLER: &str = "bunny_cobbler";
pub(crate) const ROYAL_CLAIM: &str = "bird_royalclaim";
pub(crate) const STAND_AND_DELIVER: &str = "fox_standanddeliver";
const FAVORS: [&str; 3] = [
    "fox_favorofthefoxes",
    "bunny_favoroftherabbits",
    "mouse_favorofthemice",
];

/// Effetti scelti nel passo 4.3.4 di una battaglia.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct BattleMods {
    /// Tattiche brutali: un colpo in più per l'attaccante.
    pub brutal: bool,
    /// Genieri: colpi in più per il difensore.
    pub sappers: u8,
    /// Armerie dell'attaccante: ignora i colpi tirati che subisce.
    pub attacker_armorers: bool,
    /// Armerie del difensore.
    pub defender_armorers: bool,
    /// Law V.9.2: Colpo rapido del Ronin, attaccante e difensore.
    pub swift_strike: [bool; 2],
}

impl GameState {
    fn card_kind(&self, id: CardId) -> &str {
        &self.cards.cards[usize::from(id)].kind
    }

    /// La carta permanente `kind` nell'area di gioco del giocatore, se c'è.
    pub(crate) fn crafted_card(&self, player: usize, kind: &str) -> Option<CardId> {
        self.players[player]
            .crafted
            .iter()
            .copied()
            .find(|&c| self.card_kind(c) == kind)
    }

    fn discard_crafted(&mut self, player: usize, card: CardId) {
        self.players[player].crafted.retain(|&c| c != card);
        self.discard_card(card);
    }

    /// Carte che il lato di turno può usare dopo il tiro (Law 4.3.4).
    pub(crate) fn battle_effect_cards(
        &self,
        player: usize,
        attacking: bool,
        mods: BattleMods,
    ) -> Vec<CardId> {
        let mut cards = Vec::new();
        let mut offer = |kind: &str, ok: bool| {
            if let Some(c) = self.crafted_card(player, kind).filter(|_| ok) {
                cards.push(c);
            }
        };
        if attacking {
            // Tattiche brutali: in battaglia come attaccante, un colpo in più; il difensore
            // segna un punto. Resta nell'area di gioco, una volta per battaglia
            offer(BRUTAL_TACTICS, !mods.brutal);
            // Armerie: in battaglia, si scarta per ignorare tutti i colpi tirati subiti
            offer(ARMORERS, !mods.attacker_armorers);
        } else {
            // Genieri: in battaglia come difensore, si scarta per un colpo in più
            offer(SAPPERS, true);
            offer(ARMORERS, !mods.defender_armorers);
        }
        cards
    }

    pub(crate) fn use_battle_effect(
        &mut self,
        player: usize,
        defender: usize,
        card: CardId,
        attacking: bool,
        mods: &mut BattleMods,
    ) {
        match self.card_kind(card) {
            BRUTAL_TACTICS => {
                mods.brutal = true;
                self.score(defender, 1);
            }
            SAPPERS => {
                mods.sappers += 1;
                self.discard_crafted(player, card);
            }
            ARMORERS => {
                if attacking {
                    mods.attacker_armorers = true;
                } else {
                    mods.defender_armorers = true;
                }
                self.discard_crafted(player, card);
            }
            other => unreachable!("{other} non è un effetto di battaglia"),
        }
    }

    /// Favori (immediati): tolgono tutti i pezzi nemici nelle radure del seme (`Step::Favor`).
    pub(crate) fn favor(&mut self, player: usize, card: CardId) -> bool {
        if !FAVORS.contains(&self.card_kind(card)) {
            return false;
        }
        let suit: Suit = self.cards.cards[usize::from(card)].suit;
        let left = (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == Some(suit))
            .fold(0u32, |mask, c| mask | 1 << c);
        self.stack.push(Step::Favor { player, left });
        true
    }

    /// Radure del Favore ancora da svuotare in cui la rimozione ha effetto (pezzi nemici o la
    /// pedina di un Vagabondo nemico, Law 9.2.3). L'ordine lo sceglie chi gioca il Favore, che è
    /// di turno (Law 1.1.3).
    pub(crate) fn favor_options(&self, player: usize, left: u32) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| left & 1 << c != 0)
            .filter(|&c| {
                self.enemies(player).into_iter().any(|e| {
                    self.common_warriors(e, c) > 0
                        || !self.pieces_of(e, c).is_empty()
                        || self.pawn_in(e, c)
                })
            })
            .collect()
    }

    /// Svuota la radura `c` del Favore. Come nel gioco, una radura alla volta: le reazioni (es.
    /// Ospedali da campo, Oltraggio, Basi dell'Alleanza; Law 6.2.3, 8.2.6, 8.2.4) si risolvono
    /// prima della radura dopo. La Law 1.5.4 toglierebbe prima tutti i pezzi e poi farebbe
    /// scattare gli effetti: qui si segue il gioco digitale (scelta di progetto, T4.7). Un punto
    /// per edificio o segnalino tolto (Law 3.2.1). Il danno al Vagabondo (Law 9.2.3) invece
    /// arriva a fine Favore, come nel gioco e come vuole la 1.5.4: va in pila sotto il Favore.
    pub(crate) fn favor_clearing(&mut self, player: usize, left: u32, c: usize) {
        for enemy in self.enemies(player) {
            self.full_removal(enemy, c);
        }
        self.stack.push(Step::Favor {
            player,
            left: left & !(1 << c),
        });
        self.remove_enemy_pieces(player, c, false);
    }

    /// Toglie tutti i pezzi nemici dalla radura (Favori, Terra bruciata V.6.2). Un punto per
    /// edificio o segnalino (Law 3.2.1), le reazioni alla rimozione; il Vagabondo rende Ostili
    /// le fazioni di cui toglie guerrieri (Law 9.2.9.III). `pawn_damage`: danneggia subito il
    /// Vagabondo nemico nella radura (Law 9.2.3).
    /// Law 1.1.3: l'ordine degli effetti simultanei lo sceglierebbe chi è di turno; il motore usa
    /// l'ordine fisso del gioco digitale (oracolo `25c59342`, deciso il 06/12/2026), che non chiede
    /// la scelta e che lo specchio dovrebbe altrimenti indovinare. I guerrieri si tolgono per
    /// primi, quindi le loro reazioni (es. Ospedali da campo) vanno in pila sotto quelle a edifici
    /// e segnalini (es. Oltraggio), che si risolvono prima.
    pub(crate) fn remove_enemy_pieces(&mut self, player: usize, c: usize, pawn_damage: bool) {
        for enemy in self.enemies(player) {
            // Law 11.2.7.III: i mercenari non sono pezzi nemici
            if self.mercenaries() == Some((player, enemy)) {
                continue;
            }
            let w = self.common_warriors(enemy, c);
            self.board[c].warriors[enemy] -= w;
            if w > 0 {
                if self.players[player].faction == Faction::Vagabond {
                    self.warrior_removed_by_vagabond(player, enemy);
                }
                self.warriors_removed(enemy, c, w);
            }
            if pawn_damage {
                self.full_removal(enemy, c);
            }
        }
        for enemy in self.enemies(player) {
            for piece in self.pieces_of(enemy, c) {
                self.remove_piece(player, enemy, c, piece);
            }
        }
    }

    pub(crate) fn others(&self, player: usize) -> Vec<usize> {
        (0..self.players.len()).filter(|&p| p != player).collect()
    }

    /// Law G.8: gli altri giocatori tranne il partner di coalizione (9.2.8).
    pub(crate) fn enemies(&self, player: usize) -> Vec<usize> {
        (0..self.players.len())
            .filter(|&p| self.is_enemy(player, p))
            .collect()
    }

    /// Banca della tana: a inizio Alba tu e un altro giocatore pescate una carta.
    pub(crate) fn birdsong_start(&mut self, player: usize) {
        if self.crafted_card(player, BETTER_BURROW_BANK).is_none() {
            return;
        }
        match self.others(player).as_slice() {
            [other] => self.burrow_bank_draw(player, *other),
            _ => self.stack.push(Step::BetterBurrowBank { player }),
        }
    }

    /// Prima chi ha la carta, poi l'altro (in pila in ordine inverso).
    pub(crate) fn burrow_bank_draw(&mut self, player: usize, other: usize) {
        self.stack.extend([
            Step::Draw {
                player: other,
                n: 1,
            },
            Step::Draw { player, n: 1 },
        ]);
    }

    /// Covo di comando: a inizio Giorno puoi iniziare una battaglia.
    pub(crate) fn daylight_start(&mut self, player: usize) {
        if self.crafted_card(player, COMMAND_WARREN).is_some() {
            self.stack.push(Step::CommandWarren { player });
        }
    }

    /// Calzolaio: a inizio Sera puoi fare un movimento.
    pub(crate) fn evening_start(&mut self, player: usize) {
        if self.crafted_card(player, COBBLER).is_some() {
            self.stack.push(Step::MoveOrigin {
                player,
                optional: true,
            });
        }
    }

    pub(crate) fn stand_and_deliver_targets(&self, player: usize) -> Vec<usize> {
        self.others(player)
            .into_iter()
            .filter(|&p| !self.players[p].hand.is_empty())
            .collect()
    }

    /// Abilità dell'Alba disponibili; la prima chiude il menu.
    pub(crate) fn birdsong_menu(&self, player: usize) -> Vec<Button> {
        let mut menu = vec![Button::EndBirdsong];
        if self.crafted_card(player, ROYAL_CLAIM).is_some() {
            menu.push(Button::RoyalClaim);
        }
        // una volta per Alba, verso un giocatore con almeno una carta
        if self.crafted_card(player, STAND_AND_DELIVER).is_some()
            && !self.turn_state.stood_and_delivered
            && !self.stand_and_deliver_targets(player).is_empty()
        {
            menu.push(Button::StandAndDeliver);
        }
        if self.can_expose(player) {
            menu.push(Button::Expose);
        }
        menu
    }

    pub(crate) fn use_birdsong_card(&mut self, player: usize, button: Button) {
        match button {
            Button::RoyalClaim => {
                if let Some(card) = self.crafted_card(player, ROYAL_CLAIM) {
                    self.discard_crafted(player, card);
                }
                let ruled = (0..self.board.len())
                    .filter(|&c| self.ruler(c) == Some(player))
                    .count();
                // Law 12.2.2: la Tana è una radura che il Ducato governa sempre
                let burrow = self.players[player].faction == Faction::Duchy;
                self.score(player, ruled as u32 + u32::from(burrow));
            }
            Button::Expose => self.start_exposure(player),
            Button::StandAndDeliver => {
                self.turn_state.stood_and_delivered = true;
                match self.stand_and_deliver_targets(player).as_slice() {
                    [only] => self.stack.push(Step::StealCard {
                        player,
                        from: *only,
                        scores: true,
                    }),
                    _ => self.stack.push(Step::StandAndDeliver { player }),
                }
            }
            _ => {}
        }
    }

    /// La carta in posizione `index` passa dalla mano di `from` a quella di `player`; se
    /// `scores`, `from` segna un punto.
    pub(crate) fn steal_card(&mut self, player: usize, from: usize, index: usize, scores: bool) {
        let card = self.players[from].hand.remove(index);
        self.players[player].hand.push(card);
        // la vittima sa quale carta ha perso; dalla mano scoperta della Compagnia (11.2.3) tutti
        let observers = match self.players[from].faction {
            Faction::Riverfolk => u8::MAX,
            _ => 1 << from,
        };
        self.reveal(player, &[card], observers);
        if scores {
            self.score(from, 1);
        }
    }

    pub(crate) fn own_warrior_clearings(&self, player: usize) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| self.common_warriors(player, c) > 0)
            .collect()
    }

    /// Decifratori: una volta nel Giorno.
    pub(crate) fn codebreakers_usable(&self, player: usize) -> bool {
        !self.turn_state.codebroken
            && self.current == player
            && self.crafted_card(player, CODEBREAKERS).is_some()
    }

    /// Esattore: una volta nel Giorno, con almeno un guerriero sulla mappa.
    pub(crate) fn tax_collector_usable(&self, player: usize) -> bool {
        !self.turn_state.tax_collected
            && self.current == player
            && self.crafted_card(player, TAX_COLLECTOR).is_some()
            && !self.own_warrior_clearings(player).is_empty()
    }

    /// Toglie il guerriero e pesca una carta; come nel gioco le reazioni alla rimozione (es.
    /// Ospedali da campo) vengono dopo, quindi si può spendere la carta appena pescata.
    pub(crate) fn tax_collector(&mut self, player: usize, clearing: usize) {
        self.turn_state.tax_collected = true;
        self.board[clearing].warriors[player] -= 1;
        self.warriors_removed(player, clearing, 1);
        self.stack.push(Step::Draw { player, n: 1 });
    }

    /// Menu dell'Eyrie durante il Decreto: prossima carta (o fine del Giorno) e abilità.
    pub(crate) fn decree_menu(
        &self,
        player: usize,
        column: DecreeAction,
        used: [u8; 4],
    ) -> Vec<Button> {
        let finished = column.next().is_none()
            && self
                .decree_remaining(player, column, used)
                .iter()
                .all(|&n| n == 0);
        let mut menu = vec![if finished {
            Button::EndDaylight
        } else {
            Button::ResolveDecree
        }];
        // Law 3.3.1 e 3.3.4: il Dominio si usa in tutto il Giorno, anche a metà Decreto
        menu.extend(self.dominance_buttons(player));
        if self.tax_collector_usable(player) {
            menu.push(Button::TaxCollector);
        }
        if self.open_path_usable(player) {
            menu.push(Button::OpenPath);
        }
        if self.codebreakers_usable(player) {
            menu.push(Button::Codebreakers);
        }
        if self.can_expose(player) {
            menu.push(Button::Expose);
        }
        menu
    }

    /// Esploratori: come attaccante non si subiscono imboscate.
    pub(crate) fn ignores_ambushes(&self, attacker: usize) -> bool {
        self.crafted_card(attacker, SCOUTING_PARTY).is_some()
    }

    pub(crate) fn battle_effects_step(
        attacker: usize,
        defender: usize,
        clearing: usize,
        rolled: [u8; 2],
    ) -> Step {
        Step::BattleEffects {
            attacker,
            defender,
            clearing,
            rolled,
            defender_turn: false,
            mods: BattleMods::default(),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{
        ARMORERS, BETTER_BURROW_BANK, BRUTAL_TACTICS, COBBLER, COMMAND_WARREN, ROYAL_CLAIM,
        SAPPERS, SCOUTING_PARTY, STAND_AND_DELIVER, TAX_COLLECTOR,
    };
    use crate::board::BuildingKind;
    use crate::cards::CardId;
    use crate::state::{Action, Button, Chance, ChanceOutcome, GameState, Pending, Question, Step};
    use crate::testutil::{clear_hand, game, give, place_buildings};

    pub(crate) fn craft_for(g: &mut GameState, player: usize, kind: &str) -> CardId {
        let c = give(g, player, kind);
        g.players[player].hand.retain(|&x| x != c);
        g.players[player].crafted.push(c);
        c
    }

    /// Battaglia del giocatore 0 contro l'1 nella radura 0, tre guerrieri a testa, fino ai dadi.
    fn battle_to_dice(g: &mut GameState) {
        clear_hand(g, 0);
        clear_hand(g, 1);
        g.board[0].warriors = [3, 3, 0, 0, 0];
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Player(1)).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }

    #[test]
    fn armorers_ignore_rolled_hits_taken() {
        // Law 4.3.4 e 4.3.5.III
        let mut g = game(2);
        let armorers = craft_for(&mut g, 1, ARMORERS);
        battle_to_dice(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([3, 2])).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Card {
                    cards: vec![armorers],
                    optional: true
                }
            }
        );
        g.apply(Action::Card(armorers)).unwrap();
        assert_eq!(g.board()[0].warriors[..2], [1, 3]);
        assert!(g.players[1].crafted.is_empty());
        assert!(g.discard().contains(&armorers));
    }

    #[test]
    fn brutal_tactics_and_sappers_add_hits() {
        // Tattiche brutali: un colpo in più, il difensore segna un punto; Genieri: un colpo
        // in più al difensore. Prima l'attaccante, poi il difensore
        let mut g = game(2);
        let brutal = craft_for(&mut g, 0, BRUTAL_TACTICS);
        let sappers = craft_for(&mut g, 1, SAPPERS);
        battle_to_dice(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 1])).unwrap();
        assert!(matches!(g.pending(), Pending::Decision { player: 0, .. }));
        g.apply(Action::Card(brutal)).unwrap();
        assert_eq!(g.vp(1), 1);
        assert!(matches!(g.pending(), Pending::Decision { player: 1, .. }));
        g.apply(Action::Card(sappers)).unwrap();
        assert_eq!(g.board()[0].warriors[..2], [1, 1]);
        // le Tattiche brutali restano, i Genieri si scartano
        assert_eq!(g.players[0].crafted, vec![brutal]);
        assert!(g.players[1].crafted.is_empty());
    }

    #[test]
    fn effects_are_optional() {
        let mut g = game(2);
        craft_for(&mut g, 1, ARMORERS);
        battle_to_dice(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([2, 1])).unwrap();
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.board()[0].warriors[..2], [2, 1]);
    }

    #[test]
    fn scouting_party_attacker_is_not_ambushed() {
        let mut g = game(2);
        craft_for(&mut g, 0, SCOUTING_PARTY);
        clear_hand(&mut g, 1);
        give(&mut g, 1, "bird_ambush");
        battle_to_dice(&mut g);
    }

    #[test]
    fn tax_collector_removes_a_warrior_to_draw_once_per_daylight() {
        let mut g = game(2);
        craft_for(&mut g, 0, TAX_COLLECTOR);
        clear_hand(&mut g, 0);
        g.board[0].warriors[0] = 2;
        g.start(Step::Daylight);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Buttons(vec![Button::EndDaylight, Button::TaxCollector])
            }
        );
        g.apply(Action::Button(1)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0)]);
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(g.board()[0].warriors[0], 1);
        assert_eq!(g.hand(0).len(), 1);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn better_burrow_bank_draws_for_both_at_start_of_birdsong() {
        let mut g = game(2);
        craft_for(&mut g, 0, BETTER_BURROW_BANK);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 1);
        let top = g.deck()[..2].to_vec();
        g.start(Step::BirdsongStart);
        assert_eq!(g.hand(0), &top[..1]);
        assert_eq!(g.hand(1), &top[1..]);
    }

    #[test]
    fn command_warren_offers_a_battle_at_start_of_daylight() {
        let mut g = game(2);
        craft_for(&mut g, 0, COMMAND_WARREN);
        g.board[0].warriors = [2, 1, 0, 0, 0];
        g.start(Step::DaylightStart);
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0), Action::Pass]);
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Player(1)]);
    }

    #[test]
    fn cobbler_offers_a_move_at_start_of_evening() {
        let mut g = game(2);
        craft_for(&mut g, 0, COBBLER);
        g.board[0].warriors = [2, 0, 0, 0, 0];
        g.start(Step::EveningStart);
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0), Action::Pass]);
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Clearing(1)).unwrap();
        g.apply(Action::Number(2)).unwrap();
        assert_eq!(g.board()[1].warriors[0], 2);
    }

    #[test]
    fn royal_claim_scores_ruled_clearings_at_end_of_birdsong() {
        let mut g = game(2);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 1);
        let claim = craft_for(&mut g, 0, ROYAL_CLAIM);
        g.board[0].warriors[0] = 1;
        g.board[1].warriors[0] = 1;
        g.start(Step::Birdsong);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Buttons(vec![Button::EndBirdsong, Button::RoyalClaim])
            }
        );
        g.apply(Action::Button(1)).unwrap();
        assert_eq!(g.vp(0), 2);
        assert!(g.discard().contains(&claim));
        // scartata: il menu non c'è più, si va al Giorno
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn stand_and_deliver_takes_a_random_card_once_per_birdsong() {
        let mut g = game(2);
        craft_for(&mut g, 0, STAND_AND_DELIVER);
        clear_hand(&mut g, 0);
        clear_hand(&mut g, 1);
        give(&mut g, 1, "fox_anvil");
        let sword = give(&mut g, 1, "mouse_sword");
        g.start(Step::Birdsong);
        g.apply(Action::Button(1)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Chance(Chance::RandomCard { cards: 2 })
        );
        g.resolve_chance(ChanceOutcome::Index(1)).unwrap();
        assert_eq!(g.hand(0), &[sword]);
        assert_eq!(g.vp(1), 1);
        // una volta per Alba: niente più menu, si va al Giorno
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Buttons(vec![Button::EndDaylight])
            }
        );
    }

    #[test]
    fn favor_removes_enemy_pieces_in_matching_clearings() {
        // Favore delle volpi (Autunno: volpe 0, 5, 7, 10); un punto per edificio o segnalino
        let mut g = game(2);
        let favor = give(&mut g, 0, "fox_favorofthefoxes");
        g.board[5].warriors = [2, 3, 0, 0, 0];
        place_buildings(&mut g, 5, 1, BuildingKind::Sawmill, 1);
        place_buildings(&mut g, 5, 0, BuildingKind::Workshop, 1);
        g.board[1].warriors = [0, 4, 0, 0, 0];
        assert!(g.favor(0, favor));
        g.refresh();
        assert_eq!(g.board()[5].warriors[..2], [2, 0]);
        assert_eq!(g.board()[5].buildings.len(), 1);
        assert_eq!(g.board()[1].warriors[1], 4);
        assert_eq!(g.vp(0), 1);
    }

    #[test]
    fn the_favor_player_chooses_which_clearing_to_empty_next() {
        // Law 1.1.3: l'ordine lo sceglie chi è di turno, solo tra le radure del seme con pezzi
        // nemici (Autunno, volpe: 0, 5, 7, 10); l'ultima si svuota senza chiedere
        let mut g = game(2);
        for c in [0, 5, 7, 10] {
            g.board[c].warriors = [0; 5];
            g.board[c].buildings.clear();
            g.board[c].tokens.clear();
        }
        g.board[5].warriors[1] = 3;
        g.board[7].warriors[0] = 2;
        g.board[10].warriors[1] = 2;
        let favor = give(&mut g, 0, "fox_favorofthefoxes");
        assert!(g.favor(0, favor));
        g.refresh();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Clearing(vec![5, 10])
            }
        );
        g.apply(Action::Clearing(10)).unwrap();
        assert_eq!(g.board()[10].warriors[1], 0);
        assert_eq!(g.board()[5].warriors[1], 0);
        assert_eq!(g.board()[7].warriors[0], 2);
        assert!(!matches!(
            g.pending(),
            Pending::Decision {
                question: Question::Clearing(_),
                ..
            }
        ));
    }

    #[test]
    fn favor_resolves_outrage_before_field_hospital() {
        // Law 1.1.3 (oracolo 25c59342): rimuovendo Simpatia e guerrieri della Marchesa nella stessa
        // radura, Oltraggio si risolve prima di Ospedali da campo
        use crate::board::{Token, TokenKind};
        use crate::cards::CardDb;
        use crate::factions::Faction;
        use crate::map::Map;
        use crate::state::Config;
        use std::sync::Arc;
        let path = format!("{}/../../data/maps/fall.json", env!("CARGO_MANIFEST_DIR"));
        let map = Map::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
        let cards = CardDb::from_json(include_str!("../../../../data/cards/base.json")).unwrap();
        let mut g = GameState::new(
            Arc::new(map),
            Arc::new(cards),
            Config {
                factions: vec![Faction::Eyrie, Faction::Marquise, Faction::Alliance],
                seed: 1,
                random_suits: false,
            },
        )
        .unwrap();
        let outcome = g.sample_chance().unwrap();
        g.resolve_chance(outcome).unwrap();
        for c in 0..g.board.len() {
            g.board[c].warriors = [0; 5];
            g.board[c].buildings.clear();
            g.board[c].tokens.clear();
        }
        // Radura 0 (volpe, angolo): Mastio + carta volpe in mano alla Marchesa per Ospedali da campo
        g.board[0].tokens.push(Token {
            owner: 1,
            kind: TokenKind::Keep,
        });
        give(&mut g, 1, "fox_anvil");
        // Radura 5 (volpe): Simpatia Alleanza + guerrieri Marchesa; Eyrie ha una carta volpe per Oltraggio
        g.board[5].tokens.push(Token {
            owner: 2,
            kind: TokenKind::Sympathy,
        });
        g.board[5].warriors[1] = 3;
        give(&mut g, 0, "fox_anvil");
        let favor = give(&mut g, 0, "fox_favorofthefoxes");
        assert!(g.favor(0, favor));
        g.refresh();
        if matches!(
            g.pending(),
            Pending::Decision {
                question: Question::Clearing(_),
                ..
            }
        ) {
            g.apply(Action::Clearing(5)).unwrap();
        }
        assert!(
            matches!(g.current_step(), Some(Step::Outrage { .. })),
            "atteso Oltraggio prima di Ospedali da campo, trovato {:?}",
            g.current_step()
        );
    }
}
