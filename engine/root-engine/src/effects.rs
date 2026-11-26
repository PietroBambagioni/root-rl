//! Effetti delle carte del mazzo base: permanenti (area di gioco, Law 4.1.3) e Favori
//! (immediati, 4.1.2). Le finestre di uso seguono quelle del gioco digitale: interruzioni in
//! battaglia, inizio fase, attivabili nell'Alba o nel Giorno.

use crate::cards::CardId;
use crate::map::Suit;
use crate::state::{GameState, Step};

pub(crate) const ARMORERS: &str = "bird_armorers";
pub(crate) const SAPPERS: &str = "bird_sappers";
pub(crate) const BRUTAL_TACTICS: &str = "bird_brutaltactics";
pub(crate) const SCOUTING_PARTY: &str = "mouse_scoutingparty";
const FAVORS: [&str; 3] = [
    "fox_favorofthefoxes",
    "bunny_favoroftherabbits",
    "mouse_favorofthemice",
];

/// Effetti scelti nel passo 4.3.4 di una battaglia.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BattleMods {
    /// Tattiche brutali: un colpo in più per l'attaccante.
    pub(crate) brutal: bool,
    /// Genieri: colpi in più per il difensore.
    pub(crate) sappers: u8,
    /// Armerie dell'attaccante: ignora i colpi tirati che subisce.
    pub(crate) attacker_armorers: bool,
    /// Armerie del difensore.
    pub(crate) defender_armorers: bool,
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

    /// Favori (immediati): tolgono tutti i pezzi nemici nelle radure del seme. Un punto per
    /// edificio o segnalino tolto (Law 3.2.1); i guerrieri tolti attivano le reazioni (es.
    /// Ospedali da campo, 6.2.3), dopo edifici e segnalini.
    pub(crate) fn favor(&mut self, player: usize, card: CardId) -> bool {
        if !FAVORS.contains(&self.card_kind(card)) {
            return false;
        }
        let suit: Suit = self.cards.cards[usize::from(card)].suit;
        let mut removed_warriors = Vec::new();
        for c in 0..self.board.len() {
            if self.map.clearings[c].suit != Some(suit) {
                continue;
            }
            let clearing = &mut self.board[c];
            let before = clearing.buildings.len() + clearing.tokens.len();
            clearing.buildings.retain(|b| b.owner == player);
            clearing.tokens.retain(|t| t.owner == player);
            let pieces = before - clearing.buildings.len() - clearing.tokens.len();
            for enemy in (0..self.players.len()).filter(|&p| p != player) {
                let w = std::mem::take(&mut self.board[c].warriors[enemy]);
                if w > 0 {
                    removed_warriors.push((enemy, c, w));
                }
            }
            self.score(player, pieces as u32);
        }
        for (enemy, c, w) in removed_warriors.into_iter().rev() {
            self.warriors_removed(enemy, c, w);
        }
        true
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
mod tests {
    use super::{ARMORERS, BRUTAL_TACTICS, SAPPERS, SCOUTING_PARTY};
    use crate::board::BuildingKind;
    use crate::cards::CardId;
    use crate::state::{Action, Chance, ChanceOutcome, GameState, Pending, Question, Step};
    use crate::testutil::{clear_hand, game, give, place_buildings};

    fn craft_for(g: &mut GameState, player: usize, kind: &str) -> CardId {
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
    fn favor_removes_enemy_pieces_in_matching_clearings() {
        // Favore delle volpi (Autunno: volpe 0, 5, 7, 10); un punto per edificio o segnalino
        let mut g = game(2);
        let favor = give(&mut g, 0, "fox_favorofthefoxes");
        g.board[5].warriors = [2, 3, 0, 0, 0];
        place_buildings(&mut g, 5, 1, BuildingKind::Sawmill, 1);
        place_buildings(&mut g, 5, 0, BuildingKind::Workshop, 1);
        g.board[1].warriors = [0, 4, 0, 0, 0];
        assert!(g.favor(0, favor));
        assert_eq!(g.board()[5].warriors[..2], [2, 0]);
        assert_eq!(g.board()[5].buildings.len(), 1);
        assert_eq!(g.board()[1].warriors[1], 4);
        assert_eq!(g.vp(0), 1);
    }
}
