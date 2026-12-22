//! Crafting (Law 4.1). La sequenza di domande è in `state.rs` (passi `Craft*`): carta da
//! fabbricare, poi una radura per ogni pezzo del costo. Un seme preciso pagabile in una sola
//! radura si paga da solo; altrimenti si sceglie, perché conta se poi un pezzo viene distrutto.
//! Gli effetti delle singole carte (Favori, permanenti) arrivano con le fazioni (T3.3+).

use crate::board::Piece;
use crate::cards::{Card, CardId, CraftEffect, Item};
use crate::factions::eyrie::Leader;
use crate::factions::hundreds::HundredsStep;
use crate::factions::vagabond::ItemState;
use crate::factions::Faction;
use crate::map::Suit;
use crate::state::{GameState, Step};

impl GameState {
    /// Pezzi di crafting del giocatore nella radura (`Faction::crafts_with`).
    pub(crate) fn crafters(&self, player: usize, clearing: usize) -> u8 {
        let faction = self.players[player].faction;
        // Law 10.2.1: solo i giardini dal seme uguale all'Emarginato
        if faction == Faction::Lizard && !self.is_outcast(player, clearing) {
            return 0;
        }
        let c = &self.board[clearing];
        let buildings = c
            .buildings
            .iter()
            .filter(|b| b.owner == player && faction.crafts_with(Piece::Building(b.kind)));
        let tokens = c
            .tokens
            .iter()
            .filter(|t| t.owner == player && faction.crafts_with(Piece::Token(t.kind)));
        (buildings.count() + tokens.count()) as u8
    }

    /// Pezzi di crafting non ancora attivati in questo turno, per radura.
    pub(crate) fn spare_crafters(&self, player: usize, clearing: usize) -> u8 {
        self.crafters(player, clearing)
            .saturating_sub(self.board[clearing].crafters_used[player])
    }

    /// Law 4.1.1: radure con pezzi liberi che pagano un'icona `suit` (uccello: seme qualsiasi).
    pub(crate) fn crafter_clearings(&self, player: usize, suit: Suit) -> Vec<usize> {
        (0..self.board.len())
            .filter(|&c| {
                self.spare_crafters(player, c) > 0
                    && (suit == Suit::Bird || self.map.clearings[c].suit == Some(suit))
            })
            .collect()
    }

    /// L'icona da pagare quando ne restano `left`: prima i semi precisi, poi quelli qualsiasi
    /// (così i pezzi scelti per i qualsiasi non tolgono quelli che servono a un seme preciso).
    pub(crate) fn craft_icon(&self, card: CardId, left: u8) -> Suit {
        let mut cost = self.craft_cost(card).to_vec();
        cost.sort_by_key(|&s| s == Suit::Bird);
        cost[cost.len() - usize::from(left)]
    }

    pub(crate) fn craft_cost(&self, card: CardId) -> &[Suit] {
        let Some(craft) = &self.card(card).craft else {
            unreachable!("carta pagata senza costo di crafting");
        };
        &craft.cost
    }

    /// Attiva un pezzo in `clearing` per l'icona corrente; con l'ultima la carta è fabbricata.
    pub(crate) fn pay_crafter(&mut self, player: usize, card: CardId, left: u8, clearing: usize) {
        self.board[clearing].crafters_used[player] += 1;
        if left > 1 {
            self.stack.push(Step::CraftPay {
                player,
                card,
                left: left - 1,
            });
        } else {
            self.finish_craft(player, card);
        }
    }

    /// Law 4.1.1: il seme di un pezzo di crafting è quello della sua radura.
    pub(crate) fn spare_of_suit(&self, player: usize, suit: Suit) -> u32 {
        (0..self.board.len())
            .filter(|&c| self.map.clearings[c].suit == Some(suit))
            .map(|c| u32::from(self.spare_crafters(player, c)))
            .sum()
    }

    pub(crate) fn can_pay(&self, player: usize, cost: &[Suit]) -> bool {
        match self.players[player].faction {
            Faction::Vagabond => return self.vagabond_can_pay(player, cost),
            Faction::Riverfolk => return self.riverfolk_can_pay(player, cost),
            _ => {}
        }
        let need = |s: Suit| cost.iter().filter(|&&c| c == s).count() as u32;
        let specific = [Suit::Fox, Suit::Rabbit, Suit::Mouse];
        let total: u32 = (0..self.board.len())
            .map(|c| u32::from(self.spare_crafters(player, c)))
            .sum();
        specific
            .iter()
            .all(|&s| self.spare_of_suit(player, s) >= need(s))
            && total >= cost.len() as u32
    }

    pub(crate) fn suit_of(&self, card: CardId) -> Suit {
        self.card(card).suit
    }

    fn card(&self, id: CardId) -> &Card {
        &self.cards.cards[usize::from(id)]
    }

    /// Carte in mano che il giocatore può fabbricare adesso.
    pub(crate) fn craftable(&self, player: usize) -> Vec<CardId> {
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&id| {
                let Some(craft) = &self.card(id).craft else {
                    return false;
                };
                let allowed = match craft.effect {
                    // Law 4.1.2: senza l'oggetto nella riserva la carta non si fabbrica
                    CraftEffect::Item(item) => self.item_supply[item as usize] > 0,
                    // Law 4.1.4: niente doppioni tra gli effetti permanenti
                    CraftEffect::Persistent => {
                        let kind = &self.card(id).kind;
                        !self.players[player]
                            .crafted
                            .iter()
                            .any(|&c| &self.card(c).kind == kind)
                    }
                    CraftEffect::Immediate => true,
                };
                allowed && self.can_pay(player, &craft.cost)
            })
            .collect()
    }

    /// Law 4.1.1: un pezzo per icona del costo, una domanda per icona (vedi `CraftPay`).
    pub(crate) fn start_craft(&mut self, player: usize, card: CardId) {
        let Some(craft) = self.card(card).craft.clone() else {
            unreachable!("carta offerta senza costo di crafting");
        };
        if self.players[player].faction == Faction::Vagabond {
            // Law 9.5.8: un H per icona, senza scegliere radure
            for _ in &craft.cost {
                self.vagabond_mut(player).exhaust(Item::Hammer);
            }
            self.finish_craft(player, card);
            return;
        }
        if craft.cost.is_empty() {
            self.finish_craft(player, card);
        } else {
            self.stack.push(Step::CraftPay {
                player,
                card,
                left: craft.cost.len() as u8,
            });
        }
    }

    /// Law 4.1.2–4.1.3 e 3.2.2: applica l'effetto della carta pagata.
    pub(crate) fn finish_craft(&mut self, player: usize, card: CardId) {
        let Some(craft) = self.card(card).craft.clone() else {
            unreachable!("carta fabbricata senza costo di crafting");
        };
        match craft.effect {
            // Law 14.2.3: le Centurie scelgono se tenere l'oggetto o prendere i punti
            CraftEffect::Item(item) if self.players[player].faction == Faction::Hundreds => {
                self.item_supply[item as usize] -= 1;
                self.play_card(player, card);
                self.stack.push(Step::Hundreds {
                    player,
                    step: HundredsStep::Trade { card },
                });
            }
            CraftEffect::Item(item) => {
                self.item_supply[item as usize] -= 1;
                if self.players[player].faction == Faction::Vagabond {
                    // Law 9.2.1, 9.5.8: nella Satchel scoperto (o sul tracciato), non nel box
                    self.vagabond_mut(player).add_item(item, ItemState::READY);
                } else {
                    self.players[player].items.push(item);
                }
                // Law 7.2.3: Disprezzo del commercio, salvo il Costruttore (7.8.1)
                let disdain = self.players[player].faction == Faction::Eyrie
                    && self.leader(player) != Some(Leader::Builder);
                self.score(player, if disdain { 1 } else { craft.vp });
                self.play_card(player, card);
            }
            CraftEffect::Immediate => {
                self.favor(player, card);
                self.play_card(player, card);
            }
            CraftEffect::Persistent => {
                self.players[player].hand.retain(|&c| c != card);
                self.players[player].crafted.push(card);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::board::{BuildingKind, Piece};
    use crate::cards::Item;
    use crate::state::{Action, GameState, Step};
    use crate::testutil::{clear_hand, game, give, place_buildings};

    // Mappa Autunno: 0 volpe, 1 coniglio, 2 topo (data/maps/fall.json)

    /// Officine del giocatore 0: per `Faction::Generic` sono i pezzi di crafting.
    fn place_workshops(g: &mut GameState, clearing: usize, n: usize) {
        place_buildings(g, clearing, 0, BuildingKind::Workshop, n);
    }

    fn empty_hand() -> GameState {
        let mut g = game(2);
        clear_hand(&mut g, 0);
        g
    }

    #[test]
    fn crafting_an_item_takes_it_scores_and_discards() {
        // Law 4.1.2 e 3.2.2: Foxfolk Steel costa due volpi, dà una spada e 2 punti
        let mut g = empty_hand();
        place_workshops(&mut g, 0, 2);
        let card = give(&mut g, 0, "fox_foxfolksteel");
        g.start(Step::Craft {
            player: 0,
            first: false,
        });
        assert_eq!(g.legal_actions(), vec![Action::Card(card), Action::Pass]);
        g.apply(Action::Card(card)).unwrap();
        assert_eq!(g.items(0), &[Item::Sword]);
        assert_eq!(g.item_supply()[Item::Sword as usize], 1);
        assert_eq!(g.vp(0), 2);
        assert!(g.discard().contains(&card) && g.hand(0).is_empty());
        // niente altro da fabbricare: si torna alla fine del Giorno
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn cost_needs_crafting_pieces_of_matching_suits() {
        // Law 4.1.1: il seme del pezzo è quello della radura
        let mut g = empty_hand();
        place_workshops(&mut g, 2, 2); // topo
        give(&mut g, 0, "fox_foxfolksteel");
        let sack = give(&mut g, 0, "mouse_mouseinasack");
        assert_eq!(g.craftable(0), vec![sack]);
    }

    #[test]
    fn each_crafting_piece_once_per_turn() {
        // Law 4.1.1
        let mut g = empty_hand();
        place_workshops(&mut g, 0, 1);
        let anvil = give(&mut g, 0, "fox_anvil");
        let crossbow = give(&mut g, 0, "mouse_crossbow");
        g.start(Step::Craft {
            player: 0,
            first: false,
        });
        g.apply(Action::Card(anvil)).unwrap();
        assert_eq!(g.craftable(0), Vec::<u16>::new());
        // al turno successivo il pezzo si riattiva
        g.apply(Action::Button(0)).unwrap();
        assert_eq!(g.craftable(0), vec![crossbow]);
    }

    #[test]
    fn item_missing_from_supply_cannot_be_crafted() {
        // Law 4.1.2
        let mut g = empty_hand();
        place_workshops(&mut g, 0, 1);
        give(&mut g, 0, "fox_anvil");
        g.item_supply[Item::Hammer as usize] = 0;
        assert!(g.craftable(0).is_empty());
    }

    #[test]
    fn persistent_goes_to_play_area_without_duplicates() {
        // Law 4.1.3 e 4.1.4: Armorers costa una volpe, ce ne sono due copie
        let mut g = empty_hand();
        place_workshops(&mut g, 0, 2);
        let first = give(&mut g, 0, "bird_armorers");
        let second = give(&mut g, 0, "bird_armorers");
        g.start(Step::Craft {
            player: 0,
            first: false,
        });
        g.apply(Action::Card(first)).unwrap();
        assert_eq!(g.crafted(0), &[first]);
        assert!(g.hand(0).contains(&second));
        assert!(g.craftable(0).is_empty());
        assert_eq!(g.vp(0), 0);
    }

    #[test]
    fn any_suit_cost_asks_which_clearings_to_activate() {
        // Law 4.1.1: Royal Claim costa quattro pezzi di seme qualsiasi
        let mut g = empty_hand();
        place_workshops(&mut g, 0, 2);
        place_workshops(&mut g, 1, 1);
        let claim = give(&mut g, 0, "bird_royalclaim");
        assert!(g.craftable(0).is_empty());
        place_workshops(&mut g, 2, 1);
        g.start(Step::Craft {
            player: 0,
            first: false,
        });
        g.apply(Action::Card(claim)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![
                Action::Clearing(0),
                Action::Clearing(1),
                Action::Clearing(2)
            ]
        );
        for c in [1, 0, 2] {
            g.apply(Action::Clearing(c)).unwrap();
        }
        // in 0 resta un pezzo: è l'unica radura offerta
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0)]);
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(g.crafted(0), &[claim]);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn suit_cost_asks_which_clearing_when_more_than_one_can_pay() {
        // Law 4.1.1: i pezzi li sceglie chi fabbrica; conta se poi uno viene distrutto
        // (oracolo 9f986956). Volpe: radure 0 e 5
        let mut g = empty_hand();
        place_workshops(&mut g, 0, 1);
        place_workshops(&mut g, 5, 2);
        let steel = give(&mut g, 0, "fox_foxfolksteel");
        g.start(Step::Craft {
            player: 0,
            first: false,
        });
        g.apply(Action::Card(steel)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(0), Action::Clearing(5)]
        );
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![Action::Clearing(0), Action::Clearing(5)]
        );
        g.apply(Action::Clearing(5)).unwrap();
        assert_eq!(g.items(0), &[Item::Sword]);
        assert_eq!(g.board()[5].crafters_used[0], 2);
        assert_eq!(g.board()[0].crafters_used[0], 0);
    }

    #[test]
    fn a_removed_crafting_piece_is_a_used_one_first() {
        // Law 4.3.6: chi subisce i colpi sceglie l'ordine dei propri pezzi, e togliere un pezzo
        // già attivato (Law 4.1.1) gli lascia quelli liberi (oracolo 4423b5b7)
        let mut g = empty_hand();
        place_workshops(&mut g, 0, 2);
        g.board[0].crafters_used[0] = 1;
        g.remove_piece(1, 0, 0, Piece::Building(BuildingKind::Workshop));
        assert_eq!(g.board()[0].crafters_used[0], 0);
        assert_eq!(g.spare_crafters(0, 0), 1);
    }

    #[test]
    fn removing_a_piece_of_another_kind_keeps_the_used_crafters() {
        let mut g = empty_hand();
        place_workshops(&mut g, 0, 1);
        place_buildings(&mut g, 0, 0, BuildingKind::Sawmill, 1);
        g.board[0].crafters_used[0] = 1;
        g.remove_piece(1, 0, 0, Piece::Building(BuildingKind::Sawmill));
        assert_eq!(g.board()[0].crafters_used[0], 1);
    }
}
