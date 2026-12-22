//! Battaglia (Law 4.3). La sequenza di domande è in `state.rs` (passi `Battle*`):
//! radura → difensore → imboscata del difensore → imboscata dell'attaccante (sventa) → dadi.
//! Effetti "prima/dopo il tiro" delle carte e regole di fazione arrivano con crafting e T3.3+.

use crate::board::{Piece, MAX_CLEARINGS, MAX_PLAYERS};
use crate::cards::CardId;
use crate::factions::eyrie::Leader;
use crate::factions::Faction;
use crate::map::Suit;
use crate::rules::effects::BattleMods;
use crate::state::{GameState, Step};

/// Colpi inflitti da un'imboscata non sventata (Law 4.3.1.II).
const AMBUSH_HITS: u32 = 2;

impl GameState {
    /// Radure con guerrieri del giocatore e pezzi di almeno un nemico (Law 4.3).
    pub(crate) fn battle_clearings(&self, attacker: usize) -> Vec<usize> {
        // Law 4.3: il Vagabondo combatte nella radura della sua pedina
        if self.players[attacker].faction == Faction::Vagabond {
            let c = self.pawn(attacker);
            return if c < MAX_CLEARINGS && !self.battle_defenders(attacker, c).is_empty() {
                vec![c]
            } else {
                Vec::new()
            };
        }
        (0..self.board.len())
            .filter(|&c| {
                self.board[c].warriors[attacker] > 0 || self.hired_warriors(attacker, c) > 0
            })
            .filter(|&c| !self.battle_defenders(attacker, c).is_empty())
            .collect()
    }

    /// Nemici con pezzi nella radura (Law 4.3: il difensore è un nemico nella radura).
    pub(crate) fn battle_defenders(&self, attacker: usize, clearing: usize) -> Vec<usize> {
        let c = &self.board[clearing];
        // Law 11.2.7.III: i mercenari non combattono contro la Compagnia
        let company = match self.mercenaries() {
            Some((buyer, company)) if buyer == attacker && c.warriors[attacker] == 0 => {
                Some(company)
            }
            _ => None,
        };
        (0..self.players.len())
            .filter(|&p| {
                self.is_enemy(attacker, p)
                    && Some(p) != company
                    && (c.warriors[p] > 0
                        || c.buildings_of(p) + c.tokens_of(p) > 0
                        || self.pawn_in(p, clearing))
            })
            .collect()
    }

    /// Inizio della battaglia, scelto il difensore. `instigator`: il Vagrant che la istiga
    /// (Law V.4.2).
    pub(crate) fn begin_battle(
        &mut self,
        attacker: usize,
        defender: usize,
        clearing: usize,
        instigator: Option<usize>,
    ) {
        let mut t = self.turn_state;
        t.despot_scored = false;
        t.battle_ally = None;
        t.ally_hits = 0;
        t.item_hits = 0;
        t.arbiter_offered = false;
        t.arbiter = None;
        t.instigator = instigator;
        t.looting = false;
        t.bitter_offered = false;
        t.hit_ignored = [false; MAX_PLAYERS];
        t.hired = self
            .mercenaries()
            .is_some_and(|(buyer, company)| buyer == attacker && company != defender);
        self.turn_state = t;
        if self.offer_loot(attacker, defender, clearing) {
            return;
        }
        self.stack.push(Step::BattleAmbush {
            attacker,
            defender,
            clearing,
        });
        if self.players[attacker].faction == Faction::Vagabond
            && !self.allies_here(attacker, clearing, defender).is_empty()
        {
            self.stack.push(Step::VagabondBattleAlly {
                player: attacker,
                defender,
                clearing,
            });
        }
    }

    /// Il giocatore può combattere? Le azioni di fazione che combattono vanno offerte solo così.
    pub fn can_battle(&self, attacker: usize) -> bool {
        !self.battle_clearings(attacker).is_empty()
    }

    /// Carte imboscata in mano che corrispondono alla radura (Law 4.3.1; uccelli jolly, 2.1.1).
    pub(crate) fn matching_ambushes(&self, player: usize, clearing: usize) -> Vec<CardId> {
        let suit = self.map.clearings[clearing].suit;
        self.players[player]
            .hand
            .iter()
            .copied()
            .filter(|&id| {
                let card = &self.cards.cards[usize::from(id)];
                card.ambush && (card.suit == Suit::Bird || Some(card.suit) == suit)
            })
            .collect()
    }

    /// Law 4.3.1.II: il difensore infligge due colpi subito; se all'attaccante restano
    /// guerrieri la battaglia continua con il tiro. Il tiro va in pila prima dei colpi, così le
    /// reazioni alla rimozione (es. Ospedali da campo) si risolvono subito.
    pub(crate) fn resolve_ambush(&mut self, attacker: usize, defender: usize, clearing: usize) {
        let hits = self.ignore_first_hit(attacker, clearing, AMBUSH_HITS);
        // la pedina del Vagabondo non si toglie: la sua battaglia continua sempre
        if u32::from(self.battle_warriors(attacker, clearing)) > hits
            || self.players[attacker].faction == Faction::Vagabond
        {
            self.stack.push(Step::BattleRoll {
                attacker,
                defender,
                clearing,
            });
        }
        self.deal_hits(defender, attacker, clearing, hits);
    }

    /// Law 4.3.3: tiro. Il più alto all'attaccante, il più basso al difensore, al massimo i
    /// propri guerrieri (4.3.3.I); poi gli effetti dopo il tiro (4.3.4, passo `BattleEffects`).
    pub(crate) fn resolve_roll(
        &mut self,
        attacker: usize,
        defender: usize,
        clearing: usize,
        dice: [u8; 2],
    ) {
        let (mut high, mut low) = (dice[0].max(dice[1]), dice[0].min(dice[1]));
        // Law 8.2.2: Guerriglia, l'Alleanza in difesa usa il tiro più alto
        if self.players[defender].faction == Faction::Alliance {
            std::mem::swap(&mut high, &mut low);
        }
        // Law V.5.2: le S integre dell'Arbitro arruolato (nessuna nel gioco digitale)
        let arbiter = match self.turn_state.arbiter {
            Some(a) if !self.digital_arbiter => self.vagabond(a).undamaged_swords(),
            _ => 0,
        };
        // Law 14.2.5: chi saccheggia non infligge colpi tirati
        if self.turn_state.looting {
            high = 0;
        }
        let rolled = [
            high.min(self.battle_warriors(attacker, clearing)),
            low.min(self.battle_warriors(defender, clearing) + arbiter),
        ];
        self.stack.push(GameState::battle_effects_step(
            attacker, defender, clearing, rolled,
        ));
    }

    /// Law 4.3.5–4.3.6: conteggio e assegnazione dei colpi.
    pub(crate) fn finish_battle(
        &mut self,
        attacker: usize,
        defender: usize,
        clearing: usize,
        rolled: [u8; 2],
        mods: BattleMods,
    ) {
        // Law 4.3.5.III: le Armerie ignorano i colpi tirati subiti
        let mut attacker_hits = if mods.defender_armorers {
            0
        } else {
            u32::from(rolled[0])
        };
        let mut defender_hits = if mods.attacker_armorers {
            0
        } else {
            u32::from(rolled[1])
        };
        // Law 4.3.5.I–II: colpi extra; difensore senza guerrieri (il Vagabondo senza S integre,
        // 9.2.5), un colpo in più
        if self.battle_warriors(defender, clearing) == 0 {
            attacker_hits += 1;
        }
        // Law 7.8.3: il Comandante infligge un colpo in più quando attacca
        if self.leader(attacker) == Some(Leader::Commander) {
            attacker_hits += 1;
        }
        // Law 13.2.5: Agenti Infiltrati
        defender_hits += u32::from(self.embedded_agents(defender, clearing));
        attacker_hits += u32::from(self.wrathful(attacker, clearing));
        attacker_hits += u32::from(mods.brutal) + u32::from(mods.swift_strike[0]);
        defender_hits += u32::from(mods.sappers) + u32::from(mods.swift_strike[1]);
        // Law 4.3.5.III: colpi ignorati
        let attacker_hits = self.ignore_first_hit(defender, clearing, attacker_hits);
        let defender_hits = self.ignore_first_hit(attacker, clearing, defender_hits);
        // Law 4.3.6: prima i guerrieri di entrambi; poi edifici e segnalini, prima quelli del
        // difensore (come nel gioco: i colpi dell'attaccante e poi quelli del difensore); le
        // reazioni alla rimozione (es. Ospedali da campo) a battaglia finita
        if self.turn_state.battle_ally.is_some() {
            // Law 9.2.9.IId: si controlla dopo tutti i colpi
            self.stack
                .push(Step::VagabondAllyCheck { player: attacker });
        }
        let to_defender = self.remove_warriors(defender, clearing, attacker_hits);
        let to_attacker = self.remove_warriors(attacker, clearing, defender_hits);
        self.vagabond_removed_in_battle(attacker, defender, to_defender.0);
        self.vagabond_removed_in_battle(defender, attacker, to_attacker.0);
        self.revenge(defender, to_defender.0);
        if to_attacker.0 > 0 {
            self.warriors_removed(attacker, clearing, to_attacker.0);
        }
        if to_defender.0 > 0 {
            self.warriors_removed(defender, clearing, to_defender.0);
        }
        self.push_remove_pieces(defender, attacker, clearing, to_attacker.1);
        self.push_remove_pieces(attacker, defender, clearing, to_defender.1);
    }

    /// Toglie i guerrieri colpiti: (guerrieri di `taker` tolti, colpi rimasti per edifici e
    /// segnalini). Law 11.2.7.IIIa: chi ha mercenari divide i colpi, il dispari ai propri.
    fn remove_warriors(&mut self, taker: usize, clearing: usize, hits: u32) -> (u8, u32) {
        let hired = match self.mercenaries() {
            Some((buyer, company)) if self.turn_state.hired && buyer == taker => Some(company),
            _ => None,
        };
        let c = &mut self.board[clearing];
        let own = u32::from(c.warriors[taker]);
        let mercenaries = hired.map_or(0, |company| u32::from(c.warriors[company]));
        let hit = hits.min(own + mercenaries);
        let own_hits = own.min(hit - mercenaries.min(hit / 2));
        c.warriors[taker] -= own_hits as u8;
        if let Some(company) = hired {
            c.warriors[company] -= (hit - own_hits) as u8;
        }
        self.warlord_hit(taker, clearing, own_hits as u8);
        (own_hits as u8, hits - hit)
    }

    fn push_remove_pieces(&mut self, dealer: usize, taker: usize, clearing: usize, left: u32) {
        // Law 9.2.7: il Vagabondo subisce i colpi danneggiando oggetti
        if self.players[taker].faction == Faction::Vagabond {
            if left > 0 {
                // Law 9.2.9.IId: con un Alleato, prima quanti colpi ai suoi guerrieri
                let ally = self.turn_state.battle_ally;
                let left = left as u8;
                self.stack.push(match ally {
                    Some(a) if self.board[clearing].warriors[a] > 0 => Step::VagabondAllyHits {
                        player: taker,
                        left,
                    },
                    _ => Step::VagabondDamage {
                        player: taker,
                        left,
                    },
                });
            }
            return;
        }
        if left > 0 && !self.pieces_of(taker, clearing).is_empty() {
            self.stack.push(Step::RemovePieces {
                dealer,
                taker,
                clearing,
                left: left as u8,
            });
        }
    }

    /// Law 4.3.6: ogni colpo rimuove un pezzo; prima tutti i guerrieri, poi edifici e
    /// segnalini, nell'ordine scelto da chi subisce i colpi (passo `RemovePieces`).
    fn deal_hits(&mut self, dealer: usize, taker: usize, clearing: usize, hits: u32) {
        let (warriors, left) = self.remove_warriors(taker, clearing, hits);
        self.vagabond_removed_in_battle(dealer, taker, warriors);
        // Law 1.5.4: prima si tolgono tutti i pezzi (`RemovePieces` in cima), poi le reazioni
        if warriors > 0 {
            self.warriors_removed(taker, clearing, warriors);
        }
        self.push_remove_pieces(dealer, taker, clearing, left);
    }

    /// Edifici e segnalini del giocatore nella radura, un elemento per pezzo.
    pub(crate) fn pieces_of(&self, player: usize, clearing: usize) -> Vec<Piece> {
        let c = &self.board[clearing];
        let buildings = c.buildings.iter().filter(|b| b.owner == player);
        let tokens = c.tokens.iter().filter(|t| t.owner == player);
        buildings
            .map(|b| Piece::Building(b.kind))
            .chain(tokens.map(|t| Piece::Token(t.kind)))
            .collect()
    }

    /// Tipi tra cui scegliere il prossimo pezzo da togliere; vuoto se la scelta non conta
    /// (si tolgono tutti, o sono tutti dello stesso tipo).
    pub(crate) fn removal_choices(&self, taker: usize, clearing: usize, left: u8) -> Vec<Piece> {
        let pieces = self.pieces_of(taker, clearing);
        let mut kinds: Vec<Piece> = Vec::new();
        for p in &pieces {
            if !kinds.contains(p) {
                kinds.push(*p);
            }
        }
        if pieces.len() <= usize::from(left) || kinds.len() == 1 {
            Vec::new()
        } else {
            kinds
        }
    }

    /// Toglie un pezzo del tipo dato. Law 3.2.1: un punto per edificio o segnalino nemico.
    pub(crate) fn remove_piece(
        &mut self,
        dealer: usize,
        taker: usize,
        clearing: usize,
        piece: Piece,
    ) {
        let c = &mut self.board[clearing];
        match piece {
            Piece::Building(kind) => {
                let Some(i) = c
                    .buildings
                    .iter()
                    .position(|b| b.owner == taker && b.kind == kind)
                else {
                    unreachable!("pezzo scelto tra quelli presenti");
                };
                c.buildings.remove(i);
            }
            Piece::Token(kind) => {
                let Some(i) = c
                    .tokens
                    .iter()
                    .position(|t| t.owner == taker && t.kind == kind)
                else {
                    unreachable!("pezzo scelto tra quelli presenti");
                };
                c.tokens.remove(i);
            }
        }
        // Law 4.3.6: chi subisce sceglie l'ordine dei propri pezzi; fra pezzi di crafting
        // uguali toglie prima uno già attivato nel turno (Law 4.1.1), che non gli serve più
        if self.players[taker].faction.crafts_with(piece) {
            let used = &mut self.board[clearing].crafters_used[taker];
            *used = used.saturating_sub(1);
        }
        self.piece_removed(dealer, taker, clearing, piece);
        self.score(dealer, 1);
    }

    /// Come `remove_piece`, in battaglia, con l'Infamia (Law 9.2.9.IIIa). Law 7.8.4: il
    /// Despota segna un punto in più, una volta per battaglia. Law V.4.2: in una battaglia
    /// istigata il pezzo lo toglie il Vagrant (punti, Oltraggio, Infamia), quindi niente punto
    /// del Despota.
    pub(crate) fn battle_remove_piece(
        &mut self,
        dealer: usize,
        taker: usize,
        clearing: usize,
        piece: Piece,
    ) {
        let remover = self.turn_state.instigator.unwrap_or(dealer);
        self.remove_piece(remover, taker, clearing, piece);
        if remover == dealer
            && self.leader(dealer) == Some(Leader::Despot)
            && !self.turn_state.despot_scored
        {
            self.turn_state.despot_scored = true;
            self.score(dealer, 1);
        }
        self.infamy(remover, taker, 1);
    }

    /// Toglie senza chiedere: tutti i pezzi se i colpi bastano, altrimenti `left` dello stesso tipo.
    pub(crate) fn remove_pieces_auto(
        &mut self,
        dealer: usize,
        taker: usize,
        clearing: usize,
        left: u8,
    ) {
        let pieces = self.pieces_of(taker, clearing);
        for piece in pieces.into_iter().take(usize::from(left)) {
            self.battle_remove_piece(dealer, taker, clearing, piece);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::board::{BuildingKind, Piece, Token, TokenKind};
    use crate::state::{Action, Chance, ChanceOutcome, Pending, Question, Step};
    use crate::testutil::{game, give, place_buildings};

    // Mappa Autunno: la radura 0 è volpe (data/maps/fall.json)

    fn start_battle(g: &mut crate::state::GameState) {
        g.start(Step::BattleClearing { attacker: 0 });
        g.apply(Action::Clearing(0)).unwrap();
        g.apply(Action::Player(1)).unwrap();
    }

    #[test]
    fn asks_clearing_and_defender_then_rolls() {
        let mut g = game(3);
        g.board[0].warriors = [2, 1, 1, 0, 0];
        g.board[1].warriors = [1, 0, 0, 0, 0];
        g.start(Step::BattleClearing { attacker: 0 });
        // in 1 non ci sono nemici
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0)]);
        g.apply(Action::Clearing(0)).unwrap();
        assert_eq!(
            g.legal_actions(),
            vec![Action::Player(1), Action::Player(2)]
        );
        g.apply(Action::Player(1)).unwrap();
        // nessuna imboscata in mano: si tirano i dadi
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
    }

    #[test]
    fn higher_die_to_attacker_lower_to_defender_capped_by_warriors() {
        // Law 4.3.3 e 4.3.3.I
        let mut g = game(2);
        g.board[0].warriors = [2, 3, 0, 0, 0];
        start_battle(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 3])).unwrap();
        // l'attaccante tira 3 ma ha 2 guerrieri: 2 colpi; il difensore 1 colpo
        assert_eq!(g.board[0].warriors, [1, 1, 0, 0, 0]);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn defenseless_extra_hit_and_points_for_buildings() {
        // Law 4.3.5.II e 3.2.1
        let mut g = game(2);
        g.board[0].warriors = [1, 0, 0, 0, 0];
        place_buildings(&mut g, 0, 1, BuildingKind::Sawmill, 2);
        start_battle(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert_eq!(g.board[0].buildings_of(1), 0);
        assert_eq!(g.vp(0), 2);
    }

    #[test]
    fn warriors_are_removed_before_buildings() {
        // Law 4.3.6
        let mut g = game(2);
        g.board[0].warriors = [3, 1, 0, 0, 0];
        place_buildings(&mut g, 0, 1, BuildingKind::Sawmill, 1);
        start_battle(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert_eq!((g.board[0].warriors[1], g.board[0].buildings_of(1)), (0, 1));
        assert_eq!(g.vp(0), 0);
    }

    #[test]
    fn taker_chooses_which_buildings_and_tokens_to_lose() {
        // Law 4.3.6 e 3.2.1: due colpi (uno tirato, uno da indifeso) su tre pezzi diversi
        let mut g = game(2);
        g.board[0].warriors = [1, 0, 0, 0, 0];
        place_buildings(&mut g, 0, 1, BuildingKind::Sawmill, 1);
        place_buildings(&mut g, 0, 1, BuildingKind::Workshop, 1);
        g.board[0].tokens.push(Token {
            owner: 1,
            kind: TokenKind::Wood,
        });
        start_battle(&mut g);
        g.resolve_chance(ChanceOutcome::Dice([1, 0])).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Piece(vec![
                    Piece::Building(BuildingKind::Sawmill),
                    Piece::Building(BuildingKind::Workshop),
                    Piece::Token(TokenKind::Wood),
                ])
            }
        );
        g.apply(Action::Piece(Piece::Building(BuildingKind::Workshop)))
            .unwrap();
        g.apply(Action::Piece(Piece::Token(TokenKind::Wood)))
            .unwrap();
        assert_eq!(g.board[0].buildings[0].kind, BuildingKind::Sawmill);
        assert!(g.board[0].tokens.is_empty());
        assert_eq!(g.vp(0), 2);
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn ambush_deals_two_hits_and_can_end_the_battle() {
        // Law 4.3.1.II
        let mut g = game(2);
        g.board[0].warriors = [2, 1, 0, 0, 0];
        let ambush = give(&mut g, 1, "fox_ambush");
        start_battle(&mut g);
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 1,
                question: Question::Card {
                    cards: vec![ambush],
                    optional: true
                }
            }
        );
        g.apply(Action::Card(ambush)).unwrap();
        // l'attaccante non ha imboscate: due colpi, nessun guerriero rimasto, niente dadi
        assert_eq!(g.board[0].warriors[0], 0);
        assert!(!g.hand(1).contains(&ambush));
        assert!(g.discard().contains(&ambush));
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn attacker_can_foil_the_ambush() {
        // Law 4.3.1.I
        let mut g = game(2);
        g.board[0].warriors = [2, 1, 0, 0, 0];
        let ambush = give(&mut g, 1, "fox_ambush");
        let foil = give(&mut g, 0, "bird_ambush");
        start_battle(&mut g);
        g.apply(Action::Card(ambush)).unwrap();
        assert_eq!(g.legal_actions(), vec![Action::Card(foil), Action::Pass]);
        g.apply(Action::Card(foil)).unwrap();
        assert_eq!(g.board[0].warriors[0], 2);
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
        assert!(g.discard().contains(&ambush) && g.discard().contains(&foil));
    }

    #[test]
    fn defender_may_decline_and_only_matching_ambushes_count() {
        let mut g = game(2);
        g.board[0].warriors = [2, 1, 0, 0, 0];
        give(&mut g, 1, "mouse_ambush"); // radura volpe: non corrisponde
        let bird = give(&mut g, 1, "bird_ambush"); // uccello: jolly (Law 2.1.1)
        start_battle(&mut g);
        assert_eq!(g.legal_actions(), vec![Action::Card(bird), Action::Pass]);
        g.apply(Action::Pass).unwrap();
        assert_eq!(g.pending(), &Pending::Chance(Chance::BattleDice));
        assert!(g.hand(1).contains(&bird));
    }

    #[test]
    fn dice_outcome_must_be_valid() {
        let mut g = game(2);
        g.board[0].warriors = [1, 1, 0, 0, 0];
        start_battle(&mut g);
        assert!(g.resolve_chance(ChanceOutcome::Dice([4, 0])).is_err());
        assert!(g
            .resolve_chance(ChanceOutcome::Permutation(vec![]))
            .is_err());
        let outcome = g.sample_chance().unwrap();
        assert!(matches!(outcome, ChanceOutcome::Dice([a, b]) if a <= 3 && b <= 3));
    }
}
