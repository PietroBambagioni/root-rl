//! Movimento (Law 4.2). La sequenza di domande è in `state.rs` (passi `Move*`).

use crate::board::{BURROW, MAX_CLEARINGS};
use crate::factions::Faction;
use crate::state::GameState;

impl GameState {
    /// Law 9.2.4, 13.2.3: muove senza governare.
    fn nimble(&self, player: usize) -> bool {
        matches!(
            self.players[player].faction,
            Faction::Vagabond | Faction::Corvid
        )
    }

    /// Law 4.2.1: per muovere bisogna governare la partenza, l'arrivo o entrambe.
    fn rules_one_end(&self, player: usize, from: usize, to: usize) -> bool {
        self.ruler(from) == Some(player) || self.ruler(to) == Some(player)
    }

    /// Law V.6.2: mai nella radura della Terra bruciata. Law 13.7.2: mai da una Trappola. Law
    /// 13.2.3: i Corvi muovono senza governare. Law 11.2.2: lungo un fiume anche la Compagnia.
    pub(crate) fn may_move_between(&self, player: usize, from: usize, to: usize) -> bool {
        !self.board[to].scorched
            && !self.snared(player, from)
            && (self.nimble(player)
                || self.rules_one_end(player, from, to)
                || (self.players[player].faction == Faction::Riverfolk
                    && self.river_links(player, from).any(|c| c == to)))
    }

    /// Radure adiacenti (Law 2.2.1), o raggiungibili col Traghetto (Law M.3.5), verso cui il
    /// giocatore può muovere da `from`.
    pub(crate) fn move_destinations(&self, player: usize, from: usize) -> Vec<usize> {
        // Law 12.2.2: la Tana, adiacente alle radure coi tunnel, è sempre governata dal Ducato
        if from == BURROW {
            return self
                .tunnel_clearings()
                .into_iter()
                .filter(|&to| !self.board[to].scorched)
                .collect();
        }
        let mut to: Vec<usize> = self
            .adjacent_to(player, from)
            .chain(self.ferry_destinations(from))
            .filter(|&to| self.may_move_between(player, from, to))
            .collect();
        to.sort_unstable();
        // un sentiero e un fiume possono unire le stesse due radure
        to.dedup();
        if self.players[player].faction == Faction::Duchy
            && self.has_tunnel(from)
            && !self.snared(player, from)
        {
            to.push(BURROW);
        }
        to
    }

    /// Guerrieri del giocatore nella radura, o nella Tana.
    pub(crate) fn warriors_at(&self, player: usize, node: usize) -> u8 {
        if node == BURROW {
            self.duchy(player).burrow
        } else {
            self.board[node].warriors[player]
        }
    }

    fn warriors_at_mut(&mut self, player: usize, node: usize) -> &mut u8 {
        if node == BURROW {
            &mut self.duchy_mut(player).burrow
        } else {
            &mut self.board[node].warriors[player]
        }
    }

    /// Law M.3.5: "you may move": chi può nuotare fino a `to` e può anche prendere il Traghetto
    /// sceglie (passo `Crossing`). La pedina del Vagabondo non ha bisogno di governare (9.2.4).
    pub(crate) fn may_ride_or_swim(&self, player: usize, from: usize, to: usize) -> bool {
        from < MAX_CLEARINGS
            && self.adjacent_to(player, from).any(|c| c == to)
            && self.ferry_destinations(from).contains(&to)
            && (self.nimble(player) || self.rules_one_end(player, from, to))
    }

    /// Radure con guerrieri del giocatore da cui esiste almeno un movimento legale.
    pub(crate) fn move_origins(&self, player: usize) -> Vec<usize> {
        let burrow = (self.players[player].faction == Faction::Duchy).then_some(BURROW);
        (0..self.board.len())
            .chain(burrow)
            .filter(|&c| self.warriors_at(player, c) > 0)
            .filter(|&c| !self.move_destinations(player, c).is_empty())
            .collect()
    }

    /// Il giocatore ha almeno un movimento legale? Le azioni di fazione che muovono vanno
    /// offerte solo in questo caso.
    pub fn can_move(&self, player: usize) -> bool {
        !self.move_origins(player).is_empty()
    }

    pub(crate) fn move_warriors(&mut self, player: usize, from: usize, to: usize, n: u8) {
        *self.warriors_at_mut(player, from) -= n;
        *self.warriors_at_mut(player, to) += n;
        if to == BURROW {
            return;
        }
        // sul Lago le radure costiere non sono mai adiacenti fra loro: se non c'è un sentiero (o
        // un fiume, per chi lo usa) il movimento è col Traghetto
        if from != BURROW && !self.adjacent_to(player, from).any(|c| c == to) {
            self.use_ferry(player, to);
        }
        self.check_outrage(player, to);
        self.warlord_follows(player, from, to);
        self.offer_relics(player, from, to, n);
    }
}

#[cfg(test)]
mod tests {
    use crate::board::BuildingKind;
    use crate::state::{Action, Pending, Question, Step};
    use crate::testutil::{game, place_buildings};

    // Mappa Autunno: radura 0 adiacente a 1, 3, 4 (data/maps/fall.json)

    #[test]
    fn move_asks_origin_destination_count_then_moves() {
        let mut g = game(2);
        g.board[0].warriors[0] = 3;
        g.start(Step::MoveOrigin {
            player: 0,
            optional: false,
        });
        assert_eq!(g.legal_actions(), vec![Action::Clearing(0)]);
        g.apply(Action::Clearing(0)).unwrap();
        // governa la partenza: può andare in tutte le adiacenti
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Clearing(vec![1, 3, 4])
            }
        );
        g.apply(Action::Clearing(4)).unwrap();
        assert_eq!(
            g.pending(),
            &Pending::Decision {
                player: 0,
                question: Question::Number { min: 1, max: 3 }
            }
        );
        g.apply(Action::Number(2)).unwrap();
        assert_eq!((g.board[0].warriors[0], g.board[4].warriors[0]), (1, 2));
        // movimento finito: si torna alla domanda di prima (fine del Giorno)
        assert_eq!(g.legal_actions(), vec![Action::Button(0)]);
    }

    #[test]
    fn must_rule_origin_or_destination() {
        // Law 4.2.1: in 0 governa il giocatore 1; il giocatore 0 può andare solo dove governa
        let mut g = game(2);
        g.board[0].warriors = [1, 2, 0, 0, 0];
        g.board[1].warriors = [0, 1, 0, 0, 0];
        place_buildings(&mut g, 3, 0, BuildingKind::Workshop, 1);
        assert_eq!(g.move_destinations(0, 0), vec![3]);
        // il giocatore 1 governa la partenza: va ovunque
        assert_eq!(g.move_destinations(1, 0), vec![1, 3, 4]);
    }

    #[test]
    fn no_origin_without_a_legal_destination() {
        let mut g = game(2);
        g.board[0].warriors = [1, 2, 0, 0, 0];
        assert_eq!(g.move_origins(0), Vec::<usize>::new());
        assert!(!g.can_move(0));
        assert!(g.can_move(1));
    }

    #[test]
    fn illegal_choices_are_rejected() {
        let mut g = game(2);
        g.board[0].warriors[0] = 2;
        g.start(Step::MoveOrigin {
            player: 0,
            optional: false,
        });
        assert!(g.apply(Action::Clearing(5)).is_err());
        g.apply(Action::Clearing(0)).unwrap();
        assert!(g.apply(Action::Clearing(2)).is_err()); // 2 non è adiacente a 0
        g.apply(Action::Clearing(1)).unwrap();
        assert!(g.apply(Action::Number(0)).is_err());
        assert!(g.apply(Action::Number(3)).is_err());
    }
}
