//! Concordanza fra l'euristica e le mosse registrate dal gioco digitale (T4.8): misura quanto il
//! porting imita le IA vere prima di usarlo come avversario di training.

use root_engine::{visit_replay_decisions, Pending};

use crate::{AiDifficulty, TuberAi};

/// Una decisione con più di una scelta legale lungo il percorso del replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Agreement {
    pub player: usize,
    /// Fazione di chi decide, in minuscolo (`marquise`, `eyrie`, ...).
    pub faction: String,
    /// Variante dello `Step` che pone la domanda (es. `MoveOrigin`).
    pub step: String,
    pub legal: usize,
    /// L'euristica sceglie la stessa azione del gioco.
    pub agree: bool,
}

/// Rigioca un replay e chiede a una `TuberAi` per giocatore la mossa a ogni decisione. Anche le
/// decisioni forzate passano dall'IA, così la sua memoria di turno segue la partita, ma si
/// riportano solo quelle con più di una scelta (le stesse dei campioni BC).
pub fn replay_agreement(
    replay_json: &str,
    map_json: &str,
    cards_json: &str,
    difficulty: AiDifficulty,
    seed: u64,
) -> Result<Vec<Agreement>, String> {
    let mut ais: Vec<TuberAi> = Vec::new();
    let mut rows = Vec::new();
    visit_replay_decisions(replay_json, map_json, cards_json, |game, action| {
        let Pending::Decision { player, .. } = *game.pending() else {
            unreachable!("visit_replay_decisions visita solo decisioni");
        };
        if ais.is_empty() {
            ais = (0..game.num_players())
                .map(|p| TuberAi::new(difficulty, seed + p as u64))
                .collect();
        }
        let choice = ais[player].choose_action(game);
        // come i campioni BC: scelte distinte nella maschera (azioni diverse possono avere lo stesso indice)
        let legal = game.action_mask().iter().filter(|&&b| b != 0).count();
        if legal > 1 {
            let step = game
                .current_step()
                .map(|s| format!("{s:?}"))
                .unwrap_or_default();
            let end = step.find([' ', '{', '(']).unwrap_or(step.len());
            rows.push(Agreement {
                player,
                faction: format!("{:?}", game.faction(player)).to_lowercase(),
                step: step[..end].to_string(),
                legal,
                agree: choice == Some(action),
            });
        }
        Ok(())
    })?;
    Ok(rows)
}

/// Come `replay_agreement`, ma restituisce anche il nome dell'azione reale e di quella scelta
/// da `TuberAi` per costruire la matrice di confusione per passo.
#[allow(clippy::type_complexity)]
pub fn replay_agreement_details(
    replay_json: &str,
    map_json: &str,
    cards_json: &str,
    difficulty: AiDifficulty,
    seed: u64,
) -> Result<Vec<(usize, String, String, String, String, bool)>, String> {
    let mut ais: Vec<TuberAi> = Vec::new();
    let mut rows = Vec::new();
    visit_replay_decisions(replay_json, map_json, cards_json, |game, action| {
        let Pending::Decision { player, .. } = *game.pending() else {
            unreachable!("visit_replay_decisions visita solo decisioni");
        };
        if ais.is_empty() {
            ais = (0..game.num_players())
                .map(|p| TuberAi::new(difficulty, seed + p as u64))
                .collect();
        }
        let choice = ais[player].choose_action(game);
        let legal = game.action_mask().iter().filter(|&&b| b != 0).count();
        if legal > 1 {
            let step = game
                .current_step()
                .map(|s| format!("{s:?}"))
                .unwrap_or_default();
            let end = step.find([' ', '{', '(']).unwrap_or(step.len());
            let names = game.action_names();
            let actual_name = game
                .encode_action(action)
                .and_then(|i| names.get(i))
                .cloned()
                .unwrap_or_else(|| format!("{action:?}"));
            let chosen_name = choice
                .and_then(|c| game.encode_action(c))
                .and_then(|i| names.get(i))
                .cloned()
                .unwrap_or_else(|| format!("{choice:?}"));
            rows.push((
                player,
                format!("{:?}", game.faction(player)).to_lowercase(),
                step[..end].to_string(),
                actual_name,
                chosen_name,
                choice == Some(action),
            ));
        }
        Ok(())
    })?;
    Ok(rows)
}
