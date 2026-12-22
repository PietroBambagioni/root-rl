//! Euristica IA di `tuber-canis` portata in Rust su `root-engine`.
//!
//! Implementa le costanti e la logica estratte da `GameAssembly.dll` per i tre livelli
//! (`Easy`, `Medium`, `Hard`) e le 4 fazioni del motore base:
//! Marchesa de Cat, Dinastie dell'Eyrie, Alleanza dei Boschi e Vagabondo.
//! Deterministica rispetto al seed fornito a [`TuberAi::new`].

pub mod agreement;
pub mod alliance;
pub mod anti_leader;
pub mod cards;
pub mod combat;
pub mod constants;
pub mod eyrie;
pub mod marquise;
pub mod profile;
pub mod search;
pub mod shared;
pub mod vagabond;

pub use constants::{AiConstants, AiDifficulty};

use root_engine::{Action, Button, Faction, GameState, Pending, Question, Rng, Step};

use combat::BattleEvalContext;
use eyrie::EyrieAiState;
use marquise::MarquiseAiState;

/// Agente euristico `tuber-canis` con stato per-turno e RNG deterministico.
#[derive(Clone, Debug)]
pub struct TuberAi {
    difficulty: AiDifficulty,
    rng: Rng,
    marquise: MarquiseAiState,
    eyrie: EyrieAiState,
}

impl TuberAi {
    pub fn new(difficulty: AiDifficulty, seed: u64) -> Self {
        Self {
            difficulty,
            rng: Rng::new(seed),
            marquise: MarquiseAiState::default(),
            eyrie: EyrieAiState::default(),
        }
    }

    pub fn difficulty(&self) -> AiDifficulty {
        self.difficulty
    }

    /// Azzera la cache interna di turno (es. iniziando una nuova partita con la stessa istanza).
    pub fn reset(&mut self) {
        self.marquise = MarquiseAiState::default();
        self.eyrie = EyrieAiState::default();
    }

    /// Sceglie un'azione legale per la decisione pendente in `state`.
    /// Restituisce `None` se `state` è in attesa di un evento casuale o la partita è finita.
    pub fn choose_action(&mut self, state: &GameState) -> Option<Action> {
        let Pending::Decision { player, question } = state.pending() else {
            return None;
        };
        let player = *player;
        let legal = state.legal_actions();
        if legal.is_empty() {
            return None;
        }
        if legal.len() == 1 {
            return Some(legal[0]);
        }

        if state.faction(player).is_expansion() {
            // il loro profilo ufficiale non è ancora stato portato: mosse legali a caso
            return Some(legal[self.rng.below(legal.len() as u64) as usize]);
        }

        let step = state.current_step()?;
        let c = self.difficulty.constants();

        // Iniezione casualità su Easy/Medium (`AIProfile.MakeChoice` e `EyrieDynastiesAIProfile.MakeChoice`)
        if let Some(rand_act) = self.maybe_random_choice(state, player, step, question, &legal, c) {
            return Some(rand_act);
        }

        let action = self.evaluate_step(state, player, step, question, &legal, c);
        // Garanzia di legalità assoluta: se un ramo producesse un'azione fuori `legal`, ripiega sulla prima legale
        if legal.contains(&action) {
            Some(action)
        } else {
            Some(legal[0])
        }
    }

    /// Sceglie e restituisce l'indice nello spazio piatto delle azioni (`GameState::encode_action`).
    pub fn choose_action_index(&mut self, state: &GameState) -> Option<usize> {
        let act = self.choose_action(state)?;
        state.encode_action(act)
    }

    fn maybe_random_choice(
        &mut self,
        state: &GameState,
        player: usize,
        step: Step,
        question: &Question,
        legal: &[Action],
        c: &AiConstants,
    ) -> Option<Action> {
        let should_rand = if state.faction(player) == Faction::Eyrie {
            let forbidden = matches!(
                step,
                Step::DecreeAdd { .. } | Step::DecreeAddColumn { .. } | Step::EyrieLeader { .. }
            );
            let invisible = matches!(
                step,
                Step::DiscardDown { .. }
                    | Step::Outrage { .. }
                    | Step::BattleAmbush { .. }
                    | Step::BattleFoil { .. }
                    | Step::BirdsongCards { .. }
            );
            eyrie::should_randomize(state, player, invisible, forbidden, c, &mut self.rng)
        } else {
            c.random_decision_chance > 0.0
                && profile::next_f64(&mut self.rng) < f64::from(c.random_decision_chance)
        };

        if !should_rand {
            return None;
        }

        // `FilterRandomSelection`: esclude i bottoni di Dominio dalla scelta casuale
        let filtered: Vec<Action> = match question {
            Question::Buttons(btns) => legal
                .iter()
                .copied()
                .filter(|&a| match a {
                    Action::Button(i) => !matches!(
                        btns.get(i),
                        Some(Button::ActivateDominance | Button::TakeDominance)
                    ),
                    _ => true,
                })
                .collect(),
            _ => legal.to_vec(),
        };
        if filtered.is_empty() {
            return None;
        }
        let idx = self.rng.below(filtered.len() as u64) as usize;
        Some(filtered[idx])
    }

    fn battle_ctx(&self, state: &GameState, player: usize) -> BattleEvalContext {
        match state.faction(player) {
            Faction::Marquise => self.marquise.battle_ctx(state, player),
            Faction::Eyrie => self.eyrie.battle_ctx(),
            _ => BattleEvalContext::default(),
        }
    }

    fn evaluate_step(
        &mut self,
        state: &GameState,
        player: usize,
        step: Step,
        question: &Question,
        legal: &[Action],
        c: &AiConstants,
    ) -> Action {
        let bctx = self.battle_ctx(state, player);
        let rng = &mut self.rng;

        match (step, question) {
            // --- Menu del Giorno ---
            (Step::Daylight, Question::Buttons(btns)) => match state.faction(player) {
                Faction::Marquise => marquise::choose_daylight_button(
                    state,
                    player,
                    btns,
                    &mut self.marquise,
                    self.difficulty,
                    c,
                    rng,
                ),
                Faction::Eyrie => {
                    eyrie::choose_daylight_button(state, player, btns, &mut self.eyrie, c)
                }
                Faction::Alliance => alliance::choose_daylight_button(state, player, btns, c),
                Faction::Vagabond => vagabond::choose_daylight_button(state, player, btns, c, rng),
                _ => Action::Button(0),
            },

            // --- Menu dell'Alba (carte permanenti) ---
            (Step::BirdsongCards { .. }, Question::Buttons(btns)) => {
                shared::choose_birdsong_cards(state, player, btns, c)
            }

            // --- Movimento comune (Marchesa / Aquile / Alleanza / Calzolaio) ---
            (
                Step::MoveOrigin { optional, .. },
                Question::Clearing(cls) | Question::OptionalClearing(cls),
            ) => match state.faction(player) {
                Faction::Marquise => marquise::choose_move_origin(
                    state,
                    player,
                    cls,
                    optional,
                    &self.marquise,
                    c,
                    rng,
                ),
                Faction::Alliance => alliance::choose_move_origin(state, player, cls, c, rng),
                Faction::Eyrie => {
                    let best = profile::choose_best_f64(cls, rng, |orig| {
                        state
                            .move_destinations_from(player, orig)
                            .into_iter()
                            .map(|dest| {
                                f64::from(eyrie::valuation_for_move(
                                    state,
                                    player,
                                    orig,
                                    dest,
                                    [0; 4],
                                    &self.eyrie,
                                    c,
                                ))
                            })
                            .fold(f64::NEG_INFINITY, f64::max)
                    });
                    match best {
                        Some((orig, sc)) if !optional || sc > 0.0 => Action::Clearing(orig),
                        _ if optional => Action::Pass,
                        _ => Action::Clearing(cls[0]),
                    }
                }
                _ => Action::Clearing(cls[0]),
            },
            (Step::MoveDestination { from, .. }, Question::Clearing(cls)) => {
                match state.faction(player) {
                    Faction::Marquise => marquise::choose_move_destination(
                        state,
                        player,
                        from,
                        cls,
                        &self.marquise,
                        c,
                        rng,
                    ),
                    Faction::Eyrie => eyrie::choose_move_destination(
                        state,
                        player,
                        from,
                        cls,
                        &self.eyrie,
                        c,
                        rng,
                    ),
                    Faction::Alliance => {
                        alliance::choose_move_destination(state, player, from, cls, c, rng)
                    }
                    _ => profile::choose_best_f64(cls, rng, |dest| {
                        f64::from(profile::base_valuation_for_move(state, player, dest, c))
                    })
                    .map_or_else(|| Action::Clearing(cls[0]), |(d, _)| Action::Clearing(d)),
                }
            }
            (Step::MoveCount { from, to, .. }, Question::Number { min, max }) => {
                match state.faction(player) {
                    Faction::Marquise => marquise::choose_move_count(
                        state,
                        player,
                        from,
                        to,
                        *min,
                        *max,
                        &mut self.marquise,
                    ),
                    Faction::Eyrie => eyrie::choose_move_count(state, player, to, *min, *max),
                    Faction::Alliance => {
                        alliance::choose_move_count(state, player, from, to, *min, *max, c)
                    }
                    _ => {
                        let min_def = profile::clearing_minimum_defenders(state, player, from, c);
                        let n = ((*max as i32) - min_def).clamp(*min as i32, *max as i32);
                        Action::Number(n as u32)
                    }
                }
            }

            // --- Battaglia comune ---
            (Step::BattleClearing { attacker }, Question::Clearing(cls)) => {
                shared::choose_battle_clearing(state, attacker, cls, c, bctx, rng)
            }
            (Step::BattleDefender { attacker, clearing }, Question::Player(defs)) => {
                shared::choose_battle_defender(state, attacker, clearing, defs, c, bctx, rng)
            }
            (
                Step::BattleAmbush {
                    attacker,
                    defender,
                    clearing,
                },
                Question::Card { cards: cs, .. },
            ) => shared::choose_ambush(state, attacker, defender, clearing, cs, rng),
            (Step::BattleFoil { .. }, Question::Card { cards: cs, .. }) => {
                shared::choose_foil_ambush(state, cs, rng)
            }
            (
                Step::BattleEffects {
                    attacker,
                    defender,
                    clearing,
                    rolled,
                    defender_turn,
                    mods,
                },
                Question::Card { cards: cs, .. },
            ) => combat::choose_battle_effect(
                state,
                attacker,
                defender,
                clearing,
                rolled,
                defender_turn,
                mods,
                cs,
            )
            .map_or(Action::Pass, Action::Card),
            (Step::RemovePieces { taker, .. }, Question::Piece(ps)) => {
                shared::choose_remove_piece(state, taker, ps, rng)
            }

            // --- Crafting, Scarto e Dominio ---
            (Step::Craft { first, .. }, Question::Card { cards: cs, .. }) => {
                shared::choose_craft_card(state, player, cs, !first, c, rng)
            }
            (Step::CraftPay { .. }, Question::Clearing(cls)) => {
                shared::choose_craft_pay_any(state, player, cls, rng)
            }
            (Step::DiscardDown { .. }, Question::Card { cards: cs, .. }) => {
                shared::choose_discard(state, player, cs, c, rng)
            }
            (Step::ActivateDominance { .. }, Question::Card { cards: cs, .. }) => {
                shared::choose_dominance_to_activate(state, player, cs, rng)
            }
            (Step::TakeDominance { .. }, Question::Card { cards: cs, .. }) => {
                let idx = rng.below(cs.len() as u64) as usize;
                Action::Card(cs[idx])
            }
            (Step::SpendForDominance { .. }, Question::Card { cards: cs, .. }) => {
                profile::choose_worst(cs, rng, |cid| cards::card_value(state, player, cid, c))
                    .map_or_else(|| Action::Card(cs[0]), Action::Card)
            }

            // --- Carte permanenti e mappe ---
            (Step::TaxCollector { .. }, Question::Clearing(cls)) => {
                shared::choose_tax_collector_clearing(state, player, cls, c, rng)
            }
            (Step::StandAndDeliver { .. }, Question::Player(ps)) => {
                let (best_t, _) = shared::eval_stand_and_deliver(state, player);
                if let Some(t) = best_t.filter(|t| ps.contains(t)) {
                    Action::Player(t)
                } else {
                    Action::Player(ps[0])
                }
            }
            (Step::CommandWarren { .. }, Question::OptionalClearing(cls)) => {
                shared::choose_command_warren(state, player, cls, c, bctx, rng)
            }
            (Step::BetterBurrowBank { .. }, Question::Player(ps)) => {
                shared::choose_better_burrow_bank_target(state, player, ps, rng)
            }
            (Step::Codebreakers { .. }, Question::Player(ps)) => {
                profile::choose_best(ps, rng, |p| state.hand(p).len() as i32)
                    .map_or_else(|| Action::Player(ps[0]), Action::Player)
            }
            (Step::OpenPathFrom { .. } | Step::OpenPathTo { .. }, Question::Clearing(cls)) => {
                let idx = rng.below(cls.len() as u64) as usize;
                Action::Clearing(cls[idx])
            }
            (Step::OpenPathCard { .. }, Question::Card { cards: cs, .. }) => {
                profile::choose_worst(cs, rng, |cid| cards::card_value(state, player, cid, c))
                    .map_or_else(|| Action::Card(cs[0]), Action::Card)
            }

            // --- Marchesa ---
            (Step::MarquiseKeep { .. }, Question::Clearing(cls)) => marquise::choose_keep(cls, rng),
            (Step::MarquiseStartingBuilding { keep, index, .. }, Question::Clearing(cls)) => {
                marquise::choose_starting_building(state, player, keep, index, cls, rng)
            }
            (
                Step::MarquisePlace { .. } | Step::MarquisePayWood { .. },
                Question::Clearing(cls),
            ) => {
                let idx = rng.below(cls.len() as u64) as usize;
                Action::Clearing(cls[idx])
            }
            (Step::SpendBird { .. }, Question::Card { cards: cs, .. }) => {
                marquise::choose_spend_bird(state, player, cs, c, rng)
            }
            (Step::FieldHospital { warriors, .. }, Question::Card { cards: cs, .. }) => {
                marquise::choose_field_hospital(state, player, warriors, cs, c, rng)
            }
            (Step::MarquiseBuildClearing { .. }, Question::Clearing(cls)) => {
                marquise::choose_build_clearing(state, player, cls, rng)
            }
            (Step::MarquiseBuildKind { clearing, .. }, Question::Piece(ps)) => {
                marquise::choose_build_kind(state, player, clearing, ps, rng)
            }
            (Step::OverworkCard { .. }, Question::Card { cards: cs, .. }) => {
                marquise::choose_overwork_card(state, player, cs, c, rng)
            }
            (Step::OverworkClearing { .. }, Question::Clearing(cls)) => {
                marquise::choose_overwork_clearing(state, player, cls, c, rng)
            }

            // --- Aquile ---
            (Step::EyrieCorner { .. }, Question::Clearing(cls)) => {
                eyrie::choose_starting_corner(state, player, cls, rng)
            }
            (Step::EyrieLeader { .. }, Question::Leader(ls)) => {
                eyrie::choose_leader(state, player, ls, c, rng)
            }
            (Step::EyrieNewRoost { .. }, Question::Clearing(cls)) => {
                let idx = rng.below(cls.len() as u64) as usize;
                Action::Clearing(cls[idx])
            }
            (Step::DecreeAdd { first, .. }, Question::Card { cards: cs, .. }) => {
                eyrie::choose_decree_add(state, player, first, cs, &mut self.eyrie, c, rng)
            }
            (Step::DecreeAddColumn { card, .. }, Question::Column(cols)) => {
                eyrie::choose_decree_column(card, cols, &mut self.eyrie)
            }
            (Step::DecreeResolve { .. }, Question::Buttons(btns)) => {
                eyrie::choose_decree_between_buttons(state, player, btns, c)
            }
            (Step::DecreeResolve { column, used, .. }, Question::Suit(suits)) => {
                eyrie::choose_decree_suit(state, player, column, used, suits, &self.eyrie, c, rng)
            }
            (Step::DecreeTarget { action, .. }, Question::Clearing(cls)) => {
                eyrie::choose_decree_target(state, player, action, cls, &mut self.eyrie, c, rng)
            }

            // --- Alleanza dei Boschi ---
            (Step::AllianceRevolt { .. }, Question::OptionalClearing(cls)) => {
                alliance::choose_revolt(state, player, cls, c, rng)
            }
            (Step::AllianceSpread { .. }, Question::OptionalClearing(cls)) => {
                alliance::choose_spread(state, player, cls, rng)
            }
            (Step::SpendSupporters { .. }, Question::Card { cards: cs, .. }) => {
                alliance::choose_spend_supporter(state, cs, rng)
            }
            (Step::DiscardSupporters { .. }, Question::Card { cards: cs, .. }) => {
                alliance::choose_discard_supporter(state, player, cs, rng)
            }
            (Step::Mobilize { .. }, Question::Card { cards: cs, .. }) => {
                alliance::choose_mobilize_card(state, player, cs, c, rng)
            }
            (Step::Train { .. }, Question::Card { cards: cs, .. }) => {
                alliance::choose_train_card(state, player, cs, c, rng)
            }
            (Step::MilitaryOperations { .. }, Question::Buttons(btns)) => {
                alliance::choose_evening_button(state, player, btns, c, rng)
            }
            (Step::AllianceRecruit { .. }, Question::Clearing(cls)) => {
                alliance::choose_recruit_clearing(state, player, cls, rng)
            }
            (Step::Organize { .. }, Question::Clearing(cls)) => {
                alliance::choose_organize_clearing(state, player, cls, c, rng)
            }
            (Step::Outrage { .. }, Question::Card { cards: cs, .. }) => {
                shared::choose_outrage_card(state, player, cs, c, rng)
            }

            // --- Vagabondo ---
            (Step::VagabondCharacter { .. }, Question::Character(chs)) => {
                vagabond::choose_character(state, chs, rng)
            }
            (Step::VagabondForest { .. }, Question::Clearing(cls)) => {
                vagabond::choose_starting_forest(state, cls, rng)
            }
            (Step::VagabondRefresh { .. }, Question::Item(its)) => {
                vagabond::choose_refresh(state, player, its, rng)
            }
            (Step::VagabondSlip { .. }, Question::OptionalClearing(cls)) => {
                vagabond::choose_slip(state, player, cls, c, rng)
            }
            (Step::VagabondCapacity { .. }, Question::Item(its)) => {
                vagabond::choose_capacity_discard(state, player, its, rng)
            }
            (Step::VagabondMove { .. }, Question::Clearing(cls)) => {
                vagabond::choose_move_destination(state, player, cls, false, c, rng)
            }
            (Step::VagabondGlide { .. }, Question::Clearing(cls)) => {
                vagabond::choose_move_destination(state, player, cls, true, c, rng)
            }
            (Step::VagabondRepair { .. }, Question::Item(its)) => {
                vagabond::choose_repair(state, player, its, rng)
            }
            (Step::VagabondDamage { .. }, Question::Item(its)) => {
                vagabond::choose_damage(state, player, its, rng)
            }
            (Step::VagabondExplore { .. }, Question::OptionalItem(its)) => {
                vagabond::choose_explore_item(state, player, its, rng)
            }
            (Step::VagabondStrike { .. }, Question::Player(ps)) => {
                vagabond::choose_strike_target(state, player, ps, c, rng)
            }
            (Step::VagabondStrikePiece { target, .. }, Question::Piece(ps)) => {
                vagabond::choose_strike_piece(state, target, ps, rng)
            }
            (Step::VagabondAid { .. }, Question::Player(ps)) => {
                vagabond::choose_aid_target(state, player, ps, c, rng)
            }
            (Step::VagabondAidCard { target, .. }, Question::Card { cards: cs, .. }) => {
                vagabond::choose_aid_card(state, player, target, cs, c, rng)
            }
            (Step::VagabondAidExhaust { .. }, Question::Item(its)) => {
                vagabond::choose_aid_exhaust(state, player, its, rng)
            }
            (Step::VagabondAidTake { .. }, Question::OptionalItem(its)) => {
                vagabond::choose_aid_take(state, player, its, rng)
            }
            (Step::VagabondQuest { .. }, Question::Quest(qs)) => {
                vagabond::choose_quest(state, player, qs, c, rng)
            }
            (Step::VagabondQuestReward { quest, .. }, Question::Buttons(btns)) => {
                vagabond::choose_quest_reward(state, player, quest, btns, c)
            }
            (Step::VagabondImprovise { .. }, Question::Item(its)) => {
                vagabond::choose_improvise_item(state, player, its, rng)
            }
            (Step::VagabondCoalition { .. }, Question::Player(ps)) => {
                vagabond::choose_coalition_partner(state, ps, rng)
            }
            (
                Step::VagabondAllyMove { .. } | Step::VagabondBattleAlly { .. },
                Question::OptionalPlayer(ps),
            ) => {
                if ps.is_empty() {
                    Action::Pass
                } else {
                    let idx = rng.below(ps.len() as u64) as usize;
                    Action::Player(ps[idx])
                }
            }
            (Step::VagabondAllyCount { .. }, Question::Number { max, .. }) => Action::Number(*max),
            (Step::VagabondAllyHits { left, .. }, Question::Number { min, max }) => {
                vagabond::choose_ally_hits(state, *min, *max, left)
            }
            (Step::VagabondSteal { .. }, Question::Player(ps)) => {
                vagabond::choose_steal_target(state, player, ps, rng)
            }
            (Step::VagabondDayLabor { .. }, Question::Card { cards: cs, .. }) => {
                vagabond::choose_day_labor(state, player, cs, c, rng)
            }
            (Step::VagabondInstigate { .. }, Question::Player(ps)) => {
                vagabond::choose_instigate_attacker(state, player, ps, c, rng)
            }
            (Step::VagabondInstigateDefender { attacker, .. }, Question::Player(ps)) => {
                vagabond::choose_instigate_defender(state, player, attacker, ps, c, rng)
            }
            (Step::VagabondEnlist { defender, arbiter }, Question::OptionalPlayer(ps)) => {
                vagabond::choose_enlist_arbiter(state, defender, arbiter, ps)
            }
            (
                Step::VagabondSwiftStrike {
                    attacker,
                    defender,
                    clearing,
                    rolled,
                    defender_turn,
                    mods,
                },
                Question::OptionalItem(its),
            ) => vagabond::choose_swift_strike(
                state,
                attacker,
                defender,
                clearing,
                rolled,
                defender_turn,
                mods,
                its,
            ),

            // Fallback per passi automatici o non interattivi
            _ => legal[0],
        }
    }
}

/// Funzione stateless di comodità: crea una vista temporanea e restituisce un'azione legale.
pub fn choose_action(state: &GameState, difficulty: AiDifficulty, rng: &mut Rng) -> Option<Action> {
    let mut ai = TuberAi::new(difficulty, rng.next_u64());
    ai.choose_action(state)
}
