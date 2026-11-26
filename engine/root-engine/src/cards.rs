//! Mazzo: una voce per ogni carta fisica, caricata da `data/cards/*.json`.

use serde::Deserialize;

use crate::map::Suit;

/// Indice di una carta fisica in `CardDb::cards`.
pub type CardId = u16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    /// Tipo di carta, es. "fox_ambush" (più copie fisiche hanno lo stesso tipo).
    pub kind: String,
    pub suit: Suit,
    /// Law 2.1.3: carta Dominio.
    pub dominance: bool,
    /// Law 2.1.2: carta imboscata.
    pub ambush: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardDb {
    pub cards: Vec<Card>,
}

#[derive(Deserialize)]
struct CardJson {
    id: String,
    suit: Suit,
    traits: Vec<String>,
    count: usize,
}

impl CardDb {
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        let raw: Vec<CardJson> = serde_json::from_str(text)?;
        let cards = raw
            .into_iter()
            .flat_map(|c| {
                let card = Card {
                    dominance: c.traits.iter().any(|t| t == "DominanceCard"),
                    ambush: c.traits.iter().any(|t| t == "AmbushCard"),
                    kind: c.id,
                    suit: c.suit,
                };
                std::iter::repeat_n(card, c.count)
            })
            .collect();
        Ok(Self { cards })
    }
}
