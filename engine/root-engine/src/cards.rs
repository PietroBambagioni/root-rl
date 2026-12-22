//! Mazzo: una voce per ogni carta fisica, caricata da `data/cards/*.json`.

use serde::{Deserialize, Serialize};

use crate::map::Suit;

/// Indice di una carta fisica in `CardDb::cards`.
pub type CardId = u16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    /// Tipo di carta, es. "fox_ambush" (più copie fisiche hanno lo stesso tipo).
    pub kind: String,
    /// Indice del tipo (0..`CardDb::kinds`), uguale per le copie.
    pub kind_index: usize,
    pub suit: Suit,
    /// Law 2.1.3: carta Dominio.
    pub dominance: bool,
    /// Law 2.1.2: carta imboscata.
    pub ambush: bool,
    /// Law 4.1: None se la carta non si può fabbricare (imboscate, Dominio).
    pub craft: Option<Craft>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Craft {
    /// Law 4.1.1: un pezzo di crafting per voce. `Bird` = qualsiasi seme (il "?" sulla carta;
    /// nei dati del gioco è scritto come bird).
    pub cost: Vec<Suit>,
    pub effect: CraftEffect,
    /// Law 3.2.2: punti per un oggetto fabbricato.
    pub vp: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CraftEffect {
    /// Law 4.1.2: effetto immediato che dà un oggetto.
    Item(Item),
    /// Law 4.1.2: altro effetto immediato (i Favori). Effetto non ancora implementato.
    Immediate,
    /// Law 4.1.3: effetto permanente, la carta resta nell'area di gioco.
    Persistent,
}

/// Oggetti della riserva (Law 5.1.5). I nomi sono quelli dei dati del gioco.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Item {
    Boot,
    Sack,
    Crossbow,
    Hammer,
    Sword,
    Teapot,
    Goldstack,
    /// Law 9.3.5: la torcia, solo fra gli oggetti del Vagabondo (non si fabbrica).
    Torch,
}

impl Item {
    pub const COUNT: usize = 8;
}

/// Law 5.1.5: 2 stivali, 2 sacche, 1 balestra, 1 martello, 2 spade, 2 tè, 2 monete.
pub const ITEM_SUPPLY: [u8; Item::COUNT] = [2, 2, 1, 1, 2, 2, 2, 0];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardDb {
    pub cards: Vec<Card>,
    /// Tipi di carta distinti (le copie di una carta hanno lo stesso `Card::kind_index`).
    pub kinds: usize,
}

#[derive(Deserialize)]
struct CardJson {
    id: String,
    suit: Suit,
    traits: Vec<String>,
    count: usize,
    craft_cost: Vec<Suit>,
    crafting_type: Option<String>,
    items: Vec<Item>,
    vp: u32,
}

impl CardDb {
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        let raw: Vec<CardJson> = serde_json::from_str(text)?;
        let kinds = raw.len();
        let cards = raw
            .into_iter()
            .enumerate()
            .flat_map(|(kind_index, c)| {
                let effect = match (c.crafting_type.as_deref(), c.items.first()) {
                    (Some("OneTime"), Some(&item)) => Some(CraftEffect::Item(item)),
                    (Some("Persistent"), _) => Some(CraftEffect::Persistent),
                    (Some(_), _) => Some(CraftEffect::Immediate),
                    (None, _) => None,
                };
                let craft = effect.map(|effect| Craft {
                    cost: c.craft_cost,
                    effect,
                    vp: c.vp,
                });
                let card = Card {
                    craft,
                    dominance: c.traits.iter().any(|t| t == "DominanceCard"),
                    ambush: c.traits.iter().any(|t| t == "AmbushCard"),
                    kind: c.id,
                    kind_index,
                    suit: c.suit,
                };
                std::iter::repeat_n(card, c.count)
            })
            .collect();
        Ok(Self { cards, kinds })
    }
}
