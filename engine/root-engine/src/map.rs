//! Mappa: radure e sentieri, caricati da `data/maps/*.json` (generati da tools/save_reader.py).

use serde::Deserialize;

/// Semi di radure e carte. Law 2.1.1: gli uccelli esistono solo sulle carte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Suit {
    Fox,
    Rabbit,
    Mouse,
    Bird,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clearing {
    /// None sulle mappe a semi casuali (Winter): li assegna il setup.
    pub suit: Option<Suit>,
    /// Law 2.2.3: spazi per gli edifici.
    pub slots: u8,
    pub corner: bool,
    /// Law 2.2.4: rovina a inizio partita.
    pub ruin: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Map {
    pub name: String,
    pub clearings: Vec<Clearing>,
    /// Law 2.2.1: radure adiacenti tramite sentiero (indici, ordinati).
    pub adjacent: Vec<Vec<usize>>,
    /// Law 3.3.1.II: le due coppie di angoli opposti.
    pub opposite_corners: Vec<[usize; 2]>,
}

#[derive(Deserialize)]
struct MapJson {
    name: String,
    clearings: Vec<ClearingJson>,
    paths: Vec<[usize; 2]>,
    opposite_corners: Vec<[usize; 2]>,
}

#[derive(Deserialize)]
struct ClearingJson {
    id: usize,
    suit: Option<Suit>,
    slots: u8,
    corner: bool,
    ruin: bool,
}

impl Map {
    pub fn opposite_corner(&self, clearing: usize) -> Option<usize> {
        self.opposite_corners.iter().find_map(|&[a, b]| {
            if a == clearing {
                Some(b)
            } else if b == clearing {
                Some(a)
            } else {
                None
            }
        })
    }

    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        let raw: MapJson = serde_json::from_str(text)?;
        let mut clearings = raw.clearings;
        clearings.sort_by_key(|c| c.id);
        let mut adjacent = vec![Vec::new(); clearings.len()];
        for [a, b] in raw.paths {
            adjacent[a].push(b);
            adjacent[b].push(a);
        }
        for near in &mut adjacent {
            near.sort_unstable();
        }
        Ok(Self {
            name: raw.name,
            clearings: clearings
                .into_iter()
                .map(|c| Clearing {
                    suit: c.suit,
                    slots: c.slots,
                    corner: c.corner,
                    ruin: c.ruin,
                })
                .collect(),
            adjacent,
            opposite_corners: raw.opposite_corners,
        })
    }
}
