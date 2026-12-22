//! Mappa: radure e sentieri, caricati da `data/maps/*.json` (generati da tools/oracle/save_reader.py).

use serde::{Deserialize, Serialize};

/// Semi di radure e carte. Law 2.1.1: gli uccelli esistono solo sulle carte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Suit {
    Fox,
    Rabbit,
    Mouse,
    Bird,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Clearing {
    /// None sulle mappe a semi casuali (Winter): li assegna il setup.
    pub suit: Option<Suit>,
    /// Law 2.2.3: spazi per gli edifici.
    pub slots: u8,
    pub corner: bool,
    /// Law 2.2.4: rovina a inizio partita.
    pub ruin: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Map {
    pub name: String,
    pub clearings: Vec<Clearing>,
    /// Law 2.2.1: radure adiacenti tramite sentiero (indici, ordinati).
    pub adjacent: Vec<Vec<usize>>,
    /// Law 3.3.1.II: le due coppie di angoli opposti.
    pub opposite_corners: Vec<[usize; 2]>,
    /// Law M.4.2: sentieri chiusi ancora coperti dal segnalino (non sono in `adjacent`).
    pub closed_paths: Vec<[usize; 2]>,
    /// Fiumi (Law 2.2.1); sul Lago, il lago tra le radure costiere (Law M.3.2).
    pub rivers: Vec<[usize; 2]>,
    /// Law 2.4: foreste, indicizzate da 0.
    pub forests: Vec<Forest>,
    /// Law M.3.1, M.3.5: radura dove si trova ora il Traghetto.
    pub ferry: Option<usize>,
    /// Law M.3.3: radure costiere (con il Traghetto: quelle collegate dal lago, Law M.3.2).
    pub coastal: Vec<usize>,
    /// Law M.4.4: radura della Torre (il Passo).
    pub tower: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Forest {
    /// Radure che circondano la foresta.
    pub clearings: Vec<usize>,
    /// Foreste adiacenti (indici in `Map::forests`).
    pub adjacent: Vec<usize>,
}

#[derive(Deserialize)]
struct MapJson {
    name: String,
    clearings: Vec<ClearingJson>,
    paths: Vec<[usize; 2]>,
    opposite_corners: Vec<[usize; 2]>,
    closed_paths: Vec<[usize; 2]>,
    rivers: Vec<[usize; 2]>,
    forests: Vec<ForestJson>,
}

#[derive(Deserialize)]
struct ForestJson {
    id: usize,
    clearings: Vec<usize>,
    forests: Vec<usize>,
}

#[derive(Deserialize)]
struct ClearingJson {
    id: usize,
    suit: Option<Suit>,
    slots: u8,
    corner: bool,
    ruin: bool,
    features: Vec<String>,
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

    /// Glossario ("Map Edge"): la radura è sul giro di sentieri, anche chiusi, che delimita la
    /// mappa, cioè su un sentiero con una sola foresta accanto.
    pub fn on_edge(&self, clearing: usize) -> bool {
        let forests = |other: usize| {
            let between = self.forests.iter().map(|f| &f.clearings);
            between
                .filter(|c| c.contains(&clearing) && c.contains(&other))
                .count()
        };
        self.adjacent[clearing]
            .iter()
            .any(|&other| forests(other) == 1)
            || self
                .closed_paths
                .iter()
                .any(|&[a, b]| (a == clearing || b == clearing) && forests(a + b - clearing) == 1)
    }

    /// Law M.4.3: toglie per sempre il segnalino del sentiero chiuso `index`; le due radure
    /// diventano adiacenti.
    pub fn open_path(&mut self, index: usize) {
        let [a, b] = self.closed_paths.remove(index);
        for (x, y) in [(a, b), (b, a)] {
            let near = &mut self.adjacent[x];
            if let Err(at) = near.binary_search(&y) {
                near.insert(at, y);
            }
        }
    }

    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        let raw: MapJson = serde_json::from_str(text)?;
        let mut clearings = raw.clearings;
        clearings.sort_by_key(|c| c.id);
        let with = |feature: &str| {
            clearings
                .iter()
                .position(|c| c.features.iter().any(|f| f == feature))
        };
        let (ferry, tower) = (with("ferry"), with("tower"));
        // Law M.3.2: sul Lago i fiumi sono il lago, che collega fra loro le radure costiere
        let mut coastal: Vec<usize> = match ferry {
            Some(_) => raw.rivers.iter().flatten().copied().collect(),
            None => Vec::new(),
        };
        coastal.sort_unstable();
        coastal.dedup();
        // nei JSON le foreste hanno id dopo le radure
        let first = clearings.len();
        let mut forests = raw.forests;
        forests.sort_by_key(|f| f.id);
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
            closed_paths: raw.closed_paths,
            rivers: raw.rivers,
            forests: forests
                .into_iter()
                .map(|f| Forest {
                    clearings: f.clearings,
                    adjacent: f.forests.into_iter().map(|id| id - first).collect(),
                })
                .collect(),
            ferry,
            coastal,
            tower,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(name: &str) -> Map {
        let path = format!("{}/../../data/maps/{name}.json", env!("CARGO_MANIFEST_DIR"));
        Map::from_json(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn closed_paths_are_not_adjacent_until_opened() {
        // Law M.4.2: le radure collegate da un sentiero chiuso non sono adiacenti
        let mut map = load("mountain");
        assert_eq!(map.closed_paths.len(), 6);
        assert!(!map.adjacent[1].contains(&2) && !map.adjacent[2].contains(&1));
        // Law M.4.3: rimuovere il segnalino apre il sentiero per sempre
        map.open_path(1);
        assert_eq!(map.closed_paths.len(), 5);
        assert!(map.adjacent[1].contains(&4) && map.adjacent[4].contains(&1));
        assert!(map.adjacent[1].windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn the_map_edge_is_the_outer_loop() {
        // Glossario ("Map Edge"): sulla Montagna contano anche i sentieri chiusi [1,2] [1,4] [9,10]
        for (name, inside) in [
            ("fall", vec![3, 5, 6]),
            ("winter", vec![5, 6]),
            ("lake", vec![4, 5, 8]),
            ("mountain", vec![3, 7]),
        ] {
            let map = load(name);
            let found: Vec<usize> = (0..12).filter(|&c| !map.on_edge(c)).collect();
            assert_eq!(found, inside, "{name}");
        }
    }

    #[test]
    fn map_pieces_rivers_and_forests_are_loaded() {
        let fall = load("fall");
        assert_eq!((fall.ferry, fall.tower), (None, None));
        assert_eq!(fall.rivers.len(), 4);
        // Law 2.4: foreste con le radure che le circondano e le foreste vicine
        assert_eq!(fall.forests.len(), 7);
        assert_eq!(fall.forests[0].clearings, vec![0, 1, 2, 3]);
        assert_eq!(fall.forests[0].adjacent, vec![1, 2]);
        // Law M.3.1: Traghetto nella radura d'angolo costiera; Law M.4.1: Torre al centro
        assert_eq!(load("lake").ferry, Some(11));
        assert_eq!(load("lake").coastal, vec![4, 5, 8, 11]);
        assert!(fall.coastal.is_empty());
        assert_eq!(load("mountain").tower, Some(3));
    }
}
