//! Stock Arena graph builder and the original Rust BFS oracle, no match launch.
use std::path::Path;
use vera20k_core::{
    assets::asset_manager::{AssetManager, MediaArchiveMode},
    map::{
        cell_index::CellGrid,
        resolved_terrain::ResolvedTerrainGrid,
        source,
        theater::load_theater_for_play,
        zone_build::{
            node_movement_classes, rebuild_node_indices, rebuild_zone_ids_for_passability,
        },
    },
    rules::{
        ini_parser::IniFile, locomotor_type::MovementZone, overlay_types::OverlayTypeRegistry,
        terrain_rules::TerrainRules,
    },
    sim::pathfinding::{
        passability::MOVEMENT_ZONE_PASSABILITY as MATRIX, zone_build::movement_class_for_cell,
        zone_map::raw_zone_invalid,
    },
};

pub const ROWS: usize = MATRIX.len();
pub fn row_mask(row: usize) -> u8 {
    MATRIX[row]
        .iter()
        .enumerate()
        .fold(0, |mask, (col, &value)| {
            mask | (u8::from(value == 1) << col)
        })
}

#[derive(Clone)]
pub struct Graph {
    pub name: String,
    pub classes: Vec<u8>,
    pub adj: Vec<Vec<u32>>,
    pub invalid: u32,
}

impl Graph {
    pub fn labels(&self, row: usize) -> Vec<u32> {
        rebuild_zone_ids_for_passability(
            &self.classes,
            self.classes.len() as u32 - 1,
            &self.adj,
            |class| MATRIX[row][class as usize] == 1,
            self.invalid,
        )
    }
    pub fn rows(&self) -> Vec<Vec<u32>> {
        (0..ROWS).map(|r| self.labels(r)).collect()
    }
    pub fn edges(&self) -> Vec<[u32; 2]> {
        let mut pairs = Vec::new();
        for (node, adj) in self.adj.iter().enumerate() {
            for &other in adj {
                assert!(self.adj[other as usize].contains(&(node as u32)));
                if node as u32 <= other {
                    pairs.push([node as u32, other]);
                }
            }
        }
        pairs
    }
}

pub fn maps(retail: &Path, rules: &Path) -> Vec<Graph> {
    let retail = retail.canonicalize().unwrap();
    let mut assets = AssetManager::new(&retail, MediaArchiveMode::STOCK_DIGITAL).unwrap();
    let ini = IniFile::from_bytes(&std::fs::read(rules).unwrap()).unwrap();
    let terrain = TerrainRules::from_ini(&ini);
    let overlays = OverlayTypeRegistry::from_ini(&ini, None);
    assert_eq!(MovementZone::all_ground().len(), ROWS);
    for (i, zone) in MovementZone::all_ground().iter().enumerate() {
        assert_eq!(zone.matrix_row(), Some(i));
    }
    [
        "XMP32S8.MAP",
        "PCOFDUNE.MAP",
        "XHAILMARY.MAP",
        "TOUROFEGYPT.MAP",
    ]
    .into_iter()
    .map(|name| {
        let map = source::load_map_by_name_or_path_with_assets(&retail, name, &assets)
            .unwrap()
            .map;
        let theater =
            load_theater_for_play(&mut assets, &map.header.theater, false).expect("Theater");
        let grid = ResolvedTerrainGrid::build(
            &map,
            Some(&theater),
            Some(&assets),
            Some(&terrain),
            Some(&overlays),
            false,
            0,
        );
        let side = (map.header.width + map.header.height) as u16;
        let mut classes = Vec::new();
        let mut levels = Vec::new();
        for y in 0..side {
            for x in 0..side {
                classes.push(movement_class_for_cell(&grid, x, y));
                levels.push(grid.cell(x, y).map_or(0, |c| c.level));
            }
        }
        let (ids, count, buckets) = rebuild_node_indices(&classes, &levels, false, side, side);
        let graph = Graph {
            name: name.to_owned(),
            classes: node_movement_classes(&classes, &ids, count),
            adj: buckets.into_adjacency(count),
            invalid: raw_zone_invalid(CellGrid::for_extent(side, side)),
        };
        let mut hist = [0_usize; 8];
        for &c in &graph.classes[1..] {
            hist[c as usize] += 1;
        }
        eprintln!(
            "{name} side={side} nodes={count} edges={} class_hist={hist:?}",
            graph.edges().len()
        );
        graph
    })
    .collect()
}
