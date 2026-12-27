mod stock;
use std::path::Path;
fn main() {
    println!(
        "Stock row masks {:?}",
        (0..stock::ROWS).map(stock::row_mask).collect::<Vec<_>>()
    );
    for g in stock::maps(Path::new("../yr"), Path::new("../ini/rulesmd.ini")) {
        let rows = g.rows();
        println!("{} label values {}", g.name, rows.concat().len());
    }
}
