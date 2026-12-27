"""Attach the CUDA sight experiment to a disposable git archive of Arena."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "runtime" / "gpu-arena-core"


def substitute(src, before, after):
    if src.count(before) != 1:
        raise RuntimeError(f"Unexpected Arena source near {before[:60]!r}")
    return src.replace(before, after)


def attach(folder):
    folder = Path(folder).resolve()
    if not folder.is_relative_to(LAB.parent.resolve()) or (folder / ".git").exists():
        raise ValueError("Use a private Arena archive under superai/runtime")
    vision = folder / "third_party/vera20k/src/sim/vision"
    knowledge, sight = vision / "shroud_knowledge.rs", vision / "mod.rs"
    main = folder / "engines/vera/host/src/main.rs"
    data = knowledge.read_text(encoding="utf8")
    layer = sight.read_text(encoding="utf8")
    host = main.read_text(encoding="utf8")
    anchor = "impl ShroudKnowledge {"
    data = substitute(data, anchor, anchor + """
    pub(super) fn gpu_sight_input(&self, index: u32) -> [u32; 6] {
        [index, self.local_sources, self.allied_sources, self.gap_counter as u32,
         self.friendly_gap_counter as u32, u32::from(self.open)
           | (u32::from(self.pending) << 1) | (u32::from(self.transient_visible) << 2)]
    }
""")
    layer = substitute(layer, "mod shroud_knowledge;", """mod shroud_knowledge;
mod gpu_sight;
pub use gpu_sight::report_gpu_sight;""")
    layer = substitute(layer, "        *cell = *cell & !PUBLISHED_FLAGS | self.shroud_knowledge[index].published_flags();",
                       "        *cell = *cell & !PUBLISHED_FLAGS | flags;")
    anchor = "    fn publish_knowledge(&mut self, index: usize) {"
    layer = substitute(layer, anchor, anchor + """
        self.apply_sight_flags(index, self.shroud_knowledge[index].published_flags());
    }

    fn apply_sight_flags(&mut self, index: usize, flags: u8) {""")
    layer = substitute(layer, """        for &index in &transient {
            self.publish_knowledge(index as usize);
        }""", """        if !self.gpu_sight_batch(gpu_sight::Pass::Transient, transient.iter().map(|&x| x as usize), &[]) {
            for &index in &transient {
                self.publish_knowledge(index as usize);
            }
        }""")
    layer = substitute(layer, """        for index in 0..self.cells.len() {
            self.publish_knowledge(index);
        }""", """        if !self.gpu_sight_batch(gpu_sight::Pass::Plane, 0..self.cells.len(), &[]) {
            for index in 0..self.cells.len() {
                self.publish_knowledge(index);
            }
        }""")
    anchor = "            let mut cleared = std::mem::take(&mut vis.tracked.cleared);"
    layer = substitute(layer, anchor, anchor + """
            if vis.gpu_sight_batch(gpu_sight::Pass::Restore, cleared.iter().map(|&x| x as usize), &alternate) {
                cleared.clear();
                vis.tracked.cleared = cleared;
                continue;
            }""")
    anchor = "fn main() -> Result<()> {"
    host = substitute(host, anchor, anchor + """
    struct SightStats;
    impl Drop for SightStats {
        fn drop(&mut self) { vera20k_core::sim::vision::report_gpu_sight(); }
    }
    let _sight_stats = SightStats;
""")
    for target, text in ((knowledge, data), (sight, layer), (main, host),
                         (vision / "gpu_sight.rs", (HERE / "gpu_sight.rs").read_text(encoding="utf8"))):
        target.write_text(text, encoding="utf8", newline="\n")


if __name__ == "__main__":
    attach(LAB / "src")
