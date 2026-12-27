# Economy in the GPU training simulator

Each call to [economy.cuh](economy.cuh) covers 16 game frames for one side. The host and CUDA versions share the same integer calculations. These are reduced scenarios. A good return in this simulator still needs evaluation in stock RA Arena.

## Correspondence to VERA

Source paths below refer to RA Arena revision `b91bfb84d40a21e1380522c1d33c61fd32fb5ee2`. The [reference records](oracle.json) bind the local YR rules, Rust artifacts and extraction code.

| Component | Rule used here | Reference |
|---|---|---|
| Production cadence | 54 stages, with frames per stage equal to total build duration divided by 54, truncated and clamped to 1–255 | [build_step_rate and time_to_build](../../ra-arena/third_party/vera20k/src/sim/production/factory.rs#L632) |
| Due payment | Debit remaining balance divided by the stages remaining *after* the tentative increment. Stage 53 clears the balance. Completion still waits for stage 54. Insufficient credits leave the stage and balance unchanged. | [next_step_charge and apply_step_result](../../ra-arena/third_party/vera20k/src/sim/production/factory.rs#L404) |
| Retry | The cadence timer restarts on every due attempt, including an unpaid attempt | [resolve_cadence_step](../../ra-arena/third_party/vera20k/src/sim/production/factory.rs#L1738) |
| Income | For whole bales, income multiplier 1 and ordinary positive balances, unloading pays 25 credits per ore bale or 50 per gem bale. Inventory never increases spendable cash before unloading. | [add_tiberium_credits](../../ra-arena/third_party/vera20k/src/sim/economy.rs#L257), [material values](oracle.json) |
| Mining | A War Miner holds 40 bales. At default load rate 2, the productive cut interval is 19 frames. Each successful cut takes one bale. | [harvest_cutting](../../ra-arena/third_party/vera20k/src/sim/miner/miner_system.rs#L1259), [reduction](../../ra-arena/third_party/vera20k/src/sim/miner/miner_system.rs#L1637) |
| Delivery | The refinery pad lies three cells east and one south of its northwest corner in map coordinates. The default dump gate is 15 frames. | [refinery_dock](../../ra-arena/third_party/vera20k/src/sim/miner/refinery_dock.rs#L1), [rule defaults](../../ra-arena/third_party/vera20k/src/rules/ruleset/general.rs#L4277) |

## Training approximations

* Each side has one effective factory lane and one dock. E2 shares that lane. The action mask controls advanced production. A hold command leaves current work running. Destruction clears the factory's head without refund. If all slots are occupied, fully paid products wait at stage 54 for a slot.
* The simulator assumes normal power and country multipliers. It carries production and cutting timer remainders across calls. Movement, arrival, unload, damage and the next order are resolved at simulation boundaries. A delivery can fund production from the following call. The unit exit is a fixed offset.
* Deposits are resource patches measured in bales. They do not regenerate. A miner with a depleted patch delivers any partial load, then searches again. Cargo remains single-resource and keeps its source patch until delivery. A restored cargo with no known source is treated as ordinary ore.
* Routing compares round-trip distance, estimated value per time or nearby threats. New routes require a visible deposit. A miner remembers its destination when sight is lost. Enemy positions affect routing only within a 12-cell sight radius of the miner or refinery. An empty marker at coordinate (0, 0) is reserved for padding. Straight movement omits native pathfinding, collisions and radio handshakes.
* A dry field with no other visible resources leaves miners waiting. Exploration can reveal a new route. Multiple miners cannot extract the same last bale or unload through the same dock in one simulation interval.

## Tests

From a Visual Studio developer shell inside this directory, run `cl.exe /nologo /std:c++20 /O2 /EHsc /W4 test_economy.cpp` and then `.\test_economy.exe`. The [standalone tests](test_economy.cpp) cover bill rounding, completion timing, stalls and recovery, factory destruction, blocked exits, mining cadence, depleted deposits, cash conservation, dock contention, route selection and hidden contacts. The upstream scheduler fixture actually builds a 530-credit order. A separate 540-credit check exercises non-divisible stage charges.
