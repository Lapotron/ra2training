//! Query the exact unmodified VERA numeric kernels used in the supplied version.
use vera20k_core::{util, rules::ini_parser::IniFile, rules::warhead_type::WarheadType,
    rules::weapon_type::WeaponType, util::native_x87::{NativeF32Bits as F32, NativeF64Bits as F64},
    util::fixed_math::ra2_speed_to_leptons_per_frame, util::native_x87::distance_3d_leptons};
use vera20k_sim_production::sim::production::factory::{build_step_rate,time_to_build,TimeToBuildInputs,PRODUCTION_STEPS};
#[allow(dead_code)]
#[path = "../../ra-arena/third_party/vera20k/src/sim/combat/damage/kernel.rs"]
mod kernel;

fn main() {
    let rules = std::fs::read("runtime/ini/rulesmd.ini").unwrap();
    let file = IniFile::from_bytes(&rules).unwrap();
    let general = file.section("General").unwrap();
    for (material,name) in [("ore","Riparius"),("gems","Cruentus")] {
        println!("M {material} {}",file.section(name).unwrap().read_int("Value",0));
    }
    let armor = ["none","flak","plate","light","medium","heavy","wood","steel","concrete","special_1","special_2"];
    for name in ["HARV","HTNK","E2","MTNK","LTNK","APOC","NAREFN","NAWEAP","NACNST"] {
        let row = file.section(name).unwrap();
        let cost = row.read_int("Cost", -1);
        let hp = row.read_int("Strength", -1);
        let armor_name = row.raw_value("Armor").unwrap().trim().to_ascii_lowercase();
        let armor_index = armor.iter().position(|&a| a == armor_name).unwrap();
        let speed = ra2_speed_to_leptons_per_frame(row.read_int("Speed", 0));
        let time = time_to_build(&TimeToBuildInputs {
            cost,build_speed: general.read_double_bits("BuildSpeed", F64::ONE),
            country_multiplier: F32::ONE,build_time_multiplier:row.read_double_to_float("BuildTimeMultiplier", F32::ONE),
            power_output: 200,power_drain:100,low_power_penalty:F32::ONE,min_low_power_speed:F32::ONE,
            max_low_power_speed:F32::ONE,factory_count:1,multiple_factory:F32::ONE,wall:false,wall_coefficient:F64::ONE
        });
        let rate=build_step_rate(time);
        let build=rate*PRODUCTION_STEPS;
        let storage=row.read_int("Storage",0);
        println!("U {name} {hp} {cost} {time} {rate} {build} {speed} {armor_name} {armor_index} {storage}");
        let Some(weapon)=row.raw_value("Primary") else {continue};
        let weapon=weapon.trim();
        let section=file.section(weapon).unwrap();
        let mut gun=WeaponType::from_ini_section(weapon,section);
        gun.damage=section.read_int("Damage",0);
        gun.range_leptons=section.read_range("Range",0);
        let war=section.raw_value("Warhead").unwrap().trim();
        let wh=WarheadType::from_ini_section(war,file.section(war).unwrap());
        println!("W {name} {weapon} {war} {} {} {} {}",gun.range_leptons,gun.damage,gun.rof,gun.burst);
        for (i, &verse) in wh.verses_f64.iter().enumerate() {
            let hit=kernel::apply_warhead_damage(gun.damage,wh.cell_spread_f64,wh.percent_at_max_f64,
                F64::from_bits(verse.to_bits()),0,false,general.read_int("MaxDamage",10_000));
            println!("H {name} {} {verse} {hit}",armor[i]);
        }
        let r=gun.range_leptons;
        for (dx,dy) in [(0,0),(r,0),(r,1),(r+1,0),(r+2,0),(r-1,55),(r*3/5,r*4/5),(r*3/5+1,r*4/5+1),(r,r)] {
            let d=distance_3d_leptons([0,0,0],[dx,dy,0]);
            println!("R {name} {dx} {dy} {d} {}",i32::from(d<=r));
        }
    }
}
