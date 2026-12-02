p = 'crates/tp-world/src/lib.rs'
s = open(p, encoding='utf-8').read()
a = 'mod fracture_world;\n'
assert s.count(a) == 1
s = s.replace(a, 'pub mod crash_world;\n' + a)
open(p, 'w', encoding='utf-8', newline='\n').write(s)

p = 'crates/tp-world/src/world.rs'
s = open(p, encoding='utf-8').read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)


rep('''    crush_volume_plastic, detached_islands, detect_vehicle_crashes, execute_fracture,
    plough_furrow_in_volume, shave_volume, step_flying_chunks,''', '''    detached_islands, detect_vehicle_crashes, execute_fracture, shave_volume, step_flying_chunks,''')
rep('''    /// Each object's main matter once known (`mainMatterOf`, `fracture_world.rs`).
''', '''    /// The dents and crushes queued, the vehicles' plastic networks (`crash_world.rs`).
    pub dents: crate::crash_world::Dents,
    /// Each object's main matter once known (`mainMatterOf`, `fracture_world.rs`).
''')
rep('''            main_matters: Default::default(),
''', '''            main_matters: Default::default(),
            dents: Default::default(),
''')
start = s.index('''            for ev in crashes {
                let energy_j = 0.5 * ev.mass * ev.speed * ev.speed;''')
end = s.index('''        // 10. Ballistic flying fracture chunks''')
s = s[:start] + '''            for ev in crashes {
                // (the blow's energy, ½ m v²; its way into the body the velocity's change (a wall's: back from the front, a fall's: up from
                // the ground), the oracle's −moving / |moving| (`vehicles.ts:1073`); the port's went out of the body. No furrow ploughed at
                // a crash: the oracle's ground crash digs a crater (crash step 9), an object crash nothing)
                let energy_j = 0.5 * ev.mass * ev.speed * ev.speed;
                self.dent(ev.vehicle_id, ev.point, ev.normal, energy_j, None);
            }
        }
        // (the first dent queued stepped: `crash_world.rs`)
        self.step_dents();

''' + s[end:]
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print('ok')
