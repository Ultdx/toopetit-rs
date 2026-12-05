//! The weather for a game (`weather/v1`): a named weather set in over a few seconds, an event of the game's own, what the weather is at a
//! point now (clouds, wind, rain, snow, storm).

use glam::DVec3;
use tp_scene::weather::{WeatherEvent, WeatherState};
use tp_world::{Command, CommandOutcome, VoxelWorld, WeatherPreset};

/// The named weathers, in the order a game shows them.
pub const PRESETS: [WeatherPreset; 7] = [
    WeatherPreset::Clear,
    WeatherPreset::Cloudy,
    WeatherPreset::Overcast,
    WeatherPreset::Rain,
    WeatherPreset::Storm,
    WeatherPreset::Snow,
    WeatherPreset::Blizzard,
];

/// A named weather set in (over `tp_world::PRESET_FADE` s, the events before forgotten).
pub fn set_weather(world: &mut VoxelWorld, preset: WeatherPreset) -> Result<(), String> {
    match world.apply_command(Command::Weather(preset.command())) {
        CommandOutcome::Refused(why) => Err(why),
        _ => Ok(()),
    }
}

/// A weather event of the game's own (a storm front, lightning, a fog), added to those going on, or alone (`clear`).
pub fn add_weather(world: &mut VoxelWorld, event: WeatherEvent, clear: bool) -> Result<(), String> {
    let c = tp_world::WeatherCommand { event: Some(event), drop_fronts: false, clear };
    match world.apply_command(Command::Weather(c)) {
        CommandOutcome::Refused(why) => Err(why),
        _ => Ok(()),
    }
}

/// The weather at `at` now.
pub fn weather_at(world: &VoxelWorld, at: DVec3) -> WeatherState {
    world.scene_weather.state_at(at.x, at.z, world.weather_time())
}
