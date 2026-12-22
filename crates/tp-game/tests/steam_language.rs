//! The language chosen in Steam for the game: none, and no failure, where Steam is not built in.

#[test]
#[cfg(not(feature = "steam"))]
fn without_steam_no_language_is_told() {
    assert_eq!(tp_game::steam_language(), None);
}
