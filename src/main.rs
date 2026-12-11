// A windowed program on Windows (no console window opening behind the game). Run from a
// terminal with one of the command-line modes, it writes to that terminal instead (see
// `talk_to_terminal`).
#![cfg_attr(windows, windows_subsystem = "windows")]

mod air;
mod app;
mod audio;
mod bench;
mod brand;
mod brush;
mod beam;
mod burn;
mod catalog;
mod chem;
mod clip;
mod cracks;
mod creations;
mod electric;
mod flame;
mod frame;
mod gas;
mod grid;
mod history;
mod icons;
mod light;
mod machines;
mod mesh;
mod gpu;
mod loading;
mod pins;
mod power;
mod pressure;
mod sleep;
mod render;
mod rigid;
mod scene;
mod sim;
mod soft;
mod sound;
mod thermal;
mod ui;
mod update;

/// The command-line modes (they print rather than open the game).
const TERMINAL_MODES: [&str; 9] = ["--bench", "--bench-scenes", "--gpu-check", "--thermal", "--rest", "--wav", "--snapshot", "--version", "--update"];

/// A windowed program has no terminal to write to: started from one in a command-line mode,
/// write to the terminal it was started from. (Output sent to a file or a pipe already goes
/// there.)
fn talk_to_terminal() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn AttachConsole(process: u32) -> i32;
        }
        const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
        unsafe {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| TERMINAL_MODES.contains(&a.as_str())) {
        talk_to_terminal();
    }
    if args.iter().any(|a| a == "--gpu-check") {
        bench::gpu_check(&args);
        return;
    }
    if args.iter().any(|a| a == "--bench-scenes") {
        bench::bench_scenes();
    } else if args.iter().any(|a| a == "--bench") {
        bench::bench();
    } else if args.iter().any(|a| a == "--thermal") {
        bench::thermal_tests();
    } else if args.iter().any(|a| a == "--rest") {
        bench::rest_tests();
    } else if args.iter().any(|a| a == "--wav") {
        bench::record_wav(&args);
    } else if args.iter().any(|a| a == "--snapshot") {
        bench::snapshots();
    } else if args.iter().any(|a| a == "--version") {
        println!("Crucible v{}", update::VERSION);
    } else if args.iter().any(|a| a == "--update") {
        update::check_now();
    } else {
        macroquad::Window::from_config(app::window_conf(), app::run());
    }
}
