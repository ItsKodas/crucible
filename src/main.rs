mod air;
mod app;
mod audio;
mod bench;
mod brand;
mod brush;
mod catalog;
mod clip;
mod creations;
mod flame;
mod frame;
mod grid;
mod history;
mod icons;
mod machines;
mod mesh;
mod render;
mod rigid;
mod scene;
mod sim;
mod soft;
mod sound;
mod thermal;
mod ui;
mod update;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--bench") {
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
        update::update_now();

    } else {
        macroquad::Window::from_config(app::window_conf(), app::run());
    }
}
