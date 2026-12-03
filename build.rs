//! Builds Crucible's icon (and its name and description) into the Windows program itself, so
//! the .exe shows the crucible in File Explorer, on shortcuts and in the download.

fn main() {
    println!("cargo:rerun-if-changed=assets/crucible.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/crucible.ico");
        res.set("ProductName", "Crucible");
        res.set("FileDescription", "Crucible");
        res.set("LegalCopyright", "Copyright (c) 2026 Koda. MIT license.");
        if let Err(e) = res.compile() {
            // (Without the Windows resource compiler the game still builds, just without its
            // icon on the file.)
            println!("cargo:warning=couldn't build the icon into crucible.exe: {e}");
        }
    }
}
