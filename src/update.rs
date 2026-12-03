//! Knowing when there is a newer Crucible: on startup (and on request) it asks GitHub for the
//! latest release of ItsKodas/crucible; if that is newer than this build, Settings says so,
//! and its button opens the release page in the browser to download it from. Crucible never
//! downloads or replaces programs itself (a program that fetches an exe and swaps itself for
//! it looks like malware to antivirus software). The check runs on a thread of its own, so
//! the game never waits on the network. `--no-update-check` skips the check on startup.

use std::sync::{Arc, Mutex};

/// Where releases come from.
const LATEST: &str = "https://api.github.com/repos/ItsKodas/crucible/releases/latest";
/// The page to get the latest release from.
pub const RELEASE_PAGE: &str = "https://github.com/ItsKodas/crucible/releases/latest";
/// This build's version (from Cargo.toml).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug, PartialEq)]
pub enum State {
    /// Not checked yet.
    Idle,
    Checking,
    /// This is the latest.
    UpToDate,
    /// A newer release is out: its version.
    Available { version: String },
    Failed(String),
}

pub struct Updater {
    state: Arc<Mutex<State>>,
}

/// "v1.2.3" or "1.2.3" as numbers (anything after a number is ignored).
fn parse(v: &str) -> Vec<u64> {
    v.trim_start_matches(['v', 'V']).split('.').map(|p| p.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap_or(0)).collect()
}

/// Whether version `a` is newer than `b`.
pub fn newer(a: &str, b: &str) -> bool {
    let (mut a, mut b) = (parse(a), parse(b));
    let n = a.len().max(b.len());
    a.resize(n, 0);
    b.resize(n, 0);
    a > b
}

/// Remove what updates from older versions of Crucible left behind (they swapped the program
/// for a new one, leaving the old one beside it as `crucible.exe.old`).
pub fn clean_up() {
    if let Ok(exe) = std::env::current_exe() {
        let _ = std::fs::remove_file(exe.with_extension("exe.old"));
        let _ = std::fs::remove_file(exe.with_extension("exe.new"));
    }
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(std::time::Duration::from_secs(10)).user_agent(concat!("Crucible-updater/", env!("CARGO_PKG_VERSION"))).build()
}

/// The latest release's version, from GitHub.
fn latest() -> Result<String, String> {
    let body = agent().get(LATEST).set("Accept", "application/vnd.github+json").call().map_err(|e| short(&e.to_string()))?.into_string().map_err(|e| e.to_string())?;
    let json: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    Ok(json["tag_name"].as_str().ok_or("no release found")?.trim_start_matches(['v', 'V']).to_owned())
}

/// Open the release page in the browser.
pub fn open_release_page() {
    #[cfg(windows)]
    {
        #[link(name = "shell32")]
        unsafe extern "system" {
            fn ShellExecuteW(hwnd: isize, op: *const u16, file: *const u16, params: *const u16, dir: *const u16, show: i32) -> isize;
        }
        let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
        let (op, page) = (wide("open"), wide(RELEASE_PAGE));
        const SW_SHOWNORMAL: i32 = 1;
        unsafe {
            ShellExecuteW(0, op.as_ptr(), page.as_ptr(), std::ptr::null(), std::ptr::null(), SW_SHOWNORMAL);
        }
    }
}

impl Updater {
    pub fn new() -> Self {
        Updater { state: Arc::new(Mutex::new(State::Idle)) }
    }

    pub fn state(&self) -> State {
        self.state.lock().map(|s| s.clone()).unwrap_or(State::Idle)
    }

    /// Ask GitHub for the latest release (in the background).
    pub fn check(&self) {
        if self.state() == State::Checking {
            return;
        }
        let state = self.state.clone();
        *state.lock().unwrap() = State::Checking;
        std::thread::spawn(move || {
            let result = latest().map(|version| if newer(&version, VERSION) { State::Available { version } } else { State::UpToDate });
            *state.lock().unwrap() = result.unwrap_or_else(State::Failed);
        });
    }
}

/// `--update`: say whether there is a newer Crucible, and where to get it.
pub fn check_now() {
    println!("Crucible v{VERSION}: checking for updates...");
    match latest() {
        Ok(v) if newer(&v, VERSION) => println!("v{v} is out: get it from {RELEASE_PAGE}"),
        Ok(_) => println!("up to date"),
        Err(e) => println!("couldn't check: {e}"),
    }
}

/// A network error, short enough to show.
fn short(e: &str) -> String {
    let e = e.lines().next().unwrap_or(e);
    if e.len() > 60 { format!("{}...", &e[..57]) } else { e.to_owned() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_as_numbers() {
        assert!(newer("v0.2.0", "0.1.0"));
        assert!(newer("0.10.0", "0.9.3"));
        assert!(newer("1.0", "0.99.99"));
        assert!(!newer("v0.1.0", "0.1.0"), "the same isn't newer");
        assert!(!newer("0.1.0", "0.1.1"));
        assert!(newer("0.1.0.1", "0.1.0"));
    }

    #[test]
    fn it_only_ever_opens_its_own_release_page() {
        assert!(RELEASE_PAGE.starts_with("https://github.com/ItsKodas/crucible/"));
    }
}
