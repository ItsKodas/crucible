//! Updating Crucible from inside the game: on startup (and on request) it asks GitHub for the
//! latest release of ItsKodas/crucible; if that is newer than this build, Settings offers it.
//! Downloading puts the new `crucible.exe` next to this one (as `crucible.exe.new`, with a
//! progress bar), and restarting swaps them (a running program can't be overwritten on
//! Windows, but it can be renamed: this one becomes `crucible.exe.old`, removed on the next
//! start) and starts the new one. All of it runs on a thread of its own, so the game never
//! waits on the network. `--no-update-check` skips the check on startup.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Where releases come from.
const LATEST: &str = "https://api.github.com/repos/ItsKodas/crucible/releases/latest";
/// The program file a release carries.
const ASSET: &str = "crucible.exe";
/// This build's version (from Cargo.toml).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug, PartialEq)]
pub enum State {
    /// Not checked yet.
    Idle,
    Checking,
    /// This is the latest.
    UpToDate,
    /// A newer release: its version, where to get its program, and how big it is.
    Available { version: String, url: String, size: u64 },
    Downloading { version: String, done: u64, total: u64 },
    /// Downloaded and checked; restarting puts it in place.
    Ready { version: String },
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

/// This program's file, and the new and old ones beside it.
fn paths() -> Option<(PathBuf, PathBuf, PathBuf)> {
    let exe = std::env::current_exe().ok()?;
    let new = exe.with_extension("exe.new");
    let old = exe.with_extension("exe.old");
    Some((exe, new, old))
}

/// Remove what the last update left behind (the old program it replaced).
pub fn clean_up() {
    if let Some((_, new, old)) = paths() {
        let _ = std::fs::remove_file(old);
        let _ = std::fs::remove_file(new);
    }
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(std::time::Duration::from_secs(10)).user_agent(concat!("Crucible-updater/", env!("CARGO_PKG_VERSION"))).build()
}

impl Updater {
    pub fn new() -> Self {
        Updater { state: Arc::new(Mutex::new(State::Idle)) }
    }

    pub fn state(&self) -> State {
        self.state.lock().map(|s| s.clone()).unwrap_or(State::Idle)
    }

    fn busy(&self) -> bool {
        matches!(self.state(), State::Checking | State::Downloading { .. })
    }

    /// Ask GitHub for the latest release (in the background).
    pub fn check(&self) {
        if self.busy() {
            return;
        }
        let state = self.state.clone();
        *state.lock().unwrap() = State::Checking;
        std::thread::spawn(move || {
            let result = (|| -> Result<State, String> {
                let body = agent().get(LATEST).set("Accept", "application/vnd.github+json").call().map_err(|e| short(&e.to_string()))?.into_string().map_err(|e| e.to_string())?;
                let json: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
                let version = json["tag_name"].as_str().ok_or("no release found")?.trim_start_matches(['v', 'V']).to_owned();
                if !newer(&version, VERSION) {
                    return Ok(State::UpToDate);
                }
                let asset = json["assets"].as_array().and_then(|a| a.iter().find(|x| x["name"].as_str() == Some(ASSET))).ok_or("the release has no crucible.exe")?;
                Ok(State::Available {
                    version,
                    url: asset["browser_download_url"].as_str().ok_or("no download link")?.to_owned(),
                    size: asset["size"].as_u64().unwrap_or(0),
                })
            })();
            *state.lock().unwrap() = result.unwrap_or_else(State::Failed);
        });
    }

    /// Download the available update next to this program (in the background).
    pub fn download(&self) {
        let State::Available { version, url, size } = self.state() else { return };
        let state = self.state.clone();
        *state.lock().unwrap() = State::Downloading { version: version.clone(), done: 0, total: size };
        std::thread::spawn(move || {
            let result = (|| -> Result<State, String> {
                let (_, new, _) = paths().ok_or("can't find where Crucible is")?;
                let response = agent().get(&url).call().map_err(|e| short(&e.to_string()))?;
                let total = response.header("Content-Length").and_then(|v| v.parse().ok()).unwrap_or(size);
                let mut reader = response.into_reader();
                let mut file = std::fs::File::create(&new).map_err(|e| format!("can't write next to Crucible ({e})"))?;
                let (mut buf, mut done) = (vec![0u8; 64 * 1024], 0u64);
                let mut head = Vec::new();
                loop {
                    let n = std::io::Read::read(&mut reader, &mut buf).map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    if head.len() < 2 {
                        head.extend_from_slice(&buf[..n.min(2)]);
                    }
                    std::io::Write::write_all(&mut file, &buf[..n]).map_err(|e| e.to_string())?;
                    done += n as u64;
                    *state.lock().unwrap() = State::Downloading { version: version.clone(), done, total };
                }
                drop(file);
                // A Windows program starts "MZ", and it came down whole.
                if !head.starts_with(b"MZ") || (total > 0 && done != total) {
                    let _ = std::fs::remove_file(&new);
                    return Err("the download didn't come through whole".into());
                }
                Ok(State::Ready { version })
            })();
            *state.lock().unwrap() = result.unwrap_or_else(State::Failed);
        });
    }

    /// Put the downloaded update in place of this program (it takes over next start).
    pub fn install(&self) -> Result<PathBuf, String> {
        let State::Ready { .. } = self.state() else { return Err("nothing downloaded".into()) };
        let (exe, new, old) = paths().ok_or("can't find where Crucible is")?;
        let _ = std::fs::remove_file(&old);
        std::fs::rename(&exe, &old).map_err(|e| format!("can't move the old program aside ({e})"))?;
        if let Err(e) = std::fs::rename(&new, &exe) {
            let _ = std::fs::rename(&old, &exe);
            return Err(format!("can't put the new program in place ({e})"));
        }
        Ok(exe)
    }

    /// Put the downloaded update in place and start it, with the same arguments. Only returns
    /// if that couldn't be done (and says why).
    pub fn restart(&self) -> Result<(), String> {
        let exe = self.install()?;
        let args: Vec<String> = std::env::args().skip(1).collect();
        std::process::Command::new(&exe).args(args).spawn().map_err(|e| format!("can't start the new program ({e})"))?;
        std::process::exit(0);
    }
}

/// `--update`: update in place from the command line (check, download, put in place), saying
/// what happens. The same steps as Settings, waited on.
pub fn update_now() {
    let u = Updater::new();
    let wait = |u: &Updater| {
        while matches!(u.state(), State::Checking | State::Downloading { .. }) {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    };
    println!("Crucible v{VERSION}: checking for updates...");
    u.check();
    wait(&u);
    match u.state() {
        State::UpToDate => println!("up to date"),
        State::Available { version, .. } => {
            println!("downloading v{version}...");
            u.download();
            wait(&u);
            match u.install() {
                Ok(_) => println!("updated to v{version}"),
                Err(e) => println!("couldn't update: {e}"),
            }
        }
        State::Failed(e) => println!("couldn't check: {e}"),
        s => println!("{s:?}"),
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
}
