//! Crucible's own window frame (Windows): the system title bar is taken away and the game's
//! top bar stands in for it. Its empty parts drag the window (double-click maximises), the
//! window still resizes from its edges and snaps like any other, and the top bar draws its
//! own minimise, maximise and close buttons (see hud.rs).
//!
//! macroquad has no option for this, so the window's message handler is wrapped: asked how
//! big its frame is (`WM_NCCALCSIZE`), the window answers "none" (all of it is ours to draw),
//! and asked what is under the cursor (`WM_NCHITTEST`) it answers "the caption" over the top
//! bar's empty parts and "the edge" near its edges. Everything else goes on to macroquad.
//! `--native-frame` keeps the usual frame. Elsewhere than Windows this does nothing.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};

/// What the frame hit-tests against, set by the top bar every frame: its height, and where its
/// controls are (those take clicks; the rest of the bar drags the window). Client pixels.
struct Bar {
    height: f32,
    controls: Vec<[f32; 4]>,
}

static BAR: Mutex<Bar> = Mutex::new(Bar { height: 0.0, controls: Vec::new() });
static ACTIVE: AtomicBool = AtomicBool::new(false);
static WINDOW: AtomicIsize = AtomicIsize::new(0);
static OLD_PROC: AtomicIsize = AtomicIsize::new(0);

/// How far in from the edge (pixels) a drag resizes the window.
const EDGE: i32 = 6;

/// Whether the window is drawn with Crucible's own frame (so the top bar draws the window
/// buttons).
pub fn custom() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Tell the frame where the top bar and its controls are (call every frame).
pub fn set_bar(height: f32, controls: Vec<[f32; 4]>) {
    if let Ok(mut b) = BAR.lock() {
        b.height = height;
        b.controls = controls;
    }
}

#[cfg(windows)]
mod win {
    pub type Hwnd = isize;
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Rect {
        pub left: i32,
        pub top: i32,
        pub right: i32,
        pub bottom: i32,
    }
    #[repr(C)]
    pub struct Point {
        pub x: i32,
        pub y: i32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetCurrentThreadId() -> u32;
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        pub fn EnumThreadWindows(thread: u32, f: unsafe extern "system" fn(Hwnd, isize) -> i32, l: isize) -> i32;
        pub fn IsWindowVisible(h: Hwnd) -> i32;
        pub fn GetWindowLongPtrA(h: Hwnd, index: i32) -> isize;
        pub fn SetWindowLongPtrA(h: Hwnd, index: i32, value: isize) -> isize;
        pub fn CallWindowProcA(prev: isize, h: Hwnd, msg: u32, w: usize, l: isize) -> isize;
        pub fn SetWindowPos(h: Hwnd, after: Hwnd, x: i32, y: i32, cx: i32, cy: i32, flags: u32) -> i32;
        pub fn ScreenToClient(h: Hwnd, p: *mut Point) -> i32;
        pub fn GetClientRect(h: Hwnd, r: *mut Rect) -> i32;
        pub fn ShowWindow(h: Hwnd, cmd: i32) -> i32;
        pub fn IsZoomed(h: Hwnd) -> i32;
        pub fn GetSystemMetrics(index: i32) -> i32;
        pub fn PostMessageA(h: Hwnd, msg: u32, w: usize, l: isize) -> i32;
        pub fn GetWindowRect(h: Hwnd, r: *mut Rect) -> i32;
        pub fn MonitorFromWindow(h: Hwnd, flags: u32) -> isize;
        pub fn GetMonitorInfoA(monitor: isize, info: *mut MonitorInfo) -> i32;
        pub fn IsIconic(h: Hwnd) -> i32;
        pub fn GetForegroundWindow() -> Hwnd;
        pub fn GetShellWindow() -> Hwnd;
        pub fn GetWindowThreadProcessId(h: Hwnd, pid: *mut u32) -> u32;
        pub fn GetClassNameA(h: Hwnd, name: *mut u8, len: i32) -> i32;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetCurrentProcessId() -> u32;
    }
    pub const MONITOR_DEFAULTTONEAREST: u32 = 2;
    #[repr(C)]
    pub struct MonitorInfo {
        pub size: u32,
        pub monitor: Rect,
        pub work: Rect,
        pub flags: u32,
    }
    pub const MONITOR_DEFAULTTOPRIMARY: u32 = 1;
    pub const GWLP_WNDPROC: i32 = -4;
    pub const GWL_STYLE: i32 = -16;
    pub const WS_THICKFRAME: isize = 0x0004_0000;
    pub const WS_MAXIMIZEBOX: isize = 0x0001_0000;
    pub const WS_MINIMIZEBOX: isize = 0x0002_0000;
    pub const WS_CAPTION: isize = 0x00C0_0000;
    pub const WM_NCCALCSIZE: u32 = 0x0083;
    pub const WM_NCHITTEST: u32 = 0x0084;
    pub const WM_CLOSE: u32 = 0x0010;
    pub const WM_SYSCOMMAND: u32 = 0x0112;
    pub const SC_KEYMENU: usize = 0xF100;
    pub const SWP_NOSIZE: u32 = 0x1;
    pub const SWP_NOMOVE: u32 = 0x2;
    pub const SWP_NOZORDER: u32 = 0x4;
    pub const SWP_FRAMECHANGED: u32 = 0x20;
    pub const SW_MAXIMIZE: i32 = 3;
    pub const SW_MINIMIZE: i32 = 6;
    pub const SW_RESTORE: i32 = 9;
    pub const SM_CXFRAME: i32 = 32;
    pub const SM_CYFRAME: i32 = 33;
    pub const SM_CXPADDEDBORDER: i32 = 92;
    pub const HTCLIENT: isize = 1;
    pub const HTCAPTION: isize = 2;
    pub const HTLEFT: isize = 10;
    pub const HTRIGHT: isize = 11;
    pub const HTTOP: isize = 12;
    pub const HTTOPLEFT: isize = 13;
    pub const HTTOPRIGHT: isize = 14;
    pub const HTBOTTOM: isize = 15;
    pub const HTBOTTOMLEFT: isize = 16;
    pub const HTBOTTOMRIGHT: isize = 17;
}

#[cfg(windows)]
unsafe extern "system" fn find_window(h: win::Hwnd, out: isize) -> i32 {
    // The game's one visible window on this thread.
    if unsafe { win::IsWindowVisible(h) } != 0 {
        unsafe { *(out as *mut isize) = h };
        return 0;
    }
    1
}

#[cfg(windows)]
unsafe extern "system" fn frame_proc(h: win::Hwnd, msg: u32, wp: usize, lp: isize) -> isize {
    use win::*;
    let old = OLD_PROC.load(Ordering::Relaxed);
    match msg {
        // No system frame: the whole window is the game's (when maximised, kept inside the
        // screen: a maximised window reaches past it by its frame's width).
        WM_NCCALCSIZE if wp != 0 => {
            if unsafe { IsZoomed(h) } != 0 {
                let r = lp as *mut Rect;
                let pad = unsafe { GetSystemMetrics(SM_CXPADDEDBORDER) };
                let (fx, fy) = unsafe { (GetSystemMetrics(SM_CXFRAME) + pad, GetSystemMetrics(SM_CYFRAME) + pad) };
                unsafe {
                    (*r).left += fx;
                    (*r).right -= fx;
                    (*r).top += fy;
                    (*r).bottom -= fy;
                }
            }
            0
        }
        // Alt on its own would open the window's menu (and swallow the next keys): Alt is for
        // pinning (see pins.rs), so it doesn't.
        WM_SYSCOMMAND if wp & 0xFFF0 == SC_KEYMENU => 0,
        WM_NCHITTEST => {
            let mut p = Point { x: (lp & 0xffff) as i16 as i32, y: ((lp >> 16) & 0xffff) as i16 as i32 };
            let mut r = Rect { left: 0, top: 0, right: 0, bottom: 0 };
            unsafe {
                ScreenToClient(h, &mut p);
                GetClientRect(h, &mut r);
            }
            // Its edges resize it (not when maximised).
            if unsafe { IsZoomed(h) } == 0 {
                let (l, rt, t, b) = (p.x < EDGE, p.x >= r.right - EDGE, p.y < EDGE, p.y >= r.bottom - EDGE);
                let edge = match (l, rt, t, b) {
                    (true, _, true, _) => Some(HTTOPLEFT),
                    (_, true, true, _) => Some(HTTOPRIGHT),
                    (true, _, _, true) => Some(HTBOTTOMLEFT),
                    (_, true, _, true) => Some(HTBOTTOMRIGHT),
                    (true, ..) => Some(HTLEFT),
                    (_, true, ..) => Some(HTRIGHT),
                    (_, _, true, _) => Some(HTTOP),
                    (.., true) => Some(HTBOTTOM),
                    _ => None,
                };
                if let Some(e) = edge {
                    return e;
                }
            }
            // The top bar's empty parts drag it.
            if let Ok(bar) = BAR.lock() {
                let (x, y) = (p.x as f32, p.y as f32);
                if y < bar.height && !bar.controls.iter().any(|c| x >= c[0] && x < c[0] + c[2] && y >= c[1] && y < c[1] + c[3]) {
                    return HTCAPTION;
                }
            }
            let _ = old;
            HTCLIENT
        }
        _ => unsafe { CallWindowProcA(old, h, msg, wp, lp) },
    }
}

/// Take the system title bar away (call once, from the game's thread, once the window is up).
pub fn install() {
    #[cfg(windows)]
    unsafe {
        use win::*;
        let mut h: isize = 0;
        EnumThreadWindows(GetCurrentThreadId(), find_window, &mut h as *mut isize as isize);
        if h == 0 {
            return;
        }
        WINDOW.store(h, Ordering::Relaxed);
        // Keep the frame styles (resizing, snapping, the shadow, minimise and maximise from the
        // taskbar); only what the frame takes up changes.
        let style = GetWindowLongPtrA(h, GWL_STYLE);
        SetWindowLongPtrA(h, GWL_STYLE, style | WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX);
        let old = SetWindowLongPtrA(h, GWLP_WNDPROC, frame_proc as *const () as usize as isize);
        OLD_PROC.store(old, Ordering::Relaxed);
        ACTIVE.store(true, Ordering::Relaxed);
        SetWindowPos(h, 0, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED);
        centre(h);
    }
}

/// Put the window in the middle of the screen it opened on (the main one if it's on none),
/// clear of the taskbar; a window bigger than the screen goes to its top left.
#[cfg(windows)]
unsafe fn centre(h: win::Hwnd) {
    use win::*;
    let mut r = Rect { left: 0, top: 0, right: 0, bottom: 0 };
    let mut info = MonitorInfo { size: std::mem::size_of::<MonitorInfo>() as u32, monitor: r, work: r, flags: 0 };
    unsafe {
        if GetWindowRect(h, &mut r) == 0 || GetMonitorInfoA(MonitorFromWindow(h, MONITOR_DEFAULTTOPRIMARY), &mut info) == 0 {
            return;
        }
        let (w, ht) = (r.right - r.left, r.bottom - r.top);
        let a = info.work;
        let x = a.left + ((a.right - a.left - w) / 2).max(0);
        let y = a.top + ((a.bottom - a.top - ht) / 2).max(0);
        SetWindowPos(h, 0, x, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER);
    }
}

/// Whether Crucible should idle (stop simulating, draw rarely): its window is minimised, or
/// another program fills a whole screen in front of it (a full-screen game). Running flat out
/// behind a game starved it of frames, and a game that keeps the mouse in the middle by putting
/// it back each frame let it slip off the screen between them.
pub fn idle() -> bool {
    #[cfg(windows)]
    unsafe {
        use win::*;
        let mut h = WINDOW.load(Ordering::Relaxed);
        if h == 0 {
            EnumThreadWindows(GetCurrentThreadId(), find_window, &mut h as *mut isize as isize);
            if h == 0 {
                return false;
            }
        }
        if IsIconic(h) != 0 {
            return true;
        }
        let fg = GetForegroundWindow();
        if fg == 0 || fg == h || fg == GetShellWindow() {
            return false;
        }
        // (One of Crucible's own, or the desktop itself, doesn't count.)
        let mut pid = 0u32;
        GetWindowThreadProcessId(fg, &mut pid);
        if pid == GetCurrentProcessId() {
            return false;
        }
        let mut class = [0u8; 32];
        let n = GetClassNameA(fg, class.as_mut_ptr(), class.len() as i32).max(0) as usize;
        if matches!(&class[..n], b"WorkerW" | b"Progman") {
            return false;
        }
        let mut r = Rect { left: 0, top: 0, right: 0, bottom: 0 };
        let mut info = MonitorInfo { size: std::mem::size_of::<MonitorInfo>() as u32, monitor: r, work: r, flags: 0 };
        if GetWindowRect(fg, &mut r) == 0 || GetMonitorInfoA(MonitorFromWindow(fg, MONITOR_DEFAULTTONEAREST), &mut info) == 0 {
            return false;
        }
        let m = info.monitor;
        return r.left <= m.left && r.top <= m.top && r.right >= m.right && r.bottom >= m.bottom;
    }
    #[allow(unreachable_code)]
    false
}

/// The window buttons.
pub fn minimise() {
    #[cfg(windows)]
    unsafe {
        win::ShowWindow(WINDOW.load(Ordering::Relaxed), win::SW_MINIMIZE);
    }
}

pub fn maximised() -> bool {
    #[cfg(windows)]
    unsafe {
        return win::IsZoomed(WINDOW.load(Ordering::Relaxed)) != 0;
    }
    #[allow(unreachable_code)]
    false
}

pub fn toggle_maximise() {
    #[cfg(windows)]
    unsafe {
        let h = WINDOW.load(Ordering::Relaxed);
        win::ShowWindow(h, if win::IsZoomed(h) != 0 { win::SW_RESTORE } else { win::SW_MAXIMIZE });
    }
}

pub fn close() {
    #[cfg(windows)]
    unsafe {
        win::PostMessageA(WINDOW.load(Ordering::Relaxed), win::WM_CLOSE, 0, 0);
    }
}
