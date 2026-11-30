use std::env;
use std::path::{Path, PathBuf};
use std::process::{self, Command};

use aerohand_launcher::{
    api_request, is_safe_passive_rel_dir, json_escape, read_api_token, scan_passive_dir,
    DEFAULT_API_PORT,
};

const BUILD_REPO_ROOT: &str = env!("AEROHAND_BUILD_REPO_ROOT");
#[cfg(feature = "embed-python")]
const BUILD_VENV_PYTHON: &str = env!("AEROHAND_BUILD_VENV_PYTHON");
#[cfg(feature = "embed-python")]
const BUILD_PYTHON_HOME: &str = env!("AEROHAND_BUILD_PYTHON_HOME");
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(feature = "embed-python")]
extern "C" {
    fn aerohand_run_python_app(
        repo_root: *const std::os::raw::c_char,
        venv_python: *const std::os::raw::c_char,
        py_home: *const std::os::raw::c_char,
        module_name: *const std::os::raw::c_char,
    ) -> std::os::raw::c_int;
}

fn show_macos_alert(title: &str, message: &str) {
    let script = format!(
        "display alert \"{}\" message \"{}\" as critical",
        title.replace('"', "'"),
        message.replace('"', "'")
    );
    let _ = Command::new("/usr/bin/osascript")
        .args(["-e", &script])
        .status();
}

fn resolve_port(args: &[String]) -> u16 {
    for i in 0..args.len() {
        if args[i] == "--port" {
            if let Some(p) = args.get(i + 1).and_then(|s| s.parse::<u16>().ok()) {
                return p;
            }
        }
    }
    env::var("AEROHAND_API_PORT")
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(DEFAULT_API_PORT)
}

fn print_help() {
    println!(
        "AeroHand Native Launcher & Fast CLI Helper v{VERSION}\n\
         \n\
         Usage:\n\
           AeroHand                          Launch macOS AeroHand.app GUI (embedded Python)\n\
           AeroHand --fast-status            Query GET /api/status (~2 ms, zero Python)\n\
           AeroHand --fast-passive-status    Query GET /api/passive/status\n\
           AeroHand --fast-passive-start [DIR]  Start passive dry-run recording (default: data/passive_dev)\n\
           AeroHand --fast-passive-stop      Stop passive recording & flush final chunk\n\
           AeroHand --fast-passive-mark      Mark deliberate gesture (+/-1.5s excluded)\n\
           AeroHand --fast-tracking on|off   Pause or resume live tracking\n\
           AeroHand --fast-recenter          Recenter cursor immediately\n\
           AeroHand --fast-passive-scan [DIR]   Scan saved passive chunks directly on disk (offline)\n\
           AeroHand --version                Print launcher version\n\
         \n\
         Options:\n\
           --port <PORT>                     Override local API port (default: {DEFAULT_API_PORT})"
    );
}

fn run_fast_cli(args: &[String]) -> Option<i32> {
    let cmd = args.first()?.as_str();
    match cmd {
        "--version" | "-V" => {
            println!("aerohand-launcher {}", VERSION);
            return Some(0);
        }
        "--help" | "-h" => {
            print_help();
            return Some(0);
        }
        "--fast-passive-scan" => {
            let repo = env::var("AEROHAND_REPO_ROOT").unwrap_or_else(|_| BUILD_REPO_ROOT.to_string());
            let dir_arg = args
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .map(String::as_str)
                .unwrap_or("data/passive_dev");
            let p = Path::new(dir_arg);
            let target = if p.is_absolute() {
                p.to_path_buf()
            } else {
                PathBuf::from(&repo).join(p)
            };
            let sum = scan_passive_dir(&target);
            println!(
                "{{\"dir\":\"{}\",\"chunks\":{},\"hand_present_idle_hours\":{:.6},\"total_mb\":{:.2}}}",
                json_escape(&sum.dir),
                sum.chunks,
                sum.hand_present_idle_hours,
                sum.total_mb
            );
            return Some(0);
        }
        _ if cmd.starts_with("--fast-") => {}
        _ => return None,
    }

    let port = resolve_port(args);
    let token = match read_api_token(None) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("[aerohand-launcher] {}", e);
            return Some(2);
        }
    };

    let res = match cmd {
        "--fast-status" => api_request(port, "GET", "/api/status", &token, None),
        "--fast-passive-status" => api_request(port, "GET", "/api/passive/status", &token, None),
        "--fast-passive-start" => {
            let dir = args
                .get(1)
                .filter(|s| !s.starts_with("--"))
                .map(String::as_str)
                .unwrap_or("data/passive_dev");
            if !is_safe_passive_rel_dir(dir) {
                eprintln!("[aerohand-launcher] Refused unsafe out_dir '{}': must be relative under data/", dir);
                return Some(2);
            }
            let body = format!("{{\"out_dir\":\"{}\"}}", json_escape(dir));
            api_request(port, "POST", "/api/passive/start", &token, Some(&body))
        }
        "--fast-passive-stop" => api_request(port, "POST", "/api/passive/stop", &token, Some("{}")),
        "--fast-passive-mark" => api_request(port, "POST", "/api/passive/mark", &token, Some("{}")),
        "--fast-recenter" => api_request(port, "POST", "/api/recenter", &token, Some("{}")),
        "--fast-tracking" => {
            let state = args.get(1).map(String::as_str).unwrap_or("");
            let enabled = match state {
                "on" | "true" | "1" | "resume" => true,
                "off" | "false" | "0" | "pause" => false,
                _ => {
                    eprintln!("[aerohand-launcher] Expected 'on' or 'off' after --fast-tracking");
                    return Some(2);
                }
            };
            let body = format!("{{\"enabled\":{}}}", enabled);
            api_request(port, "POST", "/api/tracking", &token, Some(&body))
        }
        _ => {
            eprintln!("[aerohand-launcher] Unknown flag '{}'. Run with --help.", cmd);
            return Some(2);
        }
    };

    match res {
        Ok(r) => {
            println!("{}", r.body);
            Some(if r.status < 400 { 0 } else { 1 })
        }
        Err(e) => {
            eprintln!("[aerohand-launcher] {}", e);
            Some(1)
        }
    }
}

#[cfg(feature = "embed-python")]
fn launch_embedded_app() -> i32 {
    use std::ffi::CString;

    let repo_root = env::var("AEROHAND_REPO_ROOT").unwrap_or_else(|_| BUILD_REPO_ROOT.to_string());
    let venv_python =
        env::var("AEROHAND_VENV_PYTHON").unwrap_or_else(|_| BUILD_VENV_PYTHON.to_string());
    let py_home = env::var("AEROHAND_PYTHON_HOME").unwrap_or_else(|_| BUILD_PYTHON_HOME.to_string());

    if !Path::new(&repo_root).is_dir() {
        show_macos_alert(
            "AeroHand Repository Missing",
            &format!("Could not locate AeroHand workspace at {}.", repo_root),
        );
        return 2;
    }
    if !Path::new(&venv_python).is_file() {
        show_macos_alert(
            "AeroHand Virtualenv Missing",
            &format!(
                "Could not find Python virtualenv at {}. Run `uv sync` in the AeroHand folder.",
                venv_python
            ),
        );
        return 2;
    }

    let c_repo = CString::new(repo_root).expect("valid repo path");
    let c_venv = CString::new(venv_python).expect("valid venv path");
    let c_home = CString::new(py_home).expect("valid python home");
    let c_mod = CString::new("aerohand.ui.app").expect("valid module name");

    unsafe {
        aerohand_run_python_app(
            c_repo.as_ptr(),
            c_venv.as_ptr(),
            c_home.as_ptr(),
            c_mod.as_ptr(),
        )
    }
}

#[cfg(not(feature = "embed-python"))]
fn launch_embedded_app() -> i32 {
    eprintln!(
        "[aerohand-launcher] Built without `--features embed-python`. \
         Use `--fast-*` CLI flags or build via `scripts/build_macos_app.py`."
    );
    show_macos_alert(
        "AeroHand CLI Helper",
        "This binary was built without embedded Python GUI support. Run scripts/build_macos_app.py to build AeroHand.app.",
    );
    1
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Some(code) = run_fast_cli(&args) {
        process::exit(code);
    }
    let code = launch_embedded_app();
    process::exit(code);
}
