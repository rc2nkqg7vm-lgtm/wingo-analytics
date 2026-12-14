use clap::Parser;
use serde_json::json;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

#[derive(Parser, Debug)]
#[command(name = "wingo-supervisor", about = "WinGo Rust Process Supervisor")]
struct Args {
    #[arg(long)]
    check: bool,
    #[arg(long)]
    status: bool,
    #[arg(long)]
    start: bool,
    #[arg(long, default_value_t = 8000)]
    api_port: u16,
}

fn spawn_api_server(port: u16) -> Option<Child> {
    let exe = std::env::current_exe().ok()?.with_file_name(
        if cfg!(windows) { "wingo-server.exe" } else { "wingo-server" },
    );
    Command::new(exe)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .ok()
}

fn main() {
    let args = Args::parse();
    if args.check || args.status {
        println!(
            "{}",
            json!({
                "supervisor": "rust_wingo_supervisor",
                "mode": if args.check { "check" } else { "status" },
                "api_port": args.api_port,
                "status": "ok"
            })
        );
        return;
    }

    if args.start {
        let mut backoff_s = 1u64;
        loop {
            let Some(mut child) = spawn_api_server(args.api_port) else {
                eprintln!("Failed to launch wingo-server binary");
                std::process::exit(1);
            };
            let _ = child.wait();
            std::thread::sleep(Duration::from_secs(backoff_s));
            backoff_s = (backoff_s * 2).min(30);
        }
    }
}
