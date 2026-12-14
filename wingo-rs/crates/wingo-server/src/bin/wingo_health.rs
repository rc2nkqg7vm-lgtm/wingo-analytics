use clap::Parser;
use serde_json::json;
use std::time::Duration;

#[derive(Parser, Debug)]
#[command(name = "wingo-health", about = "WinGo Live Health CLI Probe")]
struct Args {
    #[arg(long, default_value = "http://127.0.0.1:8000/health")]
    url: String,
    #[arg(long)]
    json: bool,
}

#[tokio::main]
async fn main() {
    let args = Args::parse();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .no_proxy()
        .build()
        .unwrap();

    match client.get(&args.url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let body = resp.text().await.unwrap_or_default();
            if args.json {
                println!("{body}");
            } else {
                println!("OK: {body}");
            }
        }
        Ok(resp) => {
            let code = resp.status().as_u16();
            if args.json {
                println!("{}", json!({"ok": false, "status_code": code}));
            } else {
                eprintln!("UNHEALTHY HTTP {code}");
            }
            std::process::exit(1);
        }
        Err(err) => {
            if args.json {
                println!("{}", json!({"ok": false, "error": err.to_string()}));
            } else {
                eprintln!("ERROR: {err}");
            }
            std::process::exit(2);
        }
    }
}
