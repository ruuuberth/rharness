use std::env;
use std::fs;
use std::io::Read;
use std::process::{Command, Stdio};

struct Config {
    task: String,
    max_steps: usize,
    timeout: u64,
    api_key: Option<String>,
    api_base: String,
    model: String,
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let task = if args.is_empty() {
        print_help();
        return;
    } else {
        args.join(" ")
    };

    let cfg = Config {
        task,
        max_steps: env::var("RHARNESS_MAX_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5),
        timeout: env::var("RHARNESS_TIMEOUT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30),
        api_key: env::var("RHARNESS_API_KEY").ok(),
        api_base: env::var("RHARNESS_API_BASE")
            .unwrap_or_else(|_| "https://api.openai.com/v1".to_string()),
        model: env::var("RHARNESS_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_string()),
    };

    run(&cfg);
}

fn print_help() {
    println!("RHarness (Rust) — bash-only code agent built on Harness² principles");
    println!();
    println!("Usage: rharness \"<task>\"");
    println!();
    println!("Env:");
    println!("  RHARNESS_API_KEY   model credentials (OpenAI-compatible)");
    println!("  RHARNESS_API_BASE  default https://api.openai.com/v1");
    println!("  RHARNESS_MODEL     default gpt-4o-mini");
    println!("  RHARNESS_MAX_STEPS default 5");
    println!("  RHARNESS_TIMEOUT   per-command timeout in seconds, default 30");
}

fn system_prompt() -> String {
    fs::read_to_string("prompt.txt").unwrap_or_else(|_| {
        "You are a coding agent. Your only tool is bash. Reply with exactly one bash command."
            .to_string()
    })
}

fn run(cfg: &Config) {
    println!("RHarness (Rust) | single tool: bash | max steps: {}", cfg.max_steps);
    println!("Task: {}", cfg.task);
    println!("{}", "-".repeat(54));

    let mut history: Vec<String> = Vec::new();

    for step in 1..=cfg.max_steps {
        let cmd = propose(cfg, &history);
        println!("\n[{}] PROPOSE: {}", step, cmd);

        if cmd.trim() == "DONE" {
            println!("Task marked DONE.");
            return;
        }
        if let Some(err) = cmd.strip_prefix("!ERROR") {
            println!("Model error:{}", err);
            return;
        }
        if cmd.is_empty() || cmd.starts_with("#ASK") {
            println!("No executable command. Finishing.");
            return;
        }

        let obs = probe(&cmd, cfg.timeout);
        println!("[{}] PROBE:\n{}", step, truncate(&obs, 800));

        history.push(format!("Command: {}\nObservation:\n{}", cmd, obs));
    }

    println!("\nMax steps ({}) reached.", cfg.max_steps);
}

fn propose(cfg: &Config, history: &[String]) -> String {
    if let Some(key) = &cfg.api_key {
        return call_model(cfg, key, history);
    }
    heuristic(&cfg.task)
}

fn heuristic(task: &str) -> String {
    let t = task.to_lowercase();
    let has = |w: &str| t.contains(w);

    if has("list") || has("files") || has("directorio") || has("ls ") {
        "ls -la".to_string()
    } else if has("grep") || has("buscar") || has("busca") {
        "grep -rn '' . | head -20".to_string()
    } else if has("pwd") || has("dónde") || has("donde") {
        "pwd".to_string()
    } else if has("git status") || has("estado") {
        "git status --short".to_string()
    } else if has("disco") || has("espacio") || has("disk") {
        "df -h".to_string()
    } else if has("proceso") || has("process") {
        "ps aux | head -20".to_string()
    } else {
        format!("#ASK: no model configured, cannot decide for task: {}", task)
    }
}

fn call_model(cfg: &Config, key: &str, history: &[String]) -> String {
    let ctx = history.join("\n\n");
    let user = if ctx.is_empty() {
        format!("Task: {}\n\nReply with exactly one bash command.", cfg.task)
    } else {
        format!(
            "Task: {}\n\nEvidence so far:\n{}\n\nReply with exactly one bash command, or DONE.",
            cfg.task, ctx
        )
    };

    let body = format!(
        "{{\"model\":\"{}\",\"temperature\":0.2,\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}]}}",
        cfg.model,
        json_str(&system_prompt()),
        json_str(&user)
    );

    let url = format!("{}/chat/completions", cfg.api_base.trim_end_matches('/'));
    let out = Command::new("curl")
        .args([
            "-sS",
            "-m",
            "60",
            "-X",
            "POST",
            &url,
            "-H",
            "Content-Type: application/json",
            "-H",
            &format!("Authorization: Bearer {}", key),
            "-d",
            &body,
        ])
        .output();

    match out {
        Ok(o) => {
            let raw = String::from_utf8_lossy(&o.stdout).to_string();
            extract_command(&raw).unwrap_or_else(|| "!ERROR no command in model reply".to_string())
        }
        Err(e) => format!("!ERROR curl failed: {}", e),
    }
}

fn extract_command(raw: &str) -> Option<String> {
    let start = raw.find("\"content\":\"")? + "\"content\":\"".len();
    let rest = &raw[start..];
    let mut escaped = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' if !escaped.ends_with('\\') => break,
            '\\' => {
                if let Some(n) = chars.next() {
                    match n {
                        'n' => escaped.push('\n'),
                        't' => escaped.push('\t'),
                        'r' => escaped.push('\r'),
                        '"' => escaped.push('"'),
                        '\\' => escaped.push('\\'),
                        other => escaped.push(other),
                    }
                }
            }
            other => escaped.push(other),
        }
    }

    for line in escaped.lines() {
        let l = line.trim().trim_start_matches('$').trim();
        if !l.is_empty() && !l.starts_with('#') && !l.starts_with("```") {
            return Some(l.to_string());
        }
    }
    None
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn probe(cmd: &str, timeout: u64) -> String {
    let wrapped = format!("timeout {} bash -c {}", timeout, shell_quote(cmd));
    let mut child = match Command::new("sh")
        .arg("-c")
        .arg(&wrapped)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return format!("ERROR: spawn failed: {}", e),
    };

    let mut out_buf = Vec::new();
    let mut err_buf = Vec::new();
    {
        let mut o = child.stdout.take().unwrap();
        let _ = o.read_to_end(&mut out_buf);
    }
    {
        let mut e = child.stderr.take().unwrap();
        let _ = e.read_to_end(&mut err_buf);
    }
    let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(-1);

    let mut result = String::new();
    let stdout = String::from_utf8_lossy(&out_buf).trim_end().to_string();
    let stderr = String::from_utf8_lossy(&err_buf).trim_end().to_string();
    if !stdout.is_empty() {
        result.push_str(&stdout);
    }
    if !stderr.is_empty() {
        if !result.is_empty() {
            result.push('\n');
        }
        result.push_str("STDERR:\n");
        result.push_str(&stderr);
    }
    if code == 124 {
        result.push_str(&format!("\nERROR: timed out after {}s", timeout));
    } else if code != 0 {
        result.push_str(&format!("\nEXIT CODE: {}", code));
    }
    if result.is_empty() {
        "(no output)".to_string()
    } else {
        result
    }
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max).collect();
    format!("{}\n… (truncated, {} chars total)", head, s.chars().count())
}
