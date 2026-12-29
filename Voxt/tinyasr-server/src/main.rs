use flate2::read::GzDecoder;
use serde::Serialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

struct Config {
    host: String,
    port: u16,
    model_dir: PathBuf,
    model_name: String,
    threads: usize,
    supervised: bool,
}

struct LoadedModel {
    models: tinyasr::Models,
    langs: Vec<String>,
}

struct Engine {
    models: Vec<LoadedModel>,
    lid: Option<tinyasr::lid::Model>,
    all_langs: Vec<String>,
    model_name: String,
}

#[derive(Serialize)]
struct ReadyEvent<'a> {
    event: &'a str,
    host: &'a str,
    port: u16,
    model_name: &'a str,
    server_pid: u32,
}

#[derive(Serialize)]
struct FailedEvent<'a> {
    event: &'a str,
    reason: &'a str,
}

#[derive(Serialize)]
struct GenerationMetadata<'a> {
    generated_token_count: usize,
    language: &'a str,
    finish_reason: &'a str,
}

#[derive(Serialize)]
struct TranscriptDoneEvent<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    text: &'a str,
    generation_metadata: GenerationMetadata<'a>,
}

fn default_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = process::Command::new("sysctl")
            .args(["-n", "hw.perflevel0.physicalcpu"])
            .output()
        {
            if let Ok(s) = String::from_utf8(out.stdout) {
                if let Ok(n) = s.trim().parse::<usize>() {
                    return n.clamp(1, 6);
                }
            }
        }
    }
    thread::available_parallelism()
        .map(|n| n.get().clamp(1, 4))
        .unwrap_or(4)
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_dir: PathBuf::new(),
        model_name: "tinyasr".to_string(),
        threads: default_threads(),
        supervised: false,
    };
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--supervised" => {
                cfg.supervised = true;
                i += 1;
            }
            "--host" => {
                i += 1;
                cfg.host = args.get(i).ok_or("--host needs a value")?.clone();
                i += 1;
            }
            "--port" => {
                i += 1;
                let v = args.get(i).ok_or("--port needs a value")?;
                cfg.port = v.parse::<u16>().map_err(|_| format!("invalid --port: {v}"))?;
                i += 1;
            }
            "--model-directory" => {
                i += 1;
                cfg.model_dir = PathBuf::from(args.get(i).ok_or("--model-directory needs a value")?);
                i += 1;
            }
            "--model-kind" => {
                i += 1;
                let k = args.get(i).ok_or("--model-kind needs a value")?;
                if k != "tinyasr" {
                    return Err(format!("--model-kind must be tinyasr, got {k}"));
                }
                i += 1;
            }
            "--model-name" => {
                i += 1;
                cfg.model_name = args.get(i).ok_or("--model-name needs a value")?.clone();
                i += 1;
            }
            "--threads" => {
                i += 1;
                let v = args.get(i).ok_or("--threads needs a value")?;
                cfg.threads = v.parse::<usize>().map_err(|_| format!("invalid --threads: {v}"))?.max(1);
                i += 1;
            }
            "--startup-timeout-s" | "--cache-limit-mb" => {
                // Accepted for Omni server CLI compatibility.
                i += 2;
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }
    if cfg.model_dir.as_os_str().is_empty() {
        return Err("--model-directory is required".to_string());
    }
    Ok(cfg)
}

fn read_maybe_gz(path: &Path) -> Result<Vec<u8>, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if path.extension().and_then(|e| e.to_str()) == Some("gz") {
        let mut decoder = GzDecoder::new(&raw[..]);
        let mut out = Vec::new();
        decoder
            .read_to_end(&mut out)
            .map_err(|e| format!("gunzip {}: {e}", path.display()))?;
        Ok(out)
    } else {
        Ok(raw)
    }
}

fn collect_model_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let dirs = [root.to_path_buf(), root.join("models")];
    for dir in dirs {
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    files
}

fn find_by_stem(files: &[PathBuf], targets: &[&str]) -> Option<PathBuf> {
    for target in targets {
        for p in files {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name == *target {
                    return Some(p.clone());
                }
            }
        }
    }
    None
}

impl Engine {
    fn load(cfg: &Config) -> Result<Self, String> {
        let files = collect_model_files(&cfg.model_dir);
        let vad_path = find_by_stem(&files, &["silero_vad.onnx", "silero_vad.onnx.gz"])
            .ok_or_else(|| format!("silero_vad.onnx(.gz) not found in {}", cfg.model_dir.display()))?;
        let vad_bytes = read_maybe_gz(&vad_path)?;

        let para_bytes = match find_by_stem(&files, &["tinypar.tpar", "tinypar.tpar.gz"]) {
            Some(p) => Some(read_maybe_gz(&p)?),
            None => None,
        };

        let mut lid = match find_by_stem(&files, &["tinylid.bin", "tinylid.bin.gz"]) {
            Some(p) => {
                let bytes = read_maybe_gz(&p)?;
                let mut m = tinyasr::lid::Model::from_bytes(&bytes)
                    .map_err(|e| format!("load tinylid: {e}"))?;
                m.set_vad(&vad_bytes)
                    .map_err(|e| format!("tinylid set_vad: {e}"))?;
                m.set_threads(cfg.threads);
                Some(m)
            }
            None => None,
        };

        let mut tzf_paths: Vec<PathBuf> = files
            .iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.ends_with(".tzf") || n.ends_with(".tzf.gz"))
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        // Prefer uncompressed .tzf if both .tzf and .tzf.gz exist for the same stem.
        let mut chosen: Vec<PathBuf> = Vec::new();
        for p in tzf_paths.drain(..) {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let stem = name.strip_suffix(".gz").unwrap_or(name);
            if chosen.iter().any(|c| {
                let cn = c.file_name().and_then(|n| n.to_str()).unwrap_or("");
                cn.strip_suffix(".gz").unwrap_or(cn) == stem
            }) {
                continue;
            }
            chosen.push(p);
        }
        if chosen.is_empty() {
            return Err(format!("no .tzf(.gz) model files found in {}", cfg.model_dir.display()));
        }

        let mut loaded = Vec::new();
        let mut all_langs: Vec<String> = Vec::new();
        for p in chosen {
            let asr_bytes = read_maybe_gz(&p)?;
            let mut m = tinyasr::Models::load(tinyasr::Files {
                asr: &asr_bytes,
                vad: &vad_bytes,
            })
            .map_err(|e| format!("load {}: {e}", p.display()))?;
            if let Some(ref para) = para_bytes {
                let _ = m.set_para(Some(para));
            }
            m.set_threads(cfg.threads);
            let langs: Vec<String> = m.langs().into_iter().map(|s| s.to_string()).collect();
            for l in &langs {
                if !all_langs.iter().any(|x| x.eq_ignore_ascii_case(l)) {
                    all_langs.push(l.clone());
                }
            }
            loaded.push(LoadedModel { models: m, langs });
        }

        if let Some(ref mut l) = lid {
            let _ = l.has_vad();
        }

        Ok(Self {
            models: loaded,
            lid,
            all_langs,
            model_name: cfg.model_name.clone(),
        })
    }

    fn resolve_model(&self, hint: &str, pcm: &[f32]) -> Result<(usize, String), String> {
        let trimmed = hint.trim();
        if !trimmed.is_empty() {
            if let Some(found) = self.match_lang(trimmed) {
                return Ok(found);
            }
        }
        if let Some(ref lid) = self.lid {
            let cands: Vec<&str> = self.all_langs.iter().map(|s| s.as_str()).collect();
            if let Some((detected, _p)) = lid.detect(pcm, &cands) {
                if let Some(found) = self.match_lang(&detected) {
                    return Ok(found);
                }
            }
        }
        // Fallback to first loaded model's first language.
        let first = self.models.first().ok_or("no models loaded")?;
        let lang = first.langs.first().ok_or("model has no languages")?.clone();
        Ok((0, lang))
    }

    fn match_lang(&self, code: &str) -> Option<(usize, String)> {
        let norm = code.replace('_', "-").to_ascii_lowercase();
        // Exact match first.
        for (idx, m) in self.models.iter().enumerate() {
            for l in &m.langs {
                if l.replace('_', "-").to_ascii_lowercase() == norm {
                    return Some((idx, l.clone()));
                }
            }
        }
        // Base subtag match (e.g. "zh" -> "zh-Hans", "zh-CN" -> "zh-Hans", "zh-TW" -> "zh-Hant").
        let preferred = match norm.as_str() {
            "zh-tw" | "zh-hk" | "zh-mo" | "zh-hant" => "zh-hant",
            "zh-cn" | "zh-sg" | "zh-hans" | "zh" => "zh-hans",
            _ => norm.split('-').next().unwrap_or(&norm),
        };
        for (idx, m) in self.models.iter().enumerate() {
            for l in &m.langs {
                let ln = l.replace('_', "-").to_ascii_lowercase();
                if ln == preferred || ln.split('-').next() == Some(preferred) {
                    return Some((idx, l.clone()));
                }
            }
        }
        None
    }

    fn transcribe(&self, pcm: &[f32], lang_hint: &str, prompt: &str) -> Result<(String, String), String> {
        let (idx, lang) = self.resolve_model(lang_hint, pcm)?;
        let model = &self.models[idx].models;
        let mut tr = tinyasr::Transcription::new(model, &lang, tinyasr::DEFAULT_BEAM)?;
        let prompt_trimmed = prompt.trim();
        if !prompt_trimmed.is_empty() {
            let phrases: Vec<&str> = prompt_trimmed
                .split(['\n', ',', ';'])
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if phrases.len() > 1 {
                tr.set_context_phrases(&phrases, tinyasr::DEFAULT_CONTEXT_SCORE);
            } else {
                tr.set_context(&[(prompt_trimmed, 1.0)], tinyasr::DEFAULT_CONTEXT_SCORE);
            }
        }
        tr.push(pcm);
        tr.finish();
        let mut out = String::new();
        for words in tr {
            for w in words {
                if !out.is_empty() && !w.join && !out.ends_with('\n') && !w.text.starts_with('\n') {
                    out.push(' ');
                }
                out.push_str(&w.text);
            }
        }
        Ok((out.trim().to_string(), lang))
    }
}

fn decode_wav_mono_16k(wav: &[u8]) -> Result<Vec<f32>, String> {
    if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err("invalid WAV header".to_string());
    }
    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(size).min(wav.len());
        if id == b"fmt " && body_end >= body_start + 16 {
            audio_format = u16::from_le_bytes(wav[body_start..body_start + 2].try_into().unwrap());
            channels = u16::from_le_bytes(wav[body_start + 2..body_start + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(wav[body_start + 4..body_start + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(wav[body_start + 14..body_start + 16].try_into().unwrap());
        } else if id == b"data" {
            data_slice = Some(&wav[body_start..body_end]);
            break;
        }
        pos = body_end + (size & 1);
    }

    let data = data_slice.ok_or("WAV missing data chunk")?;
    if channels == 0 || sample_rate == 0 {
        return Err("WAV missing fmt chunk".to_string());
    }

    let ch = channels as usize;
    let mut mono = Vec::new();
    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = ch * 2;
            mono.reserve(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
                    acc += s as f32 / 32768.0;
                }
                mono.push(acc / ch as f32);
            }
        }
        (3, 32) => {
            let frame_bytes = ch * 4;
            mono.reserve(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes(frame[c * 4..c * 4 + 4].try_into().unwrap());
                    acc += s;
                }
                mono.push(acc / ch as f32);
            }
        }
        _ => return Err(format!("unsupported WAV format={audio_format} bits={bits_per_sample}")),
    }

    if sample_rate == tinyasr::SAMPLE_RATE {
        Ok(mono)
    } else {
        Ok(tinyasr::lid::resample(&mono, sample_rate, tinyasr::SAMPLE_RATE))
    }
}

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> io::Result<Option<HttpRequest>> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos;
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None);
            }
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated headers"));
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > 64 * 1024 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "headers too large"));
        }
    };

    let header_text = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_text.split("\r\n");
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < content_len {
        let to_read = (content_len - body.len()).min(tmp.len());
        let n = stream.read(&mut tmp[..to_read])?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated body"));
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_len);

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_boundary(content_type: &str) -> Option<String> {
    for part in content_type.split(';') {
        let p = part.trim();
        if let Some(rest) = p.strip_prefix("boundary=") {
            return Some(rest.trim_matches('"').to_string());
        }
    }
    None
}

fn parse_multipart(body: &[u8], boundary: &str) -> HashMap<String, Vec<u8>> {
    let mut fields = HashMap::new();
    let delim = format!("--{boundary}").into_bytes();
    let mut pos = 0usize;
    while let Some(rel) = find_subslice(&body[pos..], &delim) {
        pos += rel + delim.len();
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        }
        let Some(hdr_rel) = find_subslice(&body[pos..], b"\r\n\r\n") else {
            break;
        };
        let hdr = String::from_utf8_lossy(&body[pos..pos + hdr_rel]);
        let data_start = pos + hdr_rel + 4;
        let next_delim = find_subslice(&body[data_start..], &delim).unwrap_or(body.len() - data_start);
        let mut data_end = data_start + next_delim;
        if data_end >= data_start + 2 && &body[data_end - 2..data_end] == b"\r\n" {
            data_end -= 2;
        }
        if let Some(name) = extract_form_name(&hdr) {
            fields.insert(name, body[data_start..data_end].to_vec());
        }
        pos = data_start + next_delim;
    }
    fields
}

fn extract_form_name(headers: &str) -> Option<String> {
    for line in headers.split("\r\n") {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("content-disposition:") {
            for part in line.split(';') {
                let p = part.trim();
                if let Some(rest) = p.strip_prefix("name=") {
                    return Some(rest.trim_matches('"').to_string());
                }
            }
        }
    }
    None
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &str) -> io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn handle_client(mut stream: TcpStream, engine: Arc<Mutex<Engine>>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let req = match read_http_request(&mut stream) {
        Ok(Some(r)) => r,
        _ => return,
    };

    let path = req.path.split('?').next().unwrap_or(&req.path);
    match (req.method.as_str(), path) {
        ("GET", "/health") => {
            let _ = write_json_response(&mut stream, "200 OK", r#"{"status":"ok"}"#);
        }
        ("GET", "/v1/models") => {
            let name = engine.lock().map(|e| e.model_name.clone()).unwrap_or_else(|_| "tinyasr".to_string());
            let body = serde_json::json!({ "data": [{ "id": name }] }).to_string();
            let _ = write_json_response(&mut stream, "200 OK", &body);
        }
        ("POST", "/v1/audio/transcriptions") => {
            let ctype = req.headers.get("content-type").cloned().unwrap_or_default();
            let Some(boundary) = extract_boundary(&ctype) else {
                let _ = write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    r#"{"error":{"code":"invalid_request","message":"missing multipart boundary"}}"#,
                );
                return;
            };
            let fields = parse_multipart(&req.body, &boundary);
            let Some(file_bytes) = fields.get("file") else {
                let _ = write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    r#"{"error":{"code":"invalid_request","message":"missing file field"}}"#,
                );
                return;
            };
            let lang_hint = fields
                .get("language")
                .map(|b| String::from_utf8_lossy(b).to_string())
                .unwrap_or_default();
            let prompt = fields
                .get("prompt")
                .map(|b| String::from_utf8_lossy(b).to_string())
                .unwrap_or_default();
            let want_stream = fields
                .get("stream")
                .map(|b| String::from_utf8_lossy(b).trim().eq_ignore_ascii_case("true"))
                .unwrap_or(false);

            let pcm = match decode_wav_mono_16k(file_bytes) {
                Ok(p) => p,
                Err(e) => {
                    let err = serde_json::json!({"error":{"code":"invalid_audio","message":e}}).to_string();
                    let _ = write_json_response(&mut stream, "400 Bad Request", &err);
                    return;
                }
            };

            let result = {
                let guard = match engine.lock() {
                    Ok(g) => g,
                    Err(_) => {
                        let _ = write_json_response(
                            &mut stream,
                            "500 Internal Server Error",
                            r#"{"error":{"code":"server_error","message":"engine lock poisoned"}}"#,
                        );
                        return;
                    }
                };
                guard.transcribe(&pcm, &lang_hint, &prompt)
            };

            match result {
                Ok((text, lang)) => {
                    if want_stream {
                        let ev = TranscriptDoneEvent {
                            kind: "transcript.text.done",
                            text: &text,
                            generation_metadata: GenerationMetadata {
                                generated_token_count: text.chars().count(),
                                language: &lang,
                                finish_reason: "stop",
                            },
                        };
                        let payload = serde_json::to_string(&ev).unwrap_or_default();
                        let sse = format!("data: {payload}\n\ndata: [DONE]\n\n");
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                            sse.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    } else {
                        let body = serde_json::json!({ "text": text, "language": lang }).to_string();
                        let _ = write_json_response(&mut stream, "200 OK", &body);
                    }
                }
                Err(e) => {
                    let err = serde_json::json!({"error":{"code":"transcribe_failed","message":e}}).to_string();
                    let _ = write_json_response(&mut stream, "500 Internal Server Error", &err);
                }
            }
        }
        _ => {
            let _ = write_json_response(
                &mut stream,
                "404 Not Found",
                r#"{"error":{"code":"not_found","message":"not found"}}"#,
            );
        }
    }
}

fn emit_failed(reason: &str) {
    let ev = FailedEvent {
        event: "failed",
        reason,
    };
    if let Ok(line) = serde_json::to_string(&ev) {
        println!("{line}");
        let _ = io::stdout().flush();
    }
    eprintln!("tinyasr_server: {reason}");
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            process::exit(2);
        }
    };

    let engine = match Engine::load(&cfg) {
        Ok(e) => Arc::new(Mutex::new(e)),
        Err(e) => {
            emit_failed(&e);
            process::exit(1);
        }
    };

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            emit_failed(&format!("bind {bind_addr}: {e}"));
            process::exit(1);
        }
    };
    let actual_port = listener.local_addr().map(|a| a.port()).unwrap_or(cfg.port);
    let _ = listener.set_nonblocking(true);

    let shutdown = Arc::new(AtomicBool::new(false));
    if cfg.supervised {
        let stop = Arc::clone(&shutdown);
        thread::spawn(move || {
            let stdin = io::stdin();
            let reader = BufReader::new(stdin.lock());
            for line in reader.lines() {
                match line {
                    Ok(l) => {
                        if l.contains("shutdown") {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            stop.store(true, Ordering::SeqCst);
        });
    }

    let ready = ReadyEvent {
        event: "ready",
        host: &cfg.host,
        port: actual_port,
        model_name: &cfg.model_name,
        server_pid: process::id(),
    };
    if let Ok(line) = serde_json::to_string(&ready) {
        println!("{line}");
        let _ = io::stdout().flush();
    }

    while !shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let eng = Arc::clone(&engine);
                thread::spawn(move || handle_client(stream, eng));
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}
