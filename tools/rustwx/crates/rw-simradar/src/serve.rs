//! `--serve ROOT --listen HOST:PORT`: the Level II volumes of one output folder
//! over HTTP, laid out as a GRLevelX polling directory.
//!
//! What a client may ask for is built from the manifest, never from the path it
//! sends: the site lists, each site's `dir.list` and the volumes the manifest
//! names. Every other address is 404, so no file outside the radar folder, and
//! none inside it that is not a finished Level II volume, can be read. The
//! manifest is read at every request, so a run still going is followed.
//!
//! It ends when its standard input closes: the gpuwm door that started it holds
//! the other end, so a door that is killed leaves no server behind.

use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

pub const USAGE: &str = "rw_simradar --serve OUTDIR --listen HOST:PORT";
/// Connections answered at once; more are told to come back.
const CONNECTIONS: usize = 64;

/// One finished volume: the name a client sees and the file it is.
struct Entry {
    name: String,
    path: PathBuf,
    size: u64,
}

/// Every site's volumes, oldest first, from the manifest in `root`.
fn catalogue(root: &Path) -> BTreeMap<String, Vec<Entry>> {
    let mut sites: BTreeMap<String, Vec<Entry>> = BTreeMap::new();
    let Ok(bytes) = std::fs::read(root.join("radar").join("manifest.json")) else {
        return sites;
    };
    let Ok(manifest) = serde_json::from_slice::<Value>(&bytes) else {
        return sites;
    };
    let radar = root.join("radar").canonicalize().ok();
    for volume in manifest["volumes"].as_array().into_iter().flatten() {
        let (Some(site), Some(time)) = (
            volume["site"]["id"].as_str(),
            volume["valid_time"].as_str().and_then(|t| chrono::DateTime::parse_from_rfc3339(t).ok()),
        ) else {
            continue;
        };
        if site.is_empty() || !site.bytes().all(|b| b.is_ascii_alphanumeric()) {
            continue;
        }
        for file in volume["files"].as_array().into_iter().flatten() {
            let Some(relative) = file["path"].as_str().map(Path::new) else { continue };
            if relative.extension().is_none_or(|e| e != "ar2v")
                || !relative.components().all(|c| matches!(c, Component::Normal(_)))
            {
                continue;
            }
            // A link that leads out of the radar folder is not followed.
            let Ok(path) = root.join(relative).canonicalize() else { continue };
            if radar.as_ref().is_none_or(|radar| !path.starts_with(radar)) {
                continue;
            }
            let Ok(size) = std::fs::metadata(&path).map(|m| m.len()) else { continue };
            let entry = Entry {
                name: format!("{site}{}_V06.ar2v", time.format("%Y%m%d_%H%M%S")),
                path,
                size,
            };
            let held = sites.entry(site.to_owned()).or_default();
            // Nested domains can hold the same radar at the same time; the
            // manifest's last one is the innermost.
            held.retain(|e| e.name != entry.name);
            held.push(entry);
        }
    }
    for entries in sites.values_mut() {
        entries.sort_by(|a, b| a.name.cmp(&b.name));
    }
    sites
}

enum Answer {
    Text(String),
    File(PathBuf, u64),
    Missing,
}

fn answer(root: &Path, target: &str) -> Answer {
    let path = target.split(['?', '#']).next().unwrap_or("");
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
    let sites = catalogue(root);
    match parts[..] {
        [] => Answer::Text(
            std::iter::once("Simulated radar, Level II. Polling address for GR2Analyst: this one.\n".to_owned())
                .chain(sites.iter().map(|(site, e)| format!("{site} {} volume(s)\n", e.len())))
                .collect(),
        ),
        ["config.cfg"] => Answer::Text(
            std::iter::once("ListFile: dir.list\n".to_owned())
                .chain(sites.keys().map(|s| format!("Site: {s}\n")))
                .collect(),
        ),
        ["grlevel2.cfg"] => Answer::Text(sites.keys().map(|s| format!("Site: {s}\n")).collect()),
        [site, name] => {
            let Some(entries) = sites.get(&site.to_ascii_uppercase()) else {
                return Answer::Missing;
            };
            if name == "dir.list" {
                return Answer::Text(entries.iter().map(|e| format!("{} {}\n", e.size, e.name)).collect());
            }
            match entries.iter().find(|e| e.name == name) {
                Some(entry) => Answer::File(entry.path.clone(), entry.size),
                None => Answer::Missing,
            }
        }
        _ => Answer::Missing,
    }
}

/// `bytes=a-b`, `bytes=a-` or `bytes=-n` as a start and length within `size`.
/// `Err` is a range no byte of the file satisfies; `None` is not a single range.
fn byte_range(header: &str, size: u64) -> Option<Result<(u64, u64), ()>> {
    let (from, to) = header.trim().strip_prefix("bytes=")?.split_once('-')?;
    let (start, end) = if from.is_empty() {
        let last: u64 = to.parse().ok()?;
        if last == 0 {
            return Some(Err(()));
        }
        (size.saturating_sub(last), size)
    } else {
        let end = if to.is_empty() { size } else { to.parse::<u64>().ok()?.saturating_add(1).min(size) };
        (from.parse().ok()?, end)
    };
    Some(if start < end { Ok((start, end - start)) } else { Err(()) })
}

fn respond(mut stream: TcpStream, root: &Path) -> std::io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(20)))?;
    stream.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut reader = BufReader::new(stream.try_clone()?.take(16 * 1024));
    let mut first = String::new();
    reader.read_line(&mut first)?;
    let mut range = None;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("range") {
                range = Some(value.trim().to_owned());
            }
        }
    }
    let mut words = first.split_whitespace();
    let (method, target) = (words.next().unwrap_or(""), words.next().unwrap_or(""));
    let mut head = |status: &str, kind: &str, length: u64, extra: &str| {
        write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {length}\r\nCache-Control: no-cache\r\nAccept-Ranges: bytes\r\n{extra}Connection: close\r\n\r\n"
        )
    };
    if method != "GET" && method != "HEAD" {
        return head("405 Method Not Allowed", "text/plain", 0, "Allow: GET, HEAD\r\n");
    }
    match answer(root, target) {
        Answer::Missing => head("404 Not Found", "text/plain", 0, ""),
        Answer::Text(body) => {
            head("200 OK", "text/plain; charset=utf-8", body.len() as u64, "")?;
            if method == "GET" { stream.write_all(body.as_bytes()) } else { Ok(()) }
        }
        Answer::File(path, size) => {
            let (status, start, length, extra) = match range.as_deref().and_then(|r| byte_range(r, size)) {
                None => ("200 OK", 0, size, String::new()),
                Some(Ok((start, length))) => (
                    "206 Partial Content", start, length,
                    format!("Content-Range: bytes {start}-{}/{size}\r\n", start + length - 1),
                ),
                Some(Err(())) => {
                    return head("416 Range Not Satisfiable", "text/plain", 0,
                                &format!("Content-Range: bytes */{size}\r\n"));
                }
            };
            let mut file = std::fs::File::open(path)?;
            file.seek(SeekFrom::Start(start))?;
            head(status, "application/octet-stream", length, &extra)?;
            if method == "GET" {
                std::io::copy(&mut file.take(length), &mut stream)?;
            }
            Ok(())
        }
    }
}

pub fn run(root: &Path, address: &str) -> Result<(), String> {
    let root = root.canonicalize().map_err(|e| format!("{}: {e}", root.display()))?;
    let listener = TcpListener::bind(address).map_err(|e| format!("cannot listen on {address}: {e}"))?;
    let bound = listener.local_addr().map_err(|e| e.to_string())?;
    println!("{}", serde_json::json!({"event":"serving","address":bound.to_string()}));
    let _ = std::io::stdout().flush();
    std::thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
        std::process::exit(0);
    });
    let open = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for stream in listener.incoming().flatten() {
            if open.fetch_add(1, Ordering::SeqCst) >= CONNECTIONS {
                open.fetch_sub(1, Ordering::SeqCst);
                let mut stream = stream;
                let _ = stream.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nRetry-After: 5\r\nConnection: close\r\n\r\n");
                continue;
            }
            let (root, open) = (&root, &open);
            scope.spawn(move || {
                // A client that went away is its own business.
                let _ = respond(stream, root);
                open.fetch_sub(1, Ordering::SeqCst);
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder() -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir()
            .join(format!("simradar-serve-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let radar = root.join("radar/d01/KDMX/g");
        std::fs::create_dir_all(&radar).unwrap();
        std::fs::write(radar.join("a.ar2v"), b"0123456789").unwrap();
        std::fs::write(root.join("secret.ar2v"), b"private").unwrap();
        let volume = |path: &str, time: &str| {
            serde_json::json!({"site":{"id":"KDMX"},"valid_time":time,"files":[{"path":path,"format":"level2"}]})
        };
        std::fs::write(
            root.join("radar/manifest.json"),
            serde_json::json!({"volumes":[
                volume("radar/d01/KDMX/g/a.ar2v", "2024-05-21T20:30:00+00:00"),
                volume("secret.ar2v", "2024-05-21T20:45:00+00:00"),
                volume("radar/../secret.ar2v", "2024-05-21T21:00:00+00:00"),
            ]})
            .to_string(),
        )
        .unwrap();
        root
    }

    #[test]
    fn a_client_sees_the_polling_directory_and_nothing_else() {
        let root = folder();
        let text = |target: &str| match answer(&root, target) {
            Answer::Text(body) => body,
            Answer::File(path, size) => format!("file {} {size}", path.file_name().unwrap().to_string_lossy()),
            Answer::Missing => "missing".into(),
        };
        assert_eq!(text("/grlevel2.cfg"), "Site: KDMX\n");
        assert_eq!(text("/config.cfg"), "ListFile: dir.list\nSite: KDMX\n");
        // The two manifest rows that lead out of the radar folder are not listed.
        assert_eq!(text("/KDMX/dir.list"), "10 KDMX20240521_203000_V06.ar2v\n");
        assert_eq!(text("/KDMX/KDMX20240521_203000_V06.ar2v"), "file a.ar2v 10");
        for target in ["/secret.ar2v", "/../secret.ar2v", "/KDMX/../../secret.ar2v", "/radar/manifest.json",
                       "/KDMX/a.ar2v", "/%2e%2e/secret.ar2v", "/KTLX/dir.list", "//etc/passwd"] {
            assert_eq!(text(target), "missing", "{target}");
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn byte_ranges_follow_http() {
        assert_eq!(byte_range("bytes=2-4", 10), Some(Ok((2, 3))));
        assert_eq!(byte_range("bytes=2-", 10), Some(Ok((2, 8))));
        assert_eq!(byte_range("bytes=-3", 10), Some(Ok((7, 3))));
        assert_eq!(byte_range("bytes=2-99", 10), Some(Ok((2, 8))));
        assert_eq!(byte_range("bytes=10-", 10), Some(Err(())));
        assert_eq!(byte_range("bytes=1-2,4-5", 10), None);
        assert_eq!(byte_range("lines=1-2", 10), None);
    }

    #[test]
    fn a_whole_exchange_over_the_loopback() {
        let root = folder();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let served = root.clone();
        let server = std::thread::spawn(move || {
            for _ in 0..3 {
                respond(listener.accept().unwrap().0, &served).unwrap();
            }
        });
        let ask = |request: &str| {
            let mut stream = TcpStream::connect(address).unwrap();
            stream.write_all(request.as_bytes()).unwrap();
            let mut reply = String::new();
            stream.read_to_string(&mut reply).unwrap();
            reply
        };
        let part = ask("GET /KDMX/KDMX20240521_203000_V06.ar2v HTTP/1.1\r\nRange: bytes=3-5\r\n\r\n");
        assert!(part.starts_with("HTTP/1.1 206") && part.contains("Content-Range: bytes 3-5/10") && part.ends_with("\r\n\r\n345"));
        assert!(ask("GET /../secret.ar2v HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 404"));
        assert!(ask("POST / HTTP/1.1\r\n\r\n").starts_with("HTTP/1.1 405"));
        server.join().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
}
