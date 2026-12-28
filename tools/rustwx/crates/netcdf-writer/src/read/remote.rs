//! Bytes of a file a plain HTTP server gives by range (`http://host/file.nc#mode=bytes`). One kept-alive connection
//! per reading thread; an answer that is not exactly the range asked for is an error, never data.

use super::{ReadError, Result};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Mutex;
use std::time::Duration;

/// How long one answer may take: a relay in front of a slow archive asks it several times first.
const WAIT: Duration = Duration::from_secs(600);

pub struct Remote {
    address: String,
    path: String,
    idle: Mutex<Vec<TcpStream>>,
}

struct Answer {
    status: u16,
    length: Option<u64>,
    range: String,
}

impl Remote {
    /// The file behind `url` and its length.
    pub fn open(url: &str) -> Result<(Remote, u64)> {
        let refuse = |why: &str| Err(ReadError::Io(format!("cannot open {url}: {why}")));
        let Some((rest, "mode=bytes")) = url.strip_prefix("http://").and_then(|rest| rest.split_once('#')) else {
            return refuse("an address is read by byte ranges over plain http, written http://host/file.nc#mode=bytes");
        };
        let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
        if host.is_empty() || rest.contains(|c: char| c.is_control() || c == ' ') {
            return refuse("it is not a host and a path");
        }
        let address = if host.contains(':') { host.to_string() } else { format!("{host}:80") };
        let remote = Remote { address, path: format!("/{path}"), idle: Mutex::new(Vec::new()) };
        let said = remote.ask("HEAD", None, &mut []).map_err(|e| ReadError::Io(format!("cannot open {url}: {e}")))?;
        match (said.status, said.length) {
            (200, Some(length)) => Ok((remote, length)),
            (404, _) => Err(ReadError::Missing(format!("no such file: {url}"))),
            (200, None) => refuse("the server does not say how long the file is"),
            (status, _) => refuse(&format!("the server answered {status}")),
        }
    }

    /// Fill `buf` from `offset`.
    pub fn read_into(&self, offset: u64, buf: &mut [u8]) -> std::result::Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        let last = offset + buf.len() as u64 - 1;
        let said = self.ask("GET", Some((offset, last)), buf)?;
        if said.status != 206 || !said.range.starts_with(&format!("bytes {offset}-{last}/")) {
            return Err(format!("the server answered {} {:?} to bytes {offset}-{last}", said.status, said.range));
        }
        Ok(())
    }

    fn ask(&self, method: &str, range: Option<(u64, u64)>, buf: &mut [u8]) -> std::result::Result<Answer, String> {
        let kept = self.idle.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(stream) = kept {
            // The server may have closed a kept connection: then once more on a new one.
            if let Ok(answer) = self.exchange(stream, method, range, buf) {
                return Ok(answer);
            }
        }
        self.exchange(self.connect()?, method, range, buf)
    }

    fn connect(&self) -> std::result::Result<TcpStream, String> {
        let mut last = format!("{} has no address", self.address);
        for address in self.address.to_socket_addrs().map_err(|e| format!("{}: {e}", self.address))? {
            match TcpStream::connect_timeout(&address, Duration::from_secs(30)) {
                Ok(stream) => {
                    let ready = stream.set_nodelay(true).and(stream.set_read_timeout(Some(WAIT)));
                    ready.and(stream.set_write_timeout(Some(WAIT))).map_err(|e| e.to_string())?;
                    return Ok(stream);
                }
                Err(e) => last = format!("{address}: {e}"),
            }
        }
        Err(last)
    }

    fn exchange(&self, mut stream: TcpStream, method: &str, range: Option<(u64, u64)>, buf: &mut [u8])
        -> std::result::Result<Answer, String> {
        let mut request = format!("{method} {} HTTP/1.1\r\nHost: {}\r\n", self.path, self.address);
        if let Some((first, last)) = range {
            request += &format!("Range: bytes={first}-{last}\r\n");
        }
        request += "Accept-Encoding: identity\r\n\r\n";
        stream.write_all(request.as_bytes()).map_err(|e| e.to_string())?;
        let mut head = Vec::new();
        let mut piece = [0u8; 4096];
        let split = loop {
            let n = stream.read(&mut piece).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err("the server closed the connection without an answer".into());
            }
            head.extend_from_slice(&piece[..n]);
            if let Some(at) = head.windows(4).position(|w| w == b"\r\n\r\n") {
                break at;
            }
            if head.len() > 1 << 16 {
                return Err("the server's answer has no end of its header".into());
            }
        };
        let rest = head.split_off(split + 4);
        let text = String::from_utf8_lossy(&head).into_owned();
        let mut lines = text.split("\r\n");
        let status = lines.next().and_then(|line| line.split(' ').nth(1)).and_then(|code| code.parse().ok())
            .ok_or("the server's answer is not HTTP")?;
        let mut answer = Answer { status, length: None, range: String::new() };
        let mut keep = true;
        for (name, value) in lines.filter_map(|line| line.split_once(':')) {
            let value = value.trim();
            match name.to_ascii_lowercase().as_str() {
                "content-length" => answer.length = value.parse().ok(),
                "content-range" => answer.range = value.to_string(),
                "connection" => keep = !value.eq_ignore_ascii_case("close"),
                "transfer-encoding" => return Err(format!("the server sends its answer {value}")),
                _ => {}
            }
        }
        if method == "HEAD" {
            keep &= rest.is_empty();
        } else if status == 206 && answer.length == Some(buf.len() as u64) && rest.len() <= buf.len() {
            buf[..rest.len()].copy_from_slice(&rest);
            stream.read_exact(&mut buf[rest.len()..]).map_err(|e| format!("the answer was cut off: {e}"))?;
        } else {
            keep = false; // the body of any other answer is left unread
        }
        if keep {
            self.idle.lock().unwrap_or_else(|e| e.into_inner()).push(stream);
        }
        Ok(answer)
    }
}
