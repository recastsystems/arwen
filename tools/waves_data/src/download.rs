//! Files from public servers: at most a few connections at once to one server, what is fetched and how far it is said
//! as it goes, and an address that sends nothing given up.
//!
//! THE BREAKAGE THIS PREVENTS (30 Dec 2026): NOAA's server for the sea floor file took connections and sent nothing.
//! 32 connections at once waited up to 240 s each, four times over, so a forecast with waves on sat over half an hour
//! at "initializing domains" without a word.
use std::{collections::HashMap,fs,io::Read,path::Path,process::{Child,Command,Stdio},
    sync::{Condvar,Mutex,OnceLock},time::{Duration,Instant}};

type Outcome=std::result::Result<(),String>;

/// Connections at once to one server, all files together, where the source row names no other number (`connections`).
const CONNECTIONS:u64=4;
/// Seconds without a byte after which an address is given up, where the source row names no other (`silent_seconds`).
const SILENT_SECONDS:u64=30;
/// Attempts for one part of a file, with 2, 4 and 8 s between them.
const ATTEMPTS:u32=4;
/// Seconds between two lines about one file.
const LINE_SECONDS:u64=10;

/// One line for whoever waits: the forecast shows it as what its start is doing.
pub fn say(line:&str){eprintln!("waves: {line}");}

/// The server of an address.
pub fn host(url:&str)->&str{url.trim_start_matches("https://").split(['/','?',':']).next().unwrap_or(url)}

static OPEN:OnceLock<Mutex<HashMap<String,u64>>>=OnceLock::new();
static CLOSED:Condvar=Condvar::new();
/// One of the connections a server is given at once.
struct Seat(String);
impl Seat{
    fn take(host:&str,most:u64)->Seat{
        let mut open=OPEN.get_or_init(Mutex::default).lock().unwrap();
        while open.get(host).copied().unwrap_or(0)>=most{open=CLOSED.wait(open).unwrap();}
        *open.entry(host.to_string()).or_insert(0)+=1;Seat(host.to_string())
    }
}
impl Drop for Seat{fn drop(&mut self){
    if let Some(n)=OPEN.get_or_init(Mutex::default).lock().unwrap().get_mut(&self.0){*n-=1;}CLOSED.notify_all();
}}

struct State{open:usize,heard:Instant,told:Option<Instant>,got:u64,ended:Option<String>}
/// One file at one address: its connections share the clock of the last byte and the word that ends them all.
pub struct Address{host:String,name:Option<String>,total:Option<u64>,most:u64,silent:Duration,state:Mutex<State>}
impl Address{
    /// `name`: what to call the file in the lines about it, none for a file too small to speak of; `row`: its source row.
    pub fn new(url:&str,name:Option<&str>,total:Option<u64>,row:&serde_json::Value)->Address{
        Address{host:host(url).into(),name:name.map(Into::into),total,most:row["connections"].as_u64().unwrap_or(CONNECTIONS).max(1),
            silent:Duration::from_secs(row["silent_seconds"].as_u64().unwrap_or(SILENT_SECONDS).max(1)),
            state:Mutex::new(State{open:0,heard:Instant::now(),told:None,got:0,ended:None})}
    }
    fn tell(&self,got:u64){if let Some(name)=&self.name{
        let mb=|bytes:u64|(bytes+500_000)/1_000_000;
        let far=match self.total{Some(total)=>format!(": {} of {} MB",mb(got.min(total)),mb(total)),None if got>0=>format!(": {} MB",mb(got)),None=>String::new()};
        say(&format!("fetching {name} from {}{far}",self.host));
    }}
    /// Bytes of the file that an earlier try has left.
    pub fn have(&self,bytes:u64){self.state.lock().unwrap().got+=bytes;}
    fn hear(&self,bytes:u64){
        let now=Instant::now();
        let got={let mut s=self.state.lock().unwrap();s.heard=now;s.got+=bytes;
            if s.told.is_some_and(|told|now-told<Duration::from_secs(LINE_SECONDS)){return;}s.told=Some(now);s.got};
        self.tell(got);
    }
    /// Why the address is given up, once it is.
    fn ended(&self)->Option<String>{
        let mut s=self.state.lock().unwrap();
        if s.ended.is_none()&&s.heard.elapsed()>=self.silent{s.ended=Some(format!("sent nothing for {} s",self.silent.as_secs()));}
        s.ended.clone()
    }
    /// One part of the file into `path`: `range` of its bytes, `bytes` long where that is known.
    pub fn part(&self,url:&str,path:&Path,range:Option<&str>,bytes:Option<u64>)->Outcome{
        let _seat=Seat::take(&self.host,self.most);
        // The clock runs while a connection of this file is open, not while the file waits for its turn.
        let first={let mut s=self.state.lock().unwrap();if s.open==0{s.heard=Instant::now();}s.open+=1;
            let first=s.told.is_none();if first{s.told=Some(Instant::now());}first.then_some(s.got)};
        if let Some(got)=first{self.tell(got);}
        let outcome=self.attempts(url,path,range,bytes);
        self.state.lock().unwrap().open-=1;outcome
    }
    fn attempts(&self,url:&str,path:&Path,range:Option<&str>,bytes:Option<u64>)->Outcome{
        let mut why=String::new();
        for attempt in 0..ATTEMPTS{
            let pause=Instant::now();
            while attempt>0&&pause.elapsed()<Duration::from_secs(1<<attempt){
                if let Some(ended)=self.ended(){return Err(ended);}
                std::thread::sleep(Duration::from_millis(50));
            }
            if let Some(ended)=self.ended(){return Err(ended);}
            // A server may end a range early with success (one 8 MiB range of 59 of the sea floor file came back short
            // and the run stopped), so a short part is fetched again like a failed one.
            match self.once(url,path,range,bytes){Ok(())=>return Ok(()),Err((e,again))=>{why=e;if !again{break;}}}
        }
        // Where nothing was sent in all that time, that is the reason to name.
        if let Some(ended)=self.ended(){return Err(ended);}
        self.state.lock().unwrap().ended=Some(why.clone());Err(why)
    }
    /// One connection: what went wrong and whether to ask again.
    fn once(&self,url:&str,path:&Path,range:Option<&str>,bytes:Option<u64>)->std::result::Result<(),(String,bool)>{
        if !url.starts_with("https://"){return Err(("only public HTTPS sources are accepted".into(),false));}
        if path.exists(){fs::remove_file(path).map_err(|e|(format!("{}: {e}",path.display()),false))?;}
        let mut command=Command::new("curl");
        command.args(["--fail","--silent","--show-error","--location","--globoff","--connect-timeout","15","--speed-limit","1","--speed-time"])
            .arg(self.silent.as_secs().to_string()).args(["--write-out","%{http_code}","--output"]).arg(path);
        if let Some(range)=range{command.args(["--range",range]);}
        let mut child=command.arg(url).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
            .map_err(|e|(format!("the program curl did not start: {e}"),false))?;
        let mut size=0;
        let status=loop{
            let status=child.try_wait().map_err(|e|(e.to_string(),true))?;
            let now=fs::metadata(path).map_or(0,|m|m.len());
            if now>size{self.hear(now-size);size=now;}
            if status.is_some(){break status;}
            if bytes.is_some_and(|n|size>n){stop(&mut child);break None;}
            if let Some(ended)=self.ended(){stop(&mut child);self.forget(size);return Err((ended,false));}
            std::thread::sleep(Duration::from_millis(20));
        };
        let read=|stream:Option<&mut dyn Read>|{let mut text=String::new();if let Some(s)=stream{let _=s.read_to_string(&mut text);}text};
        let code=read(child.stdout.as_mut().map(|s|s as &mut dyn Read)).trim().parse::<u32>().unwrap_or(0);
        let said=read(child.stderr.as_mut().map(|s|s as &mut dyn Read));
        let wrong=match(status,bytes){
            (Some(status),_) if !status.success()=>if code>=400{format!("answered {code}")}else{said.trim().trim_start_matches("curl: ").to_string()},
            (_,Some(n)) if size!=n=>format!("sent {size} bytes of a part of {n}"),
            _=>return Ok(()),
        };
        self.forget(size);
        // A file that is not there, or not to be had, is not there two seconds later either.
        Err((wrong,!((400..500).contains(&code)&&code!=408&&code!=429)))
    }
    fn forget(&self,bytes:u64){let mut s=self.state.lock().unwrap();s.got=s.got.saturating_sub(bytes);}
}
fn stop(child:&mut Child){let _=child.kill();let _=child.wait();}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn the_server_of_an_address(){
        assert_eq!(host("https://www.ngdc.noaa.gov/thredds/a.nc?x=1"),"www.ngdc.noaa.gov");
        assert_eq!(host("https://a.b:8443/c"),"a.b");
    }
    /// No more than the given number of connections to one server at a time, whoever asks for them; another server has
    /// its own.
    #[test]
    fn one_server_has_a_few_seats(){
        use std::sync::atomic::{AtomicUsize,Ordering};
        let(now,most)=(AtomicUsize::new(0),AtomicUsize::new(0));
        std::thread::scope(|scope|{for _ in 0..20{scope.spawn(||{
            let _seat=Seat::take("seats.test",3);
            most.fetch_max(now.fetch_add(1,Ordering::SeqCst)+1,Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(5));now.fetch_sub(1,Ordering::SeqCst);
        });}});
        assert_eq!(most.load(Ordering::SeqCst),3);
        let _one=Seat::take("other.test",1);let _two=Seat::take("another.test",1);
    }
}
