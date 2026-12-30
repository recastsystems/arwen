use crate::{Result,text};
use chrono::{DateTime,Utc,Duration,Timelike,Datelike};
use rayon::prelude::*;
use serde_json::{Value,json};
use sha2::{Digest,Sha256};
use std::{fs,io::{Read,Write},path::{Path,PathBuf},sync::Mutex,time::{Duration as Wait,Instant}};
use crate::download::{Address,host,say};

fn hash(path:&Path)->Result<String>{
    let mut f=fs::File::open(path)?; let mut h=Sha256::new(); let mut b=vec![0u8;1024*1024];
    loop { let n=f.read(&mut b)?; if n==0 {break} h.update(&b[..n]); }
    Ok(format!("{:x}",h.finalize()))
}
fn remove_owned(path:&Path,out:&Path)->Result<()> {
    if !path.starts_with(out){return Err("temporary deletion escapes acquisition directory".into());}
    let bytes=fs::metadata(path)?.len();let mut log=fs::OpenOptions::new().create(true).append(true).open(out.join("deleted-files.log"))?;
    writeln!(log,"{}\t{}\t{}",Utc::now().to_rfc3339(),bytes,path.display())?;fs::remove_file(path)?;Ok(())
}
/// The file in parts: the first one alone, so that a server that does not answer is asked once and not by every part,
/// then the others beside each other. A part an earlier try has left is not asked for again.
fn ranged(url:&str,path:&Path,out:&Path,size:u64,chunk:u64,address:&Address)->Result<()> {
    if size==0||chunk<1024||chunk>64*1024*1024{return Err("invalid range download geometry".into());}
    let parts:Vec<(u64,u64,PathBuf)>=(0..size.div_ceil(chunk)).map(|i|{let(a,b)=(i*chunk,((i+1)*chunk).min(size)-1);
        (a,b,path.with_extension(format!("part-{a}-{b}")))}).collect();
    let(here,missing):(Vec<_>,Vec<_>)=parts.iter().partition(|(a,b,part)|fs::metadata(part).is_ok_and(|m|m.len()==b-a+1));
    address.have(here.iter().map(|(a,b,_)|b-a+1).sum());
    let query=if url.contains('?'){"&"}else{"?"};
    let get=|(a,b,part):&(u64,u64,PathBuf)|{let range=format!("{a}-{b}");address.part(&format!("{url}{query}arwen_range={range}"),part,Some(&range),Some(b-a+1))};
    if let Some((first,rest))=missing.split_first(){get(first)?;rest.par_iter().try_for_each(|part|get(part))?;}
    let mut target=fs::File::create(path)?;for (_,_,p) in &parts{std::io::copy(&mut fs::File::open(p)?,&mut target)?;remove_owned(p,out)?;}target.flush()?;Ok(())
}
#[derive(Clone)]
struct Job { url:String, relative:PathBuf, row:Value, valid:String }
pub fn replace(template:&str,t:DateTime<Utc>,station:&str,lead:u32)->String {
    template.replace("{date}",&t.format("%Y%m%d").to_string())
        .replace("{hour}",&format!("{:02}",t.hour())).replace("{year}",&t.year().to_string())
        .replace("{lead}",&format!("{lead:03}")).replace("{station}",station)
}
/// Whether a file is the one its source row describes, as far as the row says.
fn fits(row:&Value,path:&Path,digest:&str)->Result<bool>{
    let mut f=fs::File::open(path)?;let bytes=f.metadata()?.len();let mut head=[0u8;4];
    Ok(bytes>=4&&row["expected_bytes"].as_u64().is_none_or(|n|n==bytes)&&row["sha256"].as_str().is_none_or(|s|s==digest)
        &&(row["grib_select"].is_null()||{f.read_exact(&mut head)?;&head==b"GRIB"}))
}
/// One file from one address into `partial`: its length, its checksum and the ranges taken of it.
fn get(job:&Job,url:&str,p:&Path,partial:&Path,out:&Path)->Result<(u64,String,Vec<String>)>{
    // The small files of a forecast are counted together (`run`); a file with a name of its own is spoken of.
    let expected=job.row["expected_bytes"].as_u64();let address=Address::new(url,job.row["name"].as_str(),expected,&job.row);
    let mut ranges=Vec::new();
    if let Some(selectors)=job.row["grib_select"].as_array() {
        let idx=p.with_extension("idx");address.part(&format!("{url}.idx"),&idx,None,None)?;
        let lines=fs::read_to_string(&idx)?;let entries:Vec<_>=lines.lines().collect();
        let mut selected=Vec::new();
        for selector in selectors {let s=selector.as_str().ok_or("selector must be text")?;
            let found:Vec<_>=entries.iter().enumerate().filter(|(_,l)|l.contains(s)).collect();
            if found.len()!=1 {return Err(format!("selector {s} matched {} records",found.len()).into());}
            selected.push(found[0].0);
        }
        selected.sort_unstable(); selected.dedup(); let mut dest=fs::File::create(partial)?;
        for i in selected {
            let offset=|j:usize|->Result<u64>{Ok(entries[j].split(':').nth(1).ok_or("bad GRIB index")?.parse()?)};
            let begin=offset(i)?;let end=if i+1<entries.len(){Some(offset(i+1)?-1)}else{None};
            let range=format!("{begin}-{}",end.map(|n|n.to_string()).unwrap_or_default());
            let chunk=p.with_extension("range-partial");address.part(url,&chunk,Some(&range),end.map(|e|e-begin+1))?;
            let b=fs::read(&chunk)?;
            if !b.starts_with(b"GRIB") || !b.ends_with(b"7777") {return Err("range response is not the selected complete GRIB message".into());}
            dest.write_all(&b)?;remove_owned(&chunk,out)?;ranges.push(range);
        }
    }else if let Some(chunk)=job.row["range_chunk_bytes"].as_u64(){
        ranged(url,partial,out,expected.ok_or("range acquisition needs authoritative expected_bytes")?,chunk,&address)?;
    }else{address.part(url,partial,None,expected)?;}
    let bytes=fs::metadata(partial)?.len();if bytes==0{return Err("sent an empty file".into());}
    if expected.is_some_and(|n|n!=bytes){return Err("sent a file of another length".into());}
    if job.row["format"]=="gzip" { let mut decoder=flate2::read::GzDecoder::new(fs::File::open(partial)?);std::io::copy(&mut decoder,&mut std::io::sink())?; }
    let digest=hash(partial)?;
    if job.row["sha256"].as_str().is_some_and(|s|s!=digest){remove_owned(partial,out)?;return Err("sent a file with another checksum".into());}
    Ok((bytes,digest,ranges))
}
fn fetch(job:&Job,out:&Path)->Value {
    let start=Instant::now();
    let run=||->Result<Value>{
        if job.relative.is_absolute() || job.relative.components().any(|c|matches!(c,std::path::Component::ParentDir)) {return Err("source path escapes output".into());}
        let p=out.join(&job.relative);fs::create_dir_all(p.parent().ok_or("no parent")?)?;
        let receipt=p.with_extension(format!("{}.receipt.json",p.extension().and_then(|s|s.to_str()).unwrap_or("data")));
        // The row's own address, then the others that serve the same bytes.
        let addresses:Vec<String>=std::iter::once(job.url.clone()).chain(job.row["also"].as_array().into_iter().flatten().filter_map(|u|u.as_str().map(Into::into))).collect();
        // A file that is there is not asked for again, one laid there by hand included.
        if p.exists() {
            let digest=hash(&p)?;let fits=fits(&job.row,&p,&digest)?;
            if fits&&receipt.exists(){
                let mut previous:Value=serde_json::from_slice(&fs::read(&receipt)?)?;
                let ours=job.row["cadence"]=="static"||addresses.iter().any(|url|previous["url"]==*url);
                if ours&&previous["sha256"]==digest {previous["reused"]=true.into();return Ok(previous);}
            }else if fits{
                let row=json!({"url":job.url,"path":job.relative,"valid":job.valid,"bytes":fs::metadata(&p)?.len(),"sha256":digest,"licence":job.row["licence"],"attribution":job.row["attribution"],"ranges":[],"laid_by_hand":true,"wall_seconds":start.elapsed().as_secs_f64(),"reused":true});
                fs::write(&receipt,serde_json::to_vec_pretty(&row)?)?;return Ok(row);
            }
            return Err(format!("{} is there and is not the file asked for: remove it, or lay the right one in its place",p.display()).into());
        }
        let partial=p.with_extension("download-partial");
        let mut why=Vec::new();
        for (k,url) in addresses.iter().enumerate(){
            match get(job,url,&p,&partial,out){
                Ok((bytes,digest,ranges))=>{
                    fs::rename(&partial,&p)?;
                    let row=json!({"url":url,"path":job.relative,"valid":job.valid,"bytes":bytes,"sha256":digest,"licence":job.row["licence"],"attribution":job.row["attribution"],"ranges":ranges,"wall_seconds":start.elapsed().as_secs_f64(),"reused":false});
                    fs::write(&receipt,serde_json::to_vec_pretty(&row)?)?;return Ok(row);
                }
                Err(e)=>{if let Some(next)=addresses.get(k+1){say(&format!("{} {e}; trying {}",host(url),host(next)));}why.push(format!("{url} {e}"));}
            }
        }
        Err(why.join("; ").into())
    };
    match run(){Ok(v)=>v,Err(e)=>json!({"url":job.url,"path":job.relative,"error":e.to_string(),"optional":job.row["optional"].as_bool().unwrap_or(false),"wall_seconds":start.elapsed().as_secs_f64()})}
}
pub fn run(r:&Value,out:&Path)->Result<Value>{
    let begin=DateTime::parse_from_rfc3339(text(r,"start")?)?.with_timezone(&Utc);
    let end=DateTime::parse_from_rfc3339(text(r,"end")?)?.with_timezone(&Utc);
    if begin>end || (end-begin).num_days()>31 {return Err("staging window must be ordered and <=31 days".into());}
    let stations=r["stations"].as_array().ok_or("stations required")?;
    let fixed_cycle=r["forecast_cycle"].as_str().map(|s|DateTime::parse_from_rfc3339(s).map(|t|t.with_timezone(&Utc))).transpose()?;
    let mut jobs=Vec::new();
    for row in r["sources"].as_array().ok_or("sources required")? {
        let kind=text(row,"cadence")?;
        let times=match kind {"hourly"|"six_hourly_station"=> {let step=if kind=="hourly"{1}else{6}; let mut t=begin;let mut ts=Vec::new();while t<=end {ts.push(t);t+=Duration::hours(step);}ts},"station_year"|"static"=>vec![begin],_=>return Err("unknown cadence".into())};
        for valid in times {let cycle=if kind=="hourly"{fixed_cycle.unwrap_or(valid.with_hour(valid.hour()/6*6).ok_or("bad hour")?)}else{valid.with_hour(valid.hour()/6*6).ok_or("bad hour")?};
            let lead_seconds=(valid-cycle).num_seconds();
            if lead_seconds<0 || lead_seconds%3600!=0{return Err("forecast valid time must be a nonnegative whole-hour lead from its cycle".into());}
            let lead=u32::try_from(lead_seconds/3600)?;
            let ids:Vec<&str>=if kind=="station_year"||kind=="six_hourly_station" {stations.iter().map(|s|s.as_str().ok_or("bad station")).collect::<std::result::Result<_,_>>()?}else{vec![""]};
            for id in ids {jobs.push(Job{url:replace(text(row,"url")?,cycle,id,lead),relative:PathBuf::from(replace(text(row,"path")?,cycle,id,lead)),row:row.clone(),valid:valid.to_rfc3339()});}
        }
    }
    // Files without a name of their own are counted: one line at the first and then every ten seconds.
    let few=jobs.iter().filter(|job|job.row["name"].is_null()).count();let told=Mutex::new((0usize,Instant::now()));
    let results:Vec<Value>=jobs.par_iter().map(|job|{
        let v=fetch(job,out);println!("{}",json!({"path":v["path"],"bytes":v["bytes"],"error":v["error"]}));
        if job.row["name"].is_null()&&v["reused"]!=true{let mut t=told.lock().unwrap();t.0+=1;
            if t.0==1||t.1.elapsed()>=Wait::from_secs(10){t.1=Instant::now();say(&format!("fetching {} from {}: {} of {few} files",r["what"].as_str().unwrap_or("source files"),host(&job.url),t.0));}}
        v}).collect();
    let failed=results.iter().filter(|v|!v["error"].is_null() && v["optional"]!=true).count();
    let unavailable=results.iter().filter(|v|!v["error"].is_null()).count();
    let successful=results.len()-unavailable;
    let receipt=json!({"schema":"gpuwm.waves.acquisition/v1","status":if failed==0{"complete"}else{"incomplete"},"request":r,"successful_files":successful,"unavailable_files":unavailable,"required_failures":failed,"files":results});
    // Acquisition completion is not scientific staging: coverage and preparation must pass first.
    fs::write(out.join("ACQUIRED.json"),serde_json::to_vec_pretty(&receipt)?)?;
    Ok(receipt)
}
