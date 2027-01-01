//! MPAS native streams, with raw primitive-word handoff to the driver.
//!
//! MPAS v8.4.2 src/core_atmosphere/Registry.xml:498-1349 defines membership;
//! src/framework/mpas_io_streams.F:2430-3927 defines native file layout. Dimension order
//! is the reverse of Registry/Fortran order, including StrLen for text. This
//! bridge owns file decoding, encoding, permutation and connectivity conversion.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use netcdf_writer::read::{Attr, AttrValue as Stored, NcFile, SlabRequest, StoredType};
use netcdf_writer::{Build, BuildAttr, BuildDim, BuildValue, BuildVar, Kind, NcType, Shape, Spare, Values};

pub static GPUWM_BRIDGE_SOURCE_REV_STAMP: &str =
    concat!("GPUWM_BRIDGE_SOURCE_REV=", env!("GPUWM_BRIDGE_SOURCE_REV"));

// Every byte of a file goes through the engine's own library (crates/netcdf-writer): no netCDF or HDF5 library is
// linked or loaded, and any number of threads may read and write.
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn put(e: netcdf_writer::NcWriteError) -> Box<dyn std::error::Error> { e.to_string().into() }
fn primitive(ty: &StoredType) -> Result<i32> {
    match ty.code() { 0 | 12 => Err(format!("unsupported NetCDF primitive {}",ty.code()).into()), k => Ok(k as i32) }
}
fn nc_type(kind: i32) -> Result<NcType> { NcType::from_code(kind as u32).ok_or_else(|| format!("unsupported NetCDF primitive {kind}").into()) }
fn dtype(kind: i32) -> Result<(&'static str, usize)> {
    Ok(match kind { 1 => ("i1",1), 2 => ("S1",1), 3 => ("i2",2), 4 => ("i4",4),
        5 => ("f4",4), 6 => ("f8",8), 7 => ("u1",1), 8 => ("u2",2), 9 => ("u4",4),
        10 => ("i8",8), 11 => ("u8",8), _ => return Err(format!("unsupported NetCDF primitive {kind}").into()) })
}
fn kind(dtype: &str) -> Result<i32> {
    for k in 1..=11 { if self::dtype(k)?.0 == dtype { return Ok(k); } }
    Err(format!("unsupported handoff dtype {dtype}").into())
}
// Eight-byte alignment for typed access to raw words, doubles included.
fn aligned(bytes: usize) -> Vec<u64> { vec![0; bytes.div_ceil(8)] }
fn bytes(buf: &[u64], len: usize) -> &[u8] { unsafe { std::slice::from_raw_parts(buf.as_ptr().cast(),len) } }
fn bytes_mut(buf: &mut [u64], len: usize) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast(),len) } }
fn product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |a,b| a.checked_mul(*b).ok_or_else(|| "array shape overflows usize".into()))
}

#[derive(Deserialize)]
struct Request {
    operation: String,
    path: PathBuf,
    #[serde(default = "default_format")] format: String,
    #[serde(default)] dimensions: BTreeMap<String,usize>,
    #[serde(default)] dimension_order: Vec<String>,
    #[serde(default)] global_attribute_order: Vec<String>,
    #[serde(default)] header_alignment: usize,
    #[serde(default)] variables: Vec<Variable>,
    #[serde(default)] global_attrs: BTreeMap<String,Value>,
    #[serde(default)] output_directory: PathBuf,
    #[serde(default)] select: Vec<String>,
    #[serde(default)] record: Option<usize>,
    #[serde(default)] record_index: Option<usize>,
    #[serde(default)] append: bool,
    #[serde(default)] layouts: BTreeMap<String,ReadLayout>,
    /// A write as lossless compressed NetCDF-4 (see `write_compressed`); None writes `format` as before.
    #[serde(default)] compression: Option<Compression>,
    /// Second names of a compressed file's variables, [new, existing]: both open the same data, stored once.
    #[serde(default)] aliases: Vec<(String,String)>,
    /// A compressed write whose further variables arrive on standard input, one JSON line each, as their words are
    /// ready (see `follow`).
    #[serde(default)] live: bool,
}
/// Lossless storage of a new file: byte shuffle + deflate, in NetCDF-4 (NETCDF4_CLASSIC).
#[derive(Deserialize)]
struct Compression {
    /// zlib level 1-9 (the history default, 4: GPUWM_HISTORY_COMPRESSION_LEVEL).
    #[serde(default = "default_level")] level: u32,
    /// Compression threads, 0 = every core (GPUWM_HISTORY_COMPRESSION_THREADS).
    #[serde(default)] threads: usize,
    /// The deflate encoder: absent or "deflate" (zlib, the default), or "deflate-fast" (netcdf_writer::deflate_fast:
    /// the same filters and values, other compressed bytes; hexcore's GPUWM_HEX_HISTORY_CODEC). Anything else is refused.
    #[serde(default)] codec: Option<String>,
    /// Write the file past the page cache (netcdf_writer's sink); the bytes are the same.
    #[serde(default)] direct: bool,
    /// "NETCDF4_CLASSIC" (the default) or "NETCDF4", whose attributes may be 64-bit integers.
    #[serde(default)] model: Option<String>,
}
fn default_level() -> u32 { 4 }
#[derive(Deserialize)]
struct ReadLayout {
    dtype: String,
    dimensions: Vec<String>,
    expected_dimensions: Vec<String>,
    #[serde(default)] connectivity_offset: i32,
}
fn default_format() -> String { "netcdf".into() }
#[derive(Serialize,Deserialize,Clone)]
struct Variable {
    name: String,
    dtype: String,
    dimensions: Vec<String>,
    #[serde(default)] shape: Vec<usize>,
    #[serde(default)] input_dimensions: Vec<String>,
    #[serde(default)] filename: PathBuf,
    #[serde(default)] attrs: BTreeMap<String,Value>,
    #[serde(default)] attribute_order: Vec<String>,
    #[serde(default)] text: Vec<String>,
    #[serde(default)] connectivity_offset: i32,
    #[serde(default)] input_dtype: Option<String>,
    /// Bytes into `filename` where the words begin; absent: the file holds these words and nothing else.
    #[serde(default,skip_serializing_if="Option::is_none")] offset: Option<u64>,
    /// The extents the words were stored with, where an axis is longer in memory than in the file (MPAS's garbage
    /// edge past a limited area's own); absent: `shape`.
    #[serde(default,skip_serializing_if="Vec::is_empty")] stored_shape: Vec<usize>,
    /// What to form from the words instead of storing them as they are.
    #[serde(default,skip_serializing_if="Option::is_none")] derive: Option<Derive>,
}
/// Another field's words, in the same axes as the variable's own.
#[derive(Serialize,Deserialize,Clone)]
struct Source { filename: PathBuf, #[serde(default)] offset: Option<u64>, dtype: String }
/// Fields a history frame forms from its own fields; the result is binary32.
#[derive(Serialize,Deserialize,Clone)]
#[serde(tag="op",rename_all="snake_case")]
enum Derive {
    /// The largest value over the input axes the variable does not have. A NaN in the column gives NaN.
    Maximum,
    /// Potential temperature from the variable's temperature: T (reference/p)^kappa, in binary64.
    PotentialTemperature { pressure: Source, reference: f64, kappa: f64 },
    /// The variable's words, zero where `mask` is not zero.
    ZeroWhere { mask: Source },
    /// A formula over fields that lie anywhere (rw_mpas::formula); the variable names no words of its own.
    Formula(rw_mpas::formula::Formula),
}

// MPAS v8.4.2 src/framework/mpas_io_streams.F:4086-4244: native primitive/layout semantics.
fn encode_attr(value: &Value) -> Result<(i32, Vec<u8>)> {
    let (k, v) = if let Some(obj) = value.as_object() {
        (kind(obj["dtype"].as_str().ok_or("attribute dtype missing")?)?, obj.get("values").ok_or("attribute values missing")?)
    } else { (if value.is_i64() {4} else {6},value) };
    let values = if let Some(a) = v.as_array() { a.clone() } else { vec![v.clone()] };
    let mut out = Vec::new();
    for x in values {
        macro_rules! signed { ($t:ty) => { out.extend_from_slice(&<$t>::try_from(x.as_i64().ok_or("integer attribute required")?)?.to_ne_bytes()) } }
        macro_rules! unsigned { ($t:ty) => { out.extend_from_slice(&<$t>::try_from(x.as_u64().ok_or("unsigned attribute required")?)?.to_ne_bytes()) } }
        match k { 1 => signed!(i8), 3 => signed!(i16),4 => signed!(i32),10 => signed!(i64),
            7 => unsigned!(u8),8 => unsigned!(u16),9 => unsigned!(u32),11 => unsigned!(u64),
            5 => out.extend_from_slice(&(x.as_f64().ok_or("real attribute required")? as f32).to_ne_bytes()),
            6 => out.extend_from_slice(&x.as_f64().ok_or("real attribute required")?.to_ne_bytes()),
            _ => return Err("unsupported attribute primitive".into()) }
    }
    Ok((k,out))
}
// MPAS v8.4.2 src/framework/mpas_io_streams.F:4315-4363: native primitive/layout semantics.
fn ordered_keys<'a,T>(values: &'a BTreeMap<String,T>, order: &'a [String]) -> Result<Vec<&'a String>> {
    if order.is_empty() {return Ok(values.keys().collect());}
    let keys:std::collections::BTreeSet<_>=order.iter().collect();
    if keys.len()!=order.len() || keys!=values.keys().collect() {
        return Err("explicit metadata order must list each key exactly once".into());
    }
    Ok(order.iter().collect())
}
fn stored_attrs(attrs: &BTreeMap<String,Value>, order: &[String], variable_kind: Option<i32>) -> Result<Vec<BuildAttr>> {
    let mut out=Vec::new();
    for name in ordered_keys(attrs,order)? {
        let value=&attrs[name];
        if name == "_NCProperties" { continue; }
        let value=if let Some(s) = value.as_str() { BuildValue::Plain(NcType::Char,s.as_bytes().to_vec()) } else {
            // _FillValue must have exactly the variable's primitive type.
            let v = if name == "_FillValue" && !value.is_object() {
                json!({"dtype":dtype(variable_kind.ok_or("global fill value")?)?.0,"values":value})
            } else {value.clone()};
            let (k,raw)=encode_attr(&v)?;
            BuildValue::Plain(nc_type(k)?,raw)
        };
        out.push(BuildAttr{name:name.clone(),value});
    }
    Ok(out)
}
// MPAS v8.4.2 src/framework/mpas_io_streams.F:3930-4083,4315-4363: native primitive/layout semantics.
fn typed<'a>(a: &'a Attr) -> Result<(i32,&'a [u8])> {
    match &a.value {
        Stored::Numbers(ty,raw) => Ok((primitive(&StoredType::Plain(*ty))?,raw)),
        Stored::Chars(raw) => Ok((2,raw)),
        Stored::Strings(_) => Err("unsupported NetCDF primitive 12".into()),
        Stored::Other(why) => Err(format!("unsupported attribute {}: {why}",a.name).into()),
    }
}
fn get_attrs(list: &[Attr]) -> Result<BTreeMap<String,Value>> {
    let mut attrs=BTreeMap::new();
    for a in list {
        let (k,raw)=typed(a)?;
        let value=if k==2 { Value::String(String::from_utf8(raw.to_vec())?) } else {
            let mut values=Vec::new();
            for chunk in raw.chunks_exact(dtype(k)?.1) {
                macro_rules! decode { ($t:ty) => { json!(<$t>::from_ne_bytes(chunk.try_into()?)) } }
                values.push(match k {1=>decode!(i8),3=>decode!(i16),4=>decode!(i32),5=>decode!(f32),6=>decode!(f64),
                    7=>decode!(u8),8=>decode!(u16),9=>decode!(u32),10=>decode!(i64),11=>decode!(u64),_=>unreachable!()});
            }
            json!({"dtype":dtype(k)?.0,"values":values})
        };
        attrs.insert(a.name.clone(),value);
    }
    Ok(attrs)
}

// Compare typed attribute words and order without float/JSON conversions.
fn attribute_layout(list: &[Attr]) -> Result<(Vec<String>,BTreeMap<String,Value>)> {
    let mut order=Vec::new();let mut words=BTreeMap::new();
    for a in list {
        let (k,raw)=typed(a)?; let (name,size)=dtype(k)?;
        order.push(a.name.clone());
        words.insert(a.name.clone(),json!({"dtype":name,"length":raw.len()/size,
            "hex":raw.iter().map(|v|format!("{v:02x}")).collect::<String>()}));
    }
    Ok((order,words))
}

// MPAS v8.4.2 src/framework/mpas_io_streams.F:1659-1857,2430-3927: native primitive/layout semantics.
fn prepare(v: &Variable, dims: &BTreeMap<String,usize>) -> Result<Vec<u64>> {
    if v.dimensions.iter().collect::<std::collections::BTreeSet<_>>().len()!=v.dimensions.len() {
        return Err(format!("{}: duplicate output axis",v.name).into());
    }
    let out_shape: Vec<_>=v.dimensions.iter().map(|d| dims.get(d).copied().ok_or_else(|| format!("{}: missing dimension {d}",v.name))).collect::<std::result::Result<_,_>>()?;
    let count=product(&out_shape)?; let out_kind=kind(&v.dtype)?; let size=dtype(out_kind)?.1;
    let mut out=aligned(count.checked_mul(size).ok_or("variable size overflow")?);
    if out_kind==2 && !v.text.is_empty() {
        if v.dimensions.last().map(String::as_str)!=Some("StrLen") || out_shape.last()!=Some(&64) || count/64!=v.text.len() {
            return Err(format!("{}: text shape or record count mismatch",v.name).into());
        }
        for (target,text) in bytes_mut(&mut out,count).chunks_exact_mut(64).zip(&v.text) {
            if !text.is_ascii() || text.len()>64 { return Err("MPAS text must fit 64 ASCII characters".into()); }
            target.fill(b' '); target[..text.len()].copy_from_slice(text.as_bytes());
        }
        return Ok(out);
    }
    let input_kind=kind(v.input_dtype.as_deref().unwrap_or(&v.dtype))?;
    let input_size=dtype(input_kind)?.1;
    if v.input_dimensions.len()!=v.shape.len() { return Err("input dimensions/shape mismatch".into()); }
    let mut unique=std::collections::BTreeSet::new();
    for (d,n) in v.input_dimensions.iter().zip(&v.shape) {
        if !unique.insert(d) || !v.dimensions.contains(d) || dims.get(d)!=Some(n) { return Err(format!("{}: incompatible input axis {d}",v.name).into()); }
    }
    if v.dimensions.iter().any(|d| d!="Time" && !unique.contains(d)) { return Err(format!("{}: missing input axis",v.name).into()); }
    // Raw handoff files can already occupy tmpfs. Map their words instead of
    // allocating another whole variable while forming the output layout.
    let mapped=map_words(&v.name,&v.filename,v.offset,product(&v.shape)?.checked_mul(input_size).ok_or("input size overflow")?)?;
    let raw: &[u8]=(*mapped).as_ref();
    if !v.stored_shape.is_empty() || v.derive.is_some() { return Err(format!("{}: stored_shape and derive belong to a compressed write",v.name).into()); }
    if count==0 { return Ok(out); }
    // The conversion is chosen once per variable, in the per-word order the
    // serial loop tested it (connectivity first, then same kind, then widening).
    let conv=if v.connectivity_offset!=0 {
        if ![4,10].contains(&input_kind) || out_kind!=4 { return Err("connectivity requires signed int32/int64 input and int32 output".into()); }
        Conv::Connectivity{wide:input_kind==10,offset:v.connectivity_offset as i64}
    } else if input_kind==out_kind { Conv::Copy }
    else if input_kind==10 && out_kind==4 { Conv::I64ToI32 }
    else if input_kind==7 && out_kind==4 { Conv::U8ToI32 }
    else if input_kind==5 && out_kind==6 { Conv::F32ToF64 }
    else if input_kind==6 && out_kind==5 { Conv::F64ToF32 }
    else { return Err(format!("{}: unsupported primitive conversion",v.name).into()); };
    // Input word stride of every output axis; an output axis the input lacks
    // (Time) repeats the input, as the serial loop's index ignored it.
    let mut strides=vec![0usize;out_shape.len()];
    for (axis,d) in v.dimensions.iter().enumerate() {
        if let Some(pos)=v.input_dimensions.iter().position(|a| a==d) { strides[axis]=v.shape[pos+1..].iter().product(); }
    }
    let target=bytes_mut(&mut out,count*size);
    permute(&raw,target,&out_shape,&strides,input_size,size,conv).map_err(|e| e.into()).map(|_| out)
}

// The caller's words, mapped where they lie. The caller owns immutable handoff files until this bridge has answered.
fn map_words(name: &str, path: &Path, offset: Option<u64>, length: usize) -> Result<netcdf_writer::netcdf4_stream::OwnedSlab> {
    let input=fs::File::open(path).map_err(|e| format!("{name}: {}: {e}",path.display()))?;
    let held=input.metadata()?.len();
    let start=offset.unwrap_or(0);
    let fits=if offset.is_some() {start.checked_add(length as u64).is_some_and(|end| end<=held)} else {held==length as u64};
    if !fits { return Err(format!("{name}: raw handoff byte count mismatch").into()); }
    if length==0 { return Ok(Box::new(Vec::new())); }
    Ok(Box::new(unsafe { memmap2::MmapOptions::new().offset(start).len(length).map(&input)? }))
}

// A prepared variable's bytes, handed to the compressed writer whole (netcdf_writer::Nc4Writer::write_var_owned).
struct Words { buf: Vec<u64>, len: usize }
impl AsRef<[u8]> for Words { fn as_ref(&self) -> &[u8] { bytes(&self.buf,self.len) } }

// One word conversion, fixed per variable (MPAS v8.4.2 mpas_io_streams.F:3254-3927 primitive semantics).
#[derive(Clone,Copy)]
enum Conv { Copy, Connectivity{wide:bool,offset:i64}, I64ToI32, U8ToI32, F32ToF64, F64ToF32 }

fn convert(conv: Conv, src: &[u8], dest: &mut [u8]) -> std::result::Result<(),String> {
    match conv {
        Conv::Copy => dest.copy_from_slice(src),
        Conv::Connectivity{wide,offset} => {
            let value=if wide {i64::from_ne_bytes(src.try_into().unwrap())} else {i32::from_ne_bytes(src.try_into().unwrap()) as i64};
            let disk=i32::try_from(value.checked_add(offset).ok_or("connectivity overflow")?).map_err(|e| e.to_string())?;
            dest.copy_from_slice(&disk.to_ne_bytes());
        }
        Conv::I64ToI32 => dest.copy_from_slice(&i32::try_from(i64::from_ne_bytes(src.try_into().unwrap())).map_err(|e| e.to_string())?.to_ne_bytes()),
        Conv::U8ToI32 => dest.copy_from_slice(&(src[0] as i32).to_ne_bytes()),
        Conv::F32ToF64 => dest.copy_from_slice(&(f32::from_ne_bytes(src.try_into().unwrap()) as f64).to_ne_bytes()),
        Conv::F64ToF32 => dest.copy_from_slice(&(f64::from_ne_bytes(src.try_into().unwrap()) as f32).to_ne_bytes()),
    }
    Ok(())
}

// Threads one permute may split over; 0 is every core. A prepare_all worker sets
// its share so the variables prepared side by side do not each take every core.
thread_local! { static PERMUTE_WORKERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
// Every variable of a write, prepared side by side. The serial loop read a 13.4 GB
// conus3km history frame's raw handoff files one after another on one thread.
// Errors keep the serial loop's order: the first failing variable in request
// order, and "duplicate variable" only when every variable before the repeat
// prepared. Each variable's bytes come from the same prepare as before.
fn prepare_all(req: &Request) -> Result<Vec<Vec<u64>>> {
    prepare_variables(&req.variables, &req.dimensions)
}

fn prepare_variables(variables: &[Variable], dimensions: &BTreeMap<String,usize>) -> Result<Vec<Vec<u64>>> {
    let mut names=std::collections::BTreeSet::new();
    let upto=variables.iter().position(|v| !names.insert(&v.name)).unwrap_or(variables.len());
    let vars=&variables[..upto];
    let cores=std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let outer=cores.min(8).min(vars.len());
    let mut slots:Vec<Option<std::result::Result<Vec<u64>,String>>>=(0..vars.len()).map(|_| None).collect();
    if outer<2 {
        for (slot,v) in slots.iter_mut().zip(vars) {
            let done=prepare(v,dimensions).map_err(|e| e.to_string());
            let failed=done.is_err(); *slot=Some(done); if failed {break;}
        }
    } else {
        // Largest first, so no worker is left with a big variable at the end.
        let mut order:Vec<usize>=(0..vars.len()).collect();
        let words=|v: &Variable| v.dimensions.iter().map(|d| dimensions.get(d).copied().unwrap_or(0)).fold(1usize,|a,b| a.saturating_mul(b));
        order.sort_by(|a,b| words(&vars[*b]).cmp(&words(&vars[*a])).then(a.cmp(b)));
        let next=std::sync::atomic::AtomicUsize::new(0);
        let inner=(cores/outer).max(1);
        let finished:Vec<_>=std::thread::scope(|scope| {
            let handles:Vec<_>=(0..outer).map(|_| scope.spawn(|| {
                PERMUTE_WORKERS.with(|w| w.set(inner));
                let mut done=Vec::new();
                loop {
                    let k=next.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                    let Some(&i)=order.get(k) else {break};
                    done.push((i,prepare(&vars[i],dimensions).map_err(|e| e.to_string())));
                }
                done
            })).collect();
            handles.into_iter().map(|h| h.join()).collect()
        });
        for worker in finished {
            let Ok(done)=worker else {return Err("stream prepare worker panicked".into())};
            for (i,result) in done {slots[i]=Some(result);}
        }
    }
    let mut prepared=Vec::with_capacity(variables.len());
    for slot in slots {
        match slot {
            Some(Ok(data)) => prepared.push(data),
            Some(Err(error)) => return Err(error.into()),
            None => return Err("variable was not prepared".into()),
        }
    }
    if upto<variables.len() {return Err("duplicate variable".into());}
    Ok(prepared)
}

// Large frames used to retain every converted field while the forecast held
// the global snapshot and each rank's pinned snapshot. Bound that extra copy
// to one batch (or one larger variable). The validated words spill beside the
// staged output, then each variable is mapped only while it is encoded.
const PREPARE_BATCH_BYTES: usize = 256 << 20;
enum Prepared {
    Memory(Vec<Vec<u64>>),
    Spool { file: Option<fs::File>, path: PathBuf, spans: Vec<(u64,usize)> },
}
enum PreparedBytes<'a> { Memory(&'a [u8]), Mapped(memmap2::Mmap) }
impl AsRef<[u8]> for PreparedBytes<'_> {
    fn as_ref(&self) -> &[u8] {
        match self { Self::Memory(data) => data, Self::Mapped(data) => data }
    }
}
impl Prepared {
    fn get(&self, index: usize) -> Result<PreparedBytes<'_>> {
        match self {
            Self::Memory(data) => Ok(PreparedBytes::Memory(bytes(&data[index],data[index].len()*8))),
            Self::Spool { file, spans, .. } => {
                let (offset, size) = spans[index];
                if size == 0 { return Ok(PreparedBytes::Memory(&[])); }
                // This private spool is never changed after preparation.
                Ok(PreparedBytes::Mapped(unsafe {
                    memmap2::MmapOptions::new().offset(offset).len(size).map(file.as_ref().unwrap())?
                }))
            }
        }
    }
}
impl Drop for Prepared {
    fn drop(&mut self) {
        if let Self::Spool { file, path, .. } = self {
            drop(file.take());
            let _ = fs::remove_file(path);
        }
    }
}
fn prepare_stream(req: &Request, budget: usize) -> Result<Prepared> {
    let size = |v: &Variable| -> usize {
        let words = v.dimensions.iter().map(|d| req.dimensions.get(d).copied().unwrap_or(0))
            .fold(1usize, |a,b| a.saturating_mul(b));
        words.saturating_mul(kind(&v.dtype).and_then(dtype).map(|d| d.1).unwrap_or(0))
    };
    if req.variables.iter().map(&size).fold(0usize,usize::saturating_add) <= budget {
        return Ok(Prepared::Memory(prepare_all(req)?));
    }
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let parent = req.path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let (file, path) = loop {
        let nonce = NEXT.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
        let path = parent.join(format!(".mpas-stream-{}-{nonce}.prepared",std::process::id()));
        match fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
            Ok(file) => break (file,path),
            Err(error) if error.kind()==std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    };
    let mut result = Prepared::Spool { file: Some(file), path, spans: Vec::new() };
    let Prepared::Spool { file, spans, .. } = &mut result else { unreachable!() };
    let file=file.as_mut().unwrap();
    let mut names=std::collections::BTreeSet::new();
    let mut begin=0;
    let mut offset=0u64;
    while begin<req.variables.len() {
        let mut end=begin;
        let mut used=0usize;
        while end<req.variables.len() && (end==begin || used.saturating_add(size(&req.variables[end]))<=budget) {
            if !names.insert(&req.variables[end].name) { break; }
            used=used.saturating_add(size(&req.variables[end]));
            end+=1;
        }
        if end==begin { return Err("duplicate variable".into()); }
        let batch=prepare_variables(&req.variables[begin..end],&req.dimensions)?;
        for data in batch {
            let raw=bytes(&data,data.len()*8);
            file.write_all(raw)?;
            spans.push((offset,raw.len()));
            offset+=raw.len() as u64;
        }
        begin=end;
        if begin<req.variables.len() && names.contains(&req.variables[begin].name) {
            return Err("duplicate variable".into());
        }
    }
    Ok(result)
}
// Rows of the last output axis, each a strided walk of the input. Large
// variables are split over every core in output order; the first failing word
// in output order is the error reported, as in the serial loop. Same bytes.
fn permute(raw: &[u8], target: &mut [u8], shape: &[usize], strides: &[usize], isz: usize, osz: usize,
           conv: Conv) -> std::result::Result<(),String> {
    let ndim=shape.len();
    let inner=if ndim==0 {1} else {shape[ndim-1]};
    let inner_stride=if ndim==0 {0} else {strides[ndim-1]};
    let rows=target.len()/osz/inner;
    let run=|r0: usize, chunk: &mut [u8]| -> std::result::Result<(),String> {
        for (i,row) in chunk.chunks_exact_mut(inner*osz).enumerate() {
            let mut rem=r0+i; let mut base=0;
            for axis in (0..ndim.saturating_sub(1)).rev() { base+=(rem%shape[axis])*strides[axis]; rem/=shape[axis]; }
            for (j,dest) in row.chunks_exact_mut(osz).enumerate() {
                let s=(base+j*inner_stride)*isz;
                convert(conv,&raw[s..s+isz],dest)?;
            }
        }
        Ok(())
    };
    let cap=PERMUTE_WORKERS.with(|w| w.get());
    let all=std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(32);
    let workers=if cap>0 {all.min(cap)} else {all}.min(rows);
    if workers<2 || target.len()<(4<<20) { return run(0,target); }
    let per=rows.div_ceil(workers);
    let results:Vec<_>=std::thread::scope(|scope| {
        let handles:Vec<_>=target.chunks_mut(per*inner*osz).enumerate()
            .map(|(k,chunk)| { let run=&run; scope.spawn(move || run(k*per,chunk)) }).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("stream encode worker panicked".into()))).collect()
    });
    results.into_iter().collect()
}
// MPAS v8.4.2 src/framework/mpas_io_streams.F:3254-3927: native primitive/layout semantics.
fn write(req: &Request) -> Result<Value> {
    // A compressed frame goes to its writer variable by variable, straight from the handoff (`CompressedWords`).
    if let Some(compression)=&req.compression {
        if std::env::var_os("RW_MPAS_STREAM_COMPRESSED_SPOOL").is_none() {
            return write_compressed(req,compression,CompressedWords::Direct);
        }
    }
    // Validate and prepare every variable before touching the destination.
    let prepared=prepare_stream(req,PREPARE_BATCH_BYTES)?;
    if let Some(compression)=&req.compression { return write_compressed(req,compression,CompressedWords::Prepared(prepared)); }
    let words:Vec<_>=(0..req.variables.len()).map(|i| prepared.get(i)).collect::<Result<_>>()?;
    let first=req.record_index.unwrap_or(0) as u64;
    let mut bytes_written=0;
    let mut values:Vec<&[u8]>=Vec::new();
    for (v,data) in req.variables.iter().zip(&words) {
        let count:Vec<_>=v.dimensions.iter().map(|d|req.dimensions[d]).collect();
        let size=product(&count)?*dtype(kind(&v.dtype)?)?.1;
        values.push(&data.as_ref()[..size]);
        if !req.append || v.dimensions.iter().any(|d|d=="Time") {bytes_written+=size;}
    }
    if req.append {
        let file=NcFile::open(&req.path)?;
        let mut record=Vec::new();
        for (v,data) in req.variables.iter().zip(&values) {
            let id=file.var(&v.name).ok_or_else(|| format!("{}: not a variable of the file to append to",v.name))?;
            let (k,dimensions,shape)=var_info(&file,id)?;
            if k!=kind(&v.dtype)? || dimensions!=v.dimensions { return Err(format!("{}: append layout mismatch",v.name).into()); }
            for (axis,extent) in dimensions.iter().zip(shape) {
                if axis!="Time" && req.dimensions.get(axis)!=Some(&extent) {
                    return Err(format!("{}: append extent mismatch for {axis}",v.name).into());
                }
            }
            if v.dimensions.iter().any(|d|d=="Time") {record.push((id,*data));}
        }
        drop(file);
        netcdf_writer::append::put_record(&req.path,first,&record,0).map_err(put)?;
    } else {
        create(req,&values,first)?;
    }
    Ok(json!({"schema":"mpas-native-stream/v1","variables":req.variables.len(),"bytes_written":bytes_written,"ordered_metadata":true}))
}
/// A new uncompressed file whole: `format` is "netcdf" or "pnetcdf" (64-bit offset), "pnetcdf,cdf5" (64-bit data) or
/// "netcdf4". One that exists already is refused.
fn create(req: &Request, values: &[&[u8]], first: u64) -> Result<()> {
    let format=match req.format.as_str() { "netcdf4" => Kind::Netcdf4, "pnetcdf,cdf5" => Kind::Cdf5,
        "netcdf" | "pnetcdf" => Kind::Cdf2, other => return Err(format!("unknown file format {other}").into()) };
    let names=ordered_keys(&req.dimensions,&req.dimension_order)?;
    // The records of this write lie after the `first` the file is told to begin past (0: a file's first write).
    let written=req.dimensions.get("Time").copied().unwrap_or(1).max(1) as u64;
    if first>0 && written>1 { return Err("a new file whose first record is past 0 takes one record at a time".into()); }
    let records=if req.variables.iter().any(|v| v.dimensions.iter().any(|d| d=="Time")) {first+written} else {0};
    let dims=names.iter().map(|name| {
        let len=req.dimensions[*name] as u64; let unlimited=*name=="Time" || len==0;
        BuildDim{name:(*name).clone(),len:if *name=="Time" {records} else {len},unlimited}
    }).collect();
    let mut vars=Vec::new();
    for (v,raw) in req.variables.iter().zip(values) {
        let k=kind(&v.dtype)?;
        let place=v.dimensions.iter().position(|d| d=="Time");
        if place.is_some_and(|axis| axis!=0) {return Err(format!("{}: Time must be the first dimension",v.name).into());}
        let attrs=stored_attrs(&v.attrs,&v.attribute_order,Some(k))?;
        vars.push(BuildVar{name:v.name.clone(),ty:Some(nc_type(k)?),
            dims:v.dimensions.iter().map(|d| names.iter().position(|n| *n==d).ok_or_else(|| format!("{}: no dimension {d}",v.name))).collect::<std::result::Result<_,_>>()?,
            fill:attrs.iter().find_map(|a| match &a.value {BuildValue::Plain(_,raw) if a.name=="_FillValue" => Some(raw.clone()),_=>None}),
            attrs,deflate:None,shuffle:false,fletcher32:false,big_endian:false,shape:Shape::Free,no_fill:false,
            values:if place.is_some() && first>0 {Values::Record{record:first,raw,others:None}} else {Values::Memory(raw)}});
    }
    let file=Build{kind:format,dims,attrs:stored_attrs(&req.global_attrs,&req.global_attribute_order,None)?,vars};
    fs::OpenOptions::new().write(true).create_new(true).open(&req.path).map_err(|e| format!("{}: {e}",req.path.display()))?;
    // SMIOL smiol.c:15,341-344 sets nc_header_align_size=131072. Only the first data section is aligned; the
    // variables after it keep their four-byte packing.
    let spare=if req.header_alignment>0 {Spare::Align(req.header_alignment as u64)} else {Spare::Bytes(0)};
    file.write_spaced(&req.path,spare,0).map_err(put)
}
/// The same file as `write`, value for value (every dimension, the record dimension still unlimited, every
/// attribute and every variable in order, every word), in lossless compressed NetCDF-4: chunks byte-shuffled and
/// deflated on every core by the engine's own writer (netcdf_writer::Nc4Writer, the one ArWen's history frames use),
/// never by HDF5 on one thread. Lossless compression is the default since 2026-10-28. hexcore asks for it on
/// history and diagnostics files only: native MPAS reads init, restart and LBC files through pnetcdf, which has no
/// NetCDF-4 reader. A new file only: the writer cannot extend a file already on disk, so an append (a stream whose
/// file holds several output times) or a record past the first is refused, naming why.
///
/// `CompressedWords::Direct` (the default) hands each variable to the writer in request order, its words mapped where
/// the caller left them: every chunk is gathered from there on the pool, in the file's order and type; nothing is
/// spooled and no variable is copied whole. The request is not validated whole before the staged file is created: a
/// variable whose words fail fails the write when its turn comes (a repeated name is refused first), the writer is
/// aborted and the file has no root. `CompressedWords::Prepared` (RW_MPAS_STREAM_COMPRESSED_SPOOL set) is the path
/// before, kept as the referee: the two write the same bytes.
enum CompressedWords { Direct, Prepared(Prepared) }
fn write_compressed(req: &Request, compression: &Compression, source: CompressedWords) -> Result<Value> {
    if req.append || req.record_index.unwrap_or(0)!=0 {
        return Err("compressed write: a compressed file is written whole, so it cannot take an append or a record past the first (ask for the uncompressed format for a file that holds several output times)".into());
    }
    let mut names=std::collections::BTreeSet::new();
    if req.variables.iter().any(|v| !names.insert(&v.name)) { return Err("duplicate variable".into()); }
    let mut file=CompressedFile::create(req,compression)?;
    let outcome=(|| -> Result<()> {
        for (index,v) in req.variables.iter().enumerate() {
            match &source {
                CompressedWords::Direct => file.put(v)?,
                CompressedWords::Prepared(prepared) => {
                    let (id,ty,record)=file.define(v)?;
                    let data=prepared.get(index)?;
                    let size=product(&v.dimensions.iter().map(|d| req.dimensions[d]).collect::<Vec<_>>())?*ty.size();
                    file.records(id,ty,record,&data.as_ref()[..size])?;
                }
            }
        }
        if req.live { file.follow(std::io::stdin().lock())?; }
        for (name,existing) in &req.aliases { file.alias(name,existing)?; }
        Ok(())
    })();
    if let Err(error)=outcome { file.writer.abort(); return Err(error); }
    drop(source);
    file.finish()
}

/// A compressed file while its variables come in.
struct CompressedFile {
    path: PathBuf,
    writer: netcdf_writer::Nc4Writer,
    dimensions: BTreeMap<String,usize>,
    dim_ids: BTreeMap<String,usize>,
    /// Variables by name: the writer's number for each.
    ids: BTreeMap<String,usize>,
    bytes_written: usize,
    level: u32,
    codec: &'static str,
    /// Seconds spent waiting for the caller's next line (`follow`).
    waited: f64,
}
fn wrap(e: netcdf_writer::NcWriteError) -> Box<dyn std::error::Error> { format!("compressed write: {e}").into() }
fn attribute(value: &Value, variable: Option<&str>) -> Result<netcdf_writer::AttrValue> {
    use netcdf_writer::AttrValue;
    if let Some(s)=value.as_str() { return Ok(AttrValue::Text(s.to_owned())); }
    let (k,raw)=encode_attr(&match variable {
        Some(dtype) if !value.is_object() => json!({"dtype":dtype,"values":value}),
        _ => value.clone() })?;
    macro_rules! words { ($t:ty) => { raw.chunks_exact(std::mem::size_of::<$t>()).map(|c| <$t>::from_ne_bytes(c.try_into().unwrap())).collect() } }
    Ok(match k { 1=>AttrValue::Bytes(words!(i8)), 3=>AttrValue::Shorts(words!(i16)), 4=>AttrValue::Ints(words!(i32)),
        5=>AttrValue::Floats(words!(f32)), 6=>AttrValue::Doubles(words!(f64)), 10=>AttrValue::Int64s(words!(i64)),
        _ => return Err(format!("compressed write: attribute primitive {} has no NETCDF4_CLASSIC type",dtype(k)?.0).into()) })
}
/// One line of a live write.
#[derive(Deserialize)]
#[serde(rename_all="snake_case")]
enum Line {
    /// The next variable, its words complete and left alone until the write has answered.
    Variable(Box<Variable>),
    /// A dimension the variables after it use.
    Dimension { name: String, size: usize },
    /// Every variable is in; what is given here is added.
    Finish { #[serde(default)] aliases: Vec<(String,String)>, #[serde(default)] global_attrs: BTreeMap<String,Value>,
        #[serde(default)] global_attribute_order: Vec<String> },
}
impl CompressedFile {
    fn create(req: &Request, compression: &Compression) -> Result<Self> {
        use netcdf_writer::{NcFormat, Nc4Codec, Nc4Options, Nc4Writer, Schema};
        if !(1..=9).contains(&compression.level) { return Err(format!("compressed write: deflate level {} is not 1-9",compression.level).into()); }
        let (codec,name)=match compression.codec.as_deref() {
            None|Some("deflate")=>(Nc4Codec::Zlib,"deflate"),
            Some("deflate-fast")=>(Nc4Codec::Fast,"deflate-fast"),
            Some(other)=>return Err(format!("compressed write: unknown history codec {other:?} (this rw_mpas_stream writes \"deflate\" and \"deflate-fast\")").into()),
        };
        let strict=match compression.model.as_deref() { None|Some("NETCDF4_CLASSIC")=>true, Some("NETCDF4")=>false,
            Some(other)=>return Err(format!("compressed write: unknown data model {other:?}").into()) };
        let mut schema=Schema::new(if strict {NcFormat::Offset64} else {NcFormat::Cdf5});
        let mut dim_ids=BTreeMap::new();
        for name in ordered_keys(&req.dimensions,&req.dimension_order)? {
            let unlimited=name=="Time";
            dim_ids.insert(name.clone(),schema.def_dim(name,if unlimited {0} else {req.dimensions[name]},unlimited).map_err(wrap)?);
        }
        for name in ordered_keys(&req.global_attrs,&req.global_attribute_order)? {
            if name=="_NCProperties" { continue; }
            schema.put_global_attr(name,attribute(&req.global_attrs[name],None)?).map_err(wrap)?;
        }
        let options=Nc4Options{deflate:Some(compression.level),codec,shuffle:true,threads:compression.threads,
            direct:compression.direct,strict,..Nc4Options::default()};
        Ok(Self{path:req.path.clone(),writer:Nc4Writer::create(&req.path,schema,options).map_err(wrap)?,
            dimensions:req.dimensions.clone(),dim_ids,ids:BTreeMap::new(),bytes_written:0,level:compression.level,
            codec:name,waited:0.0})
    }
    fn define(&mut self, v: &Variable) -> Result<(usize,netcdf_writer::NcType,bool)> {
        use netcdf_writer::NcType;
        let ty=match v.dtype.as_str() { "i1"=>NcType::Byte, "S1"=>NcType::Char, "i2"=>NcType::Short, "i4"=>NcType::Int,
            "f4"=>NcType::Float, "f8"=>NcType::Double,
            other => return Err(format!("compressed write: {other} has no NETCDF4_CLASSIC type; this stream needs the uncompressed format").into()) };
        if v.dimensions.iter().collect::<std::collections::BTreeSet<_>>().len()!=v.dimensions.len() {
            return Err(format!("{}: duplicate output axis",v.name).into());
        }
        let dims=v.dimensions.iter().map(|d| self.dim_ids.get(d).copied().ok_or_else(|| format!("{}: missing dimension {d}",v.name)))
            .collect::<std::result::Result<Vec<_>,_>>()?;
        let mut attrs=Vec::new();
        for name in ordered_keys(&v.attrs,&v.attribute_order)? {
            if name=="_NCProperties" { continue; }
            // _FillValue takes exactly the variable's primitive type (as put_attrs writes it).
            attrs.push((name.clone(),attribute(&v.attrs[name],(name=="_FillValue").then_some(v.dtype.as_str()))?));
        }
        let id=self.writer.def_var(&v.name,ty,&dims,attrs).map_err(wrap)?;
        self.ids.insert(v.name.clone(),id);
        Ok((id,ty,v.dimensions.first().map(String::as_str)==Some("Time")))
    }
    // The file's records are the Time extent of the request, each written whole.
    fn records(&mut self, id: usize, ty: netcdf_writer::NcType, record: bool, raw: &[u8]) -> Result<()> {
        if record {
            let records=self.dimensions.get("Time").copied().unwrap_or(1);
            if records==0 { return Ok(()); }
            for (r,part) in raw.chunks_exact((raw.len()/records).max(1)).take(records).enumerate() {
                self.writer.write_record(r as u64,id,ty,part).map_err(wrap)?;
            }
        } else { self.writer.write_var(id,ty,raw).map_err(wrap)?; }
        self.bytes_written+=raw.len();
        Ok(())
    }
    fn put(&mut self, v: &Variable) -> Result<()> {
        use netcdf_writer::{Layout, WordConv};
        let (id,ty,record)=self.define(v)?;
        let out_shape:Vec<usize>=v.dimensions.iter().map(|d| self.dimensions[d]).collect();
        let size=product(&out_shape)?.checked_mul(dtype(kind(&v.dtype)?)?.1).ok_or("variable size overflow")?;
        let records=if record {self.dimensions["Time"]} else {1};
        if let Some(Derive::Formula(formula))=&v.derive {
            if v.dtype!="f4" || records!=1 { return Err(format!("{}: a formula fills one binary32 record",v.name).into()); }
            let shape=&out_shape[usize::from(record)..];
            let named=|e: String| -> Box<dyn std::error::Error> { format!("{}: {e}",v.name).into() };
            let mut maps=Vec::new();
            for (at,place) in formula.words.iter().enumerate() {
                maps.push(map_words(&v.name,&place.filename,place.offset,rw_mpas::formula::reach(formula,at,shape).map_err(named)?)?);
            }
            let raws:Vec<&[u8]>=maps.iter().map(|m| (**m).as_ref()).collect();
            let formed=rw_mpas::formula::evaluate(formula,&raws,shape).map_err(named)?;
            self.bytes_written+=size;
            let slab=Box::new(Floats(formed));
            return if record {self.writer.write_record_owned(0,id,ty,slab)} else {self.writer.write_var_owned(id,ty,slab)}.map_err(wrap);
        }
        let input_kind=kind(v.input_dtype.as_deref().unwrap_or(&v.dtype))?;
        let conv=match (input_kind,kind(&v.dtype)?) {
            _ if !v.text.is_empty() || v.connectivity_offset!=0 || records!=1 => None,
            (a,b) if a==b => Some(WordConv::Same),
            (6,5)=>Some(WordConv::F64ToF32), (5,6)=>Some(WordConv::F32ToF64), (4,5)=>Some(WordConv::I32ToF32),
            (10,5)=>Some(WordConv::I64ToF32), (7,5)=>Some(WordConv::U8ToF32),
            _ => None,   // a conversion that can fail (a wide integer into a narrow one) is tested word by word
        };
        let Some(conv)=conv else {
            let buf=prepare(v,&self.dimensions)?;
            let words=Words{buf,len:size};
            return self.records(id,ty,record,words.as_ref());
        };
        if v.input_dimensions.len()!=v.shape.len() { return Err(format!("{}: input dimensions/shape mismatch",v.name).into()); }
        let stored=if v.stored_shape.is_empty() {&v.shape} else {&v.stored_shape};
        if stored.len()!=v.shape.len() || stored.iter().zip(&v.shape).any(|(a,b)| a<b) {
            return Err(format!("{}: stored_shape does not hold shape",v.name).into());
        }
        let maximum=matches!(v.derive,Some(Derive::Maximum));
        let mut unique=std::collections::BTreeSet::new();
        for (d,n) in v.input_dimensions.iter().zip(&v.shape) {
            let foreign=!v.dimensions.contains(d);
            if !unique.insert(d) || (foreign && !maximum) || (!foreign && self.dimensions.get(d)!=Some(n)) {
                return Err(format!("{}: incompatible input axis {d}",v.name).into());
            }
        }
        if v.dimensions.iter().any(|d| d!="Time" && !unique.contains(d)) { return Err(format!("{}: missing input axis",v.name).into()); }
        let input_size=dtype(input_kind)?.1;
        // With stored_shape the words may end with the last one asked for, before the last row's own end.
        let span=if v.stored_shape.is_empty() || product(&v.shape)?==0 {product(stored)?} else {
            1+v.shape.iter().enumerate().map(|(at,n)| Ok((n-1)*product(&stored[at+1..])?)).sum::<Result<usize>>()? };
        let length=span.checked_mul(input_size).ok_or("input size overflow")?;
        let words=map_words(&v.name,&v.filename,v.offset,length)?;
        // Input words between neighbours along each file axis (Time, of extent 1, has none of its own).
        let mut strides=Vec::new();
        for d in v.dimensions.iter().filter(|d| d.as_str()!="Time" || !record) {
            let at=v.input_dimensions.iter().position(|a| a==d).ok_or("missing input axis")?;
            strides.push(stored[at+1..].iter().product::<usize>());
        }
        let recno=record.then_some(0);
        self.bytes_written+=size;
        if let Some(derive)=&v.derive {
            if v.dtype!="f4" || ![5,6].contains(&input_kind) || !v.stored_shape.is_empty() {
                return Err(format!("{}: a derived field is formed from binary32 or binary64 words into binary32",v.name).into());
            }
            let formed=form(v,derive,(*words).as_ref(),strides.as_slice(),size/4)?;
            let slab=Box::new(Floats(formed));
            return if record {self.writer.write_record_owned(0,id,ty,slab)} else {self.writer.write_var_owned(id,ty,slab)}.map_err(wrap);
        }
        self.writer.write_laid(recno,id,ty,words,Layout{origin:0,strides,input_size,conv}).map_err(wrap)
    }
    fn alias(&mut self, name: &str, existing: &str) -> Result<()> {
        let id=*self.ids.get(existing).ok_or_else(|| format!("alias {name}: the file has no variable {existing}"))?;
        self.writer.alias(id,name).map_err(wrap)
    }
    /// The rest of a live write: one JSON line per variable, `{"variable":{...}}`, then `{"finish":{"aliases":[...]}}`.
    /// THE BREAKAGE THE FINISH LINE PREVENTS: a caller that dies leaves an ended input, which must not close a file
    /// that lacks fields as if it were whole.
    fn follow(&mut self, input: impl std::io::BufRead) -> Result<()> {
        let mut lines=input.lines();
        loop {
            let asked=std::time::Instant::now();
            let line=lines.next();
            self.waited+=asked.elapsed().as_secs_f64();
            let Some(line)=line else { return Err("live write: the input ended before its finish line; nothing was finished".into()); };
            let line=line?;
            if line.trim().is_empty() { continue; }
            match serde_json::from_str(&line)? {
                Line::Variable(v) => {
                    if self.ids.contains_key(&v.name) { return Err("duplicate variable".into()); }
                    self.put(&v)?
                }
                Line::Dimension{name,size} => {
                    let id=if name=="Time" {return Err("live write: Time belongs to the request".into());} else {self.writer.def_dim(&name,size).map_err(wrap)?};
                    self.dimensions.insert(name.clone(),size); self.dim_ids.insert(name,id);
                }
                Line::Finish{aliases,global_attrs,global_attribute_order} => {
                    for name in ordered_keys(&global_attrs,&global_attribute_order)? {
                        self.writer.put_global_attr(name,attribute(&global_attrs[name],None)?).map_err(wrap)?;
                    }
                    for (name,existing) in &aliases { self.alias(name,existing)?; }
                    return Ok(());
                }
            }
        }
    }
    fn finish(self) -> Result<Value> {
        self.writer.finish().map_err(wrap)?;
        Ok(json!({"schema":"mpas-native-stream/v1","variables":self.ids.len(),"bytes_written":self.bytes_written,"ordered_metadata":true,
            "container":"netcdf4-classic shuffle+deflate","deflate_level":self.level,"codec":self.codec,"waited_seconds":self.waited,
            "file_bytes":fs::metadata(&self.path)?.len(),"compression_threads":netcdf_writer::netcdf4_stream::pool_threads()}))
    }
}
/// Formed binary32 words, handed to the writer whole.
struct Floats(Vec<f32>);
impl AsRef<[u8]> for Floats { fn as_ref(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(),self.0.len()*4) } } }
fn form(v: &Variable, derive: &Derive, raw: &[u8], strides: &[usize], count: usize) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    const PART: usize = 1 << 15;
    // Every binary32 value is itself in binary64, so one reader serves both.
    fn real(bytes: &[u8], wide: bool, i: usize) -> f64 {
        if wide {f64::from_ne_bytes(bytes[8*i..8*i+8].try_into().unwrap())} else {f32::from_ne_bytes(bytes[4*i..4*i+4].try_into().unwrap()) as f64}
    }
    let wide=v.input_dtype.as_deref()==Some("f8");
    let same_axes=|| -> Result<()> {
        let mut expected=1;
        for (d,&s) in v.dimensions.iter().filter(|d| v.input_dimensions.contains(d)).zip(strides).collect::<Vec<_>>().into_iter().rev() {
            if s!=expected { return Err(format!("{}: this derivation takes words in the file's own order",v.name).into()); }
            expected*=v.shape[v.input_dimensions.iter().position(|a| a==d).unwrap()];
        }
        Ok(())
    };
    let other=|source: &Source| -> Result<netcdf_writer::netcdf4_stream::OwnedSlab> {
        map_words(&v.name,&source.filename,source.offset,product(&v.shape)?*dtype(kind(&source.dtype)?)?.1)
    };
    let mut out=vec![0f32;count];
    match derive {
        Derive::Formula(_) => return Err(format!("{}: a formula has its own path",v.name).into()),
        Derive::Maximum => {
            // (levels, cells) in, (cells) out: the layers one after another, each thread its own cells.
            if v.shape.len()!=2 || v.shape[1]!=count || strides!=[1] || v.shape[0]==0 {
                return Err(format!("{}: the maximum is taken over the first of two axes",v.name).into());
            }
            out.par_chunks_mut(PART).enumerate().for_each(|(part,out)| {
                let mut largest=vec![0f64;out.len()];
                for level in 0..v.shape[0] {
                    for (i,m) in largest.iter_mut().enumerate() {
                        let x=real(raw,wide,level*count+part*PART+i);
                        if level==0 || !(*m>=x || m.is_nan()) { *m=x; }
                    }
                }
                for (x,m) in out.iter_mut().zip(largest) { *x=m as f32; }
            });
        }
        Derive::PotentialTemperature{pressure,reference,kappa} => {
            same_axes()?;
            if !["f4","f8"].contains(&pressure.dtype.as_str()) { return Err(format!("{}: pressure must be binary32 or binary64",v.name).into()); }
            let deep=pressure.dtype=="f8";
            let pressure=other(pressure)?; let pressure: &[u8]=(*pressure).as_ref();
            out.par_chunks_mut(PART).enumerate().for_each(|(part,out)| for (i,x) in out.iter_mut().enumerate() {
                let i=part*PART+i;
                // Both go through binary32 first, as the frame holds them.
                *x=((real(raw,wide,i) as f32) as f64*(reference/((real(pressure,deep,i) as f32) as f64)).powf(*kappa)) as f32;
            });
        }
        Derive::ZeroWhere{mask} => {
            same_axes()?;
            if mask.dtype!="u1" { return Err(format!("{}: the mask must be one byte a word",v.name).into()); }
            let mask=other(mask)?; let mask: &[u8]=(*mask).as_ref();
            out.par_chunks_mut(PART).enumerate().for_each(|(part,out)| for (i,x) in out.iter_mut().enumerate() {
                let i=part*PART+i;
                *x=if mask[i]!=0 {0.0} else {real(raw,wide,i) as f32};
            });
        }
    }
    Ok(out)
}
// MPAS v8.4.2 src/framework/mpas_io_streams.F:2430-3251: native primitive/layout semantics.
fn var_info(nc: &NcFile,id: usize) -> Result<(i32,Vec<String>,Vec<usize>)> {
    let v=&nc.vars[id];
    Ok((primitive(&v.ty).map_err(|e| format!("{}: {e}",v.name))?,v.dims.iter().map(|d| nc.dims[*d].name.clone()).collect(),
        v.shape.iter().map(|n| *n as usize).collect()))
}
/// The root group's variables, by their numbers in the file. MPAS files have no other group.
fn root(nc: &NcFile) -> Vec<usize> { (0..nc.vars.len()).filter(|i| nc.vars[*i].group==0).collect() }
fn dimensions(nc: &NcFile) -> (BTreeMap<String,usize>,Vec<String>,Vec<String>) {
    let (mut sizes,mut unlimited,mut order)=(BTreeMap::new(),Vec::new(),Vec::new());
    for d in nc.dims.iter().filter(|d| d.group==0) {
        if d.unlimited {unlimited.push(d.name.clone());}
        order.push(d.name.clone()); sizes.insert(d.name.clone(),d.len as usize);
    }
    (sizes,unlimited,order)
}
// MPAS v8.4.2 src/framework/mpas_io_streams.F:4315-4363: typed native attributes.
// Header-only inspection keeps forecast verification independent of data dumps.
fn inspect(req: &Request) -> Result<Value> {
    let nc=NcFile::open(&req.path)?;
    let format=match nc.format {"NETCDF3_CLASSIC"=>1,"NETCDF3_64BIT_OFFSET"=>2,"NETCDF4"=>3,"NETCDF4_CLASSIC"=>4,_=>5};
    let (dimensions,unlimited,dimension_order)=dimensions(&nc);
    let mut variables=BTreeMap::new();let mut variable_order=Vec::new();
    for id in root(&nc) {
        let (k,dims,shape)=var_info(&nc,id)?; let v=&nc.vars[id];
        variable_order.push(v.name.clone());
        let (attribute_order,attribute_words)=attribute_layout(&v.attrs)?;
        variables.insert(v.name.clone(),json!({"dtype":dtype(k)?.0,
            "dimensions":dims,"shape":shape,"attrs":get_attrs(&v.attrs)?,
            "attribute_order":attribute_order,"attribute_words":attribute_words}));
    }
    let global=&nc.groups[0].attrs;
    let (global_attribute_order,global_attribute_words)=attribute_layout(global)?;
    Ok(json!({"schema":"mpas-native-stream/v1","format":format,"dimensions":dimensions,
        "unlimited":unlimited,"global_attrs":get_attrs(global)?,"variables":variables,
        "dimension_order":dimension_order,"variable_order":variable_order,
        "global_attribute_order":global_attribute_order,"global_attribute_words":global_attribute_words}))
}
/// One variable of a read: where its words go and which of them are asked for.
struct Wanted { id: usize, kind: i32, dims: Vec<String>, start: Vec<u64>, shape: Vec<usize>, size: usize, filename: PathBuf }
// MPAS v8.4.2 src/framework/mpas_io_streams.F:2430-3251: native primitive/layout semantics.
// What the answer says of one variable whose raw words are in its file; a variable with a layout gets its words
// permuted there.
fn finish_one(nc: &NcFile, req: &Request, w: &Wanted) -> Result<Variable> {
    let v=&nc.vars[w.id]; let name=v.name.clone(); let k=w.kind; let dims=w.dims.clone(); let shape=w.shape.clone();
    let texts=if k==2 && dims.last().map(String::as_str)==Some("StrLen") {
        let width=*shape.last().ok_or("missing text width")?;
        if width==0 {return Err("zero-width native text".into());}
        fs::read(&w.filename)?.chunks_exact(width).map(|s|String::from_utf8_lossy(s).trim_end_matches([' ','\0']).to_owned()).collect::<Vec<_>>()
    } else {Vec::new()};
    let attrs=get_attrs(&v.attrs)?;
    let (attribute_order,_)=attribute_layout(&v.attrs)?;
    let filename=w.filename.clone();
    if let Some(layout)=req.layouts.get(&name) {
        if dims!=layout.expected_dimensions {return Err(format!("{name}: native read dimension order mismatch").into());}
        let mut input_dimensions=dims.clone();let mut input_shape=shape.clone();
        if !layout.dimensions.iter().any(|d|d=="Time") {
            if let Some(axis)=input_dimensions.iter().position(|d|d=="Time") {
                if input_shape[axis]!=1 {return Err("authority read requires exactly one Time record".into());}
                input_dimensions.remove(axis);input_shape.remove(axis);
            }
        }
        let sizes:BTreeMap<_,_>=input_dimensions.iter().cloned().zip(input_shape.iter().copied()).collect();
        let v=Variable{name:name.clone(),dtype:layout.dtype.clone(),dimensions:layout.dimensions.clone(),
            shape:input_shape,input_dimensions,filename:filename.clone(),attrs:attrs.clone(),attribute_order,text:Vec::new(),
            connectivity_offset:layout.connectivity_offset,input_dtype:Some(dtype(k)?.0.into()),offset:None,stored_shape:Vec::new(),derive:None};
        let data=prepare(&v,&sizes)?;
        let shape:Vec<_>=layout.dimensions.iter().map(|d|sizes[d]).collect();
        let count=product(&shape)?*dtype(kind(&layout.dtype)?)?.1;
        fs::write(&filename,bytes(&data,count))?;
        Ok(Variable{shape,input_dimensions:layout.dimensions.clone(),input_dtype:None,filename,..v})
    } else {
        Ok(Variable {name,dtype:dtype(k)?.0.into(),dimensions:dims.clone(),input_dimensions:dims,shape,filename,attrs,attribute_order,text:texts,connectivity_offset:0,input_dtype:None,offset:None,stored_shape:Vec::new(),derive:None})
    }
}
// Every selected variable, in the file's order. All their words are read in one go, every core on all of them,
// straight into the files the caller opens; the first failure in the file's order is the one reported.
fn read_variables(nc: &NcFile, req: &Request, wanted: &[Wanted]) -> Result<Vec<Variable>> {
    let mut maps=Vec::new();
    for w in wanted {
        let _=fs::remove_file(&w.filename);
        let file=fs::OpenOptions::new().read(true).write(true).create_new(true).open(&w.filename)?;
        file.set_len(w.size as u64)?;
        // The file is this program's own, made here and closed before the answer names it.
        maps.push(if w.size==0 {None} else {Some(unsafe {memmap2::MmapMut::map_mut(&file)?})});
    }
    let ones=vec![1u64;wanted.iter().map(|w| w.shape.len()).max().unwrap_or(0)];
    let counts:Vec<Vec<u64>>=wanted.iter().map(|w| w.shape.iter().map(|n| *n as u64).collect()).collect();
    let mut slabs:Vec<SlabRequest<'_>>=wanted.iter().zip(&counts).zip(maps.iter_mut()).filter_map(|((w,count),map)|
        map.as_mut().map(|m| SlabRequest{var:w.id,start:&w.start,count,stride:&ones[..count.len()],out:&mut m[..]})).collect();
    nc.read(&mut slabs,0)?;
    drop(slabs); drop(maps);
    // Only a layout costs anything here, and a permutation shares out its own work.
    let laid=wanted.iter().filter(|w| req.layouts.contains_key(&nc.vars[w.id].name)).count();
    let cores=std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let outer=cores.min(8).min(laid).max(1);
    if outer==1 {return wanted.iter().map(|w| finish_one(nc,req,w)).collect();}
    let next=std::sync::atomic::AtomicUsize::new(0);
    let mut slots:Vec<Option<std::result::Result<Variable,String>>>=(0..wanted.len()).map(|_| None).collect();
    let done:Vec<_>=std::thread::scope(|scope| {
        let handles:Vec<_>=(0..outer).map(|_| scope.spawn(|| {
            PERMUTE_WORKERS.with(|w| w.set((cores/outer).max(1)));
            let mut done=Vec::new();
            loop {
                let i=next.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                let Some(w)=wanted.get(i) else {break done};
                done.push((i,finish_one(nc,req,w).map_err(|e| e.to_string())));
            }
        })).collect();
        handles.into_iter().map(|h| h.join()).collect()
    });
    for worker in done { for (i,v) in worker.map_err(|_| "stream read worker panicked")? {slots[i]=Some(v);} }
    slots.into_iter().map(|v| v.ok_or("variable was not read")?.map_err(Into::into)).collect()
}
fn read(req: &Request) -> Result<Value> {
    let nc=NcFile::open(&req.path)?;
    let (dimensions,unlimited,dimension_order)=dimensions(&nc);
    let selected:std::collections::BTreeSet<_>=req.select.iter().cloned().collect();
    let mut found=std::collections::BTreeSet::new();let mut wanted=Vec::new();let mut variable_order=Vec::new();
    fs::create_dir_all(&req.output_directory)?;
    for (number,id) in root(&nc).into_iter().enumerate() {
        let name=nc.vars[id].name.clone();
        if !selected.is_empty() && !selected.contains(&name) {continue;}
        found.insert(name.clone());
        variable_order.push(name.clone());
        let (kind,dims,mut shape)=var_info(&nc,id)?; let mut start=vec![0u64;shape.len()];
        if let Some(record)=req.record {if let Some(axis)=dims.iter().position(|d|d=="Time") {
            if record>=shape[axis] {return Err("requested record outside file".into());}
            start[axis]=record as u64;shape[axis]=1;
        }}
        let size=product(&shape)?.checked_mul(dtype(kind)?.1).ok_or("read byte count overflow")?;
        wanted.push(Wanted{id,kind,dims,start,shape,size,filename:req.output_directory.join(format!("var-{number}.raw"))});
    }
    if !selected.is_subset(&found) {return Err(format!("missing requested fields: {:?}",selected.difference(&found).collect::<Vec<_>>()).into());}
    if req.layouts.keys().any(|n| !found.contains(n)) {return Err("missing requested authority layout field".into());}
    let variables=read_variables(&nc,req,&wanted)?;
    let global=&nc.groups[0].attrs;
    let (global_attribute_order,global_attribute_words)=attribute_layout(global)?;
    Ok(json!({"schema":"mpas-native-stream/v1","dimensions":dimensions,"unlimited":unlimited,"global_attrs":get_attrs(global)?,"variables":variables,
        "dimension_order":dimension_order,"variable_order":variable_order,
        "global_attribute_order":global_attribute_order,"global_attribute_words":global_attribute_words}))
}
fn main() {
    let _stamp = std::hint::black_box(GPUWM_BRIDGE_SOURCE_REV_STAMP);
    let outcome=(|| -> Result<()> {
        let args:Vec<_>=std::env::args_os().collect();
        if args.len()==2 && args[1]=="--abi" {println!("mpas-native-stream/v1 raw-primitives native-netcdf read write permute connectivity compression codec-deflate-fast live derive aliases direct rust-netcdf formula");return Ok(());}
        if args.len()!=2 {return Err("usage: rw_mpas_stream REQUEST.json | - | --abi".into());}
        // "-": the request is the first line of standard input (a live write goes on from there).
        let req:Request=if args[1]=="-" {
            let mut line=String::new(); std::io::stdin().read_line(&mut line)?; serde_json::from_str(&line)?
        } else {serde_json::from_slice(&fs::read(&args[1])?)?};
        let response=match req.operation.as_str() {"write"=>write(&req)?,"read"=>read(&req)?,"inspect"=>inspect(&req)?,_=>return Err("unknown operation".into())};
        println!("{}",serde_json::to_string(&response)?);Ok(())
    })();
    if let Err(error)=outcome {eprintln!("rw_mpas_stream: {error}");std::process::exit(1);}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_round_trip_uses_rust_reader_and_preserves_words_and_header() -> Result<()> {
        let base=std::env::var_os("RW_MPAS_STREAM_TEST_DIRECTORY")
            .map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let root=base.join(format!("mpas-stream-roundtrip-{}-{nonce}",std::process::id()));
        fs::create_dir_all(&root)?;
        let words=[0x80000000u32,0x00000001,0x7fc12345,0x3f800000,0xff800000,0x7f7fffff];
        let raw:Vec<u8>=words.iter().flat_map(|v|v.to_ne_bytes()).collect();
        let handoff=root.join("theta.raw");fs::write(&handoff,&raw)?;
        let path=root.join("frame.nc");
        let request:Request=serde_json::from_value(json!({
            "operation":"write","path":path,"format":"pnetcdf","header_alignment":131072,
            "dimensions":{"nCells":3,"nVertLevels":2,"Time":1,"StrLen":64},
            "dimension_order":["nVertLevels","nCells","Time","StrLen"],
            "global_attrs":{"source":"MPAS","sphere_radius":{"dtype":"f4","values":6371220.0}},
            "global_attribute_order":["source","sphere_radius"],
            "variables":[{"name":"theta","dtype":"f4",
                "dimensions":["Time","nCells","nVertLevels"],
                "input_dimensions":["nVertLevels","nCells"],"shape":[2,3],"filename":handoff,
                "attrs":{"units":"K","long_name":"potential temperature"},
                "attribute_order":["units","long_name"]},
                {"name":"xtime","dtype":"S1","dimensions":["Time","StrLen"],
                 "text":["2023-03-31_12:00:00"]}]}))?;
        write(&request)?;
        let inspect_request:Request=serde_json::from_value(json!({"operation":"inspect","path":path}))?;
        let header=inspect(&inspect_request)?;
        assert_eq!(header["dimension_order"],json!(["nVertLevels","nCells","Time","StrLen"]));
        assert_eq!(header["variable_order"],json!(["theta","xtime"]));
        assert!(fs::metadata(&path)?.len()>=131072);
        assert_eq!(header["variables"]["theta"]["attribute_order"],json!(["units","long_name"]));
        assert_eq!(header["global_attribute_words"]["sphere_radius"]["dtype"],"f4");
        let read_request:Request=serde_json::from_value(json!({
            "operation":"read","path":path,"output_directory":root.join("decoded"),"record":0,
            "layouts":{"theta":{"dtype":"f4","dimensions":["nVertLevels","nCells"],
                "expected_dimensions":["Time","nCells","nVertLevels"]}}}))?;
        let decoded=read(&read_request)?;
        assert_eq!(fs::read(decoded["variables"][0]["filename"].as_str().unwrap())?,raw);
        assert_eq!(decoded["variables"][1]["text"],json!(["2023-03-31_12:00:00"]));
        assert_eq!(decoded["variables"][0]["attribute_order"],json!(["units","long_name"]));
        // Keep test processes self-contained. Runtime proofs supply their own
        // scratch root and retain hashes separately before disposing outputs.
        fs::remove_dir_all(&root)?;
        Ok(())
    }

    // sha256 of the files the program of gpuwm-hex 0.7.13, built on netCDF-C 4.9.3, wrote for these requests (fixed and
    // record variables, a widened input, text, a record appended whole, then one past a gap that leaves w to its fill;
    // and a new file whose first record is the third). MPAS and older releases read what they wrote before.
    #[test]
    fn classic_files_are_the_bytes_netcdf_c_wrote() -> Result<()> {
        let base=std::env::var_os("RW_MPAS_STREAM_TEST_DIRECTORY")
            .map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let root=base.join(format!("mpas-stream-classic-{}-{nonce}",std::process::id()));
        fs::create_dir_all(&root)?;
        let (nc,nl)=(2_000usize,5usize);
        let theta:Vec<u8>=(0..nc*nl).flat_map(|i| (280.0f32+i as f32*0.25).to_ne_bytes()).collect();
        let w:Vec<u8>=(0..nc*(nl+1)).flat_map(|i| (i as f32*-0.5).to_ne_bytes()).collect();
        let ids:Vec<u8>=(0..nc as i64).flat_map(|i| (i+1).to_ne_bytes()).collect();
        for (name,bytes) in [("theta",&theta),("w",&w),("ids",&ids)] {fs::write(root.join(format!("{name}.raw")),bytes)?;}
        let request=|path: &Path, format: &str, append: bool, record: usize, with_w: bool| -> Result<Request> {
            let mut variables=vec![
                json!({"name":"xtime","dtype":"S1","dimensions":["Time","StrLen"],"text":["2023-03-31_13:00:00"]}),
                json!({"name":"theta","dtype":"f4","dimensions":["Time","nCells","nVertLevels"],
                    "input_dimensions":["nVertLevels","nCells"],"shape":[nl,nc],"filename":root.join("theta.raw"),
                    "attrs":{"units":"K"},"attribute_order":["units"]}),
                json!({"name":"indexToCellID","dtype":"i4","input_dtype":"i8","dimensions":["nCells"],
                    "input_dimensions":["nCells"],"shape":[nc],"filename":root.join("ids.raw")})];
            if with_w {variables.push(json!({"name":"w","dtype":"f4","dimensions":["Time","nCells","nVertLevelsP1"],
                "input_dimensions":["nCells","nVertLevelsP1"],"shape":[nc,nl+1],"filename":root.join("w.raw")}));}
            Ok(serde_json::from_value(json!({"operation":"write","path":path,"format":format,"header_alignment":131072,
                "dimensions":{"Time":1,"nCells":nc,"nVertLevels":nl,"nVertLevelsP1":nl+1,"StrLen":64},
                "dimension_order":["Time","nCells","nVertLevels","nVertLevelsP1","StrLen"],
                "global_attrs":{"model_name":"mpas","r":{"dtype":"f4","values":6371220.0},"e":""},"global_attribute_order":["model_name","r","e"],
                "variables":variables,"append":append,"record_index":record}))?)
        };
        let hash=|path:&Path| -> Result<String> { use sha2::Digest; Ok(sha2::Sha256::digest(fs::read(path)?).iter().map(|b| format!("{b:02x}")).collect()) };
        for (format,expected) in [("pnetcdf,cdf5",["0a326912768d429099b749b8a90a6ec1b3c51e92e4b0c5c817456a9621b89a96",
                "6778079d193c0093a30012eb796f5b5a7348ce57a1881166a4dc52e23a89daee","26c933d083b1ef900f25691a03f3c0a9f135289ca9bf472248e9f49fce709b55",
                "6838347b6160b479f780795f1cb1e5ef4db363996f0a1ee7329260bc17488ce1"]),
                ("pnetcdf",["570342e7c72737bdea079df1196505dc04428c4f5bb3b401c69f1102911faf31",
                "fc8917ec41474becd0b23daa09409517ba18c8e00a02a72bd485afc11b1689e3","aea499d20256ed5b4369ae65f35b6dd4157685760af684e22f3b2681be6653da",
                "ce4340c6eb9d23cc21081a4259d592770a88ece2073c975b28b4690cf1037371"])] {
            let path=root.join(format!("{}.nc",format.replace(',',"-")));
            write(&request(&path,format,false,0,true)?)?;
            assert_eq!(hash(&path)?,expected[0],"{format}: new file");
            assert!(write(&request(&path,format,false,0,true)?).is_err(),"a file that exists is not written over");
            write(&request(&path,format,true,1,true)?)?;
            assert_eq!(hash(&path)?,expected[1],"{format}: appended record");
            write(&request(&path,format,true,3,false)?)?;
            assert_eq!(hash(&path)?,expected[2],"{format}: a record past a gap");
            fs::remove_file(&path)?;
            write(&request(&path,format,false,2,true)?)?;
            assert_eq!(hash(&path)?,expected[3],"{format}: first record 2");
        }
        fs::remove_dir_all(&root)?;
        Ok(())
    }

    // The program ships as it is built here: its own bytes hold no netCDF-C and no HDF5 (the 0.7.13 program carried both,
    // linked in, where a list of loaded libraries does not show them).
    #[test]
    fn no_c_library_is_named_by_this_source() {
        let source=include_str!("rw_mpas_stream.rs");
        for word in [concat!("nc_","open"),concat!("nc_","create"),concat!("H5","Fopen"),concat!("link(","name")] {
            assert!(!source.contains(word),"{word}");
        }
    }

    // Variables prepare side by side, and a failure is still the serial loop's:
    // the first failing variable in request order, then a repeated name.
    #[test]
    fn side_by_side_prepare_keeps_the_serial_bytes_and_error_order() -> Result<()> {
        let base=std::env::var_os("RW_MPAS_STREAM_TEST_DIRECTORY")
            .map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let root=base.join(format!("mpas-stream-prepare-{}-{nonce}",std::process::id()));
        fs::create_dir_all(&root)?;
        let n=300_000usize;
        let variable=|i: usize, words: usize| -> Result<Value> {
            let bytes:Vec<u8>=(0..words).flat_map(|k| ((k*31+i) as f32).to_ne_bytes()).collect();
            let file=root.join(format!("v{i}.raw")); fs::write(&file,bytes)?;
            Ok(json!({"name":format!("v{i}"),"dtype":"f4","dimensions":["Time","nCells","nVertLevels"],
                "input_dimensions":["nVertLevels","nCells"],"shape":[4,n],"filename":file}))
        };
        let mut variables=Vec::new();
        for i in 0..12 {variables.push(variable(i,4*n)?);}
        let make=|variables: &Vec<Value>| -> Result<Request> {Ok(serde_json::from_value(json!({"operation":"write",
            "path":root.join("unused.nc"),"dimensions":{"Time":1,"nCells":n,"nVertLevels":4},"variables":variables}))?)};
        let req=make(&variables)?;
        let together=prepare_all(&req)?;
        for (v,data) in req.variables.iter().zip(&together) {assert!(prepare(v,&req.dimensions)? == *data);}
        let spilled=prepare_stream(&req,2<<20)?;
        let Prepared::Spool { path, .. } = &spilled else {panic!("large frame must spill")};
        let spill_path=path.clone();
        for (index,data) in together.iter().enumerate() {
            assert_eq!(spilled.get(index)?.as_ref(),bytes(data,data.len()*8));
        }
        drop(spilled);
        assert!(!spill_path.exists());
        // v3 and v9 have the wrong byte count and v10 repeats v2's name: v3 is reported.
        let mut broken=variables.clone();
        broken[3]=variable(3,4*n-1)?; broken[9]=variable(9,4*n-1)?; broken[10]["name"]=json!("v2");
        let serial_error=prepare(&make(&broken)?.variables[3],&req.dimensions).unwrap_err().to_string();
        assert_eq!(prepare_all(&make(&broken)?).unwrap_err().to_string(),serial_error);
        assert_eq!(prepare_stream(&make(&broken)?,2<<20).err().unwrap().to_string(),serial_error);
        broken[3]=variable(3,4*n)?; broken[9]=variable(9,4*n)?;
        assert_eq!(prepare_all(&make(&broken)?).unwrap_err().to_string(),"duplicate variable");
        assert_eq!(prepare_stream(&make(&broken)?,2<<20).err().unwrap().to_string(),"duplicate variable");
        fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn compressed_frame_round_trip_preserves_words_order_and_attributes() -> Result<()> {
        // A history frame written lossless-compressed (hexcore asks for it on history and diagnostics files)
        // reads back through netCDF-C with the uncompressed frame's every word, dimension, variable and attribute.
        // The plain write, the inspects and the reads are netCDF-C (and HDF5 for the packed file): without the
        // lock this test ran beside the other two file tests and the binary died on SIGSEGV or SIGBUS in 3 to 7
        // of 10 parallel runs (the binary itself makes one request per process, on its main thread).
        let base=std::env::var_os("RW_MPAS_STREAM_TEST_DIRECTORY").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let root=base.join(format!("mpas-stream-compressed-{}-{nonce}",std::process::id()));
        fs::create_dir_all(&root)?;
        let (nl,nc)=(55usize,3000usize);
        let words:Vec<u32>=(0..nl*nc).map(|i| match i%7 {0=>0x80000000,1=>0x7fc12345,2=>0x00000001,_=>(i as u32).wrapping_mul(2654435761)}).collect();
        let raw:Vec<u8>=words.iter().flat_map(|v|v.to_ne_bytes()).collect();
        let handoff=root.join("theta.raw");fs::write(&handoff,&raw)?;
        let request=|path:&Path,compression:Value| -> Result<Request> { Ok(serde_json::from_value(json!({
            "operation":"write","path":path,"format":"pnetcdf,cdf5","header_alignment":0,"compression":compression,
            "dimensions":{"nCells":nc,"nVertLevels":nl,"Time":1,"StrLen":64},
            "dimension_order":["nVertLevels","nCells","Time","StrLen"],
            "global_attrs":{"source":"MPAS","sphere_radius":{"dtype":"f4","values":6371220.0},"on_a_sphere":"YES"},
            "global_attribute_order":["source","sphere_radius","on_a_sphere"],
            "variables":[{"name":"theta","dtype":"f4",
                "dimensions":["Time","nCells","nVertLevels"],
                "input_dimensions":["nVertLevels","nCells"],"shape":[nl,nc],"filename":handoff,
                "attrs":{"units":"K","long_name":"potential temperature","_FillValue":-9999.0},
                "attribute_order":["units","long_name","_FillValue"]},
                {"name":"xtime","dtype":"S1","dimensions":["Time","StrLen"],
                 "text":["2023-03-31_12:00:00"]}]}))?) };
        let plain=root.join("plain.nc"); let packed=root.join("packed.nc");
        write(&request(&plain,Value::Null)?)?;
        let response=write(&request(&packed,json!({"level":4}))?)?;
        assert_eq!(response["container"],"netcdf4-classic shuffle+deflate");
        assert!(fs::metadata(&packed)?.len()<fs::metadata(&plain)?.len());
        let header=|path:&Path| -> Result<Value> { inspect(&serde_json::from_value(json!({"operation":"inspect","path":path}))?) };
        let (a,b)=(header(&plain)?,header(&packed)?);
        assert_eq!(b["format"],json!(4), "NC_FORMAT_NETCDF4_CLASSIC");
        for key in ["dimension_order","variable_order","dimensions","unlimited","global_attribute_order","global_attribute_words"] {
            assert_eq!(a[key],b[key],"{key}");
        }
        for key in ["dtype","dimensions","shape","attribute_order","attribute_words"] {
            assert_eq!(a["variables"]["theta"][key],b["variables"]["theta"][key],"theta.{key}");
        }
        let read_back=|path:&Path,name:&str| -> Result<Value> { read(&serde_json::from_value(json!({
            "operation":"read","path":path,"output_directory":root.join(name),"record":0}))?) };
        let (x,y)=(read_back(&plain,"plain")?,read_back(&packed,"packed")?);
        assert_eq!(fs::read(x["variables"][0]["filename"].as_str().unwrap())?,fs::read(y["variables"][0]["filename"].as_str().unwrap())?);
        assert_eq!(y["variables"][1]["text"],json!(["2023-03-31_12:00:00"]));
        // A compressed file is written whole: no append, no record past the first.
        let mut append=request(&packed,json!({"level":4}))?; append.append=true;
        assert!(write(&append).unwrap_err().to_string().contains("compressed write"));
        fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn compressed_frame_straight_from_the_handoff_is_the_spooled_frame_byte_for_byte() -> Result<()> {
        // The direct path (a variable mapped from its handoff file as stored, a permuted one, connectivity, a
        // widened one, text, a scalar) against the spooled path it replaces; more than one spool batch.
        let base=std::env::var_os("RW_MPAS_STREAM_TEST_DIRECTORY").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let root=base.join(format!("mpas-stream-direct-{}-{nonce}",std::process::id()));
        fs::create_dir_all(&root)?;
        let (nl,nc)=(55usize,70_000usize);
        let field=|seed:u32,n:usize| -> Vec<u8> { (0..n).flat_map(|i| match i%11 {0=>0x80000000u32,1=>0x7fc12345,2=>0x00000001,
            _=>(280.0f32+((i as u32).wrapping_mul(2654435761).wrapping_add(seed)%4001) as f32*0.01).to_bits()}.to_ne_bytes()).collect() };
        let put=|name:&str,raw:&[u8]| -> Result<PathBuf> { let p=root.join(name); fs::write(&p,raw)?; Ok(p) };
        let stored=put("theta.raw",&field(1,nc*nl))?;      // (nCells, nVertLevels): as the file stores it
        let turned=put("w.raw",&field(2,nl*nc))?;          // (nVertLevels, nCells): permuted
        let surface=put("ter.raw",&field(3,nc))?;
        let ids:Vec<u8>=(0..nc as i64*2).flat_map(|i| (i%nc as i64).to_ne_bytes()).collect();
        let edges=put("cellsOnEdge.raw",&ids)?;            // int64, zero-based: offset and narrowed
        let scalar=put("isice.raw",&24i32.to_ne_bytes())?;
        let request=|path:&Path| -> Result<Request> { Ok(serde_json::from_value(json!({
            "operation":"write","path":path,"format":"pnetcdf,cdf5","header_alignment":0,"compression":{"level":4},
            "dimensions":{"nCells":nc,"nVertLevels":nl,"TWO":2,"Time":1,"StrLen":64},
            "dimension_order":["nVertLevels","nCells","TWO","Time","StrLen"],
            "global_attrs":{"source":"MPAS","on_a_sphere":"YES"},"global_attribute_order":["source","on_a_sphere"],
            "variables":[
                {"name":"xtime","dtype":"S1","dimensions":["Time","StrLen"],"text":["2026-11-25_13:00:00"]},
                {"name":"theta","dtype":"f4","dimensions":["Time","nCells","nVertLevels"],
                 "input_dimensions":["nCells","nVertLevels"],"shape":[nc,nl],"filename":stored,
                 "attrs":{"units":"K"},"attribute_order":["units"]},
                {"name":"w","dtype":"f4","dimensions":["Time","nCells","nVertLevels"],
                 "input_dimensions":["nVertLevels","nCells"],"shape":[nl,nc],"filename":turned},
                {"name":"ter","dtype":"f4","dimensions":["nCells"],"input_dimensions":["nCells"],"shape":[nc],"filename":surface},
                {"name":"ter8","dtype":"f8","input_dtype":"f4","dimensions":["nCells"],"input_dimensions":["nCells"],"shape":[nc],"filename":surface},
                {"name":"cellsOnEdge","dtype":"i4","input_dtype":"i8","connectivity_offset":1,"dimensions":["nCells","TWO"],
                 "input_dimensions":["nCells","TWO"],"shape":[nc,2],"filename":edges},
                {"name":"isice_lu","dtype":"i4","dimensions":[],"input_dimensions":[],"shape":[],"filename":scalar}]}))?) };
        let direct_request=request(&root.join("direct.nc"))?;
        let level=Compression{level:4,threads:0,codec:None,direct:false,model:None};
        let a=write_compressed(&direct_request,&level,CompressedWords::Direct)?;
        let spooled_request=request(&root.join("spooled.nc"))?;
        let prepared=prepare_stream(&spooled_request,1<<20)?;          // many batches: the spool
        assert!(matches!(prepared,Prepared::Spool{..}));
        let b=write_compressed(&spooled_request,&level,CompressedWords::Prepared(prepared))?;
        let in_memory_request=request(&root.join("memory.nc"))?;
        let prepared=prepare_stream(&in_memory_request,usize::MAX)?;
        let c=write_compressed(&in_memory_request,&level,CompressedWords::Prepared(prepared))?;
        let (x,y,z)=(fs::read(root.join("direct.nc"))?,fs::read(root.join("spooled.nc"))?,fs::read(root.join("memory.nc"))?);
        assert!(x==y,"the direct frame differs from the spooled frame");
        assert!(x==z,"the direct frame differs from the in-memory frame");
        assert_eq!(a["bytes_written"],b["bytes_written"]); assert_eq!(a["file_bytes"],c["file_bytes"]);
        // A repeated name and a short handoff file fail the write, and the file left behind has no root.
        let mut twice=request(&root.join("twice.nc"))?; let again=twice.variables[1].clone(); twice.variables.push(again);
        assert_eq!(write_compressed(&twice,&level,CompressedWords::Direct).unwrap_err().to_string(),"duplicate variable");
        fs::write(&stored,&field(1,nc*nl)[..nc*nl*4-4])?;
        let short=write_compressed(&request(&root.join("short.nc"))?,&level,CompressedWords::Direct).unwrap_err().to_string();
        assert!(short.contains("raw handoff byte count mismatch"),"{short}");
        assert!(!fs::read(root.join("short.nc"))?.starts_with(b"\x89HDF"));
        fs::remove_dir_all(&root)?;
        Ok(())
    }

    /// A live write of fields left level by level, one of them at an offset with a garbage edge, with derived fields
    /// and a second name, is the whole request's file with the derived words formed beforehand.
    #[test]
    fn live_frame_with_derived_fields_is_the_whole_frame() -> Result<()> {
        let root=std::env::temp_dir().join(format!("mpas-stream-live-{}",std::process::id()));
        fs::create_dir_all(&root)?;
        let (cells,edges,levels)=(40_000usize,70_000usize,6usize);
        let save=|name: &str,bytes: Vec<u8>| -> Result<PathBuf> { let p=root.join(name); fs::write(&p,bytes)?; Ok(p) };
        let raw=|v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() };
        let refl:Vec<f32>=(0..levels*cells).map(|i| if i==cells*2+7 {f32::NAN} else {((i*2_654_435_761)%7919) as f32*0.01-35.0}).collect();
        let t2:Vec<f32>=(0..cells).map(|i| 250.0+(i%613) as f32*0.1).collect();
        let ps:Vec<f32>=(0..cells).map(|i| 60_000.0+(i%4001) as f32*10.0).collect();
        let land:Vec<u8>=(0..cells).map(|i| (i%3==0) as u8).collect();
        let wind:Vec<f32>=(0..levels*(edges+1)).map(|i| if i%(edges+1)==edges {f32::NAN} else {i as f32*0.25}).collect();
        let maximum:Vec<f32>=(0..cells).map(|c| if c==7 {f32::NAN} else {(0..levels).map(|l| refl[l*cells+c]).fold(f32::MIN,f32::max)}).collect();
        let theta:Vec<f32>=(0..cells).map(|c| (t2[c] as f64*(1.0e5/ps[c] as f64).powf(287.0/1004.5)) as f32).collect();
        let sst:Vec<f32>=(0..cells).map(|c| if land[c]!=0 {0.0} else {t2[c]}).collect();
        let edge:Vec<f32>=(0..levels).flat_map(|l| wind[l*(edges+1)..l*(edges+1)+edges].to_vec()).collect();
        let mut padded=vec![9u8;640]; padded.extend(raw(&wind)); padded.extend([1,2,3]);
        let refl_file=save("refl.raw",raw(&refl))?; let t2_file=save("t2.raw",raw(&t2))?; let ps_file=save("ps.raw",raw(&ps))?;
        let land_file=save("land.raw",land.clone())?; let wind_file=save("wind.raw",padded)?;
        let head=|path: &Path,live: bool| json!({"operation":"write","path":path,"format":"netcdf4","live":live,
            "compression":{"level":1,"codec":"deflate-fast","direct":true},
            "dimensions":{"Time":1,"StrLen":64,"nCells":cells,"nVertLevels":levels,"nEdges":edges},
            "dimension_order":["Time","StrLen","nCells","nVertLevels","nEdges"],
            "global_attrs":{"schema":"x"},"global_attribute_order":["schema"],
            "variables":[{"name":"xtime","dtype":"S1","dimensions":["Time","StrLen"],"text":["2026-12-27_00:00:00"]}]});
        let surface=|name: &str,file: &Path| json!({"name":name,"dtype":"f4","dimensions":["Time","nCells"],
            "input_dimensions":["nCells"],"shape":[cells],"filename":file,"attrs":{"units":"K"}});
        let column=|name: &str,file: &Path,horizontal: &str,n: usize| json!({"name":name,"dtype":"f4",
            "dimensions":["Time",horizontal,"nVertLevels"],"input_dimensions":["nVertLevels",horizontal],
            "shape":[levels,n],"filename":file,"attrs":{"units":"1"}});
        let derived=|mut v: Value,derive: Value| { v["derive"]=derive; v };
        // Whole, every derived word formed here.
        let whole=root.join("whole.nc");
        let mut request=head(&whole,false);
        let list=request["variables"].as_array_mut().unwrap();
        list.push(column("normal_u",&save("edge.raw",raw(&edge))?,"nEdges",edges));
        list.push(column("refl10cm",&refl_file,"nCells",cells));
        list.push(surface("refl10cm_max",&save("max.raw",raw(&maximum))?));
        list.push(surface("sst",&save("sst.raw",raw(&sst))?));
        list.push(surface("t2",&t2_file));
        list.push(surface("th2m",&save("theta.raw",raw(&theta))?));
        request["aliases"]=json!([["t2m","t2"]]);
        write(&serde_json::from_value(request)?)?;
        // Live, from the words as a forecast holds them.
        let live=root.join("live.nc");
        let mut wind_line=column("normal_u",&wind_file,"nEdges",edges);
        wind_line["offset"]=json!(640); wind_line["stored_shape"]=json!([levels,edges+1]);
        let mut largest=surface("refl10cm_max",&refl_file);
        largest["input_dimensions"]=json!(["nVertLevels","nCells"]); largest["shape"]=json!([levels,cells]);
        let lines=[json!({"variable":wind_line}),json!({"variable":column("refl10cm",&refl_file,"nCells",cells)}),
            json!({"variable":derived(largest,json!({"op":"maximum"}))}),
            json!({"variable":derived(surface("sst",&t2_file),json!({"op":"zero_where","mask":{"filename":land_file,"dtype":"u1"}}))}),
            json!({"variable":surface("t2",&t2_file)}),
            json!({"variable":derived(surface("th2m",&t2_file),json!({"op":"potential_temperature","reference":1.0e5,"kappa":287.0/1004.5,
                "pressure":{"filename":ps_file,"dtype":"f4"}}))}),
            json!({"finish":{"aliases":[["t2m","t2"]]}})];
        let text=|n: usize| lines[..n].iter().map(|l| format!("{l}\n")).collect::<String>();
        let request:Request=serde_json::from_value(head(&live,true))?;
        let compression=request.compression.as_ref().unwrap();
        let mut file=CompressedFile::create(&request,compression)?;
        for v in &request.variables {file.put(v)?;}
        file.follow(text(lines.len()).as_bytes())?;
        let answer=file.finish()?;
        assert_eq!(answer["codec"],"deflate-fast");
        assert!(fs::read(&whole)?==fs::read(&live)?,"the live frame differs from the whole one");
        // A caller that ends early leaves no file a reader opens.
        let mut file=CompressedFile::create(&request,compression)?;
        for v in &request.variables {file.put(v)?;}
        let error=file.follow(text(3).as_bytes()).unwrap_err().to_string();
        assert!(error.contains("finish line"),"{error}");
        file.writer.abort();
        assert!(fs::read(&live)?.iter().take(8).all(|b| *b==0),"an unfinished file has a root");
        fs::remove_dir_all(root)?;Ok(())
    }

    #[test]
    fn explicit_order_rejects_missing_duplicate_or_unknown_metadata() {
        let map=BTreeMap::from([("one".to_owned(),1),("two".to_owned(),2)]);
        for order in [vec!["one"],vec!["one","one"],vec!["one","other"]] {
            assert!(ordered_keys(&map,&order.into_iter().map(str::to_owned).collect::<Vec<_>>()).is_err());
        }
    }
}

#[cfg(test)]
mod tests_permute {
    use super::*;

    // The serial per-word loop this replaced, kept as the referee.
    fn serial(raw: &[u8], out_shape: &[usize], dims: &[&str], in_dims: &[&str], in_shape: &[usize], conv: Conv,
              isz: usize, osz: usize) -> std::result::Result<Vec<u8>,String> {
        let count: usize = out_shape.iter().product();
        let mut target = vec![0u8; count*osz];
        for flat in 0..count {
            let mut residual=flat; let mut coords=vec![0;out_shape.len()];
            for axis in (0..coords.len()).rev() { coords[axis]=residual%out_shape[axis]; residual/=out_shape[axis]; }
            let mut input_index=0;
            for (d,n) in in_dims.iter().zip(in_shape) { input_index=input_index*n+coords[dims.iter().position(|a| a==d).unwrap()]; }
            convert(conv,&raw[input_index*isz..(input_index+1)*isz],&mut target[flat*osz..(flat+1)*osz])?;
        }
        Ok(target)
    }

    fn strides(dims: &[&str], in_dims: &[&str], in_shape: &[usize]) -> Vec<usize> {
        dims.iter().map(|d| in_dims.iter().position(|a| a==d).map(|p| in_shape[p+1..].iter().product()).unwrap_or(0)).collect()
    }

    #[test]
    fn threaded_permutation_matches_the_serial_loop() {
        // (Time, nCells, nVertLevels) from (nVertLevels, nCells), large enough to split over workers.
        let (nl, nc) = (55usize, 40_000usize);
        let raw: Vec<u8> = (0..nl*nc*4).map(|i| (i*2654435761usize >> 7) as u8).collect();
        let dims = ["Time","nCells","nVertLevels"]; let in_dims = ["nVertLevels","nCells"]; let in_shape = [nl,nc];
        let shape = [1,nc,nl];
        let mut fast = vec![0u8; nl*nc*4];
        permute(&raw,&mut fast,&shape,&strides(&dims,&in_dims,&in_shape),4,4,Conv::Copy).unwrap();
        assert_eq!(fast, serial(&raw,&shape,&dims,&in_dims,&in_shape,Conv::Copy,4,4).unwrap());
        // Widening to double, and a scalar.
        let mut wide = vec![0u8; nl*nc*8];
        permute(&raw,&mut wide,&shape,&strides(&dims,&in_dims,&in_shape),4,8,Conv::F32ToF64).unwrap();
        assert_eq!(wide, serial(&raw,&shape,&dims,&in_dims,&in_shape,Conv::F32ToF64,4,8).unwrap());
        let mut one = vec![0u8; 4];
        permute(&raw[..4],&mut one,&[],&[],4,4,Conv::Copy).unwrap();
        assert_eq!(one, raw[..4]);
    }

    #[test]
    fn first_failing_word_in_output_order_is_reported() {
        // Two out-of-range connectivity words; the earlier one in output order names the error.
        let n = 2_000_000usize;
        let mut values = vec![1i64; n]; values[n-10] = i64::MAX; values[1_500_000] = i64::from(i32::MAX);
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let mut out = vec![0u8; n*4];
        let fast = permute(&raw,&mut out,&[n],&[1],8,4,Conv::Connectivity{wide:true,offset:1}).unwrap_err();
        let slow = serial(&raw,&[n],&["nCells"],&["nCells"],&[n],Conv::Connectivity{wide:true,offset:1},8,4).unwrap_err();
        assert_eq!(fast, slow);
    }
}
