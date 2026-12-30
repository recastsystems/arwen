//! The sea floor under one grid, from a server that cuts boxes out of the same global field: the second address where
//! the server of the whole file does not answer.
//!
//! The source row (`region`) names the server, its cells to a degree, and the boxes where its field is another one
//! (`differs_in`: under the ice of Greenland and Antarctica it holds the ice surface, not the bed). A grid that touches
//! such a box is not served from here. Everywhere else the two fields were the same numbers in every cell compared.
use crate::{Result,text,arrays,grid::{self,Grid},download::Address};
use netcdf_writer::{AttrValue,NcFormat,NcType,NcWriter,Schema,VarData};
use rayon::prelude::*;
use serde_json::{Value,json};
use std::{fs,path::{Path,PathBuf}};

/// The bytes asked for in one request.
const PIECE:i64=8*1024*1024;

/// Whole degrees around a grid; `west` is in -180..180 and `east` may lie past 180.
#[derive(Debug,PartialEq,Clone,Copy)]
struct Area{south:i64,north:i64,west:i64,east:i64}
impl Area{
    /// None for a grid all around the globe.
    fn of(lat:&[f32],lon:&[f32])->Option<Area>{
        // The value between two cells is read from both, so the box reaches past the grid.
        const PAST:f64=0.1;
        let(west,span)=grid::arc(lon)?;let(west,span)=(west as f64,span as f64);
        let(low,high)=lat.iter().fold((f64::INFINITY,f64::NEG_INFINITY),|(a,b),&v|(a.min(v as f64),b.max(v as f64)));
        let turn=if west>=180.{360.}else{0.};
        let area=Area{south:(low-PAST).floor().max(-90.) as i64,north:(high+PAST).ceil().min(90.) as i64,
            west:(west-turn-PAST).floor() as i64,east:(west-turn+span+PAST).ceil() as i64};
        (area.east-area.west<360).then_some(area)
    }
    fn meets(&self,south:i64,north:i64,west:i64,east:i64)->bool{
        self.south<north&&south<self.north&&(-1..=1).any(|turn|self.west+360*turn<east&&west<self.east+360*turn)
    }
}

/// One request: rows and columns of the server's cells, ends included; `turns` times 360 degrees lead back to the grid.
#[derive(Debug,PartialEq,Clone,Copy)]
struct Piece{south:i64,north:i64,west:i64,east:i64,turns:i64}
fn pieces(area:&Area,per:i64,first:i64)->Vec<Piece>{
    let(begin,end,turn)=((area.west-first)*per,(area.east-first)*per,360*per);
    let rows=(PIECE/4/(end-begin)).max(1);
    let mut out=Vec::new();let mut south=(area.south+90)*per;let top=(area.north+90)*per;
    while south<top{let north=(south+rows).min(top);let mut west=begin;
        while west<end{let turns=west.div_euclid(turn);let east=((turns+1)*turn).min(end);
            out.push(Piece{south,north:north-1,west:west-turns*turn,east:east-1-turns*turn,turns});west=east;}
        south=north;}
    out
}

fn target(row:&Value,area:&Area,folder:&Path)->Result<PathBuf>{
    let mut name=text(row,"path")?.to_string();
    for(key,value) in [("{south}",area.south),("{north}",area.north),("{west}",area.west),("{east}",area.east)]{name=name.replace(key,&value.to_string());}
    Ok(folder.join(name))
}
fn receipt(path:&Path)->PathBuf{path.with_extension("nc.receipt.json")}
/// The box of this grid where an earlier run has fetched it.
pub fn kept(row:&Value,g:&Grid,folder:&Path)->Option<PathBuf>{
    let path=target(row,&Area::of(&g.lat,&g.lon)?,folder).ok()?;
    let known:Value=serde_json::from_slice(&fs::read(receipt(&path)).ok()?).ok()?;
    (known["sha256"].as_str()?==arrays::sha(&path).ok()?).then_some(path)
}

/// The box of this grid from the second address, written as the whole file is: `lat`, `lon` and `z`, the bed in metres.
pub fn fetch(row:&Value,g:&Grid,folder:&Path,name:&str,whole_bytes:Option<u64>)->Result<PathBuf>{
    let whole=|key:&str|row[key].as_i64().ok_or_else(||format!("missing number {key}"));
    let(per,first)=(whole("cells_per_degree")?,whole("first_longitude")?);
    let area=Area::of(&g.lat,&g.lon).ok_or("serves no grid around the whole globe")?;
    for b in row["differs_in"].as_array().ok_or("missing list differs_in")?{
        let edge=|i:usize|b[i].as_i64().ok_or("differs_in holds south, north, west and east in whole degrees");
        if area.meets(edge(0)?,edge(1)?,edge(2)?,edge(3)?){return Err("holds the ice surface here, not the ground under it".into());}
    }
    let(nx,ny)=((area.east-area.west)*per,(area.north-area.south)*per);
    let bytes=(nx*ny*4) as u64;
    if whole_bytes.is_some_and(|n|bytes>n){return Err("serves no grid this wide".into());}
    let path=target(row,&area,folder)?;let template=text(row,"url")?;
    let address=Address::new(template,Some(name),Some(bytes),row);
    let all=pieces(&area,per,first);
    let fetched:Vec<(Vec<f64>,Vec<f32>)>=all.par_iter().enumerate().map(|(k,p)|->Result<_>{
        let mut url=template.to_string();
        for(key,value) in [("{south}",p.south),("{north}",p.north),("{west}",p.west),("{east}",p.east)]{url=url.replace(key,&value.to_string());}
        let part=path.with_extension(format!("piece-{k}"));
        address.part(&url,&part,None,None)?;
        let read=read(&part,p,per,first,row);fs::remove_file(&part)?;read
    }).collect::<Result<_>>()?;
    // The longitudes in the very numbers of the whole file: with 360 added by the server and taken off again they are
    // off in the last digit, and so is the depth of a few cells.
    let lon:Vec<f64>=(0..nx).map(|k|-180.+(((area.west+180)*per+k) as f64+0.5)*(1./per as f64)).collect();
    let(mut lat,mut z)=(vec![0.;ny as usize],vec![0f32;(nx*ny) as usize]);
    for(p,(rows,values)) in all.iter().zip(&fetched){
        let y0=(p.south-(area.south+90)*per) as usize;let x0=(p.west+p.turns*360*per-(area.west-first)*per) as usize;
        lat[y0..y0+rows.len()].copy_from_slice(rows);
        for(k,line) in values.chunks_exact((p.east-p.west+1) as usize).enumerate(){let at=(y0+k)*nx as usize+x0;z[at..at+line.len()].copy_from_slice(line);}
    }
    let partial=path.with_extension("download-partial");
    let mut schema=Schema::new(NcFormat::Offset64);let y=schema.def_dim("lat",lat.len(),false)?;let x=schema.def_dim("lon",lon.len(),false)?;
    let(la,lo,el)=(schema.def_var("lat",NcType::Double,&[y])?,schema.def_var("lon",NcType::Double,&[x])?,schema.def_var("z",NcType::Float,&[y,x])?);
    schema.put_var_attr(la,"units",AttrValue::Text("degrees_north".into()))?;schema.put_var_attr(lo,"units",AttrValue::Text("degrees_east".into()))?;
    schema.put_var_attr(el,"units",AttrValue::Text("m".into()))?;schema.put_global_attr("source",AttrValue::Text(text(row,"attribution")?.into()))?;
    let mut writer=NcWriter::create(&partial,schema)?;
    writer.write_var(la,VarData::F64(&lat))?;writer.write_var(lo,VarData::F64(&lon))?;writer.write_var(el,VarData::F32(&z))?;writer.finish()?;
    let known=json!({"url":template,"box_degrees":{"south":area.south,"north":area.north,"west":area.west,"east":area.east},"requests":all.len(),
        "bytes":fs::metadata(&partial)?.len(),"sha256":arrays::sha(&partial)?,"licence":row["licence"],"attribution":row["attribution"]});
    fs::rename(&partial,&path)?;fs::write(receipt(&path),serde_json::to_vec_pretty(&known)?)?;Ok(path)
}
/// A piece as sent, its latitudes and its heights: its cells have to be the ones asked for.
fn read(path:&Path,p:&Piece,per:i64,first:i64,row:&Value)->Result<(Vec<f64>,Vec<f32>)>{
    let name=|key:&str,usual:&'static str|row[key].as_str().unwrap_or(usual).to_string();
    let(lat,lon)=(arrays::read_nc(path,&name("latitude","latitude"))?,arrays::read_nc(path,&name("longitude","longitude"))?);
    let z:Vec<f32>=arrays::read_nc(path,&name("elevation","z"))?.into_iter().map(|v|v as f32).collect();
    let on=|axis:&[f64],from:i64,to:i64,origin:i64|axis.len() as i64==to-from+1&&axis.iter().zip(from..).all(|(v,k)|(v-(origin as f64+(k as f64+0.5)/per as f64)).abs()<1e-6);
    if !on(&lat,p.south,p.north,-90)||!on(&lon,p.west,p.east,first)||z.len()!=lat.len()*lon.len(){return Err("sent other cells than those asked for".into());}
    Ok((lat,z))
}

#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn the_box_is_whole_degrees_around_the_grid(){
        assert_eq!(Area::of(&[20.5,31.95],&[-97.2,-80.05]),Some(Area{south:20,north:33,west:-98,east:-79}));
        // Across the date line, and across Greenwich.
        assert_eq!(Area::of(&[-18.,-12.],&[177.,-175.]),Some(Area{south:-19,north:-11,west:176,east:186}));
        assert_eq!(Area::of(&[50.,60.],&[-3.5,8.5]),Some(Area{south:49,north:61,west:-4,east:9}));
        // Around the globe there is no box.
        let around:Vec<f32>=(0..360).map(|v|v as f32).collect();
        assert_eq!(Area::of(&[0.,1.],&around),None);
    }
    #[test]
    fn a_box_that_touches_the_ice_is_known_on_either_side_of_the_date_line(){
        let area=Area{south:59,north:63,west:-50,east:-40};
        assert!(area.meets(57,66,-61,-24));assert!(!area.meets(63,66,-61,-24));assert!(!area.meets(57,66,-40,-24));
        assert!(Area{south:-70,north:-62,west:170,east:190}.meets(-90,-59,-180,180));
        assert!(Area{south:0,north:1,west:170,east:190}.meets(0,1,-175,-172));
    }
    /// Every cell of the box is in one piece, once, and no request reaches past the end of the server's row.
    #[test]
    fn the_pieces_are_the_box(){
        for (area,first) in [(Area{south:49,north:61,west:-4,east:9},0),(Area{south:-19,north:-11,west:176,east:186},0),
            (Area{south:-19,north:-11,west:176,east:186},-180),(Area{south:0,north:60,west:-170,east:-20},0)]{
            let(per,mut cells)=(6,std::collections::HashSet::new());
            for p in pieces(&area,per,first){
                assert!(0<=p.west&&p.west<=p.east&&p.east<360*per&&(p.north-p.south+1)*(p.east-p.west+1)*4<=PIECE);
                for y in p.south..=p.north{for x in p.west..=p.east{assert!(cells.insert((y,x+360*per*p.turns)));}}
            }
            assert_eq!(cells.len() as i64,(area.north-area.south)*(area.east-area.west)*per*per);
            assert_eq!(cells.iter().map(|c|c.1).min(),Some((area.west-first)*per));
            assert_eq!(cells.iter().map(|c|c.1).max(),Some((area.east-first)*per-1));
        }
    }
}
