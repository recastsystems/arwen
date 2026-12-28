//! Values and attributes as a caller that computes takes them: any stored number as binary64, a text as a `String`.

use super::{AttrValue, NcFile, ReadError, Result, SlabRequest, StoredType, Var};
use crate::types::NcType;

/// Native words of type `ty` as binary64 (a 64-bit integer rounds to nearest).
pub fn widen(ty: NcType, raw: &[u8]) -> Vec<f64> {
    macro_rules! of {
        ($t:ty, $n:literal) => {
            raw.chunks_exact($n).map(|b| <$t>::from_ne_bytes(b.try_into().unwrap()) as f64).collect()
        };
    }
    match ty {
        NcType::Float => of!(f32, 4),
        NcType::Double => of!(f64, 8),
        NcType::Int => of!(i32, 4),
        NcType::UInt => of!(u32, 4),
        NcType::Short => of!(i16, 2),
        NcType::UShort => of!(u16, 2),
        NcType::Int64 => of!(i64, 8),
        NcType::UInt64 => of!(u64, 8),
        NcType::Byte => of!(i8, 1),
        NcType::UByte | NcType::Char => raw.iter().map(|&b| b as f64).collect(),
    }
}

impl AttrValue {
    /// The numbers it holds; `None` for a text.
    pub fn numbers(&self) -> Option<Vec<f64>> {
        match self {
            AttrValue::Numbers(ty, raw) => Some(widen(*ty, raw)),
            _ => None,
        }
    }

    /// The text it holds; `None` for numbers and for bytes that are not UTF-8.
    pub fn text(&self) -> Option<String> {
        match self {
            AttrValue::Chars(raw) => String::from_utf8(raw.clone()).ok(),
            AttrValue::Strings(all) if all.len() == 1 => String::from_utf8(all[0].clone()).ok(),
            _ => None,
        }
    }
}

impl Var {
    pub fn attr(&self, name: &str) -> Option<&AttrValue> {
        self.attrs.iter().find(|a| a.name == name).map(|a| &a.value)
    }
}

impl NcFile {
    pub fn global(&self, name: &str) -> Option<&AttrValue> {
        self.groups[0].attrs.iter().find(|a| a.name == name).map(|a| &a.value)
    }

    /// The names of a variable's dimensions.
    pub fn dim_names(&self, var: &Var) -> Vec<&str> {
        var.dims.iter().map(|&d| self.dims[d].name.as_str()).collect()
    }

    /// One block of a variable, in the type that stores it and the machine's own byte order.
    pub fn block(&self, var: usize, start: &[u64], count: &[u64]) -> Result<(NcType, Vec<u8>)> {
        let v = &self.vars[var];
        let StoredType::Plain(ty) = v.ty else {
            return Err(ReadError::Usage(format!("{}: variable {} is not numbers", self.name(), v.name)));
        };
        let words = count.iter().try_fold(1u64, |n, &c| n.checked_mul(c)).filter(|&n| n <= v.elements()).ok_or_else(|| {
            ReadError::Usage(format!("{}: variable {} is smaller than that", self.name(), v.name))
        })?;
        let mut raw = vec![0u8; words as usize * ty.size()];
        self.read(&mut [SlabRequest { var, start, count, stride: &vec![1; start.len()], out: &mut raw }], 0)?;
        Ok((ty, raw))
    }

    /// One block of a variable as binary64; a text variable is refused.
    pub fn numbers(&self, var: usize, start: &[u64], count: &[u64]) -> Result<Vec<f64>> {
        let (ty, raw) = self.block(var, start, count)?;
        if ty == NcType::Char {
            return Err(ReadError::Usage(format!("{}: variable {} is text, not numbers", self.name(), self.vars[var].name)));
        }
        Ok(widen(ty, &raw))
    }
}
