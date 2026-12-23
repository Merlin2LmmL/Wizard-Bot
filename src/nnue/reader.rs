//! Reading the network file: little endian numbers, raw or packed as LEB128.

const PACKED: &[u8] = b"COMPRESSED_LEB128";

pub struct Reader<'a> {
    left: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Reader { left: bytes }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.left.len() {
            return Err("network file ends early".to_string());
        }
        let (taken, left) = self.left.split_at(n);
        self.left = left;
        Ok(taken)
    }

    pub fn expect(&mut self, bytes: &[u8], otherwise: &str) -> Result<(), String> {
        if self.take(bytes.len())? != bytes {
            return Err(otherwise.to_string());
        }
        Ok(())
    }

    pub fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn i32(&mut self) -> Result<i32, String> {
        self.u32().map(|v| v as i32)
    }

    pub fn raw(&mut self, out: &mut [i8]) -> Result<(), String> {
        let bytes = self.take(out.len())?;
        for (to, &from) in out.iter_mut().zip(bytes) {
            *to = from as i8;
        }
        Ok(())
    }

    pub fn shorts(&mut self, out: &mut [i16]) -> Result<(), String> {
        let bytes = self.take(2 * out.len())?;
        for (to, from) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            *to = i16::from_le_bytes([from[0], from[1]]);
        }
        Ok(())
    }

    /// A packed tensor that has to fill `out` exactly.
    pub fn packed<T: TryFrom<i32>>(&mut self, out: &mut [T]) -> Result<(), String> {
        self.expect(PACKED, "expected packed numbers in the network file")?;
        let length = self.u32()? as usize;
        let mut bytes = self.take(length)?.iter();
        for to in out {
            let mut value = 0i32;
            let mut shift = 0;
            loop {
                let byte = *bytes.next().ok_or("packed numbers end early")?;
                value |= ((byte & 0x7F) as i32) << shift;
                shift += 7;
                if byte & 0x80 == 0 {
                    // the last byte carries the sign
                    if shift < 32 {
                        value = value << (32 - shift) >> (32 - shift);
                    }
                    break;
                }
                if shift >= 32 {
                    return Err("packed number too long".to_string());
                }
            }
            *to = T::try_from(value).map_err(|_| "packed number out of range")?;
        }
        match bytes.next() {
            None => Ok(()),
            Some(_) => Err("packed numbers left over".to_string()),
        }
    }

    pub fn finish(self) -> Result<(), String> {
        if self.left.is_empty() {
            Ok(())
        } else {
            Err(format!("{} bytes left over in the network file", self.left.len()))
        }
    }
}
