//! Buffer de pesos `WeightBuf<T>` com suporte a memória alocada (`Owned`) ou
//! leitura zero-copy via `mmap` (`Mapped`), mantendo `ns-llm` 100% livre de `unsafe`.

use std::fmt;
use std::fs::File;
use std::marker::PhantomData;
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::Q4Block;

mod sealed {
    pub trait Sealed {}
    impl Sealed for i8 {}
    impl Sealed for f32 {}
    impl Sealed for crate::Q4Block {}
}

/// Tipos triviais sem padding cujo layout em disco `.nsq4` é idêntico ao da RAM (LE).
///
/// # Safety
/// Implementado apenas para `i8`, `f32` e `Q4Block` (todos `Copy`, sem padding e com todo padrão de bits válido).
pub unsafe trait PodWeight: Copy + Send + Sync + 'static + sealed::Sealed {}
unsafe impl PodWeight for i8 {}
unsafe impl PodWeight for f32 {}
unsafe impl PodWeight for Q4Block {}

/// Visão crua de bytes para qualquer slice de `PodWeight` sem cópia intermediária.
#[inline]
#[must_use]
pub fn slice_as_bytes<T: PodWeight>(slice: &[T]) -> &[u8] {
    let byte_len = std::mem::size_of_val(slice);
    // SAFETY: `T: PodWeight` é `Copy`, sem padding e todo byte está inicializado.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) }
}

/// Arquivo mapeado em modo somente-leitura via `mmap`, compartilhado por `Arc`.
#[derive(Clone)]
pub struct MappedFile {
    mmap: Arc<Mmap>,
}

impl fmt::Debug for MappedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MappedFile(len={})", self.mmap.len())
    }
}

impl MappedFile {
    /// Abre e mapeia um arquivo em modo somente-leitura.
    ///
    /// # Errors
    /// Retorna `std::io::Error` se o arquivo não puder ser aberto ou mapeado.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: mapeamento read-only sobre arquivo imutável durante a vida do modelo.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self {
            mmap: Arc::new(mmap),
        })
    }

    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }

    /// Cria um `WeightBuf<T>` zero-copy sobre `self`, validando limites, múltiplo de tamanho e alinhamento.
    ///
    /// # Errors
    /// Retorna mensagem de erro se o range for inválido ou desalinhado.
    pub fn map_buf<T: PodWeight>(
        &self,
        offset: usize,
        byte_len: usize,
    ) -> Result<WeightBuf<T>, String> {
        if !cfg!(target_endian = "little") {
            return Err("nsq4 requires a little-endian host".to_owned());
        }
        let elem_size = std::mem::size_of::<T>();
        let elem_align = std::mem::align_of::<T>();
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| "nsq4 tensor offset overflow".to_owned())?;
        if end > self.mmap.len() {
            return Err(format!(
                "nsq4 tensor range [{offset}..{end}] exceeds file length {}",
                self.mmap.len()
            ));
        }
        if !byte_len.is_multiple_of(elem_size) {
            return Err(format!(
                "nsq4 tensor byte_len {byte_len} is not a multiple of {elem_size}"
            ));
        }
        let addr = (self.mmap.as_ptr() as usize).wrapping_add(offset);
        if !addr.is_multiple_of(elem_align) {
            return Err(format!(
                "nsq4 tensor at offset {offset} is not aligned to {elem_align} bytes"
            ));
        }
        Ok(WeightBuf::Mapped {
            file: self.clone(),
            offset,
            len: byte_len / elem_size,
            _marker: PhantomData,
        })
    }
}

/// Buffer de pesos que suporta alocação normal (`Owned`) ou leitura zero-copy via `mmap` (`Mapped`).
pub enum WeightBuf<T: PodWeight> {
    Owned(Box<[T]>),
    Mapped {
        file: MappedFile,
        offset: usize,
        len: usize,
        _marker: PhantomData<T>,
    },
}

impl<T: PodWeight> Clone for WeightBuf<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Owned(b) => Self::Owned(b.clone()),
            Self::Mapped {
                file, offset, len, ..
            } => Self::Mapped {
                file: file.clone(),
                offset: *offset,
                len: *len,
                _marker: PhantomData,
            },
        }
    }
}

impl<T: PodWeight> fmt::Debug for WeightBuf<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Owned(b) => write!(f, "WeightBuf::Owned(len={})", b.len()),
            Self::Mapped { offset, len, .. } => {
                write!(f, "WeightBuf::Mapped(offset={offset}, len={len})")
            }
        }
    }
}

impl<T: PodWeight> From<Vec<T>> for WeightBuf<T> {
    fn from(v: Vec<T>) -> Self {
        Self::Owned(v.into_boxed_slice())
    }
}

impl<T: PodWeight> From<Box<[T]>> for WeightBuf<T> {
    fn from(b: Box<[T]>) -> Self {
        Self::Owned(b)
    }
}

impl<T: PodWeight> WeightBuf<T> {
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(b) => b.len(),
            Self::Mapped { len, .. } => *len,
        }
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Owned(b) => b,
            Self::Mapped {
                file, offset, len, ..
            } => {
                // SAFETY: limites, alinhamento e tipo `PodWeight` foram validados em `MappedFile::map_buf`.
                unsafe {
                    let ptr = file.mmap.as_ptr().add(*offset).cast::<T>();
                    std::slice::from_raw_parts(ptr, *len)
                }
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn as_raw_bytes(&self) -> &[u8] {
        slice_as_bytes(self.as_slice())
    }
}

impl<T: PodWeight> Deref for WeightBuf<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: PodWeight> AsRef<[T]> for WeightBuf<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}
