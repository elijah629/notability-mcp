//! A narrow libplist binding. A borrowed node cannot outlive or mutate its tree.
use anyhow::{Result, ensure};
use std::{
    ffi::{CString, c_char, c_int, c_void},
    marker::PhantomData,
    ptr::{NonNull, null_mut},
    slice, str,
};

type Raw = *mut c_void;

// SAFETY: These signatures match libplist 2.7's public plist.h.
#[link(name = "plist-2.0")]
unsafe extern "C" {
    fn plist_from_bin(data: *const u8, len: u32, out: *mut Raw) -> c_int;
    fn plist_to_bin(node: Raw, out: *mut *mut u8, len: *mut u32) -> c_int;
    fn plist_mem_free(buffer: Raw);
    fn plist_free(node: Raw);
    fn plist_new_dict() -> Raw;
    fn plist_new_array() -> Raw;
    fn plist_new_string(value: *const c_char) -> Raw;
    fn plist_new_int(value: i64) -> Raw;
    fn plist_new_real(value: f64) -> Raw;
    fn plist_new_bool(value: u8) -> Raw;
    fn plist_new_data(value: *const u8, len: u64) -> Raw;
    fn plist_new_uid(value: u64) -> Raw;
    fn plist_get_node_type(node: Raw) -> c_int;
    fn plist_get_int_val(node: Raw, out: *mut i64);
    fn plist_get_real_val(node: Raw, out: *mut f64);
    fn plist_get_bool_val(node: Raw, out: *mut u8);
    fn plist_get_uid_val(node: Raw, out: *mut u64);
    fn plist_get_string_ptr(node: Raw, len: *mut u64) -> *const u8;
    fn plist_get_data_ptr(node: Raw, len: *mut u64) -> *const u8;
    fn plist_dict_get_item(node: Raw, key: *const c_char) -> Raw;
    fn plist_dict_set_item(node: Raw, key: *const c_char, value: Raw);
    fn plist_array_get_item(node: Raw, index: u32) -> Raw;
    fn plist_array_get_size(node: Raw) -> u32;
    fn plist_array_append_item(node: Raw, item: Raw);
}

const BOOLEAN: c_int = 0;
const INTEGER: c_int = 1;
const REAL: c_int = 2;
const STRING: c_int = 3;
const ARRAY: c_int = 4;
const DICTIONARY: c_int = 5;
const DATA: c_int = 7;
const UID: c_int = 9;

pub struct Tree(NonNull<c_void>);

impl Tree {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut node = null_mut();
        // SAFETY: Input lives through the call and node is an initialized out pointer.
        let status = unsafe { plist_from_bin(bytes.as_ptr(), bytes.len().try_into()?, &mut node) };
        ensure!(
            status == 0,
            "libplist could not decode binary plist ({status})"
        );
        Ok(Self::owned(node))
    }

    fn owned(raw: Raw) -> Self {
        Self(NonNull::new(raw).expect("libplist could not allocate a node"))
    }

    pub fn dict() -> Self {
        // SAFETY: Constructor takes no arguments and returns an owned node.
        Self::owned(unsafe { plist_new_dict() })
    }

    pub fn array(items: impl IntoIterator<Item = Self>) -> Self {
        // SAFETY: Constructor takes no arguments and returns an owned node.
        let result = Self::owned(unsafe { plist_new_array() });
        for item in items {
            // SAFETY: result is an array and takes ownership of the detached node.
            unsafe { plist_array_append_item(result.0.as_ptr(), item.0.as_ptr()) };
            std::mem::forget(item);
        }
        result
    }

    pub fn string(value: &str) -> Result<Self> {
        let value = CString::new(value)?;
        // SAFETY: libplist copies the live, NUL-terminated value.
        Ok(Self::owned(unsafe { plist_new_string(value.as_ptr()) }))
    }

    pub fn int(value: i64) -> Self {
        // SAFETY: Scalar constructor returns an owned node.
        Self::owned(unsafe { plist_new_int(value) })
    }

    pub fn real(value: f64) -> Self {
        // SAFETY: Scalar constructor returns an owned node.
        Self::owned(unsafe { plist_new_real(value) })
    }

    pub fn boolean(value: bool) -> Self {
        // SAFETY: Scalar constructor returns an owned node.
        Self::owned(unsafe { plist_new_bool(u8::from(value)) })
    }

    pub fn uid(value: u64) -> Self {
        // SAFETY: Scalar constructor returns an owned node.
        Self::owned(unsafe { plist_new_uid(value) })
    }

    pub fn data(value: &[u8]) -> Self {
        // SAFETY: libplist copies the accessible input bytes.
        Self::owned(unsafe { plist_new_data(value.as_ptr(), value.len() as u64) })
    }

    pub fn insert(&mut self, key: &str, value: Self) {
        let key = CString::new(key).expect("invalid internal plist key");
        assert_eq!(self.root().kind(), DICTIONARY);
        // SAFETY: self is a uniquely borrowed dictionary and takes the detached value.
        unsafe { plist_dict_set_item(self.0.as_ptr(), key.as_ptr(), value.0.as_ptr()) };
        std::mem::forget(value);
    }

    pub fn root(&self) -> Node<'_> {
        Node(self.0, PhantomData)
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut ptr = null_mut();
        let mut len = 0;
        // SAFETY: The tree is live and both output pointers are writable.
        let status = unsafe { plist_to_bin(self.0.as_ptr(), &mut ptr, &mut len) };
        ensure!(
            status == 0 && !ptr.is_null(),
            "libplist could not encode binary plist ({status})"
        );
        // SAFETY: libplist returned len initialized bytes, owned by this call.
        let bytes = unsafe { slice::from_raw_parts(ptr, len as usize) }.to_vec();
        // SAFETY: The buffer was allocated by libplist and has not been freed.
        unsafe { plist_mem_free(ptr.cast()) };
        Ok(bytes)
    }
}

impl Drop for Tree {
    fn drop(&mut self) {
        // SAFETY: The root is owned by this Tree and has not been transferred.
        unsafe { plist_free(self.0.as_ptr()) };
    }
}

#[derive(Clone, Copy)]
pub struct Node<'a>(NonNull<c_void>, PhantomData<&'a Tree>);

impl<'a> Node<'a> {
    fn kind(self) -> c_int {
        // SAFETY: Every Node borrows a live tree.
        unsafe { plist_get_node_type(self.0.as_ptr()) }
    }

    pub fn get(self, key: &str) -> Option<Self> {
        if self.kind() != DICTIONARY {
            return None;
        }
        let key = CString::new(key).ok()?;
        // SAFETY: The dictionary and key are live. The child borrows the same tree.
        let raw = unsafe { plist_dict_get_item(self.0.as_ptr(), key.as_ptr()) };
        NonNull::new(raw).map(|ptr| Self(ptr, PhantomData))
    }

    pub fn at(self, index: u32) -> Option<Self> {
        if self.kind() != ARRAY {
            return None;
        }
        // SAFETY: The live array returns null for out-of-range indices.
        let raw = unsafe { plist_array_get_item(self.0.as_ptr(), index) };
        NonNull::new(raw).map(|ptr| Self(ptr, PhantomData))
    }

    pub fn items(self) -> impl Iterator<Item = Self> {
        let len = if self.kind() == ARRAY {
            // SAFETY: The array is live for the lifetime of this node.
            unsafe { plist_array_get_size(self.0.as_ptr()) }
        } else {
            0
        };
        (0..len).filter_map(move |i| self.at(i))
    }

    pub fn uid(self) -> Option<u64> {
        if self.kind() != UID {
            return None;
        }
        let mut result = 0;
        // SAFETY: The node has type UID and the output is writable.
        unsafe { plist_get_uid_val(self.0.as_ptr(), &mut result) };
        Some(result)
    }

    pub fn int(self) -> Option<i64> {
        if self.kind() != INTEGER {
            return None;
        }
        let mut result = 0;
        // SAFETY: The node has type INTEGER and the output is writable.
        unsafe { plist_get_int_val(self.0.as_ptr(), &mut result) };
        Some(result)
    }

    pub fn real(self) -> Option<f64> {
        if self.kind() != REAL {
            return self.int().map(|v| v as f64);
        }
        let mut result = 0.0;
        // SAFETY: The node has type REAL and the output is writable.
        unsafe { plist_get_real_val(self.0.as_ptr(), &mut result) };
        Some(result)
    }

    pub fn boolean(self) -> Option<bool> {
        if self.kind() != BOOLEAN {
            return None;
        }
        let mut result = 0;
        // SAFETY: The node has type BOOLEAN and the output is writable.
        unsafe { plist_get_bool_val(self.0.as_ptr(), &mut result) };
        Some(result != 0)
    }

    pub fn data(self) -> Option<&'a [u8]> {
        if self.kind() != DATA {
            return None;
        }
        let mut len = 0;
        // SAFETY: The typed getter returns a pointer into the live immutable tree.
        let ptr = unsafe { plist_get_data_ptr(self.0.as_ptr(), &mut len) };
        if len == 0 {
            return Some(&[]);
        }
        // SAFETY: ptr and len came from the immutable node above.
        unsafe { self.buffer(ptr, len) }
    }

    pub fn string(self) -> Option<&'a str> {
        if self.kind() != STRING {
            return None;
        }
        let mut len = 0;
        // SAFETY: The typed getter returns a pointer into the live immutable tree.
        let ptr = unsafe { plist_get_string_ptr(self.0.as_ptr(), &mut len) };
        if len == 0 {
            return Some("");
        }
        // SAFETY: ptr and len came from the immutable node above.
        str::from_utf8(unsafe { self.buffer(ptr, len) }?).ok()
    }

    /// The buffer must belong to this node and contain len initialized bytes.
    unsafe fn buffer(self, ptr: *const u8, len: u64) -> Option<&'a [u8]> {
        let len = usize::try_from(len).ok()?;
        if ptr.is_null() || len > isize::MAX as usize {
            return None;
        }
        // SAFETY: The caller established the buffer validity and tree lifetime.
        Some(unsafe { slice::from_raw_parts(ptr, len) })
    }
}
