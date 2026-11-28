//! `moelith-server` library: OpenAI-compatible HTTP/SSE server (`moelithd`) and C11 FFI exports.

pub mod server;

use core::ffi::c_char;

/// Static NUL-terminated version string exported for `include/moelith/c_api.h`.
static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// C11 ABI export matching `const char *moelith_version_string(void);` in `include/moelith/c_api.h`.
#[unsafe(no_mangle)]
pub extern "C" fn moelith_version_string() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

#[cfg(test)]
mod tests {
    use core::ffi::CStr;

    use moelith_core::VERSION;

    use super::*;

    #[test]
    fn c_api_version_string_matches_workspace_version() {
        // SAFETY: `moelith_version_string` returns a static NUL-terminated ASCII string.
        let s = unsafe { CStr::from_ptr(moelith_version_string()) }
            .to_str()
            .expect("valid UTF-8");
        assert_eq!(s, VERSION);
    }
}
