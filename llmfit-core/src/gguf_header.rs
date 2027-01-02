//! Expert counts from the header of a GGUF file on HuggingFace.
//!
//! The catalog updater uses this as the last resort for a GGUF-only repo
//! whose expert layout is in no `config.json` it can reach: a gated base
//! model, no `base_model` in the model card, or a merge of several bases.
//! Every MoE GGUF that llama.cpp writes declares `<arch>.expert_count` and
//! `<arch>.expert_used_count` in its key/value metadata.
//!
//! Only the start of the file is read, with HTTP range requests. llama.cpp
//! writes the architecture keys before the tokenizer arrays, so the first
//! read is usually enough; the reader grows the range when a file puts them
//! later, up to a fixed cap.

use std::io::Read;
use std::time::Duration;

/// First range read. Large enough for the architecture keys of every GGUF
/// tested, small enough to keep the updater cheap.
const FIRST_READ: u64 = 256 * 1024;
/// Never read more of a file than this, however the header is laid out.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
/// More key/value pairs than any real GGUF has; a larger count is corrupt.
const MAX_KV_COUNT: u64 = 1 << 20;
/// Keys are short dotted names; a longer one is corrupt.
const MAX_KEY_LEN: u64 = 1024;
/// Arrays of arrays are rare; deeper nesting is treated as corrupt.
const MAX_ARRAY_DEPTH: u32 = 4;

// GGUF value types that are not fixed-size (see `fixed_size` for the rest:
// 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 10 u64, 11 i64,
// 12 f64).
const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;

/// The expert layout a GGUF header declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExpertCounts {
    /// `<arch>.expert_count`: experts per MoE layer.
    pub experts: u32,
    /// `<arch>.expert_used_count`: experts routed per token.
    pub used: u32,
}

/// Outcome of scanning the bytes read so far.
#[derive(Debug, PartialEq, Eq)]
enum HeaderScan {
    /// The header was read far enough: the counts, or `None` for a header
    /// without them (a dense model).
    Done(Option<ExpertCounts>),
    /// The bytes ended before the scan was done.
    NeedMore,
    /// Not a GGUF v2/v3 file, or a malformed header.
    Invalid,
}

enum Stop {
    NeedMore,
    Invalid,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8], Stop> {
        // A field that ends past the cap can never be read: stop now instead
        // of fetching up to the cap first.
        if (self.pos as u64)
            .checked_add(n)
            .is_none_or(|end| end > MAX_HEADER_BYTES)
        {
            return Err(Stop::Invalid);
        }
        let n = usize::try_from(n).map_err(|_| Stop::Invalid)?;
        let end = self.pos.checked_add(n).ok_or(Stop::Invalid)?;
        let bytes = self.buf.get(self.pos..end).ok_or(Stop::NeedMore)?;
        self.pos = end;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, Stop> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, Stop> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    fn string(&mut self, max_len: u64) -> Result<&'a [u8], Stop> {
        let len = self.u64()?;
        if len > max_len {
            return Err(Stop::Invalid);
        }
        self.take(len)
    }

    /// An integer value of any GGUF integer type; `None` for a negative one.
    fn integer(&mut self, value_type: u32) -> Result<Option<u64>, Stop> {
        Ok(match value_type {
            0 => Some(u64::from(self.take(1)?[0])),
            1 => u64::try_from(self.take(1)?[0] as i8).ok(),
            2 => {
                let b = self.take(2)?;
                Some(u64::from(u16::from_le_bytes([b[0], b[1]])))
            }
            3 => {
                let b = self.take(2)?;
                u64::try_from(i16::from_le_bytes([b[0], b[1]])).ok()
            }
            4 => Some(u64::from(self.u32()?)),
            5 => u64::try_from(self.u32()? as i32).ok(),
            10 => Some(self.u64()?),
            11 => u64::try_from(self.u64()? as i64).ok(),
            _ => return Err(Stop::Invalid),
        })
    }

    /// Skip one value of the given GGUF type without keeping it.
    fn skip_value(&mut self, value_type: u32, depth: u32) -> Result<(), Stop> {
        match value_type {
            TYPE_STRING => {
                let len = self.u64()?;
                self.take(len)?;
            }
            TYPE_ARRAY => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(Stop::Invalid);
                }
                let item_type = self.u32()?;
                let count = self.u64()?;
                if let Some(size) = fixed_size(item_type) {
                    self.take(count.checked_mul(size).ok_or(Stop::Invalid)?)?;
                } else if !matches!(item_type, TYPE_STRING | TYPE_ARRAY) {
                    return Err(Stop::Invalid);
                } else {
                    for _ in 0..count {
                        self.skip_value(item_type, depth + 1)?;
                    }
                }
            }
            t => {
                self.take(fixed_size(t).ok_or(Stop::Invalid)?)?;
            }
        }
        Ok(())
    }
}

/// Byte size of a fixed-size GGUF value type.
fn fixed_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// GGUF integer value types (u8 through i32, u64, i64).
fn is_integer(value_type: u32) -> bool {
    matches!(value_type, 0..=5 | 10 | 11)
}

/// Scan the key/value metadata at the start of a GGUF file for
/// `general.architecture` and its two expert counts.
fn scan_expert_counts(buf: &[u8]) -> HeaderScan {
    match scan(buf) {
        Ok(found) => HeaderScan::Done(found),
        Err(Stop::NeedMore) => HeaderScan::NeedMore,
        Err(Stop::Invalid) => HeaderScan::Invalid,
    }
}

fn scan(buf: &[u8]) -> Result<Option<ExpertCounts>, Stop> {
    let mut c = Cursor { buf, pos: 0 };
    if c.take(4)? != b"GGUF" {
        return Err(Stop::Invalid);
    }
    // v1 used 32-bit counts and lengths; llama.cpp has not written it since 2023.
    if !matches!(c.u32()?, 2 | 3) {
        return Err(Stop::Invalid);
    }
    let _tensor_count = c.u64()?;
    let kv_count = c.u64()?;
    if kv_count > MAX_KV_COUNT {
        return Err(Stop::Invalid);
    }

    let mut arch: Option<&[u8]> = None;
    // (architecture prefix, count name, value) for count keys that come
    // before `general.architecture`; matched once the architecture is known.
    let mut early: Vec<(&[u8], &[u8], u64)> = Vec::new();
    let (mut experts, mut used) = (None, None);
    for _ in 0..kv_count {
        let key = c.string(MAX_KEY_LEN)?;
        let value_type = c.u32()?;
        if key == b"general.architecture" && value_type == TYPE_STRING {
            let a = c.string(MAX_KEY_LEN)?;
            arch = Some(a);
            for (prefix, name, v) in early.drain(..) {
                if prefix == a {
                    record(name, v, &mut experts, &mut used);
                }
            }
        } else if let Some((prefix, name)) = count_key(key).filter(|_| is_integer(value_type)) {
            let Some(v) = c.integer(value_type)? else {
                continue;
            };
            match arch {
                Some(a) if prefix == a => record(name, v, &mut experts, &mut used),
                Some(_) => {}
                None => early.push((prefix, name, v)),
            }
        } else {
            c.skip_value(value_type, 0)?;
        }
        if let (Some(e), Some(u)) = (experts, used) {
            return Ok(valid_counts(e, u));
        }
    }
    Ok(None)
}

/// Split `<arch>.expert_count` / `<arch>.expert_used_count` into its parts.
fn count_key(key: &[u8]) -> Option<(&[u8], &[u8])> {
    let dot = key.iter().rposition(|b| *b == b'.')?;
    let (prefix, name) = (&key[..dot], &key[dot + 1..]);
    (name == b"expert_count" || name == b"expert_used_count").then_some((prefix, name))
}

fn record(name: &[u8], value: u64, experts: &mut Option<u64>, used: &mut Option<u64>) {
    if name == b"expert_count" {
        *experts = Some(value);
    } else {
        *used = Some(value);
    }
}

/// Counts that describe a real mixture of experts: more than one expert,
/// and at least one but not more than all of them routed per token.
fn valid_counts(experts: u64, used: u64) -> Option<ExpertCounts> {
    let experts = u32::try_from(experts).ok()?;
    let used = u32::try_from(used).ok()?;
    (experts > 1 && used > 0 && used <= experts).then_some(ExpertCounts { experts, used })
}

/// Read the expert counts through `fetch(start, len)`, which returns up to
/// `len` bytes from `start` (fewer at the end of the file), or `None` when
/// the read fails. The range starts at `FIRST_READ` bytes and doubles while
/// the header needs more, up to `MAX_HEADER_BYTES`.
fn read_expert_counts(mut fetch: impl FnMut(u64, u64) -> Option<Vec<u8>>) -> Option<ExpertCounts> {
    let mut buf: Vec<u8> = Vec::new();
    let mut want = FIRST_READ;
    loop {
        let start = buf.len() as u64;
        let len = want - start;
        let chunk = fetch(start, len)?;
        let ended = (chunk.len() as u64) < len;
        buf.extend_from_slice(&chunk);
        match scan_expert_counts(&buf) {
            HeaderScan::Done(found) => return found,
            HeaderScan::Invalid => return None,
            HeaderScan::NeedMore if ended || want >= MAX_HEADER_BYTES => return None,
            HeaderScan::NeedMore => want = (want * 2).min(MAX_HEADER_BYTES),
        }
    }
}

/// The file whose header to read: the largest `.gguf` that is a model, not a
/// vision projector (`mmproj`) or an importance matrix (`imatrix`), and for a
/// split model only its first part, which is the one that carries the
/// metadata. Model files are gigabytes; those other files are small.
fn header_file(files: &[(String, u64)]) -> Option<&str> {
    let mut candidates: Vec<(&str, u64)> = files
        .iter()
        .map(|(path, size)| (path.as_str(), *size))
        .filter(|(path, _)| {
            let lower = path.to_ascii_lowercase();
            let name = lower.rsplit('/').next().unwrap_or(&lower);
            !lower.contains("mmproj")
                && !lower.contains("imatrix")
                && split_part(name).is_none_or(|part| part == 1)
        })
        .collect();
    candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    candidates.first().map(|(path, _)| *path)
}

/// The part number of a split GGUF name (`…-00002-of-00003.gguf` → 2).
fn split_part(name: &str) -> Option<u32> {
    let stem = name.strip_suffix(".gguf")?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (_, part) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(part) || !digits(total) {
        return None;
    }
    part.parse().ok()
}

/// Percent-encode a repo path for a URL, keeping the `/` separators.
pub(crate) fn encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// One range read; `None` unless the server answers 206 Partial Content.
///
/// The `resolve` URL redirects to a CDN host. The request sets
/// `RedirectAuthHeaders::Never`, which is also ureq's default: ureq then
/// removes the `Authorization` header from every redirected request, so the
/// token is not sent to the CDN. `Range` is kept on the redirect.
fn fetch_range(url: &str, token: Option<&str>, start: u64, len: u64) -> Option<Vec<u8>> {
    if len == 0 {
        return None;
    }
    let range = format!("bytes={}-{}", start, start + len - 1);
    let mut req = ureq::get(url).header("Range", &range);
    if let Some(t) = token {
        req = req.header("Authorization", &format!("Bearer {}", t));
    }
    let resp = req
        .config()
        .timeout_global(Some(Duration::from_secs(10)))
        .redirect_auth_headers(ureq::config::RedirectAuthHeaders::Never)
        .build()
        .call()
        .ok()?;
    // A server that ignores Range would send the whole multi-gigabyte file.
    if resp.status().as_u16() != 206 {
        return None;
    }
    let mut out = Vec::new();
    resp.into_body()
        .into_reader()
        .take(len)
        .read_to_end(&mut out)
        .ok()?;
    Some(out)
}

/// The expert counts in the header of a GGUF file of `repo_id`, or `None`
/// when the repo has no GGUF, the header declares no experts, or a read fails.
///
/// The file listing is anonymous, so a GGUF repo that is itself gated or
/// private is not covered; the case this is for is a public GGUF repo whose
/// base model is gated. `token` is still sent with the range reads.
pub(crate) fn fetch_expert_counts(repo_id: &str, token: Option<&str>) -> Option<ExpertCounts> {
    let files = crate::providers::LlamaCppProvider::list_repo_gguf_files(repo_id);
    let path = header_file(&files)?;
    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        repo_id,
        encode_path(path)
    );
    read_expert_counts(|start, len| fetch_range(&url, token, start, len))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny GGUF v3 header builder for tests.
    struct Gguf(Vec<u8>, u64);

    impl Gguf {
        fn new() -> Self {
            Gguf(Vec::new(), 0)
        }
        fn key(&mut self, key: &str, value_type: u32) -> &mut Vec<u8> {
            self.1 += 1;
            self.0.extend((key.len() as u64).to_le_bytes());
            self.0.extend(key.as_bytes());
            self.0.extend(value_type.to_le_bytes());
            &mut self.0
        }
        fn string(&mut self, key: &str, value: &str) -> &mut Self {
            let b = self.key(key, 8);
            b.extend((value.len() as u64).to_le_bytes());
            b.extend(value.as_bytes());
            self
        }
        fn u32(&mut self, key: &str, value: u32) -> &mut Self {
            self.key(key, 4).extend(value.to_le_bytes());
            self
        }
        fn string_array(&mut self, key: &str, items: usize, item_len: usize) -> &mut Self {
            let b = self.key(key, 9);
            b.extend(8u32.to_le_bytes());
            b.extend((items as u64).to_le_bytes());
            for _ in 0..items {
                b.extend((item_len as u64).to_le_bytes());
                b.extend(std::iter::repeat_n(b'x', item_len));
            }
            self
        }
        fn f32_array(&mut self, key: &str, items: usize) -> &mut Self {
            let b = self.key(key, 9);
            b.extend(6u32.to_le_bytes());
            b.extend((items as u64).to_le_bytes());
            b.extend(std::iter::repeat_n(0u8, items * 4));
            self
        }
        fn bytes(&self) -> Vec<u8> {
            let mut out = b"GGUF".to_vec();
            out.extend(3u32.to_le_bytes());
            out.extend(0u64.to_le_bytes());
            out.extend(self.1.to_le_bytes());
            out.extend(&self.0);
            out
        }
    }

    fn from_memory(file: &[u8]) -> impl FnMut(u64, u64) -> Option<Vec<u8>> + '_ {
        |start, len| {
            let start = usize::try_from(start).ok()?.min(file.len());
            let end = start
                .saturating_add(usize::try_from(len).ok()?)
                .min(file.len());
            Some(file[start..end].to_vec())
        }
    }

    #[test]
    fn reads_the_expert_counts_of_a_moe_header() {
        let file = Gguf::new()
            .string("general.architecture", "llama4")
            .u32("llama4.block_count", 48)
            .u32("llama4.expert_count", 16)
            .u32("llama4.expert_used_count", 1)
            .bytes();
        assert_eq!(
            scan_expert_counts(&file),
            HeaderScan::Done(Some(ExpertCounts {
                experts: 16,
                used: 1
            }))
        );
    }

    #[test]
    fn grows_the_range_past_a_large_tokenizer() {
        // The counts sit after about 600 KB of tokenizer strings and scores,
        // so the first 256 KiB read is not enough.
        let file = Gguf::new()
            .string("general.architecture", "qwen3moe")
            .string_array("tokenizer.ggml.tokens", 40_000, 10)
            .f32_array("tokenizer.ggml.scores", 40_000)
            .u32("qwen3moe.expert_count", 128)
            .u32("qwen3moe.expert_used_count", 8)
            .bytes();
        assert!(file.len() as u64 > FIRST_READ);
        let mut reads = 0;
        let mut fetch = from_memory(&file);
        let found = read_expert_counts(|start, len| {
            reads += 1;
            fetch(start, len)
        });
        assert_eq!(
            found,
            Some(ExpertCounts {
                experts: 128,
                used: 8
            })
        );
        assert!(reads > 1, "needed {reads} reads");
    }

    #[test]
    fn a_dense_header_has_no_counts() {
        let file = Gguf::new()
            .string("general.architecture", "qwen3")
            .u32("qwen3.block_count", 36)
            .string_array("tokenizer.ggml.tokens", 10, 4)
            .bytes();
        assert_eq!(read_expert_counts(from_memory(&file)), None);
        assert_eq!(scan_expert_counts(&file), HeaderScan::Done(None));
    }

    #[test]
    fn counts_of_another_architecture_or_zero_are_ignored() {
        let file = Gguf::new()
            .string("general.architecture", "clip")
            .u32("llama.expert_count", 8)
            .u32("llama.expert_used_count", 2)
            .bytes();
        assert_eq!(scan_expert_counts(&file), HeaderScan::Done(None));

        let file = Gguf::new()
            .string("general.architecture", "llama")
            .u32("llama.expert_count", 0)
            .u32("llama.expert_used_count", 0)
            .bytes();
        assert_eq!(scan_expert_counts(&file), HeaderScan::Done(None));
    }

    #[test]
    fn counts_before_the_architecture_key_are_found() {
        let file = Gguf::new()
            .u32("gpt-oss.expert_count", 32)
            .u32("gpt-oss.expert_used_count", 4)
            .string("general.architecture", "gpt-oss")
            .bytes();
        assert_eq!(
            scan_expert_counts(&file),
            HeaderScan::Done(Some(ExpertCounts {
                experts: 32,
                used: 4
            }))
        );
    }

    #[test]
    fn rejects_a_bad_or_truncated_header() {
        assert_eq!(scan_expert_counts(b"NOPE\x03\0\0\0"), HeaderScan::Invalid);
        let mut v1 = b"GGUF".to_vec();
        v1.extend(1u32.to_le_bytes());
        assert_eq!(scan_expert_counts(&v1), HeaderScan::Invalid);

        let file = Gguf::new()
            .string("general.architecture", "llama4")
            .u32("llama4.expert_count", 16)
            .u32("llama4.expert_used_count", 1)
            .bytes();
        assert_eq!(
            scan_expert_counts(&file[..file.len() - 2]),
            HeaderScan::NeedMore
        );
        // The file ends inside the header: no endless loop, no counts.
        assert_eq!(
            read_expert_counts(from_memory(&file[..file.len() - 2])),
            None
        );
        // A failed read stops at once.
        assert_eq!(read_expert_counts(|_, _| None), None);
    }

    #[test]
    fn rejects_absurd_counts_and_lengths() {
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.extend(u64::MAX.to_le_bytes());
        assert_eq!(scan_expert_counts(&file), HeaderScan::Invalid);

        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        file.extend(u64::MAX.to_le_bytes());
        assert_eq!(scan_expert_counts(&file), HeaderScan::Invalid);

        // An f32 array whose byte size overflows.
        let file = {
            let mut g = Gguf::new();
            g.string("general.architecture", "llama");
            let b = g.key("tokenizer.ggml.scores", 9);
            b.extend(6u32.to_le_bytes());
            b.extend(u64::MAX.to_le_bytes());
            g.bytes()
        };
        assert_eq!(scan_expert_counts(&file), HeaderScan::Invalid);
    }

    /// Reads from `file` followed by an endless run of zeros, and records the
    /// furthest byte asked for and the number of reads.
    fn read_padded(file: &[u8]) -> (Option<ExpertCounts>, u64, u32) {
        let (mut asked, mut reads) = (0u64, 0u32);
        let found = read_expert_counts(|start, len| {
            asked = asked.max(start + len);
            reads += 1;
            let mut out = vec![0; len as usize];
            for (i, byte) in out.iter_mut().enumerate() {
                if let Some(b) = file.get(start as usize + i) {
                    *byte = *b;
                }
            }
            Some(out)
        });
        (found, asked, reads)
    }

    #[test]
    fn a_field_larger_than_the_cap_stops_at_once() {
        // A header that claims a 1 TB string: no point in reading up to the cap.
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        file.extend(4u64.to_le_bytes());
        file.extend(b"junk");
        file.extend(TYPE_STRING.to_le_bytes());
        file.extend(1_000_000_000_000u64.to_le_bytes());
        assert_eq!(read_padded(&file), (None, FIRST_READ, 1));
    }

    #[test]
    fn never_reads_past_the_cap() {
        // An array that claims a trillion strings, followed by zeros: every
        // item is an empty string, so the header never ends. The reader gives
        // up at the cap.
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(0u64.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        file.extend(4u64.to_le_bytes());
        file.extend(b"junk");
        file.extend(TYPE_ARRAY.to_le_bytes());
        file.extend(TYPE_STRING.to_le_bytes());
        file.extend(1_000_000_000_000u64.to_le_bytes());
        let (found, asked, _) = read_padded(&file);
        assert_eq!(found, None);
        assert_eq!(asked, MAX_HEADER_BYTES);
    }

    #[test]
    fn stops_reading_once_the_counts_are_found() {
        // The counts come first and a large tokenizer follows: one read only.
        let file = Gguf::new()
            .string("general.architecture", "qwen3moe")
            .u32("qwen3moe.expert_count", 128)
            .u32("qwen3moe.expert_used_count", 8)
            .string_array("tokenizer.ggml.tokens", 100_000, 10)
            .bytes();
        assert!(file.len() as u64 > 4 * FIRST_READ);
        let (found, _, reads) = read_padded(&file);
        assert_eq!(
            found,
            Some(ExpertCounts {
                experts: 128,
                used: 8
            })
        );
        assert_eq!(reads, 1);
    }

    #[test]
    fn reads_gguf_v2_and_other_integer_types() {
        let mut g = Gguf::new();
        g.string("general.architecture", "mixtral");
        g.key("mixtral.expert_count", 10).extend(8u64.to_le_bytes());
        g.key("mixtral.expert_used_count", 0).push(2);
        let mut file = g.bytes();
        file[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            scan_expert_counts(&file),
            HeaderScan::Done(Some(ExpertCounts {
                experts: 8,
                used: 2
            }))
        );
    }

    #[test]
    fn rejects_counts_that_are_not_a_mixture_of_experts() {
        // Negative (i32 -1), too large for u32, a single expert, and fewer
        // experts than are routed per token.
        let mut g = Gguf::new();
        g.string("general.architecture", "llama");
        g.key("llama.expert_count", 5).extend((-1i32).to_le_bytes());
        g.u32("llama.expert_used_count", 2);
        assert_eq!(scan_expert_counts(&g.bytes()), HeaderScan::Done(None));
        let mut g = Gguf::new();
        g.string("general.architecture", "llama");
        g.key("llama.expert_count", 10)
            .extend((u64::from(u32::MAX) + 1).to_le_bytes());
        g.u32("llama.expert_used_count", 2);
        assert_eq!(scan_expert_counts(&g.bytes()), HeaderScan::Done(None));
        for (experts, used) in [(1, 1), (4, 8)] {
            let file = Gguf::new()
                .string("general.architecture", "llama")
                .u32("llama.expert_count", experts)
                .u32("llama.expert_used_count", used)
                .bytes();
            assert_eq!(scan_expert_counts(&file), HeaderScan::Done(None));
        }
    }

    #[test]
    fn rejects_deep_nesting_and_unknown_types() {
        // Arrays nested one level deeper than allowed.
        let mut g = Gguf::new();
        g.string("general.architecture", "llama");
        let b = g.key("deep", TYPE_ARRAY);
        for _ in 0..MAX_ARRAY_DEPTH {
            b.extend(TYPE_ARRAY.to_le_bytes());
            b.extend(1u64.to_le_bytes());
        }
        b.extend(TYPE_STRING.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        assert_eq!(scan_expert_counts(&g.bytes()), HeaderScan::Invalid);

        // An unknown value type, and an empty array of an unknown type.
        let mut g = Gguf::new();
        g.key("odd", 99);
        assert_eq!(scan_expert_counts(&g.bytes()), HeaderScan::Invalid);
        let mut g = Gguf::new();
        let b = g.key("odd", TYPE_ARRAY);
        b.extend(99u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        assert_eq!(scan_expert_counts(&g.bytes()), HeaderScan::Invalid);
    }

    #[test]
    fn picks_the_first_part_and_skips_projectors() {
        let files = |names: &[&str]| -> Vec<(String, u64)> {
            names.iter().map(|n| (n.to_string(), 1)).collect()
        };
        let split = files(&[
            "mmproj-F16.gguf",
            "Q4_K_M/Model-Q4_K_M-00002-of-00002.gguf",
            "Q4_K_M/Model-Q4_K_M-00001-of-00002.gguf",
        ]);
        assert_eq!(
            header_file(&split),
            Some("Q4_K_M/Model-Q4_K_M-00001-of-00002.gguf")
        );
        let single = files(&["Model-mmproj-f16.gguf", "Model-Q8_0.gguf"]);
        assert_eq!(header_file(&single), Some("Model-Q8_0.gguf"));
        assert_eq!(header_file(&files(&["mmproj-model-f16.gguf"])), None);
        assert_eq!(header_file(&[]), None);

        // The largest model file wins; an importance matrix, a projector in
        // its own folder and the later parts of a split model never do.
        let sized = vec![
            ("imatrix.gguf".to_string(), 5_000_000),
            ("mmproj/model.gguf".to_string(), 900_000_000),
            ("a-q2_k.gguf".to_string(), 10_000_000_000),
            ("z-q8_0-00002-of-00002.gguf".to_string(), 40_000_000_000),
            ("z-q8_0-00001-of-00002.gguf".to_string(), 30_000_000_000),
        ];
        assert_eq!(header_file(&sized), Some("z-q8_0-00001-of-00002.gguf"));

        assert_eq!(split_part("model-00003-of-00004.gguf"), Some(3));
        assert_eq!(split_part("model-q4_k_m.gguf"), None);
        assert_eq!(encode_path("A B/c+d.gguf"), "A%20B/c%2Bd.gguf");
    }

    #[test]
    fn redirects_drop_the_authorization_header_by_default() {
        // `fetch_range` sets this explicitly; `update::fetch_hf_config` also
        // sends the token to a `resolve` URL and relies on the default, so
        // the token must not follow a redirect to the CDN host.
        assert_eq!(
            ureq::config::Config::default().redirect_auth_headers(),
            ureq::config::RedirectAuthHeaders::Never
        );
    }

    /// Reads real headers from HuggingFace. Run with
    /// `cargo test -p llmfit-core gguf_header -- --ignored`.
    #[test]
    #[ignore = "network"]
    fn live_headers_on_huggingface() {
        let cases = [
            // Gated base model; the GGUF repo itself is public.
            ("unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF", Some((16, 1))),
            ("unsloth/Qwen3-30B-A3B-GGUF", Some((128, 8))),
            // MoE with a vision projector in the same repo.
            ("unsloth/Qwen3-VL-30B-A3B-Instruct-GGUF", Some((128, 8))),
            // Dense.
            ("unsloth/Qwen3-8B-GGUF", None),
        ];
        for (repo, want) in cases {
            let got = fetch_expert_counts(repo, None).map(|c| (c.experts, c.used));
            assert_eq!(got, want, "{repo}");
        }
    }
}
