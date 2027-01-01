use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Persisted starred-model shortlist, saved to `~/.config/llmfit/stars.json`.
///
/// Names are stored in a `BTreeSet` so the file is sorted and stable. A missing
/// or corrupt file is treated as an empty set: the TUI never crashes on it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StarSet {
    #[serde(default)]
    models: BTreeSet<String>,
}

impl StarSet {
    /// Path to the config file: `~/.config/llmfit/stars.json`.
    fn config_path() -> Option<PathBuf> {
        Some(dirs::config_dir()?.join("llmfit").join("stars.json"))
    }

    /// Load the saved shortlist from disk, falling back to empty.
    pub fn load() -> Self {
        Self::config_path()
            .map(|path| Self::from_path(&path))
            .unwrap_or_default()
    }

    /// Read a shortlist from `path`. Missing or invalid JSON yields empty.
    pub fn from_path(path: &Path) -> Self {
        fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    /// Save the shortlist to the user config path, creating the parent dir.
    pub fn save(&self) -> std::io::Result<()> {
        let path = Self::config_path().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "could not resolve config directory",
            )
        })?;
        self.save_to(&path)
    }

    /// Write the shortlist to `path` as pretty JSON `{ "models": [...] }`.
    ///
    /// Contents are written to a sibling temporary file and then renamed into
    /// place so a failed write cannot truncate an existing shortlist. On
    /// Windows, `rename` may refuse to replace an existing file; that case
    /// removes the destination and retries.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        let tmp = sibling_temp_path(path);
        let result = fs::write(&tmp, json.as_bytes()).and_then(|_| replace_file(&tmp, path));
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }

    /// Star `name` if it is not starred, or unstar it if it is.
    ///
    /// Returns `true` when `name` is starred after the call.
    pub fn toggle(&mut self, name: &str) -> bool {
        if self.models.remove(name) {
            false
        } else {
            self.models.insert(name.to_string());
            true
        }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.models.contains(name)
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }
}

fn sibling_temp_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| "stars.json".into());
    name.push(".tmp");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

fn replace_file(tmp: &Path, dest: &Path) -> std::io::Result<()> {
    match fs::rename(tmp, dest) {
        Ok(()) => Ok(()),
        Err(err) => {
            // Unix rename replaces a file in the same directory. Windows
            // `rename` can fail when `dest` already exists, even for a
            // same-directory temp file, so remove and retry.
            if dest.exists() {
                fs::remove_file(dest)?;
                fs::rename(tmp, dest)
            } else {
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StarSet;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_stars_path() -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("llmfit-stars-{}-{nanos}", std::process::id()))
    }

    #[test]
    fn stars_store_round_trips_on_a_temp_path() {
        let dir = temp_stars_path();
        let path = dir.join("stars.json");
        let _ = fs::remove_dir_all(&dir);

        let mut stars = StarSet::default();
        assert!(stars.toggle("Qwen/Qwen3-8B"));
        assert!(stars.toggle("meta-llama/Llama-3.1-8B"));
        stars.save_to(&path).expect("write temp stars.json");

        let loaded = StarSet::from_path(&path);
        assert!(loaded.contains("Qwen/Qwen3-8B"));
        assert!(loaded.contains("meta-llama/Llama-3.1-8B"));
        assert_eq!(loaded.len(), 2);

        let json = fs::read_to_string(&path).expect("read temp stars.json");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("parse stars.json");
        let models = parsed["models"]
            .as_array()
            .expect("models array")
            .iter()
            .map(|v| v.as_str().unwrap_or_default().to_string())
            .collect::<Vec<_>>();
        let mut sorted = models.clone();
        sorted.sort();
        assert_eq!(models, sorted);

        assert!(StarSet::from_path(&dir.join("missing.json")).is_empty());
        fs::write(&path, "{not json").expect("write corrupt file");
        assert!(StarSet::from_path(&path).is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_to_replaces_an_existing_file_and_leaves_no_tmp() {
        let dir = temp_stars_path();
        let path = dir.join("stars.json");
        let _ = fs::remove_dir_all(&dir);

        let mut stars = StarSet::default();
        assert!(stars.toggle("org/Alpha"));
        stars.save_to(&path).expect("first write");

        assert!(stars.toggle("org/Beta"));
        stars.save_to(&path).expect("replace existing stars.json");

        let tmp = path.with_file_name("stars.json.tmp");
        assert!(!tmp.exists(), "successful save must not leave a temp file");

        let loaded = StarSet::from_path(&path);
        assert!(loaded.contains("org/Alpha"));
        assert!(loaded.contains("org/Beta"));
        assert_eq!(loaded.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_to_returns_error_when_parent_is_a_file() {
        let dir = temp_stars_path();
        fs::create_dir_all(&dir).expect("temp dir");
        let parent = dir.join("not-a-dir");
        fs::write(&parent, b"x").expect("parent as file");
        let path = parent.join("stars.json");

        let mut stars = StarSet::default();
        assert!(stars.toggle("org/Alpha"));
        assert!(stars.save_to(&path).is_err());
        assert_eq!(fs::read(&parent).expect("parent file"), b"x");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_to_leaves_existing_path_when_replace_fails() {
        let dir = temp_stars_path();
        let path = dir.join("stars.json");
        fs::create_dir_all(&path).expect("dest as directory");

        let mut stars = StarSet::default();
        assert!(stars.toggle("org/Alpha"));
        assert!(stars.save_to(&path).is_err());
        assert!(path.is_dir(), "failed save must not replace dest");
        assert!(
            !path.with_file_name("stars.json.tmp").exists(),
            "failed save must not leave a temp file"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
