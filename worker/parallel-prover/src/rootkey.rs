//! A file cache for the root proving key.
//!
//! Without a seeded key the SDK derives the root key on every run: it generates an application
//! key, three aggregation keys and a complete dummy proof. The key depends only on the
//! application and aggregation keys, the root parameters and the segment memory limit, so the
//! cache file carries a tag hashed over those. A file whose tag differs, or that cannot be
//! decoded, is never used.

use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

use eyre::{eyre, Result, WrapErr};
use openvm_sdk::fs::{read_object_from_file, write_object_to_file};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Where the key is cached: `OPENVM_ROOT_PK` if set, else next to the aggregation key.
pub fn cache_path(aggregation_pk: &Path) -> PathBuf {
    match std::env::var_os("OPENVM_ROOT_PK") {
        Some(path) if !path.is_empty() => PathBuf::from(path),
        _ => {
            let mut name = aggregation_pk.as_os_str().to_owned();
            name.push(".root");
            PathBuf::from(name)
        }
    }
}

fn hash_file(path: &Path) -> Result<[u8; 32]> {
    let mut file =
        fs::File::open(path).wrap_err_with(|| format!("Cannot read {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

/// Hashes the files (concurrently) and `extra` into the tag that ties a cached key to its inputs.
/// Each part is length-prefixed, so no two inputs share a tag by moving bytes between parts.
pub fn tag(files: &[&Path], extra: &[&[u8]]) -> Result<String> {
    let digests = std::thread::scope(|scope| {
        let handles: Vec<_> = files
            .iter()
            .map(|path| scope.spawn(move || hash_file(path)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| eyre!("hashing thread panicked"))?)
            .collect::<Result<Vec<_>>>()
    })?;
    let mut hasher = Sha256::new();
    hasher.update(b"openvm-metal root proving key cache, format 1");
    for digest in &digests {
        hasher.update(32u64.to_le_bytes());
        hasher.update(digest);
    }
    for part in extra {
        hasher.update((part.len() as u64).to_le_bytes());
        hasher.update(part);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[derive(Serialize, Deserialize)]
struct Entry<T> {
    tag: String,
    value: T,
}

/// Returns the cached value if the file exists and carries `tag`. Anything else, including a file
/// from another format or a truncated one, is reported as the reason and yields `None`.
pub fn load<T: DeserializeOwned>(path: &Path, tag: &str) -> Result<T, String> {
    if !path.is_file() {
        return Err("no cached key".into());
    }
    // An unreadable or foreign file may make the decoder panic; treat that as stale as well.
    let entry = std::panic::catch_unwind(|| read_object_from_file::<Entry<T>, _>(path))
        .map_err(|_| "the cached key does not decode".to_string())?
        .map_err(|e| format!("the cached key does not decode: {e}"))?;
    if entry.tag != tag {
        return Err("the cached key is for other keys or parameters".into());
    }
    Ok(entry.value)
}

/// Writes the value so the final path never holds a partial file.
pub fn store<T: Serialize>(path: &Path, tag: &str, value: &T) -> Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty());
    let name = path
        .file_name()
        .ok_or_else(|| eyre!("{} has no file name", path.display()))?;
    let mut temp_name = std::ffi::OsString::from(".");
    temp_name.push(name);
    temp_name.push(format!(".{}.tmp", std::process::id()));
    let temp = match dir {
        Some(dir) => dir.join(&temp_name),
        None => PathBuf::from(&temp_name),
    };
    let write = || -> Result<()> {
        write_object_to_file(
            &temp,
            Entry {
                tag: tag.to_string(),
                value,
            },
        )?;
        fs::File::open(&temp)?.sync_all()?;
        fs::rename(&temp, path)?;
        Ok(())
    };
    let result = write();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("openvm-rootkey-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Key {
        heights: Vec<usize>,
        name: String,
    }

    fn key() -> Key {
        Key {
            heights: vec![1, 2, 4],
            name: "root".into(),
        }
    }

    #[test]
    fn a_stored_key_loads_with_the_same_tag_only() {
        let dir = temp_dir("roundtrip");
        let path = dir.join("agg.pk.root");
        store(&path, "tag-a", &key()).unwrap();
        assert_eq!(load::<Key>(&path, "tag-a").unwrap(), key());
        assert!(load::<Key>(&path, "tag-b").is_err());
        assert!(load::<Key>(&dir.join("missing"), "tag-a").is_err());
        // No temporary file is left behind.
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("agg.pk.root")]);
    }

    #[test]
    fn a_damaged_or_foreign_file_is_stale_not_fatal() {
        let dir = temp_dir("damaged");
        let path = dir.join("k");
        store(&path, "t", &key()).unwrap();
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(load::<Key>(&path, "t").is_err());
        fs::write(&path, b"not a key").unwrap();
        assert!(load::<Key>(&path, "t").is_err());
        fs::write(&path, b"").unwrap();
        assert!(load::<Key>(&path, "t").is_err());
    }

    #[test]
    fn a_new_store_replaces_the_old_entry() {
        let dir = temp_dir("replace");
        let path = dir.join("k");
        store(&path, "old", &key()).unwrap();
        let newer = Key {
            heights: vec![8],
            name: "newer".into(),
        };
        store(&path, "new", &newer).unwrap();
        assert!(load::<Key>(&path, "old").is_err());
        assert_eq!(load::<Key>(&path, "new").unwrap(), newer);
    }

    #[test]
    fn the_tag_follows_every_input() {
        let dir = temp_dir("tag");
        let (a, b) = (dir.join("app"), dir.join("agg"));
        fs::write(&a, b"app key").unwrap();
        fs::write(&b, b"aggregation key").unwrap();
        let base = tag(&[&a, &b], &[b"params", b"1024"]).unwrap();
        assert_eq!(base, tag(&[&a, &b], &[b"params", b"1024"]).unwrap());
        assert_ne!(base, tag(&[&b, &a], &[b"params", b"1024"]).unwrap());
        assert_ne!(base, tag(&[&a, &b], &[b"params", b"2048"]).unwrap());
        assert_ne!(base, tag(&[&a, &b], &[b"params1", b"024"]).unwrap());
        fs::write(&b, b"aggregation kez").unwrap();
        assert_ne!(base, tag(&[&a, &b], &[b"params", b"1024"]).unwrap());
        assert!(tag(&[&dir.join("missing")], &[]).is_err());
    }

    #[test]
    fn the_cache_sits_next_to_the_aggregation_key_by_default() {
        if std::env::var_os("OPENVM_ROOT_PK").is_none() {
            assert_eq!(
                cache_path(Path::new("/prepared/aggregation.pk")),
                PathBuf::from("/prepared/aggregation.pk.root")
            );
        }
    }
}
