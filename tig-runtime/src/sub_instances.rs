use anyhow::{anyhow, bail, Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    ffi::OsString,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub const EXIT_OUT_OF_FUEL: i32 = 87;
pub const EXIT_OUT_OF_MEMORY: i32 = 83;

/// cap_i = floor(budget * w_i / sum(w)) in u128; the remainder goes to the last cap.
pub fn split_fuel(budget: u64, weights: &[u64]) -> Result<Vec<u64>> {
    if weights.is_empty() {
        bail!("no sub-instance weights");
    }
    if weights.iter().any(|&w| w == 0) {
        bail!("sub-instance weights must be >= 1");
    }
    let total: u128 = weights.iter().map(|&w| w as u128).sum();
    let mut caps: Vec<u64> = weights
        .iter()
        .map(|&w| ((budget as u128 * w as u128) / total) as u64)
        .collect();
    let assigned: u128 = caps.iter().map(|&c| c as u128).sum();
    let remainder = (budget as u128 - assigned) as u64;
    let last = caps.len() - 1;
    caps[last] += remainder;
    Ok(caps)
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct SubInstanceRecord {
    /// serde_json of one Solution
    pub solution: String,
    pub fuel_consumed: u64,
    pub runtime_signature: u64,
    pub complete: bool,
}

fn be_u64(seed: &[u8; 32], from: usize) -> u64 {
    u64::from_be_bytes(seed[from..from + 8].try_into().unwrap())
}

/// (c_i, g_i): CPU and GPU starting signatures; s_i = c_i ^ g_i.
pub fn initial_signatures(seed: &[u8; 32], sub_index: usize) -> (u64, u64) {
    let i = sub_index as u64;
    (be_u64(seed, 0) ^ i, be_u64(seed, 8) ^ i)
}

pub fn write_record_atomic(path: &Path, record: &SubInstanceRecord) -> Result<()> {
    let mut tmp_name = path
        .file_name()
        .ok_or_else(|| anyhow!("record path has no file name"))?
        .to_os_string();
    tmp_name.push(format!(".{}.tmp", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let bytes = serde_json::to_vec(record)?;
    let res = (|| -> Result<()> {
        let mut f = fs::File::create(&tmp)
            .with_context(|| format!("create {}", tmp.display()))?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
        Ok(())
    })();
    if res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    res
}

/// None if the file is absent, Err if it exists but is unreadable or corrupt.
pub fn read_record(path: &Path) -> Result<Option<SubInstanceRecord>> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
    };
    let record = serde_json::from_slice(&bytes)
        .with_context(|| format!("corrupt record {}", path.display()))?;
    Ok(Some(record))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChildExit {
    Code(i32),
    Signal,
}

pub fn resolve_sub_instance(
    exit: ChildExit,
    record: Option<SubInstanceRecord>,
    cap: u64,
    initial_signature: u64,
    empty_solution: &str,
) -> Result<SubInstanceRecord> {
    match exit {
        ChildExit::Code(0) => match record {
            Some(r) if r.complete => Ok(r),
            Some(_) => bail!("child exited 0 but its record is incomplete"),
            None => bail!("child exited 0 but wrote no record"),
        },
        ChildExit::Code(c) if c == EXIT_OUT_OF_FUEL || c == EXIT_OUT_OF_MEMORY => {
            let (solution, runtime_signature) = match record {
                Some(r) => (r.solution, r.runtime_signature),
                None => (empty_solution.to_string(), initial_signature),
            };
            Ok(SubInstanceRecord {
                solution,
                fuel_consumed: cap.saturating_add(1),
                runtime_signature,
                complete: false,
            })
        }
        ChildExit::Code(c) => bail!("child failed with exit code {}", c),
        ChildExit::Signal => bail!("child was killed by a signal"),
    }
}

/// Returns (fuel, signature).
pub fn combine(seed: &[u8; 32], caps: &[u64], resolved: &[SubInstanceRecord]) -> (u64, u64) {
    debug_assert_eq!(caps.len(), resolved.len());
    let fuel = resolved.iter().zip(caps).fold(0u64, |acc, (r, &cap)| {
        acc.saturating_add(r.fuel_consumed.min(cap.saturating_add(1)))
    });
    let signature = resolved
        .iter()
        .fold(be_u64(seed, 0), |acc, r| acc ^ r.runtime_signature);
    (fuel, signature)
}

/// The combined solution: each record's `solution` parsed as one `S`, re-serialized as a JSON
/// array of `S` (spec 5.3). A record whose solution is not exactly one `S` (for example several
/// comma-separated elements) is an error.
pub fn solutions_json<S: DeserializeOwned + Serialize>(
    records: &[SubInstanceRecord],
) -> Result<String> {
    let solutions = records
        .iter()
        .enumerate()
        .map(|(i, r)| {
            serde_json::from_str::<S>(&r.solution)
                .with_context(|| format!("sub-instance {} record holds an invalid solution", i))
        })
        .collect::<Result<Vec<S>>>()?;
    Ok(serde_json::to_string(&solutions)?)
}

/// CPU fuel a child consumed. The fuel pass subtracts from the counter, which starts at `cap`,
/// and exits 87 once it is negative as i64. Other threads still run during that exit, and then
/// read a counter above `cap` as u64: that is an overrun, counted as `cap + 1`.
pub fn cpu_fuel_consumed(cap: u64, remaining: u64) -> u64 {
    if remaining > cap {
        cap.saturating_add(1)
    } else {
        cap - remaining
    }
}

/// Removes a record file before its child is spawned, so a file planted by an earlier child is
/// never read. A missing file is fine; any other error fails the nonce.
pub fn clear_record(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("remove stale record {}", path.display())),
    }
}

const SCRATCH_DIR_ATTEMPTS: u32 = 1000;

/// Per-nonce scratch folder for the children's record files. Always a new directory (mode
/// 0o700, never an existing path or symlink) and removed on drop, so it goes away on success,
/// on `Err` and on a panic that unwinds.
pub struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    /// `<temp_dir>/tig-runtime-<nonce>-<pid>-<n>`, the first `n` from 0 whose path does not
    /// exist yet.
    pub fn create(nonce: u64) -> Result<Self> {
        use std::os::unix::fs::DirBuilderExt;
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for n in 0..SCRATCH_DIR_ATTEMPTS {
            let path = base.join(format!("tig-runtime-{}-{}-{}", nonce, pid, n));
            match fs::DirBuilder::new().mode(0o700).create(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e).with_context(|| format!("create {}", path.display())),
            }
        }
        bail!(
            "no free scratch directory name tig-runtime-{}-{}-<n> in {} after {} attempts",
            nonce,
            pid,
            base.display(),
            SCRATCH_DIR_ATTEMPTS
        )
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub struct ChildSpec<'a> {
    pub settings: &'a str,
    pub rand_hash: &'a str,
    pub nonce: u64,
    pub binary: &'a Path,
    pub ptx: &'a Path,
    pub hyperparameters: Option<&'a str>,
    pub gpu: usize,
    pub sub_index: usize,
    pub cap: u64,
    pub record_path: &'a Path,
}

pub fn child_args(spec: &ChildSpec) -> Vec<OsString> {
    let mut a: Vec<OsString> = vec![
        spec.settings.into(),
        spec.rand_hash.into(),
        spec.nonce.to_string().into(),
        spec.binary.into(),
        "--ptx".into(),
        spec.ptx.into(),
        "--gpu".into(),
        spec.gpu.to_string().into(),
    ];
    if let Some(h) = spec.hyperparameters {
        a.push("--hyperparameters".into());
        a.push(h.into());
    }
    a.push("--sub-instance".into());
    a.push(spec.sub_index.to_string().into());
    a.push("--sub-fuel".into());
    a.push(spec.cap.to_string().into());
    a.push("--sub-output".into());
    a.push(PathBuf::from(spec.record_path).into_os_string());
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    const E: &str = "\"<empty>\"";

    fn rec(complete: bool) -> SubInstanceRecord {
        SubInstanceRecord {
            solution: "\"s\"".to_string(),
            fuel_consumed: 42,
            runtime_signature: 0xABCD,
            complete,
        }
    }
    fn rec_with_fuel(f: u64) -> SubInstanceRecord {
        SubInstanceRecord { fuel_consumed: f, ..rec(true) }
    }

    struct Paths {
        bin: PathBuf,
        ptx: PathBuf,
        out: PathBuf,
    }
    fn paths() -> Paths {
        Paths {
            bin: PathBuf::from("/b/algo.so"),
            ptx: PathBuf::from("/b/algo.ptx"),
            out: PathBuf::from("/o/1.sub5.json"),
        }
    }
    fn spec_with<'a>(
        p: &'a Paths,
        gpu: usize,
        sub_index: usize,
        cap: u64,
        hyper: Option<&'a str>,
    ) -> ChildSpec<'a> {
        ChildSpec {
            settings: "SETTINGS",
            rand_hash: "RANDHASH",
            nonce: 9,
            binary: &p.bin,
            ptx: &p.ptx,
            hyperparameters: hyper,
            gpu,
            sub_index,
            cap,
            record_path: &p.out,
        }
    }
    fn has_pair(a: &[OsString], k: &str, v: &str) -> bool {
        a.windows(2).any(|w| w[0] == k && w[1] == v)
    }

    #[test]
    fn split_sums_to_budget_and_remainder_goes_last() {
        assert_eq!(split_fuel(10, &[1, 1, 1]).unwrap(), vec![3, 3, 4]);
        for (b, w) in [
            (5_000_000_000_000u64, vec![145, 250, 170, 616, 443, 165, 619, 1311]),
            (u64::MAX / 2, vec![u64::MAX / 4, 3, 1]),
            (7, vec![u64::MAX, u64::MAX]),
        ] {
            let c = split_fuel(b, &w).unwrap();
            assert_eq!(c.iter().map(|&x| x as u128).sum::<u128>(), b as u128);
        }
    }
    #[test]
    fn split_products_beyond_u64_stay_proportional() {
        // budget * w overflows u64; the sum-only check cannot see this because the remainder
        // goes to the last cap. First cap must be ~ budget * (MAX/4) / (MAX/4 + 4).
        let budget = u64::MAX / 2;
        let c = split_fuel(budget, &[u64::MAX / 4, 3, 1]).unwrap();
        assert!(c[0] >= budget - 16 && c[0] <= budget, "{:?}", c);
        assert!(c[1] <= 8, "{:?}", c);
    }
    #[test]
    fn split_is_proportional_to_weights() {
        assert_eq!(split_fuel(10, &[1, 2, 4]).unwrap(), vec![1, 2, 7]);
        assert_eq!(split_fuel(100, &[1, 3]).unwrap(), vec![25, 75]);
    }
    #[test]
    fn split_budget_below_n_gives_zero_caps() {
        assert_eq!(split_fuel(5, &[1; 8]).unwrap(), vec![0, 0, 0, 0, 0, 0, 0, 5]);
    }
    #[test]
    fn initial_signatures_match_single_path_halves() {
        let seed: [u8; 32] = core::array::from_fn(|j| j as u8);
        let (c, g) = initial_signatures(&seed, 3);
        assert_eq!(c, u64::from_be_bytes(seed[0..8].try_into().unwrap()) ^ 3);
        assert_eq!(g, u64::from_be_bytes(seed[8..16].try_into().unwrap()) ^ 3);
    }
    #[test]
    fn split_rejects_bad_weights() {
        assert!(split_fuel(10, &[]).is_err());
        assert!(split_fuel(10, &[1, 0]).is_err());
    }
    #[test]
    fn resolve_clean_exit_needs_complete_record() {
        assert_eq!(
            resolve_sub_instance(ChildExit::Code(0), Some(rec(true)), 100, 7, E).unwrap(),
            rec(true)
        );
        assert!(resolve_sub_instance(ChildExit::Code(0), Some(rec(false)), 100, 7, E).is_err());
        assert!(resolve_sub_instance(ChildExit::Code(0), None, 100, 7, E).is_err());
    }
    #[test]
    fn resolve_timeout_keeps_last_save_and_charges_cap_plus_one() {
        for code in [87, 83] {
            let r = resolve_sub_instance(ChildExit::Code(code), Some(rec(false)), 100, 7, E)
                .unwrap();
            assert_eq!(
                (r.solution.as_str(), r.fuel_consumed, r.runtime_signature),
                (rec(false).solution.as_str(), 101, rec(false).runtime_signature)
            );
            let r = resolve_sub_instance(ChildExit::Code(code), None, 100, 7, E).unwrap();
            assert_eq!((r.solution.as_str(), r.fuel_consumed, r.runtime_signature), (E, 101, 7));
        }
    }
    #[test]
    fn resolve_signal_fails_nonce() {
        assert!(resolve_sub_instance(ChildExit::Signal, Some(rec(true)), 100, 7, E).is_err());
        assert!(resolve_sub_instance(ChildExit::Code(84), Some(rec(true)), 100, 7, E).is_err());
    }
    #[test]
    fn combine_matches_spec() {
        let seed = [7u8; 32];
        let a = SubInstanceRecord {
            solution: serde_json::to_string(&"x").unwrap(),
            fuel_consumed: 50,
            runtime_signature: 0x11,
            complete: true,
        };
        let b = SubInstanceRecord {
            solution: serde_json::to_string(&"y").unwrap(),
            fuel_consumed: 999,
            runtime_signature: 0x22,
            complete: true,
        };
        assert_eq!(
            solutions_json::<String>(&[a.clone(), b.clone()]).unwrap(),
            serde_json::to_string(&vec!["x", "y"]).unwrap()
        );
        let (fuel, sig) = combine(&seed, &[100, 100], &[a, b]);
        assert_eq!(fuel, 50 + 101);
        assert_eq!(sig, u64::from_be_bytes(seed[0..8].try_into().unwrap()) ^ 0x11 ^ 0x22);
        let (f, _) = combine(
            &seed,
            &[u64::MAX, 1],
            &[rec_with_fuel(u64::MAX), rec_with_fuel(5)],
        );
        assert_eq!(f, u64::MAX);
    }
    fn rec_with_solution(solution: &str) -> SubInstanceRecord {
        SubInstanceRecord { solution: solution.to_string(), ..rec(true) }
    }
    #[test]
    fn solutions_json_parses_and_reserializes_each_record() {
        let ok = [rec_with_solution("1"), rec_with_solution("2")];
        assert_eq!(solutions_json::<u32>(&ok).unwrap(), "[1,2]");
        // A planted extra element must not become a second array entry.
        let planted = [rec_with_solution("1,2"), rec_with_solution("3")];
        assert!(solutions_json::<u32>(&planted).is_err());
        assert!(solutions_json::<u32>(&[rec_with_solution("x")]).is_err());
    }
    #[test]
    fn cpu_fuel_consumed_counts_overdraw_as_overrun() {
        let cap = 1_000u64;
        assert_eq!(cpu_fuel_consumed(cap, cap), 0);
        assert_eq!(cpu_fuel_consumed(cap, 0), cap);
        assert_eq!(cpu_fuel_consumed(cap, cap - 7), 7);
        // Counter went negative (fuel pass exits 87; other threads may still save).
        let overdrawn = cpu_fuel_consumed(cap, (-5i64) as u64);
        assert_eq!(overdrawn, cap + 1);
        assert!(overdrawn > cap);
        // No false overrun at the top of the range.
        assert_eq!(cpu_fuel_consumed(u64::MAX, u64::MAX), 0);
    }
    #[test]
    fn clear_record_removes_existing_and_accepts_missing() {
        let dir = std::env::temp_dir().join(format!("sub_clear_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sub3.json");
        fs::write(&path, b"planted").unwrap();
        clear_record(&path).unwrap();
        assert!(!path.exists());
        clear_record(&path).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }
    #[test]
    fn record_roundtrip_and_corrupt_detection() {
        let dir = std::env::temp_dir().join(format!("sub_rec_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("r.json");
        assert_eq!(read_record(&path).unwrap(), None);
        write_record_atomic(&path, &rec(true)).unwrap();
        assert_eq!(read_record(&path).unwrap(), Some(rec(true)));
        let tmps = fs::read_dir(&dir)
            .unwrap()
            .filter(|e| {
                e.as_ref().unwrap().path().extension().map_or(false, |x| x == "tmp")
            })
            .count();
        assert_eq!(tmps, 0);
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(read_record(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
    fn scratch_name(nonce: u64, n: u32) -> PathBuf {
        std::env::temp_dir().join(format!("tig-runtime-{}-{}-{}", nonce, std::process::id(), n))
    }
    #[test]
    fn scratch_dir_never_reuses_an_existing_path() {
        let nonce = 0xF00D_u64;
        let existing = scratch_name(nonce, 0);
        let _ = fs::remove_dir_all(&existing);
        fs::create_dir_all(&existing).unwrap();
        fs::write(existing.join("sub0.json"), b"stale").unwrap();
        let dir = ScratchDir::create(nonce).unwrap();
        assert_ne!(dir.path(), existing.as_path());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        assert_eq!(fs::read(existing.join("sub0.json")).unwrap(), b"stale");
        let created = dir.path().to_path_buf();
        drop(dir);
        assert!(!created.exists());
        assert_eq!(fs::read(existing.join("sub0.json")).unwrap(), b"stale");
        fs::remove_dir_all(&existing).unwrap();
    }
    #[test]
    fn scratch_dir_does_not_follow_a_planted_symlink() {
        let nonce = 0xBEEF_u64;
        let target = std::env::temp_dir().join(format!("sub_symlink_target_{}", std::process::id()));
        let _ = fs::remove_dir_all(&target);
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join("keep.json"), b"keep").unwrap();
        let link = scratch_name(nonce, 0);
        let _ = fs::remove_file(&link);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let dir = ScratchDir::create(nonce).unwrap();
        assert_eq!(dir.path(), scratch_name(nonce, 1).as_path());
        drop(dir);
        assert!(fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        assert_eq!(fs::read_dir(&target).unwrap().count(), 1);
        assert_eq!(fs::read(target.join("keep.json")).unwrap(), b"keep");
        fs::remove_file(&link).unwrap();
        fs::remove_dir_all(&target).unwrap();
    }
    #[test]
    fn scratch_dirs_are_distinct_private_and_removed_on_drop() {
        use std::os::unix::fs::PermissionsExt;
        let nonce = 0xCAFE_u64;
        let a = ScratchDir::create(nonce).unwrap();
        let b = ScratchDir::create(nonce).unwrap();
        assert_ne!(a.path(), b.path());
        for d in [&a, &b] {
            let mode = fs::metadata(d.path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o700, "{}", d.path().display());
        }
        let (pa, pb) = (a.path().to_path_buf(), b.path().to_path_buf());
        drop(a);
        drop(b);
        assert!(!pa.exists());
        assert!(!pb.exists());
    }
    #[test]
    fn child_args_carry_gpu_and_flags() {
        let p = paths();
        let a = child_args(&spec_with(&p, 3, 5, 77, None));
        assert_eq!(
            a[0..4],
            [
                OsString::from("SETTINGS"),
                OsString::from("RANDHASH"),
                OsString::from("9"),
                OsString::from("/b/algo.so")
            ]
        );
        assert!(has_pair(&a, "--gpu", "3"));
        assert!(has_pair(&a, "--sub-instance", "5"));
        assert!(has_pair(&a, "--sub-fuel", "77"));
        assert!(has_pair(&a, "--sub-output", "/o/1.sub5.json"));
        assert!(has_pair(&a, "--ptx", "/b/algo.ptx"));
        assert!(!a.iter().any(|x| x == "--hyperparameters"));
    }
    #[test]
    fn child_args_preserve_hyperparameters() {
        let p = paths();
        let h = r#"{"a b":"q\"u ö"}"#;
        let a = child_args(&spec_with(&p, 0, 0, 1, Some(h)));
        let i = a.iter().position(|x| x == "--hyperparameters").unwrap();
        assert_eq!(a[i + 1], OsString::from(h));
    }
}
