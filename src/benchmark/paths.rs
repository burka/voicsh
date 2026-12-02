//! Where benchmark datasets are cached and where results are written.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Environment variable that overrides the dataset cache root.
pub const BENCH_DIR_ENV: &str = "VOICSH_BENCH_DIR";

/// Directory, relative to the main checkout, that caches datasets (gitignored).
const CHECKOUT_CACHE_DIR: &str = ".bench-cache";

/// Dataset cache root, in order of precedence:
///
/// 1. `env_override` (`$VOICSH_BENCH_DIR`)
/// 2. `<main checkout>/.bench-cache`, given the git common dir of the source
///    checkout, so all worktrees of one clone share one cache
/// 3. `<user cache dir>/voicsh/bench`
pub fn cache_root(
    env_override: Option<PathBuf>,
    git_common_dir: Option<PathBuf>,
    user_cache_dir: Option<PathBuf>,
) -> Option<PathBuf> {
    env_override
        .filter(|dir| !dir.as_os_str().is_empty())
        .or_else(|| git_common_dir.map(|dir| main_checkout(&dir).join(CHECKOUT_CACHE_DIR)))
        .or_else(|| user_cache_dir.map(|dir| dir.join("voicsh").join("bench")))
}

/// Dataset cache root for this process: environment, source checkout, user cache.
pub fn default_cache_root() -> Option<PathBuf> {
    cache_root(
        std::env::var_os(BENCH_DIR_ENV).map(PathBuf::from),
        git_common_dir(Path::new(env!("CARGO_MANIFEST_DIR"))),
        dirs::cache_dir(),
    )
}

/// The working tree that owns `git_common_dir`: its parent for `<checkout>/.git`,
/// the directory itself for a bare repository.
fn main_checkout(git_common_dir: &Path) -> PathBuf {
    match git_common_dir.file_name() {
        Some(name) if name == ".git" => git_common_dir
            .parent()
            .map_or_else(|| git_common_dir.to_path_buf(), Path::to_path_buf),
        _ => git_common_dir.to_path_buf(),
    }
}

/// Absolute git common dir of the repository containing `dir`, if any.
///
/// Missing `git`, a deleted directory or no repository all mean "not in a
/// checkout"; the caller then falls back to the user cache.
pub fn git_common_dir(dir: &Path) -> Option<PathBuf> {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8(output.stdout).ok()?;
    let path = path.trim();
    (!path.is_empty()).then(|| PathBuf::from(path))
}

/// Where per-model results go: `<data dir>/voicsh/benchmarks`.
pub fn results_dir(user_data_dir: &Path) -> PathBuf {
    user_data_dir.join("voicsh").join("benchmarks")
}

/// Result file of one model on one language: `<model>.<language>.json`.
pub fn result_file(results_dir: &Path, model: &str, language: &str) -> PathBuf {
    results_dir.join(format!("{model}.{language}.json"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cache_root_precedence() {
        let env = Some(PathBuf::from("/override"));
        let git = Some(PathBuf::from("/src/voicsh/.git"));
        let cache = Some(PathBuf::from("/home/u/.cache"));
        let cases = [
            (
                "env wins",
                env.clone(),
                git.clone(),
                cache.clone(),
                Some("/override"),
            ),
            (
                "empty env ignored",
                Some(PathBuf::new()),
                git.clone(),
                cache.clone(),
                Some("/src/voicsh/.bench-cache"),
            ),
            (
                "checkout next",
                None,
                git.clone(),
                cache.clone(),
                Some("/src/voicsh/.bench-cache"),
            ),
            (
                "bare repo",
                None,
                Some(PathBuf::from("/src/voicsh.git")),
                cache.clone(),
                Some("/src/voicsh.git/.bench-cache"),
            ),
            (
                "user cache last",
                None,
                None,
                cache.clone(),
                Some("/home/u/.cache/voicsh/bench"),
            ),
            ("nothing", None, None, None, None),
        ];
        for (name, env, git, cache, expected) in cases {
            assert_eq!(
                cache_root(env, git, cache),
                expected.map(PathBuf::from),
                "case: {name}"
            );
        }
    }

    #[test]
    fn worktrees_share_the_main_checkout_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let main = tmp.path().join("main");
        let worktree = tmp.path().join("worktree");
        git(tmp.path(), &["init", "--quiet", main.to_str().unwrap()]);
        git(
            &main,
            &[
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--quiet",
                "--allow-empty",
                "-m",
                "init",
            ],
        );
        git(
            &main,
            &["worktree", "add", "--quiet", worktree.to_str().unwrap()],
        );

        let main = main.canonicalize().unwrap();
        for dir in [&main, &worktree.canonicalize().unwrap()] {
            assert_eq!(
                cache_root(None, git_common_dir(dir), None),
                Some(main.join(".bench-cache")),
                "from {}",
                dir.display()
            );
        }
    }

    #[test]
    fn git_common_dir_outside_a_repository_is_none() {
        let tmp = tempfile::tempdir().unwrap();
        let in_repository = Command::new("git")
            .arg("-C")
            .arg(tmp.path())
            .args(["rev-parse", "--git-dir"])
            .output()
            .unwrap()
            .status
            .success();
        assert!(
            !in_repository,
            "precondition: $TMPDIR must not be inside a git repository"
        );
        assert_eq!(git_common_dir(tmp.path()), None);
    }

    #[test]
    fn git_common_dir_of_missing_directory_is_none() {
        let tmp = tempfile::tempdir().unwrap();
        assert_eq!(git_common_dir(&tmp.path().join("missing")), None);
    }

    #[test]
    fn result_file_layout() {
        let dir = results_dir(Path::new("/home/u/.local/share"));
        assert_eq!(dir, PathBuf::from("/home/u/.local/share/voicsh/benchmarks"));
        assert_eq!(
            result_file(&dir, "parakeet-ultra-0.6b-int8", "de"),
            PathBuf::from(
                "/home/u/.local/share/voicsh/benchmarks/parakeet-ultra-0.6b-int8.de.json"
            )
        );
    }

    fn git(dir: &Path, args: &[&str]) {
        let status = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?} failed in {}", dir.display());
    }
}
