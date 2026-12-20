//! The latest llmfit release, and how to upgrade, for `llmfit doctor`.
//!
//! The latest tag is read from the `releases/latest` redirect on github.com,
//! the one `install.sh` reads, so the check stays clear of the API's limit on
//! unauthenticated requests. It is one request with a short timeout, made
//! only by `doctor`, and skipped with `doctor --no-update-check`. llmfit
//! never upgrades itself: the report names the command for the way it was
//! installed, found from the resolved path of the running executable. That
//! path never goes into the report.

use std::path::{Component, Path};
use std::time::Duration;

const LATEST_RELEASE_URL: &str = "https://github.com/AlexsJones/llmfit/releases/latest";
const INSTALL_DOCS_URL: &str = "https://github.com/AlexsJones/llmfit#install";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Where the published container image puts the binary (see `Dockerfile`).
const IMAGE_BINARY_COMPONENTS: [&str; 4] = ["usr", "local", "bin", "llmfit"];

/// What `llmfit doctor` reports on its `Latest release` line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReleaseStatus {
    /// `--no-update-check`: no request was made.
    NotChecked,
    /// The request failed, or did not lead to a release tag.
    Unknown,
    /// This build is the latest release, or newer.
    UpToDate { latest: String },
    /// A newer release is published.
    Newer {
        latest: String,
        method: InstallMethod,
    },
}

impl ReleaseStatus {
    /// The text after `Latest release:` in the report.
    pub fn report_line(&self) -> String {
        match self {
            ReleaseStatus::NotChecked => "not checked (--no-update-check)".to_string(),
            ReleaseStatus::Unknown => "unknown (no release tag read from github.com)".to_string(),
            ReleaseStatus::UpToDate { latest } => format!("{latest} (up to date)"),
            ReleaseStatus::Newer { latest, method } => match method.upgrade_command() {
                Some(command) => format!("{latest} is available, upgrade with `{command}`"),
                None => format!(
                    "{latest} is available, upgrade the way llmfit was installed: \
                     {INSTALL_DOCS_URL}"
                ),
            },
        }
    }
}

/// How the running binary was installed, as far as its path tells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallMethod {
    Homebrew,
    MacPorts,
    Scoop,
    WinGet,
    Cargo,
    UvTool,
    /// `uvx llmfit`, run from an environment in uv's cache.
    Uvx,
    Pipx,
    /// A Python environment llmfit was installed into with pip.
    PythonEnv,
    /// `install.sh` into `/usr/local/bin`.
    InstallScript,
    /// `install.sh` into `~/.local/bin`, with `--local` or without sudo.
    InstallScriptLocal,
    Docker,
    Podman,
    /// A path no single method explains, such as `~/.local/bin` on Linux,
    /// where both `install.sh --local` and `pip install --user` put it.
    Unknown,
}

impl InstallMethod {
    /// The command that upgrades llmfit for this method, for the user to run.
    pub fn upgrade_command(self) -> Option<&'static str> {
        Some(match self {
            InstallMethod::Homebrew => "brew upgrade llmfit",
            InstallMethod::MacPorts => "sudo port selfupdate && sudo port upgrade llmfit",
            InstallMethod::Scoop => "scoop update llmfit",
            InstallMethod::WinGet => "winget upgrade --exact --id AlexsJones.llmfit",
            InstallMethod::Cargo => "cargo install llmfit",
            InstallMethod::UvTool => "uv tool install -U llmfit",
            InstallMethod::Uvx => "uvx llmfit@latest",
            InstallMethod::Pipx => "pipx upgrade llmfit",
            InstallMethod::PythonEnv => "pip install -U llmfit",
            InstallMethod::InstallScript => "curl -fsSL https://llmfit.axjns.dev/install.sh | sh",
            InstallMethod::InstallScriptLocal => {
                "curl -fsSL https://llmfit.axjns.dev/install.sh | sh -s -- --local"
            }
            InstallMethod::Docker => "docker pull ghcr.io/alexsjones/llmfit",
            InstallMethod::Podman => "podman pull ghcr.io/alexsjones/llmfit",
            InstallMethod::Unknown => return None,
        })
    }
}

/// The `Latest release` status for `doctor`. With `skip`, no request is made.
pub fn release_status(current_version: &str, skip: bool) -> ReleaseStatus {
    release_status_with(
        current_version,
        skip,
        fetch_latest_tag,
        detect_install_method,
    )
}

fn release_status_with(
    current_version: &str,
    skip: bool,
    fetch_latest_tag: impl FnOnce() -> Option<String>,
    detect_method: impl FnOnce() -> InstallMethod,
) -> ReleaseStatus {
    if skip {
        return ReleaseStatus::NotChecked;
    }
    let Some(latest) = fetch_latest_tag() else {
        return ReleaseStatus::Unknown;
    };
    let (Some(current), Some(newest)) = (parse_version(current_version), parse_version(&latest))
    else {
        return ReleaseStatus::Unknown;
    };
    let latest = latest.trim_start_matches('v').to_string();
    if newest > current {
        ReleaseStatus::Newer {
            latest,
            method: detect_method(),
        }
    } else {
        ReleaseStatus::UpToDate { latest }
    }
}

/// `X.Y.Z`, with or without a leading `v`, as the release tags are written.
fn parse_version(version: &str) -> Option<(u64, u64, u64)> {
    let mut parts = version.trim().trim_start_matches('v').split('.');
    let parsed = (
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
    );
    parts.next().is_none().then_some(parsed)
}

/// The tag in the `Location` of the `releases/latest` redirect, which points
/// at `.../releases/tag/<tag>`.
fn tag_from_location(location: &str) -> Option<String> {
    let (_, tag) = location.rsplit_once("/releases/tag/")?;
    let tag = tag.trim_end_matches('/');
    parse_version(tag).map(|_| tag.to_string())
}

/// One request, redirect not followed: the tag is in its `Location`. Any
/// failure, offline included, is `None`.
fn fetch_latest_tag() -> Option<String> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(REQUEST_TIMEOUT))
        .max_redirects(0)
        .build()
        .into();
    let response = agent.get(LATEST_RELEASE_URL).call().ok()?;
    if !response.status().is_redirection() {
        return None;
    }
    let location = response.headers().get("location")?.to_str().ok()?;
    tag_from_location(location)
}

fn detect_install_method() -> InstallMethod {
    // Podman writes /run/.containerenv, Docker writes /.dockerenv.
    let container = if Path::new("/run/.containerenv").exists() {
        Some(InstallMethod::Podman)
    } else if Path::new("/.dockerenv").exists() {
        Some(InstallMethod::Docker)
    } else {
        None
    };
    let Ok(exe) = std::env::current_exe() else {
        return InstallMethod::Unknown;
    };
    // Package managers link the binary from their own tree (Homebrew's
    // `bin/llmfit` into its Cellar), so the resolved path is the one to read.
    let exe = exe.canonicalize().unwrap_or(exe);
    let has_pyvenv_cfg = exe
        .parent()
        .and_then(Path::parent)
        .is_some_and(|env| env.join("pyvenv.cfg").exists());
    method_from_components(
        &path_components(&exe),
        std::env::consts::OS,
        has_pyvenv_cfg,
        container,
    )
}

/// The path's directory and file names, lowercased. Drive prefixes and the
/// root are left out, so Windows and Unix paths compare the same way.
fn path_components(path: &Path) -> Vec<String> {
    path.components()
        .filter_map(|component| match component {
            Component::Normal(name) => Some(name.to_string_lossy().to_lowercase()),
            _ => None,
        })
        .collect()
}

/// `needle` appears in `components` as consecutive names.
fn has_run(components: &[String], needle: &[&str]) -> bool {
    components
        .windows(needle.len())
        .any(|window| window.iter().zip(needle).all(|(a, b)| a == b))
}

/// The install method from the executable's path components.
///
/// `container` is the runtime when the process runs in one; it only counts
/// for the binary at the image's path, so a binary installed some other way
/// inside a container keeps that way's command.
fn method_from_components(
    components: &[String],
    os: &str,
    has_pyvenv_cfg: bool,
    container: Option<InstallMethod>,
) -> InstallMethod {
    let n = components.len();
    // The directory holding the binary, and the one above it.
    let dir = n.checked_sub(2).map(|i| components[i].as_str());
    let above = n.checked_sub(3).map(|i| components[i].as_str());

    if let Some(runtime) = container
        && components == IMAGE_BINARY_COMPONENTS
    {
        return runtime;
    }
    if components.iter().any(|name| name == "cellar") {
        return InstallMethod::Homebrew;
    }
    if os == "macos" && components.starts_with(&["opt".to_string(), "local".to_string()]) {
        return InstallMethod::MacPorts;
    }
    if has_run(components, &["scoop", "apps"]) {
        return InstallMethod::Scoop;
    }
    if has_run(components, &["winget", "packages"]) || has_run(components, &["winget", "links"]) {
        return InstallMethod::WinGet;
    }
    if above == Some(".cargo") && dir == Some("bin") {
        return InstallMethod::Cargo;
    }
    if has_run(components, &["uv", "tools"]) || has_run(components, &["uv", "data", "tools"]) {
        return InstallMethod::UvTool;
    }
    // uv's cache: ~/.cache/uv on Linux and macOS, ...\uv\cache on Windows.
    // Its environments are virtualenvs too, so this comes before them.
    if has_run(components, &[".cache", "uv"]) || has_run(components, &["uv", "cache"]) {
        return InstallMethod::Uvx;
    }
    if has_run(components, &["pipx", "venvs"]) {
        return InstallMethod::Pipx;
    }
    if has_pyvenv_cfg
        // pip --user on macOS: ~/Library/Python/3.x/bin
        || has_run(components, &["library", "python"])
        // pip on Windows: ...\Python312\Scripts
        || (dir == Some("scripts") && above.is_some_and(|name| name.starts_with("python")))
    {
        return InstallMethod::PythonEnv;
    }
    if above == Some(".local") && dir == Some("bin") {
        // install.sh writes here on macOS and Linux, but on Linux so does
        // pip install --user, and on Windows uv and pipx copy their tools
        // here: only macOS, where pip uses ~/Library, is clear.
        return if os == "macos" {
            InstallMethod::InstallScriptLocal
        } else {
            InstallMethod::Unknown
        };
    }
    if os != "windows" && components == ["usr", "local", "bin", "llmfit"] {
        return InstallMethod::InstallScript;
    }
    InstallMethod::Unknown
}

#[cfg(test)]
mod tests {
    use super::*;

    fn components(path: &str) -> Vec<String> {
        path.split('/')
            .filter(|name| !name.is_empty())
            .map(str::to_lowercase)
            .collect()
    }

    fn method(path: &str, os: &str) -> InstallMethod {
        method_from_components(&components(path), os, false, None)
    }

    #[test]
    fn tag_comes_from_the_release_redirect() {
        assert_eq!(
            tag_from_location("https://github.com/AlexsJones/llmfit/releases/tag/v1.1.26"),
            Some("v1.1.26".to_string())
        );
        // No release published: GitHub sends the releases page instead.
        assert_eq!(
            tag_from_location("https://github.com/AlexsJones/llmfit/releases"),
            None
        );
        assert_eq!(
            tag_from_location("https://github.com/AlexsJones/llmfit/releases/tag/nightly"),
            None
        );
    }

    #[test]
    fn versions_compare_by_number() {
        assert!(parse_version("1.1.10") > parse_version("v1.1.9"));
        assert_eq!(parse_version("v1.2.3"), Some((1, 2, 3)));
        assert_eq!(parse_version("1.2"), None);
        assert_eq!(parse_version("1.2.3.4"), None);
        assert_eq!(parse_version("1.2.3-rc.1"), None);
    }

    #[test]
    fn skipping_makes_no_request() {
        let status = release_status_with(
            "1.1.26",
            true,
            || panic!("--no-update-check must not make a request"),
            || panic!("nothing to detect without a newer release"),
        );
        assert_eq!(status, ReleaseStatus::NotChecked);
        assert_eq!(status.report_line(), "not checked (--no-update-check)");
    }

    #[test]
    fn a_failed_request_is_unknown_not_an_error() {
        let status = release_status_with("1.1.26", false, || None, || InstallMethod::Cargo);
        assert_eq!(status, ReleaseStatus::Unknown);
        assert!(status.report_line().starts_with("unknown"));
    }

    #[test]
    fn same_or_older_release_is_up_to_date() {
        for latest in ["v1.1.26", "v1.1.25"] {
            let status = release_status_with(
                "1.1.26",
                false,
                || Some(latest.to_string()),
                || panic!("the install method only matters for an upgrade"),
            );
            assert!(
                matches!(status, ReleaseStatus::UpToDate { .. }),
                "{status:?}"
            );
            assert!(status.report_line().ends_with("(up to date)"));
        }
    }

    #[test]
    fn newer_release_names_the_upgrade_command() {
        let status = release_status_with(
            "1.1.9",
            false,
            || Some("v1.1.10".to_string()),
            || InstallMethod::Homebrew,
        );
        assert_eq!(
            status.report_line(),
            "1.1.10 is available, upgrade with `brew upgrade llmfit`"
        );
    }

    #[test]
    fn newer_release_with_an_unclear_method_points_to_the_readme() {
        let status = release_status_with(
            "1.1.9",
            false,
            || Some("v1.1.10".to_string()),
            || InstallMethod::Unknown,
        );
        let line = status.report_line();
        assert!(line.contains(INSTALL_DOCS_URL), "{line}");
        assert!(!line.contains('`'), "{line}");
    }

    #[test]
    fn every_known_method_has_a_command() {
        use InstallMethod::*;
        for method in [
            Homebrew,
            MacPorts,
            Scoop,
            WinGet,
            Cargo,
            UvTool,
            Uvx,
            Pipx,
            PythonEnv,
            InstallScript,
            InstallScriptLocal,
            Docker,
            Podman,
        ] {
            assert!(method.upgrade_command().is_some(), "{method:?}");
        }
        assert_eq!(Unknown.upgrade_command(), None);
    }

    #[test]
    fn unix_install_paths() {
        use InstallMethod::*;
        let cases = [
            (
                "/opt/homebrew/Cellar/llmfit/1.1.26/bin/llmfit",
                "macos",
                Homebrew,
            ),
            (
                "/usr/local/Cellar/llmfit/1.1.26/bin/llmfit",
                "macos",
                Homebrew,
            ),
            (
                "/home/linuxbrew/.linuxbrew/Cellar/llmfit/1.1.26/bin/llmfit",
                "linux",
                Homebrew,
            ),
            ("/opt/local/bin/llmfit", "macos", MacPorts),
            ("/opt/local/bin/llmfit", "linux", Unknown),
            ("/home/u/.cargo/bin/llmfit", "linux", Cargo),
            (
                "/home/u/.local/share/uv/tools/llmfit/bin/llmfit",
                "linux",
                UvTool,
            ),
            (
                "/home/u/.cache/uv/archive-v0/AbC123/bin/llmfit",
                "linux",
                Uvx,
            ),
            (
                "/Users/u/.cache/uv/archive-v0/AbC123/bin/llmfit",
                "macos",
                Uvx,
            ),
            (
                "/home/u/.local/share/pipx/venvs/llmfit/bin/llmfit",
                "linux",
                Pipx,
            ),
            (
                "/Users/u/Library/Python/3.12/bin/llmfit",
                "macos",
                PythonEnv,
            ),
            ("/usr/local/bin/llmfit", "linux", InstallScript),
            ("/usr/local/bin/llmfit", "macos", InstallScript),
            ("/Users/u/.local/bin/llmfit", "macos", InstallScriptLocal),
            // install.sh --local and pip install --user both write here.
            ("/home/u/.local/bin/llmfit", "linux", Unknown),
            ("/home/u/src/llmfit/target/release/llmfit", "linux", Unknown),
            ("/usr/bin/llmfit", "linux", Unknown),
        ];
        for (path, os, expected) in cases {
            assert_eq!(method(path, os), expected, "{path} on {os}");
        }
    }

    #[test]
    fn windows_install_paths() {
        use InstallMethod::*;
        // Components as Path::components gives them on Windows: the drive
        // prefix and the root are dropped, the names keep their case.
        let cases: [(&[&str], InstallMethod); 7] = [
            (
                &[
                    "Users",
                    "u",
                    "scoop",
                    "apps",
                    "llmfit",
                    "1.1.26",
                    "llmfit.exe",
                ],
                Scoop,
            ),
            (
                &[
                    "Users",
                    "u",
                    "AppData",
                    "Local",
                    "Microsoft",
                    "WinGet",
                    "Packages",
                    "AlexsJones.llmfit_Microsoft.Winget.Source_8wekyb3d8bbwe",
                    "llmfit.exe",
                ],
                WinGet,
            ),
            (&["Users", "u", ".cargo", "bin", "llmfit.exe"], Cargo),
            (
                &[
                    "Users",
                    "u",
                    "AppData",
                    "Roaming",
                    "uv",
                    "data",
                    "tools",
                    "llmfit",
                    "Scripts",
                    "llmfit.exe",
                ],
                UvTool,
            ),
            (
                &[
                    "Users",
                    "u",
                    "AppData",
                    "Local",
                    "uv",
                    "cache",
                    "archive-v0",
                    "AbC123",
                    "Scripts",
                    "llmfit.exe",
                ],
                Uvx,
            ),
            (
                &[
                    "Users",
                    "u",
                    "AppData",
                    "Roaming",
                    "Python",
                    "Python312",
                    "Scripts",
                    "llmfit.exe",
                ],
                PythonEnv,
            ),
            (&["Users", "u", "Downloads", "llmfit.exe"], Unknown),
        ];
        for (names, expected) in cases {
            let lowered: Vec<String> = names.iter().map(|name| name.to_lowercase()).collect();
            assert_eq!(
                method_from_components(&lowered, "windows", false, None),
                expected,
                "{names:?}"
            );
        }
    }

    #[test]
    fn a_virtualenv_is_a_python_install() {
        assert_eq!(
            method_from_components(
                &components("/home/u/proj/.venv/bin/llmfit"),
                "linux",
                true,
                None
            ),
            InstallMethod::PythonEnv
        );
        // uvx runs from a virtualenv too, in uv's cache.
        assert_eq!(
            method_from_components(
                &components("/home/u/.cache/uv/archive-v0/AbC123/bin/llmfit"),
                "linux",
                true,
                None
            ),
            InstallMethod::Uvx
        );
    }

    #[test]
    fn a_container_counts_only_for_the_image_binary() {
        let image = components("/usr/local/bin/llmfit");
        assert_eq!(
            method_from_components(&image, "linux", false, Some(InstallMethod::Docker)),
            InstallMethod::Docker
        );
        assert_eq!(
            method_from_components(&image, "linux", false, Some(InstallMethod::Podman)),
            InstallMethod::Podman
        );
        // Homebrew inside a toolbox container is still Homebrew.
        assert_eq!(
            method_from_components(
                &components("/home/linuxbrew/.linuxbrew/Cellar/llmfit/1.1.26/bin/llmfit"),
                "linux",
                false,
                Some(InstallMethod::Podman)
            ),
            InstallMethod::Homebrew
        );
    }

    #[test]
    fn path_components_drop_the_root_and_lowercase() {
        assert_eq!(
            path_components(Path::new("/opt/homebrew/Cellar/llmfit/bin/llmfit")),
            components("/opt/homebrew/cellar/llmfit/bin/llmfit")
        );
    }

    // The real Path parser on Windows: backslashes, a drive letter, and the
    // verbatim prefix canonicalize adds.
    #[test]
    #[cfg(windows)]
    fn windows_paths_parse_by_component() {
        for path in [
            r"C:\Users\u\scoop\apps\llmfit\1.1.26\llmfit.exe",
            r"\\?\C:\Users\u\scoop\apps\llmfit\1.1.26\llmfit.exe",
        ] {
            assert_eq!(
                method_from_components(&path_components(Path::new(path)), "windows", false, None),
                InstallMethod::Scoop,
                "{path}"
            );
        }
    }
}
