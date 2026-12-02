//! GNOME Shell extension install and uninstall logic.
//!
//! GNOME Shell scans the extension directories once, at startup
//! (`ExtensionManager._loadExtensions` in gnome-shell's `js/ui/extensionSystem.js`).
//! An extension the running shell has already discovered is activated live by
//! adding it to `enabled-extensions`; a newly created extension directory stays
//! invisible to the running shell until it starts again (on Wayland: the next
//! login). [`activate`] decides which case applies and verifies the result.

use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

const EXTENSION_JS: &str = include_str!("../gnome/voicsh@voic.sh/extension.js");
const METADATA_JSON: &str = include_str!("../gnome/voicsh@voic.sh/metadata.json");
const STYLESHEET_CSS: &str = include_str!("../gnome/voicsh@voic.sh/stylesheet.css");
const GSCHEMA_XML: &str =
    include_str!("../gnome/voicsh@voic.sh/schemas/org.gnome.shell.extensions.voicsh.gschema.xml");

const EXTENSION_UUID: &str = "voicsh@voic.sh";

const SHELL_SCHEMA: &str = "org.gnome.shell";
const ENABLED_EXTENSIONS_KEY: &str = "enabled-extensions";
const DISABLED_EXTENSIONS_KEY: &str = "disabled-extensions";
const DISABLE_USER_EXTENSIONS_KEY: &str = "disable-user-extensions";

/// How often GNOME Shell is asked whether it has activated the extension, and
/// how long to wait between asks. Activation takes milliseconds; the budget
/// only absorbs a busy shell.
const ACTIVATION_POLLS: usize = 20;
const ACTIVATION_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Next step for when GNOME settings cannot be written from this process.
const MANUAL_ENABLE_HINT: &str = "Is GNOME Shell installed? From inside your GNOME session, run: gnome-extensions enable voicsh@voic.sh";

/// Install the GNOME Shell extension and systemd user service.
pub fn install_gnome_extension() -> Result<()> {
    // Migration: clean up old extension directory (voicsh@voicsh.dev → voicsh@voic.sh).
    remove_old_extension_dir();

    // Step 1: Install systemd user service
    eprintln!("Installing systemd service...");
    crate::systemd::install_and_activate()?;

    // Step 2: Install GNOME extension
    eprintln!("Installing GNOME extension...");
    let runner = SystemRunner;
    let before = query_extension(&runner);
    let code_changed = install_extension_files(&runner)?;

    // Step 3: Enable it and report whether the running shell activated it
    let activation = activate(&runner, &before, code_changed, &|| {
        std::thread::sleep(ACTIVATION_POLL_INTERVAL)
    })?;
    let session_is_x11 = std::env::var("XDG_SESSION_TYPE").is_ok_and(|kind| kind == "x11");
    let message = activation.message(session_is_x11);
    if let Activation::Failed(_) = activation {
        anyhow::bail!(message);
    }
    println!("{message}");

    Ok(())
}

/// Uninstall the GNOME Shell extension and systemd user service.
pub fn uninstall_gnome_extension() -> Result<()> {
    eprintln!("Stopping and removing systemd service...");
    let service_removed = crate::systemd::stop_and_disable()?;

    eprintln!("Removing GNOME extension...");
    let extension = remove_extension(&SystemRunner, &get_extension_dir()?)?;

    let session_is_x11 = std::env::var("XDG_SESSION_TYPE").is_ok_and(|kind| kind == "x11");
    let uninstall = Uninstall {
        service_removed,
        extension,
    };
    println!("{}", uninstall.message(session_is_x11));

    Ok(())
}

/// The shell step that reloads extensions. X11 sessions (GNOME 49 and older)
/// can restart the shell in place; Wayland sessions restart it only by
/// logging in again.
fn restart_step(session_is_x11: bool) -> &'static str {
    if session_is_x11 {
        "Restart GNOME Shell (Alt+F2, type r, Enter) or log out and back in"
    } else {
        "Log out and back in"
    }
}

/// What uninstalling did to the extension.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ExtensionRemoval {
    /// Whether an extension directory existed and was deleted.
    files_removed: bool,
    /// What the running shell knew before the files were deleted; an
    /// `Active` extension keeps running until the shell restarts.
    shell_view: ShellView,
}

/// Delete the extension directory, recording what the running shell knew
/// before.
///
/// The extension is deliberately neither disabled (`gnome-extensions
/// disable`) nor dropped from `enabled-extensions`: either would make the
/// shell take the indicator down silently. Left running, the indicator
/// notices its deleted files and tells the user that the extension was
/// uninstalled and how to finish (see `indicatorState` in `extension.js`).
fn remove_extension(runner: &dyn CommandRunner, extension_dir: &Path) -> Result<ExtensionRemoval> {
    let shell_view = query_extension(runner);
    let files_removed = extension_dir.exists();
    if files_removed {
        fs::remove_dir_all(extension_dir).with_context(|| {
            format!(
                "Failed to remove the extension directory {}. Delete it by hand, then rerun: voicsh uninstall-gnome-extension",
                extension_dir.display()
            )
        })?;
    }
    Ok(ExtensionRemoval {
        files_removed,
        shell_view,
    })
}

/// Outcome of `voicsh uninstall-gnome-extension`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Uninstall {
    /// Whether a `voicsh.service` unit file was installed and removed.
    service_removed: bool,
    extension: ExtensionRemoval,
}

impl Uninstall {
    /// What was removed and what stays until GNOME Shell restarts.
    fn message(&self, session_is_x11: bool) -> String {
        let service_name = crate::systemd::SERVICE_NAME;
        let service = if self.service_removed {
            format!("Stopped and removed {service_name}.")
        } else {
            format!("No {service_name} was installed.")
        };
        let ExtensionRemoval {
            files_removed,
            shell_view,
        } = &self.extension;
        let removed = if *files_removed {
            "Removed the GNOME extension."
        } else {
            "No GNOME extension files were found."
        };
        let restart = restart_step(session_is_x11);
        match shell_view {
            ShellView::Discovered(ExtensionState::Active) => format!(
                "{service}\n{removed} GNOME Shell keeps running the loaded extension until it restarts, \
                 so the voicsh indicator stays in the panel, inactive. {restart} to remove it."
            ),
            ShellView::Unreachable if *files_removed => format!(
                "{service}\n{removed} No running GNOME Shell answered from this session. \
                 A GNOME session that still shows the voicsh indicator keeps it until GNOME Shell \
                 restarts. {restart} there to remove it."
            ),
            _ => format!("{service}\n{removed}"),
        }
    }
}

/// Captured result of an external command.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CommandOutput {
    success: bool,
    stdout: String,
    stderr: String,
}

/// Runs external programs. Injected so the install logic is testable without
/// a GNOME session.
trait CommandRunner {
    fn run(&self, program: &str, args: &[&str]) -> std::io::Result<CommandOutput>;
}

/// Runs real processes under the C locale, so the output parsed here
/// (`gnome-extensions info` labels are translated) is stable.
struct SystemRunner;

impl CommandRunner for SystemRunner {
    fn run(&self, program: &str, args: &[&str]) -> std::io::Result<CommandOutput> {
        let output = Command::new(program)
            .args(args)
            .env("LC_ALL", "C")
            .output()?;
        Ok(CommandOutput {
            success: output.status.success(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }
}

/// An extension's state as GNOME Shell reports it (`gnome-extensions info`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExtensionState {
    Active,
    /// Discovered but its code was never loaded (it was not enabled at startup).
    Initialized,
    /// `ERROR` or `OUT OF DATE`: the shell will not activate it this session.
    Failed(String),
    /// Transitional or other states (`INACTIVE`, `ACTIVATING`, ...).
    Other(String),
}

impl ExtensionState {
    fn parse(label: &str) -> Self {
        match label {
            "ACTIVE" => Self::Active,
            "INITIALIZED" => Self::Initialized,
            "ERROR" | "OUT OF DATE" => Self::Failed(label.to_string()),
            other => Self::Other(other.to_string()),
        }
    }
}

/// What the running GNOME Shell knows about the extension.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ShellView {
    /// No GNOME Shell answered (not inside a GNOME session, or not installed).
    Unreachable,
    /// The shell runs but has not discovered the extension directory.
    Undiscovered,
    Discovered(ExtensionState),
}

/// Ask the running GNOME Shell about the extension via `gnome-extensions info`.
fn query_extension(runner: &dyn CommandRunner) -> ShellView {
    match runner.run("gnome-extensions", &["info", EXTENSION_UUID]) {
        Ok(output) if output.success => ShellView::Discovered(parse_info_state(&output.stdout)),
        // gnome-extensions prints `Extension “<uuid>” doesn't exist` when the shell
        // answered but does not know the UUID; it prints nothing or a connection
        // error when no shell answered.
        Ok(output) if output.stderr.contains("exist") => ShellView::Undiscovered,
        Ok(_) | Err(_) => ShellView::Unreachable,
    }
}

/// Extract the `State:` line from `gnome-extensions info` output.
fn parse_info_state(info: &str) -> ExtensionState {
    info.lines()
        .find_map(|line| line.trim().strip_prefix("State:"))
        .map_or(ExtensionState::Other("UNKNOWN".to_string()), |label| {
            ExtensionState::parse(label.trim())
        })
}

/// Why the panel indicator appears only after GNOME Shell restarts.
#[derive(Debug, Clone, PartialEq, Eq)]
enum RestartReason {
    /// The shell started before the extension directory existed.
    NewInstall,
    /// The shell keeps the previously loaded extension code until it exits.
    CodeUpdated,
    /// No running shell could be asked.
    ShellUnreachable,
}

/// Outcome of enabling the installed extension.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Activation {
    Active,
    AfterShellRestart(RestartReason),
    BlockedByKillSwitch,
    /// The shell reported a state it will not leave this session.
    Failed(String),
    /// Still not active after the polling budget; holds the last state seen.
    Pending(String),
}

impl Activation {
    /// The line telling the user what happened and, if needed, what to do next.
    fn message(&self, session_is_x11: bool) -> String {
        let restart = restart_step(session_is_x11);
        match self {
            Self::Active => "Panel indicator active.".to_string(),
            Self::AfterShellRestart(RestartReason::NewInstall) => format!(
                "{restart} to show the panel indicator: GNOME Shell discovers newly installed extensions only when it starts."
            ),
            Self::AfterShellRestart(RestartReason::CodeUpdated) => format!(
                "{restart} to load the updated panel indicator: GNOME Shell keeps the previous extension code until it restarts."
            ),
            Self::AfterShellRestart(RestartReason::ShellUnreachable) => {
                "Extension enabled; the panel indicator appears at your next GNOME login \
                 (no running GNOME Shell answered from this session)."
                    .to_string()
            }
            Self::BlockedByKillSwitch => format!(
                "Extension enabled, but GNOME keeps all user extensions off \
                 ({DISABLE_USER_EXTENSIONS_KEY}=true), so the panel indicator stays hidden.\n\
                 Turn user extensions on (this re-activates your other user extensions too), then rerun the install:\n\
                 \x20\x20gsettings set {SHELL_SCHEMA} {DISABLE_USER_EXTENSIONS_KEY} false\n\
                 \x20\x20voicsh install-gnome-extension"
            ),
            Self::Failed(state) => format!(
                "GNOME Shell could not activate the extension (state: {state}). \
                 See why with: journalctl --user -b -g {EXTENSION_UUID} — then log out and back in."
            ),
            Self::Pending(state) => format!(
                "Extension enabled, but GNOME Shell has not activated it yet (state: {state}). \
                 Check with: gnome-extensions info {EXTENSION_UUID} — log out and back in if it stays inactive."
            ),
        }
    }
}

/// Enable the extension and determine whether the running shell activated it.
///
/// `before` is the shell's view of the extension before the files were
/// written; `code_changed` tells whether the install changed them. `pause`
/// waits between activation polls.
fn activate(
    runner: &dyn CommandRunner,
    before: &ShellView,
    code_changed: bool,
    pause: &dyn Fn(),
) -> Result<Activation> {
    let kill_switch_on = user_extensions_globally_disabled(runner)?;
    // The settings are the shell's source of truth: a discovered extension is
    // activated live on change, an undiscovered one at the next shell start.
    enable_in_settings(runner)?;

    if kill_switch_on {
        return Ok(Activation::BlockedByKillSwitch);
    }
    Ok(match before {
        ShellView::Unreachable => Activation::AfterShellRestart(RestartReason::ShellUnreachable),
        ShellView::Undiscovered => Activation::AfterShellRestart(RestartReason::NewInstall),
        ShellView::Discovered(state) if code_changed && *state != ExtensionState::Initialized => {
            Activation::AfterShellRestart(RestartReason::CodeUpdated)
        }
        ShellView::Discovered(_) => wait_for_activation(runner, pause),
    })
}

/// Poll the shell until it reports the extension active or failed.
fn wait_for_activation(runner: &dyn CommandRunner, pause: &dyn Fn()) -> Activation {
    let mut last_state = String::from("UNKNOWN");
    for poll in 0..ACTIVATION_POLLS {
        if poll > 0 {
            pause();
        }
        match query_extension(runner) {
            ShellView::Discovered(ExtensionState::Active) => return Activation::Active,
            ShellView::Discovered(ExtensionState::Failed(state)) => {
                return Activation::Failed(state);
            }
            ShellView::Discovered(ExtensionState::Initialized) => {
                last_state = "INITIALIZED".to_string();
            }
            ShellView::Discovered(ExtensionState::Other(state)) => last_state = state,
            ShellView::Undiscovered | ShellView::Unreachable => {
                last_state = "not reported by GNOME Shell".to_string();
            }
        }
    }
    Activation::Pending(last_state)
}

/// GNOME's `org.gnome.shell disable-user-extensions` is a global kill-switch:
/// while it is `true`, every user-installed extension stays inactive whatever
/// `enabled-extensions` says. We don't flip it automatically — it affects all
/// of the user's extensions — but report it with the exact fix.
fn user_extensions_globally_disabled(runner: &dyn CommandRunner) -> Result<bool> {
    let value = gsettings_get(runner, DISABLE_USER_EXTENSIONS_KEY)?;
    // gsettings prints the boolean as `true`/`false` with a trailing newline.
    Ok(value.trim() == "true")
}

/// Add the extension to `enabled-extensions` and drop it from
/// `disabled-extensions` (which takes precedence) — what
/// `gnome-extensions enable` does, but also for an extension the running
/// shell has not discovered yet, where `gnome-extensions enable` refuses and
/// saves nothing.
fn enable_in_settings(runner: &dyn CommandRunner) -> Result<()> {
    let mut enabled = gsettings_get_strv(runner, ENABLED_EXTENSIONS_KEY)?;
    if !enabled.iter().any(|uuid| uuid == EXTENSION_UUID) {
        enabled.push(EXTENSION_UUID.to_string());
        gsettings_set_strv(runner, ENABLED_EXTENSIONS_KEY, &enabled)?;
        // Without a session bus, gsettings falls back to an in-memory backend
        // that saves nothing yet exits successfully, so read the value back.
        anyhow::ensure!(
            gsettings_get_strv(runner, ENABLED_EXTENSIONS_KEY)?
                .iter()
                .any(|uuid| uuid == EXTENSION_UUID),
            "GNOME did not save {SHELL_SCHEMA} {ENABLED_EXTENSIONS_KEY}. {MANUAL_ENABLE_HINT}"
        );
    }

    let disabled = gsettings_get_strv(runner, DISABLED_EXTENSIONS_KEY)?;
    if disabled.iter().any(|uuid| uuid == EXTENSION_UUID) {
        let remaining: Vec<String> = disabled
            .into_iter()
            .filter(|uuid| uuid != EXTENSION_UUID)
            .collect();
        gsettings_set_strv(runner, DISABLED_EXTENSIONS_KEY, &remaining)?;
    }
    Ok(())
}

fn gsettings_get(runner: &dyn CommandRunner, key: &str) -> Result<String> {
    let output = runner
        .run("gsettings", &["get", SHELL_SCHEMA, key])
        .with_context(|| format!("Failed to run gsettings. {MANUAL_ENABLE_HINT}"))?;
    anyhow::ensure!(
        output.success,
        "gsettings could not read {SHELL_SCHEMA} {key}: {}. {MANUAL_ENABLE_HINT}",
        output.stderr.trim()
    );
    Ok(output.stdout)
}

fn gsettings_get_strv(runner: &dyn CommandRunner, key: &str) -> Result<Vec<String>> {
    let raw = gsettings_get(runner, key)?;
    parse_strv(&raw).with_context(|| {
        format!(
            "Unexpected value for {SHELL_SCHEMA} {key}: {}. {MANUAL_ENABLE_HINT}",
            raw.trim()
        )
    })
}

fn gsettings_set_strv(runner: &dyn CommandRunner, key: &str, values: &[String]) -> Result<()> {
    let value = format_strv(values);
    let output = runner
        .run("gsettings", &["set", SHELL_SCHEMA, key, &value])
        .with_context(|| format!("Failed to run gsettings. {MANUAL_ENABLE_HINT}"))?;
    anyhow::ensure!(
        output.success,
        "gsettings could not write {SHELL_SCHEMA} {key}: {}. {MANUAL_ENABLE_HINT}",
        output.stderr.trim()
    );
    Ok(())
}

/// Parse the GVariant text form of a string list as printed by `gsettings get`
/// (`['a@b', 'c@d']`, or `@as []` when empty). Extension UUIDs never contain
/// quotes, commas or backslashes; anything else is rejected rather than
/// guessed, so the setting is never rewritten from a misread value.
fn parse_strv(raw: &str) -> Option<Vec<String>> {
    let raw = raw.trim();
    let list = raw.strip_prefix("@as ").unwrap_or(raw);
    let items = list.strip_prefix('[')?.strip_suffix(']')?.trim();
    if items.is_empty() {
        return Some(Vec::new());
    }
    items.split(',').map(|item| unquote(item.trim())).collect()
}

fn unquote(item: &str) -> Option<String> {
    let body = ['\'', '"'].into_iter().find_map(|quote| {
        item.strip_prefix(quote)
            .and_then(|rest| rest.strip_suffix(quote))
    })?;
    (!body.contains(['\'', '"', '\\'])).then(|| body.to_string())
}

/// Inverse of [`parse_strv`] for values it accepted.
fn format_strv(values: &[String]) -> String {
    let quoted: Vec<String> = values.iter().map(|value| format!("'{value}'")).collect();
    format!("[{}]", quoted.join(", "))
}

/// Write the extension files and compile its schema. Returns whether any file
/// content changed.
fn install_extension_files(runner: &dyn CommandRunner) -> Result<bool> {
    let extension_dir = get_extension_dir()?;
    let code_changed = write_extension_files(&extension_dir)?;
    compile_schemas(runner, &extension_dir.join("schemas"))?;
    Ok(code_changed)
}

fn compile_schemas(runner: &dyn CommandRunner, schemas_dir: &Path) -> Result<()> {
    let schemas_dir = schemas_dir.to_str().with_context(|| {
        format!(
            "Extension schema path is not valid UTF-8: {}. Set XDG_DATA_HOME to a UTF-8 path",
            schemas_dir.display()
        )
    })?;
    let output = runner
        .run("glib-compile-schemas", &[schemas_dir])
        .context(
            "glib-compile-schemas not found. Install glib-2.0 development tools (e.g., libglib2.0-dev on Debian/Ubuntu)",
        )?;
    anyhow::ensure!(
        output.success,
        "glib-compile-schemas failed: {}. Is glib-2.0 installed?",
        output.stderr.trim()
    );
    Ok(())
}

/// Write the embedded extension files into `extension_dir`, creating it.
/// Returns whether any file content changed.
fn write_extension_files(extension_dir: &Path) -> Result<bool> {
    let schemas_dir = extension_dir.join("schemas");
    fs::create_dir_all(&schemas_dir).context("Failed to create extension directories")?;

    let files = [
        (extension_dir.join("extension.js"), EXTENSION_JS),
        (extension_dir.join("metadata.json"), METADATA_JSON),
        (extension_dir.join("stylesheet.css"), STYLESHEET_CSS),
        (
            schemas_dir.join("org.gnome.shell.extensions.voicsh.gschema.xml"),
            GSCHEMA_XML,
        ),
    ];
    let mut changed = false;
    for (path, content) in &files {
        changed |= write_if_changed(path, content)?;
    }
    Ok(changed)
}

/// Write `content` to `path` unless it already holds exactly that. Returns
/// whether it wrote. An unreadable file counts as changed; the write then
/// reports any real problem.
fn write_if_changed(path: &Path, content: &str) -> Result<bool> {
    if fs::read_to_string(path).is_ok_and(|existing| existing == content) {
        return Ok(false);
    }
    fs::write(path, content).with_context(|| format!("Failed to write {}", path.display()))?;
    Ok(true)
}

/// Migration: remove the old `voicsh@voicsh.dev` extension directory.
/// This cleanup can be removed after a few releases.
fn remove_old_extension_dir() {
    if let Some(extensions_dir) = extensions_dir_from(|key| std::env::var(key).ok()) {
        remove_old_extension_from(&extensions_dir);
    }
}

fn remove_old_extension_from(extensions_dir: &Path) {
    let old_uuid = "voicsh@voicsh.dev";
    let old_dir = extensions_dir.join(old_uuid);
    if old_dir.exists() {
        eprintln!("Removing old extension {old_uuid}...");
        if let Err(e) = fs::remove_dir_all(&old_dir) {
            eprintln!("Warning: Failed to remove old extension directory: {e}");
        }
    }
}

fn get_extension_dir() -> Result<PathBuf> {
    extensions_dir_from(|key| std::env::var(key).ok())
        .map(|dir| dir.join(EXTENSION_UUID))
        .context("Could not determine user data directory: set HOME or XDG_DATA_HOME")
}

/// The user's GNOME Shell extensions directory: `$XDG_DATA_HOME/gnome-shell/extensions`,
/// else `$HOME/.local/share/gnome-shell/extensions`. `env` looks up an
/// environment variable; `None` when neither is set.
fn extensions_dir_from(env: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    let data_home = env("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| env("HOME").map(|home| PathBuf::from(home).join(".local/share")))?;
    Some(data_home.join("gnome-shell").join("extensions"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::{HashMap, VecDeque};

    #[test]
    fn test_embedded_extension_js_not_empty() {
        assert!(!EXTENSION_JS.is_empty());
        assert!(
            EXTENSION_JS.contains("enable"),
            "extension.js must define an enable entry point"
        );
        assert!(
            EXTENSION_JS.contains("Extension"),
            "extension.js must reference the Extension class"
        );
    }

    #[test]
    fn test_embedded_metadata_json_valid() {
        let value: serde_json::Value =
            serde_json::from_str(METADATA_JSON).expect("Failed to parse metadata.json");
        let uuid = value
            .get("uuid")
            .and_then(|v| v.as_str())
            .expect("Missing uuid field");
        assert_eq!(uuid, "voicsh@voic.sh");
        assert!(
            METADATA_JSON.contains("shell-version"),
            "metadata.json must declare shell-version compatibility"
        );
    }

    #[test]
    fn test_embedded_stylesheet_not_empty() {
        assert!(!STYLESHEET_CSS.is_empty());
    }

    #[test]
    fn test_embedded_gschema_contains_key() {
        assert!(GSCHEMA_XML.contains("toggle-shortcut"));
    }

    #[test]
    fn test_remove_old_extension_dir_cleans_up() {
        let temp_dir = tempfile::tempdir().expect("Failed to create temp dir");
        let extensions_dir = temp_dir.path().join("gnome-shell/extensions");

        let old_ext_dir = extensions_dir.join("voicsh@voicsh.dev");
        fs::create_dir_all(&old_ext_dir).expect("Failed to create old extension dir");
        fs::write(old_ext_dir.join("extension.js"), "old").expect("Failed to write marker file");

        assert!(old_ext_dir.exists());
        remove_old_extension_from(&extensions_dir);
        assert!(
            !old_ext_dir.exists(),
            "Old extension directory should be removed after migration cleanup"
        );
    }

    #[test]
    fn test_remove_old_extension_dir_noop_when_absent() {
        let temp_dir = tempfile::tempdir().expect("Failed to create temp dir");
        let extensions_dir = temp_dir.path().join("gnome-shell/extensions");

        // Does not panic when the old directory doesn't exist
        remove_old_extension_from(&extensions_dir);

        let old_ext_dir = extensions_dir.join("voicsh@voicsh.dev");
        assert!(
            !old_ext_dir.exists(),
            "Old extension directory should not be created"
        );
    }

    /// Looks variables up in `vars` instead of the process environment, so
    /// tests never mutate process-global state.
    fn env_of<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |key| {
            vars.iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.to_string())
        }
    }

    #[test]
    fn extensions_dir_prefers_xdg_data_home() {
        let dir = extensions_dir_from(env_of(&[
            ("XDG_DATA_HOME", "/data"),
            ("HOME", "/home/testuser"),
        ]));
        assert_eq!(dir, Some(PathBuf::from("/data/gnome-shell/extensions")));
    }

    #[test]
    fn extensions_dir_falls_back_to_home() {
        let dir = extensions_dir_from(env_of(&[("HOME", "/home/testuser")]));
        assert_eq!(
            dir,
            Some(PathBuf::from(
                "/home/testuser/.local/share/gnome-shell/extensions"
            ))
        );
    }

    #[test]
    fn extensions_dir_none_without_home_or_xdg() {
        assert_eq!(extensions_dir_from(env_of(&[])), None);
    }

    #[test]
    fn test_install_to_tempdir() {
        let temp_dir = tempfile::tempdir().expect("Failed to create temp dir");
        let extension_dir = temp_dir.path().join(EXTENSION_UUID);
        let schemas_dir = extension_dir.join("schemas");

        let changed =
            write_extension_files(&extension_dir).expect("Failed to write extension files");
        assert!(changed, "a fresh install writes new files");

        let written_js =
            fs::read_to_string(extension_dir.join("extension.js")).expect("Failed to read file");
        assert_eq!(written_js, EXTENSION_JS);

        let written_metadata =
            fs::read_to_string(extension_dir.join("metadata.json")).expect("Failed to read file");
        assert_eq!(written_metadata, METADATA_JSON);

        let written_css =
            fs::read_to_string(extension_dir.join("stylesheet.css")).expect("Failed to read file");
        assert_eq!(written_css, STYLESHEET_CSS);

        let written_gschema =
            fs::read_to_string(schemas_dir.join("org.gnome.shell.extensions.voicsh.gschema.xml"))
                .expect("Failed to read file");
        assert_eq!(written_gschema, GSCHEMA_XML);
    }

    #[test]
    fn write_extension_files_reports_unchanged_reinstall_and_changed_code() {
        let temp_dir = tempfile::tempdir().expect("Failed to create temp dir");
        let extension_dir = temp_dir.path().join(EXTENSION_UUID);
        write_extension_files(&extension_dir).expect("first install");

        let reinstall = write_extension_files(&extension_dir).expect("reinstall");
        assert!(
            !reinstall,
            "identical files must not count as a code change"
        );

        fs::write(extension_dir.join("extension.js"), "// older version")
            .expect("Failed to write older file");
        let upgrade = write_extension_files(&extension_dir).expect("upgrade");
        assert!(upgrade, "differing files must count as a code change");
        assert_eq!(
            fs::read_to_string(extension_dir.join("extension.js")).expect("Failed to read file"),
            EXTENSION_JS
        );
    }

    // --- Command runner fake ---

    enum Reply {
        Output(CommandOutput),
        NotFound,
    }

    fn ok(stdout: &str) -> Reply {
        Reply::Output(CommandOutput {
            success: true,
            stdout: stdout.to_string(),
            stderr: String::new(),
        })
    }

    fn fail(stderr: &str) -> Reply {
        Reply::Output(CommandOutput {
            success: false,
            stdout: String::new(),
            stderr: stderr.to_string(),
        })
    }

    /// Answers each command line from a script; the last scripted reply for a
    /// command repeats. Unscripted commands fail the test.
    #[derive(Default)]
    struct FakeRunner {
        replies: RefCell<HashMap<String, VecDeque<Reply>>>,
        calls: RefCell<Vec<String>>,
    }

    impl FakeRunner {
        fn on(self, command_line: &str, replies: Vec<Reply>) -> Self {
            self.replies
                .borrow_mut()
                .insert(command_line.to_string(), replies.into());
            self
        }

        fn calls(&self) -> Vec<String> {
            self.calls.borrow().clone()
        }
    }

    impl CommandRunner for FakeRunner {
        fn run(&self, program: &str, args: &[&str]) -> std::io::Result<CommandOutput> {
            let command_line = std::iter::once(program)
                .chain(args.iter().copied())
                .collect::<Vec<_>>()
                .join(" ");
            self.calls.borrow_mut().push(command_line.clone());
            let mut replies = self.replies.borrow_mut();
            let queue = replies
                .get_mut(&command_line)
                .unwrap_or_else(|| panic!("unscripted command: {command_line}"));
            let reply = if queue.len() > 1 {
                queue.pop_front()
            } else {
                queue.front().map(|reply| match reply {
                    Reply::Output(output) => Reply::Output(output.clone()),
                    Reply::NotFound => Reply::NotFound,
                })
            };
            match reply {
                Some(Reply::Output(output)) => Ok(output),
                Some(Reply::NotFound) | None => Err(std::io::ErrorKind::NotFound.into()),
            }
        }
    }

    const INFO: &str = "gnome-extensions info voicsh@voic.sh";
    const GET_KILL_SWITCH: &str = "gsettings get org.gnome.shell disable-user-extensions";
    const GET_ENABLED: &str = "gsettings get org.gnome.shell enabled-extensions";
    const GET_DISABLED: &str = "gsettings get org.gnome.shell disabled-extensions";

    fn info(state: &str) -> Reply {
        ok(&format!(
            "voicsh@voic.sh\n  Name: voicsh\n  Enabled: Yes\n  State: {state}\n"
        ))
    }

    /// Settings with voicsh already enabled and nothing disabled.
    fn settled_settings() -> FakeRunner {
        FakeRunner::default()
            .on(GET_KILL_SWITCH, vec![ok("false\n")])
            .on(GET_ENABLED, vec![ok("['voicsh@voic.sh']\n")])
            .on(GET_DISABLED, vec![ok("@as []\n")])
    }

    fn no_pause() {}

    // --- query_extension ---

    #[test]
    fn query_extension_reads_state_of_discovered_extension() {
        let runner = FakeRunner::default().on(INFO, vec![info("ACTIVE")]);
        assert_eq!(
            query_extension(&runner),
            ShellView::Discovered(ExtensionState::Active)
        );
    }

    #[test]
    fn query_extension_detects_extension_unknown_to_running_shell() {
        let runner = FakeRunner::default().on(
            INFO,
            vec![fail("Extension “voicsh@voic.sh” doesn't exist\n")],
        );
        assert_eq!(query_extension(&runner), ShellView::Undiscovered);
    }

    #[test]
    fn query_extension_without_shell_is_unreachable() {
        let silent_failure = FakeRunner::default().on(INFO, vec![fail("")]);
        assert_eq!(query_extension(&silent_failure), ShellView::Unreachable);

        let tool_missing = FakeRunner::default().on(INFO, vec![Reply::NotFound]);
        assert_eq!(query_extension(&tool_missing), ShellView::Unreachable);
    }

    #[test]
    fn parse_info_state_maps_gnome_extensions_labels() {
        let state_of = |label: &str| parse_info_state(&format!("x\n  State: {label}\n"));
        assert_eq!(state_of("ACTIVE"), ExtensionState::Active);
        assert_eq!(state_of("INITIALIZED"), ExtensionState::Initialized);
        assert_eq!(
            state_of("ERROR"),
            ExtensionState::Failed("ERROR".to_string())
        );
        assert_eq!(
            state_of("OUT OF DATE"),
            ExtensionState::Failed("OUT OF DATE".to_string())
        );
        assert_eq!(
            state_of("ACTIVATING"),
            ExtensionState::Other("ACTIVATING".to_string())
        );
        assert_eq!(
            parse_info_state("voicsh@voic.sh\n  Name: voicsh\n"),
            ExtensionState::Other("UNKNOWN".to_string())
        );
    }

    // --- parse_strv / format_strv ---

    #[test]
    fn parse_strv_reads_gsettings_lists() {
        assert_eq!(
            parse_strv("['voicsh@voic.sh', 'ubuntu-appindicators@ubuntu.com']\n"),
            Some(vec![
                "voicsh@voic.sh".to_string(),
                "ubuntu-appindicators@ubuntu.com".to_string()
            ])
        );
        assert_eq!(parse_strv("@as []\n"), Some(Vec::new()));
        assert_eq!(parse_strv("[]"), Some(Vec::new()));
        assert_eq!(parse_strv("[\"a@b\"]"), Some(vec!["a@b".to_string()]));
    }

    #[test]
    fn parse_strv_rejects_unexpected_values() {
        assert_eq!(parse_strv(""), None);
        assert_eq!(parse_strv("nonsense"), None);
        assert_eq!(parse_strv("['unterminated]"), None);
        assert_eq!(parse_strv(r"['esc\'aped']"), None);
        assert_eq!(parse_strv("[bare]"), None);
    }

    #[test]
    fn format_strv_round_trips_through_parse_strv() {
        let values = vec!["a@b".to_string(), "voicsh@voic.sh".to_string()];
        let formatted = format_strv(&values);
        assert_eq!(formatted, "['a@b', 'voicsh@voic.sh']");
        assert_eq!(parse_strv(&formatted), Some(values));
        assert_eq!(format_strv(&[]), "[]");
    }

    // --- activate ---

    #[test]
    fn new_install_is_enabled_in_settings_and_needs_shell_restart() {
        let runner = FakeRunner::default()
            .on(GET_KILL_SWITCH, vec![ok("false\n")])
            .on(
                GET_ENABLED,
                vec![ok("['other@x']\n"), ok("['other@x', 'voicsh@voic.sh']\n")],
            )
            .on(
                "gsettings set org.gnome.shell enabled-extensions ['other@x', 'voicsh@voic.sh']",
                vec![ok("")],
            )
            .on(GET_DISABLED, vec![ok("@as []\n")]);

        let activation = activate(&runner, &ShellView::Undiscovered, true, &no_pause)
            .expect("activation should succeed");

        assert_eq!(
            activation,
            Activation::AfterShellRestart(RestartReason::NewInstall)
        );
        assert!(
            runner.calls().iter().all(|call| call != INFO),
            "an undiscovered extension cannot become active, so the shell is not polled"
        );
    }

    #[test]
    fn enabling_removes_extension_from_disabled_list() {
        let runner = settled_settings()
            .on(
                GET_DISABLED,
                vec![ok("['ding@rastersoft.com', 'voicsh@voic.sh']\n")],
            )
            .on(
                "gsettings set org.gnome.shell disabled-extensions ['ding@rastersoft.com']",
                vec![ok("")],
            )
            .on(INFO, vec![info("ACTIVE")]);

        let activation = activate(
            &runner,
            &ShellView::Discovered(ExtensionState::Other("INACTIVE".to_string())),
            false,
            &no_pause,
        )
        .expect("activation should succeed");

        assert_eq!(activation, Activation::Active);
        assert!(
            runner.calls().contains(
                &"gsettings set org.gnome.shell disabled-extensions ['ding@rastersoft.com']"
                    .to_string()
            ),
            "voicsh must be dropped from disabled-extensions, which takes precedence"
        );
    }

    #[test]
    fn discovered_extension_is_activated_live() {
        let pauses = Cell::new(0);
        let runner = settled_settings().on(
            INFO,
            vec![info("INITIALIZED"), info("ACTIVATING"), info("ACTIVE")],
        );

        let activation = activate(
            &runner,
            &ShellView::Discovered(ExtensionState::Initialized),
            true,
            &|| pauses.set(pauses.get() + 1),
        )
        .expect("activation should succeed");

        assert_eq!(activation, Activation::Active);
        assert_eq!(pauses.get(), 2, "one pause between each of the three polls");
    }

    #[test]
    fn already_active_unchanged_extension_reports_active_without_writes() {
        let runner = settled_settings().on(INFO, vec![info("ACTIVE")]);

        let activation = activate(
            &runner,
            &ShellView::Discovered(ExtensionState::Active),
            false,
            &no_pause,
        )
        .expect("activation should succeed");

        assert_eq!(activation, Activation::Active);
        assert!(
            runner
                .calls()
                .iter()
                .all(|call| !call.starts_with("gsettings set")),
            "settings already enabled must not be rewritten"
        );
    }

    #[test]
    fn updated_code_of_loaded_extension_needs_shell_restart() {
        let runner = settled_settings();

        let activation = activate(
            &runner,
            &ShellView::Discovered(ExtensionState::Active),
            true,
            &no_pause,
        )
        .expect("activation should succeed");

        assert_eq!(
            activation,
            Activation::AfterShellRestart(RestartReason::CodeUpdated)
        );
    }

    #[test]
    fn unreachable_shell_is_enabled_for_next_login() {
        let runner = settled_settings();

        let activation = activate(&runner, &ShellView::Unreachable, true, &no_pause)
            .expect("activation should succeed");

        assert_eq!(
            activation,
            Activation::AfterShellRestart(RestartReason::ShellUnreachable)
        );
    }

    #[test]
    fn extension_error_is_reported_as_failed() {
        let runner = settled_settings().on(INFO, vec![info("ERROR")]);

        let activation = activate(
            &runner,
            &ShellView::Discovered(ExtensionState::Initialized),
            false,
            &no_pause,
        )
        .expect("activation should succeed");

        assert_eq!(activation, Activation::Failed("ERROR".to_string()));
    }

    #[test]
    fn activation_that_never_settles_is_pending_after_polling_budget() {
        let pauses = Cell::new(0);
        let runner = settled_settings().on(INFO, vec![info("ACTIVATING")]);

        let activation = activate(
            &runner,
            &ShellView::Discovered(ExtensionState::Initialized),
            false,
            &|| pauses.set(pauses.get() + 1),
        )
        .expect("activation should succeed");

        assert_eq!(activation, Activation::Pending("ACTIVATING".to_string()));
        assert_eq!(pauses.get(), ACTIVATION_POLLS - 1);
        assert_eq!(
            runner.calls().iter().filter(|call| *call == INFO).count(),
            ACTIVATION_POLLS
        );
    }

    #[test]
    fn kill_switch_blocks_activation_but_extension_is_still_enabled() {
        let runner = settled_settings()
            .on(GET_KILL_SWITCH, vec![ok("true\n")])
            .on(
                GET_ENABLED,
                vec![ok("@as []\n"), ok("['voicsh@voic.sh']\n")],
            )
            .on(
                "gsettings set org.gnome.shell enabled-extensions ['voicsh@voic.sh']",
                vec![ok("")],
            );

        let activation = activate(
            &runner,
            &ShellView::Discovered(ExtensionState::Initialized),
            false,
            &no_pause,
        )
        .expect("activation should succeed");

        assert_eq!(activation, Activation::BlockedByKillSwitch);
        assert!(
            runner.calls().contains(
                &"gsettings set org.gnome.shell enabled-extensions ['voicsh@voic.sh']".to_string()
            ),
            "the extension must still be enabled so clearing the kill-switch activates it"
        );
    }

    #[test]
    fn unsaved_settings_fail_with_manual_enable_hint() {
        // gsettings' in-memory fallback backend accepts the write but saves nothing.
        let runner = settled_settings().on(GET_ENABLED, vec![ok("@as []\n")]).on(
            "gsettings set org.gnome.shell enabled-extensions ['voicsh@voic.sh']",
            vec![ok("")],
        );

        let error = activate(&runner, &ShellView::Unreachable, true, &no_pause)
            .expect_err("an unsaved enable must fail");

        assert_eq!(
            error.to_string(),
            format!("GNOME did not save org.gnome.shell enabled-extensions. {MANUAL_ENABLE_HINT}")
        );
    }

    #[test]
    fn unreadable_settings_fail_with_reason_and_hint() {
        let runner = FakeRunner::default().on(
            GET_KILL_SWITCH,
            vec![fail("No such schema “org.gnome.shell”\n")],
        );

        let error = activate(&runner, &ShellView::Unreachable, true, &no_pause)
            .expect_err("missing GNOME settings must fail");

        assert_eq!(
            error.to_string(),
            format!(
                "gsettings could not read org.gnome.shell disable-user-extensions: \
                 No such schema “org.gnome.shell”. {MANUAL_ENABLE_HINT}"
            )
        );
    }

    // --- compile_schemas ---

    #[test]
    fn compile_schemas_reports_compiler_error() {
        let runner = FakeRunner::default().on(
            "glib-compile-schemas /ext/schemas",
            vec![fail("bad.xml: invalid key\n")],
        );

        let error = compile_schemas(&runner, Path::new("/ext/schemas"))
            .expect_err("a failing compiler must fail the install");

        assert_eq!(
            error.to_string(),
            "glib-compile-schemas failed: bad.xml: invalid key. Is glib-2.0 installed?"
        );
    }

    // --- messages ---

    #[test]
    fn restart_messages_name_the_step_for_the_session_type() {
        let new_install = Activation::AfterShellRestart(RestartReason::NewInstall);
        assert_eq!(
            new_install.message(false),
            "Log out and back in to show the panel indicator: \
             GNOME Shell discovers newly installed extensions only when it starts."
        );
        assert_eq!(
            new_install.message(true),
            "Restart GNOME Shell (Alt+F2, type r, Enter) or log out and back in to show the \
             panel indicator: GNOME Shell discovers newly installed extensions only when it starts."
        );
        assert_eq!(Activation::Active.message(false), "Panel indicator active.");
    }

    // --- uninstall ---

    #[test]
    fn remove_extension_deletes_files_of_running_extension_without_disabling_it() {
        let temp_dir = tempfile::tempdir().expect("Failed to create temp dir");
        let extension_dir = temp_dir.path().join(EXTENSION_UUID);
        write_extension_files(&extension_dir).expect("install");
        let runner = FakeRunner::default().on(INFO, vec![info("ACTIVE")]);

        let removal = remove_extension(&runner, &extension_dir).expect("removal should succeed");

        assert_eq!(
            removal,
            ExtensionRemoval {
                files_removed: true,
                shell_view: ShellView::Discovered(ExtensionState::Active),
            }
        );
        assert!(!extension_dir.exists(), "extension directory must be gone");
        assert_eq!(
            runner.calls(),
            vec![INFO.to_string()],
            "the shell is only asked; disabling would take the indicator down before it can explain"
        );
    }

    #[test]
    fn remove_extension_without_files_reports_nothing_removed() {
        let temp_dir = tempfile::tempdir().expect("Failed to create temp dir");
        let runner = FakeRunner::default().on(
            INFO,
            vec![fail("Extension “voicsh@voic.sh” doesn't exist\n")],
        );

        let removal = remove_extension(&runner, &temp_dir.path().join(EXTENSION_UUID))
            .expect("removal should succeed");

        assert_eq!(
            removal,
            ExtensionRemoval {
                files_removed: false,
                shell_view: ShellView::Undiscovered,
            }
        );
    }

    fn uninstall(service_removed: bool, files_removed: bool, shell_view: ShellView) -> Uninstall {
        Uninstall {
            service_removed,
            extension: ExtensionRemoval {
                files_removed,
                shell_view,
            },
        }
    }

    #[test]
    fn uninstall_of_running_extension_says_indicator_stays_until_shell_restart() {
        let running = uninstall(true, true, ShellView::Discovered(ExtensionState::Active));
        assert_eq!(
            running.message(false),
            "Stopped and removed voicsh.service.\n\
             Removed the GNOME extension. GNOME Shell keeps running the loaded extension until it \
             restarts, so the voicsh indicator stays in the panel, inactive. \
             Log out and back in to remove it."
        );
        assert_eq!(
            running.message(true),
            "Stopped and removed voicsh.service.\n\
             Removed the GNOME extension. GNOME Shell keeps running the loaded extension until it \
             restarts, so the voicsh indicator stays in the panel, inactive. \
             Restart GNOME Shell (Alt+F2, type r, Enter) or log out and back in to remove it."
        );
    }

    #[test]
    fn uninstall_of_extension_not_running_needs_no_restart() {
        for shell_view in [
            ShellView::Undiscovered,
            ShellView::Discovered(ExtensionState::Initialized),
            ShellView::Discovered(ExtensionState::Failed("ERROR".to_string())),
        ] {
            assert_eq!(
                uninstall(true, true, shell_view.clone()).message(false),
                "Stopped and removed voicsh.service.\nRemoved the GNOME extension.",
                "shell view: {shell_view:?}"
            );
        }
    }

    #[test]
    fn uninstall_without_answering_shell_names_the_restart_conditionally() {
        assert_eq!(
            uninstall(true, true, ShellView::Unreachable).message(false),
            "Stopped and removed voicsh.service.\n\
             Removed the GNOME extension. No running GNOME Shell answered from this session. \
             A GNOME session that still shows the voicsh indicator keeps it until GNOME Shell \
             restarts. Log out and back in there to remove it."
        );
    }

    #[test]
    fn uninstall_with_nothing_installed_says_so() {
        assert_eq!(
            uninstall(false, false, ShellView::Unreachable).message(false),
            "No voicsh.service was installed.\nNo GNOME extension files were found."
        );
    }

    #[test]
    fn uninstall_after_files_vanished_still_reports_running_extension() {
        assert_eq!(
            uninstall(false, false, ShellView::Discovered(ExtensionState::Active)).message(false),
            "No voicsh.service was installed.\n\
             No GNOME extension files were found. GNOME Shell keeps running the loaded extension \
             until it restarts, so the voicsh indicator stays in the panel, inactive. \
             Log out and back in to remove it."
        );
    }
}
