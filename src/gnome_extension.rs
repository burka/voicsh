//! GNOME Shell extension install and uninstall logic.

use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const EXTENSION_JS: &str = include_str!("../gnome/voicsh@voic.sh/extension.js");
const METADATA_JSON: &str = include_str!("../gnome/voicsh@voic.sh/metadata.json");
const STYLESHEET_CSS: &str = include_str!("../gnome/voicsh@voic.sh/stylesheet.css");
const GSCHEMA_XML: &str =
    include_str!("../gnome/voicsh@voic.sh/schemas/org.gnome.shell.extensions.voicsh.gschema.xml");

const EXTENSION_UUID: &str = "voicsh@voic.sh";

/// Install the GNOME Shell extension and systemd user service.
pub fn install_gnome_extension() -> Result<()> {
    // Migration: clean up old extension directory (voicsh@voicsh.dev → voicsh@voic.sh).
    remove_old_extension_dir();

    // Step 1: Install systemd user service
    eprintln!("Installing systemd service...");
    crate::systemd::install_and_activate()?;

    // Step 2: Install GNOME extension
    eprintln!("Installing GNOME extension...");
    install_extension_files()?;

    println!("Service installed and started. Log out and back in to activate the panel indicator.");

    Ok(())
}

/// Uninstall the GNOME Shell extension and systemd user service.
pub fn uninstall_gnome_extension() -> Result<()> {
    eprintln!("Stopping and disabling systemd service...");
    crate::systemd::stop_and_disable()?;

    eprintln!("Disabling GNOME extension...");

    // Disable extension (cleanup/shutdown errors are logged, not fatal)
    if let Err(e) = Command::new("gnome-extensions")
        .args(["disable", EXTENSION_UUID])
        .status()
    {
        eprintln!("Warning: Failed to disable extension: {}", e);
    }

    // Remove extension directory
    let extension_dir = get_extension_dir()?;
    if extension_dir.exists() {
        fs::remove_dir_all(&extension_dir).context("Failed to remove extension directory")?;
    }

    println!("Service and extension removed. Log out and back in to complete.");

    Ok(())
}

fn install_extension_files() -> Result<()> {
    let extension_dir = get_extension_dir()?;
    let schemas_dir = extension_dir.join("schemas");
    write_extension_files(&extension_dir)?;

    // Compile schemas
    let compile_status = Command::new("glib-compile-schemas")
        .arg(&schemas_dir)
        .status();

    match compile_status {
        Ok(status) if status.success() => {}
        Ok(_) => {
            anyhow::bail!("glib-compile-schemas failed. Is glib-2.0 installed?");
        }
        Err(_) => {
            anyhow::bail!(
                "glib-compile-schemas not found. Install glib-2.0 development tools (e.g., libglib2.0-dev on Debian/Ubuntu)"
            );
        }
    }

    // Enable extension (user might not be in a GNOME session, so log errors but don't fail)
    if let Err(e) = Command::new("gnome-extensions")
        .args(["enable", EXTENSION_UUID])
        .status()
    {
        eprintln!(
            "Warning: Failed to enable extension (not in GNOME session?): {}",
            e
        );
    }

    // The enable above can succeed silently while the indicator never loads,
    // so check GNOME's global kill-switch and tell the user how to clear it.
    warn_if_user_extensions_disabled();

    Ok(())
}

/// GNOME's `org.gnome.shell disable-user-extensions` is a global kill-switch:
/// while it is `true`, every user-installed extension stays inactive even after
/// `gnome-extensions enable` reports success. We don't flip it automatically —
/// it affects all of the user's extensions — but we surface the exact fix so a
/// silently-missing indicator isn't a mystery.
fn warn_if_user_extensions_disabled() {
    let output = Command::new("gsettings")
        .args(["get", "org.gnome.shell", "disable-user-extensions"])
        .output();

    match output {
        Ok(out) if out.status.success() => {
            if !user_extensions_globally_disabled(&String::from_utf8_lossy(&out.stdout)) {
                return;
            }
            eprintln!(
                "Note: GNOME has all user extensions globally disabled \
                 (disable-user-extensions=true), so the voicsh indicator will not appear.\n\
                 To enable it, run:\n\
                 \x20\x20gsettings set org.gnome.shell disable-user-extensions false\n\
                 This re-activates your other user extensions too. Then log out and back in."
            );
        }
        // gsettings missing or schema unavailable (not a GNOME session) — nothing to do.
        Ok(_) | Err(_) => {}
    }
}

/// Returns true when `gsettings get ... disable-user-extensions` reports the
/// global kill-switch is on. gsettings prints the boolean as `true`/`false`
/// with a trailing newline.
fn user_extensions_globally_disabled(gsettings_value: &str) -> bool {
    gsettings_value.trim() == "true"
}

/// Write the embedded extension files into `extension_dir`, creating it.
fn write_extension_files(extension_dir: &Path) -> Result<()> {
    let schemas_dir = extension_dir.join("schemas");
    fs::create_dir_all(&schemas_dir).context("Failed to create extension directories")?;

    fs::write(extension_dir.join("extension.js"), EXTENSION_JS)
        .context("Failed to write extension.js")?;

    fs::write(extension_dir.join("metadata.json"), METADATA_JSON)
        .context("Failed to write metadata.json")?;

    fs::write(extension_dir.join("stylesheet.css"), STYLESHEET_CSS)
        .context("Failed to write stylesheet.css")?;

    fs::write(
        schemas_dir.join("org.gnome.shell.extensions.voicsh.gschema.xml"),
        GSCHEMA_XML,
    )
    .context("Failed to write gschema.xml")?;

    Ok(())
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
    fn test_user_extensions_globally_disabled_parses_gsettings_output() {
        // gsettings emits the boolean with a trailing newline.
        assert!(user_extensions_globally_disabled("true\n"));
        assert!(user_extensions_globally_disabled("true"));
        assert!(!user_extensions_globally_disabled("false\n"));
        assert!(!user_extensions_globally_disabled("false"));
        // Unexpected output is treated as "not disabled" so install never
        // clobbers the setting on a guess.
        assert!(!user_extensions_globally_disabled(""));
        assert!(!user_extensions_globally_disabled("nonsense"));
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

        write_extension_files(&extension_dir).expect("Failed to write extension files");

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
}
