#!/bin/bash
# Indicator scenarios for the voicsh GNOME extension: the one copy shared by
# gnome-test-local.sh (host gnome-shell) and gnome-test.sh (Docker image).
#
# Usage: session.sh <extension-source-dir> <voicsh-binary> <output-dir>
#
# Builds a throwaway sandbox (HOME, XDG dirs, a private session bus, shims
# for systemctl and gnome-extensions), starts a headless GNOME Shell in it
# and walks the indicator through its states (`indicatorState` in
# gnome/voicsh@voic.sh/extension.js). Nothing outside the sandbox is touched:
# no real session bus, dconf, extensions, systemd or voicsh socket.
# Screenshots, the shell log and the uninstall output land in <output-dir>.
set -euo pipefail

UUID="voicsh@voic.sh"
STARTUP_TIMEOUT=60   # seconds for the shell to come up
STATE_TIMEOUT=20     # seconds for each expected state (reconnect backoff caps at 10s)

die() {
    echo "error: $*" >&2
    exit 1
}

# ---------------------------------------------------------------------------
# Outer phase: preflight, sandbox, private bus.
# ---------------------------------------------------------------------------

preflight() {
    local missing=() tool hint
    for tool in dbus-run-session gnome-shell gnome-extensions gdbus gsettings glib-compile-schemas python3; do
        command -v "$tool" >/dev/null 2>&1 && continue
        case "$tool" in
            dbus-run-session) hint="Debian/Ubuntu: dbus-daemon · Fedora: dbus-daemon" ;;
            gnome-shell | gnome-extensions) hint="Debian/Ubuntu: gnome-shell · Fedora: gnome-shell" ;;
            gdbus | gsettings | glib-compile-schemas) hint="Debian/Ubuntu: libglib2.0-bin · Fedora: glib2" ;;
            python3) hint="Debian/Ubuntu: python3 · Fedora: python3" ;;
        esac
        missing+=("  $tool  (install: $hint)")
    done
    if [ ${#missing[@]} -gt 0 ]; then
        printf 'error: missing tools for the GNOME indicator scenarios:\n' >&2
        printf '%s\n' "${missing[@]}" >&2
        exit 1
    fi

    local dir
    EXTENSIONS_SERVICE=""
    for dir in /usr/local/share /usr/share; do
        if [ -f "$dir/dbus-1/services/org.gnome.Shell.Extensions.service" ]; then
            EXTENSIONS_SERVICE="$dir/dbus-1/services/org.gnome.Shell.Extensions.service"
            break
        fi
    done
    [ -n "$EXTENSIONS_SERVICE" ] || die "no org.gnome.Shell.Extensions D-Bus service file under /usr/share/dbus-1/services.
  gnome-extensions needs it; it ships with gnome-shell (reinstall the gnome-shell package)."

    local version
    version=$("$VOICSH" --version 2>&1) || die "cannot run $VOICSH here: ${version%%$'\n'*}
  A binary built against a newer glibc than this system has fails like this.
  Use a voicsh binary built for this system (cargo build --bin voicsh),
  or with gnome-test.sh pick an image with a newer glibc (GNOME_TEST_IMAGE)."
    echo "Using $version ($VOICSH)"
}

# Write a shim that records its arguments in <log> and then runs <command>
# (or nothing), so a scenario can assert on what voicsh asked for.
write_shim() { # <name> <log> [<real-command>]
    local shim="$SANDBOX/bin/$1"
    {
        echo '#!/bin/sh'
        echo "echo \"\$*\" >> '$2'"
        if [ -n "${3:-}" ]; then echo "exec '$3' \"\$@\""; fi
    } >"$shim"
    chmod +x "$shim"
}

outer() {
    [ $# -eq 3 ] || die "usage: $0 <extension-source-dir> <voicsh-binary> <output-dir>"
    [ -f "$1/metadata.json" ] || die "$1 is not an extension source directory (no metadata.json). Pass gnome/$UUID."
    [ -x "$2" ] || die "no voicsh binary at $2. Build one: cargo build --bin voicsh"
    EXT_SRC=$(realpath "$1")
    VOICSH=$(realpath "$2")
    OUT=$(realpath -m "$3")
    preflight

    mkdir -p "$OUT"
    SANDBOX=$(mktemp -d -t voicsh-gnome.XXXXXX)
    trap 'rm -rf "$SANDBOX"' EXIT
    mkdir -p "$SANDBOX"/{bin,home,data,config,cache,run}
    chmod 700 "$SANDBOX/run"
    write_shim systemctl "$OUT/systemctl-calls.log"
    write_shim gnome-extensions "$OUT/gnome-extensions-calls.log" "$(command -v gnome-extensions)"
    # A private session bus that activates one service only: the shell's
    # extensions service, which `gnome-extensions` (and so voicsh) talks to.
    # No portals, gvfs or evolution (whose FUSE mounts would outlive the bus)
    # and no dconf, so settings go to a keyfile in the sandbox
    # (GSETTINGS_BACKEND below).
    mkdir -p "$SANDBOX/services"
    cp "$EXTENSIONS_SERVICE" "$SANDBOX/services/"
    cat >"$SANDBOX/bus.conf" <<EOF
<busconfig>
  <type>session</type>
  <listen>unix:dir=$SANDBOX/run</listen>
  <auth>EXTERNAL</auth>
  <servicedir>$SANDBOX/services</servicedir>
  <policy context="default">
    <allow send_destination="*" eavesdrop="true"/>
    <allow eavesdrop="true"/>
    <allow own="*"/>
  </policy>
</busconfig>
EOF

    # The bus logs to its output; keep that in a file and hand the scenario
    # output the terminal through fds 3 and 4.
    local status=0
    env -i \
        PATH="$SANDBOX/bin:$PATH" \
        HOME="$SANDBOX/home" \
        XDG_DATA_HOME="$SANDBOX/data" \
        XDG_CONFIG_HOME="$SANDBOX/config" \
        XDG_CACHE_HOME="$SANDBOX/cache" \
        XDG_RUNTIME_DIR="$SANDBOX/run" \
        XDG_SESSION_TYPE=wayland \
        LANG=C.UTF-8 \
        NO_AT_BRIDGE=1 \
        GTK_A11Y=none \
        GSETTINGS_BACKEND=keyfile \
        VOICSH_GNOME_SANDBOX="$SANDBOX" \
        dbus-run-session --config-file="$SANDBOX/bus.conf" -- "$0" "$EXT_SRC" "$VOICSH" "$OUT" \
        3>&1 4>&2 >"$OUT/session-bus.log" 2>&1 || status=$?

    echo
    if [ "$status" -eq 0 ]; then
        echo "All GNOME indicator scenarios passed. Screenshots and logs: $OUT"
    else
        echo "GNOME indicator scenarios FAILED (see the FAIL line above). Screenshots and logs: $OUT" >&2
    fi
    return "$status"
}

# ---------------------------------------------------------------------------
# Inner phase: runs on the private bus inside the sandbox.
# ---------------------------------------------------------------------------

# Expected indicator states, in the probe's format:
# icon | status item | controls | version label | status text (lines joined by " / ")
OFFLINE_ICON="microphone-disabled-symbolic"
IDLE_ICON="microphone-sensitivity-high-symbolic"
TEXT_INSTALL_SERVICE="voicsh daemon not reachable. / Install and start it: voicsh install-service / Or run it in a terminal: voicsh daemon"
TEXT_START_SERVICE="voicsh daemon not reachable. / Start it: systemctl --user start voicsh.service / Why it stopped: systemctl --user status voicsh.service"
TEXT_REMOVED="voicsh GNOME extension uninstalled. / GNOME Shell keeps it loaded until you log out and back in."
FAKE_VERSION="voicsh v0.0.0-fake"

# gdbus unescapes "\n" in string arguments, which would break the JS string
# literal; String.fromCharCode(10) names the newline without a backslash.
PROBE_JS="(() => {
    const s = Main.extensionManager.lookup('$UUID')?.stateObj;
    if (!s?._icon) return 'extension not enabled, state ' + Main.extensionManager.lookup('$UUID')?.state;
    return [s._icon.icon_name,
            s._statusItem.visible ? 'status-shown' : 'status-hidden',
            s._controlsSection.actor.visible ? 'controls-shown' : 'controls-hidden',
            s._versionLabel.text,
            s._statusLabel.text.replaceAll(String.fromCharCode(10), ' / ')].join(' | ');
})()"

# Evaluate JS in the shell; prints the returned string, or gdbus' raw output
# when the call fails (so a failure message shows what came back).
shell_eval() {
    local reply
    reply=$(gdbus call --session --dest org.gnome.Shell --object-path /org/gnome/Shell \
        --method org.gnome.Shell.Eval "$1" 2>&1) || true
    if [[ $reply =~ ^\(true,\ \'\"(.*)\"\'\)$ ]]; then
        printf '%s' "${BASH_REMATCH[1]}"
    else
        printf '%s' "$reply"
    fi
}

menu() { # open|close
    shell_eval "Main.extensionManager.lookup('$UUID').stateObj._indicator.menu.$1(false)" >/dev/null
}

screenshot() { # <file name>
    menu open
    gdbus call --session --dest org.gnome.Shell.Screenshot --object-path /org/gnome/Shell/Screenshot \
        --method org.gnome.Shell.Screenshot.Screenshot false false "$OUT/$1" >/dev/null \
        || echo "  warning: screenshot $1 failed; the state assertions still hold" >&2
    menu close
}

fail() {
    echo "FAIL [$SCENARIO]: $*" >&2
    screenshot failure.png
    exit 1
}

assert_eq() { # <what> <expected> <actual>
    [ "$2" = "$3" ] || fail "$1
  expected: $2
  observed: $3"
}

# Poll the indicator until it shows <expected>, within STATE_TIMEOUT.
expect_state() { # <expected>
    local deadline=$((SECONDS + STATE_TIMEOUT)) observed
    while :; do
        observed=$(shell_eval "$PROBE_JS")
        [ "$observed" = "$1" ] && break
        kill -0 "$SHELL_PID" 2>/dev/null || fail "gnome-shell exited; see $OUT/shell.log"
        [ "$SECONDS" -lt "$deadline" ] || fail "indicator did not reach the expected state within ${STATE_TIMEOUT}s
  expected: $1
  observed: $observed"
        sleep 0.2
    done
}

scenario() { # <number> <title>
    SCENARIO="$1 $2"
    echo "--- scenario $SCENARIO"
}

pass() { # <screenshot file name>
    screenshot "$1"
    echo "PASS [$SCENARIO]: $(shell_eval "$PROBE_JS")"
}

install_extension() {
    mkdir -p "$EXT_DIR"
    cp -r "$EXT_SRC/." "$EXT_DIR/"
    glib-compile-schemas "$EXT_DIR/schemas"
}

start_daemon() {
    python3 "$(dirname "$0")/fake_daemon.py" "$XDG_RUNTIME_DIR/voicsh.sock" >>"$OUT/fake-daemon.log" 2>&1 &
    DAEMON_PID=$!
}

stop_daemon() {
    kill "$DAEMON_PID"
    wait "$DAEMON_PID" 2>/dev/null || true # killed on purpose: its exit status is the signal
    DAEMON_PID=""
}

# Processes may already be gone here; their exit status no longer matters.
inner_cleanup() {
    if [ -n "${DAEMON_PID:-}" ]; then kill "$DAEMON_PID" 2>/dev/null || true; fi
    if [ -n "${SHELL_PID:-}" ]; then
        kill "$SHELL_PID" 2>/dev/null || true
        wait "$SHELL_PID" 2>/dev/null || true
    fi
}

start_shell() {
    # Contract check: a shell already on this bus means we are not in a sandbox.
    local owned
    owned=$(gdbus call --session --dest org.freedesktop.DBus --object-path /org/freedesktop/DBus \
        --method org.freedesktop.DBus.NameHasOwner org.gnome.Shell)
    [ "$owned" = "(false,)" ] || die "a GNOME Shell already owns this session bus; run session.sh only through gnome-test-local.sh or gnome-test.sh."

    install_extension
    gsettings set org.gnome.shell enabled-extensions "['$UUID']"
    gsettings set org.gnome.shell disable-user-extensions false

    gnome-shell --headless --wayland --no-x11 --unsafe-mode --virtual-monitor 1280x800 \
        >"$OUT/shell.log" 2>&1 &
    SHELL_PID=$!

    local deadline=$((SECONDS + STARTUP_TIMEOUT))
    until [ "$(shell_eval 'String(Main.layoutManager._startingUp)')" = "false" ]; do
        kill -0 "$SHELL_PID" 2>/dev/null || die "gnome-shell exited during startup. Last log lines:
$(tail -n 20 "$OUT/shell.log")"
        [ "$SECONDS" -lt "$deadline" ] || die "gnome-shell not ready within ${STARTUP_TIMEOUT}s; see $OUT/shell.log"
        sleep 0.2
    done
    echo "GNOME Shell $(gnome-shell --version | awk '{print $NF}') ready, headless."
}

inner() {
    exec 1>&3 2>&4 3>&- 4>&- # back to the terminal (see outer)
    EXT_SRC=$1 VOICSH=$2 OUT=$3 SCENARIO="startup"
    EXT_DIR="$XDG_DATA_HOME/gnome-shell/extensions/$UUID"
    UNIT="$XDG_CONFIG_HOME/systemd/user/voicsh.service"
    trap inner_cleanup EXIT
    start_shell

    scenario 1 "no daemon, no service: install-service hint"
    expect_state "$OFFLINE_ICON | status-shown | controls-shown | voicsh | $TEXT_INSTALL_SERVICE"
    pass 1-server-missing.png

    scenario 2 "service file present: systemctl hint once the menu reopens"
    mkdir -p "$(dirname "$UNIT")"
    printf '[Service]\nExecStart=%s daemon\n' "$VOICSH" >"$UNIT"
    menu open
    menu close
    expect_state "$OFFLINE_ICON | status-shown | controls-shown | voicsh | $TEXT_START_SERVICE"
    pass 2-service-installed.png

    scenario 3 "daemon up: connected, status hidden"
    start_daemon
    expect_state "$IDLE_ICON | status-hidden | controls-shown | $FAKE_VERSION | "
    pass 3-connected.png

    scenario 4 "daemon killed, then restarted: offline, then reconnected"
    stop_daemon
    expect_state "$OFFLINE_ICON | status-shown | controls-shown | voicsh | $TEXT_START_SERVICE"
    screenshot 4a-daemon-gone.png
    echo "PASS [$SCENARIO] offline: $(shell_eval "$PROBE_JS")"
    start_daemon
    expect_state "$IDLE_ICON | status-hidden | controls-shown | $FAKE_VERSION | "
    pass 4b-reconnected.png

    scenario 5 "voicsh uninstall-gnome-extension: extension-removed, extension not disabled"
    : >"$OUT/systemctl-calls.log"
    : >"$OUT/gnome-extensions-calls.log"
    local status=0
    "$VOICSH" uninstall-gnome-extension >"$OUT/uninstall.stdout" 2>"$OUT/uninstall.stderr" || status=$?
    assert_eq "uninstall exit status (stderr: $(cat "$OUT/uninstall.stderr"))" 0 "$status"
    assert_eq "uninstall output" "Stopped and removed voicsh.service.
Removed the GNOME extension. GNOME Shell keeps running the loaded extension until it restarts, so the voicsh indicator stays in the panel, inactive. Log out and back in to remove it." \
        "$(cat "$OUT/uninstall.stdout")"
    assert_eq "extension directory after uninstall" "absent" "$([ -e "$EXT_DIR" ] && echo present || echo absent)"
    assert_eq "service unit after uninstall" "absent" "$([ -e "$UNIT" ] && echo present || echo absent)"
    assert_eq "gnome-extensions calls (no disable)" "info $UUID" "$(cat "$OUT/gnome-extensions-calls.log")"
    assert_eq "systemctl calls" "--user stop voicsh.service
--user disable voicsh.service
--user daemon-reload" "$(cat "$OUT/systemctl-calls.log")"
    assert_eq "enabled-extensions after uninstall" "['$UUID']" "$(gsettings get org.gnome.shell enabled-extensions)"
    # No menu reopen: the metadata.json file monitor must notice the deletion.
    expect_state "$OFFLINE_ICON | status-shown | controls-hidden | $FAKE_VERSION | $TEXT_REMOVED"
    pass 5-extension-removed.png

    scenario 6 "daemon killed while removed: stays extension-removed"
    stop_daemon
    # The version label drops the daemon version once the loss is processed.
    expect_state "$OFFLINE_ICON | status-shown | controls-hidden | voicsh | $TEXT_REMOVED"
    pass 6-removed-daemon-gone.png

    scenario 7 "files restored: back to server-missing"
    install_extension
    # The unit file went with the uninstall, so the hint is install-service again.
    expect_state "$OFFLINE_ICON | status-shown | controls-shown | voicsh | $TEXT_INSTALL_SERVICE"
    pass 7-restored.png

    SCENARIO="shell log"
    local errors
    errors=$(grep -n 'JS ERROR\|JS WARNING' "$OUT/shell.log" | grep -i voicsh || true)
    [ -z "$errors" ] || fail "extension errors in $OUT/shell.log:
$errors"
    echo "PASS [shell log]: no JS errors or warnings from the extension"
}

if [ -n "${VOICSH_GNOME_SANDBOX:-}" ]; then
    inner "$@"
else
    outer "$@"
fi
