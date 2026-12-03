"""Stand-in voicsh daemon for the GNOME indicator scenarios (session.sh).

Listens on the socket path given as the only argument. A `follow`
connection gets one `daemon_info` event and is then held open until the
client hangs up, like the real daemon's event stream; killing this process
is how a scenario takes the daemon away. Menu queries get minimal replies,
anything else an `ok`.
"""

import json
import os
import socket
import sys
import threading

VERSION = "0.0.0-fake"

REPLIES = {
    "list_languages": {"type": "languages", "languages": ["auto", "en"], "current": "en"},
    "list_models": {"type": "models", "models": [], "current": "base"},
    "list_correction_models": {
        "type": "correction_models",
        "supported": False,
        "enabled": False,
        "current": None,
        "models": [],
    },
}


def send(conn, message):
    conn.sendall((json.dumps(message) + "\n").encode())


def serve(conn):
    with conn:
        reader = conn.makefile("r")
        line = reader.readline()
        if not line:
            return
        command = json.loads(line)
        if command.get("type") == "follow":
            send(conn, {"type": "daemon_info", "binary_path": "/usr/bin/voicsh", "version": VERSION})
            reader.read()  # hold the stream open until the client hangs up
            return
        send(conn, REPLIES.get(command.get("type"), {"type": "ok"}))


def main():
    path = sys.argv[1]
    if os.path.exists(path):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(8)
    print(f"fake daemon listening on {path}", flush=True)
    while True:
        conn, _ = server.accept()
        threading.Thread(target=serve, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    main()
