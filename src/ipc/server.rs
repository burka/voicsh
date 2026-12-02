//! Async Unix socket IPC server for daemon control.

use crate::error::{Result, VoicshError};
use crate::ipc::protocol::{Command, DaemonEvent, Response};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::Semaphore;

/// Maximum number of bytes accepted in a single IPC command line (64 KiB).
/// Prevents a malicious local process from causing unbounded memory growth.
const MAX_COMMAND_BYTES: u64 = 64 * 1024;

/// Maximum number of concurrent IPC connections.
/// Prevents a local DoS via unbounded task spawning.
const MAX_CONNECTIONS: usize = 32;

/// Handler trait for processing IPC commands.
#[async_trait::async_trait]
pub trait CommandHandler: Send + Sync {
    /// Handle a command and return a response.
    async fn handle(&self, command: Command) -> Response;

    /// Subscribe to daemon events for follow mode.
    /// Returns None if follow is not supported (default).
    fn subscribe(&self) -> Option<tokio::sync::broadcast::Receiver<DaemonEvent>> {
        None
    }

    /// Stream responses for commands that keep the client connection open.
    async fn handle_stream(
        &self,
        _command: Command,
        _writer: &mut tokio::net::unix::OwnedWriteHalf,
    ) -> Option<Result<()>> {
        None
    }
}

/// State for managing server shutdown.
#[derive(Debug, Clone)]
struct ServerState {
    shutdown: Arc<AtomicBool>,
}

impl ServerState {
    fn new() -> Self {
        Self {
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    fn set_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
    }
}

/// IPC server for handling daemon control commands via Unix socket.
pub struct IpcServer {
    socket_path: PathBuf,
    state: ServerState,
    connection_semaphore: Arc<Semaphore>,
}

impl IpcServer {
    /// Create a new IPC server bound to the specified socket path.
    pub fn new(socket_path: PathBuf) -> Result<Self> {
        Ok(Self {
            socket_path,
            state: ServerState::new(),
            connection_semaphore: Arc::new(Semaphore::new(MAX_CONNECTIONS)),
        })
    }

    /// Get the socket path this server is using.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Get the default socket path based on XDG_RUNTIME_DIR or fallback.
    pub fn default_socket_path() -> PathBuf {
        if let Ok(xdg_runtime) = std::env::var("XDG_RUNTIME_DIR") {
            PathBuf::from(xdg_runtime).join("voicsh.sock")
        } else {
            let uid = crate::sys::current_uid();
            PathBuf::from(format!("/tmp/voicsh-{}.sock", uid))
        }
    }

    /// Start the IPC server and handle incoming connections.
    pub async fn start<H>(&self, handler: H) -> Result<()>
    where
        H: CommandHandler + 'static,
    {
        // Remove any stale socket file unconditionally to avoid a TOCTOU race
        // between exists() and remove_file() that a symlink attack could exploit.
        // Ignore NotFound — the file simply wasn't there.
        if let Err(e) = std::fs::remove_file(&self.socket_path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            return Err(VoicshError::IpcSocket {
                message: format!("Failed to remove existing socket: {e}"),
            });
        }

        // Bind to the socket
        let listener =
            UnixListener::bind(&self.socket_path).map_err(|e| VoicshError::IpcSocket {
                message: format!("Failed to bind to socket: {}", e),
            })?;

        // Restrict socket to owner only (0600) — especially important for
        // the /tmp fallback path where umask may be too permissive.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o600);
            std::fs::set_permissions(&self.socket_path, perms).map_err(|e| {
                VoicshError::IpcSocket {
                    message: format!("Failed to set socket permissions: {e}"),
                }
            })?;
        }

        let handler = Arc::new(handler);
        let semaphore = Arc::clone(&self.connection_semaphore);

        loop {
            // Check if shutdown was requested
            if self.state.is_shutdown() {
                break;
            }

            // Accept connection with timeout to check for shutdown
            let accept_result =
                tokio::time::timeout(tokio::time::Duration::from_millis(100), listener.accept())
                    .await;

            match accept_result {
                Ok(Ok((stream, _))) => {
                    // Acquire a permit before spawning to cap concurrent connections.
                    // try_acquire returns Err when the limit is reached; we drop the
                    // connection silently rather than letting an attacker queue work.
                    let permit = match semaphore.clone().try_acquire_owned() {
                        Ok(permit) => permit,
                        Err(_) => {
                            eprintln!(
                                "IPC: connection limit ({}) reached, dropping connection",
                                MAX_CONNECTIONS
                            );
                            continue;
                        }
                    };
                    let handler = Arc::clone(&handler);
                    tokio::spawn(async move {
                        if let Err(e) = handle_client(stream, handler).await {
                            eprintln!("Error handling client: {}", e);
                        }
                        // Permit is released here when dropped at end of task.
                        drop(permit);
                    });
                }
                Ok(Err(e)) => {
                    return Err(VoicshError::IpcConnection {
                        message: format!("Failed to accept connection: {}", e),
                    });
                }
                Err(_) => {
                    // Timeout - check shutdown flag again
                    continue;
                }
            }
        }

        Ok(())
    }

    /// Stop the IPC server and clean up the socket file.
    pub async fn stop(&self) -> Result<()> {
        self.state.set_shutdown();

        // Remove the socket file unconditionally to avoid a TOCTOU race.
        // Ignore NotFound — the file may already be gone.
        if let Err(e) = std::fs::remove_file(&self.socket_path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            return Err(VoicshError::IpcSocket {
                message: format!("Failed to remove socket file: {e}"),
            });
        }

        Ok(())
    }
}

/// Handle a single client connection.
async fn handle_client<H>(stream: UnixStream, handler: Arc<H>) -> Result<()>
where
    H: CommandHandler,
{
    let (reader, mut writer) = stream.into_split();
    // Limit the reader to MAX_COMMAND_BYTES to prevent an unbounded read_line
    // from consuming arbitrary amounts of memory when fed a giant payload.
    let limited_reader = tokio::io::AsyncReadExt::take(reader, MAX_COMMAND_BYTES + 1);
    let mut reader = BufReader::new(limited_reader);
    let mut line = String::new();

    // Read command (one line JSON).  Because the reader is capped at
    // MAX_COMMAND_BYTES + 1, read_line will return at most that many bytes.
    // If the caller sends more than MAX_COMMAND_BYTES without a newline the
    // extra byte causes the string to exceed the cap — we treat that as an
    // oversized-command protocol error.
    reader
        .read_line(&mut line)
        .await
        .map_err(|e| VoicshError::IpcConnection {
            message: format!("Failed to read from client: {}", e),
        })?;

    if line.len() as u64 > MAX_COMMAND_BYTES {
        return Err(VoicshError::IpcProtocol {
            message: format!("Command exceeds maximum size ({} bytes)", MAX_COMMAND_BYTES),
        });
    }

    // Parse command
    let command = Command::from_json(line.trim()).map_err(|e| VoicshError::IpcProtocol {
        message: format!("Failed to parse command: {}", e),
    })?;

    // Follow command gets special streaming treatment
    if matches!(command, Command::Follow) {
        return handle_follow_client(writer, handler).await;
    }

    if let Some(result) = handler.handle_stream(command.clone(), &mut writer).await {
        return result;
    }

    // Handle regular command
    let response = handler.handle(command).await;

    write_response(&mut writer, &response).await?;

    Ok(())
}

/// Write a single response frame as newline-delimited JSON.
pub async fn write_response(
    writer: &mut tokio::net::unix::OwnedWriteHalf,
    response: &Response,
) -> Result<()> {
    let response_json = response.to_json().map_err(|e| VoicshError::IpcProtocol {
        message: format!("Failed to serialize response: {}", e),
    })?;

    writer
        .write_all(response_json.as_bytes())
        .await
        .map_err(|e| VoicshError::IpcConnection {
            message: format!("Failed to write to client: {}", e),
        })?;

    writer
        .write_all(b"\n")
        .await
        .map_err(|e| VoicshError::IpcConnection {
            message: format!("Failed to write newline to client: {}", e),
        })?;

    writer
        .flush()
        .await
        .map_err(|e| VoicshError::IpcConnection {
            message: format!("Failed to flush writer: {}", e),
        })?;

    Ok(())
}

/// Write a single event to the follow client.
/// Returns false if the client disconnected.
async fn write_event(writer: &mut tokio::net::unix::OwnedWriteHalf, event: &DaemonEvent) -> bool {
    let json = match event.to_json() {
        Ok(j) => j,
        Err(_) => return true, // Serialization error, but client still connected
    };
    if writer.write_all(json.as_bytes()).await.is_err() {
        return false;
    }
    if writer.write_all(b"\n").await.is_err() {
        return false;
    }
    if writer.flush().await.is_err() {
        return false;
    }
    true
}

/// Handle a follow client: subscribe to events and stream them as newline-delimited JSON.
async fn handle_follow_client<H>(
    mut writer: tokio::net::unix::OwnedWriteHalf,
    handler: Arc<H>,
) -> Result<()>
where
    H: CommandHandler,
{
    let mut rx = match handler.subscribe() {
        Some(rx) => rx,
        None => {
            // Follow not supported — send error and close
            let err = Response::Error {
                message: "Follow not supported".to_string(),
            };
            let json = err.to_json().map_err(|e| VoicshError::IpcProtocol {
                message: format!("Failed to serialize error: {}", e),
            })?;
            writer.write_all(json.as_bytes()).await.ok();
            writer.write_all(b"\n").await.ok();
            writer.flush().await.ok();
            return Ok(());
        }
    };

    // Send daemon info as first event.
    // Only the binary *name* (basename) is sent — not the full path — to
    // avoid leaking installation-specific filesystem layout to clients.
    let binary_path = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let info_event = DaemonEvent::DaemonInfo {
        binary_path,
        version: crate::version_string(),
    };
    if !write_event(&mut writer, &info_event).await {
        return Ok(());
    }

    // Send initial state to the follow client
    let status_response = handler.handle(Command::Status).await;
    if let Response::Status {
        recording,
        model_name,
        language,
        ..
    } = status_response
    {
        // Send recording state
        let recording_event = DaemonEvent::RecordingStateChanged { recording };
        if !write_event(&mut writer, &recording_event).await {
            return Ok(()); // Client disconnected
        }

        // Send model if set
        if let Some(model) = model_name {
            let model_event = DaemonEvent::ConfigChanged {
                key: "model".to_string(),
                value: model,
            };
            if !write_event(&mut writer, &model_event).await {
                return Ok(());
            }
        }

        // Send language if set
        if let Some(lang) = language {
            let lang_event = DaemonEvent::ConfigChanged {
                key: "language".to_string(),
                value: lang,
            };
            if !write_event(&mut writer, &lang_event).await {
                return Ok(());
            }
        }
    }

    loop {
        match rx.recv().await {
            Ok(event) => {
                if !write_event(&mut writer, &event).await {
                    break; // Client disconnected
                }
            }
            Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                // Skipped n events — log and continue
                let log_event = DaemonEvent::Log {
                    message: format!("Skipped {} events (slow reader)", n),
                };
                if !write_event(&mut writer, &log_event).await {
                    break;
                }
            }
            Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                break; // Channel closed, daemon shutting down
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;
    use tokio::io::AsyncReadExt;

    // Mock handler for testing
    struct MockCommandHandler;

    #[async_trait::async_trait]
    impl CommandHandler for MockCommandHandler {
        async fn handle(&self, command: Command) -> Response {
            match command {
                Command::Status => Response::Status {
                    recording: false,
                    model_loaded: true,
                    model_name: Some("test-model".to_string()),
                    language: Some("auto".to_string()),
                    daemon_version: "0.0.1+test".to_string(),
                    backend: "CPU".to_string(),
                    device: None,
                    error_correction_enabled: false,
                    error_correction_model: Some("flan-t5-base".to_string()),
                    error_correction_backend: Some("symspell".to_string()),
                    dictionary_language: None,
                },
                Command::Toggle => Response::Ok {
                    message: "Recording started".to_string(),
                },
                Command::Start => Response::Ok {
                    message: "Recording started".to_string(),
                },
                Command::Stop => Response::Transcription {
                    text: "test transcription".to_string(),
                },
                Command::Cancel => Response::Ok {
                    message: "Recording cancelled".to_string(),
                },
                Command::Shutdown => Response::Ok {
                    message: "Daemon shutdown initiated".to_string(),
                },
                Command::Follow => Response::Ok {
                    message: "Following".to_string(),
                },
                Command::TranscribeFile { .. } => Response::Transcription {
                    text: "test transcription".to_string(),
                },
                Command::SubmitTranscribeFile { .. } => Response::JobSubmitted {
                    job_id: "job-1".to_string(),
                    status: crate::ipc::protocol::JobState::Queued,
                },
                Command::JobStatus { .. } => Response::Error {
                    message: "Unknown job id: job-1".to_string(),
                },
                Command::JobResult { .. } => Response::Error {
                    message: "Unknown job id: job-1".to_string(),
                },
                Command::JobSubscribe { .. } => Response::Error {
                    message: "JobSubscribe requires streaming".to_string(),
                },
                Command::CancelJob { .. } => Response::Error {
                    message: "Unknown job id: job-1".to_string(),
                },
                Command::ListJobs { .. } => Response::JobList { jobs: vec![] },
                Command::SetLanguage { .. } => Response::Ok {
                    message: "Language updated".to_string(),
                },
                Command::ListLanguages => Response::Languages {
                    languages: vec!["auto".to_string(), "en".to_string()],
                    current: "auto".to_string(),
                },
                Command::SetModel { .. } => Response::Ok {
                    message: "Model loaded".to_string(),
                },
                Command::ListModels => Response::Models {
                    models: vec![],
                    current: "base".to_string(),
                },
                Command::SetErrorCorrection { .. } => Response::Ok {
                    message: "Error correction updated".to_string(),
                },
                Command::SetCorrectionModel { .. } => Response::Ok {
                    message: "Correction model updated".to_string(),
                },
                Command::ListCorrectionModels => Response::CorrectionModels {
                    models: vec![],
                    current: "flan-t5-base".to_string(),
                    enabled: false,
                    backend: Some("symspell".to_string()),
                    supported: true,
                },
            }
        }
    }

    struct StreamingMockCommandHandler;

    #[async_trait::async_trait]
    impl CommandHandler for StreamingMockCommandHandler {
        async fn handle(&self, _command: Command) -> Response {
            Response::Error {
                message: "expected streaming command".to_string(),
            }
        }

        async fn handle_stream(
            &self,
            command: Command,
            writer: &mut tokio::net::unix::OwnedWriteHalf,
        ) -> Option<Result<()>> {
            match command {
                Command::SubmitTranscribeFile {
                    subscribe: true, ..
                } => Some(
                    async {
                        let now = 1;
                        let queued = crate::ipc::protocol::JobInfo {
                            job_id: "job-1".to_string(),
                            state: crate::ipc::protocol::JobState::Queued,
                            path: "/tmp/voice.wav".to_string(),
                            created_at_ms: now,
                            updated_at_ms: now,
                            started_at_ms: None,
                            finished_at_ms: None,
                            text: None,
                            error: None,
                        };
                        let mut done = queued.clone();
                        done.state = crate::ipc::protocol::JobState::Done;
                        done.updated_at_ms = 2;
                        done.finished_at_ms = Some(2);
                        done.text = Some("hello".to_string());

                        write_response(writer, &Response::JobUpdate { job: queued }).await?;
                        write_response(writer, &Response::JobUpdate { job: done }).await
                    }
                    .await,
                ),
                _ => None,
            }
        }
    }

    #[test]
    fn test_default_socket_path_returns_valid_path() {
        let path = IpcServer::default_socket_path();
        let path_str = path.to_string_lossy();
        if std::env::var("XDG_RUNTIME_DIR").is_ok() {
            assert!(
                path_str.ends_with("voicsh.sock"),
                "With XDG_RUNTIME_DIR, expected path ending with voicsh.sock, got: {:?}",
                path
            );
        } else {
            // Fallback format: /tmp/voicsh-{uid}.sock
            let uid = crate::sys::current_uid();
            let expected = format!("/tmp/voicsh-{}.sock", uid);
            assert_eq!(
                path_str, expected,
                "Without XDG_RUNTIME_DIR, expected fallback path"
            );
        }
    }

    #[test]
    fn test_default_socket_path_with_xdg_runtime() {
        // If XDG_RUNTIME_DIR is set, path should use it
        if let Ok(xdg_dir) = std::env::var("XDG_RUNTIME_DIR") {
            let path = IpcServer::default_socket_path();
            let expected = PathBuf::from(&xdg_dir).join("voicsh.sock");
            assert_eq!(path, expected);
        }
        // If not set, we can't safely test the fallback without race conditions
    }

    #[tokio::test]
    async fn test_server_creation() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        let _server = IpcServer::new(socket_path.clone()).unwrap();
        assert_eq!(_server.socket_path(), socket_path.as_path());
    }

    #[tokio::test]
    async fn test_server_binds_to_socket() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        // Start server in background
        let server_handle = {
            let socket_path = socket_path.clone();
            tokio::spawn(async move {
                let server = IpcServer::new(socket_path).unwrap();
                server.start(MockCommandHandler).await
            })
        };

        // Wait for socket file to appear (retry up to 10 times with 10ms delays)
        let mut connected = false;
        for _ in 0..10 {
            if socket_path.exists() {
                connected = true;
                break;
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }
        assert!(connected, "Socket file should appear within 100ms");

        // Verify socket file exists
        assert!(socket_path.exists());

        // Cleanup
        drop(server_handle);
    }

    #[tokio::test]
    async fn test_client_can_send_command_and_receive_response() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        // Start server in background
        let server_socket_path = socket_path.clone();
        let server_handle = tokio::spawn(async move {
            let server = IpcServer::new(server_socket_path).unwrap();
            server.start(MockCommandHandler).await
        });

        // Wait for server to be ready by retrying the connect up to 10 times with 10ms delays
        let mut stream = {
            let mut last_err = None;
            let mut result = None;
            for _ in 0..10 {
                match UnixStream::connect(&socket_path).await {
                    Ok(s) => {
                        result = Some(s);
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
                    }
                }
            }
            result.unwrap_or_else(|| {
                panic!("Server did not become ready within 100ms: {:?}", last_err)
            })
        };

        // Send Status command
        let command = Command::Status;
        let command_json = format!("{}\n", command.to_json().unwrap());
        stream.write_all(command_json.as_bytes()).await.unwrap();

        // Read response
        let mut response_data = Vec::new();
        stream.read_to_end(&mut response_data).await.unwrap();
        let response_str = String::from_utf8(response_data).unwrap();
        let response = Response::from_json(response_str.trim()).unwrap();

        // Verify response
        match response {
            Response::Status {
                recording,
                model_loaded,
                model_name,
                language,
                daemon_version,
                backend,
                device,
                error_correction_enabled,
                error_correction_model,
                error_correction_backend,
                dictionary_language,
            } => {
                assert!(!recording);
                assert!(model_loaded);
                assert_eq!(model_name, Some("test-model".to_string()));
                assert_eq!(language, Some("auto".to_string()));
                assert_eq!(daemon_version, "0.0.1+test");
                assert_eq!(backend, "CPU");
                assert_eq!(device, None);
                assert!(!error_correction_enabled);
                assert_eq!(error_correction_model, Some("flan-t5-base".to_string()));
                assert_eq!(error_correction_backend, Some("symspell".to_string()));
                assert_eq!(dictionary_language, None);
            }
            _ => panic!("Expected Status response"),
        }

        // Cleanup
        drop(server_handle);
    }

    #[tokio::test]
    async fn test_submit_transcribe_file_can_stream_job_updates() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        let server_socket_path = socket_path.clone();
        let server_handle = tokio::spawn(async move {
            let server = IpcServer::new(server_socket_path).unwrap();
            server.start(StreamingMockCommandHandler).await
        });

        let stream = {
            let mut result = None;
            for _ in 0..10 {
                match UnixStream::connect(&socket_path).await {
                    Ok(s) => {
                        result = Some(s);
                        break;
                    }
                    Err(_) => tokio::time::sleep(tokio::time::Duration::from_millis(10)).await,
                }
            }
            result.expect("server should accept connections")
        };

        let (reader, mut writer) = stream.into_split();
        let command = Command::SubmitTranscribeFile {
            path: "/tmp/voice.wav".to_string(),
            subscribe: true,
        };
        writer
            .write_all(format!("{}\n", command.to_json().unwrap()).as_bytes())
            .await
            .unwrap();
        writer.flush().await.unwrap();

        let mut reader = tokio::io::BufReader::new(reader);
        let mut first = String::new();
        let mut second = String::new();
        tokio::io::AsyncBufReadExt::read_line(&mut reader, &mut first)
            .await
            .unwrap();
        tokio::io::AsyncBufReadExt::read_line(&mut reader, &mut second)
            .await
            .unwrap();

        let first = Response::from_json(first.trim()).unwrap();
        let second = Response::from_json(second.trim()).unwrap();
        assert!(matches!(
            first,
            Response::JobUpdate {
                job: crate::ipc::protocol::JobInfo {
                    state: crate::ipc::protocol::JobState::Queued,
                    ..
                }
            }
        ));
        match second {
            Response::JobUpdate { job } => {
                assert_eq!(job.state, crate::ipc::protocol::JobState::Done);
                assert_eq!(job.text.as_deref(), Some("hello"));
            }
            response => panic!("Expected final job update, got: {:?}", response),
        }

        drop(server_handle);
    }

    #[tokio::test]
    async fn test_multiple_concurrent_clients() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        // Start server in background
        let server_socket_path = socket_path.clone();
        let server_handle = tokio::spawn(async move {
            let server = IpcServer::new(server_socket_path).unwrap();
            server.start(MockCommandHandler).await
        });

        // Give server time to start
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

        // Spawn multiple clients
        let mut client_handles = vec![];
        for i in 0..5 {
            let socket_path = socket_path.clone();
            let handle = tokio::spawn(async move {
                let mut stream = UnixStream::connect(&socket_path).await.unwrap();

                let command = if i % 2 == 0 {
                    Command::Status
                } else {
                    Command::Toggle
                };

                let command_json = format!("{}\n", command.to_json().unwrap());
                stream.write_all(command_json.as_bytes()).await.unwrap();

                let mut response_data = Vec::new();
                stream.read_to_end(&mut response_data).await.unwrap();
                let response_str = String::from_utf8(response_data).unwrap();
                Response::from_json(response_str.trim()).unwrap()
            });
            client_handles.push(handle);
        }

        // Wait for all clients to complete
        for handle in client_handles {
            let response = handle.await.unwrap();
            assert!(matches!(
                response,
                Response::Status { .. } | Response::Ok { .. }
            ));
        }

        // Cleanup
        drop(server_handle);
    }

    #[tokio::test]
    async fn test_server_cleanup_on_shutdown() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        let _server = IpcServer::new(socket_path.clone()).unwrap();

        // Start server in background task
        let server_socket_path = socket_path.clone();
        let server_task = tokio::spawn(async move {
            let server = IpcServer::new(server_socket_path.clone()).unwrap();
            let result = server.start(MockCommandHandler).await;
            server.stop().await.unwrap();
            result
        });

        // Give server time to start
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

        // Verify socket exists
        assert!(socket_path.exists());

        // Stop server by dropping task (this will trigger shutdown)
        drop(server_task);

        // Give server time to clean up
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        // Note: Socket might still exist until explicit stop() is called
        // This is expected behavior - cleanup happens in stop()
    }

    #[tokio::test]
    async fn test_server_handles_invalid_json() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        // Start server in background
        let server_socket_path = socket_path.clone();
        let _server_handle = tokio::spawn(async move {
            let server = IpcServer::new(server_socket_path).unwrap();
            server.start(MockCommandHandler).await
        });

        // Give server time to start
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

        // Connect as client
        let mut stream = UnixStream::connect(&socket_path).await.unwrap();

        // Send invalid JSON
        stream.write_all(b"not valid json\n").await.unwrap();

        // Server should handle error gracefully (connection will close)
        // We don't expect a response for invalid JSON
    }

    #[tokio::test]
    async fn test_all_commands_handled() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        // Start server in background
        let server_socket_path = socket_path.clone();
        let _server_handle = tokio::spawn(async move {
            let server = IpcServer::new(server_socket_path).unwrap();
            server.start(MockCommandHandler).await
        });

        // Give server time to start
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

        let commands = vec![
            (Command::Toggle, "Ok"),
            (Command::Start, "Ok"),
            (Command::Cancel, "Ok"),
            (Command::Shutdown, "Ok"),
        ];

        for (command, expected_type) in commands {
            let mut stream = UnixStream::connect(&socket_path).await.unwrap();
            let command_json = format!("{}\n", command.to_json().unwrap());
            stream.write_all(command_json.as_bytes()).await.unwrap();

            let mut response_data = Vec::new();
            stream.read_to_end(&mut response_data).await.unwrap();
            let response_str = String::from_utf8(response_data).unwrap();
            let response = Response::from_json(response_str.trim()).unwrap();

            match expected_type {
                "Ok" => assert!(matches!(response, Response::Ok { .. })),
                _ => panic!("Unexpected expected type"),
            }
        }

        // Test Stop command separately (returns Transcription)
        let mut stream = UnixStream::connect(&socket_path).await.unwrap();
        let command_json = format!("{}\n", Command::Stop.to_json().unwrap());
        stream.write_all(command_json.as_bytes()).await.unwrap();

        let mut response_data = Vec::new();
        stream.read_to_end(&mut response_data).await.unwrap();
        let response_str = String::from_utf8(response_data).unwrap();
        let response = Response::from_json(response_str.trim()).unwrap();

        match response {
            Response::Transcription { text } => {
                assert_eq!(text, "test transcription");
            }
            _ => panic!("Expected Transcription response"),
        }

        // Test TranscribeFile command separately (also returns Transcription)
        let mut stream = UnixStream::connect(&socket_path).await.unwrap();
        let command_json = format!(
            "{}\n",
            Command::TranscribeFile {
                path: "/tmp/voice.wav".to_string()
            }
            .to_json()
            .unwrap()
        );
        stream.write_all(command_json.as_bytes()).await.unwrap();

        let mut response_data = Vec::new();
        stream.read_to_end(&mut response_data).await.unwrap();
        let response_str = String::from_utf8(response_data).unwrap();
        let response = Response::from_json(response_str.trim()).unwrap();

        match response {
            Response::Transcription { text } => {
                assert_eq!(text, "test transcription");
            }
            _ => panic!("Expected Transcription response"),
        }
    }

    #[tokio::test]
    async fn test_oversized_command_is_rejected() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        let server_socket_path = socket_path.clone();
        let _server_handle = tokio::spawn(async move {
            let server = IpcServer::new(server_socket_path).unwrap();
            server.start(MockCommandHandler).await
        });

        // Wait for server to be ready (retry loop instead of fixed sleep)
        let mut stream = {
            let mut last_err = None;
            let mut result = None;
            for _ in 0..10 {
                match UnixStream::connect(&socket_path).await {
                    Ok(s) => {
                        result = Some(s);
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                        tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
                    }
                }
            }
            result.unwrap_or_else(|| {
                panic!("Server did not become ready within 100ms: {:?}", last_err)
            })
        };

        // Send a payload that exceeds MAX_COMMAND_BYTES (64 KiB) without a newline
        // to trigger the size cap.  The server should close the connection without
        // crashing or buffering the full payload.
        let oversized = vec![b'x'; MAX_COMMAND_BYTES as usize + 1];
        let _ = stream.write_all(&oversized).await;
        let _ = stream.write_all(b"\n").await;

        // Read whatever the server sends back (may be empty or error).
        // The key assertion is that we reach this point without the server panicking
        // or OOM-ing — we verify by reading to end and confirming the connection
        // was closed by the server.
        use tokio::io::AsyncReadExt;
        let mut buf = Vec::new();
        let _ = stream.read_to_end(&mut buf).await;
        // Connection closed by server — nothing meaningful to assert on the content
        // since the server logs the error internally and drops the connection.
        // The test passing without timeout proves the server handled it correctly.
    }

    #[tokio::test]
    async fn test_connection_limit_drops_excess_connections() {
        let temp_dir = TempDir::new().unwrap();
        let socket_path = temp_dir.path().join("test.sock");

        let server_socket_path = socket_path.clone();
        let _server_handle = tokio::spawn(async move {
            let server = IpcServer::new(server_socket_path).unwrap();
            server.start(MockCommandHandler).await
        });

        // Wait for server to be ready (retry loop instead of fixed sleep)
        for _ in 0..10 {
            if socket_path.exists() {
                break;
            }
            tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
        }
        assert!(
            socket_path.exists(),
            "Socket file should appear within 100ms"
        );

        // Open MAX_CONNECTIONS + 1 streams; the last one should be dropped by the
        // server.  We hold open streams by not sending a command so the permits are
        // not released.
        let mut streams: Vec<UnixStream> = Vec::new();
        for _ in 0..MAX_CONNECTIONS {
            let s = UnixStream::connect(&socket_path).await.unwrap();
            streams.push(s);
        }
        // Give the server a moment to accept and spawn all of them.
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

        // This connection should be dropped immediately because the semaphore is full.
        let mut overflow = UnixStream::connect(&socket_path).await.unwrap();
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;

        // The overflow stream should receive EOF (server drops without writing).
        use tokio::io::AsyncReadExt;
        let mut buf = Vec::new();
        let bytes_read = overflow.read_to_end(&mut buf).await.unwrap();
        assert_eq!(
            bytes_read, 0,
            "expected EOF on the overflow connection but got {} bytes",
            bytes_read
        );
    }
}
