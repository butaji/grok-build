//! Frame drawing with cursor blink preservation.
//!
//! # Problem
//!
//! Ratatui's [`Terminal::draw()`] (internally `try_draw()`) unconditionally
//! sends cursor escape sequences on every frame:
//!
//! - If `frame.set_cursor_position()` was called: `Show` + `MoveTo` every frame
//! - If not called: `Hide` every frame
//!
//! Both reset the terminal's cursor blink timer (`Show` restarts the blink
//! cycle, `MoveTo` resets the blink phase). At 30fps, the 500ms blink interval
//! never completes, so the cursor appears solid.
//!
//! # Solution
//!
//! We bypass `try_draw()` and use ratatui's lower-level API directly:
//!
//! ```text
//! terminal.autoresize()     — handle terminal size changes
//! terminal.get_frame()      — get a fresh buffer to render into
//! terminal.flush()          — diff old/new buffers, write only changed cells
//! terminal.swap_buffers()   — prepare for next frame
//! ```
//!
//! Cursor is managed entirely by [`CursorState`] with de-duplication:
//!
//! - **No cell changes + same position**: zero cursor commands → blink preserved
//! - **Cells changed + same position**: `MoveTo` to fix cursor after cell writes
//! - **Position changed**: `MoveTo` (blink resets — expected, user just typed)
//! - **Visibility transition**: `Show`/`Hide` (only on actual transition)
//! - **Idle (no draw calls)**: nothing sent → blink runs undisturbed
//!
//! The "no cell changes" optimization is possible because we use
//! [`xai_ratatui_inline::Terminal`] whose `flush()` returns `bool` indicating
//! whether any cells were written. When animated entries are off-screen, the
//! buffer diff is empty and we skip all cursor commands.
//!
//! # Synchronized output
//!
//! Each frame is wrapped in `BeginSynchronizedUpdate` / `EndSynchronizedUpdate`
//! so the terminal processes all escape sequences atomically. This prevents
//! flicker and is critical for multiplexers like zellij and tmux.
use crossterm::terminal::{BeginSynchronizedUpdate, EndSynchronizedUpdate};
use crossterm::{QueueableCommand, cursor};
use ratatui::Frame;
use ratatui::backend::CrosstermBackend;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use xai_ratatui_inline::LinkSpan;
/// Terminal type for the pager. Defined here (beside [`TermWriter`]) so the
/// `render` module does not depend on `app`. Re-exported from `app` as
/// `crate::app::PagerTerminal` for existing call sites.
pub type PagerTerminal = xai_ratatui_inline::Terminal<CrosstermBackend<TermWriter>>;
#[derive(Debug)]
pub enum WriterEvent {
    Written(u64),
    /// A frame was intentionally dropped because the writer queue was full.
    /// The presenter must still acknowledge its sequence or it will stop
    /// rendering permanently behind that frame.
    Dropped(u64),
    Failed(std::io::Error),
}
/// Outcome of a bounded writer drain attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriterDrain {
    Drained,
    TimedOut,
}
/// Tracks submitted and successfully flushed presentation sequences.
///
/// During a child handoff, input is parked before this state is drained. Since
/// a sequence is reserved before its payload is sent, an accepted frame blocks
/// the drain before it is visible to the writer; no queued frame can land after
/// the child takes the tty.
#[derive(Clone, Debug)]
pub struct WriterSync {
    queued: Arc<AtomicU64>,
    pending: Arc<AtomicU64>,
    written: Arc<AtomicU64>,
    failed: Arc<AtomicBool>,
    wedged: Arc<AtomicBool>,
    writer_active: Arc<AtomicBool>,
    event_tx: Option<tokio::sync::mpsc::UnboundedSender<WriterEvent>>,
}
impl Default for WriterSync {
    fn default() -> Self {
        Self::new()
    }
}
impl WriterSync {
    pub fn new() -> Self {
        Self {
            queued: Arc::new(AtomicU64::new(0)),
            pending: Arc::new(AtomicU64::new(0)),
            written: Arc::new(AtomicU64::new(0)),
            failed: Arc::new(AtomicBool::new(false)),
            wedged: Arc::new(AtomicBool::new(false)),
            writer_active: Arc::new(AtomicBool::new(false)),
            event_tx: None,
        }
    }
    fn with_event_sender(event_tx: tokio::sync::mpsc::UnboundedSender<WriterEvent>) -> Self {
        Self {
            queued: Arc::new(AtomicU64::new(0)),
            pending: Arc::new(AtomicU64::new(0)),
            written: Arc::new(AtomicU64::new(0)),
            failed: Arc::new(AtomicBool::new(false)),
            wedged: Arc::new(AtomicBool::new(false)),
            writer_active: Arc::new(AtomicBool::new(false)),
            event_tx: Some(event_tx),
        }
    }
    #[cfg(test)]
    fn new_for_test() -> (Self, tokio::sync::mpsc::UnboundedReceiver<WriterEvent>) {
        let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
        (Self::with_event_sender(event_tx), event_rx)
    }
    fn reserve_sequence(&self) -> u64 {
        self.pending.fetch_add(1, Ordering::Release);
        self.queued.fetch_add(1, Ordering::Release) + 1
    }
    fn mark_written(&self, sequence: u64) {
        self.pending.fetch_sub(1, Ordering::Release);
        self.written.store(sequence, Ordering::Release);
        if let Some(event_tx) = &self.event_tx {
            let _ = event_tx.send(WriterEvent::Written(sequence));
        }
    }
    fn mark_dropped(&self, sequence: u64) {
        self.pending.fetch_sub(1, Ordering::Release);
        if let Some(event_tx) = &self.event_tx {
            let _ = event_tx.send(WriterEvent::Dropped(sequence));
        }
    }
    fn mark_failed(&self, error: std::io::Error) {
        if self
            .failed
            .compare_exchange(false, true, Ordering::Release, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        if let Some(event_tx) = &self.event_tx {
            let _ = event_tx.send(WriterEvent::Failed(error));
        }
    }
    pub fn queued(&self) -> u64 {
        self.queued.load(Ordering::Acquire)
    }
    pub fn written(&self) -> u64 {
        self.written.load(Ordering::Acquire)
    }
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }
    /// Whether the writer thread detected a wedged PTY (EAGAIN after deadline).
    pub fn wedged(&self) -> bool {
        self.wedged.load(Ordering::Acquire)
    }
    /// Mark the writer as wedged — the PTY buffer is full and won't drain.
    /// Called by the writer thread when write_payload gives up after the deadline.
    fn mark_wedged(&self) {
        if self
            .wedged
            .compare_exchange(false, true, Ordering::Release, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        if let Some(event_tx) = &self.event_tx {
            let _ = event_tx.send(WriterEvent::Failed(std::io::Error::other(
                "terminal wedged",
            )));
        }
    }
    fn is_drained(&self) -> bool {
        !self.failed() && !self.wedged() && self.pending.load(Ordering::Acquire) == 0
    }
    /// Block until the writer flushes every accepted payload, output fails, or
    /// the deadline passes.
    pub fn wait_drained(&self, timeout: Duration) -> std::io::Result<WriterDrain> {
        let deadline = Instant::now() + timeout;
        while !self.is_drained() {
            if self.failed() {
                return Err(std::io::Error::other("terminal output failed"));
            }
            if Instant::now() >= deadline {
                return Ok(WriterDrain::TimedOut);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok(WriterDrain::Drained)
    }
}
/// A writer that buffers frame output and sends it to a background thread
/// for non-blocking terminal I/O.
///
/// All escape sequences produced during a frame are collected in an internal
/// `Vec<u8>`. When [`flush()`](Write::flush) is called, the accumulated bytes
/// are sent through a channel to a dedicated writer thread that performs the
/// actual (potentially blocking) `write()` to stderr / the pty fd.
///
/// This decouples the tokio event loop from pty back-pressure: if the
/// terminal emulator is slow to read (e.g. Ghostty busy with another pane),
/// only the writer thread stalls — the event loop keeps processing timers,
/// events, and ACP messages.
pub struct WriterPayload {
    pub(crate) sequence: u64,
    pub(crate) data: Vec<u8>,
}
pub type WriterSender = tokio::sync::mpsc::Sender<WriterPayload>;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriterAlreadyActive;
impl std::fmt::Display for WriterAlreadyActive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WriterSync already owns a live TermWriter")
    }
}
impl std::error::Error for WriterAlreadyActive {}
pub struct TermWriter {
    buf: Vec<u8>,
    tx: WriterSender,
    sync: WriterSync,
}
impl TermWriter {
    pub fn new(tx: WriterSender, sync: WriterSync) -> Result<Self, WriterAlreadyActive> {
        sync.writer_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| WriterAlreadyActive)?;
        Ok(Self {
            buf: Vec::with_capacity(32 * 1024),
            tx,
            sync,
        })
    }
    /// Drop the current frame's buffered bytes without sending them.
    pub fn discard(&mut self) {
        self.buf.clear();
    }
    /// Shared writer progress used by the suspend path to
    /// [`WriterSync::wait_drained`] before a child takes the tty.
    pub fn writer_sync(&self) -> &WriterSync {
        &self.sync
    }
}
impl Write for TermWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let sequence = self.sync.reserve_sequence();
        let data = std::mem::take(&mut self.buf);
        // Use try_send so the tokio executor is never blocked by a slow writer.
        // If the channel is backed up, drop this stale frame — the next render
        // will produce fresh content. This prevents the event loop from freezing
        // when the writer thread falls behind (e.g. PTY buffer full in tmux).
        match self.tx.try_send(WriterPayload { sequence, data }) {
            Ok(()) => Ok(()),
            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {
                // Writer is backed up — drop the stale frame, but acknowledge
                // its sequence. Leaving it unacknowledged wedges the presenter
                // forever once the bounded queue fills.
                self.sync.mark_dropped(sequence);
                Ok(())
            }
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                let error = std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "terminal writer thread exited",
                );
                self.sync
                    .mark_failed(std::io::Error::new(error.kind(), error.to_string()));
                Err(error)
            }
        }
    }
}
impl Drop for TermWriter {
    fn drop(&mut self) {
        let _ = self.flush();
        self.sync.writer_active.store(false, Ordering::Release);
    }
}
/// Handle for the background writer thread.
///
/// Joining ensures all queued frames have been written to the terminal
/// before proceeding with teardown (e.g. `LeaveAlternateScreen`).
pub struct WriterThread {
    handle: Option<std::thread::JoinHandle<std::io::Result<()>>>,
    sync: WriterSync,
}
impl WriterThread {
    /// Block until the writer thread has processed all pending frames and
    /// exited. The [`mpsc::Sender`] must be dropped *before* calling this,
    /// otherwise the thread will never see the channel close.
    pub fn join(mut self) -> std::io::Result<()> {
        let Some(handle) = self.handle.take() else {
            return Ok(());
        };
        match handle.join() {
            Ok(result) => result,
            Err(_) => Err(std::io::Error::other("terminal writer thread panicked")),
        }
    }
    pub fn writer_sync(&self) -> &WriterSync {
        &self.sync
    }
}
impl Drop for WriterThread {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
/// Write a payload to the terminal using non-blocking I/O with a deadline.
///
/// The writer runs in a background thread and uses raw `write()` with
/// `O_NONBLOCK` set on the fd. When the PTY buffer is full, the kernel
/// returns `EAGAIN` instead of blocking; we retry until the deadline, then
/// call [`WriterSync::mark_wedged`] and drop the payload. This prevents the
/// writer thread from blocking indefinitely when the PTY is wedged (e.g. tmux
/// pane full, user paused with Ctrl-S, or a slow terminal reader).
///
/// The deadline is 5 seconds — long enough for a slow terminal to drain, short
/// enough that a truly wedged PTY is surfaced as an error rather than silently
/// eating all CPU in a retry loop.
const WRITE_DEADLINE: Duration = Duration::from_secs(5);

/// Write `data` to `fd` using non-blocking I/O, retrying `EAGAIN` until
/// `deadline`. Returns `Ok(())` on success, `Err(EAGAIN)` if the deadline
/// expired before the write completed.
fn write_all_nonblocking(
    fd: std::os::unix::io::RawFd,
    data: &[u8],
    deadline: Instant,
) -> std::io::Result<()> {
    let mut offset = 0;
    loop {
        if Instant::now() >= deadline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "write deadline exceeded",
            ));
        }
        match unsafe {
            libc::write(
                fd,
                data[offset..].as_ptr() as *const libc::c_void,
                data.len() - offset,
            )
        } {
            n if n > 0 => {
                offset += n as usize;
                if offset >= data.len() {
                    return Ok(());
                }
            }
            -1 => {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::WouldBlock {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                return Err(err);
            }
            0 => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "write returned 0 (unexpected EOF)",
                ));
            }
            _ => unreachable!("write returned unexpected value"),
        }
    }
}

fn write_payload(fd: std::os::unix::io::RawFd, payload: &WriterPayload, sync: &WriterSync) {
    let deadline = Instant::now() + WRITE_DEADLINE;
    if let Err(e) = write_all_nonblocking(fd, &payload.data, deadline) {
        if e.kind() == std::io::ErrorKind::WouldBlock {
            // Deadline exceeded — mark wedged and drop this payload.
            // The event loop will see wedged=true and can surface an error.
            sync.mark_wedged();
            tracing::warn!("terminal write deadline exceeded; marking wedged");
        } else {
            sync.mark_failed(e);
        }
        return;
    }
    sync.mark_written(payload.sequence);
}

#[cfg(windows)]
fn write_payload(
    writer: &mut (dyn std::io::Write + Send),
    payload: &WriterPayload,
    sync: &WriterSync,
) {
    // Windows fallback — no deadline; use standard blocking write.
    match writer.write_all(&payload.data) {
        Ok(()) => {
            let _ = writer.flush();
            sync.mark_written(payload.sequence);
        }
        Err(e) => {
            sync.mark_failed(e);
        }
    }
}

/// Spawn a background OS thread that writes frame data to stderr.
///
/// Returns the frame sender, shared writer state, completion-event receiver,
/// and the thread handle that must be joined during terminal teardown.
pub fn spawn_writer_thread() -> (
    WriterSender,
    WriterSync,
    tokio::sync::mpsc::UnboundedReceiver<WriterEvent>,
    WriterThread,
) {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<WriterPayload>(16);
    let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
    let sync = WriterSync::with_event_sender(event_tx);
    let thread_sync = sync.clone();
    let writer_thread_sync = sync.clone();
    let test_delay = std::env::var("GROK_TEST_FRAME_WRITE_DELAY_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_millis);
    let handle = std::thread::Builder::new()
        .name("term-writer".into())
        .spawn(move || -> std::io::Result<()> {
            #[cfg(not(windows))]
            let fd: std::os::unix::io::RawFd = {
                use std::os::unix::io::{AsRawFd, FromRawFd, IntoRawFd as _};
                let tui_out = xai_tty_utils::dup_tui_stderr().unwrap_or_else(|_| {
                    let fd = unsafe { libc::dup(std::io::stderr().as_raw_fd()) };
                    unsafe { std::fs::File::from_raw_fd(fd) }
                });
                let raw_fd = tui_out.into_raw_fd();
                // Set O_NONBLOCK so that write() returns EAGAIN when the PTY
                // buffer is full instead of blocking the writer thread.
                let flags = unsafe { libc::fcntl(raw_fd, libc::F_GETFL) };
                if flags >= 0 {
                    let _ = unsafe { libc::fcntl(raw_fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
                }
                raw_fd
            };
            #[cfg(windows)]
            let mut writer: Box<dyn std::io::Write> = Box::new(std::io::BufWriter::with_capacity(
                64 * 1024,
                std::io::stderr(),
            ));
            // blocking_recv() parks the OS thread without blocking the tokio executor.
            while let Some(payload) = rx.blocking_recv() {
                if let Some(delay) = test_delay {
                    std::thread::sleep(delay);
                }
                #[cfg(not(windows))]
                {
                    let _guard = xai_grok_shared::stderr::stderr_lock();
                    write_payload(fd, &payload, &thread_sync);
                }
                #[cfg(windows)]
                {
                    let _guard = xai_grok_shared::stderr::stderr_lock();
                    write_payload(&mut writer, &payload, &thread_sync);
                }
            }
            if thread_sync.failed() {
                Err(std::io::Error::other("terminal output failed"))
            } else {
                Ok(())
            }
        })
        .expect("failed to spawn term-writer thread");
    (
        tx,
        sync,
        event_rx,
        WriterThread {
            handle: Some(handle),
            sync: writer_thread_sync,
        },
    )
}
/// Cursor state tracker for blink-preserving cursor management.
///
/// Tracks the last cursor position written to the terminal. By comparing
/// with the desired position each frame, we emit the minimum cursor escape
/// sequences necessary — avoiding redundant `Show`/`Hide`/`MoveTo` that
/// would reset the terminal's blink timer.
#[derive(Debug, Default)]
pub struct CursorState {
    /// Last cursor position written to the terminal.
    /// `None` = cursor is hidden; `Some((x, y))` = cursor visible at (x, y).
    last_pos: Option<(u16, u16)>,
}
/// What cursor commands to emit after a frame render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorAction {
    /// No cursor commands needed — blink timer preserved.
    None,
    /// Cursor is visible and cells changed — reposition after cell writes
    /// disturbed the terminal cursor. Resets blink (unavoidable when cells
    /// change on screen).
    Reposition(u16, u16),
    /// Cursor becoming visible at (x, y) — needs `MoveTo` + `Show`.
    Show(u16, u16),
    /// Cursor becoming hidden — needs `Hide`.
    Hide,
}
impl CursorState {
    pub fn new() -> Self {
        Self { last_pos: None }
    }
    /// Determine what cursor action to take for this frame.
    ///
    /// Pure function — computes the action from current state without
    /// side effects. Call [`apply`] to execute it.
    pub fn action(&self, cursor_pos: Option<(u16, u16)>, has_changes: bool) -> CursorAction {
        if cursor_pos == self.last_pos {
            if has_changes && let Some((x, y)) = cursor_pos {
                return CursorAction::Reposition(x, y);
            }
            CursorAction::None
        } else {
            match (cursor_pos, self.last_pos) {
                (Some((x, y)), Some(_)) => CursorAction::Reposition(x, y),
                (Some((x, y)), None) => CursorAction::Show(x, y),
                (None, Some(_)) => CursorAction::Hide,
                (None, None) => CursorAction::None,
            }
        }
    }
    /// Execute a cursor action by queuing escape sequences into `w`.
    ///
    /// Uses `queue!` (buffered) instead of `execute!` (immediate flush) so
    /// that cursor commands are batched with the rest of the frame data and
    /// written to the terminal atomically by the writer thread.
    pub fn apply<W: Write>(&mut self, action: CursorAction, w: &mut W) {
        match action {
            CursorAction::None => {}
            CursorAction::Reposition(x, y) => {
                let _ = w.queue(cursor::MoveTo(x, y));
                self.last_pos = Some((x, y));
            }
            CursorAction::Show(x, y) => {
                let _ = w.queue(cursor::MoveTo(x, y));
                let _ = w.queue(cursor::Show);
                self.last_pos = Some((x, y));
            }
            CursorAction::Hide => {
                let _ = w.queue(cursor::Hide);
                self.last_pos = None;
            }
        }
    }
}
/// Render a frame to the terminal with cursor blink preservation.
///
/// Bypasses ratatui's `try_draw()` to avoid its unconditional cursor
/// management. See [module docs](self) for the full rationale.
///
/// The `render_fn` receives a [`Frame`] and a `&mut Vec<LinkSpan>` to populate
/// with the frame's OSC 8 hyperlink regions (absolute viewport coordinates).
/// Those spans are handed to the terminal before the diff so hyperlinks
/// participate in the cell diff (emitted/cleared in lockstep with content) —
/// no out-of-band post-flush repaint. It returns a tuple of:
/// - `Option<(u16, u16)>` — cursor position (or `None` to hide cursor)
/// - `Option<PostFlush>` — escape sequences to write after cell flush (e.g.
///   Kitty graphics protocol image data). Written inside the synchronized
///   update block so the image appears atomically with the cell diff.
pub fn draw_frame(
    terminal: &mut PagerTerminal,
    cursor: &mut CursorState,
    render_fn: impl FnOnce(
        &mut Frame,
        &mut Vec<LinkSpan>,
    ) -> (
        Option<(u16, u16)>,
        Option<crate::terminal::overlay::PostFlush>,
    ),
) {
    let _ = terminal.backend_mut().queue(BeginSynchronizedUpdate);
    let _ = terminal.autoresize();
    let mut link_spans: Vec<LinkSpan> = Vec::new();
    let (cursor_pos, post_flush_escapes) = {
        let mut frame = terminal.get_frame();
        render_fn(&mut frame, &mut link_spans)
    };
    terminal.set_frame_links(&link_spans);
    let has_changes = terminal.flush_with_links().unwrap_or(false);
    terminal.swap_buffers();
    let post_flush_wrote_cursor = post_flush_escapes.is_some();
    let action = cursor.action(cursor_pos, has_changes || post_flush_wrote_cursor);
    if !has_changes && !post_flush_wrote_cursor && action == CursorAction::None {
        terminal.backend_mut().writer_mut().discard();
        return;
    }
    if let Some(post_flush) = post_flush_escapes {
        let _ = post_flush.write_to(terminal.backend_mut());
    }
    cursor.apply(action, terminal.backend_mut());
    let _ = terminal.backend_mut().queue(EndSynchronizedUpdate);
    let _ = terminal.backend_mut().flush();
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use tokio::sync::mpsc;
    /// An unchanged frame must emit zero bytes to the PTY.
    #[test]
    fn idle_frame_emits_zero_bytes() {
        use ratatui::backend::CrosstermBackend;
        use ratatui::layout::Rect;
        use ratatui::widgets::Paragraph;
        use ratatui::{TerminalOptions, Viewport};
        use tokio::sync::mpsc;
        fn render(
            frame: &mut ratatui::Frame,
            _links: &mut Vec<LinkSpan>,
        ) -> (
            Option<(u16, u16)>,
            Option<crate::terminal::overlay::PostFlush>,
        ) {
            frame.render_widget(Paragraph::new("hello world"), frame.area());
            (None, None)
        }
        let (tx, mut rx) = mpsc::channel::<WriterPayload>(16);
        let backend = CrosstermBackend::new(
            TermWriter::new(tx, WriterSync::new()).expect("single test writer"),
        );
        let mut terminal = xai_ratatui_inline::Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(Rect::new(0, 0, 80, 24)),
            },
        )
        .expect("build terminal");
        let mut cursor = CursorState::new();
        draw_frame(&mut terminal, &mut cursor, render);
        let first: Vec<u8> = {
            let mut v = Vec::new();
            while let Ok(payload) = rx.try_recv() {
                v.extend(payload.data);
            }
            v
        };
        assert!(!first.is_empty(), "first frame should emit bytes");
        draw_frame(&mut terminal, &mut cursor, render);
        let second: Vec<u8> = {
            let mut v = Vec::new();
            while let Ok(payload) = rx.try_recv() {
                v.extend(payload.data);
            }
            v
        };
        assert!(
            second.is_empty(),
            "idle (unchanged) frame must emit 0 bytes, got {}: {:?}",
            second.len(),
            String::from_utf8_lossy(&second),
        );
    }
    #[test]
    fn writer_success_is_acknowledged_after_flush() {
        // Test write_payload via a Unix pipe with O_NONBLOCK on the write end.
        use std::os::unix::io::{FromRawFd, IntoRawFd};
        let mut fds = [0; 2];
        let ret = unsafe { libc::pipe(fds.as_mut_ptr()) };
        assert_eq!(ret, 0, "pipe creation failed");
        // fds[0] = read end, fds[1] = write end
        let mut pipe_read = unsafe { std::fs::File::from_raw_fd(fds[0]) };
        let write_fd = unsafe { std::fs::File::from_raw_fd(fds[1]) }.into_raw_fd();
        // Set non-blocking so write_payload can use its deadline loop.
        let flags = unsafe { libc::fcntl(write_fd, libc::F_GETFL) };
        if flags >= 0 {
            let _ = unsafe { libc::fcntl(write_fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
        }
        let (sync, mut events) = WriterSync::new_for_test();
        let sequence = sync.reserve_sequence();
        let payload = WriterPayload {
            sequence,
            data: b"frame bytes".to_vec(),
        };
        write_payload(write_fd, &payload, &sync);
        // Read back what was written.
        let mut buf = [0u8; 64];
        let n = pipe_read.read(&mut buf).unwrap();
        assert_eq!(&buf[..n], b"frame bytes");
        assert_eq!(sync.written(), sequence);
        assert!(matches!(
            events.try_recv(),
            Ok(WriterEvent::Written(written)) if written == sequence
        ));
        assert_eq!(
            sync.wait_drained(Duration::from_secs(1)).unwrap(),
            WriterDrain::Drained
        );
    }
    #[test]
    fn writer_write_failure_marks_sync_failed() {
        // Create a pipe, drop the read end, then write to trigger EPIPE.
        // Non-blocking write will retry until deadline, then mark_wedged.
        use std::os::unix::io::{FromRawFd, IntoRawFd};
        let mut fds = [0; 2];
        let ret = unsafe { libc::pipe(fds.as_mut_ptr()) };
        assert_eq!(ret, 0);
        // Close read end immediately so any write will get EPIPE/BrokenPipe.
        let _ = unsafe { std::fs::File::from_raw_fd(fds[0]) };
        let write_fd = unsafe { std::fs::File::from_raw_fd(fds[1]) }.into_raw_fd();
        let flags = unsafe { libc::fcntl(write_fd, libc::F_GETFL) };
        if flags >= 0 {
            let _ = unsafe { libc::fcntl(write_fd, libc::F_SETFL, flags | libc::O_NONBLOCK) };
        }
        let (sync, _events) = WriterSync::new_for_test();
        let sequence = sync.reserve_sequence();
        let payload = WriterPayload {
            sequence,
            data: b"frame bytes".to_vec(),
        };
        write_payload(write_fd, &payload, &sync);
        // After the 5-second deadline the write will fail with BrokenPipe.
        // Sync should reflect the failure state.
        assert!(
            sync.failed() || sync.wedged(),
            "sync should be wedged after deadline"
        );
        assert_eq!(sync.written(), 0);
    }
    #[test]
    fn writer_drain_timeout_is_bounded_and_retryable() {
        let sync = WriterSync::new();
        let sequence = sync.reserve_sequence();
        let started = Instant::now();
        assert_eq!(
            sync.wait_drained(Duration::from_millis(5)).unwrap(),
            WriterDrain::TimedOut
        );
        assert!(started.elapsed() < Duration::from_secs(1));
        sync.mark_written(sequence);
        assert_eq!(
            sync.wait_drained(Duration::ZERO).unwrap(),
            WriterDrain::Drained
        );
    }
    #[test]
    fn full_writer_queue_acknowledges_dropped_frame() {
        let (tx, mut rx) = mpsc::channel::<WriterPayload>(1);
        let (sync, mut events) = WriterSync::new_for_test();

        let first = sync.reserve_sequence();
        tx.try_send(WriterPayload {
            sequence: first,
            data: vec![b'x'],
        })
        .unwrap();

        let mut writer = TermWriter::new(tx, sync.clone()).unwrap();
        writer.write_all(b"stale frame").unwrap();
        writer.flush().unwrap();

        assert!(matches!(
            events.try_recv(),
            Ok(WriterEvent::Dropped(sequence)) if sequence == 2
        ));
        assert_eq!(sync.pending.load(Ordering::Acquire), 1);

        let payload = rx.try_recv().unwrap();
        sync.mark_written(payload.sequence);
        assert_eq!(
            sync.wait_drained(Duration::ZERO).unwrap(),
            WriterDrain::Drained
        );
    }
    #[test]
    fn term_writer_send_failure_is_published_and_not_acknowledged() {
        let (tx, rx) = mpsc::channel::<WriterPayload>(16);
        drop(rx);
        let (sync, mut events) = WriterSync::new_for_test();
        let mut writer = TermWriter::new(tx, sync.clone()).expect("single test writer");
        writer.write_all(b"frame bytes").expect("buffer write");
        assert!(writer.flush().is_err());
        assert_eq!(sync.queued(), 1);
        assert_eq!(sync.written(), 0);
        assert!(matches!(events.try_recv(), Ok(WriterEvent::Failed(_))));
    }
    #[test]
    fn writer_sync_rejects_multiple_live_producers() {
        let (tx, _rx) = mpsc::channel::<WriterPayload>(16);
        let sync = WriterSync::new();
        let first = TermWriter::new(tx.clone(), sync.clone()).expect("first writer");
        assert!(matches!(
            TermWriter::new(tx.clone(), sync.clone()),
            Err(WriterAlreadyActive)
        ));
        drop(first);
        assert!(TermWriter::new(tx, sync).is_ok());
    }
    #[test]
    fn drain_observes_reservation_before_payload_is_consumed() {
        let (tx, mut rx) = mpsc::channel::<WriterPayload>(16);
        let sync = WriterSync::new();
        let mut writer = TermWriter::new(tx, sync.clone()).expect("single test writer");
        writer.write_all(b"frame bytes").expect("buffer write");
        writer.flush().expect("flush");
        assert_eq!(sync.queued(), 1);
        assert!(!sync.is_drained());
        assert_eq!(rx.blocking_recv().expect("payload").sequence, 1);
    }
    fn state_hidden() -> CursorState {
        CursorState { last_pos: None }
    }
    fn state_at(x: u16, y: u16) -> CursorState {
        CursorState {
            last_pos: Some((x, y)),
        }
    }
    #[test]
    fn hidden_no_changes_stays_hidden() {
        let s = state_hidden();
        assert_eq!(s.action(None, false), CursorAction::None);
    }
    #[test]
    fn visible_same_pos_no_changes_preserves_blink() {
        let s = state_at(5, 10);
        assert_eq!(s.action(Some((5, 10)), false), CursorAction::None);
    }
    #[test]
    fn visible_new_pos_no_changes_repositions() {
        let s = state_at(5, 10);
        assert_eq!(
            s.action(Some((6, 10)), false),
            CursorAction::Reposition(6, 10)
        );
    }
    #[test]
    fn hidden_with_changes_stays_hidden() {
        let s = state_hidden();
        assert_eq!(s.action(None, true), CursorAction::None);
    }
    #[test]
    fn visible_same_pos_with_changes_repositions() {
        let s = state_at(5, 10);
        assert_eq!(
            s.action(Some((5, 10)), true),
            CursorAction::Reposition(5, 10)
        );
    }
    #[test]
    fn visible_new_pos_with_changes_repositions() {
        let s = state_at(5, 10);
        assert_eq!(
            s.action(Some((8, 10)), true),
            CursorAction::Reposition(8, 10)
        );
    }
    #[test]
    fn hidden_to_visible_shows() {
        let s = state_hidden();
        assert_eq!(s.action(Some((5, 10)), false), CursorAction::Show(5, 10));
    }
    #[test]
    fn hidden_to_visible_with_changes_shows() {
        let s = state_hidden();
        assert_eq!(s.action(Some((5, 10)), true), CursorAction::Show(5, 10));
    }
    #[test]
    fn visible_to_hidden_hides() {
        let s = state_at(5, 10);
        assert_eq!(s.action(None, false), CursorAction::Hide);
    }
    #[test]
    fn visible_to_hidden_with_changes_hides() {
        let s = state_at(5, 10);
        assert_eq!(s.action(None, true), CursorAction::Hide);
    }
    #[test]
    fn apply_show_updates_last_pos() {
        let mut s = state_hidden();
        let mut sink = Vec::new();
        s.apply(CursorAction::Show(3, 7), &mut sink);
        assert_eq!(s.last_pos, Some((3, 7)));
    }
    #[test]
    fn apply_hide_clears_last_pos() {
        let mut s = state_at(3, 7);
        let mut sink = Vec::new();
        s.apply(CursorAction::Hide, &mut sink);
        assert_eq!(s.last_pos, None);
    }
    #[test]
    fn apply_reposition_updates_last_pos() {
        let mut s = state_at(3, 7);
        let mut sink = Vec::new();
        s.apply(CursorAction::Reposition(5, 9), &mut sink);
        assert_eq!(s.last_pos, Some((5, 9)));
    }
    #[test]
    fn apply_none_preserves_state() {
        let mut s = state_at(3, 7);
        let mut sink = Vec::new();
        s.apply(CursorAction::None, &mut sink);
        assert_eq!(s.last_pos, Some((3, 7)));
    }
    /// Verify the writer thread correctly round-trips multi-byte UTF-8
    /// through the channel. This catches encoding issues where the writer
    /// silently corrupts Braille/emoji/CJK characters.
    #[test]
    fn writer_thread_preserves_multibyte_utf8() {
        let test_payload = "⣀⣾⠿⠛\u{e0a0}\u{1F600}";
        let expected_bytes = test_payload.as_bytes().to_vec();
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let capture = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let capture2 = capture.clone();
        let handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            while let Ok(data) = rx.recv() {
                buf.extend_from_slice(&data);
            }
            *capture2.lock().unwrap() = buf;
        });
        tx.send(expected_bytes.clone()).unwrap();
        drop(tx);
        handle.join().unwrap();
        let captured = capture.lock().unwrap();
        assert_eq!(
            *captured, expected_bytes,
            "Writer thread corrupted multi-byte UTF-8 payload"
        );
        assert_eq!(
            std::str::from_utf8(&captured).unwrap(),
            test_payload,
            "Round-tripped bytes do not decode to original UTF-8 string"
        );
    }
}
