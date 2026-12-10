//! External reference evaluation through a bounded JSON process interface.

use crate::{Configuration, Reference};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CommandReference {
    pub name: String,
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    pub wall_ms: u64,
    pub max_output_bytes: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    energy: f64,
    forces: Vec<[f64; 3]>,
}

/// A reference child in its own process group. The child is never reaped before its
/// group is killed: until `wait` the zombie keeps its PID (and so the group id) reserved,
/// so `kill(-pid)` cannot reach an unrelated process that reused the number.
struct Process {
    child: Child,
    reaped: bool,
}

impl Process {
    /// Whether the child has exited, observed without reaping it.
    fn exited(&mut self) -> std::io::Result<bool> {
        #[cfg(unix)]
        {
            // SAFETY: `waitid` writes only into `info`; `WNOWAIT` leaves the child waitable.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            loop {
                let rc = unsafe {
                    libc::waitid(
                        libc::P_PID,
                        self.child.id() as libc::id_t,
                        &mut info,
                        libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
                    )
                };
                if rc == 0 {
                    break;
                }
                let error = std::io::Error::last_os_error();
                if error.kind() != std::io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
            // `waitid` succeeded, so `info` is initialised (zero if still running).
            #[cfg(any(target_os = "linux", target_os = "android"))]
            // SAFETY: as above; Linux exposes the field through an accessor.
            let pid = unsafe { info.si_pid() };
            #[cfg(not(any(target_os = "linux", target_os = "android")))]
            let pid = info.si_pid;
            Ok(pid != 0)
        }
        #[cfg(not(unix))]
        {
            let exited = self.child.try_wait()?.is_some();
            self.reaped |= exited;
            Ok(exited)
        }
    }

    /// Kill whatever is left of the process group, then reap the child.
    fn finish(&mut self) -> std::io::Result<std::process::ExitStatus> {
        if !self.reaped {
            #[cfg(unix)]
            // SAFETY: this child was started in its own process group and is not yet reaped.
            unsafe {
                libc::kill(-(self.child.id() as i32), libc::SIGKILL);
            }
        }
        let status = self.child.wait();
        self.reaped = true;
        status
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        if !self.reaped {
            let _ = self.child.kill();
            let _ = self.finish();
        }
    }
}

impl CommandReference {
    pub fn check(&self) -> Result<(), String> {
        if self.name.is_empty()
            || self.program.is_empty()
            || self.wall_ms == 0
            || self.max_output_bytes == 0
        {
            return Err(
                "a command reference needs a name, program, positive time limit and output limit"
                    .into(),
            );
        }
        Ok(())
    }

    fn run(&self, input: &[u8], deadline: Option<Instant>) -> Result<Answer, String> {
        self.check()?;
        let allowance = deadline.map_or(Duration::from_millis(self.wall_ms), |limit| {
            Duration::from_millis(self.wall_ms).min(limit.saturating_duration_since(Instant::now()))
        });
        if allowance.is_zero() {
            return Err("reference action deadline exhausted".into());
        }
        let mut command = Command::new(&self.program);
        command
            .args(&self.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let started = Instant::now();
        std::thread::scope(|scope| {
            // The guard is inside the scope so early errors terminate writers
            // before scoped I/O threads are joined.
            let mut process = Process {
                child: command
                    .spawn()
                    .map_err(|error| format!("start reference: {error}"))?,
                reaped: false,
            };
            let mut stdin = process.child.stdin.take().expect("piped stdin");
            let stdout = process.child.stdout.take().expect("piped stdout");
            let stderr = process.child.stderr.take().expect("piped stderr");
            let writer = scope.spawn(move || stdin.write_all(input));
            let (send, receive) = mpsc::channel();
            let limit = (self.max_output_bytes as u64).saturating_add(1);
            for (stream, mut reader) in [
                (0, Box::new(stdout) as Box<dyn Read + Send>),
                (1, Box::new(stderr) as Box<dyn Read + Send>),
            ] {
                let send = send.clone();
                scope.spawn(move || {
                    let mut bytes = Vec::new();
                    let result = reader
                        .by_ref()
                        .take(limit)
                        .read_to_end(&mut bytes)
                        .map(|_| bytes);
                    let _ = send.send((stream, result));
                });
            }
            drop(send);
            let mut output = [None, None];
            let mut exited = false;
            loop {
                while let Ok((stream, result)) = receive.try_recv() {
                    let bytes =
                        result.map_err(|error| format!("read reference output: {error}"))?;
                    if bytes.len() > self.max_output_bytes {
                        return Err("reference exceeded its output limit".into());
                    }
                    output[stream] = Some(bytes);
                }
                if !exited {
                    exited = process.exited().map_err(|error| error.to_string())?;
                }
                if exited && output.iter().all(Option::is_some) {
                    break;
                }
                if started.elapsed() >= allowance {
                    return Err("reference exceeded its wall-time limit".into());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let status = process.finish().map_err(|error| error.to_string())?;
            if !status.success() {
                return Err(format!(
                    "reference exited with {status}: {}",
                    String::from_utf8_lossy(output[1].as_ref().unwrap()).trim()
                ));
            }
            drop(process);
            writer
                .join()
                .map_err(|_| "reference input writer failed")?
                .map_err(|error| format!("write reference input: {error}"))?;
            serde_json::from_slice(output[0].as_ref().unwrap())
                .map_err(|error| format!("reference JSON: {error}"))
        })
    }
}

impl Reference for CommandReference {
    fn name(&self) -> &str {
        &self.name
    }
    fn evaluate(&self, configuration: &Configuration) -> Result<(f64, Vec<[f64; 3]>), String> {
        self.evaluate_until(configuration, None)
    }
    fn evaluate_until(
        &self,
        configuration: &Configuration,
        deadline: Option<Instant>,
    ) -> Result<(f64, Vec<[f64; 3]>), String> {
        let input = serde_json::to_vec(configuration).map_err(|error| error.to_string())?;
        let answer = self.run(&input, deadline)?;
        Ok((answer.energy, answer.forces))
    }
}
