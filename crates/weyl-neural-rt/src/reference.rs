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

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: this child was started in its own process group.
        unsafe {
            libc::kill(-(self.0.id() as i32), libc::SIGKILL);
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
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
            let mut process = Process(
                command
                    .spawn()
                    .map_err(|error| format!("start reference: {error}"))?,
            );
            let mut stdin = process.0.stdin.take().expect("piped stdin");
            let stdout = process.0.stdout.take().expect("piped stdout");
            let stderr = process.0.stderr.take().expect("piped stderr");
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
            let mut status = None;
            loop {
                while let Ok((stream, result)) = receive.try_recv() {
                    let bytes =
                        result.map_err(|error| format!("read reference output: {error}"))?;
                    if bytes.len() > self.max_output_bytes {
                        return Err("reference exceeded its output limit".into());
                    }
                    output[stream] = Some(bytes);
                }
                if status.is_none() {
                    status = process.0.try_wait().map_err(|error| error.to_string())?;
                }
                if status.is_some() && output.iter().all(Option::is_some) {
                    break;
                }
                if started.elapsed() >= allowance {
                    return Err("reference exceeded its wall-time limit".into());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let status = status.expect("finished reference");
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
