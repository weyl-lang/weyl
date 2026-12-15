use anyhow::{Context, Result, ensure};
use std::{
    io::{Read, Write},
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use weyl_tir::gpu::{GpuArtifact, GpuTarget};

const FRONTEND: &str = r#"
import sys, linecache
import tilelang
source = sys.stdin.read()
name = '<weyl-tir>'
linecache.cache[name] = (len(source), None, source.splitlines(True), name)
exec(compile(source, name, 'exec'))
arch, kind = sys.argv[1:]
if kind == 'hip':
    from tilelang.rocm.target import with_rocm_target_attrs
    target = with_rocm_target_attrs(tilelang.tvm.target.Target(dict(kind=kind, mcpu=arch)))
else:
    target = tilelang.tvm.target.Target(dict(kind=kind, arch=arch))
with target:
    code = '\n'.join(tilelang.lower(f, target=target).kernel_source for f in kernels)
if kind == 'hip':
    from tilelang.contrib import hipcc
    from tilelang.env import TILELANG_TEMPLATE_PATH
    image = hipcc.compile_hip(code, target_format='hsaco', arch=arch,
        options=['-std=c++17', '-I' + TILELANG_TEMPLATE_PATH, '-fno-fast-math', '-ffp-contract=off'])
else:
    from tilelang.contrib import nvcc
    image = nvcc.compile_cuda(code, target_format='ptx', arch=arch,
        options=nvcc.default_compile_options(['--fmad=false', '--ftz=false']))
sys.stdout.flush()
sys.stdout.buffer.write(b'WEYL_IMAGE\0' + image)
"#;

pub fn compile_program(
    program: &weyl_tir::tensor::TensorProgram,
    profile: &weyl_tir::gpu::GpuProfile,
    schedule: weyl_tir::gpu::GpuSchedule,
    deadline: Instant,
) -> Result<(GpuArtifact, Vec<u8>)> {
    let request = weyl_tir::gpu::GpuRequest {
        target: profile.target,
        device: profile.device,
        schedules: vec![schedule; program.steps.len()],
        ..Default::default()
    };
    let plan = crate::schedule::resolve(program, &request, profile.clone(), vec![])?;
    let artifact = crate::lowering::lower(plan)?;
    let image = compile(&artifact, deadline)?;
    Ok((artifact, image))
}

pub fn compile(artifact: &GpuArtifact, deadline: Instant) -> Result<Vec<u8>> {
    let source = crate::codegen::generate(artifact)?;
    let python = std::env::var_os("WEYL_TILELANG_PYTHON").unwrap_or_else(|| "python3".into());
    let target = artifact.plan.profile.target;
    let kind = match target {
        GpuTarget::Cuda => "cuda",
        GpuTarget::Rocm => "hip",
    };
    let mut proc = Command::new(python)
        .args(["-c", FRONTEND, &artifact.plan.profile.architecture, kind])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("start TileLang frontend with WEYL_TILELANG_PYTHON")?;
    let mut stdin = proc.stdin.take().unwrap();
    let mut stdout = proc.stdout.take().unwrap();
    let mut stderr = proc.stderr.take().unwrap();
    let mut code = Vec::new();
    let mut diagnostics = Vec::new();
    std::thread::scope(|scope| -> Result<()> {
        let send = scope.spawn(move || stdin.write_all(source.as_bytes()));
        let read = scope.spawn(|| stdout.read_to_end(&mut code));
        let errors = scope.spawn(move || stderr.read_to_end(&mut diagnostics).map(|_| diagnostics));
        let status = loop {
            if let Some(status) = proc.try_wait()? {
                break status;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                let _ = proc.kill();
                proc.wait()?;
                anyhow::bail!("TileLang compilation exceeded GPU search wall budget");
            }
            std::thread::sleep(remaining.min(Duration::from_millis(10)));
        };
        let diagnostics = errors.join().unwrap()?;
        read.join().unwrap()?;
        ensure!(
            status.success(),
            "TileLang compilation failed: {}",
            String::from_utf8_lossy(&diagnostics)
        );
        send.join().unwrap()?;
        Ok(())
    })?;
    let marker = b"WEYL_IMAGE\0";
    let offset = code
        .windows(marker.len())
        .position(|b| b == marker)
        .context("TileLang returned no kernel image")?
        + marker.len();
    let image = &code[offset..];
    if target == GpuTarget::Rocm {
        ensure!(image.starts_with(b"\x7fELF"), "TileLang emitted no HSACO");
        return Ok(image.to_vec());
    }
    let text = std::str::from_utf8(image)?;
    let offset = text.find(".version ").context("TileLang emitted no PTX")?;
    let ptx = text[offset..].trim_end_matches(['\0', '\n', ' ']);
    ensure!(
        !ptx.lines()
            .any(|line| line.contains("fma.") && line.contains(".f64")),
        "Strict disallows contracted FP64 multiply-add"
    );
    for step in &artifact.launches {
        if artifact.plan.schedules[step.step].reduction == weyl_tir::gpu::Reduction::TensorCore {
            ensure!(
                ptx.contains("mma.sync.") || ptx.contains("wgmma.") || ptx.contains("tcgen05.mma."),
                "Tensor Core lowering emitted no matrix instruction"
            );
        }
        ensure!(
            ptx.contains(&format!(".entry {}(", step.entry)),
            "missing TileLang kernel {} in PTX: {:?}",
            step.entry,
            ptx.lines()
                .filter(|s| s.contains(".entry"))
                .collect::<Vec<_>>()
        );
    }
    Ok(format!("{ptx}\n").into_bytes())
}
