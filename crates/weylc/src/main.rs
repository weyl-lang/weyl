//! Thin CLI entrypoint for the Weyl compiler (`weylc`).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use weyl_hir::dump_sir;
use weylc::CompileSession;

#[derive(Debug, Parser)]
#[command(
    name = "weylc",
    version,
    about = "Weyl theoretical condensed-matter compiler"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Copy, Clone, ValueEnum)]
enum EmitIr {
    Cst,
    Hir,
    Sir,
    Tir,
    /// The kernels as JSON, the input of `weyl-ffi` (C: `weyl.h`, Python: `weyl`).
    TirJson,
    /// The TIR kernels as one MLIR module (generic operation syntax).
    Mlir,
    /// The same module compiled to LLVM IR by the installed `mlir-opt`/`mlir-translate`.
    LlvmIr,
}

#[derive(Debug, clap::Args)]
struct TensorExport {
    #[arg(long,value_parser=["cuda","rocm"])]
    target: Option<String>,
    #[arg(long, value_parser=["mlir","tilelang"])]
    backend: Option<String>,
    #[cfg(any(feature = "mlir", feature = "tilelang"))]
    #[arg(long)]
    search: Option<PathBuf>,
    #[arg(long)]
    machine: Option<PathBuf>,
    file: PathBuf,
    #[arg(short, long)]
    output: PathBuf,
}

#[derive(Debug, Subcommand)]
enum Commands {
    #[cfg(any(feature = "mlir", feature = "tilelang"))]
    Evolve {
        #[arg(required=true,num_args=1..)]
        files: Vec<PathBuf>,
        #[arg(long,value_parser=["tilelang","mlir"])]
        backend: Option<String>,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        machine: Option<PathBuf>,
    },
    #[cfg(any(feature = "jit", feature = "mlir"))]
    Calibrate {
        #[arg(long,value_parser=["clif","mlir"])]
        backend: String,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Export staged one-site DMRG MPO application kernels from tensor dimensions.
    Mpo(TensorExport),
    #[command(about = "Contract a 2×2 open PEPS plaquette in row-major physical order")]
    Peps(TensorExport),
    /// Export an affine SDP objective and PSD blocks as numerical kernels, and
    /// optionally solve it (exit status 0 only for an optimal solution).
    Sdp {
        file: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Write the numerical solution here: the built-in interior-point method, or
        /// CSDP with `--csdp`.
        #[arg(long)]
        solve: Option<PathBuf>,
        /// The CSDP program (for example `csdp`) to solve with instead.
        #[arg(long, requires = "solve")]
        csdp: Option<PathBuf>,
        /// The relative gap and infeasibilities the built-in solver must reach.
        #[arg(long, default_value_t = 1e-8)]
        tolerance: f64,
    },
    /// Trotterize `exp(-i H t)` of a full-basis matvec kernel into an OpenQASM 3
    /// circuit and estimate an observable on the statevector backend; the result's
    /// error tag lists the Trotter bound, shots and noise.
    Quantum {
        /// Kernel JSON, as `dump-ir --emit tir-json` writes it.
        file: PathBuf,
        /// The Hamiltonian kernel's index.
        #[arg(long, default_value_t = 0)]
        hamiltonian: usize,
        /// The observable kernel's index (default: the Hamiltonian).
        #[arg(long)]
        observable: Option<usize>,
        /// The starting basis state; bit `i` is qubit `i`.
        #[arg(long, default_value_t = 0)]
        initial: u64,
        #[arg(long)]
        time: f64,
        #[arg(long, default_value_t = 1)]
        steps: u32,
        /// Product-formula order: 1 or 2.
        #[arg(long, default_value_t = 2)]
        order: u32,
        /// Shots per observable term; 0 reads the statevector.
        #[arg(long, default_value_t = 0)]
        shots: u64,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Depolarizing probability after one-qubit gates.
        #[arg(long, default_value_t = 0.0)]
        single: f64,
        /// Depolarizing probability after CX gates.
        #[arg(long, default_value_t = 0.0)]
        two: f64,
        /// Noise trajectories; noise is applied only when this is positive.
        #[arg(long, default_value_t = 0)]
        trajectories: u32,
        /// Write the job (Hamiltonian, circuit, settings) here.
        #[arg(long)]
        job: Option<PathBuf>,
        /// Write the OpenQASM 3 program here.
        #[arg(long)]
        qasm: Option<PathBuf>,
        /// Write the result here instead of standard output.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Evaluate molecular configurations through a neural committee and its confidence policy.
    Neural {
        /// Runtime JSON: committee, gate, and optional reference command.
        runtime: PathBuf,
        /// JSON array of species/positions configurations.
        configurations: PathBuf,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Reduce exact IBP relations to master integrals and export a numerical map. The
    /// input is the relations or an integral family, whose Laporta system is generated.
    Ibp {
        file: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Write the reduction's numerical kernel array for `compile --tir-json`.
        #[arg(long)]
        kernels: Option<PathBuf>,
        /// Explicit pivot plan; omitted fields use deterministic defaults.
        #[arg(long)]
        plan: Option<PathBuf>,
        /// Search pivot plans under a total arithmetic-operation budget.
        #[arg(long, conflicts_with = "plan")]
        search: Option<PathBuf>,
    },
    #[cfg(feature = "mlir")]
    #[command(name = "__native-search", hide = true)]
    NativeSearchWorker { job: PathBuf },
    /// Compile numerical kernels to a native artifact, C header, and JSON metadata.
    #[cfg(any(feature = "mlir", feature = "tilelang"))]
    Compile {
        #[arg(long,value_parser=["mlir","tilelang"])]
        backend: Option<String>,
        #[arg(long,value_parser=["cuda","rocm"])]
        target: Option<String>,
        #[arg(long, requires = "search")]
        machine: Option<PathBuf>,
        #[arg(required_unless_present = "plan")]
        file: Option<PathBuf>,
        /// Read an exported array of TIR kernels instead of Weyl source.
        #[arg(long, conflicts_with = "order")]
        tir_json: bool,
        #[arg(short, long)]
        output: PathBuf,
        /// Produce a relocatable object instead of a shared library.
        #[arg(long)]
        object: bool,
        /// Directory containing mlir-opt, mlir-translate, and clang.
        #[arg(long)]
        toolchain: Option<PathBuf>,
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..), help = "Limit each expansion to this order")]
        order: Option<u32>,
        /// Optimization level, preserving floating-point operation ordering.
        #[arg(short = 'O', default_value = "2", value_parser = clap::value_parser!(u8).range(0..=3))]
        optimization: u8,
        /// Export only these zero-based kernel indices, in the requested order.
        #[arg(long, value_delimiter = ',')]
        kernel: Vec<usize>,
        /// Search compiler plans against workloads supplied in this JSON file.
        #[arg(long, conflicts_with_all = ["object", "plan"])]
        search: Option<PathBuf>,
        /// Apply a previously selected compiler plan without running a search.
        #[arg(long)]
        plan: Option<PathBuf>,
    },
    /// Parse, elaborate to HIR, and run full physical type checking.
    Check {
        file: PathBuf,
        #[arg(long)]
        json: bool,
        /// Re-check on every change to FILE through the cross-edit incremental query
        /// database (comment/format edits reuse the elaboration's span-free results).
        #[arg(long)]
        watch: bool,
    },
    /// Lossless canonical Unicode formatter.
    Fmt {
        #[arg(long)]
        check: bool,
        file: PathBuf,
    },
    /// Print the intermediate representation at the chosen pipeline stage.
    DumpIr {
        #[arg(long, value_enum)]
        emit: EmitIr,
        /// Stop every expansion at this order (for the stages that run the pipeline).
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
        order: Option<u32>,
        file: PathBuf,
    },
    /// Display inferred physical types and error tags for each declared symbol.
    Explain {
        file: PathBuf,
        /// Also print the microscopic terms each high-level construction expands to.
        #[arg(long)]
        expand: bool,
    },
    /// Execute the full compilation, scheduling, and oracle verification pipeline.
    Run {
        #[arg(long)]
        rule_priority: Option<PathBuf>,
        file: PathBuf,
        #[arg(
            long,
            conflicts_with = "json",
            help = "Omit effective Hamiltonians from the text report"
        )]
        hide_effective: bool,
        #[arg(
            long,
            conflicts_with = "json",
            help = "Omit extracted coefficients from the text report"
        )]
        hide_observables: bool,
        #[arg(long)]
        json: bool,
        /// Stop every expansion at this order (default: the order the program asks for).
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
        order: Option<u32>,
        /// Wall-clock budget in minutes; series stop at their last complete order.
        #[arg(long)]
        wall_minutes: Option<u64>,
    },
    /// Serve MCP for a Weyl program or an IBP relation JSON file on stdin/stdout.
    Mcp {
        file: PathBuf,
        additional: Vec<PathBuf>,
        /// Interpret FILE as configurations and use this fixed neural runtime policy.
        #[arg(long)]
        neural_runtime: Option<PathBuf>,
        /// Apply the `require uncertainty of … < … [otherwise …]` gates of this `.weyl`
        /// file to the neural runtime (requires `--neural-runtime`).
        #[arg(long, requires = "neural_runtime")]
        neural_gates: Option<PathBuf>,
        /// Append every accepted action to this replay log.
        #[arg(long)]
        log: Option<PathBuf>,
        /// Session limits (defaults: 1 CPU hour, 15 minutes, 16 GB, 64 actions).
        #[arg(long)]
        cpu_hours: Option<f64>,
        #[arg(long)]
        wall_minutes: Option<u64>,
        #[arg(long)]
        max_mem_gb: Option<u32>,
        #[arg(long)]
        max_actions: Option<u32>,
    },
    /// Re-execute a replay log without an LLM and check every result against the log.
    Replay {
        log: PathBuf,
        #[arg(long)]
        evidence: Option<PathBuf>,
    },
    /// Write the stabilizer-reduced model of a program on a finite cylinder as data for an
    /// off-the-shelf exact-diagonalization solver, with a numpy/scipy script that solves
    /// it and compares with the oracle's own energies.
    ExportEd {
        file: PathBuf,
        /// Ring length.
        #[arg(long)]
        size_l: u32,
        /// Cylinder height.
        #[arg(long)]
        height_w: u32,
        /// Parameter values, e.g. `J=1,x=1/10,κ₁=1/20,κ₂=-1/20`.
        #[arg(long, value_delimiter = ',')]
        at: Vec<String>,
        /// Directory for `ed_model.json` and `solve_ed.py`.
        #[arg(long)]
        out: PathBuf,
    },
    /// Check a theorem with the Lean backend: falsify on its instances, compare the
    /// translation with Lean on them, search for a proof in the sandbox, and let Lean's
    /// kernel decide. Without a name, list the theorems.
    Theorem {
        name: Option<String>,
        /// Who proposes tactics: the recorded proof scripts, or the built-in portfolio.
        #[arg(long, default_value = "recorded")]
        policy: String,
        /// Instances for the translation check (default: the theorem's `falsify` list).
        #[arg(long, value_delimiter = ',')]
        compare: Vec<String>,
        /// Tactic applications allowed per claim.
        #[arg(long, default_value_t = 64)]
        max_steps: u32,
        /// Write each claim's proof log to `<dir>/<theorem>.<claim>.jsonl`.
        #[arg(long)]
        log_dir: Option<PathBuf>,
    },
    /// Work on a theory of string diagrams (objects, generators, rules, statements,
    /// interpretations in fusion categories): evaluate the statements exactly in the
    /// interpretations, search for derivations, and with `--lean` have Lean's kernel
    /// check each derivation as a theorem about every (braided) monoidal category.
    Diagram {
        file: PathBuf,
        /// Check the derivations with Lean.
        #[arg(long)]
        lean: bool,
        /// Write the exported Lean files to this directory.
        #[arg(long)]
        emit_lean: Option<PathBuf>,
        /// Diagrams the search may examine per statement.
        #[arg(long, default_value_t = 200_000)]
        max_states: usize,
        /// Layers a diagram may have beyond the larger side of the statement.
        #[arg(long, default_value_t = 4)]
        slack: usize,
        /// Let rules create material out of plain wires (e.g. `A = (η ⊗ A) ; μ`).
        #[arg(long)]
        insertions: bool,
        #[arg(
            long,
            help = "Force e-graph search even when a direct binary proof is available"
        )]
        egraph: bool,
    },
    /// Give one task to several schedulers (heuristic, random, recorded LLM sessions) and
    /// compare time, oracle rejections, and — as a hard check — what they published.
    SchedEval {
        file: PathBuf,
        /// Target order of the single-variable expansion.
        #[arg(long)]
        order: u32,
        /// Target total order of the multi-parameter expansion.
        #[arg(long)]
        alt_order: u32,
        /// Ring length of the final exact-diagonalization comparison.
        #[arg(long)]
        size_l: u32,
        /// Seeds of random schedulers, one scheduler each.
        #[arg(long, value_delimiter = ',')]
        seeds: Vec<u64>,
        /// Replay logs of LLM sessions (`weylc mcp --log`) whose plans to re-run.
        #[arg(long)]
        log: Vec<PathBuf>,
        /// Plans a random scheduler may submit.
        #[arg(long, default_value_t = 24)]
        max_plans: u32,
        /// Wall-clock budget of each scheduler's session, in minutes.
        #[arg(long)]
        wall_minutes: Option<u64>,
        #[arg(long)]
        json: bool,
    },
}

fn expansion_plan(order: Option<u32>) -> weylc::PlanOverrides {
    let mut plan = weylc::PlanOverrides::new();
    if let Some(order) = order {
        plan.insert(
            "cluster.eval".into(),
            serde_json::json!({"order_limit":order}),
        );
        plan.insert("sw.expand".into(), serde_json::json!({"order":order}));
    }
    plan
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run_cli(cli) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run_cli(cli: Cli) -> anyhow::Result<ExitCode> {
    match cli.command {
        #[cfg(any(feature = "mlir", feature = "tilelang"))]
        Commands::Evolve {
            files,
            backend,
            output,
            machine,
        } => {
            let report = if backend.as_deref() == Some("tilelang") {
                #[cfg(not(feature = "tilelang"))]
                anyhow::bail!("enable the tilelang feature");
                #[cfg(feature = "tilelang")]
                {
                    anyhow::ensure!(
                        machine.is_none(),
                        "TileLang reports include the GPU profile"
                    );
                    let reports = files
                        .iter()
                        .map(|file| -> anyhow::Result<_> {
                            Ok(serde_json::from_reader(std::fs::File::open(file)?)?)
                        })
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    let policy = weylc::gpu::evolve(&reports);
                    anyhow::ensure!(!policy.is_empty(), "no GPU measurements");
                    let report = serde_json::json!({"policy":policy});
                    std::fs::write(output, serde_json::to_vec_pretty(&report)?)?;
                    report
                }
            } else {
                #[cfg(not(feature = "mlir"))]
                anyhow::bail!("select --backend tilelang or enable the mlir feature");
                #[cfg(feature = "mlir")]
                {
                    let [file] = files.as_slice() else {
                        anyhow::bail!("select one source for MLIR evolution")
                    };
                    weylc::evolve::explore(file, &output, machine.as_deref())?
                }
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(ExitCode::SUCCESS)
        }
        #[cfg(any(feature = "jit", feature = "mlir"))]
        Commands::Calibrate { backend, output } => {
            let dir = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(std::path::Path::new("."));
            let report = weylc::calibrate::calibrate(&backend, dir)?;
            std::fs::write(output, serde_json::to_vec_pretty(&report.profile)?)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(ExitCode::SUCCESS)
        }
        Commands::Mpo(args) => {
            let problem: weyl_tir::tensor::MpoApply =
                serde_json::from_slice(&std::fs::read(&args.file)?)?;
            export_tensor(args, problem.program().map_err(anyhow::Error::msg)?)
        }
        Commands::Peps(args) => {
            let problem: weyl_tir::tensor::PepsPlaquette =
                serde_json::from_slice(&std::fs::read(&args.file)?)?;
            export_tensor(args, problem.program().map_err(anyhow::Error::msg)?)
        }
        Commands::Sdp {
            file,
            output,
            solve,
            csdp,
            tolerance,
        } => {
            let problem: weyl_tir::sdp::SdpProblem = serde_json::from_slice(&std::fs::read(file)?)?;
            let kernel = problem.kernel().map_err(anyhow::Error::msg)?;
            std::fs::write(output, serde_json::to_string_pretty(&vec![&kernel])?)?;
            let Some(path) = solve else {
                return Ok(ExitCode::SUCCESS);
            };
            let solution = match csdp {
                Some(program) => {
                    weyl_ffi::sdp::solve_csdp(&kernel, &program, &std::env::temp_dir())?
                }
                None => weyl_ffi::sdp::solve(
                    &kernel,
                    weyl_ffi::sdp::SdpOptions {
                        tolerance,
                        ..Default::default()
                    },
                )?,
            };
            std::fs::write(path, serde_json::to_string_pretty(&solution)?)?;
            Ok(if solution.status == weyl_ffi::sdp::SdpStatus::Optimal {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        Commands::Quantum {
            file,
            hamiltonian,
            observable,
            initial,
            time,
            steps,
            order,
            shots,
            seed,
            single,
            two,
            trajectories,
            job,
            qasm,
            output,
        } => {
            use weyl_ffi::quantum::{Evolution, Noise, QuantumJob};
            let kernels = weyl_ffi::Kernels::from_json(&std::fs::read_to_string(file)?)?;
            let noise = if trajectories > 0 {
                Noise::Depolarizing {
                    single,
                    two,
                    trajectories,
                }
            } else if single != 0.0 || two != 0.0 {
                anyhow::bail!("noise probabilities need `--trajectories`");
            } else {
                Noise::None
            };
            let task = QuantumJob::new(
                &kernels,
                hamiltonian,
                observable.unwrap_or(hamiltonian),
                initial,
                Evolution { time, steps, order },
                shots,
                noise,
                seed,
            )?;
            if let Some(path) = job {
                std::fs::write(path, serde_json::to_string_pretty(&task)?)?;
            }
            if let Some(path) = qasm {
                std::fs::write(path, &task.openqasm)?;
            }
            let result = task.run_statevector()?;
            let json = serde_json::to_string_pretty(&result)?;
            if let Some(path) = output {
                std::fs::write(path, json)?;
            } else {
                println!("{json}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Commands::Neural {
            runtime,
            configurations,
            output,
        } => {
            let runtime = weyl_neural_rt::Runtime::from_json(&std::fs::read_to_string(runtime)?)?;
            let configurations: Vec<weyl_neural_rt::Configuration> =
                serde_json::from_slice(&std::fs::read(configurations)?)?;
            let result = runtime.evaluate_batch(&configurations);
            let json = serde_json::to_string_pretty(&result)?;
            if let Some(path) = output {
                std::fs::write(path, json)?;
            } else {
                println!("{json}");
            }
            Ok(if result.tally.rejected == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        Commands::Ibp {
            file,
            output,
            kernels,
            plan,
            search,
        } => {
            let system =
                weylc::ibp::system_from_json(serde_json::from_slice(&std::fs::read(file)?)?)?;
            let (document, reduction, selected) = if let Some(path) = search {
                let request = serde_json::from_slice(&std::fs::read(path)?)?;
                let result = weylc::ibp::search(&system, &request)?;
                (
                    serde_json::to_value(&result)?,
                    result.reduction,
                    result.selected,
                )
            } else {
                let plan: weylc::ibp::IbpPlan = match plan {
                    Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
                    None => Default::default(),
                };
                let reduction = plan.reduce(&system)?;
                (serde_json::to_value(&reduction)?, reduction, plan)
            };
            if let Some(path) = kernels {
                std::fs::write(path, serde_json::to_vec_pretty(&[&reduction.kernel])?)?;
            }
            let mut plan_path = output.as_os_str().to_os_string();
            plan_path.push(".plan.json");
            std::fs::write(
                PathBuf::from(plan_path),
                serde_json::to_vec_pretty(&selected)?,
            )?;
            std::fs::write(&output, serde_json::to_vec_pretty(&document)?)?;
            println!(
                "reduced {} integrals to {} masters: {}",
                system.integrals.len(),
                reduction.masters.len(),
                reduction.masters.join(", ")
            );
            Ok(ExitCode::SUCCESS)
        }
        #[cfg(feature = "mlir")]
        Commands::NativeSearchWorker { job } => {
            weylc::aot::run_worker(&job)?;
            Ok(ExitCode::SUCCESS)
        }
        #[cfg(any(feature = "mlir", feature = "tilelang"))]
        Commands::Compile {
            backend,
            target,
            file,
            tir_json,
            output,
            object,
            toolchain,
            order,
            optimization,
            kernel,
            search,
            plan: native_plan,
            machine,
        } => {
            if backend.as_deref() == Some("tilelang") || target.is_some() || file.is_none() {
                #[cfg(not(feature = "tilelang"))]
                anyhow::bail!("GPU compilation requires the tilelang feature");
                #[cfg(feature = "tilelang")]
                {
                    anyhow::ensure!(
                        backend.as_deref() != Some("mlir")
                            && !object
                            && toolchain.is_none()
                            && order.is_none()
                            && machine.is_none()
                            && optimization == 2,
                        "GPU compilation requires TileLang with GPU scheduling options"
                    );
                    let saved = native_plan
                        .map(|p| -> anyhow::Result<_> {
                            Ok(serde_json::from_slice(&std::fs::read(p)?)?)
                        })
                        .transpose()?;
                    let config = search
                        .map(|p| -> anyhow::Result<_> {
                            Ok(serde_json::from_slice(&std::fs::read(p)?)?)
                        })
                        .transpose()?;
                    let mut program = None;
                    if let Some(path) = file {
                        anyhow::ensure!(tir_json, "use --tir-json with TileLang");
                        let list: Vec<weyl_tir::TirKernel> =
                            serde_json::from_slice(&std::fs::read(path)?)?;
                        let index = match kernel.as_slice() {
                            [] if list.len() == 1 => 0,
                            [i] => *i,
                            _ => anyhow::bail!("select a single tensor with --kernel"),
                        };
                        let Some(weyl_tir::TirKernel::Tensor(t)) = list.into_iter().nth(index)
                        else {
                            anyhow::bail!("expected a tensor at kernel {index}")
                        };
                        program = Some(t);
                    }
                    let target = target.as_deref().map(gpu_target);
                    let result =
                        weylc::gpu::compile(target, program.as_ref(), &output, config, saved)?;
                    println!("{}", serde_json::to_string_pretty(&result)?);
                    return Ok(ExitCode::SUCCESS);
                }
            }
            #[cfg(not(feature = "mlir"))]
            anyhow::bail!("select --backend tilelang or enable the mlir feature");
            #[cfg(feature = "mlir")]
            {
                let file = file.expect("source file required");
                use weyl_mlir::artifact::{ArtifactKind, CompileOptions, Optimization};
                let tir_kernels: Vec<weyl_tir::TirKernel> = if tir_json {
                    serde_json::from_slice(&std::fs::read(&file)?)?
                } else {
                    let session = CompileSession::from_file(&file)?;
                    let plan = expansion_plan(order);
                    let report = match session
                        .run_pipeline_with(&plan, weyl_mcp::SessionBudget::default())
                    {
                        Ok(report) => report,
                        Err(diags) => {
                            eprint!("{}", session.render_diagnostics(&diags));
                            return Ok(ExitCode::FAILURE);
                        }
                    };
                    report.tir_kernels
                };
                let tools = match toolchain {
                    Some(dir) => weyl_mlir::aot::Toolchain::in_directory(&dir),
                    None => weyl_mlir::aot::Toolchain::discover()?,
                };
                let indices = if kernel.is_empty() {
                    (0..tir_kernels.len()).collect()
                } else {
                    kernel
                };
                let names: Vec<_> = indices.iter().map(|i| format!("weyl_kernel_{i}")).collect();
                let kernels: Vec<_> = indices
                    .iter()
                    .zip(&names)
                    .map(|(i, name)| {
                        tir_kernels
                            .get(*i)
                            .map(|k| (name.as_str(), k))
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "kernel index {i} is out of range ({} kernels)",
                                    tir_kernels.len()
                                )
                            })
                    })
                    .collect::<anyhow::Result<_>>()?;
                let optimization = match optimization {
                    0 => Optimization::O0,
                    1 => Optimization::O1,
                    2 => Optimization::O2,
                    _ => Optimization::O3,
                };
                if let Some(search) = search {
                    let report = search_native(&tools, &kernels, &output, search, machine)?;
                    println!("{}", serde_json::to_string_pretty(&report)?);
                    return Ok(ExitCode::SUCCESS);
                }
                let options = match native_plan {
                    Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
                    None => CompileOptions {
                        optimization,
                        ..CompileOptions::default()
                    },
                };
                let artifact = weyl_mlir::artifact::compile(
                    &tools,
                    &kernels,
                    &output,
                    if object {
                        ArtifactKind::Object
                    } else {
                        ArtifactKind::Shared
                    },
                    options,
                )?;
                println!(
                    "compiled {} kernels to {}\nheader: {}\nmetadata: {}",
                    kernels.len(),
                    artifact.binary.display(),
                    artifact.header.display(),
                    artifact.manifest.display()
                );
                Ok(ExitCode::SUCCESS)
            }
        }
        Commands::Check {
            file,
            json,
            watch: true,
        } => watch_check(&file, json),
        Commands::Check {
            file,
            json,
            watch: false,
        } => {
            let session = CompileSession::from_file(&file)?;
            let out = session.check();
            Ok(report_check(&session, &file, &out, json))
        }
        Commands::Fmt { check, file } => {
            let session = CompileSession::from_file(&file)?;
            let formatted = session.format();
            if check {
                if formatted == session.source_text() {
                    println!("ok: `{}` is canonically formatted", file.display());
                    Ok(ExitCode::SUCCESS)
                } else {
                    eprintln!("diff: `{}` is not canonically formatted", file.display());
                    Ok(ExitCode::FAILURE)
                }
            } else {
                print!("{formatted}");
                Ok(ExitCode::SUCCESS)
            }
        }
        Commands::DumpIr { emit, order, file } => {
            let session = CompileSession::from_file(&file)?;
            let plan = expansion_plan(order);
            let run = || session.run_pipeline_with(&plan, weyl_mcp::SessionBudget::default());
            match emit {
                EmitIr::Cst => {
                    let parsed = session.parse();
                    print!("{}", parsed.syntax().dump_tree());
                    Ok(ExitCode::SUCCESS)
                }
                EmitIr::Hir => {
                    let out = session.check();
                    if out.has_errors() {
                        eprint!("{}", session.render_diagnostics(&out.diagnostics));
                        return Ok(ExitCode::FAILURE);
                    }
                    print!("{}", out.hir.dump());
                    Ok(ExitCode::SUCCESS)
                }
                EmitIr::Sir => match session.lower_sir() {
                    Ok((sir, graph)) => {
                        print!("{}", dump_sir(&sir, &graph));
                        Ok(ExitCode::SUCCESS)
                    }
                    Err(diags) => {
                        eprint!("{}", session.render_diagnostics(&diags));
                        Ok(ExitCode::FAILURE)
                    }
                },
                #[cfg(not(feature = "mlir"))]
                EmitIr::Mlir | EmitIr::LlvmIr => {
                    let _ = run;
                    eprintln!(
                        "error: this weylc was built without the `mlir` feature; rebuild with `--features mlir`"
                    );
                    Ok(ExitCode::FAILURE)
                }
                #[cfg(feature = "mlir")]
                EmitIr::Mlir | EmitIr::LlvmIr => match run() {
                    Ok(report) => {
                        let names: Vec<String> = (0..report.tir_kernels.len())
                            .map(|i| format!("kernel_{i}"))
                            .collect();
                        let kernels: Vec<(&str, &weyl_tir::TirKernel)> = names
                            .iter()
                            .map(String::as_str)
                            .zip(&report.tir_kernels)
                            .collect();
                        let module = match weyl_mlir::lower::lower_all(&kernels) {
                            Ok(module) => module,
                            Err(e) => {
                                eprintln!("error: {e}");
                                return Ok(ExitCode::FAILURE);
                            }
                        };
                        if matches!(emit, EmitIr::Mlir) {
                            print!("{}", module.print());
                            return Ok(ExitCode::SUCCESS);
                        }
                        match weyl_mlir::aot::Toolchain::discover()
                            .and_then(|tools| tools.llvm_ir(&module))
                        {
                            Ok(ir) => {
                                print!("{ir}");
                                Ok(ExitCode::SUCCESS)
                            }
                            Err(e) => {
                                eprintln!("error: {e}");
                                Ok(ExitCode::FAILURE)
                            }
                        }
                    }
                    Err(diags) => {
                        eprint!("{}", session.render_diagnostics(&diags));
                        Ok(ExitCode::FAILURE)
                    }
                },
                EmitIr::TirJson => match run() {
                    Ok(report) => {
                        println!("{}", serde_json::to_string(&report.tir_kernels)?);
                        Ok(ExitCode::SUCCESS)
                    }
                    Err(diags) => {
                        eprint!("{}", session.render_diagnostics(&diags));
                        Ok(ExitCode::FAILURE)
                    }
                },
                EmitIr::Tir => match run() {
                    Ok(report) => {
                        for k in &report.tir_kernels {
                            print!("{}", k.dump());
                        }
                        Ok(ExitCode::SUCCESS)
                    }
                    Err(diags) => {
                        eprint!("{}", session.render_diagnostics(&diags));
                        Ok(ExitCode::FAILURE)
                    }
                },
            }
        }
        Commands::Explain { file, expand } => {
            let session = CompileSession::from_file(&file)?;
            match session.explain_with(expand) {
                Ok(text) => {
                    print!("{text}");
                    Ok(ExitCode::SUCCESS)
                }
                Err(diags) => {
                    eprint!("{}", session.render_diagnostics(&diags));
                    Ok(ExitCode::FAILURE)
                }
            }
        }
        Commands::Run {
            rule_priority,
            file,
            hide_effective,
            hide_observables,
            json,
            order,
            wall_minutes,
        } => {
            let mut session = CompileSession::from_file(&file)?;
            if let Some(path) = rule_priority {
                session.rule_priority = serde_json::from_slice(&std::fs::read(path)?)?;
            }
            // Exact-layer statements (`solve`, `theorem`) run first; a program made of
            // them alone has no perturbative pipeline to run.
            let checked = session.check();
            let mut exact = None;
            let mut exact_ok = true;
            let diagnostics = |ds: &[weyl_syntax::Diagnostic]| {
                ds.iter()
                    .map(|d| d.to_json(&session.sources))
                    .collect::<Vec<_>>()
            };
            if !json && !checked.has_errors() && !checked.diagnostics.is_empty() {
                eprint!("{}", session.render_diagnostics(&checked.diagnostics));
            }
            if !checked.has_errors() && !checked.exact.is_empty() {
                let report = weylc::exact::execute(&checked.exact, true);
                exact_ok = report.ok();
                let output = weylc::exact::render(&checked.exact, &report);
                if json {
                    exact = Some(serde_json::json!({
                        "ok": exact_ok, "output": output, "diagnostics": diagnostics(&report.diagnostics)
                    }));
                } else {
                    print!("{output}");
                    if !report.diagnostics.is_empty() {
                        eprint!("{}", session.render_diagnostics(&report.diagnostics));
                    }
                }
                if checked.exact.pure {
                    if json {
                        println!(
                            "{}",
                            serde_json::json!({"ok": exact_ok, "status": if exact_ok { "completed" } else { "failed" }, "verification": if exact_ok { "pass" } else { "failed" }, "pending": [], "exact": exact, "pipeline": null, "diagnostics": diagnostics(&checked.diagnostics)})
                        );
                    }
                    return Ok(if exact_ok {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::FAILURE
                    });
                }
            }
            let plan = expansion_plan(order);
            let mut budget = weyl_mcp::SessionBudget::default();
            if let Some(m) = wall_minutes {
                budget.wall_minutes = m;
            }
            match session.run_pipeline_with(&plan, budget) {
                Ok(report) => {
                    let status = if exact_ok { report.status() } else { "failed" };
                    let ok = status == "completed";
                    if json {
                        let verification = match (exact_ok, exact.is_some(), report.verification())
                        {
                            (false, _, _) => "failed",
                            (true, true, "not_requested") => "pass",
                            (_, _, result) => result,
                        };
                        let pipeline = serde_json::to_value(&report)?;
                        println!(
                            "{}",
                            serde_json::json!({
                                "ok": ok, "status": status, "verification": verification,
                                "pending": report.pending().collect::<Vec<_>>(),
                                "exact": exact, "pipeline": pipeline,
                                "diagnostics": diagnostics(&checked.diagnostics)
                            })
                        );
                    } else {
                        println!("model: {}", report.sir.name);
                        println!(
                            "sir: {} term template(s), {} derive node(s)",
                            report.sir.terms.len(),
                            report.graph.nodes.len()
                        );
                        for s in &report.series {
                            if let Some(text) = s.kernel.format_series() {
                                if let Some(slice) = &s.slice {
                                    println!("{} @ {} = {text}", s.name, slice.point);
                                    let orders = slice
                                        .coefficient_errors
                                        .iter()
                                        .enumerate()
                                        .map(|(i, e)| format!("{i} → {}", e.trunc))
                                        .collect::<Vec<_>>()
                                        .join(", ");
                                    println!("  coefficient remainders by degree: {orders}");
                                } else {
                                    if !s.fixed.is_empty()
                                        && matches!(
                                            s.kernel,
                                            weyl_tir::TirKernel::SeriesTable { .. }
                                        )
                                    {
                                        let label = s
                                            .fixed
                                            .iter()
                                            .map(|(n, v)| format!("{n} = {v}"))
                                            .collect::<Vec<_>>()
                                            .join(", ");
                                        println!("{} @ {label} = {text}", s.name);
                                    } else {
                                        println!("{} = {text}", s.name);
                                    }
                                }
                            }
                        }
                        for f in &report.sir.fermi {
                            println!(
                                "cluster [{}]: {} fermion mode(s), {} boson mode(s), perturbation in ({})",
                                f.name,
                                f.modes.len(),
                                f.bose_modes.len(),
                                f.perturbations
                                    .iter()
                                    .map(|(v, _)| v.as_str())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            );
                        }
                        for eff in &report.effective {
                            if hide_effective {
                                continue;
                            }
                            println!("{} = H₀ + … through total order {}:", eff.name, eff.order);
                            print!("{}", weylc::sw_pass::format_effective(eff));
                        }
                        for e in &report.estimates {
                            match &e.agreed_rational {
                                Some(rational) => println!(
                                    "{} ≈ {rational} (all {} distinct approximant(s) agree on this rational value; \
                                     agreement is not an error bound; {})",
                                    e.name, e.family_size, e.err
                                ),
                                None => println!(
                                    "{} ≈ {:.6}, approximant spread {:.1e} over {} approximants (a diagnostic, not an error bound; {})",
                                    e.name, e.value, e.spread, e.family_size, e.err
                                ),
                            }
                        }
                        for c in &report.critical {
                            let family = match &c.outcome {
                                Ok(est) => format!(
                                    "{} approximant(s), {} rejected",
                                    est.family.len(),
                                    est.rejected.len()
                                ),
                                Err(why) => format!("no estimate: {why}"),
                            };
                            let check = c.stage_a_orders.map_or_else(String::new, |n| {
                                format!(
                                    "; equals the Stage A series exactly through {}^{}",
                                    c.var,
                                    n.saturating_sub(1)
                                )
                            });
                            println!(
                                "slice of {} at {}: {} coefficient(s) in {}, {family}; slice tag {}{check}",
                                c.source,
                                c.point_label(),
                                c.coeffs.len(),
                                c.var,
                                c.err
                            );
                        }
                        for (oracle, verdict) in &report.verdicts {
                            if oracle == "oracle.free_fermion"
                                && verdict.is_pass()
                                && report.series.iter().any(|s| s.slice.is_some())
                            {
                                println!(
                                    "The free-fermion comparison covers the zero-coupling reference only."
                                );
                            }
                            if oracle == "oracle.ed" && verdict.is_pass() {
                                println!(
                                    "ED agreement covers finite-size residuals on the sampled parameter rays."
                                );
                            }
                            if oracle == "oracle.sw_spectrum" && verdict.is_pass() {
                                println!(
                                    "SW checks cover modular trace identities and splitting moments on the sampled parameter rays and H₀ manifolds."
                                );
                            }
                            println!("verdict [{oracle}]: {verdict:?}");
                        }
                        for (name, value) in report.observables.iter().filter(|_| !hide_observables)
                        {
                            println!("{name} = {value} (exact coefficient)");
                        }
                        for error in &report.spectral_errors {
                            println!(
                                "ED [{}] at {} = {}: max spectral error {:.6e} ({} low-energy levels), Jacobi residual {:.3e}",
                                error.target,
                                error.parameter,
                                error.value,
                                error.max_error,
                                error.levels,
                                error.solver_residual
                            );
                            if let Some(order) = error.observed_order {
                                println!("  observed remainder order: {order:.3}");
                            }
                        }
                        for rec in report.pending() {
                            for hint in &rec.hints {
                                println!("pending [{}]: {hint}", rec.node);
                            }
                        }
                        if !ok {
                            println!("run status: {status}");
                        }
                    }
                    Ok(if ok {
                        ExitCode::SUCCESS
                    } else if exact_ok {
                        ExitCode::from(2)
                    } else {
                        ExitCode::FAILURE
                    })
                }
                Err(diags) => {
                    if json {
                        let mut all = diagnostics(&diags);
                        if !checked.has_errors() {
                            all.extend(diagnostics(&checked.diagnostics));
                        }
                        println!(
                            "{}",
                            serde_json::json!({"ok": false, "status": "failed", "verification": "failed", "pending": [], "exact": exact, "pipeline": null, "diagnostics": all})
                        );
                    } else {
                        eprint!("{}", session.render_diagnostics(&diags));
                    }
                    Ok(ExitCode::FAILURE)
                }
            }
        }
        Commands::Mcp {
            file,
            additional,
            neural_runtime,
            neural_gates,
            log,
            cpu_hours,
            wall_minutes,
            max_mem_gb,
            max_actions,
        } => {
            let source = std::fs::read_to_string(&file)?;
            let source = if let Some(runtime) = neural_runtime {
                let runtime =
                    weyl_neural_rt::RuntimeSpec::from_json(&std::fs::read_to_string(runtime)?)?;
                let configurations: Vec<weyl_neural_rt::Configuration> =
                    serde_json::from_str(&source)?;
                let gates = neural_gates.map(std::fs::read_to_string).transpose()?;
                let mut job = weylc::neural::NeuralJob {
                    runtime,
                    configurations,
                    gates: None,
                };
                if let Some(gates) = &gates {
                    let applied = job.apply_weyl_gates(gates)?;
                    eprintln!("applied {applied} uncertainty gate(s)");
                }
                serde_json::to_string(&serde_json::json!({ "neural": job }))?
            } else {
                source
            };
            let mut budget = weyl_mcp::SessionBudget::default();
            if let Some(v) = cpu_hours {
                budget.cpu_hours = v;
            }
            if let Some(v) = wall_minutes {
                budget.wall_minutes = v;
            }
            if let Some(v) = max_mem_gb {
                budget.max_mem_gb = v;
            }
            if let Some(v) = max_actions {
                budget.max_actions = v;
            }
            let name = file.to_string_lossy();
            let mut session = match weylc::mcp::McpSession::new(&name, &source, budget) {
                Ok(s) => s,
                Err(diags) => {
                    let compile = CompileSession::from_source(name.as_ref(), source.as_str());
                    eprint!("{}", compile.render_diagnostics(&diags));
                    return Ok(ExitCode::FAILURE);
                }
            };
            if !additional.is_empty() {
                let mut files = serde_json::Map::new();
                for path in additional {
                    files.insert(
                        path.to_string_lossy().into_owned(),
                        serde_json::Value::String(std::fs::read_to_string(path)?),
                    );
                }
                session
                    .call_tool(
                        "weyl.workspace",
                        &serde_json::json!({"operation":"load","files":files}),
                    )
                    .map_err(anyhow::Error::msg)?;
            }
            if let Some(path) = log {
                // Append-only: an existing log is never overwritten.
                let out = std::fs::OpenOptions::new()
                    .create_new(true)
                    .append(true)
                    .open(&path)
                    .map_err(|e| anyhow::anyhow!("replay log {}: {e}", path.display()))?;
                session.log_to(Box::new(out))?;
            }
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            rt.block_on(weylc::mcp::serve_stdio(session))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(ExitCode::SUCCESS)
        }
        Commands::Replay { log, evidence } => {
            let replayed = if let Some(output) = evidence {
                let (runs, doc) = weylc::mcp::replay_evidence(&std::fs::read(&log)?, None)
                    .map_err(anyhow::Error::msg)?;
                std::fs::write(output, serde_json::to_vec_pretty(&doc)?)?;
                runs
            } else {
                let file = std::io::BufReader::new(std::fs::File::open(&log)?);
                weylc::mcp::replay(file).map_err(anyhow::Error::msg)?
            };
            let mut ok = true;
            for r in &replayed {
                // One canonical result document per action: this output is what must be
                // byte-identical between the original session and every replay.
                println!("{}", r.result);
                if !r.matches {
                    ok = false;
                    eprintln!(
                        "error: action {} ({}) did not reproduce the logged result",
                        r.seq, r.run_id
                    );
                }
            }
            Ok(if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        Commands::ExportEd {
            file,
            size_l,
            height_w,
            at,
            out,
        } => {
            let session = CompileSession::from_file(&file)?;
            let checked = session.check();
            if checked.has_errors() {
                eprint!("{}", session.render_diagnostics(&checked.diagnostics));
                return Ok(ExitCode::FAILURE);
            }
            let mut point = std::collections::BTreeMap::new();
            for entry in &at {
                let (name, value) = entry
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("`{entry}` is not `name=value`"))?;
                let (num, den) = value.split_once('/').unwrap_or((value, "1"));
                let parsed = num
                    .trim()
                    .parse::<i64>()
                    .ok()
                    .zip(den.trim().parse::<i64>().ok())
                    .and_then(|(n, d)| weyl_num::Rational::new_i64(n, d).ok())
                    .ok_or_else(|| anyhow::anyhow!("`{value}` is not a rational number"))?;
                point.insert(smol_str::SmolStr::new(name.trim()), parsed);
            }
            // The microscopic model as the type checker lowered it, never a rewritten copy.
            let (sir, _) = weyl_hir::lower_to_sir(&checked.hir);
            let model = weyl_oracle::export::export_model(
                &sir,
                &checked.hir.lattice,
                size_l,
                height_w,
                &point,
                None,
                &["W_e^top", "W_e^bottom"]
                    .iter()
                    .filter_map(|n| weylc::pass::named_loop(n))
                    .collect::<Vec<_>>(),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            std::fs::create_dir_all(&out)?;
            let model_path = out.join("ed_model.json");
            std::fs::write(&model_path, serde_json::to_string_pretty(&model)? + "\n")?;
            let script_path = out.join("solve_ed.py");
            std::fs::write(&script_path, weyl_oracle::export::SOLVER_SCRIPT)?;
            let quspin_path = out.join("solve_ed_quspin.py");
            std::fs::write(&quspin_path, weyl_oracle::export::QUSPIN_SCRIPT)?;
            println!(
                "{} effective qubits ({} microscopic); wrote {}, {} and {}",
                model["n_eff"],
                model["qubits"],
                model_path.display(),
                script_path.display(),
                quspin_path.display()
            );
            println!(
                "solve with: python3 {} {}",
                script_path.display(),
                model_path.display()
            );
            println!(
                "or with QuSpin: python3 {} {}",
                quspin_path.display(),
                model_path.display()
            );
            Ok(ExitCode::SUCCESS)
        }
        Commands::Theorem {
            name,
            policy,
            compare,
            max_steps,
            log_dir,
        } => {
            use weyl_lean::prove::{
                Outcome, PortfolioPolicy, ProofBudget, RecordedPolicy, TacticPolicy,
            };
            use weyl_lean::{ClaimStatus, TheoremStatus, library, translate};
            let Some(name) = name else {
                for theorem in library::all() {
                    println!("{theorem}");
                }
                return Ok(ExitCode::SUCCESS);
            };
            let theorem =
                library::find(&name).ok_or_else(|| anyhow::anyhow!("no theorem named `{name}`"))?;
            print!("{theorem}");
            for claim in &theorem.claims {
                let translation =
                    translate::translate_claim(&theorem, claim).map_err(|e| anyhow::anyhow!(e))?;
                println!(
                    "\nclaim `{}` in Lean:\n{}",
                    claim.name,
                    translation.statement.signature()
                );
                for (weyl, lean) in &translation.table {
                    println!("    {weyl:<44} ↦ {lean}");
                }
            }
            let project = weyl_lean::lean::LeanProject::discover();
            let budget = ProofBudget {
                max_steps,
                ..ProofBudget::default()
            };
            let theorem_name = theorem.name.clone();
            let mut policy_for = |claim: &str| -> Box<dyn TacticPolicy> {
                match policy.as_str() {
                    "portfolio" => Box::new(PortfolioPolicy::default()),
                    _ => Box::new(RecordedPolicy::new(
                        library::recorded_tactics(&theorem_name, claim).unwrap_or_default(),
                    )),
                }
            };
            let compare_refs: Vec<&str> = compare.iter().map(String::as_str).collect();
            let compare_on = (!compare_refs.is_empty()).then_some(compare_refs.as_slice());
            let status =
                weyl_lean::check_theorem(&project, &theorem, budget, compare_on, &mut policy_for)
                    .map_err(|e| anyhow::anyhow!(e))?;
            println!();
            match &status {
                TheoremStatus::Refuted(counterexample) => println!("refuted: {counterexample}"),
                TheoremStatus::TranslationMismatch(c) => println!(
                    "translation mismatch on {} (claim `{}`): {}",
                    c.group,
                    c.claim,
                    c.disagreement.as_deref().unwrap_or("")
                ),
                TheoremStatus::Checked(claims) => {
                    println!(
                        "falsify: no counterexample; Lean agrees with the kernel on the instances"
                    );
                    for (claim, status) in claims {
                        match status {
                            ClaimStatus::Proved(report) => {
                                let Outcome::Proved { axioms, .. } = &report.outcome else {
                                    unreachable!()
                                };
                                println!(
                                    "  {claim}: proved by Lean's kernel ({} tactics, axioms: {})",
                                    report.tactics.len(),
                                    axioms.join(", ")
                                );
                            }
                            ClaimStatus::Unproved(report) => match &report.outcome {
                                Outcome::Open { goals } => {
                                    println!("  {claim}: NOT proved; remaining goals:\n{goals}")
                                }
                                Outcome::Rejected { reason } => {
                                    println!("  {claim}: NOT proved; rejected: {reason}")
                                }
                                Outcome::Proved { .. } => unreachable!(),
                            },
                            ClaimStatus::Assumed { cite } => println!(
                                "  {claim}: ASSUMED by citation \"{cite}\" (unproved hypothesis)"
                            ),
                        }
                        if let (
                            Some(dir),
                            ClaimStatus::Proved(report) | ClaimStatus::Unproved(report),
                        ) = (&log_dir, status)
                        {
                            std::fs::create_dir_all(dir)?;
                            std::fs::write(
                                dir.join(format!("{}.{claim}.jsonl", theorem.name)),
                                report.log.to_jsonl(),
                            )?;
                        }
                    }
                }
            }
            Ok(if status.is_proved() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        Commands::Diagram {
            file,
            lean,
            emit_lean,
            max_states,
            slack,
            insertions,
            egraph,
        } => {
            let text = std::fs::read_to_string(&file)?;
            let options = weylc::diagrams::DiagramOptions {
                limits: weyl_egraph::diagram::SearchLimits {
                    max_states,
                    slack,
                    insertions,
                },
                lean,
                emit: emit_lean,
                egraph,
            };
            let report = weylc::diagrams::run(&text, &options)
                .map_err(|e| anyhow::anyhow!("{}: {e}", file.display()))?;
            print!("{}", weylc::diagrams::render(&report));
            Ok(if report.success() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
        Commands::SchedEval {
            file,
            order,
            alt_order,
            size_l,
            seeds,
            log,
            max_plans,
            wall_minutes,
            json,
        } => {
            use weylc::sched_eval::{
                HeuristicPolicy, Policy, RandomPolicy, RecordedPolicy, Target, evaluate, render,
            };
            let source = std::fs::read_to_string(&file)?;
            let mut policies: Vec<Box<dyn Policy>> = vec![Box::new(HeuristicPolicy::default())];
            for seed in seeds {
                policies.push(Box::new(RandomPolicy::new(seed, max_plans)));
            }
            for path in &log {
                let reader = std::io::BufReader::new(std::fs::File::open(path)?);
                let name = format!("log:{}", path.display());
                policies.push(Box::new(
                    RecordedPolicy::from_log(name, reader).map_err(|e| anyhow::anyhow!(e))?,
                ));
            }
            let mut budget = weyl_mcp::SessionBudget::default();
            if let Some(m) = wall_minutes {
                budget.wall_minutes = m;
            }
            budget.max_actions = budget.max_actions.max(max_plans);
            let target = Target {
                order,
                alt_order,
                size_l,
            };
            let eval = evaluate(
                &file.to_string_lossy(),
                &source,
                target,
                &mut policies,
                &budget,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&eval)?);
            } else {
                print!("{}", render(&eval));
            }
            // A scheduler that never gets there is slow, not wrong; different published
            // results are a broken invariant.
            Ok(if eval.consistent() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            })
        }
    }
}

/// Print the diagnostics of one `weylc check` and return its exit code.
fn report_check(
    session: &CompileSession,
    file: &std::path::Path,
    out: &weylc::driver::CheckOutput,
    json: bool,
) -> ExitCode {
    if out.diagnostics.is_empty() {
        if json {
            println!("[]");
        } else {
            println!("ok: `{}` passed all static checks", file.display());
        }
        return ExitCode::SUCCESS;
    }
    if json {
        println!("{}", session.render_diagnostics_json(&out.diagnostics));
    } else {
        eprint!("{}", session.render_diagnostics(&out.diagnostics));
    }
    if out.has_errors() {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// `weylc check --watch FILE`: poll FILE and re-check each new version through one
/// [`weyl_hir::IncrementalDb`], so trivia-only edits skip re-parsing downstream work.
/// Runs until interrupted.
fn watch_check(file: &std::path::Path, json: bool) -> anyhow::Result<ExitCode> {
    let mut db = weyl_hir::IncrementalDb::new();
    let mut session = CompileSession::from_file(file)?;
    let mut last: Option<String> = None;
    loop {
        let text = match std::fs::read_to_string(file) {
            Ok(text) => text,
            Err(e) => {
                eprintln!("watch: cannot read `{}`: {e}", file.display());
                std::thread::sleep(std::time::Duration::from_millis(500));
                continue;
            }
        };
        if last.as_deref() != Some(text.as_str()) {
            session.set_source_text(text.clone());
            let out = session.check_incremental(&mut db);
            let _ = report_check(&session, file, &out, json);
            if !json {
                let stats = db.stats();
                eprintln!(
                    "watch: rev {} · parses {} · elaborations {} · early cutoffs {} · cache hits {}",
                    db.revision().0,
                    stats.parse_runs,
                    stats.elaborate_runs,
                    stats.early_cutoffs,
                    stats.cache_hits
                );
            }
            last = Some(text);
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
}

#[cfg(feature = "tilelang")]
fn gpu_target(name: &str) -> weyl_tir::gpu::GpuTarget {
    if name == "rocm" {
        weyl_tir::gpu::GpuTarget::Rocm
    } else {
        weyl_tir::gpu::GpuTarget::Cuda
    }
}

fn export_tensor(
    args: TensorExport,
    mut program: weyl_tir::tensor::TensorProgram,
) -> anyhow::Result<ExitCode> {
    let TensorExport {
        backend,
        target,
        #[cfg(any(feature = "mlir", feature = "tilelang"))]
        search,
        output,
        machine,
        ..
    } = args;
    if backend.as_deref() == Some("tilelang") || target.is_some() {
        #[cfg(not(feature = "tilelang"))]
        anyhow::bail!("enable the tilelang feature");
        #[cfg(feature = "tilelang")]
        {
            anyhow::ensure!(
                machine.is_none(),
                "set the GPU device via the search request"
            );
            let config = search
                .map(|path| {
                    std::fs::read(path)
                        .map_err(anyhow::Error::from)
                        .and_then(|b| Ok(serde_json::from_slice(&b)?))
                })
                .transpose()?;
            anyhow::ensure!(
                backend.as_deref() != Some("mlir"),
                "GPU targets require TileLang"
            );
            let target = target
                .as_deref()
                .map(gpu_target)
                .or_else(|| {
                    config
                        .as_ref()
                        .map(|s: &weylc::gpu::Search| s.request.target)
                })
                .unwrap_or_default();
            let ext = target.extension();
            let result = weylc::gpu::compile(
                Some(target),
                Some(&program),
                &output.with_extension(ext),
                config,
                None,
            )?;
            std::fs::write(
                &output,
                serde_json::to_vec_pretty(&[weyl_tir::TirKernel::Tensor(program)])?,
            )?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            return Ok(ExitCode::SUCCESS);
        }
    }
    #[cfg(all(feature = "tilelang", not(feature = "mlir")))]
    anyhow::ensure!(search.is_none(), "use --backend tilelang for GPU search");
    #[cfg(feature = "mlir")]
    if let Some(search) = search {
        let tools = weyl_mlir::aot::Toolchain::discover()?;
        let kernel = weyl_tir::TirKernel::Tensor(program.clone());
        let report = search_native(
            &tools,
            &[("weyl_kernel_0", &kernel)],
            &output.with_extension("so"),
            search,
            machine,
        )?;
        if let Some(plan) = &report.selected.lowering.tensor_plan {
            program = plan.resolve(&program).map_err(anyhow::Error::msg)?.0;
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else if let Some(path) = machine.as_ref() {
        program = plan_tensor(program, path)?;
    }
    #[cfg(not(feature = "mlir"))]
    if let Some(path) = machine.as_ref() {
        program = plan_tensor(program, path)?;
    }
    std::fs::write(
        output,
        serde_json::to_string_pretty(&vec![weyl_tir::TirKernel::Tensor(program)])?,
    )?;
    Ok(ExitCode::SUCCESS)
}
fn plan_tensor(
    mut program: weyl_tir::tensor::TensorProgram,
    path: &std::path::Path,
) -> anyhow::Result<weyl_tir::tensor::TensorProgram> {
    let profile = serde_json::from_slice(&std::fs::read(path)?)?;
    weyl_tir::tensor::TensorProgram::plan_with_profile(
        &program.name,
        program.axes,
        program.inputs,
        program.steps.pop().unwrap().output,
        program.err,
        &profile,
    )
    .map_err(anyhow::Error::msg)
}
#[cfg(feature = "mlir")]
fn search_native(
    tools: &weyl_mlir::aot::Toolchain,
    kernels: &[(&str, &weyl_tir::TirKernel)],
    output: &std::path::Path,
    search: PathBuf,
    machine: Option<PathBuf>,
) -> anyhow::Result<weylc::aot::OptimizationReport> {
    let mut params: weylc::aot::OptimizeParams = serde_json::from_slice(&std::fs::read(search)?)?;
    if let Some(path) = machine {
        params.machine_profile = Some(serde_json::from_slice(&std::fs::read(path)?)?);
    }
    let report =
        weylc::aot::isolated_search(&std::env::current_exe()?, tools, kernels, output, &params)?;
    let plan_path = format!("{}.plan.json", output.display());
    std::fs::write(
        PathBuf::from(plan_path),
        serde_json::to_vec_pretty(&report.selected)?,
    )?;
    Ok(report)
}
