//! Thin CLI entrypoint for the Weyl compiler (`weylc`).

mod cli;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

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
pub(crate) enum EmitIr {
    Lean,
    Cst,
    Core,
    Hir,
    Sir,
    Tir,
    /// The kernels as JSON, the input of `weyl-ffi` (C: `weyl.h`, Python: `weyl`).
    TirJson,
}

#[derive(Debug, Subcommand)]
enum Commands {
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
    /// Lossless bidirectional formatter (Unicode by default, or ASCII with `--ascii`).
    Fmt {
        #[arg(long)]
        check: bool,
        /// Render in unambiguous ASCII Core syntax instead of canonical Unicode.
        #[arg(long)]
        ascii: bool,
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
    /// Serve MCP for a Weyl program on stdin/stdout.
    Mcp {
        file: PathBuf,
        additional: Vec<PathBuf>,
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
        /// The directory holding the data files of the logged program.
        #[arg(long)]
        data: Option<PathBuf>,
    },
    #[command(
        about = "Export a cylinder or finite Schrieffer–Wolff cluster for independent diagonalization"
    )]
    ExportEd {
        file: PathBuf,
        #[arg(long)]
        size_l: Option<u32>,
        #[arg(long)]
        height_w: Option<u32>,
        #[arg(long, help = "Select the SW expansion by name")]
        expansion: Option<String>,
        #[arg(
            long,
            help = "Zero-based linked-cluster representative, default largest"
        )]
        cluster: Option<usize>,
        #[arg(long, help = "Fix the conserved total fermion number")]
        particles: Option<usize>,
        #[arg(long, help = "Maximum occupation per boson mode")]
        boson_cutoff: Option<u32>,
        #[arg(long, help = "Number of lowest SW levels to compare, default one")]
        levels: Option<usize>,
        #[arg(
            long,
            help = "Run QuSpin on the SW cluster and judge residuals on seven points"
        )]
        quspin: bool,
        /// Parameter values, e.g. `J=1,x=1/10,κ₁=1/20,κ₂=-1/20`.
        #[arg(long, value_delimiter = ',')]
        at: Vec<String>,
        #[arg(help = "Directory for the ED model, solver and optional spectrum")]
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
    /// interpretations in fusion categories) with exact model evaluation and Lean proofs.
    Diagram {
        file: PathBuf,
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
        Commands::Sdp {
            file,
            output,
            solve,
            csdp,
            tolerance,
        } => cli::sdp(file, output, solve, csdp, tolerance),
        Commands::Check { file, json, watch } => cli::check(file, json, watch),
        Commands::Fmt { check, ascii, file } => cli::fmt(check, ascii, file),
        Commands::DumpIr { emit, order, file } => cli::dump_ir(emit, order, file),
        Commands::Explain { file, expand } => cli::explain(file, expand),
        Commands::Run {
            rule_priority,
            file,
            hide_effective,
            hide_observables,
            json,
            order,
            wall_minutes,
        } => cli::run::execute(cli::run::RunArgs {
            rule_priority,
            file,
            hide_effective,
            hide_observables,
            json,
            order,
            wall_minutes,
        }),
        Commands::Mcp {
            file,
            additional,
            log,
            cpu_hours,
            wall_minutes,
            max_mem_gb,
            max_actions,
        } => cli::mcp(
            file,
            additional,
            log,
            cpu_hours,
            wall_minutes,
            max_mem_gb,
            max_actions,
        ),
        Commands::Replay {
            log,
            evidence,
            data,
        } => cli::replay(log, evidence, data),
        Commands::ExportEd {
            file,
            size_l,
            height_w,
            expansion,
            cluster,
            particles,
            boson_cutoff,
            levels,
            quspin,
            at,
            out,
        } => cli::export_ed::execute(cli::export_ed::ExportEdArgs {
            file,
            size_l,
            height_w,
            expansion,
            cluster,
            particles,
            boson_cutoff,
            levels,
            quspin,
            at,
            out,
        }),
        Commands::Theorem {
            name,
            policy,
            compare,
            max_steps,
            log_dir,
        } => cli::tools::theorem(name, policy, compare, max_steps, log_dir),
        Commands::Diagram {
            file,
            emit_lean,
            max_states,
            slack,
            insertions,
        } => cli::tools::diagram(file, emit_lean, max_states, slack, insertions),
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
        } => cli::tools::sched_eval(
            file,
            order,
            alt_order,
            size_l,
            seeds,
            log,
            max_plans,
            wall_minutes,
            json,
        ),
    }
}
