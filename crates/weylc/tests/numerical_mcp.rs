//! Exported tensor and SDP workloads share native scheduling and replay.
#![cfg(feature = "mlir")]
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

#[test]
fn numerical_workloads_keep_their_structure_through_native_scheduling() {
    let problem: weyl_tir::sdp::SdpProblem =
        serde_json::from_str(include_str!("../../../examples/spectral_sdp.json")).unwrap();
    let mpo = weyl_tir::tensor::MpoApply {
        left_bond: 1,
        right_bond: 1,
        physical: 2,
        mpo_left: 1,
        mpo_right: 1,
    }
    .program()
    .unwrap();
    let kernels = vec![problem.kernel().unwrap(), weyl_tir::TirKernel::Tensor(mpo)];
    let dir = std::env::temp_dir().join(format!("weyl-numerical-mcp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("kernels.json");
    let log = dir.join("session.jsonl");
    std::fs::write(&source, serde_json::to_vec(&kernels).unwrap()).unwrap();
    let exe = env!("CARGO_BIN_EXE_weylc");
    let mut child = Command::new(exe)
        .arg("mcp")
        .arg(&source)
        .arg("--log")
        .arg(&log)
        .env("TMPDIR", &dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    initialize(&mut input, &mut output);
    let mut call = |name: &str, args: Value| {
        writeln!(input,"{}",json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}})).unwrap();
        input.flush().unwrap();
        let mut line = String::new();
        output.read_line(&mut line).unwrap();
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_ne!(reply["result"]["isError"], true, "{reply}");
        serde_json::from_str::<Value>(reply["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap()
    };
    let graph = call("weyl.graph.inspect", json!({}));
    assert_eq!(graph["kernels"][0]["sdp"]["blocks"][0]["dimension"], 2);
    assert_eq!(graph["kernels"][1]["program"]["inputs"][0]["name"], "left");
    let passes = call("weyl.passes.list", json!({}));
    assert_eq!(passes["passes"].as_array().unwrap().len(), 2);
    assert_eq!(passes["passes"][1]["name"], "aot.optimize");
    assert!(!passes.to_string().contains("matvec_order"));
    let result=call("weyl.schedule.submit",json!({"schema":"weyl.action","kind":"schedule.submit","graph":graph["graph"],"budget":{"wall_minutes":1},"plan":[{"node":"aot.optimize","params":{"kernels":[0,1],"search":{"candidates":[{"optimization":"O0"},{"optimization":"O2"}],"workloads":[{"kernel":0,"input":[2.]},{"kernel":1,"input":[1.,1.,2.,2.,-1.,1.,0.25,-0.5]}],"objective":"execution_time","repetitions":10,"wall_seconds":30}}}]}))["result"].clone();
    assert_eq!(result["status"], "completed", "{result}");
    let telemetry = call("weyl.run.telemetry", json!({"run_id":result["run_id"]}));
    let measurements = telemetry["aot"]["search"]["measurements"]
        .as_array()
        .unwrap();
    assert!((2..=3).contains(&measurements.len()));
    for m in measurements {
        assert_eq!(m["tensors"][0]["kernel"], 1);
        assert!(m["prediction"].is_number() && m["relative_residual"].is_number());
    }
    let selected = &result["aot"]["selected"]["tensor_plans"]["1"];
    assert!(selected["tensor_steps"].is_array() && selected["step_schedules"].is_array());
    let path = telemetry["aot"]["artifact"].as_str().unwrap();
    // SAFETY: the running compiler produced this library from the supplied kernels.
    let native = unsafe {
        weyl_ffi::native::NativeKernels::load(path.as_ref(), format!("{path}.json").as_ref())
    }
    .unwrap();
    assert_eq!(native.call(0, &[2.]).unwrap(), [2., 2., 1., 1., 2., 2.]);
    assert_eq!(
        native
            .call(1, &[1., 1., 2., 2., -1., 1., 0.25, -0.5])
            .unwrap(),
        [-0.75, 1.]
    );
    drop(native);
    drop(call);
    drop(input);
    assert!(child.wait().unwrap().success());
    let replay = Command::new(exe)
        .arg("replay")
        .arg(log)
        .env("TMPDIR", &dir)
        .output()
        .unwrap();
    assert!(
        replay.status.success(),
        "{}",
        String::from_utf8_lossy(&replay.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&replay.stdout).unwrap(),
        result
    );
    std::fs::remove_dir_all(dir).unwrap();
}

/// `kernels` may export any subset of the TIR kernels: workloads keep naming TIR
/// kernels, a workload outside the subset is refused, and the session's artifacts
/// are removed with the session.
#[test]
fn native_subsets_map_workloads_and_clean_up_with_the_session() {
    let mpo = weyl_tir::tensor::MpoApply {
        left_bond: 1,
        right_bond: 1,
        physical: 2,
        mpo_left: 1,
        mpo_right: 1,
    }
    .program()
    .unwrap();
    let problem: weyl_tir::sdp::SdpProblem =
        serde_json::from_str(include_str!("../../../examples/spectral_sdp.json")).unwrap();
    let schedules = mpo.schedules().unwrap();
    let kernels = vec![problem.kernel().unwrap(), weyl_tir::TirKernel::Tensor(mpo)];
    let dir = std::env::temp_dir().join(format!("weyl-native-subset-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("kernels.json");
    std::fs::write(&source, serde_json::to_vec(&kernels).unwrap()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_weylc"))
        .arg("mcp")
        .arg(&source)
        .env("TMPDIR", &dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    initialize(&mut input, &mut output);
    let mut call = |name: &str, args: Value| {
        writeln!(input,"{}",json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":args}})).unwrap();
        input.flush().unwrap();
        let mut line = String::new();
        output.read_line(&mut line).unwrap();
        let reply: Value = serde_json::from_str(&line).unwrap();
        assert_ne!(reply["result"]["isError"], true, "{reply}");
        serde_json::from_str::<Value>(reply["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap()
    };
    let graph = call("weyl.graph.inspect", json!({}))["graph"].clone();
    let submit = |call: &mut dyn FnMut(&str, Value) -> Value, workload: usize| {
        call("weyl.schedule.submit",json!({"schema":"weyl.action","kind":"schedule.submit","graph":graph,"budget":{"wall_minutes":1},"plan":[{"node":"tensor.replan","params":{"step_schedules":schedules}},{"node":"aot.optimize","params":{"kernels":[1],"search":{"candidates":[{"optimization":"O1"}],"workloads":[{"kernel":workload,"seed":42}],"objective":"execution_time","repetitions":3,"wall_seconds":30}}}]}))["result"].clone()
    };
    let subset = submit(&mut call, 1);
    assert_eq!(subset["status"], "completed", "{subset}");
    assert_eq!(subset["aot"]["kernels"], json!([1]));
    let telemetry = call("weyl.run.telemetry", json!({"run_id":subset["run_id"]}));
    let path = telemetry["aot"]["artifact"].as_str().unwrap().to_owned();
    assert!(path.starts_with(dir.to_str().unwrap()), "{path}");
    // SAFETY: the running compiler produced this library from the supplied kernels.
    let native = unsafe {
        weyl_ffi::native::NativeKernels::load(path.as_ref(), format!("{path}.json").as_ref())
    }
    .unwrap();
    assert_eq!(native.len(), 1);
    assert_eq!(
        native
            .call(0, &[1., 1., 2., 2., -1., 1., 0.25, -0.5])
            .unwrap(),
        [-0.75, 1.]
    );
    drop(native);
    let outside = submit(&mut call, 0);
    assert_eq!(outside["status"], "failed", "{outside}");
    assert!(
        outside["aot"]["error"]
            .as_str()
            .unwrap()
            .contains("does not export"),
        "{outside}"
    );
    drop(call);
    drop(input);
    assert!(child.wait().unwrap().success());
    assert!(!std::path::Path::new(&path).exists());
    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .filter(|n| n.to_string_lossy().starts_with("weyl-native"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// Runs the MCP `initialize` handshake so later requests belong to a session.
fn initialize(input: &mut impl Write, output: &mut impl BufRead) {
    writeln!(
        input,
        "{}",
        json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{
            "protocolVersion":"2025-06-18","capabilities":{},
            "clientInfo":{"name":"numerical-mcp-test","version":"0"}}})
    )
    .unwrap();
    input.flush().unwrap();
    let mut line = String::new();
    output.read_line(&mut line).unwrap();
    let reply: Value = serde_json::from_str(&line).unwrap();
    assert_eq!(reply["result"]["serverInfo"]["name"], "weylc", "{reply}");
    writeln!(
        input,
        "{}",
        json!({"jsonrpc":"2.0","method":"notifications/initialized"})
    )
    .unwrap();
    input.flush().unwrap();
}
