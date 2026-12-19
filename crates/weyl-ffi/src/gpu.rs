use libloading::Library;
use std::{
    ffi::{CString, c_void},
    ptr,
    rc::Rc,
};
use weyl_tir::gpu::{GpuArtifact, GpuProfile, GpuTarget};
type Handle = *mut c_void;
type Status = i32;
type Result<T> = std::result::Result<T, String>;

struct MemoryApi<T> {
    allocate: unsafe extern "system" fn(*mut T, usize) -> Status,
    free: unsafe extern "system" fn(T) -> Status,
    clear: unsafe extern "system" fn(T, u8, usize) -> Status,
    upload: unsafe extern "system" fn(T, *const c_void, usize) -> Status,
    download: unsafe extern "system" fn(*mut c_void, T, usize) -> Status,
}
enum Memory {
    Cuda(MemoryApi<u64>),
    Hip(MemoryApi<Handle>),
}
unsafe fn symbol<T: Copy>(lib: &Library, name: &str) -> Result<T> {
    unsafe {
        lib.get(name.as_bytes())
            .map(|s| *s)
            .map_err(|e| e.to_string())
    }
}
impl Memory {
    unsafe fn load(lib: &Library, target: GpuTarget) -> Result<Self> {
        unsafe {
            Ok(match target {
                GpuTarget::Cuda => Self::Cuda(MemoryApi {
                    allocate: symbol(lib, "cuMemAlloc_v2")?,
                    free: symbol(lib, "cuMemFree_v2")?,
                    clear: symbol(lib, "cuMemsetD8_v2")?,
                    upload: symbol(lib, "cuMemcpyHtoD_v2")?,
                    download: symbol(lib, "cuMemcpyDtoH_v2")?,
                }),
                GpuTarget::Rocm => Self::Hip(MemoryApi {
                    allocate: symbol(lib, "hipMalloc")?,
                    free: symbol(lib, "hipFree")?,
                    clear: symbol(lib, "hipMemsetD8")?,
                    upload: symbol(lib, "hipMemcpyHtoD")?,
                    download: symbol(lib, "hipMemcpyDtoH")?,
                }),
            })
        }
    }
    fn allocate(&self, bytes: usize) -> Result<u64> {
        unsafe {
            match self {
                Self::Cuda(api) => {
                    let mut p = 0;
                    check((api.allocate)(&mut p, bytes), "allocate")?;
                    Ok(p)
                }
                Self::Hip(api) => {
                    let mut p = ptr::null_mut();
                    check((api.allocate)(&mut p, bytes), "allocate")?;
                    Ok(p as u64)
                }
            }
        }
    }
    unsafe fn free(&self, p: u64) {
        unsafe {
            match self {
                Self::Cuda(api) => (api.free)(p),
                Self::Hip(api) => (api.free)(p as Handle),
            };
        }
    }
    unsafe fn clear(&self, p: u64, n: usize) -> Status {
        unsafe {
            match self {
                Self::Cuda(api) => (api.clear)(p, 0, n),
                Self::Hip(api) => (api.clear)(p as Handle, 0, n),
            }
        }
    }
    unsafe fn upload(&self, p: u64, v: &[f64]) -> Status {
        let src = v.as_ptr().cast();
        let n = std::mem::size_of_val(v);
        unsafe {
            match self {
                Self::Cuda(api) => (api.upload)(p, src, n),
                Self::Hip(api) => (api.upload)(p as Handle, src, n),
            }
        }
    }
    unsafe fn download(&self, p: u64, v: &mut [f64]) -> Status {
        let dst = v.as_mut_ptr().cast();
        let n = std::mem::size_of_val(v);
        unsafe {
            match self {
                Self::Cuda(api) => (api.download)(dst, p, n),
                Self::Hip(api) => (api.download)(dst, p as Handle, n),
            }
        }
    }
}

macro_rules! driver {
    ($($field:ident : $cuda:literal / $hip:literal ($($ty:ty),*)),* $(,)?)=>{
        struct Driver{
            _library:Library,
            memory:Memory,
            $($field:unsafe extern "system" fn($($ty),*)->Status),*
        }
        impl Driver{
            fn load(target:GpuTarget)->Result<Self>{
                let name=match (target,cfg!(target_os="windows")){
                    (GpuTarget::Cuda,true)=>"nvcuda.dll",
                    (GpuTarget::Cuda,false)=>"libcuda.so.1",
                    (GpuTarget::Rocm,true)=>"amdhip64.dll",
                    (GpuTarget::Rocm,false)=>"libamdhip64.so",
                };
                unsafe{
                    let lib=Library::new(name).map_err(|e|format!("load {target:?} driver: {e}"))?;
                    Ok(Self{
                        $($field:symbol(&lib,match target{GpuTarget::Cuda=>$cuda,GpuTarget::Rocm=>$hip})?,)*
                        memory:Memory::load(&lib,target)?,
                        _library:lib
                    })
                }
            }
        }
    }
}
driver! {
 total:"cuDeviceTotalMem_v2"/"hipDeviceTotalMem"(*mut usize,i32),
 init:"cuInit"/"hipInit"(u32),
 device:"cuDeviceGet"/"hipDeviceGet"(*mut i32,i32),
 attribute:"cuDeviceGetAttribute"/"hipDeviceGetAttribute"(*mut i32,i32,i32),
 retain:"cuDevicePrimaryCtxRetain"/"hipDevicePrimaryCtxRetain"(*mut Handle,i32),
 release:"cuDevicePrimaryCtxRelease_v2"/"hipDevicePrimaryCtxRelease"(i32),
 push:"cuCtxPushCurrent_v2"/"hipCtxPushCurrent"(Handle),
 pop:"cuCtxPopCurrent_v2"/"hipCtxPopCurrent"(*mut Handle),
 stream:"cuStreamCreate"/"hipStreamCreateWithFlags"(*mut Handle,u32),
 destroy:"cuStreamDestroy_v2"/"hipStreamDestroy"(Handle),
 event_create:"cuEventCreate"/"hipEventCreateWithFlags"(*mut Handle,u32),
 event_destroy:"cuEventDestroy_v2"/"hipEventDestroy"(Handle),
 event_record:"cuEventRecord"/"hipEventRecord"(Handle,Handle),
 event_elapsed:"cuEventElapsedTime"/"hipEventElapsedTime"(*mut f32,Handle,Handle),
 sync:"cuStreamSynchronize"/"hipStreamSynchronize"(Handle),
 load_module:"cuModuleLoadData"/"hipModuleLoadData"(*mut Handle,*const c_void),
 unload:"cuModuleUnload"/"hipModuleUnload"(Handle),
 function:"cuModuleGetFunction"/"hipModuleGetFunction"(*mut Handle,Handle,*const std::ffi::c_char),
 launch:"cuLaunchKernel"/"hipModuleLaunchKernel"(Handle,u32,u32,u32,u32,u32,u32,u32,Handle,*mut Handle,*mut Handle),
}
fn check(code: Status, operation: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("GPU {operation} failed (driver status {code})"))
    }
}

struct Inner {
    driver: Driver,
    device: i32,
    context: Handle,
    profile: GpuProfile,
}
impl Drop for Inner {
    fn drop(&mut self) {
        unsafe {
            (self.driver.release)(self.device);
        }
    }
}
struct Current<'a>(&'a Driver);
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut prev = ptr::null_mut();
        unsafe {
            (self.0.pop)(&mut prev);
        }
    }
}

#[derive(Clone)]
pub struct GpuContext(Rc<Inner>);
fn rocm_arch(ordinal: i32) -> Result<String> {
    let arch = if let Ok(arch) = std::env::var("WEYL_ROCM_ARCH") {
        arch
    } else {
        let root = std::env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into());
        let cmd = std::path::PathBuf::from(root).join("bin/rocm_agent_enumerator");
        let out = std::process::Command::new(cmd)
            .arg("-name")
            .output()
            .map_err(|e| format!("enumerate ROCm agents or set WEYL_ROCM_ARCH: {e}"))?;
        String::from_utf8_lossy(&out.stdout)
            .split_whitespace()
            .filter(|s| s.starts_with("gfx") && *s != "gfx000")
            .nth(ordinal as usize)
            .ok_or("set WEYL_ROCM_ARCH for the selected device")?
            .to_string()
    };
    let arch = arch.split(':').next().unwrap();
    if !arch.starts_with("gfx") || !arch.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Err("invalid ROCm architecture".into());
    }
    Ok(arch.to_owned())
}
impl GpuContext {
    fn describe(target: GpuTarget, ordinal: i32) -> Result<(Driver, i32, GpuProfile)> {
        let d = Driver::load(target)?;
        let mut device = 0;
        unsafe {
            check((d.init)(0), "initialize")?;
            check((d.device)(&mut device, ordinal), "select device")?;
            let attr = |k| -> Result<u32> {
                let mut v = 0;
                check((d.attribute)(&mut v, k, device), "query device")?;
                Ok(v as u32)
            };
            let mut memory_bytes = 0;
            check(
                (d.total)(&mut memory_bytes, device),
                "query memory capacity",
            )?;
            let (architecture, [warp, threads, shared, registers, units, clock, bus]) = match target
            {
                GpuTarget::Cuda => (
                    format!("sm_{}{}", attr(75)?, attr(76)?),
                    [10, 1, 8, 12, 16, 36, 37],
                ),
                GpuTarget::Rocm => (rocm_arch(ordinal)?, [87, 56, 74, 71, 63, 60, 59]),
            };
            let profile = GpuProfile {
                device: ordinal,
                target,
                memory_bytes,
                architecture,
                warp_size: attr(warp)?,
                max_threads: attr(threads)?,
                shared_bytes: attr(shared)?,
                registers: attr(registers)?,
                multiprocessors: attr(units)?,
                bandwidth_gb_s: attr(clock)? as f64 * attr(bus)? as f64 / 4e6,
            };
            Ok((d, device, profile))
        }
    }
    pub fn peer_profiles(target: GpuTarget, peers: &[i32]) -> Result<Vec<GpuProfile>> {
        peers
            .iter()
            .map(|&id| Self::device_profile(target, id))
            .collect()
    }
    pub fn device_profile(target: GpuTarget, ordinal: i32) -> Result<GpuProfile> {
        Ok(Self::describe(target, ordinal)?.2)
    }
    pub fn open(target: GpuTarget, ordinal: i32) -> Result<Self> {
        let (d, device, profile) = Self::describe(target, ordinal)?;
        unsafe {
            let mut context = ptr::null_mut();
            check((d.retain)(&mut context, device), "retain context")?;
            Ok(Self(Rc::new(Inner {
                driver: d,
                device,
                context,
                profile,
            })))
        }
    }
    fn enter(&self) -> Result<Current<'_>> {
        let d = &self.0.driver;
        check(unsafe { (d.push)(self.0.context) }, "activate context")?;
        Ok(Current(d))
    }
    pub fn profile(&self) -> &GpuProfile {
        &self.0.profile
    }
    pub fn stream(&self) -> Result<GpuStream> {
        let d = self.enter()?;
        let mut stream = ptr::null_mut();
        check(unsafe { (d.0.stream)(&mut stream, 0) }, "create stream")?;
        Ok(GpuStream {
            ctx: self.clone(),
            stream,
        })
    }
    pub fn allocate(&self, elements: usize) -> Result<DeviceBuffer> {
        let d = self.enter()?;
        let ptr =
            d.0.memory
                .allocate(elements.checked_mul(8).ok_or("buffer size overflow")?)?;
        Ok(DeviceBuffer {
            ctx: self.clone(),
            ptr,
            elements,
        })
    }
}

pub struct GpuStream {
    ctx: GpuContext,
    stream: Handle,
}
impl GpuStream {
    pub fn synchronize(&self) -> Result<()> {
        let d = self.ctx.enter()?;
        check(unsafe { (d.0.sync)(self.stream) }, "synchronize")
    }
}
impl Drop for GpuStream {
    fn drop(&mut self) {
        if let Ok(d) = self.ctx.enter() {
            unsafe {
                (d.0.destroy)(self.stream);
            }
        }
    }
}
struct Event {
    ctx: GpuContext,
    handle: Handle,
}
impl Event {
    fn new(ctx: &GpuContext) -> Result<Self> {
        let d = ctx.enter()?;
        let mut handle = ptr::null_mut();
        check(
            unsafe { (d.0.event_create)(&mut handle, 0) },
            "create timing event",
        )?;
        Ok(Self {
            ctx: ctx.clone(),
            handle,
        })
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(d) = self.ctx.enter() {
            unsafe {
                (d.0.event_destroy)(self.handle);
            }
        }
    }
}
pub struct DeviceBuffer {
    ctx: GpuContext,
    ptr: u64,
    elements: usize,
}
impl DeviceBuffer {
    fn region(&self, offset: usize, len: usize) -> Result<u64> {
        if offset > self.elements || len > self.elements - offset {
            return Err("GPU buffer range out of bounds".into());
        }
        Ok(self.ptr + (offset * 8) as u64)
    }
    pub fn write(&mut self, offset: usize, values: &[f64]) -> Result<()> {
        let d = self.ctx.enter()?;
        check(
            unsafe {
                d.0.memory
                    .upload(self.region(offset, values.len())?, values)
            },
            "upload",
        )
    }
    pub fn read(&self, offset: usize, values: &mut [f64]) -> Result<()> {
        let d = self.ctx.enter()?;
        check(
            unsafe {
                d.0.memory
                    .download(self.region(offset, values.len())?, values)
            },
            "download",
        )
    }
}
impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let Ok(d) = self.ctx.enter() {
            unsafe {
                d.0.memory.free(self.ptr);
            }
        }
    }
}

struct Module {
    ctx: GpuContext,
    module: Handle,
}
pub struct GpuExecutable {
    modules: Vec<Module>,
    functions: Vec<Handle>,
    artifact: GpuArtifact,
}
impl Drop for Module {
    fn drop(&mut self) {
        if let Ok(d) = self.ctx.enter() {
            unsafe {
                (d.0.unload)(self.module);
            }
        }
    }
}
impl GpuExecutable {
    /// Loads the device image at `path` with the launch plan beside it, `path.plan.json`.
    ///
    /// # Safety
    ///
    /// As for [`GpuExecutable::load`]: the image and its plan must come from the same
    /// compilation.
    pub unsafe fn from_file(ctx: &GpuContext, path: &std::path::Path) -> Result<Self> {
        let mut plan = path.as_os_str().to_owned();
        plan.push(".plan.json");
        let artifact: GpuArtifact =
            serde_json::from_reader(std::fs::File::open(plan).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let code = std::fs::read(path).map_err(|e| e.to_string())?;
        unsafe { Self::load(ctx, artifact, &code) }
    }
    /// Loads a device image on every arena of the plan and resolves its kernels.
    ///
    /// # Safety
    ///
    /// `image` must be a module compiled for the target of `ctx` from the program that
    /// `artifact` describes: the kernels run with the parameter layout and buffer sizes of
    /// the plan, and the driver does not check either.
    pub unsafe fn load(ctx: &GpuContext, artifact: GpuArtifact, image: &[u8]) -> Result<Self> {
        let ptx;
        let code = match ctx.profile().target {
            GpuTarget::Cuda => {
                ptx = CString::new(image).map_err(|e| e.to_string())?;
                ptx.as_bytes_with_nul()
            }
            GpuTarget::Rocm => image,
        };
        let mut modules = Vec::new();
        for arena in &artifact.layout.arenas {
            let device = if arena.device == ctx.profile().device {
                ctx.clone()
            } else {
                GpuContext::open(ctx.profile().target, arena.device)?
            };
            let mut module = ptr::null_mut();
            {
                let d = device.enter()?;
                check(
                    unsafe { (d.0.load_module)(&mut module, code.as_ptr().cast()) },
                    "load device module",
                )?;
            }
            modules.push(Module {
                ctx: device,
                module,
            });
        }
        let mut exe = Self {
            modules,
            functions: vec![],
            artifact,
        };
        for launch in &exe.artifact.launches {
            let worker = &exe.modules[launch.worker];
            let d = worker.ctx.enter()?;
            let module = worker.module;
            let mut function = ptr::null_mut();
            let name = CString::new(launch.entry.as_str()).map_err(|e| e.to_string())?;
            check(
                unsafe { (d.0.function)(&mut function, module, name.as_ptr()) },
                "find kernel",
            )?;
            exe.functions.push(function);
        }
        Ok(exe)
    }
    pub fn workspace(&self) -> Result<GpuWorkspace<'_>> {
        let layout = &self.artifact.layout;
        let mut buffers = Vec::new();
        let mut streams = Vec::new();
        for (module, arena) in self.modules.iter().zip(&layout.arenas) {
            let ctx = &module.ctx;
            let memory = ctx.allocate(arena.elements)?;
            if self.artifact.plan.symmetry.is_some() {
                let d = ctx.enter()?;
                let output = memory.region(
                    arena
                        .offsets
                        .last()
                        .copied()
                        .flatten()
                        .ok_or("no output buffer")?,
                    layout.output_len,
                )?;
                check(
                    unsafe { d.0.memory.clear(output, layout.output_len * 8) },
                    "zero inactive charge blocks",
                )?;
            }
            buffers.push(memory);
            streams.push(ctx.stream()?);
        }
        let staging = self
            .artifact
            .launches
            .iter()
            .flat_map(|l| &l.transfers)
            .map(|t| t.elements)
            .max()
            .unwrap_or(0);
        Ok(GpuWorkspace {
            exe: self,
            buffers,
            streams,
            staging: vec![0.; staging],
            timer: None,
            bounds: None,
        })
    }
}
pub struct GpuWorkspace<'a> {
    exe: &'a GpuExecutable,
    buffers: Vec<DeviceBuffer>,
    streams: Vec<GpuStream>,
    staging: Vec<f64>,
    timer: Option<(Event, Event)>,
    bounds: Option<(Vec<f64>, f64)>,
}
fn magnitude(values: &[f64]) -> Result<f64> {
    values.iter().try_fold(0f64, |peak, v| {
        if v.is_finite() {
            Ok(peak.max(v.abs()))
        } else {
            Err("finite inputs required for bounded execution".into())
        }
    })
}
impl GpuWorkspace<'_> {
    pub fn error_bound(&self) -> Option<f64> {
        self.bounds.as_ref().map(|(_, bound)| *bound)
    }

    pub fn upload(&mut self, input: &[f64]) -> Result<()> {
        if input.len() != self.exe.artifact.layout.input_len {
            return Err("wrong GPU input length".into());
        }
        let plan = &self.exe.artifact.plan;
        if let Some(symmetry) = &plan.symmetry {
            let split = plan.program.elements(&plan.program.inputs[0].axes)?;
            symmetry.check_input(0, &input[..split])?;
            symmetry.check_input(1, &input[split..])?;
        }
        let bounds = if plan.precision.limit().is_some() {
            let mut values = input;
            let mut maxima = Vec::new();
            for t in &plan.program.inputs {
                let (slice, rest) = values.split_at(plan.program.elements(&t.axes)?);
                maxima.push(magnitude(slice)?);
                values = rest;
            }
            let bound = plan.error_bound(&maxima)?;
            Some((maxima, bound))
        } else {
            None
        };
        if plan.peers.is_empty() {
            self.buffers[0].write(0, input)?;
        } else {
            let mut data = input;
            for (index, t) in plan.program.inputs.iter().enumerate() {
                let (slice, rest) = data.split_at(plan.program.elements(&t.axes)?);
                self.distribute(index, slice)?;
                data = rest;
            }
        }
        self.bounds = bounds;
        Ok(())
    }
    fn distribute(&mut self, index: usize, values: &[f64]) -> Result<()> {
        for (arena, memory) in self
            .exe
            .artifact
            .layout
            .arenas
            .iter()
            .zip(&mut self.buffers)
        {
            if let Some(offset) = arena.offsets[index] {
                memory.write(offset, values)?;
            }
        }
        Ok(())
    }
    pub fn update_input(&mut self, index: usize, values: &[f64]) -> Result<()> {
        let a = &self.exe.artifact;
        let tensor = a
            .plan
            .program
            .inputs
            .get(index)
            .ok_or("unknown input tensor")?;
        if values.len() != a.plan.program.elements(&tensor.axes)? {
            return Err("wrong tensor length".into());
        }
        if let Some(symmetry) = &a.plan.symmetry {
            symmetry.check_input(index, values)?;
        }
        let next = if a.plan.precision.limit().is_some() {
            let mut maxima = self
                .bounds
                .as_ref()
                .ok_or("upload all tensors before updating a bounded input")?
                .0
                .clone();
            maxima[index] = magnitude(values)?;
            let bound = a.plan.error_bound(&maxima)?;
            Some((maxima, bound))
        } else {
            None
        };
        self.distribute(index, values)?;
        self.bounds = next;
        Ok(())
    }
    pub fn execute(&mut self) -> Result<()> {
        self.enqueue()?;
        self.streams.iter().try_for_each(GpuStream::synchronize)
    }
    pub fn time_execution_ms(&mut self) -> Result<f64> {
        if self.streams.len() > 1 {
            let start = std::time::Instant::now();
            self.execute()?;
            return Ok(start.elapsed().as_secs_f64() * 1000.);
        }
        let ctx = &self.exe.modules[0].ctx;
        if self.timer.is_none() {
            self.timer = Some((Event::new(ctx)?, Event::new(ctx)?));
        }
        let (start, end) = self
            .timer
            .as_ref()
            .map(|(a, b)| (a.handle, b.handle))
            .unwrap();
        let d = ctx.enter()?;
        check(
            unsafe { (d.0.event_record)(start, self.streams[0].stream) },
            "record start",
        )?;
        self.enqueue()?;
        check(
            unsafe { (d.0.event_record)(end, self.streams[0].stream) },
            "record end",
        )?;
        self.streams[0].synchronize()?;
        let mut ms = 0.;
        check(
            unsafe { (d.0.event_elapsed)(&mut ms, start, end) },
            "read GPU time",
        )?;
        Ok(f64::from(ms))
    }
    fn enqueue(&mut self) -> Result<()> {
        let a = &self.exe.artifact;
        if a.plan.precision.limit().is_some() && self.bounds.is_none() {
            return Err("upload bounded inputs before execution".into());
        }
        for (&f, l) in self.exe.functions.iter().zip(&a.launches) {
            let arena = &a.layout.arenas[l.worker];
            for transfer in &l.transfers {
                let from = transfer.from;
                let i = transfer.operand;
                self.streams[from].synchronize()?;
                let data = &mut self.staging[..transfer.elements];
                self.buffers[from].read(
                    a.layout.arenas[from].offsets[i].ok_or("missing transfer source")?,
                    data,
                )?;
                self.buffers[l.worker].write(
                    arena.offsets[i].ok_or("missing transfer destination")?,
                    data,
                )?;
            }
            let d = self.exe.modules[l.worker].ctx.enter()?;
            let mut args = [0u64; 4];
            for (slot, &i) in args.iter_mut().zip(&l.arguments) {
                let offset = arena.offsets[i].ok_or("missing materialized operand")?;
                *slot = self.buffers[l.worker].ptr + (offset * 8) as u64;
            }
            let mut params = args.each_mut().map(|x| ptr::from_mut(x).cast::<c_void>());
            let [x, y, z] = l.grid;
            let [u, v, w] = l.block;
            check(
                unsafe {
                    (d.0.launch)(
                        f,
                        x,
                        y,
                        z,
                        u,
                        v,
                        w,
                        l.dynamic_shared_bytes,
                        self.streams[l.worker].stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "launch",
            )?;
        }
        Ok(())
    }
    pub fn download(&self) -> Result<Vec<f64>> {
        let artifact = &self.exe.artifact;
        if artifact
            .plan
            .schedules
            .iter()
            .any(|s| s.reduction == weyl_tir::gpu::Reduction::TensorCore)
        {
            let mut input = vec![0.; artifact.layout.input_len];
            let mut remaining = input.as_mut_slice();
            for (i, t) in artifact.plan.program.inputs.iter().enumerate() {
                let (values, rest) =
                    remaining.split_at_mut(artifact.plan.program.elements(&t.axes)?);
                let (worker, offset) = artifact
                    .layout
                    .arenas
                    .iter()
                    .enumerate()
                    .find_map(|(j, arena)| arena.offsets[i].map(|offset| (j, offset)))
                    .ok_or("missing input")?;
                self.buffers[worker].read(offset, values)?;
                remaining = rest;
            }
            let reference = artifact.plan.source().evaluate(&input)?;
            return self
                .download_against(&reference)
                .map(|(values, _, _)| values);
        }
        self.read_output()
    }
    pub fn download_against(
        &self,
        expected: &[f64],
    ) -> Result<(Vec<f64>, f64, std::time::Duration)> {
        let start = std::time::Instant::now();
        let values = self.read_output()?;
        let transfer = start.elapsed();
        if values.len() != expected.len() || !values.iter().chain(expected).all(|v| v.is_finite()) {
            return Err("GPU comparison requires finite, equal-size results".into());
        }
        let error = values
            .iter()
            .zip(expected)
            .map(|(v, e)| (v - e).abs())
            .fold(0., f64::max);
        if let Some(bound) = self.error_bound()
            && error > bound
        {
            return Err(format!("measured error {error:e} exceeds bound {bound:e}"));
        }
        Ok((values, error, transfer))
    }
    fn read_output(&self) -> Result<Vec<f64>> {
        let layout = &self.exe.artifact.layout;
        let mut values = vec![0.; layout.output_len];
        let worker = self.exe.artifact.launches.last().ok_or("no kernel")?.worker;
        self.buffers[worker].read(
            layout.arenas[worker]
                .offsets
                .last()
                .copied()
                .flatten()
                .ok_or("no GPU result")?,
            &mut values,
        )?;
        Ok(values)
    }
}
