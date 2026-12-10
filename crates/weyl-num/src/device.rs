//! Shared device selection and persistent buffer helpers for compute kernels.

use std::sync::{OnceLock, mpsc};

pub enum ComputeDevice {
    Cpu,
    Gpu {
        device: wgpu::Device,
        queue: wgpu::Queue,
        has_f64: bool,
    },
}

impl ComputeDevice {
    /// Whether the selected device supports native 64-bit floating-point WGSL shaders.
    pub fn has_f64(&self) -> bool {
        matches!(self, Self::Gpu { has_f64: true, .. })
    }

    /// Maximum byte size of a single buffer on the selected GPU, or `0` on CPU.
    pub fn max_buffer_size(&self) -> u64 {
        match self {
            Self::Cpu => 0,
            Self::Gpu { device, .. } => device.limits().max_buffer_size,
        }
    }

    /// Maximum byte size of a single storage buffer binding on the selected GPU, or `0` on CPU.
    pub fn max_storage_buffer_binding_size(&self) -> u64 {
        match self {
            Self::Cpu => 0,
            Self::Gpu { device, .. } => device.limits().max_storage_buffer_binding_size,
        }
    }
}

/// Open a headless compute device on first use and share it across callers.
/// A machine without a usable hardware adapter uses native CPU kernels.
pub fn compute_device() -> &'static ComputeDevice {
    static DEVICE: OnceLock<ComputeDevice> = OnceLock::new();
    DEVICE.get_or_init(|| {
        if !wgpu::Instance::enabled_backend_features().is_empty() {
            return pollster::block_on(select_device());
        }
        ComputeDevice::Cpu
    })
}

/// Keep the headless instance alive across worker-thread teardown. Vulkan drivers
/// can register thread-local destructors that still run after a device is dropped.
pub fn compute_instance() -> &'static wgpu::Instance {
    static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();
    INSTANCE.get_or_init(|| {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        if std::env::var("WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER").as_deref() == Ok("1") {
            descriptor.flags |= wgpu::InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER;
        }
        wgpu::Instance::new(descriptor)
    })
}

/// Build compute-oriented device limits raised to what `adapter` actually supports,
/// avoiding the 128 MiB storage-binding cap of `Limits::downlevel_defaults()`.
fn compute_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
    let mut limits = wgpu::Limits::downlevel_defaults();
    limits.max_buffer_size = adapter_limits.max_buffer_size;
    limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
    limits.max_uniform_buffer_binding_size = adapter_limits.max_uniform_buffer_binding_size;
    limits.max_storage_buffers_per_shader_stage =
        adapter_limits.max_storage_buffers_per_shader_stage;
    limits.max_uniform_buffers_per_shader_stage =
        adapter_limits.max_uniform_buffers_per_shader_stage;
    limits.max_bind_groups = adapter_limits.max_bind_groups;
    limits.max_bindings_per_bind_group = adapter_limits.max_bindings_per_bind_group;
    limits.max_dynamic_storage_buffers_per_pipeline_layout =
        adapter_limits.max_dynamic_storage_buffers_per_pipeline_layout;
    limits.max_dynamic_uniform_buffers_per_pipeline_layout =
        adapter_limits.max_dynamic_uniform_buffers_per_pipeline_layout;
    limits.max_compute_workgroup_storage_size = adapter_limits.max_compute_workgroup_storage_size;
    limits.max_compute_invocations_per_workgroup =
        adapter_limits.max_compute_invocations_per_workgroup;
    limits.max_compute_workgroup_size_x = adapter_limits.max_compute_workgroup_size_x;
    limits.max_compute_workgroup_size_y = adapter_limits.max_compute_workgroup_size_y;
    limits.max_compute_workgroup_size_z = adapter_limits.max_compute_workgroup_size_z;
    limits.max_compute_workgroups_per_dimension =
        adapter_limits.max_compute_workgroups_per_dimension;
    limits.min_storage_buffer_offset_alignment = adapter_limits.min_storage_buffer_offset_alignment;
    limits.min_uniform_buffer_offset_alignment = adapter_limits.min_uniform_buffer_offset_alignment;
    limits
}

/// Request a compute device from `adapter`, probing `SHADER_F64` and raising compute/buffer
/// limits to the adapter's capabilities with safe fallback to downlevel defaults.
pub async fn request_compute_device(
    adapter: &wgpu::Adapter,
) -> Option<(wgpu::Device, wgpu::Queue, bool)> {
    let lifted_limits = compute_limits(&adapter.limits());
    let supports_f64 = adapter.features().contains(wgpu::Features::SHADER_F64);
    let mut attempts = Vec::with_capacity(3);
    if supports_f64 {
        let integers = adapter.features() & wgpu::Features::SHADER_INT64;
        if !integers.is_empty() {
            attempts.push((wgpu::Features::SHADER_F64 | integers, lifted_limits.clone()));
        }
        attempts.push((wgpu::Features::SHADER_F64, lifted_limits.clone()));
    }
    attempts.push((wgpu::Features::empty(), lifted_limits));
    attempts.push((wgpu::Features::empty(), wgpu::Limits::downlevel_defaults()));

    for (required_features, required_limits) in attempts {
        let descriptor = wgpu::DeviceDescriptor {
            required_features,
            required_limits,
            ..Default::default()
        };
        if let Ok((device, queue)) = adapter.request_device(&descriptor).await {
            let has_f64 = device.features().contains(wgpu::Features::SHADER_F64);
            return Some((device, queue, has_f64));
        }
    }
    None
}

async fn select_device() -> ComputeDevice {
    let instance = compute_instance();
    let adapters = instance.enumerate_adapters(wgpu::Backends::PRIMARY).await;
    let mut candidates: Vec<_> = adapters
        .into_iter()
        .filter_map(|adapter| {
            let priority = match adapter.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Other => 3,
                wgpu::DeviceType::Cpu => return None,
            };
            Some((priority, adapter))
        })
        .collect();
    candidates.sort_by_key(|(priority, _)| *priority);
    for (_, adapter) in candidates {
        if !adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
        {
            continue;
        }
        if let Some((device, queue, has_f64)) = request_compute_device(&adapter).await {
            return ComputeDevice::Gpu {
                device,
                queue,
                has_f64,
            };
        }
    }
    ComputeDevice::Cpu
}

/// Run a fallible device operation with allocation and validation errors captured.
/// Intended for cold-path setup (shader/pipeline compilation, buffer allocation, bind groups),
/// not per-iteration hot loops.
pub fn scoped<T>(device: &wgpu::Device, f: impl FnOnce() -> Option<T>) -> Option<T> {
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = f();
    for scope in [validation, internal, memory] {
        if let Some(error) = pollster::block_on(scope.pop()) {
            if std::env::var_os("WEYL_GPU_DIAGNOSTICS").is_some() {
                eprintln!("{error}");
            }
            return None;
        }
    }
    result
}

/// Compile a WGSL compute shader and build its pipeline once under an error scope.
pub fn create_compute_pipeline(
    device: &wgpu::Device,
    label: Option<&str>,
    wgsl: &str,
) -> Option<wgpu::ComputePipeline> {
    scoped(device, || {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        Some(
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label,
                layout: None,
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                cache: None,
            }),
        )
    })
}

fn align_copy_size(bytes: u64) -> Option<u64> {
    let align = wgpu::COPY_BUFFER_ALIGNMENT;
    let clamped = bytes.max(align);
    let rem = clamped % align;
    if rem == 0 {
        Some(clamped)
    } else {
        clamped.checked_add(align - rem)
    }
}

fn max_allowed_size(device: &wgpu::Device, usage: wgpu::BufferUsages) -> u64 {
    let limits = device.limits();
    let mut cap = limits.max_buffer_size;
    if usage.contains(wgpu::BufferUsages::STORAGE) {
        cap = cap.min(limits.max_storage_buffer_binding_size);
    }
    if usage.contains(wgpu::BufferUsages::UNIFORM) {
        cap = cap.min(limits.max_uniform_buffer_binding_size);
    }
    cap
}

/// A persistent GPU buffer that stays resident across dispatches and grows only when needed.
///
/// Reallocations increment [`generation`](Self::generation) so callers can cache
/// [`wgpu::BindGroup`] instances and rebuild them only when the backing buffer changes.
pub struct PersistentBuffer {
    buffer: Option<wgpu::Buffer>,
    capacity: u64,
    usage: wgpu::BufferUsages,
    label: Option<&'static str>,
    generation: u64,
}

impl PersistentBuffer {
    pub const fn new(label: Option<&'static str>, usage: wgpu::BufferUsages) -> Self {
        Self {
            buffer: None,
            capacity: 0,
            usage,
            label,
            generation: 0,
        }
    }

    /// Storage buffer uploaded from host (`STORAGE | COPY_DST`).
    pub const fn storage_read(label: Option<&'static str>) -> Self {
        Self::new(
            label,
            wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST),
        )
    }

    /// Read-write storage buffer supporting host upload and readback (`STORAGE | COPY_DST | COPY_SRC`).
    pub const fn storage_rw(label: Option<&'static str>) -> Self {
        Self::new(
            label,
            wgpu::BufferUsages::STORAGE
                .union(wgpu::BufferUsages::COPY_DST)
                .union(wgpu::BufferUsages::COPY_SRC),
        )
    }

    /// Uniform buffer uploaded from host (`UNIFORM | COPY_DST`).
    pub const fn uniform(label: Option<&'static str>) -> Self {
        Self::new(
            label,
            wgpu::BufferUsages::UNIFORM.union(wgpu::BufferUsages::COPY_DST),
        )
    }

    /// Current allocated capacity in bytes.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Allocation generation counter; increments each time a new backing buffer is created.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Reference to the resident GPU buffer, if allocated.
    pub fn buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffer.as_ref()
    }

    /// Ensure the buffer holds at least `min_bytes`.
    ///
    /// Steady-state calls within capacity do not allocate or push error scopes.
    /// First allocation sizes tightly to avoid wasting VRAM on large resident buffers;
    /// subsequent resizes grow geometrically up to the device limit.
    pub fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        min_bytes: u64,
    ) -> Option<&wgpu::Buffer> {
        let needed = align_copy_size(min_bytes)?;
        let cap = max_allowed_size(device, self.usage);
        if needed > cap {
            return None;
        }
        if self.buffer.is_some() && self.capacity >= needed {
            return self.buffer.as_ref();
        }
        let next_size = if self.capacity == 0 {
            needed
        } else {
            let doubled = self.capacity.saturating_mul(2);
            let target = needed.max(doubled).min(cap);
            target - (target % wgpu::COPY_BUFFER_ALIGNMENT)
        };
        let buffer = scoped(device, || {
            Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: self.label,
                size: next_size,
                usage: self.usage,
                mapped_at_creation: false,
            }))
        })?;
        self.buffer = Some(buffer);
        self.capacity = next_size;
        self.generation += 1;
        self.buffer.as_ref()
    }

    /// Ensure capacity and upload `bytes` at offset `0` via `queue.write_buffer`.
    pub fn write(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> Option<&wgpu::Buffer> {
        debug_assert!(self.usage.contains(wgpu::BufferUsages::COPY_DST));
        let len = u64::try_from(bytes.len()).ok()?;
        let buffer = self.ensure_capacity(device, len)?;
        if bytes.is_empty() {
            return Some(buffer);
        }
        let align = wgpu::COPY_BUFFER_ALIGNMENT as usize;
        let rem = bytes.len() % align;
        if rem == 0 {
            queue.write_buffer(buffer, 0, bytes);
        } else {
            let aligned_prefix = bytes.len() - rem;
            if aligned_prefix > 0 {
                queue.write_buffer(buffer, 0, &bytes[..aligned_prefix]);
            }
            let mut tail = [0u8; 4];
            tail[..rem].copy_from_slice(&bytes[aligned_prefix..]);
            queue.write_buffer(buffer, aligned_prefix as u64, &tail);
        }
        Some(buffer)
    }
}

struct UnmapGuard<'a>(&'a wgpu::Buffer);

impl Drop for UnmapGuard<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

/// A persistent host-readable staging buffer (`MAP_READ | COPY_DST`) that avoids
/// per-readback allocations and always unmaps cleanly after reading.
pub struct ReadbackBuffer {
    inner: PersistentBuffer,
}

impl ReadbackBuffer {
    pub const fn new(label: Option<&'static str>) -> Self {
        Self {
            inner: PersistentBuffer::new(
                label,
                wgpu::BufferUsages::MAP_READ.union(wgpu::BufferUsages::COPY_DST),
            ),
        }
    }

    /// Current allocated capacity in bytes.
    pub fn capacity(&self) -> u64 {
        self.inner.capacity()
    }

    /// Allocation generation counter; increments each time a new staging buffer is created.
    pub fn generation(&self) -> u64 {
        self.inner.generation()
    }

    /// Ensure the staging buffer can hold at least `bytes`.
    pub fn prepare(&mut self, device: &wgpu::Device, bytes: u64) -> Option<&wgpu::Buffer> {
        self.inner.ensure_capacity(device, bytes)
    }

    /// Copy `byte_len` bytes from `src` starting at offset `0` into this staging buffer,
    /// submit `encoder`, map the staging range, invoke `f` on the bytes, and unmap.
    pub fn copy_and_read<T>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        byte_len: u64,
        f: impl FnOnce(&[u8]) -> Option<T>,
    ) -> Option<T> {
        self.copy_range_and_read(device, queue, encoder, src, 0..byte_len, f)
    }

    /// Copy `range` bytes from `src` into this staging buffer, submit `encoder`,
    /// map the staging range, invoke `f` on the bytes, and unmap.
    pub fn copy_range_and_read<T>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        range: std::ops::Range<u64>,
        f: impl FnOnce(&[u8]) -> Option<T>,
    ) -> Option<T> {
        if range.start > range.end || !range.start.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return None;
        }
        let byte_len = range.end - range.start;
        if byte_len == 0 {
            queue.submit([encoder.finish()]);
            return f(&[]);
        }
        let copy_len = align_copy_size(byte_len)?;
        let dst = self.prepare(device, copy_len)?;
        encoder.copy_buffer_to_buffer(src, range.start, dst, 0, copy_len);
        queue.submit([encoder.finish()]);
        self.read_mapped(device, byte_len, f)
    }

    /// Map `0..align_copy_size(byte_len)` of the staging buffer, pass `&[u8]` of length
    /// `byte_len` to `f`, and guarantee `unmap()` on exit.
    pub fn read_mapped<T>(
        &self,
        device: &wgpu::Device,
        byte_len: u64,
        f: impl FnOnce(&[u8]) -> Option<T>,
    ) -> Option<T> {
        if byte_len == 0 {
            return f(&[]);
        }
        let len_usize = usize::try_from(byte_len).ok()?;
        let map_len = align_copy_size(byte_len)?;
        let buffer = self.inner.buffer()?;
        let (tx, rx) = mpsc::channel();
        buffer.map_async(wgpu::MapMode::Read, 0..map_len, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;
        let _unmap = UnmapGuard(buffer);
        let mapped = buffer.get_mapped_range(0..map_len).ok()?;
        f(&mapped[..len_usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_device_once() {
        let selected = compute_device();
        assert!(std::ptr::eq(selected, compute_device()));
        match selected {
            ComputeDevice::Cpu => {
                eprintln!("Selected CPU");
                assert!(!selected.has_f64());
                assert_eq!(selected.max_buffer_size(), 0);
            }
            ComputeDevice::Gpu {
                device, has_f64, ..
            } => {
                let limits = device.limits();
                eprintln!(
                    "Selected GPU: {} (has_f64={}, max_buffer={}, max_storage_binding={})",
                    device.adapter_info().name,
                    has_f64,
                    limits.max_buffer_size,
                    limits.max_storage_buffer_binding_size
                );
                assert_ne!(device.adapter_info().device_type, wgpu::DeviceType::Cpu);
                assert_eq!(
                    *has_f64,
                    device.features().contains(wgpu::Features::SHADER_F64)
                );
                assert_eq!(selected.has_f64(), *has_f64);
                assert!(
                    limits.max_storage_buffer_binding_size
                        >= wgpu::Limits::downlevel_defaults().max_storage_buffer_binding_size
                );
            }
        }
    }

    #[test]
    fn persistent_buffer_reuses_and_grows_across_roundtrips() {
        if wgpu::Instance::enabled_backend_features().is_empty() {
            return;
        }
        let instance = compute_instance();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("no compute adapter available");
            return;
        };
        let Some((device, queue, has_f64)) = pollster::block_on(request_compute_device(&adapter))
        else {
            eprintln!("failed to open compute device");
            return;
        };
        assert_eq!(
            has_f64,
            device.features().contains(wgpu::Features::SHADER_F64)
        );
        assert!(
            device.limits().max_storage_buffer_binding_size
                >= wgpu::Limits::downlevel_defaults().max_storage_buffer_binding_size
        );

        let mut storage = PersistentBuffer::storage_rw(Some("test storage"));
        let mut readback = ReadbackBuffer::new(Some("test readback"));

        // First upload allocates once.
        let payload1: Vec<u8> = (0u32..16).flat_map(u32::to_le_bytes).collect();
        storage.write(&device, &queue, &payload1).unwrap();
        let gen1 = storage.generation();
        assert_eq!(gen1, 1);

        let encoder = device.create_command_encoder(&Default::default());
        let got1 = readback
            .copy_and_read(
                &device,
                &queue,
                encoder,
                storage.buffer().unwrap(),
                payload1.len() as u64,
                |b| Some(b.to_vec()),
            )
            .unwrap();
        assert_eq!(got1, payload1);
        let rb_gen1 = readback.generation();
        assert_eq!(rb_gen1, 1);

        // Smaller write reuses both buffers without reallocation.
        let payload2: Vec<u8> = (100u32..108).flat_map(u32::to_le_bytes).collect();
        storage.write(&device, &queue, &payload2).unwrap();
        assert_eq!(storage.generation(), gen1);

        let encoder = device.create_command_encoder(&Default::default());
        let got2 = readback
            .copy_and_read(
                &device,
                &queue,
                encoder,
                storage.buffer().unwrap(),
                payload2.len() as u64,
                |b| Some(b.to_vec()),
            )
            .unwrap();
        assert_eq!(got2, payload2);
        assert_eq!(readback.generation(), rb_gen1);

        // Larger write grows geometrically and bumps generation.
        let payload3: Vec<u8> = (0u32..128).flat_map(u32::to_le_bytes).collect();
        storage.write(&device, &queue, &payload3).unwrap();
        assert_eq!(storage.generation(), gen1 + 1);
        assert!(storage.capacity() >= payload3.len() as u64);

        let encoder = device.create_command_encoder(&Default::default());
        let got3 = readback
            .copy_and_read(
                &device,
                &queue,
                encoder,
                storage.buffer().unwrap(),
                payload3.len() as u64,
                |b| Some(b.to_vec()),
            )
            .unwrap();
        assert_eq!(got3, payload3);
        assert_eq!(readback.generation(), rb_gen1 + 1);
    }
}

/// Compute commands on the process-wide hardware adapter.
#[derive(Clone, Copy)]
pub struct Compute {
    pub device: &'static wgpu::Device,
    pub queue: &'static wgpu::Queue,
}
impl Compute {
    pub fn hardware(require_f64: bool) -> Option<Self> {
        match compute_device() {
            ComputeDevice::Gpu {
                device,
                queue,
                has_f64,
            } if !require_f64 || *has_f64 => Some(Self { device, queue }),
            _ => None,
        }
    }
    pub fn storage(&self, size: u64) -> Option<wgpu::Buffer> {
        let size = size.max(4);
        if size
            > self
                .device
                .limits()
                .max_storage_buffer_binding_size
                .min(self.device.limits().max_buffer_size)
        {
            return None;
        }
        scoped(self.device, || {
            Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }))
        })
    }
    pub fn upload<T: bytemuck::Pod>(&self, data: &[T]) -> Option<wgpu::Buffer> {
        let bytes = bytemuck::cast_slice(data);
        let b = self.storage(bytes.len() as u64)?;
        if !bytes.is_empty() {
            self.queue.write_buffer(&b, 0, bytes);
        }
        Some(b)
    }
    pub fn pipelines<const N: usize>(
        &self,
        source: &str,
        entries: [&str; N],
    ) -> Option<[wgpu::ComputePipeline; N]> {
        scoped(self.device, || {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: None,
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            Some(entries.map(|entry| {
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        module: &module,
                        entry_point: Some(entry),
                        layout: None,
                        cache: None,
                        compilation_options: Default::default(),
                    })
            }))
        })
    }
    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&Default::default())
    }
    pub fn dispatch(
        &self,
        enc: &mut wgpu::CommandEncoder,
        p: &wgpu::ComputePipeline,
        buffers: &[(u32, &wgpu::Buffer)],
        grid: [u32; 3],
    ) {
        let group = self.bind(p, buffers);
        self.dispatch_bound(enc, p, &group, grid);
    }
    pub fn bind(
        &self,
        p: &wgpu::ComputePipeline,
        buffers: &[(u32, &wgpu::Buffer)],
    ) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &entries,
        })
    }
    pub fn dispatch_bound(
        &self,
        enc: &mut wgpu::CommandEncoder,
        p: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        grid: [u32; 3],
    ) {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(p);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
    }
}
