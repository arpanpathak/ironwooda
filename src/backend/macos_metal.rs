//! Native macOS Apple Metal 3 compute backend via Objective-C runtime FFI.
//!
//! Dynamically resolves `Metal.framework`, `Foundation.framework`, and `libobjc.A.dylib`
//! via `dlopen(3)` to execute compute kernels on Apple Silicon and Intel GPUs.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::mem::transmute;
use std::ptr::{copy_nonoverlapping, null_mut};

use super::{BackendKind, DeviceInfo};
use crate::core::{Grid, Uniform};
use crate::error::GpuError;

const RTLD_NOW: c_int = 2;
const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;

type ObjcId = *mut c_void;
type ObjcSel = *mut c_void;
type ObjcClass = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct MetalSize {
    width: usize,
    height: usize,
    depth: usize,
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnCreateSystemDevice = unsafe extern "C" fn() -> ObjcId;
type FnObjcGetClass = unsafe extern "C" fn(*const c_char) -> ObjcClass;
type FnSelRegisterName = unsafe extern "C" fn(*const c_char) -> ObjcSel;

/// Minimal dynamic Objective-C runtime bridge for calling Metal framework methods.
struct ObjcRuntime {
    lib_objc: *mut c_void,
    lib_metal: *mut c_void,
    lib_foundation: *mut c_void,
    msg_send_ptr: *mut c_void,
    objc_get_class: FnObjcGetClass,
    sel_register_name: FnSelRegisterName,
    create_system_device: FnCreateSystemDevice,
}

impl ObjcRuntime {
    fn load() -> Result<Self, GpuError> {
        let lib_objc = open_dylib("/usr/lib/libobjc.A.dylib")?;
        let lib_foundation =
            open_dylib("/System/Library/Frameworks/Foundation.framework/Foundation")?;
        let lib_metal = open_dylib("/System/Library/Frameworks/Metal.framework/Metal")?;

        // SAFETY: Standard macOS system frameworks and Objective-C runtime symbols.
        unsafe {
            Ok(Self {
                lib_objc,
                lib_metal,
                lib_foundation,
                msg_send_ptr: resolve_symbol(lib_objc, "objc_msgSend")?,
                objc_get_class: transmute(resolve_symbol(lib_objc, "objc_getClass")?),
                sel_register_name: transmute(resolve_symbol(lib_objc, "sel_registerName")?),
                create_system_device: transmute(resolve_symbol(
                    lib_metal,
                    "MTLCreateSystemDefaultDevice",
                )?),
            })
        }
    }

    fn selector(&self, name: &str) -> ObjcSel {
        let c_name = CString::new(name).unwrap_or_default();
        // SAFETY: `c_name` is a valid NUL-terminated Objective-C selector name.
        unsafe { (self.sel_register_name)(c_name.as_ptr()) }
    }

    fn class(&self, name: &str) -> ObjcClass {
        let c_name = CString::new(name).unwrap_or_default();
        // SAFETY: `c_name` is a valid NUL-terminated Objective-C class name.
        unsafe { (self.objc_get_class)(c_name.as_ptr()) }
    }

    unsafe fn call_id(&self, target: ObjcId, selector_name: &str) -> ObjcId {
        let func: unsafe extern "C" fn(ObjcId, ObjcSel) -> ObjcId =
            unsafe { transmute(self.msg_send_ptr) };
        unsafe { func(target, self.selector(selector_name)) }
    }

    unsafe fn call_void(&self, target: ObjcId, selector_name: &str) {
        let func: unsafe extern "C" fn(ObjcId, ObjcSel) = unsafe { transmute(self.msg_send_ptr) };
        unsafe { func(target, self.selector(selector_name)) }
    }

    unsafe fn call_ptr(&self, target: ObjcId, selector_name: &str, arg: *const c_void) -> ObjcId {
        let func: unsafe extern "C" fn(ObjcId, ObjcSel, *const c_void) -> ObjcId =
            unsafe { transmute(self.msg_send_ptr) };
        unsafe { func(target, self.selector(selector_name), arg) }
    }

    unsafe fn ns_string(&self, text: &str) -> ObjcId {
        let c_text = CString::new(text).unwrap_or_default();
        let class_ref = self.class("NSString");
        unsafe {
            self.call_ptr(
                class_ref,
                "stringWithUTF8String:",
                c_text.as_ptr() as *const c_void,
            )
        }
    }

    unsafe fn ns_string_to_rust(&self, ns_str: ObjcId) -> String {
        if ns_str.is_null() {
            return String::new();
        }
        let func: unsafe extern "C" fn(ObjcId, ObjcSel) -> *const c_char =
            unsafe { transmute(self.msg_send_ptr) };
        let utf8_ptr = unsafe { func(ns_str, self.selector("UTF8String")) };
        if utf8_ptr.is_null() {
            return String::new();
        }
        // SAFETY: `UTF8String` returns a valid NUL-terminated UTF-8 string.
        unsafe { CStr::from_ptr(utf8_ptr) }
            .to_string_lossy()
            .into_owned()
    }

    unsafe fn format_ns_error(&self, error_obj: ObjcId, fallback: &str) -> String {
        if error_obj.is_null() {
            return fallback.to_string();
        }
        let description = unsafe { self.call_id(error_obj, "localizedDescription") };
        unsafe { self.ns_string_to_rust(description) }
    }

    unsafe fn release(&self, object: ObjcId) {
        if !object.is_null() {
            unsafe { self.call_void(object, "release") };
        }
    }

    unsafe fn push_autorelease_pool(&self) -> ObjcId {
        let pool_class = self.class("NSAutoreleasePool");
        let allocated = unsafe { self.call_id(pool_class, "alloc") };
        unsafe { self.call_id(allocated, "init") }
    }

    unsafe fn drain_autorelease_pool(&self, pool: ObjcId) {
        unsafe { self.call_void(pool, "drain") };
    }
}

impl Drop for ObjcRuntime {
    fn drop(&mut self) {
        // SAFETY: System dylib handles were opened with `dlopen` and closed once on teardown.
        unsafe {
            let _ = dlclose(self.lib_metal);
            let _ = dlclose(self.lib_foundation);
            let _ = dlclose(self.lib_objc);
        }
    }
}

/// Native macOS Metal 3 compute backend.
pub(crate) struct MetalBackend {
    runtime: ObjcRuntime,
    metal_device: ObjcId,
    command_queue: ObjcId,
    info: DeviceInfo,
}

impl MetalBackend {
    /// Opens the system default Metal GPU device and creates its command queue.
    pub(crate) fn open() -> Result<Self, GpuError> {
        let runtime = ObjcRuntime::load()?;
        // SAFETY: Objective-C runtime and Metal framework are loaded above.
        unsafe {
            let pool = runtime.push_autorelease_pool();
            let metal_device = (runtime.create_system_device)();
            if metal_device.is_null() {
                runtime.drain_autorelease_pool(pool);
                return Err(GpuError::Runtime(
                    "MTLCreateSystemDefaultDevice returned null".into(),
                ));
            }

            let command_queue = runtime.call_id(metal_device, "newCommandQueue");
            if command_queue.is_null() {
                runtime.release(metal_device);
                runtime.drain_autorelease_pool(pool);
                return Err(GpuError::Runtime("Metal newCommandQueue failed".into()));
            }

            let device_name =
                runtime.ns_string_to_rust(runtime.call_id(metal_device, "name"));
            runtime.drain_autorelease_pool(pool);

            let info = DeviceInfo {
                backend: BackendKind::MacosMetal,
                name: if device_name.is_empty() {
                    "Apple Metal GPU".to_string()
                } else {
                    device_name
                },
                driver: "Apple Metal 3 (Objective-C FFI)".to_string(),
                max_threads_per_group: 1024,
                warp_size: 32,
            };

            Ok(Self {
                runtime,
                metal_device,
                command_queue,
                info,
            })
        }
    }

    pub(crate) fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub(crate) fn alloc_bytes(&self, initial_bytes: &[u8]) -> Result<ObjcId, GpuError> {
        let selector = self.runtime.selector("newBufferWithBytes:length:options:");
        // SAFETY: `metal_device` is live; `initial_bytes` is valid for its full byte length.
        let buffer_handle = unsafe {
            let func: unsafe extern "C" fn(
                ObjcId,
                ObjcSel,
                *const c_void,
                usize,
                usize,
            ) -> ObjcId = transmute(self.runtime.msg_send_ptr);
            func(
                self.metal_device,
                selector,
                initial_bytes.as_ptr() as *const c_void,
                initial_bytes.len(),
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        };
        if buffer_handle.is_null() {
            return Err(GpuError::Runtime("Metal buffer allocation failed".into()));
        }
        Ok(buffer_handle)
    }

    pub(crate) fn alloc_zeroed(&self, byte_length: usize) -> Result<ObjcId, GpuError> {
        let selector = self.runtime.selector("newBufferWithLength:options:");
        // SAFETY: `metal_device` is live; Metal zero-initializes shared storage buffers.
        let buffer_handle = unsafe {
            let func: unsafe extern "C" fn(ObjcId, ObjcSel, usize, usize) -> ObjcId =
                transmute(self.runtime.msg_send_ptr);
            func(
                self.metal_device,
                selector,
                byte_length,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        };
        if buffer_handle.is_null() {
            return Err(GpuError::Runtime(
                "Metal zeroed buffer allocation failed".into(),
            ));
        }
        Ok(buffer_handle)
    }

    pub(crate) fn read_bytes(
        &self,
        buffer_handle: ObjcId,
        byte_length: usize,
    ) -> Result<Vec<u8>, GpuError> {
        // SAFETY: `buffer_handle` is a live shared Metal buffer of at least `byte_length` bytes.
        unsafe {
            let contents_ptr = self.runtime.call_id(buffer_handle, "contents");
            if contents_ptr.is_null() {
                return Err(GpuError::Runtime(
                    "Metal buffer contents pointer was null".into(),
                ));
            }
            let mut output = Vec::<u8>::with_capacity(byte_length);
            copy_nonoverlapping(contents_ptr as *const u8, output.as_mut_ptr(), byte_length);
            output.set_len(byte_length);
            Ok(output)
        }
    }

    pub(crate) fn drop_buffer(&self, buffer_handle: ObjcId) {
        // SAFETY: `buffer_handle` was allocated with +1 retain count.
        unsafe { self.runtime.release(buffer_handle) };
    }

    pub(crate) fn compile_msl(&self, shader_source: &str) -> Result<ObjcId, GpuError> {
        // SAFETY: Compiles MSL source into an `MTLComputePipelineState` inside an autorelease pool.
        unsafe {
            let pool = self.runtime.push_autorelease_pool();
            let result = self.compile_pipeline_inner(shader_source);
            self.runtime.drain_autorelease_pool(pool);
            result
        }
    }

    pub(crate) fn drop_pipeline(&self, pipeline_state: ObjcId) {
        // SAFETY: `pipeline_state` was returned with +1 retain count.
        unsafe { self.runtime.release(pipeline_state) };
    }

    pub(crate) fn dispatch(
        &self,
        pipeline_state: ObjcId,
        grid: Grid,
        workgroup_size: (u32, u32, u32),
        buffer_handles: &[ObjcId],
        uniforms: &[Uniform],
    ) -> Result<(), GpuError> {
        // SAFETY: Encodes one Metal compute command buffer and waits synchronously for completion.
        unsafe {
            let pool = self.runtime.push_autorelease_pool();
            let result = self.encode_and_commit_pass(
                pipeline_state,
                grid,
                workgroup_size,
                buffer_handles,
                uniforms,
            );
            self.runtime.drain_autorelease_pool(pool);
            result
        }
    }

    unsafe fn compile_pipeline_inner(&self, shader_source: &str) -> Result<ObjcId, GpuError> {
        let ns_source = unsafe { self.runtime.ns_string(shader_source) };
        let mut compile_error: ObjcId = null_mut();
        let make_library: unsafe extern "C" fn(
            ObjcId,
            ObjcSel,
            ObjcId,
            ObjcId,
            *mut ObjcId,
        ) -> ObjcId = unsafe { transmute(self.runtime.msg_send_ptr) };

        let library = unsafe {
            make_library(
                self.metal_device,
                self.runtime.selector("newLibraryWithSource:options:error:"),
                ns_source,
                null_mut(),
                &mut compile_error,
            )
        };
        if library.is_null() {
            let log = unsafe {
                self.runtime
                    .format_ns_error(compile_error, "unknown Metal shader compile error")
            };
            return Err(GpuError::ShaderCompile(log));
        }

        let entry_name = unsafe { self.runtime.ns_string("iron_main") };
        let function = unsafe { self.runtime.call_ptr(library, "newFunctionWithName:", entry_name) };
        unsafe { self.runtime.release(library) };
        if function.is_null() {
            return Err(GpuError::ShaderCompile(
                "Metal library is missing entry point `iron_main`".into(),
            ));
        }

        let mut link_error: ObjcId = null_mut();
        let make_pipeline: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, *mut ObjcId) -> ObjcId =
            unsafe { transmute(self.runtime.msg_send_ptr) };
        let pipeline_state = unsafe {
            make_pipeline(
                self.metal_device,
                self.runtime
                    .selector("newComputePipelineStateWithFunction:error:"),
                function,
                &mut link_error,
            )
        };
        unsafe { self.runtime.release(function) };
        if pipeline_state.is_null() {
            let log = unsafe {
                self.runtime
                    .format_ns_error(link_error, "Metal compute pipeline creation failed")
            };
            return Err(GpuError::ShaderCompile(log));
        }
        Ok(pipeline_state)
    }

    unsafe fn encode_and_commit_pass(
        &self,
        pipeline_state: ObjcId,
        grid: Grid,
        workgroup_size: (u32, u32, u32),
        buffer_handles: &[ObjcId],
        uniforms: &[Uniform],
    ) -> Result<(), GpuError> {
        let command_buffer = unsafe { self.runtime.call_id(self.command_queue, "commandBuffer") };
        if command_buffer.is_null() {
            return Err(GpuError::Runtime("Metal commandBuffer failed".into()));
        }

        let encoder = unsafe { self.runtime.call_id(command_buffer, "computeCommandEncoder") };
        if encoder.is_null() {
            return Err(GpuError::Runtime("Metal computeCommandEncoder failed".into()));
        }

        unsafe {
            self.bind_pipeline_and_args(encoder, pipeline_state, buffer_handles, uniforms);
            self.dispatch_threadgroups(encoder, grid, workgroup_size);
            self.runtime.call_void(encoder, "endEncoding");
            self.runtime.call_void(command_buffer, "commit");
            self.runtime.call_void(command_buffer, "waitUntilCompleted");
        }
        Ok(())
    }

    unsafe fn bind_pipeline_and_args(
        &self,
        encoder: ObjcId,
        pipeline_state: ObjcId,
        buffer_handles: &[ObjcId],
        uniforms: &[Uniform],
    ) {
        let set_pipeline: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId) =
            unsafe { transmute(self.runtime.msg_send_ptr) };
        unsafe {
            set_pipeline(
                encoder,
                self.runtime.selector("setComputePipelineState:"),
                pipeline_state,
            );
        }

        let set_buffer: unsafe extern "C" fn(ObjcId, ObjcSel, ObjcId, usize, usize) =
            unsafe { transmute(self.runtime.msg_send_ptr) };
        let set_buffer_sel = self.runtime.selector("setBuffer:offset:atIndex:");
        for (slot, &buffer_handle) in buffer_handles.iter().enumerate() {
            unsafe { set_buffer(encoder, set_buffer_sel, buffer_handle, 0, slot) };
        }

        if uniforms.is_empty() {
            return;
        }
        let mut packed_bytes = Vec::with_capacity(uniforms.len() * 4);
        for &uniform in uniforms {
            uniform.write_bytes(&mut packed_bytes);
        }
        let set_bytes: unsafe extern "C" fn(ObjcId, ObjcSel, *const c_void, usize, usize) =
            unsafe { transmute(self.runtime.msg_send_ptr) };
        unsafe {
            set_bytes(
                encoder,
                self.runtime.selector("setBytes:length:atIndex:"),
                packed_bytes.as_ptr() as *const c_void,
                packed_bytes.len(),
                buffer_handles.len(),
            );
        }
    }

    unsafe fn dispatch_threadgroups(
        &self,
        encoder: ObjcId,
        grid: Grid,
        workgroup_size: (u32, u32, u32),
    ) {
        let threadgroups_per_grid = MetalSize {
            width: grid.blocks.x as usize,
            height: grid.blocks.y as usize,
            depth: grid.blocks.z as usize,
        };
        let threads_per_threadgroup = MetalSize {
            width: workgroup_size.0 as usize,
            height: workgroup_size.1 as usize,
            depth: workgroup_size.2 as usize,
        };
        let dispatch_fn: unsafe extern "C" fn(ObjcId, ObjcSel, MetalSize, MetalSize) =
            unsafe { transmute(self.runtime.msg_send_ptr) };
        unsafe {
            dispatch_fn(
                encoder,
                self.runtime
                    .selector("dispatchThreadgroups:threadsPerThreadgroup:"),
                threadgroups_per_grid,
                threads_per_threadgroup,
            );
        }
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        // SAFETY: Release Metal queue and device before `runtime` unloads frameworks.
        unsafe {
            self.runtime.release(self.command_queue);
            self.runtime.release(self.metal_device);
        }
    }
}

fn open_dylib(dylib_path: &str) -> Result<*mut c_void, GpuError> {
    let c_path = CString::new(dylib_path)
        .map_err(|_| GpuError::Runtime(format!("invalid dylib path: {dylib_path}")))?;
    // SAFETY: `c_path` is a valid NUL-terminated filesystem path.
    let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
    if handle.is_null() {
        return Err(GpuError::Runtime(format!("failed to open {dylib_path}")));
    }
    Ok(handle)
}

unsafe fn resolve_symbol(library: *mut c_void, symbol_name: &str) -> Result<*mut c_void, GpuError> {
    let c_symbol = CString::new(symbol_name)
        .map_err(|_| GpuError::Runtime(format!("invalid symbol: {symbol_name}")))?;
    // SAFETY: `library` is a valid `dlopen` handle.
    let address = unsafe { dlsym(library, c_symbol.as_ptr()) };
    if address.is_null() {
        return Err(GpuError::Runtime(format!("missing symbol {symbol_name}")));
    }
    Ok(address)
}
