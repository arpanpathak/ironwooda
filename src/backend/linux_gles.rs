//! Hardware-agnostic Linux headless GPU compute backend over DRM, GBM, EGL, and GLES 3.1.
//!
//! Scans `/dev/dri/renderD128` through `renderD135` and resolves `libgbm.so.1`, `libEGL.so.1`,
//! and `libGLESv2.so.2` via `dlopen(3)`. Runs headlessly without X11 or Wayland across
//! ARM Mali (Panfrost/Panthor), Adreno (Freedreno), Raspberry Pi VideoCore VII, Intel Iris/Xe,
//! AMD RDNA, and NVIDIA GPUs on mainline Linux.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::ptr::{copy_nonoverlapping, null, null_mut};

use super::{BackendKind, DeviceInfo};
use crate::core::{Grid, Uniform};
use crate::error::GpuError;

const RTLD_NOW: c_int = 2;

const EGL_PLATFORM_GBM_KHR: c_uint = 0x31D7;
const EGL_OPENGL_ES_API: c_uint = 0x30A0;
const EGL_RENDERABLE_TYPE: c_int = 0x3040;
const EGL_OPENGL_ES3_BIT: c_int = 0x0040;
const EGL_CONTEXT_MAJOR_VERSION: c_int = 0x3098;
const EGL_CONTEXT_MINOR_VERSION: c_int = 0x30FB;
const EGL_NONE: c_int = 0x3038;

const GL_RENDERER: c_uint = 0x1F01;
const GL_VERSION: c_uint = 0x1F02;
const GL_COMPUTE_SHADER: c_uint = 0x91B9;
const GL_COMPILE_STATUS: c_uint = 0x8B81;
const GL_LINK_STATUS: c_uint = 0x8B82;
const GL_INFO_LOG_LENGTH: c_uint = 0x8B84;
const GL_SHADER_STORAGE_BUFFER: c_uint = 0x90D2;
const GL_DYNAMIC_DRAW: c_uint = 0x88E8;
const GL_MAP_READ_BIT: c_uint = 0x0001;
const GL_SHADER_STORAGE_BARRIER_BIT: c_uint = 0x0000_2000;
const GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS: c_uint = 0x90EB;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type FnGbmCreateDevice = unsafe extern "C" fn(c_int) -> *mut c_void;
type FnGbmDeviceDestroy = unsafe extern "C" fn(*mut c_void);
type FnEglGetPlatformDisplay =
    unsafe extern "C" fn(c_uint, *mut c_void, *const isize) -> *mut c_void;
type FnEglInitialize = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_int) -> c_uint;
type FnEglBindApi = unsafe extern "C" fn(c_uint) -> c_uint;
type FnEglChooseConfig =
    unsafe extern "C" fn(*mut c_void, *const c_int, *mut *mut c_void, c_int, *mut c_int) -> c_uint;
type FnEglCreateContext =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *const c_int) -> *mut c_void;
type FnEglMakeCurrent =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void) -> c_uint;
type FnEglDestroyContext = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_uint;
type FnEglTerminate = unsafe extern "C" fn(*mut c_void) -> c_uint;
type FnGlGetString = unsafe extern "C" fn(c_uint) -> *const c_char;
type FnGlGetIntegerv = unsafe extern "C" fn(c_uint, *mut c_int);
type FnGlCreateShader = unsafe extern "C" fn(c_uint) -> c_uint;
type FnGlShaderSource = unsafe extern "C" fn(c_uint, c_int, *const *const c_char, *const c_int);
type FnGlCompileShader = unsafe extern "C" fn(c_uint);
type FnGlGetShaderiv = unsafe extern "C" fn(c_uint, c_uint, *mut c_int);
type FnGlGetShaderInfoLog = unsafe extern "C" fn(c_uint, c_int, *mut c_int, *mut c_char);
type FnGlDeleteShader = unsafe extern "C" fn(c_uint);
type FnGlCreateProgram = unsafe extern "C" fn() -> c_uint;
type FnGlAttachShader = unsafe extern "C" fn(c_uint, c_uint);
type FnGlLinkProgram = unsafe extern "C" fn(c_uint);
type FnGlGetProgramiv = unsafe extern "C" fn(c_uint, c_uint, *mut c_int);
type FnGlGetProgramInfoLog = unsafe extern "C" fn(c_uint, c_int, *mut c_int, *mut c_char);
type FnGlDeleteProgram = unsafe extern "C" fn(c_uint);
type FnGlUseProgram = unsafe extern "C" fn(c_uint);
type FnGlGenBuffers = unsafe extern "C" fn(c_int, *mut c_uint);
type FnGlDeleteBuffers = unsafe extern "C" fn(c_int, *const c_uint);
type FnGlBindBuffer = unsafe extern "C" fn(c_uint, c_uint);
type FnGlBufferData = unsafe extern "C" fn(c_uint, isize, *const c_void, c_uint);
type FnGlBindBufferBase = unsafe extern "C" fn(c_uint, c_uint, c_uint);
type FnGlMapBufferRange = unsafe extern "C" fn(c_uint, isize, isize, c_uint) -> *mut c_void;
type FnGlUnmapBuffer = unsafe extern "C" fn(c_uint) -> u8;
type FnGlUniform1ui = unsafe extern "C" fn(c_int, c_uint);
type FnGlUniform1i = unsafe extern "C" fn(c_int, c_int);
type FnGlUniform1f = unsafe extern "C" fn(c_int, f32);
type FnGlDispatchCompute = unsafe extern "C" fn(c_uint, c_uint, c_uint);
type FnGlMemoryBarrier = unsafe extern "C" fn(c_uint);
type FnGlFinish = unsafe extern "C" fn();

/// Dynamically loaded function table for GBM, EGL, and OpenGL ES 3.1 compute entry points.
struct GlTable {
    lib_gbm: *mut c_void,
    lib_egl: *mut c_void,
    lib_gles: *mut c_void,
    gbm_create_device: FnGbmCreateDevice,
    gbm_device_destroy: FnGbmDeviceDestroy,
    egl_get_platform_display: FnEglGetPlatformDisplay,
    egl_initialize: FnEglInitialize,
    egl_bind_api: FnEglBindApi,
    egl_choose_config: FnEglChooseConfig,
    egl_create_context: FnEglCreateContext,
    egl_make_current: FnEglMakeCurrent,
    egl_destroy_context: FnEglDestroyContext,
    egl_terminate: FnEglTerminate,
    gl_get_string: FnGlGetString,
    gl_get_integerv: FnGlGetIntegerv,
    gl_create_shader: FnGlCreateShader,
    gl_shader_source: FnGlShaderSource,
    gl_compile_shader: FnGlCompileShader,
    gl_get_shaderiv: FnGlGetShaderiv,
    gl_get_shader_info_log: FnGlGetShaderInfoLog,
    gl_delete_shader: FnGlDeleteShader,
    gl_create_program: FnGlCreateProgram,
    gl_attach_shader: FnGlAttachShader,
    gl_link_program: FnGlLinkProgram,
    gl_get_programiv: FnGlGetProgramiv,
    gl_get_program_info_log: FnGlGetProgramInfoLog,
    gl_delete_program: FnGlDeleteProgram,
    gl_use_program: FnGlUseProgram,
    gl_gen_buffers: FnGlGenBuffers,
    gl_delete_buffers: FnGlDeleteBuffers,
    gl_bind_buffer: FnGlBindBuffer,
    gl_buffer_data: FnGlBufferData,
    gl_bind_buffer_base: FnGlBindBufferBase,
    gl_map_buffer_range: FnGlMapBufferRange,
    gl_unmap_buffer: FnGlUnmapBuffer,
    gl_uniform1ui: FnGlUniform1ui,
    gl_uniform1i: FnGlUniform1i,
    gl_uniform1f: FnGlUniform1f,
    gl_dispatch_compute: FnGlDispatchCompute,
    gl_memory_barrier: FnGlMemoryBarrier,
    gl_finish: FnGlFinish,
}

impl GlTable {
    fn load() -> Result<Self, GpuError> {
        let lib_gbm = open_shared_library("libgbm.so.1")?;
        let lib_egl = open_shared_library("libEGL.so.1")?;
        let lib_gles = open_shared_library("libGLESv2.so.2")?;

        // SAFETY: Every symbol name matches its standard C ABI signature in GBM/EGL/GLES 3.1.
        unsafe {
            Ok(Self {
                lib_gbm,
                lib_egl,
                lib_gles,
                gbm_create_device: load_symbol(lib_gbm, "gbm_create_device")?,
                gbm_device_destroy: load_symbol(lib_gbm, "gbm_device_destroy")?,
                egl_get_platform_display: load_symbol(lib_egl, "eglGetPlatformDisplay")?,
                egl_initialize: load_symbol(lib_egl, "eglInitialize")?,
                egl_bind_api: load_symbol(lib_egl, "eglBindAPI")?,
                egl_choose_config: load_symbol(lib_egl, "eglChooseConfig")?,
                egl_create_context: load_symbol(lib_egl, "eglCreateContext")?,
                egl_make_current: load_symbol(lib_egl, "eglMakeCurrent")?,
                egl_destroy_context: load_symbol(lib_egl, "eglDestroyContext")?,
                egl_terminate: load_symbol(lib_egl, "eglTerminate")?,
                gl_get_string: load_symbol(lib_gles, "glGetString")?,
                gl_get_integerv: load_symbol(lib_gles, "glGetIntegerv")?,
                gl_create_shader: load_symbol(lib_gles, "glCreateShader")?,
                gl_shader_source: load_symbol(lib_gles, "glShaderSource")?,
                gl_compile_shader: load_symbol(lib_gles, "glCompileShader")?,
                gl_get_shaderiv: load_symbol(lib_gles, "glGetShaderiv")?,
                gl_get_shader_info_log: load_symbol(lib_gles, "glGetShaderInfoLog")?,
                gl_delete_shader: load_symbol(lib_gles, "glDeleteShader")?,
                gl_create_program: load_symbol(lib_gles, "glCreateProgram")?,
                gl_attach_shader: load_symbol(lib_gles, "glAttachShader")?,
                gl_link_program: load_symbol(lib_gles, "glLinkProgram")?,
                gl_get_programiv: load_symbol(lib_gles, "glGetProgramiv")?,
                gl_get_program_info_log: load_symbol(lib_gles, "glGetProgramInfoLog")?,
                gl_delete_program: load_symbol(lib_gles, "glDeleteProgram")?,
                gl_use_program: load_symbol(lib_gles, "glUseProgram")?,
                gl_gen_buffers: load_symbol(lib_gles, "glGenBuffers")?,
                gl_delete_buffers: load_symbol(lib_gles, "glDeleteBuffers")?,
                gl_bind_buffer: load_symbol(lib_gles, "glBindBuffer")?,
                gl_buffer_data: load_symbol(lib_gles, "glBufferData")?,
                gl_bind_buffer_base: load_symbol(lib_gles, "glBindBufferBase")?,
                gl_map_buffer_range: load_symbol(lib_gles, "glMapBufferRange")?,
                gl_unmap_buffer: load_symbol(lib_gles, "glUnmapBuffer")?,
                gl_uniform1ui: load_symbol(lib_gles, "glUniform1ui")?,
                gl_uniform1i: load_symbol(lib_gles, "glUniform1i")?,
                gl_uniform1f: load_symbol(lib_gles, "glUniform1f")?,
                gl_dispatch_compute: load_symbol(lib_gles, "glDispatchCompute")?,
                gl_memory_barrier: load_symbol(lib_gles, "glMemoryBarrier")?,
                gl_finish: load_symbol(lib_gles, "glFinish")?,
            })
        }
    }
}

impl Drop for GlTable {
    fn drop(&mut self) {
        // SAFETY: Library handles were obtained from `dlopen` and are closed once in reverse order.
        unsafe {
            let _ = dlclose(self.lib_gles);
            let _ = dlclose(self.lib_egl);
            let _ = dlclose(self.lib_gbm);
        }
    }
}

/// Headless Linux DRM/GBM/EGL/GLES 3.1 compute device with deterministic RAII teardown.
pub(crate) struct LinuxGlesBackend {
    _render_file: File,
    gbm_device: *mut c_void,
    egl_display: *mut c_void,
    egl_context: *mut c_void,
    table: GlTable,
    info: DeviceInfo,
}

impl LinuxGlesBackend {
    /// Scans `/dev/dri/renderD128` through `renderD135` and opens the first compute-capable node.
    pub(crate) fn open_auto() -> Result<Self, GpuError> {
        let mut last_error = GpuError::Runtime("no /dev/dri/renderD* node found".into());
        for minor in 128..136 {
            let node_path = format!("/dev/dri/renderD{minor}");
            match Self::open_path(&node_path) {
                Ok(device) => return Ok(device),
                Err(error) => last_error = error,
            }
        }
        Err(last_error)
    }

    /// Opens an explicit DRM render node and initializes a headless GLES 3.1 compute context.
    pub(crate) fn open_path(node_path: &str) -> Result<Self, GpuError> {
        let render_file = OpenOptions::new().read(true).write(true).open(node_path)?;
        let table = GlTable::load()?;

        // SAFETY: `render_file` owns a live DRM render fd for the full lifetime of `Self`.
        let gbm_device = unsafe { (table.gbm_create_device)(render_file.as_raw_fd()) };
        if gbm_device.is_null() {
            return Err(GpuError::Runtime(format!(
                "gbm_create_device failed on {node_path}"
            )));
        }

        let (egl_display, egl_context) = match init_headless_egl(&table, gbm_device) {
            Ok(handles) => handles,
            Err(error) => {
                // SAFETY: `gbm_device` is non-null and not yet owned by `Self`.
                unsafe { (table.gbm_device_destroy)(gbm_device) };
                return Err(error);
            }
        };

        let info = query_device_info(&table);
        Ok(Self {
            _render_file: render_file,
            gbm_device,
            egl_display,
            egl_context,
            table,
            info,
        })
    }

    pub(crate) fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub(crate) fn alloc_bytes(&self, initial_bytes: &[u8]) -> Result<u32, GpuError> {
        let mut buffer_id = 0;
        // SAFETY: EGL compute context is current; `initial_bytes` is valid for its length.
        unsafe {
            (self.table.gl_gen_buffers)(1, &mut buffer_id);
            (self.table.gl_bind_buffer)(GL_SHADER_STORAGE_BUFFER, buffer_id);
            (self.table.gl_buffer_data)(
                GL_SHADER_STORAGE_BUFFER,
                initial_bytes.len() as isize,
                initial_bytes.as_ptr() as *const c_void,
                GL_DYNAMIC_DRAW,
            );
        }
        Ok(buffer_id)
    }

    pub(crate) fn alloc_zeroed(&self, byte_length: usize) -> Result<u32, GpuError> {
        let mut buffer_id = 0;
        // SAFETY: Passing NULL allocates GPU storage of `byte_length` bytes.
        unsafe {
            (self.table.gl_gen_buffers)(1, &mut buffer_id);
            (self.table.gl_bind_buffer)(GL_SHADER_STORAGE_BUFFER, buffer_id);
            (self.table.gl_buffer_data)(
                GL_SHADER_STORAGE_BUFFER,
                byte_length as isize,
                null(),
                GL_DYNAMIC_DRAW,
            );
        }
        Ok(buffer_id)
    }

    pub(crate) fn read_bytes(&self, buffer_id: u32, byte_length: usize) -> Result<Vec<u8>, GpuError> {
        // SAFETY: `buffer_id` is a live SSBO created by this context with at least `byte_length` bytes.
        unsafe {
            (self.table.gl_bind_buffer)(GL_SHADER_STORAGE_BUFFER, buffer_id);
            let mapped_ptr = (self.table.gl_map_buffer_range)(
                GL_SHADER_STORAGE_BUFFER,
                0,
                byte_length as isize,
                GL_MAP_READ_BIT,
            );
            if mapped_ptr.is_null() {
                return Err(GpuError::Runtime(
                    "glMapBufferRange returned null while reading GPU buffer".into(),
                ));
            }
            let mut output = Vec::<u8>::with_capacity(byte_length);
            copy_nonoverlapping(mapped_ptr as *const u8, output.as_mut_ptr(), byte_length);
            output.set_len(byte_length);
            let _ = (self.table.gl_unmap_buffer)(GL_SHADER_STORAGE_BUFFER);
            Ok(output)
        }
    }

    pub(crate) fn drop_buffer(&self, buffer_id: u32) {
        // SAFETY: `buffer_id` is exclusively owned by the dropping buffer and deleted once.
        unsafe {
            (self.table.gl_delete_buffers)(1, &buffer_id);
        }
    }

    pub(crate) fn compile_glsl(&self, shader_source: &str) -> Result<u32, GpuError> {
        let shader_id = compile_compute_stage(&self.table, shader_source)?;
        link_compute_program(&self.table, shader_id)
    }

    pub(crate) fn drop_program(&self, program_id: u32) {
        // SAFETY: `program_id` is exclusively owned by the dropping kernel.
        unsafe {
            (self.table.gl_delete_program)(program_id);
        }
    }

    pub(crate) fn dispatch(
        &self,
        program_id: u32,
        grid: Grid,
        buffer_ids: &[u32],
        uniforms: &[Uniform],
    ) {
        // SAFETY: `program_id` and all `buffer_ids` belong to this live compute context.
        unsafe {
            (self.table.gl_use_program)(program_id);
            for (slot, &buffer_id) in buffer_ids.iter().enumerate() {
                (self.table.gl_bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, slot as c_uint, buffer_id);
            }
            for (location, &uniform) in uniforms.iter().enumerate() {
                match uniform {
                    Uniform::U32(value) => (self.table.gl_uniform1ui)(location as c_int, value),
                    Uniform::I32(value) => (self.table.gl_uniform1i)(location as c_int, value),
                    Uniform::F32(value) => (self.table.gl_uniform1f)(location as c_int, value),
                }
            }
            (self.table.gl_dispatch_compute)(grid.blocks.x, grid.blocks.y, grid.blocks.z);
            (self.table.gl_memory_barrier)(GL_SHADER_STORAGE_BARRIER_BIT);
        }
    }

    pub(crate) fn sync(&self) {
        // SAFETY: Active EGL compute context is current.
        unsafe {
            (self.table.gl_finish)();
        }
    }
}

impl Drop for LinuxGlesBackend {
    fn drop(&mut self) {
        // SAFETY: Teardown order strictly reverses initialization before `table` unloads dylibs.
        unsafe {
            let _ = (self.table.egl_make_current)(
                self.egl_display,
                null_mut(),
                null_mut(),
                null_mut(),
            );
            let _ = (self.table.egl_destroy_context)(self.egl_display, self.egl_context);
            let _ = (self.table.egl_terminate)(self.egl_display);
            (self.table.gbm_device_destroy)(self.gbm_device);
        }
    }
}

fn open_shared_library(soname: &str) -> Result<*mut c_void, GpuError> {
    let c_soname = CString::new(soname)
        .map_err(|_| GpuError::Runtime(format!("invalid library name: {soname}")))?;
    // SAFETY: `c_soname` is a valid NUL-terminated library soname.
    let handle = unsafe { dlopen(c_soname.as_ptr(), RTLD_NOW) };
    if handle.is_null() {
        return Err(GpuError::Runtime(format!("failed to load {soname}")));
    }
    Ok(handle)
}

unsafe fn load_symbol<FnPtr>(library: *mut c_void, symbol_name: &str) -> Result<FnPtr, GpuError> {
    let c_symbol = CString::new(symbol_name)
        .map_err(|_| GpuError::Runtime(format!("invalid symbol name: {symbol_name}")))?;
    // SAFETY: Caller passes a valid `dlopen` handle and matching C ABI function pointer type.
    let address = unsafe { dlsym(library, c_symbol.as_ptr()) };
    if address.is_null() {
        return Err(GpuError::Runtime(format!("missing symbol {symbol_name}")));
    }
    // SAFETY: `FnPtr` is an `extern "C"` function pointer with the same size as `*mut c_void`.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, FnPtr>(&address) })
}

fn init_headless_egl(
    table: &GlTable,
    gbm_device: *mut c_void,
) -> Result<(*mut c_void, *mut c_void), GpuError> {
    // SAFETY: `gbm_device` is a valid GBM device pointer created from a live DRM render fd.
    let egl_display =
        unsafe { (table.egl_get_platform_display)(EGL_PLATFORM_GBM_KHR, gbm_device, null()) };
    if egl_display.is_null() {
        return Err(GpuError::Runtime("eglGetPlatformDisplay failed".into()));
    }

    let mut major = 0;
    let mut minor = 0;
    if unsafe { (table.egl_initialize)(egl_display, &mut major, &mut minor) } == 0 {
        return Err(GpuError::Runtime("eglInitialize failed".into()));
    }

    match create_gles31_context(table, egl_display) {
        Ok(egl_context) => Ok((egl_display, egl_context)),
        Err(error) => {
            unsafe { (table.egl_terminate)(egl_display) };
            Err(error)
        }
    }
}

fn create_gles31_context(table: &GlTable, egl_display: *mut c_void) -> Result<*mut c_void, GpuError> {
    // SAFETY: `egl_display` is initialized and live.
    if unsafe { (table.egl_bind_api)(EGL_OPENGL_ES_API) } == 0 {
        return Err(GpuError::Runtime("eglBindAPI(GLES) failed".into()));
    }

    let config_attribs = [EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE];
    let mut config: *mut c_void = null_mut();
    let mut config_count = 0;
    let chose_config = unsafe {
        (table.egl_choose_config)(
            egl_display,
            config_attribs.as_ptr(),
            &mut config,
            1,
            &mut config_count,
        )
    };
    if chose_config == 0 || config_count == 0 {
        return Err(GpuError::Runtime("eglChooseConfig failed".into()));
    }

    let context_attribs = [
        EGL_CONTEXT_MAJOR_VERSION,
        3,
        EGL_CONTEXT_MINOR_VERSION,
        1,
        EGL_NONE,
    ];
    let egl_context = unsafe {
        (table.egl_create_context)(egl_display, config, null_mut(), context_attribs.as_ptr())
    };
    if egl_context.is_null() {
        return Err(GpuError::Runtime(
            "eglCreateContext(GLES 3.1 compute) failed".into(),
        ));
    }

    if unsafe { (table.egl_make_current)(egl_display, null_mut(), null_mut(), egl_context) } == 0 {
        unsafe { (table.egl_destroy_context)(egl_display, egl_context) };
        return Err(GpuError::Runtime("eglMakeCurrent failed".into()));
    }
    Ok(egl_context)
}

fn query_device_info(table: &GlTable) -> DeviceInfo {
    // SAFETY: Active GLES 3.1 compute context is current on this thread.
    let name = unsafe { c_string_or_unknown((table.gl_get_string)(GL_RENDERER)) };
    let driver = unsafe { c_string_or_unknown((table.gl_get_string)(GL_VERSION)) };
    let mut max_invocations = 0;
    unsafe { (table.gl_get_integerv)(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &mut max_invocations) };

    DeviceInfo {
        backend: BackendKind::LinuxGles,
        warp_size: infer_warp_width(&name),
        name,
        driver,
        max_threads_per_group: max_invocations.max(64) as u32,
    }
}

fn compile_compute_stage(table: &GlTable, shader_source: &str) -> Result<u32, GpuError> {
    let c_source = CString::new(shader_source)
        .map_err(|_| GpuError::ShaderCompile("shader source contains interior NUL".into()))?;
    let source_ptr = c_source.as_ptr();

    // SAFETY: Active compute context is current; shader is deleted if compilation fails.
    unsafe {
        let shader_id = (table.gl_create_shader)(GL_COMPUTE_SHADER);
        (table.gl_shader_source)(shader_id, 1, &source_ptr, null());
        (table.gl_compile_shader)(shader_id);

        let mut status = 0;
        (table.gl_get_shaderiv)(shader_id, GL_COMPILE_STATUS, &mut status);
        if status == 0 {
            let log = read_shader_log(table, shader_id);
            (table.gl_delete_shader)(shader_id);
            return Err(GpuError::ShaderCompile(log));
        }
        Ok(shader_id)
    }
}

fn link_compute_program(table: &GlTable, shader_id: u32) -> Result<u32, GpuError> {
    // SAFETY: `shader_id` is a compiled compute shader; detached and deleted after linking.
    unsafe {
        let program_id = (table.gl_create_program)();
        (table.gl_attach_shader)(program_id, shader_id);
        (table.gl_link_program)(program_id);
        (table.gl_delete_shader)(shader_id);

        let mut status = 0;
        (table.gl_get_programiv)(program_id, GL_LINK_STATUS, &mut status);
        if status == 0 {
            let log = read_program_log(table, program_id);
            (table.gl_delete_program)(program_id);
            return Err(GpuError::ShaderCompile(log));
        }
        Ok(program_id)
    }
}

unsafe fn read_shader_log(table: &GlTable, shader_id: u32) -> String {
    let mut log_length = 0;
    unsafe { (table.gl_get_shaderiv)(shader_id, GL_INFO_LOG_LENGTH, &mut log_length) };
    let mut buffer = vec![0u8; log_length.max(1) as usize];
    unsafe {
        (table.gl_get_shader_info_log)(
            shader_id,
            buffer.len() as c_int,
            null_mut(),
            buffer.as_mut_ptr() as *mut c_char,
        );
    }
    String::from_utf8_lossy(&buffer).trim().to_string()
}

unsafe fn read_program_log(table: &GlTable, program_id: u32) -> String {
    let mut log_length = 0;
    unsafe { (table.gl_get_programiv)(program_id, GL_INFO_LOG_LENGTH, &mut log_length) };
    let mut buffer = vec![0u8; log_length.max(1) as usize];
    unsafe {
        (table.gl_get_program_info_log)(
            program_id,
            buffer.len() as c_int,
            null_mut(),
            buffer.as_mut_ptr() as *mut c_char,
        );
    }
    String::from_utf8_lossy(&buffer).trim().to_string()
}

fn infer_warp_width(renderer_name: &str) -> u32 {
    let lowered = renderer_name.to_ascii_lowercase();
    if lowered.contains("mali-g52")
        || lowered.contains("mali-g31")
        || lowered.contains("mali-g72")
        || lowered.contains("mali-g76")
    {
        return 8;
    }
    if lowered.contains("mali-g") || lowered.contains("immortalis") {
        return 16;
    }
    if lowered.contains("amd") || lowered.contains("radeon") {
        return 64;
    }
    32
}

unsafe fn c_string_or_unknown(raw_ptr: *const c_char) -> String {
    if raw_ptr.is_null() {
        return String::from("unknown");
    }
    // SAFETY: `glGetString` returns a static NUL-terminated ASCII string.
    unsafe { CStr::from_ptr(raw_ptr) }
        .to_string_lossy()
        .into_owned()
}
