//! Backend shader code generation from [`KernelSpec`] and [`KernelBody`] to
//! [`ShaderLang::GlslEs31`] and [`ShaderLang::Metal3`].
//!
//! All target-specific syntax differences (SSBO bindings vs `[[buffer(N)]]`, GLSL uniforms
//! vs packed `IronUniforms`, coordinate built-ins) are isolated in this single module so the
//! rest of the crate operates exclusively on typed Rust algebraic sum types.

use std::fmt::Write as _;

use super::expr::ShaderLang;
use super::spec::{Access, CoordinateMode, KernelBody, KernelSpec};

/// Lowers `spec` into complete shader source for the requested [`ShaderLang`].
///
/// # Parameters
///
/// - `spec`: Portable [`KernelSpec`] containing bindings, uniforms, and [`KernelBody`].
/// - `lang`: Target [`ShaderLang`] (`GlslEs31` for Linux DRM/Mesa, `Metal3` for macOS).
pub fn emit_shader(spec: &KernelSpec, lang: ShaderLang) -> String {
    match lang {
        ShaderLang::GlslEs31 => emit_glsl(spec),
        ShaderLang::Metal3 => emit_msl(spec),
    }
}

/// Lowers `spec` into a complete GLSL 3.10 ES compute shader.
///
/// # Parameters
///
/// - `spec`: Portable [`KernelSpec`] to emit as `#version 310 es` compute GLSL.
pub fn emit_glsl(spec: &KernelSpec) -> String {
    let mut out = String::with_capacity(512);
    let (wx, wy, wz) = spec.workgroup_size;

    let _ = writeln!(out, "#version 310 es");
    let _ = writeln!(
        out,
        "layout(local_size_x = {wx}, local_size_y = {wy}, local_size_z = {wz}) in;"
    );

    for (slot, param) in spec.buffer_params.iter().enumerate() {
        let qualifier = match param.access {
            Access::Read => "readonly ",
            Access::Write => "writeonly ",
            Access::ReadWrite => "",
        };
        let ty = param.scalar.type_name(ShaderLang::GlslEs31);
        let name = &param.name;

        let _ = writeln!(
            out,
            "layout(std430, binding = {slot}) {qualifier}buffer Buffer_{slot} {{ {ty} {name}[]; }};"
        );
    }

    for (loc, uniform) in spec.uniform_params.iter().enumerate() {
        let ty = uniform.scalar.type_name(ShaderLang::GlslEs31);
        let _ = writeln!(out, "layout(location = {loc}) uniform {ty} {};", uniform.name);
    }

    out.push_str("void main() {\n");
    emit_coordinates(&mut out, &spec.coordinate_mode, "gl_GlobalInvocationID");
    emit_body(&mut out, &spec.body, &spec.coordinate_mode, ShaderLang::GlslEs31);
    out.push_str("}\n");

    out
}

/// Lowers `spec` into a complete Metal Shading Language (MSL) compute kernel.
///
/// # Parameters
///
/// - `spec`: Portable [`KernelSpec`] to emit as Apple Metal 3 compute source (`iron_main`).
pub fn emit_msl(spec: &KernelSpec) -> String {
    let mut out = String::with_capacity(512);

    out.push_str("#include <metal_stdlib>\nusing namespace metal;\n");

    if !spec.uniform_params.is_empty() {
        out.push_str("struct IronUniforms {\n");

        for uniform in &spec.uniform_params {
            let ty = uniform.scalar.type_name(ShaderLang::Metal3);
            let _ = writeln!(out, "    {ty} {};", uniform.name);
        }

        out.push_str("};\n");
    }

    out.push_str("kernel void iron_main(\n");

    for (slot, param) in spec.buffer_params.iter().enumerate() {
        let qualifier = match param.access {
            Access::Read => "device const ",
            Access::Write | Access::ReadWrite => "device ",
        };
        let ty = param.scalar.type_name(ShaderLang::Metal3);

        let _ = writeln!(out, "    {qualifier}{ty}* {} [[buffer({slot})]],", param.name);
    }

    if !spec.uniform_params.is_empty() {
        let uniform_slot = spec.buffer_params.len();
        let _ = writeln!(
            out,
            "    constant IronUniforms& iron_uniforms [[buffer({uniform_slot})]],",
        );
    }

    out.push_str("    uint3 global_id [[thread_position_in_grid]]) {\n");

    for uniform in &spec.uniform_params {
        let ty = uniform.scalar.type_name(ShaderLang::Metal3);
        let name = &uniform.name;
        let _ = writeln!(out, "    const {ty} {name} = iron_uniforms.{name};");
    }

    emit_coordinates(&mut out, &spec.coordinate_mode, "global_id");
    emit_body(&mut out, &spec.body, &spec.coordinate_mode, ShaderLang::Metal3);
    out.push_str("}\n");

    out
}

fn emit_coordinates(out: &mut String, mode: &CoordinateMode, builtin_vec: &str) {
    match mode {
        CoordinateMode::None => {}
        CoordinateMode::OneD(idx) => {
            let _ = writeln!(out, "    uint {idx} = {builtin_vec}.x;");
        }
        CoordinateMode::TwoD(col, row) => {
            let _ = writeln!(out, "    uint {col} = {builtin_vec}.x;");
            let _ = writeln!(out, "    uint {row} = {builtin_vec}.y;");
        }
    }
}

fn emit_body(out: &mut String, body: &KernelBody, coords: &CoordinateMode, lang: ShaderLang) {
    match body {
        KernelBody::Map1D { src, dst, len, var, expr } => {
            let idx = index_1d_name(coords);
            let rhs = expr.to_shader(lang);

            let _ = writeln!(out, "    if ({idx} < {len}) {{");
            let _ = writeln!(out, "        float {var} = {src}[{idx}];");
            let _ = writeln!(out, "        {dst}[{idx}] = {rhs};");
            let _ = writeln!(out, "    }}");
        }
        KernelBody::Zip1D { lhs, rhs, dst, len, vars: (a_var, b_var), expr } => {
            let idx = index_1d_name(coords);
            let val = expr.to_shader(lang);

            let _ = writeln!(out, "    if ({idx} < {len}) {{");
            let _ = writeln!(out, "        float {a_var} = {lhs}[{idx}];");
            let _ = writeln!(out, "        float {b_var} = {rhs}[{idx}];");
            let _ = writeln!(out, "        {dst}[{idx}] = {val};");
            let _ = writeln!(out, "    }}");
        }
        KernelBody::Tabulate1D { dst, len, var, expr } => {
            let idx = index_1d_name(coords);
            let val = expr.to_shader(lang);

            let _ = writeln!(out, "    if ({idx} < {len}) {{");
            let _ = writeln!(out, "        float {var} = float({idx});");
            let _ = writeln!(out, "        {dst}[{idx}] = {val};");
            let _ = writeln!(out, "    }}");
        }
        KernelBody::Tabulate2D { dst, m, n, vars: (row_var, col_var), expr } => {
            let (col_idx, row_idx) = index_2d_names(coords);
            let val = expr.to_shader(lang);

            let _ = writeln!(out, "    if ({row_idx} < {m} && {col_idx} < {n}) {{");
            let _ = writeln!(out, "        float {row_var} = float({row_idx});");
            let _ = writeln!(out, "        float {col_var} = float({col_idx});");
            let _ = writeln!(out, "        {dst}[{row_idx} * {n} + {col_idx}] = {val};");
            let _ = writeln!(out, "    }}");
        }
        KernelBody::Custom(raw) => {
            out.push_str(raw);
            if !raw.ends_with('\n') {
                out.push('\n');
            }
        }
    }
}

fn index_1d_name(coords: &CoordinateMode) -> &str {
    match coords {
        CoordinateMode::OneD(name) => name.as_str(),
        _ => "i",
    }
}

fn index_2d_names(coords: &CoordinateMode) -> (&str, &str) {
    match coords {
        CoordinateMode::TwoD(col, row) => (col.as_str(), row.as_str()),
        _ => ("col", "row"),
    }
}
