//! Spec-compliant SPIR-V 1.5 binary emitter, structural validator, and end-to-end
//! RDNA2 -> IR -> SPIR-V compiler for M4 compute ALU and inline RayQuery workloads.
//!
//! Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
//! Spec: https://github.com/KhronosGroup/SPIRV-Registry/blob/main/extensions/KHR/SPV_KHR_ray_query.asciidoc

use crate::ir::{
    lift_rdna2_to_ir, lift_rdna2_to_ir_with_inputs, BindingDesc, BindingKind, BlockId, IrOp,
    IrTerminator, IrType, ShaderModule, ShaderStage, StageInputAttr, ValueId,
};
use crate::passes::{
    demerge_stages, lower_bvh_to_ray_query, lower_wave64_to_wave32, structurize_cfg, WaveTarget,
};
use crate::rdna2::{Rdna2Decoder, Rdna2Encoder, Rdna2Operand};
use rexs_core::{ErrorKind, FlightRecorder, RexsError, SubsystemDomain, TelemetryValue};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// SPIR-V magic number (`0x07230203`).
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V 1.5 version word (`0x00010500`), required for `SPV_KHR_ray_query` & core Vulkan 1.2+.
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;

// SPIR-V opcodes
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLER: u16 = 26;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_SAMPLED_IMAGE: u16 = 86;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
const OP_CONVERT_F_TO_U: u16 = 109;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_U_CONVERT: u16 = 113;
const OP_BITCAST: u16 = 124;
const OP_I_ADD: u16 = 128;
const OP_F_ADD: u16 = 129;
const OP_I_SUB: u16 = 130;
const OP_F_SUB: u16 = 131;
const OP_I_MUL: u16 = 132;
const OP_F_MUL: u16 = 133;
const OP_F_DIV: u16 = 136;
const OP_SELECT: u16 = 169;
const OP_I_EQUAL: u16 = 170;
const OP_U_GREATER_THAN: u16 = 174;
const OP_U_GREATER_THAN_EQUAL: u16 = 175;
const OP_U_LESS_THAN: u16 = 176;
const OP_F_ORD_EQUAL: u16 = 180;
const OP_F_ORD_LESS_THAN: u16 = 184;
const OP_F_ORD_GREATER_THAN: u16 = 186;
const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_PHI: u16 = 245;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformQuadBroadcast (opcode 365)
const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformQuadSwap (opcode 366)
const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;

// SPV_KHR_ray_query opcodes
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
const OP_TYPE_RAY_QUERY_KHR: u16 = 4472;
const OP_RAY_QUERY_INITIALIZE_KHR: u16 = 4473;
const OP_RAY_QUERY_PROCEED_KHR: u16 = 4477;
const OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR: u16 = 4479;
const OP_TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
const OP_RAY_QUERY_GET_INTERSECTION_T_KHR: u16 = 6018;
const OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR: u16 = 6024;
const OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR: u16 = 6025;

// Capabilities & Storage Classes & Execution Models
const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
const CAP_GROUP_NON_UNIFORM_QUAD: u32 = 68;
const CAP_RAY_QUERY_KHR: u32 = 4472;

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;
const SC_STORAGE_BUFFER: u32 = 12;

pub const EXEC_MODEL_VERTEX: u32 = 0;
pub const EXEC_MODEL_FRAGMENT: u32 = 4;
pub const EXEC_MODEL_GL_COMPUTE: u32 = 5;

const EXEC_MODE_ORIGIN_UPPER_LEFT: u32 = 7;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_POSITION: u32 = 0;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

const GLSL_STD_450_FMIN: u32 = 37;
const GLSL_STD_450_FMAX: u32 = 40;
const GLSL_STD_450_FMA: u32 = 50;

const SCOPE_SUBGROUP: u32 = 3;

/// Structural validation report for emitted SPIR-V binaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpirvValidationReport {
    pub version: u32,
    pub bound: u32,
    pub instruction_count: usize,
    pub execution_model: u32,
    pub uses_ray_query: bool,
    pub uses_subgroup_ops: bool,
    pub uses_image_sampling: bool,
    pub selection_merge_count: usize,
    pub loop_merge_count: usize,
}

/// Output of SPIR-V 1.5 codegen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvCompileResult {
    pub words: Vec<u32>,
    pub validation: SpirvValidationReport,
}

/// End-to-end RDNA2 -> IR -> SPIR-V 1.5 compilation artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct CompiledRdna2Shader {
    pub name: String,
    pub rdna2_instruction_count: usize,
    pub ir_module: ShaderModule,
    pub spirv: SpirvCompileResult,
}

fn encode_spirv_string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct SpirvWriter {
    words: Vec<u32>,
    next_id: u32,
}

impl SpirvWriter {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn finish_with_header(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(5 + self.words.len());
        out.push(SPIRV_MAGIC);
        out.push(SPIRV_VERSION_1_5);
        out.push(0x5258_5331);
        out.push(self.next_id);
        out.push(0);
        out.extend_from_slice(&self.words);
        out
    }
}

/// Emits a spec-compliant SPIR-V 1.5 module (`Compute`, `Vertex`, or `Fragment`)
/// from a structurized `ShaderModule`.
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
pub fn emit_spirv(module: &ShaderModule) -> Result<SpirvCompileResult, RexsError> {
    let exec_model = match module.stage {
        ShaderStage::Compute => EXEC_MODEL_GL_COMPUTE,
        ShaderStage::Vertex => EXEC_MODEL_VERTEX,
        ShaderStage::Fragment => EXEC_MODEL_FRAGMENT,
        other => {
            return Err(RexsError::new(
                ErrorKind::Unsupported,
                "shader::spirv",
                format!(
                    "emit_spirv expects Compute, Vertex, or Fragment stage, got {other:?} (run demerge_stages first)"
                ),
            ));
        }
    };
    if !module.cfg_structurized {
        return Err(RexsError::invalid_input(
            "shader::spirv",
            "module must pass structurize_cfg before SPIR-V emission",
        ));
    }

    let mut uses_ray_query = false;
    let mut uses_image_sampling = false;
    let mut uses_subgroup = false;
    let mut uses_quad = false;
    let mut uses_u64 = false;
    let mut uses_gid = false;
    let mut uses_sub_id = false;
    let mut uses_builtin_pos = false;
    let mut input_locs: BTreeMap<u32, IrType> = BTreeMap::new();
    let mut output_locs: BTreeMap<u32, IrType> = BTreeMap::new();
    let mut val_types: BTreeMap<ValueId, IrType> = BTreeMap::new();
    let mut const_bools = BTreeSet::new();
    let mut const_u32s = BTreeSet::new();
    let mut const_f32s = BTreeSet::new();
    let mut const_u64s = BTreeSet::new();

    const_u32s.insert(0);
    const_u32s.insert(1);
    const_u32s.insert(SCOPE_SUBGROUP);

    for blk in &module.blocks {
        for inst in &blk.ops {
            if let Some(res) = inst.result {
                val_types.insert(res, inst.ty);
            }
            match &inst.op {
                IrOp::LoadInput { location } => {
                    input_locs.insert(*location, inst.ty);
                }
                IrOp::StoreBuiltInPosition(_) => {
                    uses_builtin_pos = true;
                }
                IrOp::StoreOutput { location, value } => {
                    let ty = val_types.get(value).copied().unwrap_or(IrType::Vec4F32);
                    output_locs.insert(*location, ty);
                }
                IrOp::RayQueryInit { .. }
                | IrOp::RayQueryProceed { .. }
                | IrOp::RayQueryCommittedHit { .. }
                | IrOp::RayQueryCommittedT { .. }
                | IrOp::RayQueryCommittedBarycentrics { .. }
                | IrOp::RayQueryCommittedFrontFace { .. } => uses_ray_query = true,
                IrOp::SampleTexture2d { .. } => uses_image_sampling = true,
                IrOp::SubgroupBallot { .. }
                | IrOp::SubgroupBallotLo { .. }
                | IrOp::SubgroupBallotHi { .. }
                | IrOp::WaveSplitMaskLo { .. }
                | IrOp::WaveSplitMaskHi { .. }
                | IrOp::SubgroupWqmNative(_) => uses_subgroup = true,
                IrOp::SubgroupQuadBroadcast { .. }
                | IrOp::SubgroupQuadSwapHorizontal(_)
                | IrOp::SubgroupQuadSwapVertical(_)
                | IrOp::SubgroupQuadSwapDiagonal(_) => {
                    uses_subgroup = true;
                    uses_quad = true;
                }
                IrOp::GlobalInvocationIdX | IrOp::GlobalInvocationIdY => uses_gid = true,
                IrOp::SubgroupLocalInvocationId => {
                    uses_subgroup = true;
                    uses_sub_id = true;
                }
                IrOp::ConstBool(b) => {
                    const_bools.insert(*b);
                }
                IrOp::ConstU32(u) => {
                    const_u32s.insert(*u);
                }
                IrOp::ConstF32(f) => {
                    const_f32s.insert(f.to_bits());
                }
                IrOp::ConstU64(u) => {
                    uses_u64 = true;
                    const_u64s.insert(*u);
                }
                _ => {}
            }
            if inst.ty == IrType::U64 {
                uses_u64 = true;
            }
        }
    }

    if module
        .bindings
        .iter()
        .any(|b| matches!(b.kind, BindingKind::SampledImage2d | BindingKind::Sampler))
    {
        uses_image_sampling = true;
    }

    if uses_ray_query {
        const_u32s.insert(1); // CommittedIntersectionKHR = 1
    }
    if uses_quad {
        const_u32s.insert(0); // quad lane 0
        const_u32s.insert(1); // quad dir V
        const_u32s.insert(2); // quad dir D
    }
    if uses_u64 {
        const_u32s.insert(32);
    }

    let mut w = SpirvWriter::new();

    // Allocate well-known IDs
    let glsl_ext = w.alloc_id();
    let main_id = w.alloc_id();
    let t_void = w.alloc_id();
    let t_fn = w.alloc_id();
    let t_bool = w.alloc_id();
    let t_u32 = w.alloc_id();
    let t_i32 = w.alloc_id();
    let t_f32 = w.alloc_id();
    let t_u64 = if uses_u64 { Some(w.alloc_id()) } else { None };
    let t_v2f32 = w.alloc_id();
    let t_v3f32 = w.alloc_id();
    let t_v4f32 = w.alloc_id();
    let t_v3u32 = w.alloc_id();
    let t_v4u32 = w.alloc_id();
    let t_ptr_in_v3u32 = w.alloc_id();
    let t_ptr_in_u32 = if uses_sub_id {
        Some(w.alloc_id())
    } else {
        None
    };

    // Graphics stage PerVertex / Location I/O types & variables
    let t_pv_struct = if uses_builtin_pos {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_out_pv = if uses_builtin_pos {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_out_v4f32 = if uses_builtin_pos {
        Some(w.alloc_id())
    } else {
        None
    };
    let gl_pv_var = if uses_builtin_pos {
        Some(w.alloc_id())
    } else {
        None
    };
    let mut stage_ptr_types: BTreeMap<(u32, IrType), u32> = BTreeMap::new();
    let mut stage_in_vars: BTreeMap<u32, (IrType, u32, u32)> = BTreeMap::new();
    let mut stage_out_vars: BTreeMap<u32, (IrType, u32, u32)> = BTreeMap::new();
    for (&loc, &ty) in &input_locs {
        let ptr_ty = *stage_ptr_types
            .entry((SC_INPUT, ty))
            .or_insert_with(|| w.alloc_id());
        stage_in_vars.insert(loc, (ty, ptr_ty, w.alloc_id()));
    }
    for (&loc, &ty) in &output_locs {
        let ptr_ty = *stage_ptr_types
            .entry((SC_OUTPUT, ty))
            .or_insert_with(|| w.alloc_id());
        stage_out_vars.insert(loc, (ty, ptr_ty, w.alloc_id()));
    }

    let gl_gid_var = if uses_gid { Some(w.alloc_id()) } else { None };
    let gl_sub_id_var = if uses_sub_id {
        Some(w.alloc_id())
    } else {
        None
    };

    // RayQuery types & variable
    let t_accel = if uses_ray_query {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_accel = if uses_ray_query {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_rq = if uses_ray_query {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_fn_rq = if uses_ray_query {
        Some(w.alloc_id())
    } else {
        None
    };

    // Sampled 2D image + sampler types
    let t_img_2d = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_img_2d = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_sampler = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_ptr_sampler = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };
    let t_sampled_img_2d = if uses_image_sampling {
        Some(w.alloc_id())
    } else {
        None
    };

    struct BindingTypes {
        binding: u32,
        kind: BindingKind,
        arr_ty: u32,
        struct_ty: u32,
        ptr_struct_ty: u32,
        ptr_elem_ty: u32,
        var_id: u32,
    }
    let mut binding_infos = Vec::new();
    for b in &module.bindings {
        match b.kind {
            BindingKind::StorageBufferF32 { .. } | BindingKind::StorageBufferU32 { .. } => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    arr_ty: w.alloc_id(),
                    struct_ty: w.alloc_id(),
                    ptr_struct_ty: w.alloc_id(),
                    ptr_elem_ty: w.alloc_id(),
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::AccelerationStructure => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    arr_ty: 0,
                    struct_ty: 0,
                    ptr_struct_ty: t_ptr_accel.unwrap_or_else(|| w.alloc_id()),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::SampledImage2d => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    arr_ty: 0,
                    struct_ty: 0,
                    ptr_struct_ty: t_ptr_img_2d.unwrap_or_else(|| w.alloc_id()),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
            BindingKind::Sampler => {
                binding_infos.push(BindingTypes {
                    binding: b.binding,
                    kind: b.kind,
                    arr_ty: 0,
                    struct_ty: 0,
                    ptr_struct_ty: t_ptr_sampler.unwrap_or_else(|| w.alloc_id()),
                    ptr_elem_ty: 0,
                    var_id: w.alloc_id(),
                });
            }
        }
    }

    // 1. Capabilities
    w.emit(OP_CAPABILITY, &[CAP_SHADER]);
    if uses_u64 {
        w.emit(OP_CAPABILITY, &[CAP_INT64]);
    }
    if uses_subgroup {
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM]);
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_BALLOT]);
    }
    if uses_quad {
        w.emit(OP_CAPABILITY, &[CAP_GROUP_NON_UNIFORM_QUAD]);
    }
    if uses_ray_query {
        w.emit(OP_CAPABILITY, &[CAP_RAY_QUERY_KHR]);
    }

    // 2. Extensions
    if uses_ray_query {
        let ext_words = encode_spirv_string("SPV_KHR_ray_query");
        w.emit(OP_EXTENSION, &ext_words);
    }

    // 3. ExtInstImport
    let mut ext_import_ops = vec![glsl_ext];
    ext_import_ops.extend_from_slice(&encode_spirv_string("GLSL.std.450"));
    w.emit(OP_EXT_INST_IMPORT, &ext_import_ops);

    // 4. MemoryModel
    w.emit(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

    // 5. EntryPoint (SPIR-V 1.4+ requires ALL referenced global variables in interface)
    let mut ep_ops = vec![exec_model, main_id];
    ep_ops.extend_from_slice(&encode_spirv_string("main"));
    if let Some(gid) = gl_gid_var {
        ep_ops.push(gid);
    }
    if let Some(sid) = gl_sub_id_var {
        ep_ops.push(sid);
    }
    if let Some(pv) = gl_pv_var {
        ep_ops.push(pv);
    }
    for &(_, _, var_id) in stage_in_vars.values() {
        ep_ops.push(var_id);
    }
    for &(_, _, var_id) in stage_out_vars.values() {
        ep_ops.push(var_id);
    }
    for bi in &binding_infos {
        ep_ops.push(bi.var_id);
    }
    w.emit(OP_ENTRY_POINT, &ep_ops);

    // 6. ExecutionMode
    match module.stage {
        ShaderStage::Compute => {
            w.emit(
                OP_EXECUTION_MODE,
                &[
                    main_id,
                    EXEC_MODE_LOCAL_SIZE,
                    module.workgroup_size[0].max(1),
                    module.workgroup_size[1].max(1),
                    module.workgroup_size[2].max(1),
                ],
            );
        }
        ShaderStage::Fragment => {
            w.emit(OP_EXECUTION_MODE, &[main_id, EXEC_MODE_ORIGIN_UPPER_LEFT]);
        }
        _ => {}
    }

    // 7. Decorations
    if let Some(gid) = gl_gid_var {
        w.emit(
            OP_DECORATE,
            &[gid, DEC_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
        );
    }
    if let Some(sid) = gl_sub_id_var {
        w.emit(
            OP_DECORATE,
            &[sid, DEC_BUILTIN, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID],
        );
    }
    if let Some(pv_struct) = t_pv_struct {
        w.emit(OP_DECORATE, &[pv_struct, DEC_BLOCK]);
        w.emit(
            OP_MEMBER_DECORATE,
            &[pv_struct, 0, DEC_BUILTIN, BUILTIN_POSITION],
        );
    }
    for (&loc, &(_, _, var_id)) in &stage_in_vars {
        w.emit(OP_DECORATE, &[var_id, DEC_LOCATION, loc]);
    }
    for (&loc, &(_, _, var_id)) in &stage_out_vars {
        w.emit(OP_DECORATE, &[var_id, DEC_LOCATION, loc]);
    }
    for bi in &binding_infos {
        match bi.kind {
            BindingKind::StorageBufferF32 { readonly }
            | BindingKind::StorageBufferU32 { readonly } => {
                w.emit(OP_DECORATE, &[bi.arr_ty, DEC_ARRAY_STRIDE, 4]);
                w.emit(OP_DECORATE, &[bi.struct_ty, DEC_BLOCK]);
                w.emit(OP_MEMBER_DECORATE, &[bi.struct_ty, 0, DEC_OFFSET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_DESCRIPTOR_SET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_BINDING, bi.binding]);
                if readonly {
                    w.emit(OP_DECORATE, &[bi.var_id, DEC_NON_WRITABLE]);
                }
            }
            BindingKind::AccelerationStructure
            | BindingKind::SampledImage2d
            | BindingKind::Sampler => {
                w.emit(OP_DECORATE, &[bi.var_id, DEC_DESCRIPTOR_SET, 0]);
                w.emit(OP_DECORATE, &[bi.var_id, DEC_BINDING, bi.binding]);
            }
        }
    }

    // 8. Types
    w.emit(OP_TYPE_VOID, &[t_void]);
    w.emit(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    w.emit(OP_TYPE_BOOL, &[t_bool]);
    w.emit(OP_TYPE_INT, &[t_u32, 32, 0]);
    w.emit(OP_TYPE_INT, &[t_i32, 32, 1]);
    w.emit(OP_TYPE_FLOAT, &[t_f32, 32]);
    if let Some(u64_id) = t_u64 {
        w.emit(OP_TYPE_INT, &[u64_id, 64, 0]);
    }
    w.emit(OP_TYPE_VECTOR, &[t_v2f32, t_f32, 2]);
    w.emit(OP_TYPE_VECTOR, &[t_v3f32, t_f32, 3]);
    w.emit(OP_TYPE_VECTOR, &[t_v4f32, t_f32, 4]);
    w.emit(OP_TYPE_VECTOR, &[t_v3u32, t_u32, 3]);
    w.emit(OP_TYPE_VECTOR, &[t_v4u32, t_u32, 4]);
    w.emit(OP_TYPE_POINTER, &[t_ptr_in_v3u32, SC_INPUT, t_v3u32]);
    if let Some(ptr_u32) = t_ptr_in_u32 {
        w.emit(OP_TYPE_POINTER, &[ptr_u32, SC_INPUT, t_u32]);
    }
    if let (Some(pv_struct), Some(ptr_pv), Some(ptr_out_v4)) =
        (t_pv_struct, t_ptr_out_pv, t_ptr_out_v4f32)
    {
        w.emit(OP_TYPE_STRUCT, &[pv_struct, t_v4f32]);
        w.emit(OP_TYPE_POINTER, &[ptr_pv, SC_OUTPUT, pv_struct]);
        w.emit(OP_TYPE_POINTER, &[ptr_out_v4, SC_OUTPUT, t_v4f32]);
    }
    for (&(sc, ty), &ptr_ty) in &stage_ptr_types {
        let base_ty = match ty {
            IrType::F32 => t_f32,
            IrType::Vec2F32 => t_v2f32,
            IrType::Vec3F32 => t_v3f32,
            IrType::Vec4F32 => t_v4f32,
            IrType::U32 => t_u32,
            IrType::I32 => t_i32,
            _ => t_v4f32,
        };
        w.emit(OP_TYPE_POINTER, &[ptr_ty, sc, base_ty]);
    }

    if let (Some(accel), Some(ptr_accel), Some(rq), Some(ptr_rq)) =
        (t_accel, t_ptr_accel, t_rq, t_ptr_fn_rq)
    {
        w.emit(OP_TYPE_ACCELERATION_STRUCTURE_KHR, &[accel]);
        w.emit(OP_TYPE_POINTER, &[ptr_accel, SC_UNIFORM_CONSTANT, accel]);
        w.emit(OP_TYPE_RAY_QUERY_KHR, &[rq]);
        w.emit(OP_TYPE_POINTER, &[ptr_rq, SC_FUNCTION, rq]);
    }
    if let (Some(img), Some(ptr_img), Some(samp), Some(ptr_samp), Some(simg)) = (
        t_img_2d,
        t_ptr_img_2d,
        t_sampler,
        t_ptr_sampler,
        t_sampled_img_2d,
    ) {
        // OpTypeImage %f32 2D(1) Depth=0 Arrayed=0 MS=0 Sampled=1 Unknown(0)
        w.emit(OP_TYPE_IMAGE, &[img, t_f32, 1, 0, 0, 0, 1, 0]);
        w.emit(OP_TYPE_POINTER, &[ptr_img, SC_UNIFORM_CONSTANT, img]);
        w.emit(OP_TYPE_SAMPLER, &[samp]);
        w.emit(OP_TYPE_POINTER, &[ptr_samp, SC_UNIFORM_CONSTANT, samp]);
        w.emit(OP_TYPE_SAMPLED_IMAGE, &[simg, img]);
    }

    for bi in &binding_infos {
        match bi.kind {
            BindingKind::StorageBufferF32 { .. } => {
                w.emit(OP_TYPE_RUNTIME_ARRAY, &[bi.arr_ty, t_f32]);
                w.emit(OP_TYPE_STRUCT, &[bi.struct_ty, bi.arr_ty]);
                w.emit(
                    OP_TYPE_POINTER,
                    &[bi.ptr_struct_ty, SC_STORAGE_BUFFER, bi.struct_ty],
                );
                w.emit(OP_TYPE_POINTER, &[bi.ptr_elem_ty, SC_STORAGE_BUFFER, t_f32]);
            }
            BindingKind::StorageBufferU32 { .. } => {
                w.emit(OP_TYPE_RUNTIME_ARRAY, &[bi.arr_ty, t_u32]);
                w.emit(OP_TYPE_STRUCT, &[bi.struct_ty, bi.arr_ty]);
                w.emit(
                    OP_TYPE_POINTER,
                    &[bi.ptr_struct_ty, SC_STORAGE_BUFFER, bi.struct_ty],
                );
                w.emit(OP_TYPE_POINTER, &[bi.ptr_elem_ty, SC_STORAGE_BUFFER, t_u32]);
            }
            BindingKind::AccelerationStructure
            | BindingKind::SampledImage2d
            | BindingKind::Sampler => {}
        }
    }

    // 9. Constants
    let c_i32_0 = w.alloc_id();
    w.emit(OP_CONSTANT, &[t_i32, c_i32_0, 0]);

    let mut bool_map = BTreeMap::new();
    for b in const_bools {
        let id = w.alloc_id();
        w.emit(
            if b {
                OP_CONSTANT_TRUE
            } else {
                OP_CONSTANT_FALSE
            },
            &[t_bool, id],
        );
        bool_map.insert(b, id);
    }
    let mut u32_map = BTreeMap::new();
    for u in const_u32s {
        let id = w.alloc_id();
        w.emit(OP_CONSTANT, &[t_u32, id, u]);
        u32_map.insert(u, id);
    }
    let mut f32_map = BTreeMap::new();
    for bits in const_f32s {
        let id = w.alloc_id();
        w.emit(OP_CONSTANT, &[t_f32, id, bits]);
        f32_map.insert(bits, id);
    }
    let mut u64_map = BTreeMap::new();
    if let Some(u64_ty) = t_u64 {
        for u in const_u64s {
            let id = w.alloc_id();
            w.emit(OP_CONSTANT, &[u64_ty, id, u as u32, (u >> 32) as u32]);
            u64_map.insert(u, id);
        }
    }

    // 10. Global Variables
    if let Some(gid) = gl_gid_var {
        w.emit(OP_VARIABLE, &[t_ptr_in_v3u32, gid, SC_INPUT]);
    }
    if let (Some(sid), Some(ptr_u32)) = (gl_sub_id_var, t_ptr_in_u32) {
        w.emit(OP_VARIABLE, &[ptr_u32, sid, SC_INPUT]);
    }
    if let (Some(pv_var), Some(ptr_pv)) = (gl_pv_var, t_ptr_out_pv) {
        w.emit(OP_VARIABLE, &[ptr_pv, pv_var, SC_OUTPUT]);
    }
    for &(_, ptr_ty, var_id) in stage_in_vars.values() {
        w.emit(OP_VARIABLE, &[ptr_ty, var_id, SC_INPUT]);
    }
    for &(_, ptr_ty, var_id) in stage_out_vars.values() {
        w.emit(OP_VARIABLE, &[ptr_ty, var_id, SC_OUTPUT]);
    }
    for bi in &binding_infos {
        let sc = match bi.kind {
            BindingKind::AccelerationStructure
            | BindingKind::SampledImage2d
            | BindingKind::Sampler => SC_UNIFORM_CONSTANT,
            _ => SC_STORAGE_BUFFER,
        };
        w.emit(OP_VARIABLE, &[bi.ptr_struct_ty, bi.var_id, sc]);
    }

    // 11. Function body
    w.emit(OP_FUNCTION, &[t_void, main_id, 0, t_fn]);

    let mut block_labels: BTreeMap<BlockId, u32> = BTreeMap::new();
    for blk in &module.blocks {
        block_labels.insert(blk.id, w.alloc_id());
    }

    let mut val_map: BTreeMap<ValueId, u32> = BTreeMap::new();
    let mut rq_vars: BTreeMap<ValueId, u32> = BTreeMap::new();
    let mut phi_patches: Vec<(usize, ValueId)> = Vec::new();

    // Allocate Function-scope RayQuery OpVariable(s) in entry block before any non-OpVariable.
    let mut entry_rq_allocs = Vec::new();
    if let Some(ptr_rq) = t_ptr_fn_rq {
        for blk in &module.blocks {
            for inst in &blk.ops {
                if matches!(inst.op, IrOp::RayQueryInit { .. }) {
                    if let Some(res) = inst.result {
                        let var_id = w.alloc_id();
                        rq_vars.insert(res, var_id);
                        entry_rq_allocs.push((ptr_rq, var_id));
                    }
                }
            }
        }
    }

    let spv_type = |ty: IrType| -> Result<u32, RexsError> {
        match ty {
            IrType::Void => Ok(t_void),
            IrType::Bool => Ok(t_bool),
            IrType::U32 => Ok(t_u32),
            IrType::I32 => Ok(t_i32),
            IrType::F32 => Ok(t_f32),
            IrType::U64 => t_u64.ok_or_else(|| {
                RexsError::new(
                    ErrorKind::BackendFailure,
                    "shader::spirv",
                    "missing u64 type",
                )
            }),
            IrType::Vec2F32 => Ok(t_v2f32),
            IrType::Vec3F32 => Ok(t_v3f32),
            IrType::Vec4F32 => Ok(t_v4f32),
            IrType::Vec4U32 => Ok(t_v4u32),
            IrType::RayQuery => t_rq.ok_or_else(|| {
                RexsError::new(
                    ErrorKind::BackendFailure,
                    "shader::spirv",
                    "missing RayQueryKHR type",
                )
            }),
        }
    };

    for (blk_idx, blk) in module.blocks.iter().enumerate() {
        let lbl = block_labels[&blk.id];
        w.emit(OP_LABEL, &[lbl]);
        if blk_idx == 0 {
            for (ptr_rq, var_id) in &entry_rq_allocs {
                w.emit(OP_VARIABLE, &[*ptr_rq, *var_id, SC_FUNCTION]);
            }
        }

        for inst in &blk.ops {
            let res_ty = if inst.ty == IrType::Void {
                0
            } else {
                spv_type(inst.ty)?
            };
            let lookup = |v: ValueId| -> Result<u32, RexsError> {
                val_map.get(&v).copied().ok_or_else(|| {
                    RexsError::invalid_input(
                        "shader::spirv",
                        format!("SSA value {:?} used before definition", v),
                    )
                })
            };

            match &inst.op {
                IrOp::ConstBool(b) => {
                    if let Some(r) = inst.result {
                        val_map.insert(r, bool_map[b]);
                    }
                }
                IrOp::ConstU32(u) => {
                    if let Some(r) = inst.result {
                        val_map.insert(r, u32_map[u]);
                    }
                }
                IrOp::ConstF32(f) => {
                    if let Some(r) = inst.result {
                        val_map.insert(r, f32_map[&f.to_bits()]);
                    }
                }
                IrOp::ConstU64(u) => {
                    if let Some(r) = inst.result {
                        val_map.insert(r, u64_map[u]);
                    }
                }
                IrOp::GlobalInvocationIdX | IrOp::GlobalInvocationIdY => {
                    let gid_var = gl_gid_var.expect("gid variable present");
                    let loaded = w.alloc_id();
                    let comp = w.alloc_id();
                    let idx = if matches!(inst.op, IrOp::GlobalInvocationIdX) {
                        0
                    } else {
                        1
                    };
                    w.emit(OP_LOAD, &[t_v3u32, loaded, gid_var]);
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_u32, comp, loaded, idx]);
                    if let Some(r) = inst.result {
                        val_map.insert(r, comp);
                    }
                }
                IrOp::SubgroupLocalInvocationId => {
                    let sid_var = gl_sub_id_var.expect("sub id variable present");
                    let loaded = w.alloc_id();
                    w.emit(OP_LOAD, &[t_u32, loaded, sid_var]);
                    if let Some(r) = inst.result {
                        val_map.insert(r, loaded);
                    }
                }
                IrOp::AddF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_ADD, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_SUB, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MulF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_MUL, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::FmaF32(a, b, c) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            res_ty,
                            id,
                            glsl_ext,
                            GLSL_STD_450_FMA,
                            lookup(*a)?,
                            lookup(*b)?,
                            lookup(*c)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RcpF32(a) => {
                    let one = *f32_map
                        .get(&1.0f32.to_bits())
                        .unwrap_or_else(|| f32_map.values().next().unwrap());
                    let id = w.alloc_id();
                    w.emit(OP_F_DIV, &[res_ty, id, one, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MinF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            res_ty,
                            id,
                            glsl_ext,
                            GLSL_STD_450_FMIN,
                            lookup(*a)?,
                            lookup(*b)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MaxF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_EXT_INST,
                        &[
                            res_ty,
                            id,
                            glsl_ext,
                            GLSL_STD_450_FMAX,
                            lookup(*a)?,
                            lookup(*b)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::AddU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_ADD, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_SUB, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MulU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_MUL, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::AndU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_BITWISE_AND, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::OrU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_BITWISE_OR, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::XorU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_BITWISE_XOR, &[res_ty, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::ShlU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_SHIFT_LEFT_LOGICAL,
                        &[res_ty, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::ShrU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_SHIFT_RIGHT_LOGICAL,
                        &[res_ty, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CvtU32ToF32(a) => {
                    let id = w.alloc_id();
                    w.emit(OP_CONVERT_U_TO_F, &[res_ty, id, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CvtF32ToU32(a) => {
                    let id = w.alloc_id();
                    w.emit(OP_CONVERT_F_TO_U, &[res_ty, id, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::BitcastU32ToF32(a) | IrOp::BitcastF32ToU32(a) => {
                    let id = w.alloc_id();
                    w.emit(OP_BITCAST, &[res_ty, id, lookup(*a)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpLtF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_ORD_LESS_THAN, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpLeF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_F_ORD_LESS_THAN_EQUAL,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpGtF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_F_ORD_GREATER_THAN,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpGeF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_F_ORD_GREATER_THAN_EQUAL,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpEqF32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_F_ORD_EQUAL, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpLtU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_U_LESS_THAN, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpGtU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_U_GREATER_THAN, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpGeU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_U_GREATER_THAN_EQUAL,
                        &[t_bool, id, lookup(*a)?, lookup(*b)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::CmpEqU32(a, b) => {
                    let id = w.alloc_id();
                    w.emit(OP_I_EQUAL, &[t_bool, id, lookup(*a)?, lookup(*b)?]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::Select {
                    cond,
                    if_true,
                    if_false,
                } => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_SELECT,
                        &[
                            res_ty,
                            id,
                            lookup(*cond)?,
                            lookup(*if_true)?,
                            lookup(*if_false)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::LoadInput { location } => {
                    let &(_, _, var_id) = stage_in_vars.get(location).ok_or_else(|| {
                        RexsError::invalid_input(
                            "shader::spirv",
                            format!("missing stage input location {location}"),
                        )
                    })?;
                    let loaded = w.alloc_id();
                    w.emit(OP_LOAD, &[res_ty, loaded, var_id]);
                    val_map.insert(inst.result.unwrap(), loaded);
                }
                IrOp::StoreBuiltInPosition(val) => {
                    let pv_var = gl_pv_var.ok_or_else(|| {
                        RexsError::invalid_input("shader::spirv", "missing PerVertex BuiltIn var")
                    })?;
                    let ptr_out_v4 = t_ptr_out_v4f32.ok_or_else(|| {
                        RexsError::invalid_input("shader::spirv", "missing PerVertex ptr type")
                    })?;
                    let ptr_id = w.alloc_id();
                    w.emit(OP_ACCESS_CHAIN, &[ptr_out_v4, ptr_id, pv_var, c_i32_0]);
                    w.emit(OP_STORE, &[ptr_id, lookup(*val)?]);
                }
                IrOp::StoreOutput { location, value } => {
                    let &(_, _, var_id) = stage_out_vars.get(location).ok_or_else(|| {
                        RexsError::invalid_input(
                            "shader::spirv",
                            format!("missing stage output location {location}"),
                        )
                    })?;
                    w.emit(OP_STORE, &[var_id, lookup(*value)?]);
                }
                IrOp::Phi { incoming } => {
                    let id = w.alloc_id();
                    let mut ops = Vec::with_capacity(2 + incoming.len() * 2);
                    ops.push(res_ty);
                    ops.push(id);
                    let base_word = w.words.len() + 1;
                    for (idx, (pred_blk, val)) in incoming.iter().enumerate() {
                        if let Some(&spv_val) = val_map.get(val) {
                            ops.push(spv_val);
                        } else {
                            // Back-edge value from a block emitted later; patch after block loop.
                            phi_patches.push((base_word + 2 + idx * 2, *val));
                            ops.push(0);
                        }
                        ops.push(block_labels[pred_blk]);
                    }
                    w.emit(OP_PHI, &ops);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MakeVec2F32(x, y) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_COMPOSITE_CONSTRUCT,
                        &[t_v2f32, id, lookup(*x)?, lookup(*y)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MakeVec3F32(x, y, z) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_COMPOSITE_CONSTRUCT,
                        &[t_v3f32, id, lookup(*x)?, lookup(*y)?, lookup(*z)?],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::MakeVec4F32(x, y, z, w_c) => {
                    let id = w.alloc_id();
                    w.emit(
                        OP_COMPOSITE_CONSTRUCT,
                        &[
                            t_v4f32,
                            id,
                            lookup(*x)?,
                            lookup(*y)?,
                            lookup(*z)?,
                            lookup(*w_c)?,
                        ],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::ExtractVecF32 { vec, index } => {
                    let id = w.alloc_id();
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_f32, id, lookup(*vec)?, *index]);
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::LoadStorageF32 { binding, index }
                | IrOp::LoadStorageU32 { binding, index } => {
                    let bi = binding_infos
                        .iter()
                        .find(|b| b.binding == *binding)
                        .ok_or_else(|| {
                            RexsError::invalid_input(
                                "shader::spirv",
                                format!("unknown storage binding {binding}"),
                            )
                        })?;
                    let ptr_id = w.alloc_id();
                    let loaded_id = w.alloc_id();
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, lookup(*index)?],
                    );
                    w.emit(OP_LOAD, &[res_ty, loaded_id, ptr_id]);
                    val_map.insert(inst.result.unwrap(), loaded_id);
                }
                IrOp::StoreStorageF32 {
                    binding,
                    index,
                    value,
                }
                | IrOp::StoreStorageU32 {
                    binding,
                    index,
                    value,
                } => {
                    let bi = binding_infos
                        .iter()
                        .find(|b| b.binding == *binding)
                        .ok_or_else(|| {
                            RexsError::invalid_input(
                                "shader::spirv",
                                format!("unknown storage binding {binding}"),
                            )
                        })?;
                    let ptr_id = w.alloc_id();
                    w.emit(
                        OP_ACCESS_CHAIN,
                        &[bi.ptr_elem_ty, ptr_id, bi.var_id, c_i32_0, lookup(*index)?],
                    );
                    w.emit(OP_STORE, &[ptr_id, lookup(*value)?]);
                }
                IrOp::SampleTexture2d {
                    image_binding,
                    sampler_binding,
                    uv,
                    lod,
                } => {
                    let img_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *image_binding
                                && matches!(b.kind, BindingKind::SampledImage2d)
                        })
                        .ok_or_else(|| {
                            RexsError::invalid_input(
                                "shader::spirv",
                                format!("missing SampledImage2d binding {image_binding}"),
                            )
                        })?;
                    let samp_bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *sampler_binding && matches!(b.kind, BindingKind::Sampler)
                        })
                        .ok_or_else(|| {
                            RexsError::invalid_input(
                                "shader::spirv",
                                format!("missing Sampler binding {sampler_binding}"),
                            )
                        })?;
                    let img_ty = t_img_2d.unwrap();
                    let samp_ty = t_sampler.unwrap();
                    let si_ty = t_sampled_img_2d.unwrap();
                    let img_val = w.alloc_id();
                    let samp_val = w.alloc_id();
                    let si_val = w.alloc_id();
                    let texel_id = w.alloc_id();
                    w.emit(OP_LOAD, &[img_ty, img_val, img_bi.var_id]);
                    w.emit(OP_LOAD, &[samp_ty, samp_val, samp_bi.var_id]);
                    w.emit(OP_SAMPLED_IMAGE, &[si_ty, si_val, img_val, samp_val]);
                    // ImageOperands: Lod = 0x2
                    w.emit(
                        OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                        &[t_v4f32, texel_id, si_val, lookup(*uv)?, 0x2, lookup(*lod)?],
                    );
                    val_map.insert(inst.result.unwrap(), texel_id);
                }
                IrOp::SubgroupBallot { pred } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let ballot = w.alloc_id();
                    let lo = w.alloc_id();
                    let hi = w.alloc_id();
                    let lo64 = w.alloc_id();
                    let hi64 = w.alloc_id();
                    let hi_shifted = w.alloc_id();
                    let combined = w.alloc_id();
                    let shift32 = u32_map[&32];
                    let u64_ty = t_u64.unwrap();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_v4u32, ballot, scope, lookup(*pred)?],
                    );
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_u32, lo, ballot, 0]);
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_u32, hi, ballot, 1]);
                    w.emit(OP_U_CONVERT, &[u64_ty, lo64, lo]);
                    w.emit(OP_U_CONVERT, &[u64_ty, hi64, hi]);
                    w.emit(OP_SHIFT_LEFT_LOGICAL, &[u64_ty, hi_shifted, hi64, shift32]);
                    w.emit(OP_BITWISE_OR, &[u64_ty, combined, lo64, hi_shifted]);
                    val_map.insert(inst.result.unwrap(), combined);
                }
                IrOp::SubgroupWqmNative(mask) => {
                    // Preserve native 64-lane WQM mask pass-through on Wave64 targets.
                    val_map.insert(inst.result.unwrap(), lookup(*mask)?);
                }
                IrOp::SubgroupBallotLo { pred } | IrOp::SubgroupBallotHi { pred } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let ballot = w.alloc_id();
                    let lane_word = w.alloc_id();
                    let comp = if matches!(inst.op, IrOp::SubgroupBallotLo { .. }) {
                        0
                    } else {
                        1
                    };
                    w.emit(
                        OP_GROUP_NON_UNIFORM_BALLOT,
                        &[t_v4u32, ballot, scope, lookup(*pred)?],
                    );
                    w.emit(OP_COMPOSITE_EXTRACT, &[t_u32, lane_word, ballot, comp]);
                    val_map.insert(inst.result.unwrap(), lane_word);
                }
                IrOp::WaveSplitMaskLo { mask64 } | IrOp::WaveSplitMaskHi { mask64 } => {
                    val_map.insert(inst.result.unwrap(), lookup(*mask64)?);
                }
                IrOp::SubgroupQuadBroadcast { val, lane } => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let lane_c = u32_map[lane];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
                        &[res_ty, id, scope, lookup(*val)?, lane_c],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupQuadSwapHorizontal(val) => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let dir = u32_map[&0];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[res_ty, id, scope, lookup(*val)?, dir],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupQuadSwapVertical(val) => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let dir = u32_map[&1];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[res_ty, id, scope, lookup(*val)?, dir],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::SubgroupQuadSwapDiagonal(val) => {
                    let scope = u32_map[&SCOPE_SUBGROUP];
                    let dir = u32_map[&2];
                    let id = w.alloc_id();
                    w.emit(
                        OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                        &[res_ty, id, scope, lookup(*val)?, dir],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RayQueryInit {
                    accel_binding,
                    ray_flags,
                    cull_mask,
                    origin,
                    tmin,
                    dir,
                    tmax,
                } => {
                    let res = inst.result.unwrap();
                    let rq_var = rq_vars[&res];
                    let bi = binding_infos
                        .iter()
                        .find(|b| {
                            b.binding == *accel_binding
                                && matches!(b.kind, BindingKind::AccelerationStructure)
                        })
                        .ok_or_else(|| {
                            RexsError::invalid_input(
                                "shader::spirv",
                                format!("missing AccelerationStructure binding {accel_binding}"),
                            )
                        })?;
                    let accel_ty = t_accel.unwrap();
                    let accel_val = w.alloc_id();
                    w.emit(OP_LOAD, &[accel_ty, accel_val, bi.var_id]);
                    w.emit(
                        OP_RAY_QUERY_INITIALIZE_KHR,
                        &[
                            rq_var,
                            accel_val,
                            lookup(*ray_flags)?,
                            lookup(*cull_mask)?,
                            lookup(*origin)?,
                            lookup(*tmin)?,
                            lookup(*dir)?,
                            lookup(*tmax)?,
                        ],
                    );
                    val_map.insert(res, rq_var);
                }
                IrOp::RayQueryProceed { rq } => {
                    let rq_var = rq_vars[rq];
                    let loop_hdr = w.alloc_id();
                    let loop_body = w.alloc_id();
                    let loop_cont = w.alloc_id();
                    let loop_merge = w.alloc_id();
                    let proceed_id = w.alloc_id();

                    w.emit(OP_BRANCH, &[loop_hdr]);
                    w.emit(OP_LABEL, &[loop_hdr]);
                    w.emit(OP_RAY_QUERY_PROCEED_KHR, &[t_bool, proceed_id, rq_var]);
                    w.emit(OP_LOOP_MERGE, &[loop_merge, loop_cont, 0]);
                    w.emit(OP_BRANCH_CONDITIONAL, &[proceed_id, loop_body, loop_merge]);
                    w.emit(OP_LABEL, &[loop_body]);
                    w.emit(OP_BRANCH, &[loop_cont]);
                    w.emit(OP_LABEL, &[loop_cont]);
                    w.emit(OP_BRANCH, &[loop_hdr]);
                    w.emit(OP_LABEL, &[loop_merge]);

                    val_map.insert(inst.result.unwrap(), proceed_id);
                }
                IrOp::RayQueryCommittedHit { rq } => {
                    let rq_var = rq_vars[rq];
                    let c_committed = u32_map[&1];
                    let hit_type = w.alloc_id();
                    let is_hit = w.alloc_id();
                    w.emit(
                        OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR,
                        &[t_u32, hit_type, rq_var, c_committed],
                    );
                    w.emit(OP_I_EQUAL, &[t_bool, is_hit, hit_type, c_committed]);
                    val_map.insert(inst.result.unwrap(), is_hit);
                }
                IrOp::RayQueryCommittedT { rq } => {
                    let rq_var = rq_vars[rq];
                    let c_committed = u32_map[&1];
                    let id = w.alloc_id();
                    w.emit(
                        OP_RAY_QUERY_GET_INTERSECTION_T_KHR,
                        &[t_f32, id, rq_var, c_committed],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RayQueryCommittedBarycentrics { rq } => {
                    let rq_var = rq_vars[rq];
                    let c_committed = u32_map[&1];
                    let id = w.alloc_id();
                    w.emit(
                        OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR,
                        &[t_v2f32, id, rq_var, c_committed],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                IrOp::RayQueryCommittedFrontFace { rq } => {
                    let rq_var = rq_vars[rq];
                    let c_committed = u32_map[&1];
                    let id = w.alloc_id();
                    w.emit(
                        OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR,
                        &[t_bool, id, rq_var, c_committed],
                    );
                    val_map.insert(inst.result.unwrap(), id);
                }
                other => {
                    return Err(RexsError::new(
                        ErrorKind::Unsupported,
                        "shader::spirv",
                        format!("unlowered or unsupported IR op in SPIR-V emitter: {other:?}"),
                    ));
                }
            }
        }

        match &blk.terminator {
            IrTerminator::Branch(target) => {
                w.emit(OP_BRANCH, &[block_labels[target]]);
            }
            IrTerminator::CondBranch {
                cond,
                true_target,
                false_target,
                merge_block,
            } => {
                let cond_id = val_map.get(cond).copied().ok_or_else(|| {
                    RexsError::invalid_input("shader::spirv", "missing branch condition")
                })?;
                if let Some(m) = merge_block {
                    w.emit(OP_SELECTION_MERGE, &[block_labels[m], 0]);
                }
                w.emit(
                    OP_BRANCH_CONDITIONAL,
                    &[
                        cond_id,
                        block_labels[true_target],
                        block_labels[false_target],
                    ],
                );
            }
            IrTerminator::LoopBranch {
                cond,
                true_target,
                false_target,
                merge_block,
                continue_target,
            } => {
                let cond_id = val_map.get(cond).copied().ok_or_else(|| {
                    RexsError::invalid_input("shader::spirv", "missing loop condition")
                })?;
                w.emit(
                    OP_LOOP_MERGE,
                    &[block_labels[merge_block], block_labels[continue_target], 0],
                );
                w.emit(
                    OP_BRANCH_CONDITIONAL,
                    &[
                        cond_id,
                        block_labels[true_target],
                        block_labels[false_target],
                    ],
                );
            }
            IrTerminator::LoopHeaderBranch {
                target,
                merge_block,
                continue_target,
            } => {
                w.emit(
                    OP_LOOP_MERGE,
                    &[block_labels[merge_block], block_labels[continue_target], 0],
                );
                w.emit(OP_BRANCH, &[block_labels[target]]);
            }
            IrTerminator::Return => {
                w.emit(OP_RETURN, &[]);
            }
        }
    }

    for (word_idx, val_id) in phi_patches {
        let spv_id = val_map.get(&val_id).copied().ok_or_else(|| {
            RexsError::invalid_input(
                "shader::spirv",
                format!("OpPhi incoming SSA value {:?} never defined", val_id),
            )
        })?;
        w.words[word_idx] = spv_id;
    }

    w.emit(OP_FUNCTION_END, &[]);
    let words = w.finish_with_header();
    let validation = validate_spirv(&words)?;
    Ok(SpirvCompileResult { words, validation })
}

/// Validates SPIR-V 1.5 header invariants, instruction word bounds, SSA ID uniqueness,
/// function/block nesting, and `SPV_KHR_ray_query` capability/extension consistency.
// Spec: https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html
pub fn validate_spirv(words: &[u32]) -> Result<SpirvValidationReport, RexsError> {
    if words.len() < 6 {
        return Err(RexsError::parse(
            "shader::spirv",
            "SPIR-V binary shorter than 5-word header + 1 instruction",
        ));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(RexsError::parse(
            "shader::spirv",
            format!("invalid SPIR-V magic 0x{:08x}", words[0]),
        ));
    }
    let version = words[1];
    if version < 0x0001_0000 {
        return Err(RexsError::parse(
            "shader::spirv",
            format!("invalid SPIR-V version 0x{version:08x}"),
        ));
    }
    let bound = words[3];
    if bound <= 1 {
        return Err(RexsError::parse(
            "shader::spirv",
            format!("invalid SPIR-V ID bound {bound}"),
        ));
    }
    if words[4] != 0 {
        return Err(RexsError::parse(
            "shader::spirv",
            "SPIR-V reserved schema header word must be 0",
        ));
    }

    let mut idx = 5usize;
    let mut instruction_count = 0usize;
    let mut defined_ids = BTreeSet::new();
    let mut has_shader_cap = false;
    let mut has_ray_query_cap = false;
    let mut has_ray_query_ext = false;
    let mut execution_model = EXEC_MODEL_GL_COMPUTE;
    let mut has_entry_point = false;
    let mut has_origin_upper_left = false;
    let mut uses_ray_query = false;
    let mut uses_subgroup_ops = false;
    let mut uses_image_sampling = false;
    let mut selection_merge_count = 0usize;
    let mut loop_merge_count = 0usize;
    let mut expect_merge_terminator = false;
    let mut in_function = false;
    let mut in_block = false;

    while idx < words.len() {
        let word0 = words[idx];
        let wc = (word0 >> 16) as usize;
        let op = (word0 & 0xFFFF) as u16;
        if wc == 0 || idx + wc > words.len() {
            return Err(RexsError::parse(
                "shader::spirv",
                format!("invalid instruction word count {wc} at word {idx}"),
            ));
        }
        let ops = &words[idx + 1..idx + wc];
        instruction_count += 1;

        if expect_merge_terminator {
            if !matches!(op, OP_BRANCH | OP_BRANCH_CONDITIONAL) {
                return Err(RexsError::parse(
                    "shader::spirv",
                    format!(
                        "OpSelectionMerge / OpLoopMerge must be immediately followed by OpBranch or OpBranchConditional (got opcode {op})"
                    ),
                ));
            }
            expect_merge_terminator = false;
        }

        match op {
            OP_CAPABILITY => {
                if let Some(&cap) = ops.first() {
                    if cap == CAP_SHADER {
                        has_shader_cap = true;
                    } else if cap == CAP_RAY_QUERY_KHR {
                        has_ray_query_cap = true;
                    } else if cap == CAP_GROUP_NON_UNIFORM {
                        uses_subgroup_ops = true;
                    }
                }
            }
            OP_EXTENSION => {
                if ops == encode_spirv_string("SPV_KHR_ray_query").as_slice() {
                    has_ray_query_ext = true;
                }
            }
            OP_ENTRY_POINT => {
                if let Some(&em) = ops.first() {
                    execution_model = em;
                    has_entry_point = true;
                }
            }
            OP_EXECUTION_MODE => {
                if ops.get(1).copied() == Some(EXEC_MODE_ORIGIN_UPPER_LEFT) {
                    has_origin_upper_left = true;
                }
            }
            OP_TYPE_RAY_QUERY_KHR
            | OP_RAY_QUERY_INITIALIZE_KHR
            | OP_RAY_QUERY_PROCEED_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_T_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR
            | OP_TYPE_ACCELERATION_STRUCTURE_KHR => {
                uses_ray_query = true;
            }
            OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            | OP_GROUP_NON_UNIFORM_QUAD_SWAP => {
                uses_subgroup_ops = true;
            }
            OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_SAMPLED_IMAGE
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD => {
                uses_image_sampling = true;
            }
            OP_SELECTION_MERGE => {
                if !in_block || ops.len() < 2 {
                    return Err(RexsError::parse(
                        "shader::spirv",
                        "malformed OpSelectionMerge outside block or missing merge target",
                    ));
                }
                selection_merge_count += 1;
                expect_merge_terminator = true;
            }
            OP_LOOP_MERGE => {
                if !in_block || ops.len() < 3 {
                    return Err(RexsError::parse(
                        "shader::spirv",
                        "malformed OpLoopMerge outside block or missing merge/continue targets",
                    ));
                }
                loop_merge_count += 1;
                expect_merge_terminator = true;
            }
            _ => {}
        }

        // Check result ID uniqueness & bound for ops with result IDs.
        let result_id = match op {
            OP_EXT_INST_IMPORT
            | OP_TYPE_VOID
            | OP_TYPE_BOOL
            | OP_TYPE_INT
            | OP_TYPE_FLOAT
            | OP_TYPE_VECTOR
            | OP_TYPE_IMAGE
            | OP_TYPE_SAMPLER
            | OP_TYPE_SAMPLED_IMAGE
            | OP_TYPE_RUNTIME_ARRAY
            | OP_TYPE_STRUCT
            | OP_TYPE_POINTER
            | OP_TYPE_FUNCTION
            | OP_TYPE_RAY_QUERY_KHR
            | OP_TYPE_ACCELERATION_STRUCTURE_KHR
            | OP_LABEL => ops.first().copied(),
            OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_FUNCTION
            | OP_VARIABLE
            | OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_SAMPLED_IMAGE
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
            | OP_CONVERT_F_TO_U
            | OP_CONVERT_U_TO_F
            | OP_U_CONVERT
            | OP_BITCAST
            | OP_I_ADD
            | OP_F_ADD
            | OP_I_SUB
            | OP_F_SUB
            | OP_I_MUL
            | OP_F_MUL
            | OP_F_DIV
            | OP_SELECT
            | OP_I_EQUAL
            | OP_U_GREATER_THAN
            | OP_U_GREATER_THAN_EQUAL
            | OP_U_LESS_THAN
            | OP_F_ORD_EQUAL
            | OP_F_ORD_LESS_THAN
            | OP_F_ORD_GREATER_THAN
            | OP_F_ORD_LESS_THAN_EQUAL
            | OP_F_ORD_GREATER_THAN_EQUAL
            | OP_SHIFT_LEFT_LOGICAL
            | OP_SHIFT_RIGHT_LOGICAL
            | OP_BITWISE_OR
            | OP_BITWISE_XOR
            | OP_BITWISE_AND
            | OP_PHI
            | OP_EXT_INST
            | OP_GROUP_NON_UNIFORM_BALLOT
            | OP_GROUP_NON_UNIFORM_QUAD_BROADCAST
            | OP_GROUP_NON_UNIFORM_QUAD_SWAP
            | OP_RAY_QUERY_PROCEED_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_T_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR
            | OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR => ops.get(1).copied(),
            _ => None,
        };
        if let Some(id) = result_id {
            if id == 0 || id >= bound {
                return Err(RexsError::parse(
                    "shader::spirv",
                    format!("SPIR-V result ID {id} out of [1, {bound})"),
                ));
            }
            if !defined_ids.insert(id) {
                return Err(RexsError::parse(
                    "shader::spirv",
                    format!("duplicate SPIR-V result ID {id}"),
                ));
            }
        }

        match op {
            OP_FUNCTION => {
                if in_function {
                    return Err(RexsError::parse("shader::spirv", "nested OpFunction"));
                }
                in_function = true;
            }
            OP_LABEL => {
                if !in_function || in_block {
                    return Err(RexsError::parse("shader::spirv", "malformed OpLabel block"));
                }
                in_block = true;
            }
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_RETURN => {
                if !in_block {
                    return Err(RexsError::parse(
                        "shader::spirv",
                        "terminator outside block",
                    ));
                }
                in_block = false;
            }
            OP_FUNCTION_END => {
                if !in_function || in_block {
                    return Err(RexsError::parse(
                        "shader::spirv",
                        "unterminated block at OpFunctionEnd",
                    ));
                }
                in_function = false;
            }
            _ => {}
        }

        idx += wc;
    }

    if in_function || in_block {
        return Err(RexsError::parse(
            "shader::spirv",
            "unclosed OpFunction/OpLabel",
        ));
    }
    if !has_shader_cap {
        return Err(RexsError::parse(
            "shader::spirv",
            "missing OpCapability Shader",
        ));
    }
    if uses_ray_query && (!has_ray_query_cap || !has_ray_query_ext) {
        return Err(RexsError::parse(
            "shader::spirv",
            "RayQuery instructions require OpCapability RayQueryKHR and SPV_KHR_ray_query",
        ));
    }
    if has_entry_point && execution_model == EXEC_MODEL_FRAGMENT && !has_origin_upper_left {
        return Err(RexsError::parse(
            "shader::spirv",
            "Fragment OpEntryPoint requires OpExecutionMode OriginUpperLeft",
        ));
    }

    Ok(SpirvValidationReport {
        version,
        bound,
        instruction_count,
        execution_model,
        uses_ray_query,
        uses_subgroup_ops,
        uses_image_sampling,
        selection_merge_count,
        loop_merge_count,
    })
}

/// Builds a genuine AMD RDNA2 machine-word compute ALU kernel:
/// `out[gid.x] = in[gid.x] * 1.5 + 0.25 + 2.0`.
#[must_use]
pub fn build_rdna2_compute_alu_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = input storage buffer, s[4..7] = output storage buffer, v0 = gid.x
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.v_mov_b32(2, Rdna2Operand::Literal32(1.5f32.to_bits()));
    enc.v_mov_b32(3, Rdna2Operand::Literal32(0.25f32.to_bits()));
    enc.v_fma_f32(
        4,
        Rdna2Operand::Vgpr(1),
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::Vgpr(3),
    );
    enc.v_mov_b32(5, Rdna2Operand::InlineFloatBits(2.0f32.to_bits()));
    enc.v_add_f32(6, Rdna2Operand::Vgpr(4), 5);
    enc.buffer_store_dword(6, 0, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Builds a genuine AMD RDNA2 machine-word inline ray-tracing (`IMAGE_BVH64_INTERSECT_RAY` `0xE6`)
/// shader that traces 64x64 primary camera rays, blends triangle barycentrics vs a vertical sky
/// gradient, packs RGBA8, and stores into an output `u32` storage buffer.
#[must_use]
pub fn build_rdna2_rayquery_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = TLAS (binding 0), s[4..7] = RGBA8 u32 output buffer (binding 1)
    // v0 = gid.x (0..63), v1 = gid.y (0..63)
    // Execute Whole-Wave Mode s_wqm_b64 on exec mask so pre-CFG WWM lowering is exercised on real RDNA2 bytecode.
    enc.s_wqm_b64(Rdna2Operand::Sgpr(12), Rdna2Operand::ExecLo);

    // Pixel coordinates:
    // u = (f32(gid.x) + 0.5) * (1/64)
    // v = (f32(gid.y) + 0.5) * (1/64)
    // px = u * 2.0 - 1.0, py = 1.0 - v * 2.0
    enc.v_cvt_f32_u32(2, Rdna2Operand::Vgpr(0));
    enc.v_cvt_f32_u32(3, Rdna2Operand::Vgpr(1));
    enc.v_add_f32(2, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 2);
    enc.v_add_f32(3, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 3);
    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 64.0f32).to_bits()));
    enc.v_mul_f32(2, Rdna2Operand::Vgpr(4), 2); // v2 = u
    enc.v_mul_f32(3, Rdna2Operand::Vgpr(4), 3); // v3 = v

    enc.v_mov_b32(5, Rdna2Operand::InlineFloatBits((-1.0f32).to_bits()));
    enc.v_fma_f32(
        6,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::InlineFloatBits(2.0f32.to_bits()),
        Rdna2Operand::Vgpr(5),
    ); // v6 = px = u*2 - 1

    enc.v_mov_b32(7, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_fma_f32(
        7,
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    ); // v7 = py = 1 - v*2

    // Pack IMAGE_BVH64_INTERSECT_RAY vaddr block starting at v8 (v8..v19):
    // v8..v9 = node_ptr (0, 0), v10 = tmax (100.0)
    // v11..v13 = ray_origin (0.0, 0.0, 2.0)
    // v14..v16 = ray_dir (px, py, -2.0)
    // v17..v19 = ray_inv_dir (1/px, 1/py, -0.5)
    enc.v_mov_b32(8, Rdna2Operand::InlineInt(0));
    enc.v_mov_b32(9, Rdna2Operand::InlineInt(0));
    enc.v_mov_b32(10, Rdna2Operand::Literal32(100.0f32.to_bits()));
    enc.v_mov_b32(11, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(12, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(13, Rdna2Operand::InlineFloatBits(2.0f32.to_bits()));
    enc.v_mov_b32(14, Rdna2Operand::Vgpr(6));
    enc.v_mov_b32(15, Rdna2Operand::Vgpr(7));
    enc.v_mov_b32(16, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_rcp_f32(17, Rdna2Operand::Vgpr(14));
    enc.v_rcp_f32(18, Rdna2Operand::Vgpr(15));
    enc.v_rcp_f32(19, Rdna2Operand::Vgpr(16));

    // Hardware BVH64 intersection: writes v20=t, v21=bary_u, v22=bary_v, v23=hit_flag (1.0 or 0.0)
    enc.image_bvh64_intersect_ray(20, 8, 0);

    // Hit barycentric RGB:
    // b0 = 1.0 - bary_u - bary_v (v24)
    enc.v_mov_b32(24, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(24), 21);
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(24), 22);

    // Sky miss gradient RGB based on (1.0 - v):
    // v25 = one_minus_v = 1.0 - v
    enc.v_mov_b32(25, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(25, Rdna2Operand::Vgpr(25), 3);
    // sky_r (v26) = 0.08
    enc.v_mov_b32(26, Rdna2Operand::Literal32(0.08f32.to_bits()));
    // sky_g (v27) = one_minus_v * 0.25 + 0.14
    enc.v_mov_b32(27, Rdna2Operand::Literal32(0.25f32.to_bits()));
    enc.v_mov_b32(28, Rdna2Operand::Literal32(0.14f32.to_bits()));
    enc.v_fma_f32(
        27,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(27),
        Rdna2Operand::Vgpr(28),
    );
    // sky_b (v28) = one_minus_v * 0.45 + 0.28
    enc.v_mov_b32(28, Rdna2Operand::Literal32(0.45f32.to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.28f32.to_bits()));
    enc.v_fma_f32(
        28,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    );

    // VCC = (0.5 < hit_flag)  => true when ray hit triangle
    enc.v_mov_b32(30, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
    enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(30), 23);

    // Select final RGB: v31=R, v32=G, v33=B
    enc.v_cndmask_b32(31, Rdna2Operand::Vgpr(26), 24);
    enc.v_cndmask_b32(32, Rdna2Operand::Vgpr(27), 21);
    enc.v_cndmask_b32(33, Rdna2Operand::Vgpr(28), 22);

    // Clamp to [0.0, 1.0] before unsigned float->u32 conversion.
    enc.v_max_f32(
        31,
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
    );
    enc.v_min_f32(
        31,
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );
    enc.v_max_f32(
        32,
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
    );
    enc.v_min_f32(
        32,
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );
    enc.v_max_f32(
        33,
        Rdna2Operand::Vgpr(33),
        Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
    );
    enc.v_min_f32(
        33,
        Rdna2Operand::Vgpr(33),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );

    // Convert [0..1] RGB to u8 [0..255] via floor(c * 255.0 + 0.5) -> v_cvt_u32_f32
    enc.v_mov_b32(34, Rdna2Operand::Literal32(255.0f32.to_bits()));
    enc.v_fma_f32(
        31,
        Rdna2Operand::Vgpr(31),
        Rdna2Operand::Vgpr(34),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_fma_f32(
        32,
        Rdna2Operand::Vgpr(32),
        Rdna2Operand::Vgpr(34),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_fma_f32(
        33,
        Rdna2Operand::Vgpr(33),
        Rdna2Operand::Vgpr(34),
        Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
    );
    enc.v_cvt_u32_f32(35, Rdna2Operand::Vgpr(31));
    enc.v_cvt_u32_f32(36, Rdna2Operand::Vgpr(32));
    enc.v_cvt_u32_f32(37, Rdna2Operand::Vgpr(33));

    // Pack RGBA8: r | (g << 8) | (b << 16) | (255 << 24)
    enc.v_mov_b32(38, Rdna2Operand::InlineInt(8));
    enc.v_mov_b32(39, Rdna2Operand::InlineInt(16));
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0xFF00_0000));
    enc.v_lshlrev_b32(36, Rdna2Operand::Vgpr(38), 36);
    enc.v_lshlrev_b32(37, Rdna2Operand::Vgpr(39), 37);
    enc.v_or_b32(35, Rdna2Operand::Vgpr(35), 36);
    enc.v_or_b32(35, Rdna2Operand::Vgpr(35), 37);
    enc.v_or_b32(35, Rdna2Operand::Vgpr(35), 40);

    // Output index: idx = (gid.y << 6) + gid.x
    enc.v_mov_b32(41, Rdna2Operand::InlineInt(6));
    enc.v_lshlrev_b32(42, Rdna2Operand::Vgpr(41), 1);
    enc.v_add_nc_u32(42, Rdna2Operand::Vgpr(42), 0);

    // Store packed RGBA8 u32 into binding 1 (s[4..7])
    enc.buffer_store_dword(35, 42, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles a raw RDNA2 machine-word stream through the full ReXS compiler pipeline:
/// `Decode -> Lift -> Stage De-Merge -> Wave64->Wave32/WWM -> RayQuery Lower -> CFG Structurize -> SPIR-V 1.5`.
pub fn compile_rdna2_to_spirv(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    rdna2_words: &[u32],
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    compile_rdna2_to_spirv_inner(
        name,
        stage,
        workgroup_size,
        bindings,
        None,
        rdna2_words,
        wave_target,
        recorder,
    )
}

/// Compiles a raw RDNA2 machine-word stream with explicit graphics stage input attribute
/// / interpolant VGPR mappings (`StageInputAttr`).
#[allow(clippy::too_many_arguments)]
pub fn compile_rdna2_to_spirv_with_inputs(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    stage_inputs: &[StageInputAttr],
    rdna2_words: &[u32],
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    compile_rdna2_to_spirv_inner(
        name,
        stage,
        workgroup_size,
        bindings,
        Some(stage_inputs),
        rdna2_words,
        wave_target,
        recorder,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_rdna2_to_spirv_inner(
    name: impl Into<String>,
    stage: ShaderStage,
    workgroup_size: [u32; 3],
    bindings: Vec<BindingDesc>,
    stage_inputs: Option<&[StageInputAttr]>,
    rdna2_words: &[u32],
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let start = Instant::now();
    let name = name.into();
    let decoded = Rdna2Decoder::decode(rdna2_words)?;
    let insn_count = decoded.len();

    let lifted = match stage_inputs {
        Some(inputs) => lift_rdna2_to_ir_with_inputs(
            name.clone(),
            stage,
            workgroup_size,
            bindings,
            inputs,
            &decoded,
        )?,
        None => lift_rdna2_to_ir(name.clone(), stage, workgroup_size, bindings, &decoded)?,
    };
    let mut demerged = demerge_stages(&lifted)?;
    let mut module = demerged.remove(0);

    let wave_rep = lower_wave64_to_wave32(&mut module, wave_target)?;
    let rq_rep = lower_bvh_to_ray_query(&mut module, recorder)?;
    structurize_cfg(&mut module)?;

    let spirv = emit_spirv(&module)?;

    if let Some(rec) = recorder {
        let wall_us = start.elapsed().as_micros().max(1) as u64;
        rec.record_pso_activity(1, 0, 1);
        let mut fields = BTreeMap::new();
        fields.insert("shader".to_owned(), TelemetryValue::Str(name.clone()));
        fields.insert(
            "rdna2_insns".to_owned(),
            TelemetryValue::U64(insn_count as u64),
        );
        fields.insert(
            "spirv_words".to_owned(),
            TelemetryValue::U64(spirv.words.len() as u64),
        );
        fields.insert(
            "wave64_ops_lowered".to_owned(),
            TelemetryValue::U64(wave_rep.wave64_ops_lowered),
        );
        fields.insert(
            "wqm_ops_lowered".to_owned(),
            TelemetryValue::U64(wave_rep.wqm_ops_lowered),
        );
        fields.insert(
            "bvh64_ops_lowered".to_owned(),
            TelemetryValue::U64(rq_rep.bvh64_ops_lowered),
        );
        fields.insert(
            "uses_ray_query".to_owned(),
            TelemetryValue::Bool(spirv.validation.uses_ray_query),
        );
        rec.emit_event(
            SubsystemDomain::Rhi,
            "shader.rdna2_to_spirv",
            Some(wall_us),
            format!(
                "Compiled RDNA2 shader `{name}` ({insn_count} insns -> {} SPIR-V 1.5 words, ray_query={}, wqm_lowered={})",
                spirv.words.len(),
                spirv.validation.uses_ray_query,
                wave_rep.wqm_ops_lowered
            ),
            fields,
        );
    }

    Ok(CompiledRdna2Shader {
        name,
        rdna2_instruction_count: insn_count,
        ir_module: module,
        spirv,
    })
}

/// Compiles the M4 RDNA2 compute ALU program (`v_fma_f32` + `v_add_f32`) to SPIR-V 1.5.
pub fn compile_m4_compute_alu_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let words = build_rdna2_compute_alu_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_compute_alu",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Compiles the M4 RDNA2 hardware `IMAGE_BVH64_INTERSECT_RAY` (`0xE6`) program into a
/// SPIR-V 1.5 `SPV_KHR_ray_query` compute module.
pub fn compile_m4_rayquery_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let words = build_rdna2_rayquery_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::AccelerationStructure,
            name: "tlas".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_rgba8".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_rayquery_triangle",
        ShaderStage::Compute,
        [8, 8, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Canonical 3D triangle vertices used by both GPU BLAS and pure-Rust Möller–Trumbore reference.
pub const M4_TRIANGLE_VERTICES: [[f32; 3]; 3] =
    [[0.0, 0.75, 0.0], [-0.75, -0.65, 0.0], [0.75, -0.65, 0.0]];

/// Canonical 3D tilted triangle vertices used by the M4 4K RT ON (`3840x2160`) RayQuery gate.
pub const M4_4K_RT_TRIANGLE_VERTICES: [[f32; 3]; 3] = [
    [0.0, 0.78, 0.35],
    [-0.78, -0.62, -0.25],
    [0.78, -0.62, 0.15],
];

fn encode_4k_pixel_index(enc: &mut Rdna2Encoder, v_dst: u8, v_tmp: u8) {
    // 3840 = 2048 + 1024 + 512 + 256
    enc.v_lshlrev_b32(v_dst, Rdna2Operand::InlineInt(11), 1);
    enc.v_lshlrev_b32(v_tmp, Rdna2Operand::InlineInt(10), 1);
    enc.v_add_nc_u32(v_dst, Rdna2Operand::Vgpr(v_dst), v_tmp);
    enc.v_lshlrev_b32(v_tmp, Rdna2Operand::InlineInt(9), 1);
    enc.v_add_nc_u32(v_dst, Rdna2Operand::Vgpr(v_dst), v_tmp);
    enc.v_lshlrev_b32(v_tmp, Rdna2Operand::InlineInt(8), 1);
    enc.v_add_nc_u32(v_dst, Rdna2Operand::Vgpr(v_dst), v_tmp);
    enc.v_add_nc_u32(v_dst, Rdna2Operand::Vgpr(v_dst), 0);
}

fn encode_clamp_pack_store_4k(
    enc: &mut Rdna2Encoder,
    v_r: u8,
    v_g: u8,
    v_b: u8,
    v_scratch: u8,
    srsrc_sgpr: u8,
) {
    for vc in [v_r, v_g, v_b] {
        enc.v_max_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
        );
        enc.v_min_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
        );
    }
    let v_255 = v_scratch;
    enc.v_mov_b32(v_255, Rdna2Operand::Literal32(255.0f32.to_bits()));
    for vc in [v_r, v_g, v_b] {
        enc.v_fma_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::Vgpr(v_255),
            Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        );
    }
    let v_ur = v_scratch + 1;
    let v_ug = v_scratch + 2;
    let v_ub = v_scratch + 3;
    enc.v_cvt_u32_f32(v_ur, Rdna2Operand::Vgpr(v_r));
    enc.v_cvt_u32_f32(v_ug, Rdna2Operand::Vgpr(v_g));
    enc.v_cvt_u32_f32(v_ub, Rdna2Operand::Vgpr(v_b));

    let v_alpha = v_scratch + 4;
    let v_idx = v_scratch + 5;
    let v_idx_tmp = v_scratch + 6;
    enc.v_mov_b32(v_alpha, Rdna2Operand::Literal32(0xFF00_0000));
    enc.v_lshlrev_b32(v_ug, Rdna2Operand::InlineInt(8), v_ug);
    enc.v_lshlrev_b32(v_ub, Rdna2Operand::InlineInt(16), v_ub);
    enc.v_or_b32(v_ur, Rdna2Operand::Vgpr(v_ur), v_ug);
    enc.v_or_b32(v_ur, Rdna2Operand::Vgpr(v_ur), v_ub);
    enc.v_or_b32(v_ur, Rdna2Operand::Vgpr(v_ur), v_alpha);

    encode_4k_pixel_index(enc, v_idx, v_idx_tmp);
    enc.buffer_store_dword(v_ur, v_idx, srsrc_sgpr, 0);
}

/// Builds a genuine AMD RDNA2 4K (`3840x2160`) RT OFF shader (no RayQuery ops) that
/// evaluates analytical barycentric triangle shading over a deep slate sky gradient.
#[must_use]
pub fn build_rdna2_4k_rtoff_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = RGBA8 u32 output buffer (binding 0), v0 = gid.x, v1 = gid.y
    enc.s_wqm_b64(Rdna2Operand::Sgpr(12), Rdna2Operand::ExecLo);

    enc.v_cvt_f32_u32(2, Rdna2Operand::Vgpr(0));
    enc.v_cvt_f32_u32(3, Rdna2Operand::Vgpr(1));
    enc.v_add_f32(2, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 2);
    enc.v_add_f32(3, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 3);

    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 3840.0f32).to_bits()));
    enc.v_mul_f32(2, Rdna2Operand::Vgpr(4), 2); // v2 = u
    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 2160.0f32).to_bits()));
    enc.v_mul_f32(3, Rdna2Operand::Vgpr(4), 3); // v3 = v

    enc.v_mov_b32(5, Rdna2Operand::InlineFloatBits((-1.0f32).to_bits()));
    enc.v_fma_f32(
        6,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::InlineFloatBits(2.0f32.to_bits()),
        Rdna2Operand::Vgpr(5),
    ); // v6 = px = u*2 - 1

    enc.v_mov_b32(7, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_fma_f32(
        7,
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    ); // v7 = py = 1 - v*2

    // Analytical barycentrics for V0=(0, 0.75), V1=(-0.75, -0.65), V2=(0.75, -0.65):
    enc.v_mov_b32(8, Rdna2Operand::Literal32((1.0f32 / 2.1f32).to_bits()));
    enc.v_mov_b32(28, Rdna2Operand::Literal32(1.5f32.to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.975f32.to_bits()));
    enc.v_fma_f32(
        9,
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    );
    enc.v_mul_f32(9, Rdna2Operand::Vgpr(8), 9); // v9 = b0

    enc.v_mov_b32(28, Rdna2Operand::Literal32((-0.75f32).to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.5625f32.to_bits()));
    enc.v_fma_f32(
        10,
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    );
    enc.v_mov_b32(30, Rdna2Operand::Literal32((-1.40f32).to_bits()));
    enc.v_mul_f32(11, Rdna2Operand::Vgpr(30), 6);
    enc.v_add_f32(10, Rdna2Operand::Vgpr(11), 10);
    enc.v_mul_f32(10, Rdna2Operand::Vgpr(8), 10); // v10 = b1

    enc.v_fma_f32(
        12,
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    );
    enc.v_mov_b32(30, Rdna2Operand::Literal32(1.40f32.to_bits()));
    enc.v_mul_f32(13, Rdna2Operand::Vgpr(30), 6);
    enc.v_add_f32(12, Rdna2Operand::Vgpr(13), 12);
    enc.v_mul_f32(12, Rdna2Operand::Vgpr(8), 12); // v12 = b2

    enc.v_min_f32(14, Rdna2Operand::Vgpr(9), Rdna2Operand::Vgpr(10));
    enc.v_min_f32(14, Rdna2Operand::Vgpr(14), Rdna2Operand::Vgpr(12)); // v14 = min_b

    // Cool slate-blue sky gradient for RT OFF
    enc.v_mov_b32(15, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(15, Rdna2Operand::Vgpr(15), 3); // one_minus_v
    enc.v_mov_b32(16, Rdna2Operand::Literal32(0.07f32.to_bits())); // sky_r
    enc.v_mov_b32(28, Rdna2Operand::Literal32(0.24f32.to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.14f32.to_bits()));
    enc.v_fma_f32(
        17,
        Rdna2Operand::Vgpr(15),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    ); // sky_g
    enc.v_mov_b32(28, Rdna2Operand::Literal32(0.42f32.to_bits()));
    enc.v_mov_b32(29, Rdna2Operand::Literal32(0.26f32.to_bits()));
    enc.v_fma_f32(
        18,
        Rdna2Operand::Vgpr(15),
        Rdna2Operand::Vgpr(28),
        Rdna2Operand::Vgpr(29),
    ); // sky_b

    // VCC = (0.0 < min_b)
    enc.v_mov_b32(19, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(19), 14);

    enc.v_cndmask_b32(20, Rdna2Operand::Vgpr(16), 9);
    enc.v_cndmask_b32(21, Rdna2Operand::Vgpr(17), 10);
    enc.v_cndmask_b32(22, Rdna2Operand::Vgpr(18), 12);

    encode_clamp_pack_store_4k(&mut enc, 20, 21, 22, 32, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Builds a genuine AMD RDNA2 4K (`3840x2160`) RT ON shader (`IMAGE_BVH64_INTERSECT_RAY 0xE6`)
/// shooting 8,294,400 primary camera rays and shading hits with barycentrics + 3D ray-depth lighting.
#[must_use]
pub fn build_rdna2_4k_rton_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = TLAS (binding 0), s[4..7] = RGBA8 u32 output buffer (binding 1)
    enc.s_wqm_b64(Rdna2Operand::Sgpr(12), Rdna2Operand::ExecLo);

    enc.v_cvt_f32_u32(2, Rdna2Operand::Vgpr(0));
    enc.v_cvt_f32_u32(3, Rdna2Operand::Vgpr(1));
    enc.v_add_f32(2, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 2);
    enc.v_add_f32(3, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 3);

    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 3840.0f32).to_bits()));
    enc.v_mul_f32(2, Rdna2Operand::Vgpr(4), 2);
    enc.v_mov_b32(4, Rdna2Operand::Literal32((1.0f32 / 2160.0f32).to_bits()));
    enc.v_mul_f32(3, Rdna2Operand::Vgpr(4), 3);

    enc.v_mov_b32(5, Rdna2Operand::InlineFloatBits((-1.0f32).to_bits()));
    enc.v_fma_f32(
        6,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::InlineFloatBits(2.0f32.to_bits()),
        Rdna2Operand::Vgpr(5),
    );
    enc.v_mov_b32(7, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_fma_f32(
        7,
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Vgpr(7),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );

    // Ray packet v8..v19
    enc.v_mov_b32(8, Rdna2Operand::InlineInt(0));
    enc.v_mov_b32(9, Rdna2Operand::InlineInt(0));
    enc.v_mov_b32(10, Rdna2Operand::Literal32(100.0f32.to_bits()));
    enc.v_mov_b32(11, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(12, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(13, Rdna2Operand::InlineFloatBits(2.0f32.to_bits()));
    enc.v_mov_b32(14, Rdna2Operand::Vgpr(6));
    enc.v_mov_b32(15, Rdna2Operand::Vgpr(7));
    enc.v_mov_b32(16, Rdna2Operand::InlineFloatBits((-2.0f32).to_bits()));
    enc.v_rcp_f32(17, Rdna2Operand::Vgpr(14));
    enc.v_rcp_f32(18, Rdna2Operand::Vgpr(15));
    enc.v_rcp_f32(19, Rdna2Operand::Vgpr(16));

    // Hardware ray query -> v20=t_hit, v21=bary_u, v22=bary_v, v23=hit_flag
    enc.image_bvh64_intersect_ray(20, 8, 0);

    // b0 = 1.0 - bary_u - bary_v
    enc.v_mov_b32(24, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(24), 21);
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(24), 22);

    // depth_shade = clamp(2.45 - t_hit, 0.35, 1.0)
    enc.v_mov_b32(25, Rdna2Operand::Literal32(2.45f32.to_bits()));
    enc.v_sub_f32(25, Rdna2Operand::Vgpr(25), 20);
    enc.v_max_f32(
        25,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Literal32(0.35f32.to_bits()),
    );
    enc.v_min_f32(
        25,
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
    );

    // Hit shaded RGB with warm specular depth rim
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.12f32.to_bits()));
    enc.v_fma_f32(
        26,
        Rdna2Operand::Vgpr(24),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(40),
    );
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.08f32.to_bits()));
    enc.v_fma_f32(
        27,
        Rdna2Operand::Vgpr(21),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(40),
    );
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.04f32.to_bits()));
    enc.v_fma_f32(
        28,
        Rdna2Operand::Vgpr(22),
        Rdna2Operand::Vgpr(25),
        Rdna2Operand::Vgpr(40),
    );

    // Sky miss gradient (rich sunlit twilight gradient for RT ON)
    enc.v_mov_b32(29, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(29, Rdna2Operand::Vgpr(29), 3); // one_minus_v
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.18f32.to_bits()));
    enc.v_mov_b32(41, Rdna2Operand::Literal32(0.05f32.to_bits()));
    enc.v_fma_f32(
        30,
        Rdna2Operand::Vgpr(29),
        Rdna2Operand::Vgpr(40),
        Rdna2Operand::Vgpr(41),
    );
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.28f32.to_bits()));
    enc.v_mov_b32(41, Rdna2Operand::Literal32(0.10f32.to_bits()));
    enc.v_fma_f32(
        31,
        Rdna2Operand::Vgpr(29),
        Rdna2Operand::Vgpr(40),
        Rdna2Operand::Vgpr(41),
    );
    enc.v_mov_b32(40, Rdna2Operand::Literal32(0.52f32.to_bits()));
    enc.v_mov_b32(41, Rdna2Operand::Literal32(0.22f32.to_bits()));
    enc.v_fma_f32(
        32,
        Rdna2Operand::Vgpr(29),
        Rdna2Operand::Vgpr(40),
        Rdna2Operand::Vgpr(41),
    );

    enc.v_mov_b32(42, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
    enc.v_cmp_lt_f32(Rdna2Operand::Vgpr(42), 23);

    enc.v_cndmask_b32(33, Rdna2Operand::Vgpr(30), 26);
    enc.v_cndmask_b32(34, Rdna2Operand::Vgpr(31), 27);
    enc.v_cndmask_b32(35, Rdna2Operand::Vgpr(32), 28);

    encode_clamp_pack_store_4k(&mut enc, 33, 34, 35, 43, 4);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M4 4K (`3840x2160`) RT OFF RDNA2 program to SPIR-V 1.5 (no RayQuery ops).
pub fn compile_m4_4k_rtoff_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let words = build_rdna2_4k_rtoff_program();
    let bindings = vec![BindingDesc {
        set: 0,
        binding: 0,
        kind: BindingKind::StorageBufferU32 { readonly: false },
        name: "out_rgba8".to_owned(),
    }];
    compile_rdna2_to_spirv(
        "m4_rdna2_4k_rtoff",
        ShaderStage::Compute,
        [8, 8, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Compiles the M4 4K (`3840x2160`) RT ON RDNA2 program (`IMAGE_BVH64_INTERSECT_RAY`) to
/// SPIR-V 1.5 `SPV_KHR_ray_query`.
pub fn compile_m4_4k_rton_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let words = build_rdna2_4k_rton_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::AccelerationStructure,
            name: "tlas".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_rgba8".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_4k_rton",
        ShaderStage::Compute,
        [8, 8, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Pure-Rust CPU reference evaluator for the 4K RT OFF scene (`width * height * 4` RGBA8 + foreground hits).
#[must_use]
pub fn reference_4k_rtoff_rgba8(width: u32, height: u32) -> (Vec<u8>, usize) {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let mut hits = 0usize;
    let inv_w = 1.0f32 / width as f32;
    let inv_h = 1.0f32 / height as f32;
    let inv_area = 1.0f32 / 2.1f32;

    for y in 0..height {
        let v = (y as f32 + 0.5) * inv_h;
        let py = 1.0f32 - v * 2.0f32;
        let one_minus_v = 1.0f32 - v;
        let sky_g = one_minus_v.mul_add(0.24, 0.14);
        let sky_b = one_minus_v.mul_add(0.42, 0.26);
        for x in 0..width {
            let u = (x as f32 + 0.5) * inv_w;
            let px = u * 2.0f32 - 1.0f32;

            let b0 = py.mul_add(1.5, 0.975) * inv_area;
            let b1 = (py.mul_add(-0.75, 0.5625) + (-1.40f32) * px) * inv_area;
            let b2 = (py.mul_add(-0.75, 0.5625) + 1.40f32 * px) * inv_area;
            let min_b = b0.min(b1).min(b2);

            let rgb = if 0.0f32 < min_b {
                hits += 1;
                [b0, b1, b2]
            } else {
                [0.07f32, sky_g, sky_b]
            };

            let r = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (out, hits)
}

/// Pure-Rust CPU Möller–Trumbore ray-triangle reference for the 4K RT ON scene
/// (`M4_4K_RT_TRIANGLE_VERTICES`, `width * height * 4` RGBA8 + ray-hit count).
#[must_use]
pub fn reference_4k_rton_rgba8(width: u32, height: u32) -> (Vec<u8>, usize) {
    let v0 = M4_4K_RT_TRIANGLE_VERTICES[0];
    let v1 = M4_4K_RT_TRIANGLE_VERTICES[1];
    let v2 = M4_4K_RT_TRIANGLE_VERTICES[2];
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let mut hits = 0usize;
    let origin = [0.0f32, 0.0f32, 2.0f32];
    let inv_w = 1.0f32 / width as f32;
    let inv_h = 1.0f32 / height as f32;

    for y in 0..height {
        let v = (y as f32 + 0.5) * inv_h;
        let py = 1.0f32 - v * 2.0f32;
        let one_minus_v = 1.0f32 - v;
        let sky_r = one_minus_v.mul_add(0.18, 0.05);
        let sky_g = one_minus_v.mul_add(0.28, 0.10);
        let sky_b = one_minus_v.mul_add(0.52, 0.22);
        for x in 0..width {
            let u = (x as f32 + 0.5) * inv_w;
            let px = u * 2.0f32 - 1.0f32;
            let dir = [px, py, -2.0f32];

            let rgb = match moller_trumbore(origin, dir, v0, e1, e2) {
                Some((t_hit, b1, b2)) => {
                    hits += 1;
                    let b0 = 1.0f32 - b1 - b2;
                    let depth_shade = (2.45f32 - t_hit).clamp(0.35, 1.0);
                    [
                        b0.mul_add(depth_shade, 0.12),
                        b1.mul_add(depth_shade, 0.08),
                        b2.mul_add(depth_shade, 0.04),
                    ]
                }
                None => [sky_r, sky_g, sky_b],
            };

            let r = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (out, hits)
}

/// Pure-Rust CPU reference evaluator for `m4_rdna2_compute_alu`.
#[must_use]
pub fn reference_compute_alu_f32(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&x| x.mul_add(1.5, 0.25) + 2.0).collect()
}

/// Pure-Rust CPU Möller–Trumbore ray-triangle intersection reference for the 64x64
/// `m4_rdna2_rayquery_triangle` scene (`width * height * 4` RGBA8 bytes + hit pixel count).
#[must_use]
pub fn reference_rayquery_triangle_rgba8(width: u32, height: u32) -> (Vec<u8>, usize) {
    let v0 = M4_TRIANGLE_VERTICES[0];
    let v1 = M4_TRIANGLE_VERTICES[1];
    let v2 = M4_TRIANGLE_VERTICES[2];
    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];

    let mut out = Vec::with_capacity((width * height * 4) as usize);
    let mut hits = 0usize;
    let origin = [0.0f32, 0.0f32, 2.0f32];

    for y in 0..height {
        let v = (y as f32 + 0.5) / height as f32;
        let py = 1.0 - v * 2.0;
        let one_minus_v = 1.0 - v;
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let px = u * 2.0 - 1.0;
            let dir = [px, py, -2.0f32];

            let (rgb, hit) = match moller_trumbore(origin, dir, v0, e1, e2) {
                Some((_t, b1, b2)) => {
                    hits += 1;
                    let b0 = 1.0 - b1 - b2;
                    ([b0, b1, b2], true)
                }
                None => (
                    [
                        0.08,
                        one_minus_v.mul_add(0.25, 0.14),
                        one_minus_v.mul_add(0.45, 0.28),
                    ],
                    false,
                ),
            };
            let _ = hit;
            let r = (rgb[0] * 255.0 + 0.5) as u8;
            let g = (rgb[1] * 255.0 + 0.5) as u8;
            let b = (rgb[2] * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (out, hits)
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn moller_trumbore(
    origin: [f32; 3],
    dir: [f32; 3],
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
) -> Option<(f32, f32, f32)> {
    let pvec = cross(dir, e2);
    let det = dot(e1, pvec);
    if det.abs() < 1e-7 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = [origin[0] - v0[0], origin[1] - v0[1], origin[2] - v0[2]];
    let u = dot(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross(tvec, e1);
    let v = dot(dir, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, qvec) * inv_det;
    if (0.001..=100.0).contains(&t) {
        Some((t, u, v))
    } else {
        None
    }
}

/// Generates a deterministic 32x32 RGBA8 test texture (`4,096` bytes, fits the 4 KiB pool)
/// with smooth color gradients, a crisp border, and a diagonal accent stripe.
#[must_use]
pub fn build_expanded_test_texture_rgba8(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        for x in 0..width {
            let border = x == 0 || y == 0 || x + 1 == width || y + 1 == height;
            let diag = x == y || x + y + 1 == width;
            let (r, g, b) = if border {
                (245u8, 185u8, 45u8)
            } else if diag {
                (40u8, 225u8, 240u8)
            } else {
                let ru = ((x * 255) / width.max(1)) as u8;
                let gu = ((y * 255) / height.max(1)) as u8;
                let bu = (((x ^ y) * 8) & 0xFF) as u8;
                (ru, gu, bu)
            };
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    out
}

/// Builds a genuine AMD RDNA2 machine-word compute shader combining:
/// 1. Whole-Wave Mode (`s_wqm_b64`)
/// 2. Live 2D texture sampling (`MIMG` `IMAGE_SAMPLE_LZ` -> `OpImageSampleExplicitLod`)
/// 3. Structured `if/else` control flow (`v_cmp_eq_u32` + `s_cbranch_vccz` + `s_branch` -> `OpSelectionMerge` + `OpPhi`)
///
/// Operates over a 64x64 quadrant+checkerboard split.
#[must_use]
pub fn build_rdna2_expanded_tex_branch_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = Texture2D (binding 0), s[4..7] = Sampler (binding 1), s[8..11] = out_rgba8 (binding 2)
    // v0 = gid.x (0..63), v1 = gid.y (0..63)
    enc.s_wqm_b64(Rdna2Operand::Sgpr(12), Rdna2Operand::ExecLo);

    // Tile 32x32 texture 2x2 across 64x64 output with exact texel-center UVs:
    // u = (f32(gid.x & 31) + 0.5) * (1/32), v = (f32(gid.y & 31) + 0.5) * (1/32)
    enc.v_and_b32(2, Rdna2Operand::InlineInt(31), 0);
    enc.v_and_b32(3, Rdna2Operand::InlineInt(31), 1);
    enc.v_cvt_f32_u32(4, Rdna2Operand::Vgpr(2));
    enc.v_cvt_f32_u32(5, Rdna2Operand::Vgpr(3));
    enc.v_add_f32(4, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 4);
    enc.v_add_f32(5, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()), 5);
    enc.v_mov_b32(6, Rdna2Operand::Literal32((1.0f32 / 32.0f32).to_bits()));
    enc.v_mul_f32(4, Rdna2Operand::Vgpr(6), 4);
    enc.v_mul_f32(5, Rdna2Operand::Vgpr(6), 5);

    // Sample Texture2D (s[0..3]) with Sampler (s[4..7]) at UV=(v4, v5) -> v20..v23
    enc.image_sample_lz(20, 4, 0, 4, 0xF);

    // Quadrant + 8x8 checkerboard condition:
    // parity = (((gid.x >> 3) ^ (gid.y >> 3)) ^ ((gid.x >> 5) ^ (gid.y >> 5))) & 1
    enc.v_lshrrev_b32(8, Rdna2Operand::InlineInt(3), 0);
    enc.v_lshrrev_b32(9, Rdna2Operand::InlineInt(3), 1);
    enc.v_xor_b32(10, Rdna2Operand::Vgpr(8), 9);
    enc.v_lshrrev_b32(11, Rdna2Operand::InlineInt(5), 0);
    enc.v_lshrrev_b32(12, Rdna2Operand::InlineInt(5), 1);
    enc.v_xor_b32(13, Rdna2Operand::Vgpr(11), 12);
    enc.v_xor_b32(10, Rdna2Operand::Vgpr(10), 13);
    enc.v_and_b32(10, Rdna2Operand::InlineInt(1), 10);
    enc.v_cmp_eq_u32(Rdna2Operand::InlineInt(1), 10);

    // Structured if (VCC != 0) { then } else { else }
    let br_else = enc.s_cbranch_vccz(0);

    // Then branch: direct sampled RGB -> v24, v25, v26
    enc.v_mov_b32(24, Rdna2Operand::Vgpr(20));
    enc.v_mov_b32(25, Rdna2Operand::Vgpr(21));
    enc.v_mov_b32(26, Rdna2Operand::Vgpr(22));
    let br_merge = enc.s_branch(0);

    // Else branch: inverted red + swizzled G/B -> v24, v25, v26
    let else_target = enc.current_word_offset();
    enc.patch_sopp_branch(br_else, else_target);
    enc.v_mov_b32(27, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.v_sub_f32(24, Rdna2Operand::Vgpr(27), 20);
    enc.v_mov_b32(25, Rdna2Operand::Vgpr(22));
    enc.v_mov_b32(26, Rdna2Operand::Vgpr(21));

    // Merge block: clamp [0..1], convert to RGBA8, store to binding 2 (s[8..11])
    let merge_target = enc.current_word_offset();
    enc.patch_sopp_branch(br_merge, merge_target);
    for vc in [24u8, 25, 26] {
        enc.v_max_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::InlineFloatBits(0.0f32.to_bits()),
        );
        enc.v_min_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::InlineFloatBits(1.0f32.to_bits()),
        );
    }
    enc.v_mov_b32(28, Rdna2Operand::Literal32(255.0f32.to_bits()));
    for vc in [24u8, 25, 26] {
        enc.v_fma_f32(
            vc,
            Rdna2Operand::Vgpr(vc),
            Rdna2Operand::Vgpr(28),
            Rdna2Operand::InlineFloatBits(0.5f32.to_bits()),
        );
    }
    enc.v_cvt_u32_f32(29, Rdna2Operand::Vgpr(24));
    enc.v_cvt_u32_f32(30, Rdna2Operand::Vgpr(25));
    enc.v_cvt_u32_f32(31, Rdna2Operand::Vgpr(26));

    enc.v_mov_b32(32, Rdna2Operand::Literal32(0xFF00_0000));
    enc.v_lshlrev_b32(30, Rdna2Operand::InlineInt(8), 30);
    enc.v_lshlrev_b32(31, Rdna2Operand::InlineInt(16), 31);
    enc.v_or_b32(29, Rdna2Operand::Vgpr(29), 30);
    enc.v_or_b32(29, Rdna2Operand::Vgpr(29), 31);
    enc.v_or_b32(29, Rdna2Operand::Vgpr(29), 32);

    enc.v_lshlrev_b32(33, Rdna2Operand::InlineInt(6), 1);
    enc.v_add_nc_u32(33, Rdna2Operand::Vgpr(33), 0);
    enc.buffer_store_dword(29, 33, 8, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the expanded M4 RDNA2 shader (structured `if/else` branching + `IMAGE_SAMPLE_LZ`
/// 2D texture sampling) to SPIR-V 1.5.
pub fn compile_m4_expanded_tex_branch_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let words = build_rdna2_expanded_tex_branch_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "pooled_tex2d".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "nearest_sampler".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 2,
            kind: BindingKind::StorageBufferU32 { readonly: false },
            name: "out_rgba8".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_tex_sample_branch",
        ShaderStage::Compute,
        [8, 8, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Pure-Rust CPU reference evaluator for `m4_rdna2_tex_sample_branch`, returning
/// `(rgba8_bytes, then_branch_pixels, else_branch_pixels)`.
#[must_use]
pub fn reference_expanded_tex_branch_rgba8(
    width: u32,
    height: u32,
    tex_w: u32,
    tex_h: u32,
    tex_rgba: &[u8],
) -> (Vec<u8>, usize, usize) {
    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    let mut then_pixels = 0usize;
    let mut else_pixels = 0usize;

    for y in 0..height {
        for x in 0..width {
            let tx = (x & 31).min(tex_w.saturating_sub(1));
            let ty = (y & 31).min(tex_h.saturating_sub(1));
            let off = ((ty * tex_w + tx) as usize) * 4;
            let tex_r = f32::from(tex_rgba[off]) / 255.0;
            let tex_g = f32::from(tex_rgba[off + 1]) / 255.0;
            let tex_b = f32::from(tex_rgba[off + 2]) / 255.0;

            let parity = (((x >> 3) ^ (y >> 3)) ^ ((x >> 5) ^ (y >> 5))) & 1;
            let rgb = if parity == 1 {
                then_pixels += 1;
                [tex_r, tex_g, tex_b]
            } else {
                else_pixels += 1;
                [1.0 - tex_r, tex_b, tex_g]
            };

            let r = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let g = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let b = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out.extend_from_slice(&[r, g, b, 255]);
        }
    }
    (out, then_pixels, else_pixels)
}

/// Number of FMA loop iterations executed by `build_rdna2_compute_loop_program`.
pub const M4_LOOP_ITERATIONS: u32 = 8;

/// Builds a genuine AMD RDNA2 machine-word compute shader containing an 8-iteration
/// counted FMA accumulation loop (`OpLoopMerge` + `OpPhi`):
/// ```text
/// acc = 0.0f32;
/// for i in 0..8 { acc = fma(acc, 1.125f32, in[gid.x]); }
/// out[gid.x] = acc;
/// ```
#[must_use]
pub fn build_rdna2_compute_loop_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    // s[0..3] = in_buf (binding 0), s[4..7] = out_buf (binding 1), v0 = gid.x
    enc.buffer_load_dword(1, 0, 0, 0);
    enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(3, Rdna2Operand::Literal32(1.125f32.to_bits()));
    enc.s_mov_b32(16, Rdna2Operand::InlineInt(0));

    let loop_hdr_off = enc.current_word_offset();
    enc.s_cmp_lt_u32(
        Rdna2Operand::Sgpr(16),
        Rdna2Operand::InlineInt(M4_LOOP_ITERATIONS as i32),
    );
    let br_exit = enc.s_cbranch_scc0(0);

    // Loop body: acc = acc * 1.125 + x; i = i + 1; branch loop_hdr
    enc.v_fma_f32(
        2,
        Rdna2Operand::Vgpr(2),
        Rdna2Operand::Vgpr(3),
        Rdna2Operand::Vgpr(1),
    );
    enc.s_add_u32(16, Rdna2Operand::Sgpr(16), Rdna2Operand::InlineInt(1));
    let br_back = enc.s_branch(0);
    enc.patch_sopp_branch(br_back, loop_hdr_off);

    let loop_exit_off = enc.current_word_offset();
    enc.patch_sopp_branch(br_exit, loop_exit_off);
    enc.buffer_store_dword(2, 0, 4, 0);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the M4 RDNA2 8-iteration loop shader (`OpLoopMerge` + `OpPhi`) to SPIR-V 1.5.
pub fn compile_m4_compute_loop_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let words = build_rdna2_compute_loop_program();
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::StorageBufferF32 { readonly: true },
            name: "in_buf".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::StorageBufferF32 { readonly: false },
            name: "out_buf".to_owned(),
        },
    ];
    compile_rdna2_to_spirv(
        "m4_rdna2_compute_loop",
        ShaderStage::Compute,
        [64, 1, 1],
        bindings,
        &words,
        wave_target,
        recorder,
    )
}

/// Pure-Rust CPU bit-exact FMA reference evaluator for `m4_rdna2_compute_loop`.
#[must_use]
pub fn reference_compute_loop_f32(input: &[f32], iterations: u32) -> Vec<f32> {
    input
        .iter()
        .map(|&x| {
            let mut acc = 0.0f32;
            for _ in 0..iterations {
                acc = acc.mul_add(1.125f32, x);
            }
            acc
        })
        .collect()
}

/// Builds and compiles an original RDNA2 Vertex shader (`OpExecutionModel Vertex` with
/// `BuiltIn Position` + `Location 0` RGBA color output) to SPIR-V 1.5.
pub fn compile_m4_vertex_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    // Input location 0 -> v0 (x), v1 (y); location 1 -> v4..v7 (color RGBA)
    // Set v2 = 0.0, v3 = 1.0, export POS0 (target=12) from v[0..3], PARAM0 (target=32) from v[4..7].
    let mut enc = Rdna2Encoder::new();
    enc.v_mov_b32(2, Rdna2Operand::InlineFloatBits(0.0f32.to_bits()));
    enc.v_mov_b32(3, Rdna2Operand::InlineFloatBits(1.0f32.to_bits()));
    enc.exp(12, 0xF, false, false, [0, 1, 2, 3]);
    enc.exp(32, 0xF, false, true, [4, 5, 6, 7]);
    enc.s_endpgm();
    let words = enc.finish();
    compile_rdna2_to_spirv(
        "m4_rdna2_vertex",
        ShaderStage::Vertex,
        [1, 1, 1],
        Vec::new(),
        &words,
        wave_target,
        recorder,
    )
}

/// Builds and compiles an original RDNA2 Fragment shader (`OpExecutionModel Fragment` with
/// `OriginUpperLeft`, `Location 0` RGBA input -> `Location 0` RGBA output) to SPIR-V 1.5.
pub fn compile_m4_fragment_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    // Input location 0 -> v0..v3; scale RGB by 0.5 + 0.25 tint, preserve alpha, export MRT0 (target=0).
    let mut enc = Rdna2Encoder::new();
    enc.v_mov_b32(4, Rdna2Operand::InlineFloatBits(0.5f32.to_bits()));
    enc.v_mov_b32(5, Rdna2Operand::Literal32(0.25f32.to_bits()));
    enc.v_fma_f32(
        0,
        Rdna2Operand::Vgpr(0),
        Rdna2Operand::Vgpr(4),
        Rdna2Operand::Vgpr(5),
    );
    enc.exp(0, 0xF, false, true, [0, 1, 2, 3]);
    enc.s_endpgm();
    let words = enc.finish();
    compile_rdna2_to_spirv(
        "m4_rdna2_fragment",
        ShaderStage::Fragment,
        [1, 1, 1],
        Vec::new(),
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the RDNA2 machine-word stream for the 3D Vertex shader:
/// - `v[0..3]`: `Location 0` clip-space `vec4` position
/// - `v[4..5]`: `Location 1` `vec2` UV
/// - `v[8..11]`: `Location 2` `vec4` vertex lighting/color
///
/// Emits `POS0` (`BuiltIn Position`), `PARAM0` (`Location 0` `vec2` UV), and `PARAM1` (`Location 1` `vec4` color).
#[must_use]
pub fn build_rdna2_3d_vertex_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.exp(12, 0xF, false, false, [0, 1, 2, 3]);
    enc.exp(32, 0x3, false, false, [4, 5, 0, 0]);
    enc.exp(33, 0xF, false, true, [8, 9, 10, 11]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the paired 3D RDNA2 Vertex shader (`OpExecutionModel Vertex`) to SPIR-V 1.5.
pub fn compile_m4_3d_vertex_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let words = build_rdna2_3d_vertex_program();
    let stage_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec4F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec2F32,
            base_vgpr: 4,
        },
        StageInputAttr {
            location: 2,
            ty: IrType::Vec4F32,
            base_vgpr: 8,
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m4_rdna2_3d_vertex",
        ShaderStage::Vertex,
        [1, 1, 1],
        Vec::new(),
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}

/// Builds the RDNA2 machine-word stream for the 3D Fragment shader:
/// - `v[0..1]`: `Location 0` interpolated `vec2` UV
/// - `v[4..7]`: `Location 1` interpolated `vec4` vertex lighting/color
/// - `s[0..3]` (`binding 0`): `SampledImage2d`, `s[4..7]` (`binding 1`): `Sampler`
///
/// Samples the 2D texture via `IMAGE_SAMPLE_LZ` (`OpImageSampleExplicitLod`), modulates RGBA by
/// interpolated lighting color, and exports `MRT0` (`Location 0` `vec4`).
#[must_use]
pub fn build_rdna2_3d_fragment_program() -> Vec<u32> {
    let mut enc = Rdna2Encoder::new();
    enc.image_sample_lz(12, 0, 0, 4, 0xF);
    enc.v_mul_f32(16, Rdna2Operand::Vgpr(12), 4);
    enc.v_mul_f32(17, Rdna2Operand::Vgpr(13), 5);
    enc.v_mul_f32(18, Rdna2Operand::Vgpr(14), 6);
    enc.v_mul_f32(19, Rdna2Operand::Vgpr(15), 7);
    enc.exp(0, 0xF, false, true, [16, 17, 18, 19]);
    enc.s_endpgm();
    enc.finish()
}

/// Compiles the paired 3D RDNA2 Fragment shader (`OpExecutionModel Fragment` with
/// `OpImageSampleExplicitLod` + lighting modulation) to SPIR-V 1.5.
pub fn compile_m4_3d_fragment_shader(
    wave_target: WaveTarget,
    recorder: Option<&FlightRecorder>,
) -> Result<CompiledRdna2Shader, RexsError> {
    let words = build_rdna2_3d_fragment_program();
    let stage_inputs = [
        StageInputAttr {
            location: 0,
            ty: IrType::Vec2F32,
            base_vgpr: 0,
        },
        StageInputAttr {
            location: 1,
            ty: IrType::Vec4F32,
            base_vgpr: 4,
        },
    ];
    let bindings = vec![
        BindingDesc {
            set: 0,
            binding: 0,
            kind: BindingKind::SampledImage2d,
            name: "pooled_tex2d".to_owned(),
        },
        BindingDesc {
            set: 0,
            binding: 1,
            kind: BindingKind::Sampler,
            name: "linear_sampler".to_owned(),
        },
    ];
    compile_rdna2_to_spirv_with_inputs(
        "m4_rdna2_3d_fragment",
        ShaderStage::Fragment,
        [1, 1, 1],
        bindings,
        &stage_inputs,
        &words,
        wave_target,
        recorder,
    )
}
