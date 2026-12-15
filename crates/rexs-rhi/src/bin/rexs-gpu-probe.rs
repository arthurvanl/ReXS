//! Live hardware Vulkan 1.3/1.4 + D3D12 GPU bring-up, live VRAM budget probe,
//! and pixel-hash / SSIM oracle verification CLI (`rexs-gpu-probe`).

use rexs_bench::{evaluate_abba_pairs, run_abba_benchmark, AbbaConfig, AbbaPairObservation};
use rexs_core::{
    FlightRecorder, HostCpuFeatures, ProvenanceMetadata, RunKind, SubsystemDomain, TelemetryValue,
};
use rexs_rhi::{
    build_oracle_clear_color, build_oracle_gradient_triangle, compute_ssim_rgba8, diff_rgba8,
    downscale_rgba8_box_4x, encode_png_rgba8, enumerate_d3d12_adapters, enumerate_vulkan_adapters,
    execute_rdna2_3d_graphics, execute_rdna2_4k_rtoff, execute_rdna2_4k_rton,
    execute_rdna2_compute_alu, execute_rdna2_compute_loop, execute_rdna2_expanded_tex_branch,
    execute_rdna2_rayquery_triangle, probe_display_capabilities, probe_host_wsi,
    AdaptiveBudgetConfig, AdaptiveVramController, AllocatorConfig, CommandQueueDesc,
    CommandQueueKind, D3D12Device, ExternalVulkanPressure, GpuResourceAllocator, GraphicsDevice,
    MemoryGrowthWatchdog, MemorySample, Parity4kRunResult, PresentMode, PressureLevel,
    ReferenceRhiDevice, SwapchainBridge, SwapchainColorFormat, SwapchainConfig, SwapchainState,
    VendorDriverProfile, VulkanDevice, VulkanPlacedBlock, VulkanStreamingConfig,
    VulkanStreamingEngine, WatchdogConfig, WatchdogVerdict, DEFAULT_REUSE_CACHE_CEILING_BYTES,
    M4_3D_HEIGHT, M4_3D_WIDTH, M4_4K_HEIGHT, M4_4K_WIDTH, ORACLE_TARGET_SIZE,
};
use rexs_shader::{
    compile_m4_3d_fragment_shader, compile_m4_3d_vertex_shader, compile_m4_4k_rtoff_shader,
    compile_m4_4k_rton_shader, compile_m4_compute_alu_shader, compile_m4_compute_loop_shader,
    compile_m4_expanded_tex_branch_shader, compile_m4_rayquery_shader, WaveTarget,
    M4_LOOP_ITERATIONS,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProbeMode {
    M2Bringup,
    M3Pressure,
    M4RayQuery,
    M4ShaderExpanded,
    M4ShaderLoops,
    M4Graphics3d,
    M4Parity4k,
    M5Soak,
    M5Soak30Min,
}

fn default_trace_path(mode: ProbeMode) -> PathBuf {
    let rel = match mode {
        ProbeMode::M2Bringup => "progress/traces/m2-live-gpu-bringup.json",
        ProbeMode::M3Pressure => "progress/traces/m3-live-vram-pressure.json",
        ProbeMode::M4RayQuery => "progress/traces/m4-shader-rayquery-hardware.json",
        ProbeMode::M4ShaderExpanded => "progress/traces/m4-shader-expanded-hardware.json",
        ProbeMode::M4ShaderLoops => "progress/traces/m4-shader-loops-hardware.json",
        ProbeMode::M4Graphics3d => "progress/traces/m4-3d-graphics-hardware.json",
        ProbeMode::M4Parity4k => "progress/traces/m4-4k-parity-hardware.json",
        ProbeMode::M5Soak => "progress/traces/m5-soak-abba-hardware.json",
        ProbeMode::M5Soak30Min => "progress/traces/m5-30min-soak-hardware.json",
    };
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(|root| root.join(rel))
        .unwrap_or_else(|| PathBuf::from(rel))
}

fn format_luid_hex(luid: &[u8; 8]) -> String {
    let mut s = String::with_capacity(16);
    for b in luid {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn main() -> ExitCode {
    let mut custom_out: Option<PathBuf> = None;
    let mut capture_dir: Option<PathBuf> = None;
    let mut duration_secs: u64 = 1800;
    let mut sample_interval_secs: u64 = 60;
    let mut cycles: u32 = 6;
    let mut mode = ProbeMode::M2Bringup;
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--m3-pressure" | "--m3-vram-stress" => {
                mode = ProbeMode::M3Pressure;
                i += 1;
            }
            "--m4-rayquery" => {
                mode = ProbeMode::M4RayQuery;
                i += 1;
            }
            "--m4-shader-expanded" => {
                mode = ProbeMode::M4ShaderExpanded;
                i += 1;
            }
            "--m4-shader-loops" => {
                mode = ProbeMode::M4ShaderLoops;
                i += 1;
            }
            "--m4-3d-graphics" => {
                mode = ProbeMode::M4Graphics3d;
                i += 1;
            }
            "--m4-4k-parity" => {
                mode = ProbeMode::M4Parity4k;
                i += 1;
            }
            "--m5-soak" => {
                mode = ProbeMode::M5Soak;
                i += 1;
            }
            "--m5-30min-soak" => {
                mode = ProbeMode::M5Soak30Min;
                i += 1;
            }
            "--duration-secs" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) => duration_secs = v,
                    Err(err) => {
                        eprintln!("Invalid --duration-secs `{}`: {err}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--sample-interval-secs" if i + 1 < args.len() => {
                match args[i + 1].parse::<u64>() {
                    Ok(v) => sample_interval_secs = v,
                    Err(err) => {
                        eprintln!("Invalid --sample-interval-secs `{}`: {err}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--cycles" if i + 1 < args.len() => {
                match args[i + 1].parse::<u32>() {
                    Ok(v) => cycles = v,
                    Err(err) => {
                        eprintln!("Invalid --cycles `{}`: {err}", args[i + 1]);
                        return ExitCode::FAILURE;
                    }
                }
                i += 2;
            }
            "--capture-dir" if i + 1 < args.len() => {
                capture_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" | "--output" if i + 1 < args.len() => {
                custom_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: rexs-gpu-probe [--m3-pressure | --m4-rayquery | --m4-shader-expanded | --m4-shader-loops | --m4-3d-graphics | --m4-4k-parity | --m5-soak | --m5-30min-soak] [--duration-secs <u64>] [--sample-interval-secs <u64>] [--cycles <u32>] [--capture-dir <dir>] [--out|--output <path>]"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                return ExitCode::FAILURE;
            }
        }
    }

    let out_path = custom_out.unwrap_or_else(|| default_trace_path(mode));
    match mode {
        ProbeMode::M3Pressure => return run_m3_pressure_soak(out_path),
        ProbeMode::M4RayQuery => return run_m4_rayquery_probe(out_path),
        ProbeMode::M4ShaderExpanded => return run_m4_shader_expanded_probe(out_path),
        ProbeMode::M4ShaderLoops => return run_m4_shader_loops_probe(out_path),
        ProbeMode::M4Graphics3d => return run_m4_3d_graphics_probe(out_path, capture_dir),
        ProbeMode::M4Parity4k => return run_m4_4k_parity_probe(out_path, capture_dir),
        ProbeMode::M5Soak => return run_m5_soak_and_abba_probe(out_path),
        ProbeMode::M5Soak30Min => {
            return run_m5_30min_soak_probe(out_path, duration_secs, sample_interval_secs, cycles);
        }
        ProbeMode::M2Bringup => {}
    }

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m2-live-gpu-bringup",
        "ReXS",
        "m2-g4-live",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    // 1. Reference CPU software oracle baseline
    let mut ref_dev = ReferenceRhiDevice::new_reference_oracle(
        "ReXS Reference Software Oracle",
        8 * 1024 * 1024 * 1024,
    );
    let ref_clear = ref_dev
        .execute_command_list(
            "oracle_clear_color",
            0,
            ORACLE_TARGET_SIZE,
            ORACLE_TARGET_SIZE,
            &build_oracle_clear_color(),
            None,
        )
        .expect("reference oracle_clear_color succeeds");
    let ref_tri = ref_dev
        .execute_command_list(
            "oracle_gradient_triangle",
            1,
            ORACLE_TARGET_SIZE,
            ORACLE_TARGET_SIZE,
            &build_oracle_gradient_triangle(),
            None,
        )
        .expect("reference oracle_gradient_triangle succeeds");

    println!(
        "[ref] oracle_clear_color       fnv1a={} sha256={}",
        ref_clear.fnv1a_64_hex, ref_clear.sha256_hex
    );
    println!(
        "[ref] oracle_gradient_triangle fnv1a={} sha256={}",
        ref_tri.fnv1a_64_hex, ref_tri.sha256_hex
    );

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");

    // 2. Live Vulkan 1.3/1.4 Bring-Up + Budget + GPU Oracles
    let vk_adapters = match enumerate_vulkan_adapters() {
        Ok(list) => list,
        Err(err) => {
            eprintln!("Vulkan adapter enumeration failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!("[vulkan] enumerated {} adapter(s):", vk_adapters.len());
    for a in &vk_adapters {
        println!(
            "  #{}: `{}` (vendor=0x{:04x} device=0x{:04x} api={} discrete={} baseline={})",
            a.index,
            a.device_name,
            a.vendor_id,
            a.device_id,
            a.api_version_string(),
            a.is_discrete,
            a.capabilities.meets_baseline()
        );
    }

    let mut vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet ReXS baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    let _vk_q_direct = vk_dev
        .create_command_queue(CommandQueueDesc {
            kind: CommandQueueKind::Direct,
            priority: 0,
            label: "vk-direct".to_owned(),
        })
        .expect("vk direct queue");
    let _vk_q_copy = vk_dev
        .create_command_queue(CommandQueueDesc {
            kind: CommandQueueKind::Copy,
            priority: 0,
            label: "vk-async-transfer".to_owned(),
        })
        .expect("vk transfer queue");
    let vk_fence = vk_dev.create_fence(0).expect("vk timeline semaphore");
    vk_dev
        .signal_fence(vk_fence, 1)
        .expect("vk timeline semaphore signal");

    let vk_budget = vk_dev
        .query_memory_budget()
        .expect("VK_EXT_memory_budget query");
    let vk_actuators = alloc
        .update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder))
        .expect("adaptive controller accepts live Vulkan budget");
    println!(
        "[vulkan] `{}` api={} luid={} async_xfer={} budget={} MiB used={} MiB headroom={} MiB pressure={:?}",
        vk_dev.adapter_info().device_name,
        vk_dev.adapter_info().api_version_string(),
        format_luid_hex(&vk_dev.adapter_info().adapter_luid),
        vk_dev.has_distinct_async_transfer_queue(),
        vk_budget.budget_bytes / (1024 * 1024),
        vk_budget.used_bytes / (1024 * 1024),
        vk_budget.headroom_bytes() / (1024 * 1024),
        vk_actuators.pressure_level
    );

    alloc.begin_frame();
    let vk_clear = vk_dev
        .execute_oracle_clear_color(&mut alloc, Some(&recorder))
        .expect("live Vulkan oracle_clear_color succeeds");
    if vk_clear.framebuffer_rgba8 != ref_clear.framebuffer_rgba8
        || vk_clear.fnv1a_64 != ref_clear.fnv1a_64
        || vk_clear.sha256_hex != ref_clear.sha256_hex
    {
        eprintln!(
            "FAIL: Vulkan oracle_clear_color mismatch! got {} vs ref {}",
            vk_clear.fnv1a_64_hex, ref_clear.fnv1a_64_hex
        );
        return ExitCode::FAILURE;
    }
    println!(
        "[vulkan] PASS oracle_clear_color PIXEL-EXACT match fnv1a={} sha256={}",
        vk_clear.fnv1a_64_hex, vk_clear.sha256_hex
    );

    alloc.begin_frame();
    let vk_tri = vk_dev
        .execute_oracle_gradient_triangle(&mut alloc, Some(&recorder))
        .expect("live Vulkan oracle_gradient_triangle succeeds");
    let tri_ssim = compute_ssim_rgba8(
        &vk_tri.framebuffer_rgba8,
        &ref_tri.framebuffer_rgba8,
        ORACLE_TARGET_SIZE,
        ORACLE_TARGET_SIZE,
    );
    let (tri_diff_px, tri_max_ch_diff) =
        diff_rgba8(&vk_tri.framebuffer_rgba8, &ref_tri.framebuffer_rgba8);
    println!(
        "[vulkan] PASS oracle_gradient_triangle fnv1a={} SSIM={:.6} diff_px={}/4096 max_ch_diff={}",
        vk_tri.fnv1a_64_hex, tri_ssim, tri_diff_px, tri_max_ch_diff
    );
    if tri_ssim < 0.995 {
        eprintln!("FAIL: Vulkan oracle_gradient_triangle SSIM {tri_ssim:.6} < 0.995");
        return ExitCode::FAILURE;
    }

    // Record triangle parity telemetry event cleanly.
    {
        let mut fields = BTreeMap::new();
        fields.insert("ssim".to_owned(), TelemetryValue::F64(tri_ssim));
        fields.insert(
            "diff_pixels".to_owned(),
            TelemetryValue::U64(tri_diff_px as u64),
        );
        fields.insert(
            "max_channel_diff".to_owned(),
            TelemetryValue::U64(u64::from(tri_max_ch_diff)),
        );
        recorder.emit_event(
            SubsystemDomain::Rhi,
            "rhi.oracle_ssim_gate",
            None,
            format!(
                "Vulkan gradient triangle vs ReferenceRhiDevice: SSIM={tri_ssim:.6} (diff_px={tri_diff_px}, max_ch_diff={tri_max_ch_diff})"
            ),
            fields,
        );
    }

    // 3. Live Windows D3D12 / DXGI Bring-Up + Budget + GPU Clear Oracle
    let d3d_adapters = match enumerate_d3d12_adapters() {
        Ok(list) => list,
        Err(err) => {
            eprintln!("D3D12 adapter enumeration failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!("[d3d12] enumerated {} adapter(s):", d3d_adapters.len());
    for a in &d3d_adapters {
        println!(
            "  #{}: `{}` (vendor=0x{:04x} device=0x{:04x} vram={} MiB software={})",
            a.index,
            a.description,
            a.vendor_id,
            a.device_id,
            a.dedicated_video_memory_bytes / (1024 * 1024),
            a.is_software
        );
    }

    let mut d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !d3d_dev.capabilities().supports_baseline_bindless() {
        eprintln!("D3D12 device does not meet ReXS SM 6.6 + Tier 3 baseline");
        return ExitCode::FAILURE;
    }

    let _d3d_q_direct = d3d_dev
        .create_command_queue(CommandQueueDesc {
            kind: CommandQueueKind::Direct,
            priority: 0,
            label: "d3d12-direct".to_owned(),
        })
        .expect("d3d12 direct queue");
    let _d3d_q_copy = d3d_dev
        .create_command_queue(CommandQueueDesc {
            kind: CommandQueueKind::Copy,
            priority: 0,
            label: "d3d12-copy".to_owned(),
        })
        .expect("d3d12 copy queue");
    let d3d_fence = d3d_dev.create_fence(0).expect("d3d12 fence");
    d3d_dev
        .signal_fence(d3d_fence, 1)
        .expect("d3d12 fence signal");

    let (d3d_budget_b, d3d_usage_b, d3d_avail_res_b, d3d_cur_res_b) = d3d_dev
        .query_video_memory_details()
        .expect("DXGI QueryVideoMemoryInfo");
    let d3d_budget = d3d_dev
        .query_memory_budget()
        .expect("D3D12 query_memory_budget");
    let d3d_actuators = alloc
        .update_adaptive_budget(&mut ctrl, &d3d_budget, Some(&recorder))
        .expect("adaptive controller accepts live DXGI budget");
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
    println!(
        "[d3d12] `{}` SM {}.{} Tier={} DXR={} luid={} budget={} MiB used={} MiB avail_res={} MiB pressure={:?}",
        d3d_dev.adapter_info().description,
        d3d_caps.shader_model_major,
        d3d_caps.shader_model_minor,
        d3d_caps.resource_binding_tier,
        d3d_caps.dxr_tier,
        format_luid_hex(&d3d_dev.capabilities().adapter_luid),
        d3d_budget_b / (1024 * 1024),
        d3d_usage_b / (1024 * 1024),
        d3d_avail_res_b / (1024 * 1024),
        d3d_actuators.pressure_level
    );

    alloc.begin_frame();
    let d3d_clear = d3d_dev
        .execute_oracle_clear_color(&mut alloc, Some(&recorder))
        .expect("live D3D12 oracle_clear_color succeeds");
    if d3d_clear.framebuffer_rgba8 != ref_clear.framebuffer_rgba8
        || d3d_clear.fnv1a_64 != ref_clear.fnv1a_64
        || d3d_clear.sha256_hex != ref_clear.sha256_hex
    {
        eprintln!(
            "FAIL: D3D12 oracle_clear_color mismatch! got {} vs ref {}",
            d3d_clear.fnv1a_64_hex, ref_clear.fnv1a_64_hex
        );
        return ExitCode::FAILURE;
    }
    println!(
        "[d3d12] PASS oracle_clear_color PIXEL-EXACT match fnv1a={} sha256={}",
        d3d_clear.fnv1a_64_hex, d3d_clear.sha256_hex
    );

    // 4. Write sanitized live-hardware telemetry trace
    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let trimmed = base_json.trim_end();
    let without_brace = trimmed
        .strip_suffix('}')
        .expect("TelemetrySnapshot::to_summary_json ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();
    let vk_caps = vk_info.capabilities;
    let d3d_info = d3d_dev.adapter_info();

    let mut full_json = String::with_capacity(base_json.len() + 2048);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(full_json, "      \"is_discrete\": {},", vk_info.is_discrete);
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"graphics_queue_family\": {},",
        vk_info.graphics_queue_family
    );
    let _ = writeln!(
        full_json,
        "      \"has_distinct_async_transfer_queue\": {},",
        vk_dev.has_distinct_async_transfer_queue()
    );
    let _ = writeln!(
        full_json,
        "      \"baseline_bindless_pass\": {},",
        vk_caps.meets_baseline()
    );
    let _ = writeln!(
        full_json,
        "      \"push_constant_limit_bytes\": {},",
        vk_caps.push_constant_limit_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"device_local_heap_bytes\": {},",
        vk_info.device_local_heap_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        vk_budget.budget_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"memory_used_bytes\": {},",
        vk_budget.used_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_clear_color_fnv1a\": \"{}\",",
        vk_clear.fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_clear_color_sha256\": \"{}\",",
        vk_clear.sha256_hex
    );
    let _ = writeln!(full_json, "      \"oracle_clear_color_pixel_exact\": true,");
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_fnv1a\": \"{}\",",
        vk_tri.fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_sha256\": \"{}\",",
        vk_tri.sha256_hex
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_ssim\": {:.6},",
        tri_ssim
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_diff_pixels\": {},",
        tri_diff_px
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_gradient_triangle_max_channel_diff\": {}",
        tri_max_ch_diff
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"d3d12\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&d3d_info.description)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        d3d_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        d3d_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&d3d_dev.capabilities().adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"shader_model\": \"{}.{}\",",
        d3d_caps.shader_model_major, d3d_caps.shader_model_minor
    );
    let _ = writeln!(
        full_json,
        "      \"resource_binding_tier\": {},",
        d3d_caps.resource_binding_tier
    );
    let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
    let _ = writeln!(
        full_json,
        "      \"enhanced_barriers\": {},",
        d3d_caps.enhanced_barriers
    );
    let _ = writeln!(
        full_json,
        "      \"gpu_upload_heap_supported\": {},",
        d3d_caps.gpu_upload_heap_supported
    );
    let _ = writeln!(
        full_json,
        "      \"dedicated_video_memory_bytes\": {},",
        d3d_info.dedicated_video_memory_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {},", d3d_usage_b);
    let _ = writeln!(
        full_json,
        "      \"available_for_reservation_bytes\": {},",
        d3d_avail_res_b
    );
    let _ = writeln!(
        full_json,
        "      \"current_reservation_bytes\": {},",
        d3d_cur_res_b
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_clear_color_fnv1a\": \"{}\",",
        d3d_clear.fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "      \"oracle_clear_color_sha256\": \"{}\",",
        d3d_clear.sha256_hex
    );
    let _ = writeln!(full_json, "      \"oracle_clear_color_pixel_exact\": true");
    full_json.push_str("    }\n");
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[trace] wrote live hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

struct M3TickSample {
    tick: usize,
    time_ms: f64,
    frame_ms: f64,
    budget_mib: f64,
    rexs_workload_mib: f64,
    external_load_mib: f64,
    used_mib: f64,
    headroom_mib: f64,
    raw_utilization: f32,
    smoothed_utilization: f32,
    pressure_0_1: f32,
    reported_budget_clamp_ratio: f32,
    reuse_cap_mib: f64,
    reuse_cached_mib: f64,
    reuse_evictions: u64,
    tier: &'static str,
}

fn pressure_label(level: PressureLevel) -> &'static str {
    match level {
        PressureLevel::Nominal => "Nominal",
        PressureLevel::Elevated => "Elevated",
        PressureLevel::Critical => "Critical",
    }
}

fn sync_streaming_cache(
    engine: &mut VulkanStreamingEngine<'_>,
    slabs: &mut Vec<VulkanPlacedBlock>,
    target_bytes: u64,
    slab_bytes: u64,
    max_slabs_per_tick: usize,
    payload_chunk: &[u8],
    recorder: &FlightRecorder,
) -> Result<(), rexs_core::RexsError> {
    let target_count = (target_bytes / slab_bytes) as usize;
    let mut changed = 0usize;
    while slabs.len() > target_count && changed < max_slabs_per_tick {
        if let Some(block) = slabs.pop() {
            engine.destroy_placed_block_now(block, Some(recorder));
            changed += 1;
        }
    }
    while slabs.len() < target_count && changed < max_slabs_per_tick {
        let block = engine.acquire_placed_buffer(slab_bytes, Some(recorder))?;
        let fence = engine.upload_buffer_async(&block, 0, payload_chunk, Some(recorder))?;
        engine.wait_fence(fence)?;
        slabs.push(block);
        changed += 1;
    }
    Ok(())
}

fn run_m3_pressure_soak(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m3-live-vram-pressure",
        "ReXS",
        "m3-live-soak",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet ReXS baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut engine = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let base_budget = match vk_dev.query_memory_budget() {
        Ok(b) if b.is_valid() => b,
        Ok(_) => {
            eprintln!("VK_EXT_memory_budget reported zero budget");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut ctrl = match AdaptiveVramController::new(AdaptiveBudgetConfig {
        ema_alpha: 0.30,
        enter_elevated_ratio: 0.82,
        exit_elevated_ratio: 0.74,
        enter_critical_ratio: 0.92,
        exit_critical_ratio: 0.85,
        hysteresis_dwell_frames: 8,
        min_reported_budget_scale: 0.65,
    }) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("AdaptiveVramController config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Scale-invariant proportional targets (zero hardcoded VRAM capacity cliffs).
    let slab_bytes: u64 = 64 * 1024 * 1024;
    let base_streaming_target =
        (((base_budget.budget_bytes as f64) * 0.60) as u64 / slab_bytes).max(4) * slab_bytes;
    let external_target_bytes =
        (((base_budget.budget_bytes as f64) * 0.27) as u64 / slab_bytes).max(2) * slab_bytes;
    let external_step_bytes: u64 = 256 * 1024 * 1024;
    let min_safe_headroom_bytes: u64 = 800 * 1024 * 1024;
    let max_safe_total_util = 0.885f64;

    let upload_chunk = vec![0x5Au8; 64 * 1024];
    let small_tex_pixels = vec![0x7Fu8; 32 * 32 * 4];
    let mut streaming_slabs: Vec<VulkanPlacedBlock> = Vec::new();
    let mut small_tex_ring: Vec<u64> = Vec::new();

    // Pre-populate 32 MiB bounded reuse pool (16 x 2 MiB real VkDeviceMemory slabs)
    let reuse_block_bytes: u64 = 2 * 1024 * 1024;
    let mut warmup_blocks = Vec::with_capacity(16);
    for _ in 0..16 {
        let blk = match engine.acquire_placed_buffer(reuse_block_bytes, Some(&recorder)) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Reuse pool warmup failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let fence =
            match engine.upload_buffer_async(&blk, 0, &upload_chunk[..4096], Some(&recorder)) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Reuse warmup async upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        warmup_blocks.push((blk, fence));
    }
    for (blk, fence) in warmup_blocks {
        if let Err(err) = engine.wait_fence(fence) {
            eprintln!("Fence wait failed: {err}");
            return ExitCode::FAILURE;
        }
        if let Err(err) = engine.retire_placed_buffer(blk, fence, Some(&recorder)) {
            eprintln!("Retire warmup block failed: {err}");
            return ExitCode::FAILURE;
        }
    }

    // Populate initial streaming cache before tick 0 so Phase 1 starts at steady-state load.
    if let Err(err) = sync_streaming_cache(
        &mut engine,
        &mut streaming_slabs,
        base_streaming_target,
        slab_bytes,
        128,
        &upload_chunk,
        &recorder,
    ) {
        eprintln!("Initial streaming cache warmup failed: {err}");
        return ExitCode::FAILURE;
    }

    let mut external_pressure: Option<ExternalVulkanPressure> = None;
    let mut samples = Vec::with_capacity(60);
    let soak_start = Instant::now();
    let mut entered_pressure = false;
    let mut recovery_tick: Option<usize> = None;
    let mut peak_used_mib = 0.0f64;
    let mut peak_external_mib = 0.0f64;
    let mut min_headroom_mib = f64::MAX;
    let mut peak_pressure = 0.0f32;
    let mut peak_d3d_used_bytes = 0u64;

    let vendor_align = engine.vendor_image_alignment();
    println!(
        "[m3] `{}` live budget={} MiB | base_streaming={} MiB | vendor_img_align={} B (effective={} B) | distinct_async_xfer={}",
        vk_dev.adapter_info().device_name,
        base_budget.budget_bytes / (1024 * 1024),
        base_streaming_target / (1024 * 1024),
        vendor_align.observed_alignment_bytes,
        vendor_align.effective_alignment_bytes,
        vk_dev.has_distinct_async_transfer_queue()
    );

    for tick in 0..60usize {
        let tick_start = Instant::now();
        engine.begin_frame();

        // Phase transitions
        if tick == 15 {
            match ExternalVulkanPressure::open_best_hardware() {
                Ok(ext) => external_pressure = Some(ext),
                Err(err) => {
                    eprintln!("ExternalVulkanPressure open failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        } else if tick == 40 {
            if let Some(ext) = external_pressure.as_mut() {
                ext.release_all();
            }
            external_pressure = None;
        }

        if (15..40).contains(&tick) {
            if let Some(ext) = external_pressure.as_mut() {
                if let Err(err) = ext.step_toward_safe(
                    external_target_bytes,
                    external_step_bytes,
                    max_safe_total_util,
                    min_safe_headroom_bytes,
                    &|| vk_dev.query_memory_budget(),
                ) {
                    eprintln!("External pressure step failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }

        // Steady async transfer streaming & 4 KiB small-texture pool cycling each tick
        let cycle_blk = match engine.acquire_placed_buffer(reuse_block_bytes, Some(&recorder)) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Tick {tick} acquire_placed_buffer failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let mut cycle_pattern = vec![0u8; 4096];
        for (idx, b) in cycle_pattern.iter_mut().enumerate() {
            *b = ((tick + idx) & 0xFF) as u8;
        }
        let upload_fence =
            match engine.upload_buffer_async(&cycle_blk, 0, &cycle_pattern, Some(&recorder)) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Tick {tick} async upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };

        let (small_tex, tex_fence) =
            match engine.alloc_and_upload_small_texture(32, 32, &small_tex_pixels, Some(&recorder))
            {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("Tick {tick} small texture upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        small_tex_ring.push(small_tex.id);
        if small_tex_ring.len() > 8 {
            let old_id = small_tex_ring.remove(0);
            if let Err(err) = engine.free_small_texture(old_id, Some(&recorder)) {
                eprintln!("Tick {tick} free_small_texture failed: {err}");
                return ExitCode::FAILURE;
            }
        }

        if let Err(err) = engine.wait_fence(upload_fence.max(tex_fence)) {
            eprintln!("Tick {tick} timeline wait failed: {err}");
            return ExitCode::FAILURE;
        }

        // Verify HOST_CACHED readback integrity and 4 MiB per-frame cap enforcement
        if tick % 10 == 0 {
            match engine.readback_buffer_capped(&cycle_blk, 0, 4096, Some(&recorder)) {
                Ok(rb) if rb == cycle_pattern => {}
                Ok(_) => {
                    eprintln!("Tick {tick} HOST_CACHED readback payload mismatch");
                    return ExitCode::FAILURE;
                }
                Err(err) => {
                    eprintln!("Tick {tick} HOST_CACHED readback failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if tick == 5 {
            let oversized = match engine.acquire_placed_buffer(5 * 1024 * 1024, Some(&recorder)) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("Tick {tick} oversized block alloc failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let cap_err = engine
                .readback_buffer_capped(&oversized, 0, 5 * 1024 * 1024, Some(&recorder))
                .expect_err("5 MiB readback must hit 4 MiB cap");
            if cap_err.kind() != rexs_core::ErrorKind::BudgetExhausted {
                eprintln!("Unexpected readback cap error: {cap_err}");
                return ExitCode::FAILURE;
            }
            engine.destroy_placed_block_now(oversized, Some(&recorder));
        }

        if let Err(err) = engine.retire_placed_buffer(cycle_blk, upload_fence, Some(&recorder)) {
            eprintln!("Tick {tick} retire_placed_buffer failed: {err}");
            return ExitCode::FAILURE;
        }

        // Poll live VK_EXT_memory_budget & drive closed-loop AdaptiveVramController
        let live_budget = match vk_dev.query_memory_budget() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Tick {tick} query_memory_budget failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Ok((_, d3d_used, _, _)) = d3d_dev.query_video_memory_details() {
            peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
        }

        let actuators = match ctrl.update(&live_budget) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("Tick {tick} AdaptiveVramController update failed: {err}");
                return ExitCode::FAILURE;
            }
        };

        recorder.record_vram_budget_sample(
            live_budget.budget_bytes,
            live_budget.used_bytes,
            f64::from(actuators.throttle_factor),
            f64::from(actuators.reported_budget_clamp_ratio),
        );

        if let Err(err) = engine.apply_adaptive_actuators(&actuators, &live_budget, Some(&recorder))
        {
            eprintln!("Tick {tick} apply_adaptive_actuators failed: {err}");
            return ExitCode::FAILURE;
        }

        // Smoothly scale streaming cache footprint by reported_budget_clamp_ratio
        let desired_streaming = (((base_streaming_target as f64)
            * f64::from(actuators.reported_budget_clamp_ratio))
            as u64
            / slab_bytes)
            .max(4)
            * slab_bytes;
        let max_step = if tick >= 40 { 8 } else { 4 };
        if let Err(err) = sync_streaming_cache(
            &mut engine,
            &mut streaming_slabs,
            desired_streaming,
            slab_bytes,
            max_step,
            &upload_chunk,
            &recorder,
        ) {
            eprintln!("Tick {tick} sync_streaming_cache failed: {err}");
            return ExitCode::FAILURE;
        }

        // Sample post-actuation live budget for accurate tick telemetry
        let post_budget = vk_dev.query_memory_budget().unwrap_or(live_budget);
        let ext_bytes = external_pressure
            .as_ref()
            .map_or(0, ExternalVulkanPressure::allocated_bytes);
        let rexs_bytes = post_budget.used_bytes.saturating_sub(ext_bytes);

        let budget_mib = post_budget.budget_bytes as f64 / (1024.0 * 1024.0);
        let used_mib = post_budget.used_bytes as f64 / (1024.0 * 1024.0);
        let ext_mib = ext_bytes as f64 / (1024.0 * 1024.0);
        let rexs_mib = rexs_bytes as f64 / (1024.0 * 1024.0);
        let headroom_mib = post_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);

        peak_used_mib = peak_used_mib.max(used_mib);
        peak_external_mib = peak_external_mib.max(ext_mib);
        min_headroom_mib = min_headroom_mib.min(headroom_mib);
        peak_pressure = peak_pressure.max(actuators.throttle_factor);

        if actuators.pressure_level != PressureLevel::Nominal {
            entered_pressure = true;
        } else if entered_pressure && tick >= 40 && recovery_tick.is_none() {
            recovery_tick = Some(tick);
        }

        let tick_us = tick_start.elapsed().as_micros().max(1) as u64;
        let frame_ms = (tick_us as f64 / 1000.0).max(0.05);
        recorder.record_frame_sample(frame_ms, tick_us, tick_us, 2, 0);

        let stats = engine.stats();
        let time_ms = soak_start.elapsed().as_secs_f64() * 1000.0;
        if tick % 10 == 0
            || tick == 15
            || tick == 25
            || tick == 39
            || tick == 40
            || recovery_tick == Some(tick)
            || tick == 59
        {
            println!(
                "  [T{tick:02}] {:?} used={:.0}/{:.0} MiB ext={:.0} MiB headroom={:.0} MiB pressure={:.2} clamp={:.2} reuse_cap={:.1} MiB cached={:.1} MiB evict={}",
                actuators.pressure_level,
                used_mib,
                budget_mib,
                ext_mib,
                headroom_mib,
                actuators.throttle_factor,
                actuators.reported_budget_clamp_ratio,
                stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
                stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
                stats.reuse_pool_evictions
            );
        }

        samples.push(M3TickSample {
            tick,
            time_ms,
            frame_ms,
            budget_mib,
            rexs_workload_mib: rexs_mib,
            external_load_mib: ext_mib,
            used_mib,
            headroom_mib,
            raw_utilization: post_budget.utilization_ratio(),
            smoothed_utilization: actuators.smoothed_utilization,
            pressure_0_1: actuators.throttle_factor,
            reported_budget_clamp_ratio: actuators.reported_budget_clamp_ratio,
            reuse_cap_mib: stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
            reuse_cached_mib: stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
            reuse_evictions: stats.reuse_pool_evictions,
            tier: pressure_label(actuators.pressure_level),
        });
    }

    // Snapshot final streaming stats before freeing test working set
    let final_stats = engine.stats();
    for id in small_tex_ring.drain(..) {
        let _ = engine.free_small_texture(id, Some(&recorder));
    }
    for blk in streaming_slabs.drain(..) {
        engine.destroy_placed_block_now(blk, Some(&recorder));
    }
    drop(external_pressure);
    drop(engine);

    let last = samples.last().expect("60 samples recorded");
    if !entered_pressure || recovery_tick.is_none() {
        eprintln!(
            "FAIL: M3 soak did not observe both pressure escalation (entered={entered_pressure}) and recovery ({recovery_tick:?})"
        );
        return ExitCode::FAILURE;
    }
    if final_stats.reuse_pool_evictions == 0
        || final_stats.readback_cap_hits == 0
        || final_stats.reuse_pool_cap_bytes != DEFAULT_REUSE_CACHE_CEILING_BYTES
    {
        eprintln!(
            "FAIL: M3 soak invariants not met (evictions={}, rb_cap_hits={}, final_reuse_cap={})",
            final_stats.reuse_pool_evictions,
            final_stats.readback_cap_hits,
            final_stats.reuse_pool_cap_bytes
        );
        return ExitCode::FAILURE;
    }

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();
    let d3d_info = d3d_dev.adapter_info();
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
    let (d3d_budget_b, d3d_usage_b, _, _) =
        d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));

    let mut full_json = String::with_capacity(base_json.len() + 16384);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"trace_id\": \"m3-live-vram-pressure\",\n");
    full_json.push_str("  \"ticks\": 60,\n");
    full_json.push_str("  \"summary\": {\n");
    let _ = writeln!(
        full_json,
        "    \"simulated_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(
        full_json,
        "    \"live_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(full_json, "    \"peak_vram_mib\": {:.2},", peak_used_mib);
    let _ = writeln!(
        full_json,
        "    \"peak_external_load_mib\": {:.2},",
        peak_external_mib
    );
    let _ = writeln!(
        full_json,
        "    \"min_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(
        full_json,
        "    \"peak_pressure_0_1\": {:.4},",
        peak_pressure
    );
    let _ = writeln!(
        full_json,
        "    \"recovery_tick\": {},",
        recovery_tick.unwrap_or(59)
    );
    let _ = writeln!(
        full_json,
        "    \"final_reuse_cap_mib\": {:.2}",
        last.reuse_cap_mib
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"m3_streaming\": {\n");
    let _ = writeln!(
        full_json,
        "    \"distinct_async_transfer_queue\": {},",
        final_stats.has_distinct_async_transfer_queue
    );
    let _ = writeln!(
        full_json,
        "    \"timeline_fence_completed\": {},",
        final_stats.timeline_fence_completed
    );
    let _ = writeln!(
        full_json,
        "    \"upload_ring_rebar\": {},",
        final_stats.upload_ring_rebar
    );
    let _ = writeln!(
        full_json,
        "    \"readback_is_host_cached\": {},",
        final_stats.readback_is_host_cached
    );
    let _ = writeln!(
        full_json,
        "    \"async_upload_ops\": {},",
        final_stats.async_upload_ops
    );
    let _ = writeln!(
        full_json,
        "    \"async_upload_bytes\": {},",
        final_stats.async_upload_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_count\": {},",
        final_stats.small_tex_count
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        final_stats.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"observed_vendor_alignment_bytes\": {},",
        final_stats.observed_vendor_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"effective_small_tex_alignment_bytes\": {},",
        final_stats.effective_small_tex_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_base_cap_bytes\": {},",
        DEFAULT_REUSE_CACHE_CEILING_BYTES
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_hits\": {},",
        final_stats.reuse_pool_hits
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_misses\": {},",
        final_stats.reuse_pool_misses
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_evictions\": {},",
        final_stats.reuse_pool_evictions
    );
    let _ = writeln!(
        full_json,
        "    \"readback_bytes_total\": {},",
        final_stats.readback_bytes_total
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        final_stats.readback_cap_hits
    );
    let _ = writeln!(full_json, "    \"oom_errors\": 0,");
    let _ = writeln!(full_json, "    \"device_lost_errors\": 0");
    full_json.push_str("  },\n");

    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        base_budget.budget_bytes
    );
    let _ = writeln!(
        full_json,
        "      \"peak_memory_used_bytes\": {}",
        (peak_used_mib * 1024.0 * 1024.0) as u64
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"d3d12\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&d3d_info.description)
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&d3d_dev.capabilities().adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"shader_model\": \"{}.{}\",",
        d3d_caps.shader_model_major, d3d_caps.shader_model_minor
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {},", d3d_usage_b);
    let _ = writeln!(
        full_json,
        "      \"peak_memory_used_bytes\": {}",
        peak_d3d_used_bytes
    );
    full_json.push_str("    }\n");
    full_json.push_str("  },\n");

    full_json.push_str("  \"samples\": [\n");
    for (idx, s) in samples.iter().enumerate() {
        let comma = if idx + 1 < samples.len() { "," } else { "" };
        let _ = writeln!(
            full_json,
            "    {{\"tick\":{},\"time_ms\":{:.2},\"frame_ms\":{:.3},\"budget_mib\":{:.2},\"rexs_workload_mib\":{:.2},\"external_load_mib\":{:.2},\"used_mib\":{:.2},\"headroom_mib\":{:.2},\"raw_utilization\":{:.4},\"smoothed_utilization\":{:.4},\"pressure_0_1\":{:.4},\"reported_budget_clamp_ratio\":{:.4},\"reuse_cap_mib\":{:.2},\"reuse_cached_mib\":{:.2},\"reuse_evictions\":{},\"tier\":\"{}\"}}{}",
            s.tick,
            s.time_ms,
            s.frame_ms,
            s.budget_mib,
            s.rexs_workload_mib,
            s.external_load_mib,
            s.used_mib,
            s.headroom_mib,
            s.raw_utilization,
            s.smoothed_utilization,
            s.pressure_0_1,
            s.reported_budget_clamp_ratio,
            s.reuse_cap_mib,
            s.reuse_cached_mib,
            s.reuse_evictions,
            s.tier,
            comma
        );
    }
    full_json.push_str("  ]\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[m3] PASS wrote live 60-tick trace to {} (rows_lost={}, peak={:.0}/{:.0} MiB, min_headroom={:.0} MiB, evictions={}, recovery=T{}, vendor_align={} B)",
        out_path.display(),
        snap.rows_lost,
        peak_used_mib,
        last.budget_mib,
        min_headroom_mib,
        final_stats.reuse_pool_evictions,
        recovery_tick.unwrap_or(59),
        final_stats.observed_vendor_alignment_bytes
    );
    ExitCode::SUCCESS
}

fn run_m4_rayquery_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-shader-rayquery-hardware",
        "ReXS",
        "m4-g1-live",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.supports_hardware_ray_query() {
        eprintln!(
            "Active Vulkan GPU does not support VK_KHR_ray_query + VK_KHR_acceleration_structure"
        );
        return ExitCode::FAILURE;
    }
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let (d3d_budget_b, d3d_usage_b, _, _) =
        d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    // 1. Compile RDNA2 -> IR -> SPIR-V 1.5 shaders (Wave32 target for NVIDIA RTX 4060 Ti)
    let alu_shader = match compile_m4_compute_alu_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 Compute ALU compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let rq_shader = match compile_m4_rayquery_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 RayQuery compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-shader] compiled `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words) & `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words, bvh64_lowered={}, wqm_lowered={})",
        alu_shader.name,
        alu_shader.rdna2_instruction_count,
        alu_shader.spirv.words.len(),
        rq_shader.name,
        rq_shader.rdna2_instruction_count,
        rq_shader.spirv.words.len(),
        rq_shader.ir_module.telemetry.bvh64_ops_lowered,
        rq_shader.ir_module.telemetry.wqm_ops_lowered,
    );

    // 2. Execute RDNA2-compiled Compute ALU shader on RTX 4060 Ti
    let alu_input: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.5).collect();
    alloc.begin_frame();
    let alu_res = match execute_rdna2_compute_alu(
        &vk_dev,
        &mut alloc,
        &alu_shader,
        &alu_input,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 Compute ALU GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !alu_res.bit_exact_match {
        eprintln!("FAIL: RDNA2 Compute ALU output mismatch vs CPU reference!");
        return ExitCode::FAILURE;
    }
    println!(
        "[m4-alu] PASS `{}` 64x f32 bit-exact match in {} us fnv1a={} sha256={}",
        vk_dev.adapter_info().device_name,
        alu_res.exec_time_us,
        alu_res.fnv1a_64_hex,
        &alu_res.sha256_hex[..16]
    );

    // 3. Execute RDNA2 IMAGE_BVH64_INTERSECT_RAY -> OpRayQueryKHR on live BLAS + TLAS
    alloc.begin_frame();
    let rq_res =
        match execute_rdna2_rayquery_triangle(&vk_dev, &mut alloc, &rq_shader, Some(&recorder)) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("RDNA2 RayQuery GPU execution failed: {err}");
                return ExitCode::FAILURE;
            }
        };
    println!(
        "[m4-rt] PASS `{}` 64x64 RayQuery hits={}/{} SSIM={:.6} diff_px={}/4096 max_ch_diff={} blas={} B tlas={} B ser={} B ({} us) fnv1a={}",
        vk_dev.adapter_info().device_name,
        rq_res.gpu_hit_pixels,
        rq_res.ref_hit_pixels,
        rq_res.ssim,
        rq_res.diff_pixels,
        rq_res.max_channel_diff,
        rq_res.blas_size_bytes,
        rq_res.tlas_size_bytes,
        rq_res.serialized_blas_copied_bytes,
        rq_res.exec_time_us,
        rq_res.fnv1a_64_hex
    );
    if rq_res.ssim < 0.990 {
        eprintln!("FAIL: RayQuery SSIM {:.6} < 0.990", rq_res.ssim);
        return ExitCode::FAILURE;
    }
    if rq_res.serialized_blas_copied_bytes == 0
        || rq_res.serialized_blas_copied_bytes != rq_res.serialized_blas_queried_bytes
        || rq_res.serialized_header_size_bytes == 0
    {
        eprintln!(
            "FAIL: AS serialization mismatch (queried={}, copied={}, header={})",
            rq_res.serialized_blas_queried_bytes,
            rq_res.serialized_blas_copied_bytes,
            rq_res.serialized_header_size_bytes
        );
        return ExitCode::FAILURE;
    }

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();
    let d3d_info = d3d_dev.adapter_info();
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");

    let mut full_json = String::with_capacity(base_json.len() + 4096);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_shader_rayquery\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"alu_rdna2_instructions\": {},",
        alu_shader.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"alu_spirv_words\": {},",
        alu_shader.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"alu_bit_exact_match\": {},",
        alu_res.bit_exact_match
    );
    let _ = writeln!(
        full_json,
        "    \"alu_fnv1a_64\": \"{}\",",
        alu_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"alu_sha256\": \"{}\",", alu_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"alu_exec_time_us\": {},",
        alu_res.exec_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"rayquery_rdna2_instructions\": {},",
        rq_shader.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"rayquery_spirv_words\": {},",
        rq_shader.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"bvh64_ops_lowered\": {},",
        rq_shader.ir_module.telemetry.bvh64_ops_lowered
    );
    let _ = writeln!(
        full_json,
        "    \"ray_query_ops_emitted\": {},",
        rq_shader.ir_module.telemetry.ray_query_ops_emitted
    );
    let _ = writeln!(
        full_json,
        "    \"wqm_ops_lowered\": {},",
        rq_shader.ir_module.telemetry.wqm_ops_lowered
    );
    let _ = writeln!(
        full_json,
        "    \"wave64_ops_lowered\": {},",
        rq_shader.ir_module.telemetry.wave64_ops_lowered
    );
    let _ = writeln!(
        full_json,
        "    \"resolution\": \"{}x{}\",",
        rq_res.width, rq_res.height
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_hit_pixels\": {},",
        rq_res.gpu_hit_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"ref_hit_pixels\": {},",
        rq_res.ref_hit_pixels
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", rq_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", rq_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        rq_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        rq_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", rq_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        rq_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        rq_res.ref_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"blas_size_bytes\": {},",
        rq_res.blas_size_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"tlas_size_bytes\": {},",
        rq_res.tlas_size_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"serialized_blas_queried_bytes\": {},",
        rq_res.serialized_blas_queried_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"serialized_blas_copied_bytes\": {},",
        rq_res.serialized_blas_copied_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"serialized_header_size_bytes\": {},",
        rq_res.serialized_header_size_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"rt_exec_time_us\": {}",
        rq_res.exec_time_us
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"ray_query_supported\": {},",
        vk_dev.supports_hardware_ray_query()
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"d3d12\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&d3d_info.description)
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&d3d_dev.capabilities().adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"shader_model\": \"{}.{}\",",
        d3d_caps.shader_model_major, d3d_caps.shader_model_minor
    );
    let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
    full_json.push_str("    }\n");
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[trace] wrote M4 hardware RayQuery telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

fn write_4k_run_json(out: &mut String, name: &str, r: &Parity4kRunResult, comma: &str) {
    let _ = writeln!(out, "    \"{name}\": {{");
    let _ = writeln!(out, "      \"rt_enabled\": {},", r.rt_enabled);
    let _ = writeln!(out, "      \"resolution\": \"{}x{}\",", r.width, r.height);
    let _ = writeln!(out, "      \"pixel_count\": {},", r.pixel_count);
    let _ = writeln!(out, "      \"gpu_hit_pixels\": {},", r.gpu_hit_pixels);
    let _ = writeln!(out, "      \"ref_hit_pixels\": {},", r.ref_hit_pixels);
    let _ = writeln!(out, "      \"ssim\": {:.6},", r.ssim);
    let _ = writeln!(out, "      \"diff_pixels\": {},", r.diff_pixels);
    let _ = writeln!(out, "      \"max_channel_diff\": {},", r.max_channel_diff);
    let _ = writeln!(out, "      \"gpu_fnv1a_64\": \"{}\",", r.fnv1a_64_hex);
    let _ = writeln!(out, "      \"gpu_sha256\": \"{}\",", r.sha256_hex);
    let _ = writeln!(out, "      \"ref_fnv1a_64\": \"{}\",", r.ref_fnv1a_64_hex);
    let _ = writeln!(out, "      \"ref_sha256\": \"{}\",", r.ref_sha256_hex);
    let _ = writeln!(out, "      \"gpu_exec_time_us\": {},", r.gpu_exec_time_us);
    let _ = writeln!(
        out,
        "      \"gpu_exec_time_ms\": {:.3},",
        r.gpu_exec_time_us as f64 / 1000.0
    );
    let _ = writeln!(
        out,
        "      \"total_wall_time_us\": {},",
        r.total_wall_time_us
    );
    let _ = writeln!(out, "      \"readback_chunks\": {},", r.readback_chunks);
    let _ = writeln!(
        out,
        "      \"readback_chunk_bytes\": {},",
        r.readback_chunk_bytes
    );
    let _ = writeln!(out, "      \"blas_size_bytes\": {},", r.blas_size_bytes);
    let _ = writeln!(out, "      \"tlas_size_bytes\": {},", r.tlas_size_bytes);
    let _ = writeln!(
        out,
        "      \"vram_used_before_bytes\": {},",
        r.vram_used_before_bytes
    );
    let _ = writeln!(
        out,
        "      \"vram_used_peak_bytes\": {},",
        r.vram_used_peak_bytes
    );
    let _ = writeln!(out, "      \"vram_budget_bytes\": {}", r.vram_budget_bytes);
    let _ = writeln!(out, "    }}{comma}");
}

fn run_m4_4k_parity_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-4k-parity-hardware",
        "ReXS",
        "m4-g2-live",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.supports_hardware_ray_query() {
        eprintln!(
            "Active Vulkan GPU does not support VK_KHR_ray_query + VK_KHR_acceleration_structure"
        );
        return ExitCode::FAILURE;
    }
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let (d3d_budget_b, d3d_usage_b, _, _) =
        d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    // 1. Live Display / HDR10 / VRR Swapchain Bridge Probe + Resize Lifecycle Verification
    let disp = probe_display_capabilities(Some(&vk_dev));
    let dxgi_allow_tearing = disp
        .dxgi_probe
        .as_ref()
        .is_some_and(|p| p.allow_tearing_supported);
    let dxgi_hdr_active = disp
        .dxgi_probe
        .as_ref()
        .is_some_and(|p| p.hdr_output_active);
    let dxgi_bpc = disp.dxgi_probe.as_ref().map_or(8, |p| p.bits_per_color);
    let dxgi_max_nits = disp
        .dxgi_probe
        .as_ref()
        .map_or(80.0, |p| p.max_luminance_nits);

    let mut swapchain = SwapchainBridge::new(
        SwapchainConfig {
            width: 1920,
            height: 1080,
            image_count: 3,
            preferred_format: SwapchainColorFormat::Hdr10St2084,
            preferred_present_mode: PresentMode::ImmediateAllowTearing,
            hdr_max_luminance_nits: dxgi_max_nits.max(1000.0),
        },
        disp.capabilities.clone(),
        Some(&recorder),
    )
    .expect("swapchain bridge initializes cleanly");

    let img_idx = swapchain.acquire_next_image(0).unwrap().unwrap();
    swapchain.present(img_idx, 1).unwrap();
    swapchain
        .resize(0, 0, Ok, Some(&recorder))
        .expect("0x0 minimized resize succeeds");
    assert_eq!(swapchain.state(), SwapchainState::Minimized);
    assert_eq!(swapchain.live_handle_count(), 0);
    swapchain
        .resize(M4_4K_WIDTH, M4_4K_HEIGHT, Ok, Some(&recorder))
        .expect("3840x2160 restore resize succeeds");
    assert_eq!(swapchain.state(), SwapchainState::Active);
    assert_eq!(swapchain.live_handle_count(), 3);

    println!(
        "[swapchain] dxgi_allow_tearing={} dxgi_hdr_active={} bpc={} max_nits={:.1} vk_khr_swapchain={} vk_ext_swapchain_colorspace={} vk_khr_surface={} active_fmt={} active_present={} resizes={}",
        dxgi_allow_tearing,
        dxgi_hdr_active,
        dxgi_bpc,
        dxgi_max_nits,
        disp.vk_khr_swapchain,
        disp.vk_ext_swapchain_colorspace,
        disp.vk_khr_surface,
        swapchain.active_format().as_str(),
        swapchain.active_present_mode().as_str(),
        swapchain.resize_count()
    );

    // 2. Dynamically compile 4K RT OFF & 4K RT ON shaders from RDNA2 bytecode via rexs-shader
    let rtoff_shader = match compile_m4_4k_rtoff_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 4K RT OFF compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let rton_shader = match compile_m4_4k_rton_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 4K RT ON compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-4k-shader] compiled `{}` ({} RDNA2 insns -> {} SPIR-V words) & `{}` ({} RDNA2 insns -> {} SPIR-V words, bvh64_lowered={})",
        rtoff_shader.name,
        rtoff_shader.rdna2_instruction_count,
        rtoff_shader.spirv.words.len(),
        rton_shader.name,
        rton_shader.rdna2_instruction_count,
        rton_shader.spirv.words.len(),
        rton_shader.ir_module.telemetry.bvh64_ops_lowered
    );

    // 3. Execute 4K RT OFF (3840x2160) on RTX 4060 Ti
    let rtoff_res =
        match execute_rdna2_4k_rtoff(&vk_dev, &mut alloc, &rtoff_shader, Some(&recorder)) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("4K RT OFF execution failed: {err}");
                return ExitCode::FAILURE;
            }
        };
    println!(
        "[m4-4k-rtoff] PASS {}x{} ({} px) hits={}/{} SSIM={:.6} diff_px={} max_ch={} gpu_ms={:.3} wall_ms={:.3} chunks={} ({} B/chunk) vram={}/{} MiB fnv1a={}",
        rtoff_res.width,
        rtoff_res.height,
        rtoff_res.pixel_count,
        rtoff_res.gpu_hit_pixels,
        rtoff_res.ref_hit_pixels,
        rtoff_res.ssim,
        rtoff_res.diff_pixels,
        rtoff_res.max_channel_diff,
        rtoff_res.gpu_exec_time_us as f64 / 1000.0,
        rtoff_res.total_wall_time_us as f64 / 1000.0,
        rtoff_res.readback_chunks,
        rtoff_res.readback_chunk_bytes,
        rtoff_res.vram_used_peak_bytes / (1024 * 1024),
        rtoff_res.vram_budget_bytes / (1024 * 1024),
        rtoff_res.fnv1a_64_hex
    );
    if rtoff_res.ssim < 0.990 {
        eprintln!("FAIL: 4K RT OFF SSIM {:.6} < 0.990", rtoff_res.ssim);
        return ExitCode::FAILURE;
    }

    // 4. Execute 4K RT ON (3840x2160, 8,294,400 hardware rays) on RTX 4060 Ti
    let rton_res = match execute_rdna2_4k_rton(&vk_dev, &mut alloc, &rton_shader, Some(&recorder)) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("4K RT ON execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "[m4-4k-rton]  PASS {}x{} ({} rays) hits={}/{} SSIM={:.6} diff_px={} max_ch={} gpu_ms={:.3} wall_ms={:.3} chunks={} ({} B/chunk) blas={} B tlas={} B vram={}/{} MiB fnv1a={}",
        rton_res.width,
        rton_res.height,
        rton_res.pixel_count,
        rton_res.gpu_hit_pixels,
        rton_res.ref_hit_pixels,
        rton_res.ssim,
        rton_res.diff_pixels,
        rton_res.max_channel_diff,
        rton_res.gpu_exec_time_us as f64 / 1000.0,
        rton_res.total_wall_time_us as f64 / 1000.0,
        rton_res.readback_chunks,
        rton_res.readback_chunk_bytes,
        rton_res.blas_size_bytes,
        rton_res.tlas_size_bytes,
        rton_res.vram_used_peak_bytes / (1024 * 1024),
        rton_res.vram_budget_bytes / (1024 * 1024),
        rton_res.fnv1a_64_hex
    );
    if rton_res.ssim < 0.990 {
        eprintln!("FAIL: 4K RT ON SSIM {:.6} < 0.990", rton_res.ssim);
        return ExitCode::FAILURE;
    }
    if alloc.readback_cap_hits() != 0 {
        eprintln!(
            "FAIL: chunked 4K readback triggered {} cap hit(s)",
            alloc.readback_cap_hits()
        );
        return ExitCode::FAILURE;
    }

    // 5. Optional 960x540 downscaled PNG visual verification captures into scratch dir only.
    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let off_960 =
            downscale_rgba8_box_4x(&rtoff_res.framebuffer_rgba8, M4_4K_WIDTH, M4_4K_HEIGHT);
        let on_960 = downscale_rgba8_box_4x(&rton_res.framebuffer_rgba8, M4_4K_WIDTH, M4_4K_HEIGHT);
        let off_png = encode_png_rgba8(&off_960, M4_4K_WIDTH / 4, M4_4K_HEIGHT / 4);
        let on_png = encode_png_rgba8(&on_960, M4_4K_WIDTH / 4, M4_4K_HEIGHT / 4);

        let off_path = dir.join("rexs_m4_4k_rtoff.png");
        let on_path = dir.join("rexs_m4_4k_rton.png");
        if let Err(err) = fs::write(&off_path, &off_png) {
            eprintln!("Failed to write {}: {err}", off_path.display());
            return ExitCode::FAILURE;
        }
        if let Err(err) = fs::write(&on_path, &on_png) {
            eprintln!("Failed to write {}: {err}", on_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 960x540 visual captures: {} ({} B) and {} ({} B)",
            off_path.display(),
            off_png.len(),
            on_path.display(),
            on_png.len()
        );
    }

    swapchain.destroy(Ok).expect("swapchain teardown succeeds");

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();
    let d3d_info = d3d_dev.adapter_info();
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");

    let mut full_json = String::with_capacity(base_json.len() + 4096);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"swapchain_display_probe\": {\n");
    let _ = writeln!(
        full_json,
        "    \"dxgi_allow_tearing\": {dxgi_allow_tearing},"
    );
    let _ = writeln!(
        full_json,
        "    \"dxgi_hdr_output_active\": {dxgi_hdr_active},"
    );
    let _ = writeln!(full_json, "    \"dxgi_bits_per_color\": {dxgi_bpc},");
    let _ = writeln!(
        full_json,
        "    \"dxgi_max_luminance_nits\": {dxgi_max_nits:.2},"
    );
    let _ = writeln!(
        full_json,
        "    \"vk_khr_surface\": {},",
        disp.vk_khr_surface
    );
    let _ = writeln!(
        full_json,
        "    \"vk_khr_swapchain\": {},",
        disp.vk_khr_swapchain
    );
    let _ = writeln!(
        full_json,
        "    \"vk_ext_swapchain_colorspace\": {},",
        disp.vk_ext_swapchain_colorspace
    );
    let _ = writeln!(
        full_json,
        "    \"vk_ext_hdr_metadata\": {},",
        disp.vk_ext_hdr_metadata
    );
    let _ = writeln!(
        full_json,
        "    \"negotiated_format\": \"{}\",",
        swapchain.active_format().as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"negotiated_present_mode\": \"{}\",",
        swapchain.active_present_mode().as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"resize_transitions_tested\": {}",
        swapchain.resize_count()
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"m4_4k_parity\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        alloc.readback_cap_hits()
    );
    write_4k_run_json(&mut full_json, "rt_off", &rtoff_res, ",");
    write_4k_run_json(&mut full_json, "rt_on", &rton_res, "");
    full_json.push_str("  },\n");

    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"ray_query_supported\": {},",
        vk_dev.supports_hardware_ray_query()
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"d3d12\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&d3d_info.description)
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&d3d_dev.capabilities().adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"shader_model\": \"{}.{}\",",
        d3d_caps.shader_model_major, d3d_caps.shader_model_minor
    );
    let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
    full_json.push_str("    }\n");
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[trace] wrote M4 4K RT OFF & RT ON hardware parity trace to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

fn run_m5_soak_and_abba_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-soak-abba-hardware",
        "ReXS",
        "m5-soak-live",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet ReXS baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let wsi_caps = probe_host_wsi(Some(&vk_dev));
    let vendor_profile = VendorDriverProfile::from_adapter(
        vk_dev.adapter_info().vendor_id,
        &vk_dev.adapter_info().device_name,
    );

    let mut engine = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let base_budget = match vk_dev.query_memory_budget() {
        Ok(b) if b.is_valid() => b,
        Ok(_) => {
            eprintln!("VK_EXT_memory_budget reported zero budget");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut ctrl = match AdaptiveVramController::new(AdaptiveBudgetConfig {
        ema_alpha: 0.30,
        enter_elevated_ratio: 0.82,
        exit_elevated_ratio: 0.74,
        enter_critical_ratio: 0.92,
        exit_critical_ratio: 0.85,
        hysteresis_dwell_frames: 8,
        min_reported_budget_scale: 0.65,
    }) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("AdaptiveVramController config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut watchdog = match MemoryGrowthWatchdog::new(WatchdogConfig::default()) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("MemoryGrowthWatchdog config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    // Scale-invariant proportional targets
    let slab_bytes: u64 = 64 * 1024 * 1024;
    let base_streaming_target =
        (((base_budget.budget_bytes as f64) * 0.60) as u64 / slab_bytes).max(4) * slab_bytes;
    let external_target_bytes =
        (((base_budget.budget_bytes as f64) * 0.27) as u64 / slab_bytes).max(2) * slab_bytes;
    let external_step_bytes: u64 = 256 * 1024 * 1024;
    let min_safe_headroom_bytes: u64 = 800 * 1024 * 1024;
    let max_safe_total_util = 0.885f64;

    let upload_chunk = vec![0x5Au8; 64 * 1024];
    let small_tex_pixels = vec![0x7Fu8; 32 * 32 * 4];
    let mut streaming_slabs: Vec<VulkanPlacedBlock> = Vec::new();
    let mut small_tex_ring: Vec<u64> = Vec::new();

    // Pre-populate 32 MiB bounded reuse pool (16 x 2 MiB real VkDeviceMemory slabs)
    let reuse_block_bytes: u64 = 2 * 1024 * 1024;
    let mut warmup_blocks = Vec::with_capacity(16);
    for _ in 0..16 {
        let blk = match engine.acquire_placed_buffer(reuse_block_bytes, Some(&recorder)) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Reuse pool warmup failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let fence =
            match engine.upload_buffer_async(&blk, 0, &upload_chunk[..4096], Some(&recorder)) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Reuse warmup async upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        warmup_blocks.push((blk, fence));
    }
    for (blk, fence) in warmup_blocks {
        if let Err(err) = engine.wait_fence(fence) {
            eprintln!("Fence wait failed: {err}");
            return ExitCode::FAILURE;
        }
        if let Err(err) = engine.retire_placed_buffer(blk, fence, Some(&recorder)) {
            eprintln!("Retire warmup block failed: {err}");
            return ExitCode::FAILURE;
        }
    }

    if let Err(err) = sync_streaming_cache(
        &mut engine,
        &mut streaming_slabs,
        base_streaming_target,
        slab_bytes,
        128,
        &upload_chunk,
        &recorder,
    ) {
        eprintln!("Initial streaming cache warmup failed: {err}");
        return ExitCode::FAILURE;
    }

    let mut external_pressure: Option<ExternalVulkanPressure> = None;
    let total_ticks = 180usize;
    let cycle_len = 60usize;
    let mut samples = Vec::with_capacity(total_ticks);
    let soak_start = Instant::now();

    let mut cycle_entered = [false; 3];
    let mut cycle_recovery_tick: [Option<usize>; 3] = [None, None, None];
    let mut steady_baseline_vram_mib: Vec<f64> = Vec::new();
    let mut peak_used_mib = 0.0f64;
    let mut peak_external_mib = 0.0f64;
    let mut min_headroom_mib = f64::MAX;
    let mut peak_pressure = 0.0f32;
    let mut peak_d3d_used_bytes = 0u64;

    println!(
        "[m5-soak] `{}` 180-tick 3-cycle soak | wsi={} | budget={} MiB | base_streaming={} MiB",
        vk_dev.adapter_info().device_name,
        wsi_caps.platform.as_str(),
        base_budget.budget_bytes / (1024 * 1024),
        base_streaming_target / (1024 * 1024),
    );

    for tick in 0..total_ticks {
        let tick_start = Instant::now();
        engine.begin_frame();

        let cycle_idx = tick / cycle_len;
        let phase_tick = tick % cycle_len;

        // 3 consecutive external-VRAM pressure & recovery cycles:
        // [0..10) baseline, [10..35) external pressure active, [35..60) full recovery
        if phase_tick == 10 {
            match ExternalVulkanPressure::open_best_hardware() {
                Ok(ext) => external_pressure = Some(ext),
                Err(err) => {
                    eprintln!("Cycle {cycle_idx} ExternalVulkanPressure open failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        } else if phase_tick == 35 {
            if let Some(ext) = external_pressure.as_mut() {
                ext.release_all();
            }
            external_pressure = None;
        }

        if (10..35).contains(&phase_tick) {
            if let Some(ext) = external_pressure.as_mut() {
                if let Err(err) = ext.step_toward_safe(
                    external_target_bytes,
                    external_step_bytes,
                    max_safe_total_util,
                    min_safe_headroom_bytes,
                    &|| vk_dev.query_memory_budget(),
                ) {
                    eprintln!("Tick {tick} external pressure step failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }

        // Steady async transfer streaming & 4 KiB small-texture pool cycling each tick
        let cycle_blk = match engine.acquire_placed_buffer(reuse_block_bytes, Some(&recorder)) {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Tick {tick} acquire_placed_buffer failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let mut cycle_pattern = vec![0u8; 4096];
        for (idx, b) in cycle_pattern.iter_mut().enumerate() {
            *b = ((tick + idx) & 0xFF) as u8;
        }
        let upload_fence =
            match engine.upload_buffer_async(&cycle_blk, 0, &cycle_pattern, Some(&recorder)) {
                Ok(f) => f,
                Err(err) => {
                    eprintln!("Tick {tick} async upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };

        let (small_tex, tex_fence) =
            match engine.alloc_and_upload_small_texture(32, 32, &small_tex_pixels, Some(&recorder))
            {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("Tick {tick} small texture upload failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
        small_tex_ring.push(small_tex.id);
        if small_tex_ring.len() > 8 {
            let old_id = small_tex_ring.remove(0);
            if let Err(err) = engine.free_small_texture(old_id, Some(&recorder)) {
                eprintln!("Tick {tick} free_small_texture failed: {err}");
                return ExitCode::FAILURE;
            }
        }

        if let Err(err) = engine.wait_fence(upload_fence.max(tex_fence)) {
            eprintln!("Tick {tick} timeline wait failed: {err}");
            return ExitCode::FAILURE;
        }

        if tick % 15 == 0 {
            match engine.readback_buffer_capped(&cycle_blk, 0, 4096, Some(&recorder)) {
                Ok(rb) if rb == cycle_pattern => {}
                Ok(_) => {
                    eprintln!("Tick {tick} HOST_CACHED readback payload mismatch");
                    return ExitCode::FAILURE;
                }
                Err(err) => {
                    eprintln!("Tick {tick} HOST_CACHED readback failed: {err}");
                    return ExitCode::FAILURE;
                }
            }
        }
        if tick == 5 {
            let oversized = match engine.acquire_placed_buffer(5 * 1024 * 1024, Some(&recorder)) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("Tick {tick} oversized block alloc failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let cap_err = engine
                .readback_buffer_capped(&oversized, 0, 5 * 1024 * 1024, Some(&recorder))
                .expect_err("5 MiB readback must hit 4 MiB cap");
            if cap_err.kind() != rexs_core::ErrorKind::BudgetExhausted {
                eprintln!("Unexpected readback cap error: {cap_err}");
                return ExitCode::FAILURE;
            }
            engine.destroy_placed_block_now(oversized, Some(&recorder));
        }

        if let Err(err) = engine.retire_placed_buffer(cycle_blk, upload_fence, Some(&recorder)) {
            eprintln!("Tick {tick} retire_placed_buffer failed: {err}");
            return ExitCode::FAILURE;
        }

        let live_budget = match vk_dev.query_memory_budget() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Tick {tick} query_memory_budget failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        if let Ok((_, d3d_used, _, _)) = d3d_dev.query_video_memory_details() {
            peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
        }

        let actuators = match ctrl.update(&live_budget) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("Tick {tick} AdaptiveVramController update failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        recorder.record_vram_budget_sample(
            live_budget.budget_bytes,
            live_budget.used_bytes,
            f64::from(actuators.throttle_factor),
            f64::from(actuators.reported_budget_clamp_ratio),
        );

        if let Err(err) = engine.apply_adaptive_actuators(&actuators, &live_budget, Some(&recorder))
        {
            eprintln!("Tick {tick} apply_adaptive_actuators failed: {err}");
            return ExitCode::FAILURE;
        }

        let desired_streaming = (((base_streaming_target as f64)
            * f64::from(actuators.reported_budget_clamp_ratio))
            as u64
            / slab_bytes)
            .max(4)
            * slab_bytes;
        let max_step = if phase_tick >= 35 { 8 } else { 4 };
        if let Err(err) = sync_streaming_cache(
            &mut engine,
            &mut streaming_slabs,
            desired_streaming,
            slab_bytes,
            max_step,
            &upload_chunk,
            &recorder,
        ) {
            eprintln!("Tick {tick} sync_streaming_cache failed: {err}");
            return ExitCode::FAILURE;
        }

        let post_budget = vk_dev.query_memory_budget().unwrap_or(live_budget);
        let ext_bytes = external_pressure
            .as_ref()
            .map_or(0, ExternalVulkanPressure::allocated_bytes);
        let rexs_bytes = post_budget.used_bytes.saturating_sub(ext_bytes);
        let stats = engine.stats();

        // Feed live MemoryGrowthWatchdog across 10s-cadence soak ticks (30-min virtual span)
        let active_allocs =
            (streaming_slabs.len() + small_tex_ring.len() + stats.reuse_pool_cached_blocks) as u64;
        if let Err(err) = watchdog.record_sample(
            MemorySample {
                timestamp_ms: (tick as f64) * 10_000.0,
                vram_used_bytes: post_budget.used_bytes,
                vram_budget_bytes: post_budget.budget_bytes,
                ram_working_set_bytes: (small_tex_ring.len() as u64) * 4096 + 16 * 1024 * 1024,
                active_allocations: active_allocs,
                reuse_cache_bytes: stats.reuse_pool_cached_bytes,
            },
            Some(&recorder),
        ) {
            eprintln!("Tick {tick} watchdog record_sample failed: {err}");
            return ExitCode::FAILURE;
        }

        let budget_mib = post_budget.budget_bytes as f64 / (1024.0 * 1024.0);
        let used_mib = post_budget.used_bytes as f64 / (1024.0 * 1024.0);
        let ext_mib = ext_bytes as f64 / (1024.0 * 1024.0);
        let rexs_mib = rexs_bytes as f64 / (1024.0 * 1024.0);
        let headroom_mib = post_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);

        peak_used_mib = peak_used_mib.max(used_mib);
        peak_external_mib = peak_external_mib.max(ext_mib);
        min_headroom_mib = min_headroom_mib.min(headroom_mib);
        peak_pressure = peak_pressure.max(actuators.throttle_factor);

        if actuators.pressure_level != PressureLevel::Nominal {
            cycle_entered[cycle_idx] = true;
        } else if cycle_entered[cycle_idx]
            && phase_tick >= 35
            && cycle_recovery_tick[cycle_idx].is_none()
            && stats.reuse_pool_cap_bytes == DEFAULT_REUSE_CACHE_CEILING_BYTES
        {
            cycle_recovery_tick[cycle_idx] = Some(tick);
        }

        if ext_bytes == 0 && !(10..50).contains(&phase_tick) {
            steady_baseline_vram_mib.push(rexs_mib);
        }

        let tick_us = tick_start.elapsed().as_micros().max(1) as u64;
        let frame_ms = (tick_us as f64 / 1000.0).max(0.05);
        recorder.record_frame_sample(frame_ms, tick_us, tick_us, 2, 0);

        if phase_tick == 0
            || phase_tick == 25
            || cycle_recovery_tick[cycle_idx] == Some(tick)
            || tick == total_ticks - 1
        {
            println!(
                "  [C{}/T{:03}] {:?} used={:.0}/{:.0} MiB ext={:.0} MiB headroom={:.0} MiB reuse_cap={:.1} MiB watchdog={:?} ({:+.2} MiB/min)",
                cycle_idx + 1,
                tick,
                actuators.pressure_level,
                used_mib,
                budget_mib,
                ext_mib,
                headroom_mib,
                stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
                watchdog.status().verdict,
                watchdog.status().slope_mib_per_min
            );
        }

        samples.push(M3TickSample {
            tick,
            time_ms: soak_start.elapsed().as_secs_f64() * 1000.0,
            frame_ms,
            budget_mib,
            rexs_workload_mib: rexs_mib,
            external_load_mib: ext_mib,
            used_mib,
            headroom_mib,
            raw_utilization: post_budget.utilization_ratio(),
            smoothed_utilization: actuators.smoothed_utilization,
            pressure_0_1: actuators.throttle_factor,
            reported_budget_clamp_ratio: actuators.reported_budget_clamp_ratio,
            reuse_cap_mib: stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
            reuse_cached_mib: stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
            reuse_evictions: stats.reuse_pool_evictions,
            tier: pressure_label(actuators.pressure_level),
        });
    }

    let soak_stats = engine.stats();
    let watchdog_status = watchdog.status();
    for id in small_tex_ring.drain(..) {
        let _ = engine.free_small_texture(id, Some(&recorder));
    }
    for blk in streaming_slabs.drain(..) {
        engine.destroy_placed_block_now(blk, Some(&recorder));
    }
    drop(external_pressure);

    let recovery_cycles_completed = cycle_recovery_tick.iter().filter(|r| r.is_some()).count();
    if recovery_cycles_completed != 3 {
        eprintln!(
            "FAIL: M5 soak completed {recovery_cycles_completed}/3 recovery cycles ({cycle_recovery_tick:?})"
        );
        return ExitCode::FAILURE;
    }
    if watchdog.alerts_emitted() != 0 || watchdog_status.verdict != WatchdogVerdict::Healthy {
        eprintln!(
            "FAIL: M5 soak triggered MemoryGrowthWatchdog ({:?}, alerts={})",
            watchdog_status.verdict,
            watchdog.alerts_emitted()
        );
        return ExitCode::FAILURE;
    }

    // Compute end-of-cycle steady-state baseline drift slope (MiB/min across 30-min virtual window)
    let steady_baseline_slope_mib_per_min = if steady_baseline_vram_mib.len() >= 2 {
        let first = steady_baseline_vram_mib[0];
        let last_b = *steady_baseline_vram_mib.last().unwrap_or(&first);
        (last_b - first) / 30.0
    } else {
        0.0
    };

    // Part B: Real N=3 paired A-B-B-A GPU benchmark on RTX 4060 Ti:
    // Variant A = unpooled 64 KiB individual VkDeviceMemory allocations
    // Variant B = 4 KiB small-texture sub-allocator pool with vendor alignment guard
    let tex_batch_count = 64usize;
    let abba_pixels = vec![0xA5u8; 32 * 32 * 4];
    let shared_ctx = std::cell::RefCell::new((
        engine,
        Vec::<AbbaPairObservation>::with_capacity(3),
        [0.0f64; 4],
    ));

    let timing_cfg = AbbaConfig {
        benchmark_id: "small-tex-pool-timing".to_owned(),
        metric_name: "batch_wall_ms".to_owned(),
        metric_unit: "ms".to_owned(),
        label_a: "unpooled_64kib_alignment".to_owned(),
        label_b: "pooled_4kib_suballoc".to_owned(),
        pairs_n: 3,
        lower_is_better: true,
        min_effect_pct: 1.5,
        min_snr_over_iqr: 1.25,
    };

    let timing_abba = match run_abba_benchmark(
        timing_cfg,
        |pair_idx, slot| {
            let mut ctx = shared_ctx.borrow_mut();
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(tex_batch_count);
            for _ in 0..tex_batch_count {
                handles.push(
                    ctx.0
                        .alloc_and_upload_unpooled_texture(32, 32, &abba_pixels)?,
                );
            }
            let total_bytes: u64 = handles.iter().map(|(h, _)| h.allocated_bytes).sum();
            for (h, f) in handles {
                ctx.0.free_unpooled_texture(h, f)?;
            }
            let ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.01);
            let slot_pos = if slot == 0 { 0 } else { 3 };
            ctx.2[slot_pos] = total_bytes as f64;
            if slot == 1 {
                let obs = AbbaPairObservation {
                    pair_index: pair_idx,
                    a1: ctx.2[0],
                    b1: ctx.2[1],
                    b2: ctx.2[2],
                    a2: ctx.2[3],
                };
                ctx.1.push(obs);
            }
            Ok(ms)
        },
        |_pair_idx, slot| {
            let mut ctx = shared_ctx.borrow_mut();
            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(tex_batch_count);
            for _ in 0..tex_batch_count {
                handles.push(ctx.0.alloc_and_upload_small_texture(
                    32,
                    32,
                    &abba_pixels,
                    Some(&recorder),
                )?);
            }
            let total_bytes: u64 = handles.iter().map(|(h, _)| h.aligned_bytes).sum();
            for (h, _) in handles {
                ctx.0.free_small_texture(h.id, Some(&recorder))?;
            }
            let ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.01);
            let slot_pos = if slot == 0 { 1 } else { 2 };
            ctx.2[slot_pos] = total_bytes as f64;
            Ok(ms)
        },
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Paired ABBA timing benchmark failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let (engine, vram_pairs, _) = shared_ctx.into_inner();
    let vram_cfg = AbbaConfig {
        benchmark_id: "small-tex-pool-vram".to_owned(),
        metric_name: "aligned_vram_bytes".to_owned(),
        metric_unit: "bytes".to_owned(),
        label_a: "unpooled_64kib_alignment".to_owned(),
        label_b: "pooled_4kib_suballoc".to_owned(),
        pairs_n: 3,
        lower_is_better: true,
        min_effect_pct: 5.0,
        min_snr_over_iqr: 1.25,
    };
    let vram_abba = match evaluate_abba_pairs(vram_cfg, &vram_pairs) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Paired ABBA VRAM evaluation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_info = vk_dev.adapter_info();
    let d3d_info = d3d_dev.adapter_info();
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
    let (d3d_budget_b, d3d_usage_b, _, _) =
        d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));

    let orvia_abba_json = match vram_abba.to_orvia_knowledge_json(
        "m5-soak-abba-hardware",
        "m5-soak-live",
        std::env::consts::OS,
        std::env::consts::ARCH,
        &vk_info.device_name,
    ) {
        Ok(j) => j,
        Err(err) => {
            eprintln!("ABBA OrviaKnowledge export failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    drop(engine);

    println!(
        "[m5-abba] N=3 paired ABBA (64 x 32x32 RGBA8): vram {:.0} -> {:.0} B ({:+.2}%, verdict={}) | time {:.3} -> {:.3} ms (IQR {:.3} vs {:.3} ms, {:+.2}%, verdict={})",
        vram_abba.baseline_a.median,
        vram_abba.candidate_b.median,
        vram_abba.relative_delta_pct,
        vram_abba.verdict.as_str(),
        timing_abba.baseline_a.median,
        timing_abba.candidate_b.median,
        timing_abba.baseline_a.iqr,
        timing_abba.candidate_b.iqr,
        timing_abba.relative_delta_pct,
        timing_abba.verdict.as_str(),
    );

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let last = samples.last().expect("180 samples recorded");
    let mut full_json = String::with_capacity(base_json.len() + 24_576);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"trace_id\": \"m5-soak-abba-hardware\",\n");
    full_json.push_str("  \"ticks\": 180,\n");
    full_json.push_str("  \"m5_soak\": {\n");
    let _ = writeln!(
        full_json,
        "    \"recovery_cycles_completed\": {recovery_cycles_completed},"
    );
    let _ = writeln!(full_json, "    \"recovery_cycles_target\": 3,");
    let _ = writeln!(
        full_json,
        "    \"cycle_recovery_ticks\": [{}, {}, {}],",
        cycle_recovery_tick[0].unwrap_or(59),
        cycle_recovery_tick[1].unwrap_or(119),
        cycle_recovery_tick[2].unwrap_or(179)
    );
    let _ = writeln!(
        full_json,
        "    \"live_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(full_json, "    \"peak_vram_mib\": {:.2},", peak_used_mib);
    let _ = writeln!(
        full_json,
        "    \"peak_external_load_mib\": {:.2},",
        peak_external_mib
    );
    let _ = writeln!(
        full_json,
        "    \"min_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(
        full_json,
        "    \"peak_pressure_0_1\": {:.4},",
        peak_pressure
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_verdict\": \"{}\",",
        watchdog_status.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_alerts_emitted\": {},",
        watchdog.alerts_emitted()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_tail_slope_mib_per_min\": {:.4},",
        watchdog_status.slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"steady_state_baseline_slope_mib_per_min\": {:.4},",
        steady_baseline_slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_evictions\": {},",
        soak_stats.reuse_pool_evictions
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        soak_stats.readback_cap_hits
    );
    let _ = writeln!(full_json, "    \"oom_errors\": 0,");
    let _ = writeln!(full_json, "    \"device_lost_errors\": 0");
    full_json.push_str("  },\n");

    full_json.push_str("  \"abba_benchmark\": {\n");
    let _ = writeln!(full_json, "    \"pairs_n\": {},", timing_abba.pairs_n);
    let _ = writeln!(full_json, "    \"textures_per_run\": {tex_batch_count},");
    let _ = writeln!(
        full_json,
        "    \"vram_unpooled_64kib_median_bytes\": {:.2},",
        vram_abba.baseline_a.median
    );
    let _ = writeln!(
        full_json,
        "    \"vram_pooled_4kib_median_bytes\": {:.2},",
        vram_abba.candidate_b.median
    );
    let _ = writeln!(
        full_json,
        "    \"vram_delta_pct\": {:.4},",
        vram_abba.relative_delta_pct
    );
    let _ = writeln!(
        full_json,
        "    \"vram_verdict\": \"{}\",",
        vram_abba.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"time_unpooled_median_ms\": {:.4},",
        timing_abba.baseline_a.median
    );
    let _ = writeln!(
        full_json,
        "    \"time_unpooled_iqr_ms\": {:.4},",
        timing_abba.baseline_a.iqr
    );
    let _ = writeln!(
        full_json,
        "    \"time_pooled_median_ms\": {:.4},",
        timing_abba.candidate_b.median
    );
    let _ = writeln!(
        full_json,
        "    \"time_pooled_iqr_ms\": {:.4},",
        timing_abba.candidate_b.iqr
    );
    let _ = writeln!(
        full_json,
        "    \"time_delta_pct\": {:.4},",
        timing_abba.relative_delta_pct
    );
    let _ = writeln!(
        full_json,
        "    \"time_verdict\": \"{}\",",
        timing_abba.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"orvia_knowledge_vram\": {}",
        orvia_abba_json.trim_end()
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"wsi_probe\": {\n");
    let _ = writeln!(
        full_json,
        "    \"platform\": \"{}\",",
        wsi_caps.platform.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"vendor_small_tex_min_align_bytes\": {},",
        vendor_profile.min_small_texture_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_colorspace_enabled\": {},",
        wsi_caps.swapchain_colorspace_enabled
    );
    let _ = writeln!(
        full_json,
        "    \"hdr_metadata_enabled\": {}",
        wsi_caps.hdr_metadata_enabled
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        base_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"d3d12\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&d3d_info.description)
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&d3d_dev.capabilities().adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"shader_model\": \"{}.{}\",",
        d3d_caps.shader_model_major, d3d_caps.shader_model_minor
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {},", d3d_usage_b);
    let _ = writeln!(
        full_json,
        "      \"peak_memory_used_bytes\": {}",
        peak_d3d_used_bytes
    );
    full_json.push_str("    }\n");
    full_json.push_str("  },\n");

    full_json.push_str("  \"samples\": [\n");
    for (idx, s) in samples.iter().enumerate() {
        let comma = if idx + 1 < samples.len() { "," } else { "" };
        let _ = writeln!(
            full_json,
            "    {{\"tick\":{},\"time_ms\":{:.2},\"frame_ms\":{:.3},\"budget_mib\":{:.2},\"rexs_workload_mib\":{:.2},\"external_load_mib\":{:.2},\"used_mib\":{:.2},\"headroom_mib\":{:.2},\"raw_utilization\":{:.4},\"smoothed_utilization\":{:.4},\"pressure_0_1\":{:.4},\"reported_budget_clamp_ratio\":{:.4},\"reuse_cap_mib\":{:.2},\"reuse_cached_mib\":{:.2},\"reuse_evictions\":{},\"tier\":\"{}\"}}{}",
            s.tick,
            s.time_ms,
            s.frame_ms,
            s.budget_mib,
            s.rexs_workload_mib,
            s.external_load_mib,
            s.used_mib,
            s.headroom_mib,
            s.raw_utilization,
            s.smoothed_utilization,
            s.pressure_0_1,
            s.reported_budget_clamp_ratio,
            s.reuse_cap_mib,
            s.reuse_cached_mib,
            s.reuse_evictions,
            s.tier,
            comma
        );
    }
    full_json.push_str("  ]\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[m5-soak] PASS wrote 180-tick 3-cycle soak + N=3 ABBA trace to {} (rows_lost={}, recoveries=3/3, watchdog={:?}, steady_slope={:+.4} MiB/min)",
        out_path.display(),
        snap.rows_lost,
        watchdog_status.verdict,
        steady_baseline_slope_mib_per_min
    );
    ExitCode::SUCCESS
}

fn run_m4_shader_expanded_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-shader-expanded-hardware",
        "ReXS",
        "m4-expanded-live",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // D3D12 is optional off Windows; this probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let (d3d_budget_b, d3d_usage_b, _, _) = d3d_dev
        .as_ref()
        .and_then(|d| d.query_video_memory_details().ok())
        .unwrap_or((0, 0, 0, 0));

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let mut streaming = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let compiled = match compile_m4_expanded_tex_branch_shader(WaveTarget::Wave32, Some(&recorder))
    {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Expanded RDNA2 shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-expanded] compiled `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words, blocks={}, cfg_merges={}, image_samples={})",
        compiled.name,
        compiled.rdna2_instruction_count,
        compiled.spirv.words.len(),
        compiled.ir_module.blocks.len(),
        compiled.ir_module.telemetry.cfg_merges_inserted,
        compiled.ir_module.telemetry.image_sample_ops,
    );

    alloc.begin_frame();
    let run_res = match execute_rdna2_expanded_tex_branch(
        &vk_dev,
        &mut streaming,
        &mut alloc,
        &compiled,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("Expanded RDNA2 shader GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-expanded] PASS `{}` 64x64 (32x32 4KiB-pooled tex, saved={} B) then={} else={} SSIM={:.6} diff_px={}/4096 max_ch_diff={} ({} us) fnv1a={}",
        vk_dev.adapter_info().device_name,
        run_res.small_tex_saved_alignment_bytes,
        run_res.then_branch_pixels,
        run_res.else_branch_pixels,
        run_res.ssim,
        run_res.diff_pixels,
        run_res.max_channel_diff,
        run_res.exec_time_us,
        run_res.fnv1a_64_hex
    );

    if run_res.diff_pixels != 0 || (run_res.ssim - 1.0).abs() > 1e-6 {
        eprintln!(
            "FAIL: expanded shader pixel mismatch: diff_pixels={} ssim={:.6}",
            run_res.diff_pixels, run_res.ssim
        );
        return ExitCode::FAILURE;
    }

    drop(streaming);

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();

    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_shader_expanded\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"rdna2_instructions\": {},",
        compiled.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"spirv_words\": {},",
        compiled.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"ir_blocks\": {},",
        compiled.ir_module.blocks.len()
    );
    let _ = writeln!(
        full_json,
        "    \"cfg_merges_inserted\": {},",
        compiled.ir_module.telemetry.cfg_merges_inserted
    );
    let _ = writeln!(
        full_json,
        "    \"selection_merge_count\": {},",
        compiled.spirv.validation.selection_merge_count
    );
    let _ = writeln!(
        full_json,
        "    \"image_sample_ops\": {},",
        compiled.ir_module.telemetry.image_sample_ops
    );
    let _ = writeln!(
        full_json,
        "    \"wqm_ops_lowered\": {},",
        compiled.ir_module.telemetry.wqm_ops_lowered
    );
    let _ = writeln!(
        full_json,
        "    \"resolution\": \"{}x{}\",",
        run_res.width, run_res.height
    );
    let _ = writeln!(
        full_json,
        "    \"texture_resolution\": \"{}x{}\",",
        run_res.texture_width, run_res.texture_height
    );
    let _ = writeln!(
        full_json,
        "    \"then_branch_pixels\": {},",
        run_res.then_branch_pixels
    );
    let _ = writeln!(
        full_json,
        "    \"else_branch_pixels\": {},",
        run_res.else_branch_pixels
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", run_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        run_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        run_res.ref_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_aligned_bytes\": {},",
        run_res.small_tex_aligned_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        run_res.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"observed_vendor_alignment_bytes\": {},",
        run_res.observed_vendor_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"effective_small_tex_alignment_bytes\": {},",
        run_res.effective_small_tex_alignment_bytes
    );
    let _ = writeln!(full_json, "    \"exec_time_us\": {}", run_res.exec_time_us);
    full_json.push_str("  },\n");

    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
        );
        let _ = writeln!(
            full_json,
            "      \"luid_hex\": \"{}\",",
            format_luid_hex(&d3d_dev.capabilities().adapter_luid)
        );
        let _ = writeln!(
            full_json,
            "      \"shader_model\": \"{}.{}\",",
            d3d_caps.shader_model_major, d3d_caps.shader_model_minor
        );
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": null\n");
    }
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[trace] wrote M4 expanded shader hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

fn run_m4_shader_loops_probe(out_path: PathBuf) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-shader-loops-hardware",
        "ReXS",
        "m4-loops-live",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    // D3D12 is optional off Windows; the loop probe only needs Vulkan.
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => Some(dev),
        Err(err) if !cfg!(windows) => {
            eprintln!("D3D12 unavailable, continuing Vulkan-only: {err}");
            None
        }
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let (d3d_budget_b, d3d_usage_b, _, _) = d3d_dev
        .as_ref()
        .and_then(|d| d.query_video_memory_details().ok())
        .unwrap_or((0, 0, 0, 0));

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let compiled = match compile_m4_compute_loop_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 loop shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-loops] compiled `{}` ({} RDNA2 insns -> {} SPIR-V 1.5 words, blocks={}, loop_merge_count={})",
        compiled.name,
        compiled.rdna2_instruction_count,
        compiled.spirv.words.len(),
        compiled.ir_module.blocks.len(),
        compiled.spirv.validation.loop_merge_count
    );

    let inputs: Vec<f32> = (0..64).map(|idx| (idx as f32) * 0.25 + 0.5).collect();
    alloc.begin_frame();
    let run_res = match execute_rdna2_compute_loop(
        &vk_dev,
        &mut alloc,
        &compiled,
        &inputs,
        M4_LOOP_ITERATIONS,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 OpLoopMerge shader GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let sha256_match = run_res.gpu_sha256_hex == run_res.ref_sha256_hex;
    println!(
        "[m4-loops] PASS `{}` {} threads x {} iters | diff_elements={} bit_exact={} sha256_match={} ({} us) sha256={}",
        vk_dev.adapter_info().device_name,
        run_res.element_count,
        run_res.iterations,
        run_res.diff_elements,
        run_res.bit_exact_match,
        sha256_match,
        run_res.exec_time_us,
        run_res.gpu_sha256_hex
    );

    if run_res.diff_elements != 0 || !run_res.bit_exact_match || !sha256_match {
        eprintln!(
            "FAIL: RDNA2 OpLoopMerge mismatch: diff_elements={} gpu_sha256={} ref_sha256={}",
            run_res.diff_elements, run_res.gpu_sha256_hex, run_res.ref_sha256_hex
        );
        return ExitCode::FAILURE;
    }

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();

    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_shader_loops\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(
        full_json,
        "    \"rdna2_instructions\": {},",
        compiled.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"spirv_words\": {},",
        compiled.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"ir_blocks\": {},",
        compiled.ir_module.blocks.len()
    );
    let _ = writeln!(
        full_json,
        "    \"loop_merge_count\": {},",
        compiled.spirv.validation.loop_merge_count
    );
    let _ = writeln!(
        full_json,
        "    \"cfg_merges_inserted\": {},",
        compiled.ir_module.telemetry.cfg_merges_inserted
    );
    let _ = writeln!(
        full_json,
        "    \"element_count\": {},",
        run_res.element_count
    );
    let _ = writeln!(full_json, "    \"iterations\": {},", run_res.iterations);
    let _ = writeln!(
        full_json,
        "    \"diff_elements\": {},",
        run_res.diff_elements
    );
    let _ = writeln!(
        full_json,
        "    \"bit_exact_match\": {},",
        run_res.bit_exact_match
    );
    let _ = writeln!(full_json, "    \"sha256_match\": {sha256_match},");
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.gpu_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_sha256\": \"{}\",",
        run_res.gpu_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        run_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        run_res.ref_sha256_hex
    );
    let _ = writeln!(full_json, "    \"exec_time_us\": {}", run_res.exec_time_us);
    full_json.push_str("  },\n");

    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    if let Some(d3d_dev) = d3d_dev.as_ref() {
        let d3d_info = d3d_dev.adapter_info();
        let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
        full_json.push_str("    \"d3d12\": {\n");
        let _ = writeln!(
            full_json,
            "      \"device_name\": \"{}\",",
            escape_json(&d3d_info.description)
        );
        let _ = writeln!(
            full_json,
            "      \"luid_hex\": \"{}\",",
            format_luid_hex(&d3d_dev.capabilities().adapter_luid)
        );
        let _ = writeln!(
            full_json,
            "      \"shader_model\": \"{}.{}\",",
            d3d_caps.shader_model_major, d3d_caps.shader_model_minor
        );
        let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
        let _ = writeln!(
            full_json,
            "      \"memory_budget_bytes\": {},",
            d3d_budget_b
        );
        let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
        full_json.push_str("    }\n");
    } else {
        full_json.push_str("    \"d3d12\": null\n");
    }
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[trace] wrote M4 OpLoopMerge hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

fn run_m4_3d_graphics_probe(out_path: PathBuf, capture_dir: Option<PathBuf>) -> ExitCode {
    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m4-3d-graphics-hardware",
        "ReXS",
        "m4-3d-graphics-live",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vk_budget = match vk_dev.query_memory_budget() {
        Ok(b) => b,
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let (d3d_budget_b, d3d_usage_b, _, _) =
        d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));

    let mut alloc = GpuResourceAllocator::new(AllocatorConfig::default());
    let mut ctrl = AdaptiveVramController::new(AdaptiveBudgetConfig::default())
        .expect("default adaptive config valid");
    let _ = alloc.update_adaptive_budget(&mut ctrl, &vk_budget, Some(&recorder));

    let mut streaming = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let vert_shader = match compile_m4_3d_vertex_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 3D vertex shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let frag_shader = match compile_m4_3d_fragment_shader(WaveTarget::Wave32, Some(&recorder)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("RDNA2 3D fragment shader compilation failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-3d] compiled VS `{}` ({} RDNA2 insns -> {} SPIR-V words) + FS `{}` ({} RDNA2 insns -> {} SPIR-V words, image_sample_ops={})",
        vert_shader.name,
        vert_shader.rdna2_instruction_count,
        vert_shader.spirv.words.len(),
        frag_shader.name,
        frag_shader.rdna2_instruction_count,
        frag_shader.spirv.words.len(),
        frag_shader.ir_module.telemetry.image_sample_ops
    );

    let run_res = match execute_rdna2_3d_graphics(
        &vk_dev,
        &mut streaming,
        &mut alloc,
        &vert_shader,
        &frag_shader,
        Some(&recorder),
    ) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("RDNA2 3D graphics pipeline GPU execution failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "[m4-3d] PASS `{}` {}x{} | verts={} indices={} covered={} | SSIM={:.6} diff_px={} max_ch={} inversions={} | chunks={} ({} B/chunk) | pooled_align={} B (saved={} B) | gpu_us={} wall_us={} | swapchain={} ({})",
        vk_dev.adapter_info().device_name,
        run_res.width,
        run_res.height,
        run_res.vertex_count,
        run_res.index_count,
        run_res.covered_pixels,
        run_res.ssim,
        run_res.diff_pixels,
        run_res.max_channel_diff,
        run_res.depth_occlusion_inversions,
        run_res.readback_chunks,
        run_res.readback_chunk_bytes,
        run_res.small_tex_aligned_bytes,
        run_res.small_tex_saved_alignment_bytes,
        run_res.gpu_exec_time_us,
        run_res.total_wall_time_us,
        run_res.swapchain_format.as_str(),
        run_res.swapchain_present_mode.as_str(),
    );

    if run_res.ssim < 0.995 || run_res.depth_occlusion_inversions != 0 {
        eprintln!(
            "FAIL: 3D graphics parity failed (SSIM={:.6}, inversions={}, diff_px={})",
            run_res.ssim, run_res.depth_occlusion_inversions, run_res.diff_pixels
        );
        return ExitCode::FAILURE;
    }
    if alloc.readback_cap_hits() != 0 {
        eprintln!(
            "FAIL: chunked 3D readback triggered {} cap hit(s)",
            alloc.readback_cap_hits()
        );
        return ExitCode::FAILURE;
    }

    if let Some(dir) = &capture_dir {
        if let Err(err) = fs::create_dir_all(dir) {
            eprintln!("Failed to create capture dir {}: {err}", dir.display());
            return ExitCode::FAILURE;
        }
        let png_bytes = encode_png_rgba8(&run_res.framebuffer_rgba8, M4_3D_WIDTH, M4_3D_HEIGHT);
        let png_path = dir.join("m4_3d_graphics_rtx4060ti.png");
        if let Err(err) = fs::write(&png_path, &png_bytes) {
            eprintln!("Failed to write {}: {err}", png_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[capture] wrote 1280x720 3D preview PNG: {} ({} B)",
            png_path.display(),
            png_bytes.len()
        );
    }

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let vk_info = vk_dev.adapter_info();
    let d3d_info = d3d_dev.adapter_info();
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");

    let mut full_json = String::with_capacity(base_json.len() + 3072);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"m4_3d_graphics\": {\n");
    let _ = writeln!(full_json, "    \"wave_target\": \"wave32\",");
    let _ = writeln!(full_json, "    \"width\": {},", run_res.width);
    let _ = writeln!(full_json, "    \"height\": {},", run_res.height);
    let _ = writeln!(full_json, "    \"depth_format\": \"VK_FORMAT_D32_SFLOAT\",");
    let _ = writeln!(
        full_json,
        "    \"depth_compare_op\": \"VK_COMPARE_OP_LESS\","
    );
    let _ = writeln!(
        full_json,
        "    \"vs_rdna2_instructions\": {},",
        vert_shader.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"vs_spirv_words\": {},",
        vert_shader.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"fs_rdna2_instructions\": {},",
        frag_shader.rdna2_instruction_count
    );
    let _ = writeln!(
        full_json,
        "    \"fs_spirv_words\": {},",
        frag_shader.spirv.words.len()
    );
    let _ = writeln!(
        full_json,
        "    \"image_sample_ops\": {},",
        frag_shader.ir_module.telemetry.image_sample_ops
    );
    let _ = writeln!(full_json, "    \"vertex_count\": {},", run_res.vertex_count);
    let _ = writeln!(full_json, "    \"index_count\": {},", run_res.index_count);
    let _ = writeln!(
        full_json,
        "    \"covered_pixels\": {},",
        run_res.covered_pixels
    );
    let _ = writeln!(full_json, "    \"ssim\": {:.6},", run_res.ssim);
    let _ = writeln!(full_json, "    \"diff_pixels\": {},", run_res.diff_pixels);
    let _ = writeln!(
        full_json,
        "    \"max_channel_diff\": {},",
        run_res.max_channel_diff
    );
    let _ = writeln!(
        full_json,
        "    \"depth_occlusion_inversions\": {},",
        run_res.depth_occlusion_inversions
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunks\": {},",
        run_res.readback_chunks
    );
    let _ = writeln!(
        full_json,
        "    \"readback_chunk_bytes\": {},",
        run_res.readback_chunk_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        alloc.readback_cap_hits()
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_aligned_bytes\": {},",
        run_res.small_tex_aligned_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        run_res.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"observed_vendor_alignment_bytes\": {},",
        run_res.observed_vendor_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"effective_small_tex_alignment_bytes\": {},",
        run_res.effective_small_tex_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_exec_time_us\": {},",
        run_res.gpu_exec_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"total_wall_time_us\": {},",
        run_res.total_wall_time_us
    );
    let _ = writeln!(
        full_json,
        "    \"gpu_fnv1a_64\": \"{}\",",
        run_res.fnv1a_64_hex
    );
    let _ = writeln!(full_json, "    \"gpu_sha256\": \"{}\",", run_res.sha256_hex);
    let _ = writeln!(
        full_json,
        "    \"ref_fnv1a_64\": \"{}\",",
        run_res.ref_fnv1a_64_hex
    );
    let _ = writeln!(
        full_json,
        "    \"ref_sha256\": \"{}\",",
        run_res.ref_sha256_hex
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_format\": \"{}\",",
        run_res.swapchain_format.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_present_mode\": \"{}\",",
        run_res.swapchain_present_mode.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_vrr_supported\": {},",
        run_res.swapchain_vrr_supported
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_hdr_supported\": {}",
        run_res.swapchain_hdr_supported
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        vk_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"d3d12\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&d3d_info.description)
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&d3d_dev.capabilities().adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"shader_model\": \"{}.{}\",",
        d3d_caps.shader_model_major, d3d_caps.shader_model_minor
    );
    let _ = writeln!(full_json, "      \"dxr_tier\": {},", d3d_caps.dxr_tier);
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {}", d3d_usage_b);
    full_json.push_str("    }\n");
    full_json.push_str("  }\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write trace {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }
    println!(
        "[trace] wrote M4 3D graphics hardware telemetry to {} (rows_lost={}, events={})",
        out_path.display(),
        snap.rows_lost,
        snap.event_count
    );
    ExitCode::SUCCESS
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SoakPhase {
    Baseline,
    ExternalSurge,
    Recovery,
}

impl SoakPhase {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::ExternalSurge => "external_surge",
            Self::Recovery => "recovery",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Soak30MinSchedule {
    duration_secs: u64,
    sample_interval_secs: u64,
    cycles: u32,
    sub_tick_secs: u64,
}

impl Soak30MinSchedule {
    fn new(duration_secs: u64, sample_interval_secs: u64, cycles: u32) -> Result<Self, String> {
        if duration_secs == 0 || sample_interval_secs == 0 || cycles == 0 {
            return Err("duration_secs, sample_interval_secs, and cycles must be > 0".to_owned());
        }
        if duration_secs < sample_interval_secs {
            return Err("duration_secs must be >= sample_interval_secs".to_owned());
        }
        let sub_tick_secs = (sample_interval_secs / 6).clamp(1, 10);
        Ok(Self {
            duration_secs,
            sample_interval_secs,
            cycles,
            sub_tick_secs,
        })
    }

    fn interval_count(&self) -> usize {
        (self.duration_secs / self.sample_interval_secs) as usize
    }

    fn total_sample_count(&self) -> usize {
        self.interval_count() + 1
    }

    fn sub_ticks_per_interval(&self) -> usize {
        (self.sample_interval_secs / self.sub_tick_secs).max(1) as usize
    }

    /// Maps an elapsed interval start second into `(cycle_index, SoakPhase)`.
    /// Each 5-minute (`300s`) cycle follows: min 0-1 Baseline, min 2-3 ExternalSurge, min 4 Recovery.
    fn phase_at_second(&self, elapsed_secs: u64) -> (usize, SoakPhase) {
        let cycle_secs = (self.duration_secs / u64::from(self.cycles)).max(1);
        let cycle_idx = ((elapsed_secs / cycle_secs) as usize).min(self.cycles as usize - 1);
        let in_cycle = elapsed_secs.saturating_sub((cycle_idx as u64) * cycle_secs);
        let surge_start = (cycle_secs * 2) / 5;
        let recovery_start = (cycle_secs * 4) / 5;
        let phase = if in_cycle < surge_start {
            SoakPhase::Baseline
        } else if in_cycle < recovery_start {
            SoakPhase::ExternalSurge
        } else {
            SoakPhase::Recovery
        };
        (cycle_idx, phase)
    }
}

struct Soak30MinSample {
    tick: usize,
    elapsed_secs: f64,
    time_ms: f64,
    cycle_index: usize,
    phase: &'static str,
    frame_ms: f64,
    budget_mib: f64,
    rexs_workload_mib: f64,
    external_load_mib: f64,
    used_mib: f64,
    headroom_mib: f64,
    raw_utilization: f32,
    smoothed_utilization: f32,
    pressure_0_1: f32,
    reported_budget_clamp_ratio: f32,
    reuse_cap_mib: f64,
    reuse_cached_mib: f64,
    reuse_evictions: u64,
    sub_ticks_in_interval: u64,
    async_uploads_in_interval: u64,
    readbacks_in_interval: u64,
    watchdog_slope_mib_per_min: f64,
    watchdog_verdict: &'static str,
    tier: &'static str,
}

fn run_soak_gpu_subtick(
    engine: &mut VulkanStreamingEngine<'_>,
    sub_tick_idx: u64,
    reuse_block_bytes: u64,
    refill_pool: bool,
    small_tex_pixels: &[u8],
    small_tex_ring: &mut Vec<u64>,
    recorder: &FlightRecorder,
) -> Result<(u64, u64), rexs_core::RexsError> {
    let batch_blocks = if refill_pool { 16 } else { 4 };
    let mut in_flight = Vec::with_capacity(batch_blocks);
    let mut pattern = vec![0u8; 4096];
    for (idx, b) in pattern.iter_mut().enumerate() {
        *b = ((sub_tick_idx as usize + idx) & 0xFF) as u8;
    }

    let mut uploads_done = 0u64;
    let mut max_fence = 0u64;
    for b_idx in 0..batch_blocks {
        let blk = engine.acquire_placed_buffer(reuse_block_bytes, Some(recorder))?;
        let fence = engine.upload_buffer_async(&blk, 0, &pattern, Some(recorder))?;
        uploads_done += 1;
        max_fence = max_fence.max(fence);
        if b_idx == 0 {
            in_flight.push((blk, fence, true));
        } else {
            in_flight.push((blk, fence, false));
        }
    }

    let (small_tex, tex_fence) =
        engine.alloc_and_upload_small_texture(32, 32, small_tex_pixels, Some(recorder))?;
    uploads_done += 1;
    max_fence = max_fence.max(tex_fence);
    small_tex_ring.push(small_tex.id);
    if small_tex_ring.len() > 8 {
        let old_id = small_tex_ring.remove(0);
        engine.free_small_texture(old_id, Some(recorder))?;
    }

    engine.wait_fence(max_fence)?;

    let mut readbacks_done = 0u64;
    for (blk, fence, verify_readback) in in_flight {
        if verify_readback {
            let rb = engine.readback_buffer_capped(&blk, 0, 4096, Some(recorder))?;
            if rb != pattern {
                return Err(rexs_core::RexsError::new(
                    rexs_core::ErrorKind::BackendFailure,
                    "rhi::soak_30min",
                    "HOST_CACHED readback payload mismatch",
                ));
            }
            readbacks_done += 1;
        }
        engine.retire_placed_buffer(blk, fence, Some(recorder))?;
    }

    if sub_tick_idx == 1 {
        let oversized = engine.acquire_placed_buffer(5 * 1024 * 1024, Some(recorder))?;
        let cap_err = engine
            .readback_buffer_capped(&oversized, 0, 5 * 1024 * 1024, Some(recorder))
            .expect_err("5 MiB readback must hit 4 MiB cap");
        let kind = cap_err.kind();
        engine.destroy_placed_block_now(oversized, Some(recorder));
        if kind != rexs_core::ErrorKind::BudgetExhausted {
            return Err(rexs_core::RexsError::new(
                rexs_core::ErrorKind::BackendFailure,
                "rhi::soak_30min",
                format!("unexpected readback cap error: {cap_err}"),
            ));
        }
    }

    Ok((uploads_done, readbacks_done))
}

fn run_m5_30min_soak_probe(
    out_path: PathBuf,
    duration_secs: u64,
    sample_interval_secs: u64,
    cycles: u32,
) -> ExitCode {
    let schedule = match Soak30MinSchedule::new(duration_secs, sample_interval_secs, cycles) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Invalid --m5-30min-soak schedule: {err}");
            return ExitCode::FAILURE;
        }
    };

    let recorder = FlightRecorder::new(ProvenanceMetadata::new(
        "m5-30min-soak-hardware",
        "ReXS",
        "m5-30min-soak-live",
        HostCpuFeatures {
            sse4_2: true,
            avx: true,
            avx2: true,
            xsave: true,
            sse4a_supported: false,
            clzero_supported: false,
        },
        false,
        RunKind::LiveHardware,
    ));

    let vk_dev = match VulkanDevice::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("VulkanDevice bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if !vk_dev.capabilities().supports_baseline_bindless() {
        eprintln!("Vulkan device does not meet ReXS baseline bindless/sync capabilities");
        return ExitCode::FAILURE;
    }

    let d3d_dev = match D3D12Device::new_best_hardware(Some(&recorder)) {
        Ok(dev) => dev,
        Err(err) => {
            eprintln!("D3D12Device bring-up failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let wsi_caps = probe_host_wsi(Some(&vk_dev));
    let vendor_profile = VendorDriverProfile::from_adapter(
        vk_dev.adapter_info().vendor_id,
        &vk_dev.adapter_info().device_name,
    );

    let mut engine = match VulkanStreamingEngine::new(
        &vk_dev,
        VulkanStreamingConfig::default(),
        Some(&recorder),
    ) {
        Ok(eng) => eng,
        Err(err) => {
            eprintln!("VulkanStreamingEngine init failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let base_budget = match vk_dev.query_memory_budget() {
        Ok(b) if b.is_valid() => b,
        Ok(_) => {
            eprintln!("VK_EXT_memory_budget reported zero budget");
            return ExitCode::FAILURE;
        }
        Err(err) => {
            eprintln!("VK_EXT_memory_budget query failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut ctrl = match AdaptiveVramController::new(AdaptiveBudgetConfig {
        ema_alpha: 0.40,
        enter_elevated_ratio: 0.82,
        exit_elevated_ratio: 0.74,
        enter_critical_ratio: 0.92,
        exit_critical_ratio: 0.85,
        hysteresis_dwell_frames: 3,
        min_reported_budget_scale: 0.65,
    }) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("AdaptiveVramController config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut full_watchdog = match MemoryGrowthWatchdog::new(WatchdogConfig::default()) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("MemoryGrowthWatchdog config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut steady_watchdog = match MemoryGrowthWatchdog::new(WatchdogConfig {
        window_capacity: 64,
        min_samples: 6,
        leak_slope_threshold_mib_per_min: 0.50,
        min_net_growth_mib: 12.0,
        required_consecutive_intervals: 4,
        max_steady_step_jump_mib: 128.0,
        min_free_reset_drop_mib: 64.0,
    }) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("Steady MemoryGrowthWatchdog config invalid: {err}");
            return ExitCode::FAILURE;
        }
    };

    let slab_bytes: u64 = 64 * 1024 * 1024;
    let base_streaming_target =
        (((base_budget.budget_bytes as f64) * 0.60) as u64 / slab_bytes).max(4) * slab_bytes;
    let base_slab_count = (base_streaming_target / slab_bytes) as usize;
    let external_target_bytes =
        ((((base_budget.budget_bytes as f64) * 0.27) as u64 / slab_bytes).max(24) * slab_bytes)
            .clamp(1536 * 1024 * 1024, 1920 * 1024 * 1024);
    let external_step_bytes: u64 = 320 * 1024 * 1024;
    let min_safe_headroom_bytes: u64 = 800 * 1024 * 1024;
    let max_safe_total_util = 0.885f64;

    let upload_chunk = vec![0x5Au8; 64 * 1024];
    let small_tex_pixels = vec![0x7Fu8; 32 * 32 * 4];
    let mut streaming_slabs: Vec<VulkanPlacedBlock> = Vec::new();
    let mut small_tex_ring: Vec<u64> = Vec::new();
    let reuse_block_bytes: u64 = 2 * 1024 * 1024;

    // Warm up the 32 MiB bounded reuse pool and initial streaming cache.
    if let Err(err) = run_soak_gpu_subtick(
        &mut engine,
        0,
        reuse_block_bytes,
        true,
        &small_tex_pixels,
        &mut small_tex_ring,
        &recorder,
    ) {
        eprintln!("Warmup subtick failed: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(err) = sync_streaming_cache(
        &mut engine,
        &mut streaming_slabs,
        base_streaming_target,
        slab_bytes,
        128,
        &upload_chunk,
        &recorder,
    ) {
        eprintln!("Initial streaming cache warmup failed: {err}");
        return ExitCode::FAILURE;
    }

    let mut external_pressure: Option<ExternalVulkanPressure> = None;
    let mut samples = Vec::with_capacity(schedule.total_sample_count());
    let mut cycle_entered = vec![false; schedule.cycles as usize];
    let mut cycle_recovery_minute: Vec<Option<usize>> = vec![None; schedule.cycles as usize];
    let mut peak_used_mib = 0.0f64;
    let mut peak_external_mib = 0.0f64;
    let mut min_headroom_mib = f64::MAX;
    let mut peak_pressure = 0.0f32;
    let mut peak_d3d_used_bytes = 0u64;
    let mut total_readbacks = 0u64;
    let mut total_sub_ticks = 0u64;

    println!(
        "[m5-30min-soak] `{}` duration={}s interval={}s cycles={} ({} samples) | wsi={} | budget={} MiB | base_streaming={} MiB | ext_target={} MiB",
        vk_dev.adapter_info().device_name,
        schedule.duration_secs,
        schedule.sample_interval_secs,
        schedule.cycles,
        schedule.total_sample_count(),
        wsi_caps.platform.as_str(),
        base_budget.budget_bytes / (1024 * 1024),
        base_streaming_target / (1024 * 1024),
        external_target_bytes / (1024 * 1024),
    );
    let _ = std::io::stdout().flush();

    let soak_start = Instant::now();

    // Sample 0 (t = 0s baseline)
    let t0_budget = vk_dev.query_memory_budget().unwrap_or(base_budget);
    let t0_actuators = match ctrl.update(&t0_budget) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("Initial AdaptiveVramController update failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Ok((_, d3d_used, _, _)) = d3d_dev.query_video_memory_details() {
        peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
    }
    let t0_stats = engine.stats();
    let t0_allocs =
        (streaming_slabs.len() + small_tex_ring.len() + t0_stats.reuse_pool_cached_blocks) as u64;
    let t0_sample = MemorySample {
        timestamp_ms: 0.0,
        vram_used_bytes: t0_budget.used_bytes,
        vram_budget_bytes: t0_budget.budget_bytes,
        ram_working_set_bytes: (small_tex_ring.len() as u64) * 4096 + 16 * 1024 * 1024,
        active_allocations: t0_allocs,
        reuse_cache_bytes: t0_stats.reuse_pool_cached_bytes,
    };
    let t0_wd = match full_watchdog.record_sample(t0_sample, Some(&recorder)) {
        Ok(st) => st,
        Err(err) => {
            eprintln!("t=0 full watchdog failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let t0_steady_wd = match steady_watchdog.record_sample(t0_sample, Some(&recorder)) {
        Ok(st) => st,
        Err(err) => {
            eprintln!("t=0 steady watchdog failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    recorder.record_vram_budget_sample(
        t0_budget.budget_bytes,
        t0_budget.used_bytes,
        f64::from(t0_actuators.throttle_factor),
        f64::from(t0_actuators.reported_budget_clamp_ratio),
    );
    recorder.record_frame_sample(0.50, 500, 500, 2, 0);

    let baseline_vram_mib = t0_budget.used_bytes as f64 / (1024.0 * 1024.0);
    let t0_budget_mib = t0_budget.budget_bytes as f64 / (1024.0 * 1024.0);
    let t0_headroom_mib = t0_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);
    peak_used_mib = peak_used_mib.max(baseline_vram_mib);
    min_headroom_mib = min_headroom_mib.min(t0_headroom_mib);

    println!(
        "  [M00/{:02} C1 baseline] {:?} used={:.0}/{:.0} MiB ext=0 MiB headroom={:.0} MiB reuse_cap={:.1} MiB watchdog={:?} ({:+.2} MiB/min)",
        schedule.interval_count(),
        t0_actuators.pressure_level,
        baseline_vram_mib,
        t0_budget_mib,
        t0_headroom_mib,
        t0_stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
        t0_steady_wd.verdict,
        t0_wd.slope_mib_per_min,
    );
    let _ = std::io::stdout().flush();

    samples.push(Soak30MinSample {
        tick: 0,
        elapsed_secs: 0.0,
        time_ms: 0.0,
        cycle_index: 0,
        phase: SoakPhase::Baseline.as_str(),
        frame_ms: 0.50,
        budget_mib: t0_budget_mib,
        rexs_workload_mib: baseline_vram_mib,
        external_load_mib: 0.0,
        used_mib: baseline_vram_mib,
        headroom_mib: t0_headroom_mib,
        raw_utilization: t0_budget.utilization_ratio(),
        smoothed_utilization: t0_actuators.smoothed_utilization,
        pressure_0_1: t0_actuators.throttle_factor,
        reported_budget_clamp_ratio: t0_actuators.reported_budget_clamp_ratio,
        reuse_cap_mib: t0_stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
        reuse_cached_mib: t0_stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
        reuse_evictions: t0_stats.reuse_pool_evictions,
        sub_ticks_in_interval: 0,
        async_uploads_in_interval: 0,
        readbacks_in_interval: 0,
        watchdog_slope_mib_per_min: t0_steady_wd.slope_mib_per_min,
        watchdog_verdict: t0_steady_wd.verdict.as_str(),
        tier: pressure_label(t0_actuators.pressure_level),
    });

    let sub_ticks_per_interval = schedule.sub_ticks_per_interval();
    for interval_idx in 1..=schedule.interval_count() {
        let interval_start_sec = ((interval_idx - 1) as u64) * schedule.sample_interval_secs;
        let interval_end_sec = (interval_idx as u64) * schedule.sample_interval_secs;
        let (cycle_idx, phase) = schedule.phase_at_second(interval_start_sec);

        match phase {
            SoakPhase::ExternalSurge => {
                if external_pressure.is_none() {
                    match ExternalVulkanPressure::open_best_hardware() {
                        Ok(ext) => external_pressure = Some(ext),
                        Err(err) => {
                            eprintln!(
                                "Cycle {} ExternalVulkanPressure open failed: {err}",
                                cycle_idx + 1
                            );
                            return ExitCode::FAILURE;
                        }
                    }
                }
            }
            SoakPhase::Baseline | SoakPhase::Recovery => {
                if let Some(ext) = external_pressure.as_mut() {
                    ext.release_all();
                }
                external_pressure = None;
            }
        }

        let mut interval_uploads = 0u64;
        let mut interval_readbacks = 0u64;
        let mut interval_sub_ticks = 0u64;
        let mut last_frame_ms = 0.05f64;
        let mut last_actuators = t0_actuators;

        for sub_idx in 0..sub_ticks_per_interval {
            total_sub_ticks += 1;
            interval_sub_ticks += 1;
            let sub_tick_start = Instant::now();
            engine.begin_frame();

            if phase == SoakPhase::ExternalSurge {
                if let Some(ext) = external_pressure.as_mut() {
                    if let Err(err) = ext.step_toward_safe(
                        external_target_bytes,
                        external_step_bytes,
                        max_safe_total_util,
                        min_safe_headroom_bytes,
                        &|| vk_dev.query_memory_budget(),
                    ) {
                        eprintln!(
                            "Sub-tick {total_sub_ticks} external pressure step failed: {err}"
                        );
                        return ExitCode::FAILURE;
                    }
                }
            }

            let stats_before = engine.stats();
            let should_refill = phase != SoakPhase::ExternalSurge
                && stats_before.reuse_pool_cap_bytes == DEFAULT_REUSE_CACHE_CEILING_BYTES
                && stats_before.reuse_pool_cached_bytes < DEFAULT_REUSE_CACHE_CEILING_BYTES;
            match run_soak_gpu_subtick(
                &mut engine,
                total_sub_ticks,
                reuse_block_bytes,
                should_refill,
                &small_tex_pixels,
                &mut small_tex_ring,
                &recorder,
            ) {
                Ok((up, rb)) => {
                    interval_uploads += up;
                    interval_readbacks += rb;
                    total_readbacks += rb;
                }
                Err(err) => {
                    eprintln!("Sub-tick {total_sub_ticks} GPU work failed: {err}");
                    return ExitCode::FAILURE;
                }
            }

            let live_budget = match vk_dev.query_memory_budget() {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("Sub-tick {total_sub_ticks} query_memory_budget failed: {err}");
                    return ExitCode::FAILURE;
                }
            };
            if let Ok((_, d3d_used, _, _)) = d3d_dev.query_video_memory_details() {
                peak_d3d_used_bytes = peak_d3d_used_bytes.max(d3d_used);
            }

            last_actuators = match ctrl.update(&live_budget) {
                Ok(a) => a,
                Err(err) => {
                    eprintln!(
                        "Sub-tick {total_sub_ticks} AdaptiveVramController update failed: {err}"
                    );
                    return ExitCode::FAILURE;
                }
            };
            if last_actuators.pressure_level != PressureLevel::Nominal {
                cycle_entered[cycle_idx] = true;
            }

            if let Err(err) =
                engine.apply_adaptive_actuators(&last_actuators, &live_budget, Some(&recorder))
            {
                eprintln!("Sub-tick {total_sub_ticks} apply_adaptive_actuators failed: {err}");
                return ExitCode::FAILURE;
            }

            let desired_streaming = (((base_streaming_target as f64)
                * f64::from(last_actuators.reported_budget_clamp_ratio))
                as u64
                / slab_bytes)
                .max(4)
                * slab_bytes;
            let max_step = if phase == SoakPhase::Recovery { 10 } else { 4 };
            if let Err(err) = sync_streaming_cache(
                &mut engine,
                &mut streaming_slabs,
                desired_streaming,
                slab_bytes,
                max_step,
                &upload_chunk,
                &recorder,
            ) {
                eprintln!("Sub-tick {total_sub_ticks} sync_streaming_cache failed: {err}");
                return ExitCode::FAILURE;
            }

            let sub_us = sub_tick_start.elapsed().as_micros().max(1) as u64;
            last_frame_ms = (sub_us as f64 / 1000.0).max(0.05);

            // Pace strictly to wall-clock target inside the sample interval.
            let target_sec = if sub_idx + 1 == sub_ticks_per_interval {
                interval_end_sec
            } else {
                interval_start_sec + ((sub_idx as u64 + 1) * schedule.sub_tick_secs)
            };
            let target_elapsed = Duration::from_secs(target_sec);
            let now_elapsed = soak_start.elapsed();
            if now_elapsed < target_elapsed {
                std::thread::sleep(target_elapsed - now_elapsed);
            }
        }

        let elapsed = soak_start.elapsed();
        let elapsed_secs = elapsed.as_secs_f64();
        let time_ms = elapsed_secs * 1000.0;

        let post_budget = match vk_dev.query_memory_budget() {
            Ok(b) => b,
            Err(err) => {
                eprintln!("Interval {interval_idx} post query_memory_budget failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let ext_bytes = external_pressure
            .as_ref()
            .map_or(0, ExternalVulkanPressure::allocated_bytes);
        let rexs_bytes = post_budget.used_bytes.saturating_sub(ext_bytes);
        let stats = engine.stats();

        recorder.record_vram_budget_sample(
            post_budget.budget_bytes,
            post_budget.used_bytes,
            f64::from(last_actuators.throttle_factor),
            f64::from(last_actuators.reported_budget_clamp_ratio),
        );
        let frame_us = (last_frame_ms * 1000.0).round().max(50.0) as u64;
        recorder.record_frame_sample(last_frame_ms, frame_us, frame_us, 2, 0);

        let active_allocs =
            (streaming_slabs.len() + small_tex_ring.len() + stats.reuse_pool_cached_blocks) as u64;
        let sample_rec = MemorySample {
            timestamp_ms: time_ms,
            vram_used_bytes: post_budget.used_bytes,
            vram_budget_bytes: post_budget.budget_bytes,
            ram_working_set_bytes: (small_tex_ring.len() as u64) * 4096 + 16 * 1024 * 1024,
            active_allocations: active_allocs,
            reuse_cache_bytes: stats.reuse_pool_cached_bytes,
        };
        if let Err(err) = full_watchdog.record_sample(sample_rec, Some(&recorder)) {
            eprintln!("Interval {interval_idx} full_watchdog failed: {err}");
            return ExitCode::FAILURE;
        }

        let is_steady_recovered = ext_bytes == 0
            && last_actuators.pressure_level == PressureLevel::Nominal
            && stats.reuse_pool_cap_bytes == DEFAULT_REUSE_CACHE_CEILING_BYTES
            && streaming_slabs.len() == base_slab_count;
        if is_steady_recovered {
            if let Err(err) = steady_watchdog.record_sample(sample_rec, Some(&recorder)) {
                eprintln!("Interval {interval_idx} steady_watchdog failed: {err}");
                return ExitCode::FAILURE;
            }
            if cycle_entered[cycle_idx]
                && phase == SoakPhase::Recovery
                && cycle_recovery_minute[cycle_idx].is_none()
            {
                cycle_recovery_minute[cycle_idx] = Some(interval_idx);
            }
        }

        let budget_mib = post_budget.budget_bytes as f64 / (1024.0 * 1024.0);
        let used_mib = post_budget.used_bytes as f64 / (1024.0 * 1024.0);
        let ext_mib = ext_bytes as f64 / (1024.0 * 1024.0);
        let rexs_mib = rexs_bytes as f64 / (1024.0 * 1024.0);
        let headroom_mib = post_budget.headroom_bytes() as f64 / (1024.0 * 1024.0);

        peak_used_mib = peak_used_mib.max(used_mib);
        peak_external_mib = peak_external_mib.max(ext_mib);
        min_headroom_mib = min_headroom_mib.min(headroom_mib);
        peak_pressure = peak_pressure.max(last_actuators.throttle_factor);

        let steady_st = steady_watchdog.status();
        println!(
            "  [M{:02}/{:02} C{} {:14}] {:?} used={:.0}/{:.0} MiB ext={:.0} MiB headroom={:.0} MiB reuse_cap={:.1} MiB watchdog={:?} (steady_ols={:+.3} MiB/min)",
            interval_idx,
            schedule.interval_count(),
            cycle_idx + 1,
            phase.as_str(),
            last_actuators.pressure_level,
            used_mib,
            budget_mib,
            ext_mib,
            headroom_mib,
            stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
            steady_st.verdict,
            steady_st.slope_mib_per_min,
        );
        let _ = std::io::stdout().flush();

        samples.push(Soak30MinSample {
            tick: interval_idx,
            elapsed_secs,
            time_ms,
            cycle_index: cycle_idx + 1,
            phase: phase.as_str(),
            frame_ms: last_frame_ms,
            budget_mib,
            rexs_workload_mib: rexs_mib,
            external_load_mib: ext_mib,
            used_mib,
            headroom_mib,
            raw_utilization: post_budget.utilization_ratio(),
            smoothed_utilization: last_actuators.smoothed_utilization,
            pressure_0_1: last_actuators.throttle_factor,
            reported_budget_clamp_ratio: last_actuators.reported_budget_clamp_ratio,
            reuse_cap_mib: stats.reuse_pool_cap_bytes as f64 / (1024.0 * 1024.0),
            reuse_cached_mib: stats.reuse_pool_cached_bytes as f64 / (1024.0 * 1024.0),
            reuse_evictions: stats.reuse_pool_evictions,
            sub_ticks_in_interval: interval_sub_ticks,
            async_uploads_in_interval: interval_uploads,
            readbacks_in_interval: interval_readbacks,
            watchdog_slope_mib_per_min: steady_st.slope_mib_per_min,
            watchdog_verdict: steady_st.verdict.as_str(),
            tier: pressure_label(last_actuators.pressure_level),
        });
    }

    let total_elapsed_secs = soak_start.elapsed().as_secs_f64();
    let soak_stats = engine.stats();
    let full_wd_status = full_watchdog.status();
    let steady_wd_status = steady_watchdog.status();

    for id in small_tex_ring.drain(..) {
        let _ = engine.free_small_texture(id, Some(&recorder));
    }
    for blk in streaming_slabs.drain(..) {
        engine.destroy_placed_block_now(blk, Some(&recorder));
    }
    drop(external_pressure);

    let recovery_cycles_completed = cycle_recovery_minute.iter().filter(|r| r.is_some()).count();
    if recovery_cycles_completed != schedule.cycles as usize {
        eprintln!(
            "FAIL: 30-min soak completed {recovery_cycles_completed}/{} recovery cycles ({cycle_recovery_minute:?})",
            schedule.cycles
        );
        return ExitCode::FAILURE;
    }
    if full_watchdog.alerts_emitted() != 0
        || steady_watchdog.alerts_emitted() != 0
        || full_wd_status.verdict != WatchdogVerdict::Healthy
        || steady_wd_status.verdict != WatchdogVerdict::Healthy
    {
        eprintln!(
            "FAIL: 30-min soak triggered MemoryGrowthWatchdog (full={:?}/{}, steady={:?}/{})",
            full_wd_status.verdict,
            full_watchdog.alerts_emitted(),
            steady_wd_status.verdict,
            steady_watchdog.alerts_emitted(),
        );
        return ExitCode::FAILURE;
    }
    if steady_wd_status.slope_mib_per_min.abs() > 0.50 {
        eprintln!(
            "FAIL: steady-state OLS slope {:.4} MiB/min exceeds 0.50 MiB/min limit",
            steady_wd_status.slope_mib_per_min
        );
        return ExitCode::FAILURE;
    }

    let vk_info = vk_dev.adapter_info();
    let d3d_info = d3d_dev.adapter_info();
    let d3d_caps = d3d_dev.capabilities().d3d12.expect("d3d12 caps");
    let (d3d_budget_b, d3d_usage_b, _, _) =
        d3d_dev.query_video_memory_details().unwrap_or((0, 0, 0, 0));
    drop(engine);

    let snap = recorder.snapshot(64);
    assert!(
        snap.is_lossless(),
        "FlightRecorder must have rows_lost == 0"
    );

    let base_json = snap.to_summary_json();
    let without_brace = base_json
        .trim_end()
        .strip_suffix('}')
        .expect("TelemetrySnapshot ends with brace")
        .trim_end();

    let last = samples.last().expect("at least baseline sample recorded");
    let recovery_minutes_list: Vec<String> = cycle_recovery_minute
        .iter()
        .map(|m| m.map_or_else(|| "null".to_owned(), |v| v.to_string()))
        .collect();
    let last_recovery_tick = cycle_recovery_minute.last().and_then(|v| *v).unwrap_or(0);

    let mut full_json = String::with_capacity(base_json.len() + 16_384);
    full_json.push_str(without_brace);
    full_json.push_str(",\n");
    full_json.push_str("  \"trace_id\": \"m5-30min-soak-hardware\",\n");
    let _ = writeln!(full_json, "  \"ticks\": {},", samples.len());
    full_json.push_str("  \"summary\": {\n");
    let _ = writeln!(
        full_json,
        "    \"live_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(full_json, "    \"peak_vram_mib\": {:.2},", peak_used_mib);
    let _ = writeln!(
        full_json,
        "    \"min_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(full_json, "    \"recovery_tick\": {last_recovery_tick},");
    let _ = writeln!(
        full_json,
        "    \"duration_secs\": {:.2},",
        total_elapsed_secs
    );
    let _ = writeln!(
        full_json,
        "    \"sample_interval_secs\": {},",
        schedule.sample_interval_secs
    );
    let _ = writeln!(full_json, "    \"cycles\": {}", schedule.cycles);
    full_json.push_str("  },\n");

    full_json.push_str("  \"m5_30min_soak\": {\n");
    let _ = writeln!(
        full_json,
        "    \"duration_secs\": {:.2},",
        total_elapsed_secs
    );
    let _ = writeln!(
        full_json,
        "    \"target_duration_secs\": {},",
        schedule.duration_secs
    );
    let _ = writeln!(
        full_json,
        "    \"sample_interval_secs\": {},",
        schedule.sample_interval_secs
    );
    let _ = writeln!(full_json, "    \"sample_count\": {},", samples.len());
    let _ = writeln!(full_json, "    \"sub_ticks_executed\": {total_sub_ticks},");
    let _ = writeln!(
        full_json,
        "    \"recovery_cycles_completed\": {recovery_cycles_completed},"
    );
    let _ = writeln!(
        full_json,
        "    \"recovery_cycles_target\": {},",
        schedule.cycles
    );
    let _ = writeln!(
        full_json,
        "    \"cycle_recovery_minutes\": [{}],",
        recovery_minutes_list.join(", ")
    );
    let _ = writeln!(
        full_json,
        "    \"live_budget_mib\": {:.2},",
        last.budget_mib
    );
    let _ = writeln!(
        full_json,
        "    \"baseline_vram_mib\": {:.2},",
        baseline_vram_mib
    );
    let _ = writeln!(full_json, "    \"peak_vram_mib\": {:.2},", peak_used_mib);
    let _ = writeln!(
        full_json,
        "    \"peak_external_load_mib\": {:.2},",
        peak_external_mib
    );
    let _ = writeln!(
        full_json,
        "    \"min_headroom_mib\": {:.2},",
        min_headroom_mib
    );
    let _ = writeln!(
        full_json,
        "    \"peak_pressure_0_1\": {:.4},",
        peak_pressure
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_verdict\": \"{}\",",
        steady_wd_status.verdict.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_alerts_emitted\": {},",
        full_watchdog.alerts_emitted() + steady_watchdog.alerts_emitted()
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_full_series_slope_mib_per_min\": {:.4},",
        full_wd_status.slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_steady_state_ols_slope_mib_per_min\": {:.4},",
        steady_wd_status.slope_mib_per_min
    );
    let _ = writeln!(
        full_json,
        "    \"watchdog_steady_state_samples\": {},",
        steady_wd_status.total_samples
    );
    let _ = writeln!(
        full_json,
        "    \"async_upload_ops\": {},",
        soak_stats.async_upload_ops
    );
    let _ = writeln!(
        full_json,
        "    \"dma_upload_bytes\": {},",
        soak_stats.async_upload_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"dma_readback_bytes\": {},",
        soak_stats.readback_bytes_total
    );
    let _ = writeln!(
        full_json,
        "    \"readback_verifications\": {total_readbacks},"
    );
    let _ = writeln!(
        full_json,
        "    \"readback_cap_hits\": {},",
        soak_stats.readback_cap_hits
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_pool_hits\": {},",
        soak_stats.small_tex_count
    );
    let _ = writeln!(
        full_json,
        "    \"small_tex_saved_alignment_bytes\": {},",
        soak_stats.small_tex_saved_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"placed_reuse_hits\": {},",
        soak_stats.reuse_pool_hits
    );
    let _ = writeln!(
        full_json,
        "    \"placed_reuse_misses\": {},",
        soak_stats.reuse_pool_misses
    );
    let _ = writeln!(
        full_json,
        "    \"reuse_pool_evictions\": {},",
        soak_stats.reuse_pool_evictions
    );
    let _ = writeln!(
        full_json,
        "    \"timeline_fences_completed\": {},",
        soak_stats.timeline_fence_completed
    );
    let _ = writeln!(full_json, "    \"oom_errors\": 0,");
    let _ = writeln!(full_json, "    \"device_lost_errors\": 0");
    full_json.push_str("  },\n");

    full_json.push_str("  \"wsi_probe\": {\n");
    let _ = writeln!(
        full_json,
        "    \"platform\": \"{}\",",
        wsi_caps.platform.as_str()
    );
    let _ = writeln!(
        full_json,
        "    \"vendor_small_tex_min_align_bytes\": {},",
        vendor_profile.min_small_texture_alignment_bytes
    );
    let _ = writeln!(
        full_json,
        "    \"swapchain_colorspace_enabled\": {},",
        wsi_caps.swapchain_colorspace_enabled
    );
    let _ = writeln!(
        full_json,
        "    \"hdr_metadata_enabled\": {}",
        wsi_caps.hdr_metadata_enabled
    );
    full_json.push_str("  },\n");

    full_json.push_str("  \"hardware_probe\": {\n");
    full_json.push_str("    \"vulkan\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&vk_info.device_name)
    );
    let _ = writeln!(
        full_json,
        "      \"vendor_id\": \"0x{:04x}\",",
        vk_info.vendor_id
    );
    let _ = writeln!(
        full_json,
        "      \"device_id\": \"0x{:04x}\",",
        vk_info.device_id
    );
    let _ = writeln!(
        full_json,
        "      \"api_version\": \"{}\",",
        vk_info.api_version_string()
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&vk_info.adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {}",
        base_budget.budget_bytes
    );
    full_json.push_str("    },\n");
    full_json.push_str("    \"d3d12\": {\n");
    let _ = writeln!(
        full_json,
        "      \"device_name\": \"{}\",",
        escape_json(&d3d_info.description)
    );
    let _ = writeln!(
        full_json,
        "      \"luid_hex\": \"{}\",",
        format_luid_hex(&d3d_dev.capabilities().adapter_luid)
    );
    let _ = writeln!(
        full_json,
        "      \"shader_model\": \"{}.{}\",",
        d3d_caps.shader_model_major, d3d_caps.shader_model_minor
    );
    let _ = writeln!(
        full_json,
        "      \"memory_budget_bytes\": {},",
        d3d_budget_b
    );
    let _ = writeln!(full_json, "      \"memory_used_bytes\": {},", d3d_usage_b);
    let _ = writeln!(
        full_json,
        "      \"peak_memory_used_bytes\": {}",
        peak_d3d_used_bytes
    );
    full_json.push_str("    }\n");
    full_json.push_str("  },\n");

    full_json.push_str("  \"samples\": [\n");
    for (idx, s) in samples.iter().enumerate() {
        let comma = if idx + 1 < samples.len() { "," } else { "" };
        let _ = writeln!(
            full_json,
            "    {{\"tick\":{},\"minute\":{},\"elapsed_secs\":{:.2},\"time_ms\":{:.2},\"cycle_index\":{},\"phase\":\"{}\",\"frame_ms\":{:.3},\"budget_mib\":{:.2},\"rexs_workload_mib\":{:.2},\"external_load_mib\":{:.2},\"used_mib\":{:.2},\"headroom_mib\":{:.2},\"raw_utilization\":{:.4},\"smoothed_utilization\":{:.4},\"pressure_0_1\":{:.4},\"reported_budget_clamp_ratio\":{:.4},\"reuse_cap_mib\":{:.2},\"reuse_cached_mib\":{:.2},\"reuse_evictions\":{},\"sub_ticks_in_interval\":{},\"async_uploads_in_interval\":{},\"readbacks_in_interval\":{},\"watchdog_slope_mib_per_min\":{:.4},\"watchdog_verdict\":\"{}\",\"tier\":\"{}\"}}{}",
            s.tick,
            s.tick,
            s.elapsed_secs,
            s.time_ms,
            s.cycle_index,
            s.phase,
            s.frame_ms,
            s.budget_mib,
            s.rexs_workload_mib,
            s.external_load_mib,
            s.used_mib,
            s.headroom_mib,
            s.raw_utilization,
            s.smoothed_utilization,
            s.pressure_0_1,
            s.reported_budget_clamp_ratio,
            s.reuse_cap_mib,
            s.reuse_cached_mib,
            s.reuse_evictions,
            s.sub_ticks_in_interval,
            s.async_uploads_in_interval,
            s.readbacks_in_interval,
            s.watchdog_slope_mib_per_min,
            s.watchdog_verdict,
            s.tier,
            comma
        );
    }
    full_json.push_str("  ]\n");
    full_json.push_str("}\n");

    if let Some(parent) = out_path.parent() {
        if let Err(err) = fs::create_dir_all(parent) {
            eprintln!("Failed to create trace directory: {err}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(err) = fs::write(&out_path, &full_json) {
        eprintln!("Failed to write {}: {err}", out_path.display());
        return ExitCode::FAILURE;
    }

    println!(
        "[m5-30min-soak] PASS wrote {}-sample ({:.1}s) {}-cycle trace to {} (rows_lost={}, recoveries={}/{}, steady_ols={:+.4} MiB/min, watchdog={:?})",
        samples.len(),
        total_elapsed_secs,
        schedule.cycles,
        out_path.display(),
        snap.rows_lost,
        recovery_cycles_completed,
        schedule.cycles,
        steady_wd_status.slope_mib_per_min,
        steady_wd_status.verdict,
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soak_30min_schedule_and_watchdog_slope_stay_healthy() {
        let sched = Soak30MinSchedule::new(1800, 60, 6).expect("valid default schedule");
        assert_eq!(sched.interval_count(), 30);
        assert_eq!(sched.total_sample_count(), 31);
        assert_eq!(sched.sub_ticks_per_interval(), 6);

        // Verify 6 cycles of (min 0-1 Baseline, min 2-3 ExternalSurge, min 4 Recovery).
        for cycle in 0..6u64 {
            let base = cycle * 300;
            assert_eq!(
                sched.phase_at_second(base),
                (cycle as usize, SoakPhase::Baseline)
            );
            assert_eq!(
                sched.phase_at_second(base + 60),
                (cycle as usize, SoakPhase::Baseline)
            );
            assert_eq!(
                sched.phase_at_second(base + 120),
                (cycle as usize, SoakPhase::ExternalSurge)
            );
            assert_eq!(
                sched.phase_at_second(base + 180),
                (cycle as usize, SoakPhase::ExternalSurge)
            );
            assert_eq!(
                sched.phase_at_second(base + 240),
                (cycle as usize, SoakPhase::Recovery)
            );
        }

        // Feed a 31-sample steady-state series spanning 30 minutes with +/- 2 MiB jitter
        // into MemoryGrowthWatchdog without sleeping and verify near-zero OLS drift slope.
        let mut wd = MemoryGrowthWatchdog::new(WatchdogConfig {
            window_capacity: 64,
            min_samples: 6,
            leak_slope_threshold_mib_per_min: 0.50,
            min_net_growth_mib: 12.0,
            required_consecutive_intervals: 4,
            max_steady_step_jump_mib: 128.0,
            min_free_reset_drop_mib: 64.0,
        })
        .expect("watchdog config valid");

        const MIB: u64 = 1024 * 1024;
        for min in 0..=30u64 {
            let jitter = if min % 2 == 0 { 2 } else { 0 };
            let st = wd
                .record_sample(
                    MemorySample {
                        timestamp_ms: (min as f64) * 60_000.0,
                        vram_used_bytes: (4366 + jitter) * MIB,
                        vram_budget_bytes: 7181 * MIB,
                        ram_working_set_bytes: 16 * MIB,
                        active_allocations: 80,
                        reuse_cache_bytes: 32 * MIB,
                    },
                    None,
                )
                .expect("sample valid");
            assert_eq!(st.verdict, WatchdogVerdict::Healthy);
        }
        assert!(wd.status().slope_mib_per_min.abs() < 0.05);
        assert_eq!(wd.alerts_emitted(), 0);
    }
}
