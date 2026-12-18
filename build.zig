const std = @import("std");

pub fn build(b: *std.Build) void {
    const optimize = b.standardOptimizeOption(.{});
    const host_target = b.standardTargetOptions(.{});

    // Strictly x86_64 with isolated per-ISA compilation units so AVX-512
    // instructions can never leak into AVX2-only CPUs (e.g. Raptor Lake mobile).
    const base_query: std.Target.Query = .{
        .cpu_arch = .x86_64,
        .os_tag = host_target.result.os.tag,
        .abi = host_target.result.abi,
        .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64 },
    };
    const avx2_query: std.Target.Query = .{
        .cpu_arch = .x86_64,
        .os_tag = host_target.result.os.tag,
        .abi = host_target.result.abi,
        .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 },
    };
    const avx512_query: std.Target.Query = .{
        .cpu_arch = .x86_64,
        .os_tag = host_target.result.os.tag,
        .abi = host_target.result.abi,
        .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v4 },
    };

    const base_target = b.resolveTargetQuery(base_query);
    const avx2_target = b.resolveTargetQuery(avx2_query);
    const avx512_target = b.resolveTargetQuery(avx512_query);

    const linux_pic: ?bool = if (host_target.result.os.tag == .linux) true else null;
    const linux_stack_check: ?bool = if (host_target.result.os.tag == .linux) false else null;

    const avx2_mod = b.createModule(.{
        .root_source_file = b.path("kernels/cpu-x64/src/avx2.zig"),
        .target = avx2_target,
        .optimize = optimize,
        .pic = linux_pic,
        .stack_check = linux_stack_check,
    });
    const lib_avx2 = b.addLibrary(.{
        .linkage = .static,
        .name = "epochfork_k_avx2",
        .root_module = avx2_mod,
        .use_llvm = true,
    });
    b.installArtifact(lib_avx2);

    const avx512_mod = b.createModule(.{
        .root_source_file = b.path("kernels/cpu-x64/src/avx512.zig"),
        .target = avx512_target,
        .optimize = optimize,
        .pic = linux_pic,
        .stack_check = linux_stack_check,
    });
    const lib_avx512 = b.addLibrary(.{
        .linkage = .static,
        .name = "epochfork_k_avx512",
        .root_module = avx512_mod,
        .use_llvm = true,
    });
    b.installArtifact(lib_avx512);

    const core_mod = b.createModule(.{
        .root_source_file = b.path("kernels/cpu-x64/src/root.zig"),
        .target = base_target,
        .optimize = optimize,
        .pic = linux_pic,
        .stack_check = linux_stack_check,
    });
    core_mod.linkLibrary(lib_avx2);
    core_mod.linkLibrary(lib_avx512);
    const lib_core = b.addLibrary(.{
        .linkage = .static,
        .name = "epochfork_k_core",
        .root_module = core_mod,
        .use_llvm = true,
    });
    b.installArtifact(lib_core);

    const fast_v2_mod = b.createModule(.{
        .root_source_file = b.path("kernels/cpu-x64/src/fast_v2.zig"),
        .target = base_target,
        .optimize = optimize,
        .pic = linux_pic,
        .stack_check = linux_stack_check,
    });
    const lib_fast_v2 = b.addLibrary(.{
        .linkage = .static,
        .name = "epochfork_k_fast_v2",
        .root_module = fast_v2_mod,
        .use_llvm = true,
    });
    b.installArtifact(lib_fast_v2);

    const unit_tests = b.addTest(.{
        .name = "epochfork-cpu-x64-tests",
        .root_module = core_mod,
        .use_llvm = true,
    });
    const run_tests = b.addRunArtifact(unit_tests);

    const fast_v2_tests = b.addTest(.{
        .name = "epochfork-cpu-x64-fast-v2-tests",
        .root_module = fast_v2_mod,
        .use_llvm = true,
    });
    const run_fast_v2_tests = b.addRunArtifact(fast_v2_tests);

    const test_step = b.step("test", "Run EpochFork x86_64 SIMD kernel unit tests");
    test_step.dependOn(&run_tests.step);
    test_step.dependOn(&run_fast_v2_tests.step);
}
