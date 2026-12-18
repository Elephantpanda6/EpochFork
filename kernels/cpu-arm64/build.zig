const std = @import("std");

pub fn build(b: *std.Build) void {
    const optimize = b.standardOptimizeOption(.{});
    const host_target = b.standardTargetOptions(.{});

    // Strictly aarch64 with isolated per-ISA translation units so SVE2 or CRC32
    // instructions can never leak into baseline ARMv8-A CPUs.
    const base_query: std.Target.Query = .{
        .cpu_arch = .aarch64,
        .os_tag = host_target.result.os.tag,
        .abi = host_target.result.abi,
        .cpu_model = .{ .explicit = &std.Target.aarch64.cpu.generic },
    };
    const neon_query: std.Target.Query = .{
        .cpu_arch = .aarch64,
        .os_tag = host_target.result.os.tag,
        .abi = host_target.result.abi,
        .cpu_model = .{ .explicit = &std.Target.aarch64.cpu.generic },
        .cpu_features_add = std.Target.aarch64.featureSet(&.{ .neon, .crc }),
    };
    const sve2_query: std.Target.Query = .{
        .cpu_arch = .aarch64,
        .os_tag = host_target.result.os.tag,
        .abi = host_target.result.abi,
        .cpu_model = .{ .explicit = &std.Target.aarch64.cpu.generic },
        .cpu_features_add = std.Target.aarch64.featureSet(&.{ .neon, .crc, .sve, .sve2 }),
    };

    const base_target = b.resolveTargetQuery(base_query);
    const neon_target = b.resolveTargetQuery(neon_query);
    const sve2_target = b.resolveTargetQuery(sve2_query);

    const linux_pic: ?bool = if (host_target.result.os.tag == .linux) true else null;
    const linux_stack_check: ?bool = if (host_target.result.os.tag == .linux) false else null;

    const neon_mod = b.createModule(.{
        .root_source_file = b.path("src/neon.zig"),
        .target = neon_target,
        .optimize = optimize,
        .pic = linux_pic,
        .stack_check = linux_stack_check,
    });
    const lib_neon = b.addLibrary(.{
        .linkage = .static,
        .name = "epochfork_k_neon",
        .root_module = neon_mod,
        .use_llvm = true,
    });
    b.installArtifact(lib_neon);

    const sve2_mod = b.createModule(.{
        .root_source_file = b.path("src/sve2.zig"),
        .target = sve2_target,
        .optimize = optimize,
        .pic = linux_pic,
        .stack_check = linux_stack_check,
    });
    const lib_sve2 = b.addLibrary(.{
        .linkage = .static,
        .name = "epochfork_k_sve2",
        .root_module = sve2_mod,
        .use_llvm = true,
    });
    b.installArtifact(lib_sve2);

    const core_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = base_target,
        .optimize = optimize,
        .pic = linux_pic,
        .stack_check = linux_stack_check,
    });
    core_mod.linkLibrary(lib_neon);
    core_mod.linkLibrary(lib_sve2);
    const lib_core = b.addLibrary(.{
        .linkage = .static,
        .name = "epochfork_k_arm64_core",
        .root_module = core_mod,
        .use_llvm = true,
    });
    b.installArtifact(lib_core);

    const unit_tests = b.addTest(.{
        .name = "epochfork-cpu-arm64-tests",
        .root_module = core_mod,
        .use_llvm = true,
    });

    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run EpochFork ARM64 NEON/SVE2 kernel unit tests");
    test_step.dependOn(&run_tests.step);
}
