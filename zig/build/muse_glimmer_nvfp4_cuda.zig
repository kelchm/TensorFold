//! Muse Glimmer 1.5 (30B NVFP4) CUDA family over the runtime, core, lanes and dense engine.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, dense: *std.Build.Module) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer_nvfp4/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "cuda_dense", .module = dense },
            .{ .name = "dflash", .module = dense.import_table.get("dflash").? },
        },
    });
}

pub fn host(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-muse-glimmer-nvfp4-cuda-host", "Muse Glimmer 1.5 NVFP4 on CUDA: decode rows, fused flags and swizzled weights without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}
