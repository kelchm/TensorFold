const std = @import("std");
const cuda = @import("cuda");
const mm = @import("mm");
const kernels: mm.Kernels = .{
    .by_rows = .{ .{ .id = 16 }, .{ .id = 32 }, .{ .id = 64 }, .{ .id = 128 } },
    .packed_rows = @splat(.{ .{ .id = 16 }, .{ .id = 32 }, .{ .id = 64 }, .{ .id = 128 } }),
    .prompt = .{ .id = 512 },
    .reduce = .{ .id = 1024 },
    .tile = .{},
    .tile_packed = @splat(.{}),
    .pdl = false,
};
test "verify and draft windows keep shape-selected split K at every width" {
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 2, 3, 4, 8, 16, 17, 31, 32 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&kernels, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, false);
        try std.testing.expectEqual(@as(usize, 2), cuda.count);
        try std.testing.expectEqual(@as(u32, 4), cuda.configs[0].grid.z);
        try std.testing.expectEqual(@as(u32, 1024), cuda.symbols[1]);
    };
}
test "prompt flag chooses one K slice even for one row, alone or many" {
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 3, 16, 64, 127, 128, 129, 2048 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&kernels, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, true);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(@as(u32, 1), cuda.configs[0].grid.z);
        try std.testing.expectEqual(@as(u32, 256), cuda.configs[0].block.x);
    };
}

test "fixed K prompt experiment uses the same shape split across bucket, offset and tail boundaries" {
    var k = kernels;
    k.prompt_fixed_k = true;
    for ([_]u8{ 16, 4, 6, 8 }) |bits| for ([_]usize{ 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2048 }) |rows| {
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096 + 7 * 2048 * 2, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits }, 16384, 32768, rows, false, true);
        try std.testing.expectEqual(@as(usize, 2 * ((rows + 63) / 64)), cuda.count);
        var i: usize = 0;
        while (i < cuda.count) : (i += 2) {
            try std.testing.expectEqual(@as(u32, 4), cuda.configs[i].grid.z);
            try std.testing.expectEqual(@as(u32, 1024), cuda.symbols[i + 1]);
        }
    };
    try std.testing.expect(!kernels.prompt_fixed_k);
}

test "two-stage packed prompt kernels dispatch 4/6/8-bit prompts and leave verify, fixed-k and bf16 unchanged" {
    var k = kernels;
    k.prompt_s2 = .{ .{ .id = 2004 }, .{ .id = 2006 }, .{ .id = 2008 } };
    for ([_]u8{ 4, 6, 8 }) |bits| {
        const w: mm.Tiled = .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = bits };
        for ([_]usize{ 1, 64, 127, 128, 129, 2048 }) |rows| {
            cuda.count = 0;
            try mm.matmul(&k, .{}, 4096, 2048, w, 16384, 32768, rows, false, true);
            try std.testing.expectEqual(@as(usize, 1), cuda.count);
            try std.testing.expectEqual(@as(u32, bits) + 2000, cuda.symbols[0]);
            try std.testing.expectEqual(@divExact(mm.sharedBytes(bits, 128), 3) * 2, cuda.configs[0].shared);
        }
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096, 2048, w, 16384, 32768, 8, false, false);
        try std.testing.expectEqual(@as(u32, 16), cuda.symbols[0]);
    }
    cuda.count = 0;
    try mm.matmul(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 0, .n = 4096, .k = 2048, .bits = 16 }, 16384, 32768, 256, false, true);
    try std.testing.expectEqual(@as(u32, 512), cuda.symbols[0]);
    k.prompt_fixed_k = true;
    cuda.count = 0;
    try mm.matmul(&k, .{}, 4096, 2048, .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = 4 }, 16384, 32768, 128, false, true);
    try std.testing.expectEqual(@as(u32, 64), cuda.symbols[0]);
}

test "TF_GLM_SHARED_SLOT: a one-launch call takes its strided kernel and grid with the row stride, others none" {
    var k = kernels;
    k.prompt_s2 = .{ .{ .id = 2004 }, .{ .id = 2006 }, .{ .id = 2008 } };
    const w: mm.Tiled = .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = 4 };
    cuda.count = 0;
    try std.testing.expect(!try mm.matmulStrided(&k, .{}, 4096, 2048, w, 16384, 9 * 4096, 2048, false, true)); // none loaded
    k.strided = .{ .prompt = .{ .id = 4096 }, .packed_prompt = .{ .{ .id = 4097 }, .{ .id = 4098 }, .{ .id = 4099 } } };
    for ([_]u8{ 16, 4, 6, 8 }, 0..) |bits, wi| for ([_]usize{ 1, 3, 127, 128, 129, 2048 }) |rows| for ([_]bool{ false, true }) |one| {
        var t = w;
        t.bits = bits;
        cuda.count = 0;
        const took = try mm.matmulStrided(&k, .{}, 4096, 2048, t, 16384, 9 * 4096, rows, bits == 8, one);
        try std.testing.expectEqual(one or rows >= 128, took);
        if (!took) {
            try std.testing.expectEqual(@as(usize, 0), cuda.count);
            continue;
        }
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(@as(u32, 4096 + @as(u32, @intCast(wi))), cuda.symbols[0]);
        try std.testing.expectEqual(@as(c_longlong, 9 * 4096), cuda.last_ll);
        const strided = cuda.configs[0];
        const args = cuda.nargs[0];
        try mm.matmul(&k, .{}, 4096, 2048, t, 16384, 32768, rows, bits == 8, one); // the call it stands for
        try std.testing.expectEqual(@as(usize, 2), cuda.count);
        try std.testing.expectEqual(cuda.configs[1].grid, strided.grid);
        try std.testing.expectEqual(cuda.configs[1].block, strided.block);
        try std.testing.expectEqual(cuda.configs[1].pdl, strided.pdl);
        if (one or wi == 0) try std.testing.expectEqual(cuda.configs[1].shared, strided.shared) else try std.testing.expectEqual(mm.sharedBytesStages(bits, 128, 2), strided.shared);
        try std.testing.expectEqual(cuda.nargs[1] + 1, args);
    };
    k.prompt_fixed_k = true; // its prompt calls take K slices: put_slot keeps them
    try std.testing.expect(!try mm.matmulStrided(&k, .{}, 4096, 2048, w, 16384, 9 * 4096, 2048, false, true));
    k.prompt_fixed_k = false;
    try std.testing.expectError(error.BadShape, mm.matmulStrided(&k, .{}, 4096, 2048, w, 16384, 4095, 2048, false, true));
    try std.testing.expectError(error.BadShape, mm.matmulStrided(&k, .{}, 4096, 2048, w, 16386, 9 * 4096, 2048, false, true));
}

test "TF_GLM_MM_FAST4: 4-bit prompt kernels take the f symbols, every other width its own" {
    try std.testing.expectEqualStrings("glm_mm4_128s2f", mm.promptSymbol(4, true, .off, ""));
    try std.testing.expectEqualStrings("glm_mm4_128s2f_ld", mm.promptSymbol(4, true, .off, "_ld"));
    try std.testing.expectEqualStrings("glm_mm4_128s2", mm.promptSymbol(4, false, .off, ""));
    try std.testing.expectEqualStrings("glm_mm6_128s2_ld", mm.promptSymbol(6, true, .off, "_ld"));
    try std.testing.expectEqualStrings("glm_mm8_128s2", mm.promptSymbol(8, true, .off, ""));
}

test "TF_GLM_MM_WIDE: 4-bit prompts take glm_mm4_128w or _128wb over the f symbols, with _128wb's decoded pairs" {
    for ([_]bool{ false, true }) |fast4| {
        try std.testing.expectEqualStrings("glm_mm4_128w", mm.promptSymbol(4, fast4, .warp, ""));
        try std.testing.expectEqualStrings("glm_mm4_128w_ld", mm.promptSymbol(4, fast4, .warp, "_ld"));
        try std.testing.expectEqualStrings("glm_mm4_128wb", mm.promptSymbol(4, fast4, .block, ""));
        try std.testing.expectEqualStrings("glm_mm4_128wb_ld", mm.promptSymbol(4, fast4, .block, "_ld"));
        try std.testing.expectEqualStrings("glm_mm6_128s2", mm.promptSymbol(6, fast4, .block, ""));
        try std.testing.expectEqualStrings("glm_mm8_128s2_ld", mm.promptSymbol(8, fast4, .warp, "_ld"));
    }
    try std.testing.expectEqual(mm.sharedBytesStages(4, 128, 2), mm.promptShared(4, .warp));
    try std.testing.expectEqual(mm.sharedBytesStages(4, 128, 2) + 8192, mm.promptShared(4, .block));
    try std.testing.expectEqual(mm.sharedBytesStages(6, 128, 2), mm.promptShared(6, .block));
    var k = kernels;
    k.prompt_s2 = .{ .{ .id = 2004 }, .{ .id = 2006 }, .{ .id = 2008 } };
    k.strided = .{ .prompt = .{ .id = 4096 }, .packed_prompt = .{ .{ .id = 4097 }, .{ .id = 4098 }, .{ .id = 4099 } } };
    const w: mm.Tiled = .{ .w = 8192, .s = 12288, .n = 4096, .k = 2048, .bits = 4 };
    for ([_]mm.Wide{ .warp, .block }) |wide| { // the launch: glm_mm4_128s2's grid and threads, its own shared memory
        k.wide = wide;
        cuda.count = 0;
        try mm.matmul(&k, .{}, 4096, 2048, w, 16384, 32768, 2048, false, true);
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(@as(u32, 2004), cuda.symbols[0]);
        try std.testing.expectEqual(@as(u32, 64), cuda.configs[0].grid.x);
        try std.testing.expectEqual(@as(u32, 16), cuda.configs[0].grid.y);
        try std.testing.expectEqual(@as(u32, 256), cuda.configs[0].block.x);
        try std.testing.expectEqual(mm.promptShared(4, wide), cuda.configs[0].shared);
        cuda.count = 0;
        try std.testing.expect(try mm.matmulStrided(&k, .{}, 4096, 2048, w, 16384, 9 * 4096, 2048, false, true));
        try std.testing.expectEqual(@as(usize, 1), cuda.count);
        try std.testing.expectEqual(@as(u32, 4097), cuda.symbols[0]);
        try std.testing.expectEqual(mm.promptShared(4, wide), cuda.configs[0].shared);
    }
}
