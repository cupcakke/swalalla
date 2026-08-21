const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../../core/tensor.zig").Tensor;

pub const rsf_coupling_width: usize = 2;
pub const gpu_enabled: bool = false;

pub const RSFAccelerator = struct {
    allocator: Allocator,
    dim: usize,
    num_layers: usize,

    pub fn initMultiLayer(dim: usize, num_layers: usize, allocator: Allocator) !RSFAccelerator {
        if (dim == 0 or num_layers == 0) return error.InvalidConfiguration;
        return RSFAccelerator{
            .allocator = allocator,
            .dim = dim,
            .num_layers = num_layers,
        };
    }

    pub fn deinit(self: *RSFAccelerator) void {
        self.* = undefined;
    }

    pub fn setClipRange(self: *RSFAccelerator, min: f16, max: f16) !void {
        _ = self;
        _ = min;
        _ = max;
        return error.GPUUnavailable;
    }

    pub fn setLayerWeightsS(self: *RSFAccelerator, layer: usize, data: []const f16, dim: usize, width: usize) !void {
        _ = self;
        _ = layer;
        _ = data;
        _ = dim;
        _ = width;
        return error.GPUUnavailable;
    }

    pub fn setLayerWeightsT(self: *RSFAccelerator, layer: usize, data: []const f16, dim: usize, width: usize) !void {
        _ = self;
        _ = layer;
        _ = data;
        _ = dim;
        _ = width;
        return error.GPUUnavailable;
    }

    pub fn forwardFromTensor(self: *RSFAccelerator, x: *Tensor, allocator: Allocator) !Tensor {
        _ = self;
        _ = x;
        _ = allocator;
        return error.GPUUnavailable;
    }
};
