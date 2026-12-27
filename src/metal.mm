
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>

namespace ufal {
namespace udpipe {
namespace parsito {

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device) {
  NSString* source = @R"shader(
#include <metal_stdlib>
using namespace metal;

kernel void project(device const float* inputs [[buffer(0)]],
                    device const float* weights [[buffer(1)]],
                    device float* scores [[buffer(2)]],
                    constant uint2& shape [[buffer(3)]],
                    uint index [[thread_position_in_grid]]) {
  uint hidden = shape.x, classes = shape.y;
  uint row = index / classes, column = index % classes;
  float value = 0;
  for (uint k = 0; k < hidden; ++k)
    value = fma(inputs[row * hidden + k], weights[k * classes + column], value);
  scores[index] = value + weights[hidden * classes + column];
}
)shader";
  id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:nil];
  if (!library) return nil;
  id<MTLFunction> function = [library newFunctionWithName:@"project"];
  return function ? [device newComputePipelineStateWithFunction:function error:nil] : nil;
}

bool metal_projection(const float* inputs, const float* weights, float* scores,
                      unsigned rows, unsigned hidden, unsigned classes) {
  @autoreleasepool {
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    static id<MTLCommandQueue> queue = [device newCommandQueue];
    static id<MTLComputePipelineState> pipeline = make_pipeline(device);
    if (!queue || !pipeline) return false;

    const size_t count = size_t(rows) * classes;
    const unsigned shape[] = {hidden, classes};
    id<MTLBuffer> x = [device newBufferWithBytes:inputs length:size_t(rows) * hidden * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> w = [device newBufferWithBytes:weights length:size_t(hidden + 1) * classes * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> y = [device newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
    if (!x || !w || !y) return false;

    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (!encoder) return false;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:x offset:0 atIndex:0];
    [encoder setBuffer:w offset:0 atIndex:1];
    [encoder setBuffer:y offset:0 atIndex:2];
    [encoder setBytes:shape length:sizeof(shape) atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) return false;
    std::memcpy(scores, y.contents, count * sizeof(float));
    return true;
  }
}

} // namespace parsito
} // namespace udpipe
} // namespace ufal
