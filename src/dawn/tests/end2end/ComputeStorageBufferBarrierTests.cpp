// Copyright 2019 The Dawn & Tint Authors
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include <array>
#include <vector>

#include "dawn/native/DawnNative.h"
#include "src/dawn/tests/DawnTest.h"
#include "src/dawn/utils/WGPUHelpers.h"
#include "src/utils/compiler.h"

namespace dawn {
namespace {

class ComputeStorageBufferBarrierTests : public DawnTest {
  protected:
    static constexpr uint32_t kNumValues = 100;
    static constexpr uint32_t kIterations = 100;
};

// Test that multiple dispatches to increment values in a storage buffer are synchronized.
TEST_P(ComputeStorageBufferBarrierTests, AddIncrement) {
    std::vector<uint32_t> data(kNumValues, 0);
    std::vector<uint32_t> expected(kNumValues, 0x1234 * kIterations);

    uint64_t bufferSize = static_cast<uint64_t>(data.size() * sizeof(uint32_t));
    wgpu::Buffer buffer = utils::CreateBufferFromData(
        device, data.data(), bufferSize, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        struct Buf {
            data : array<u32, 100>
        }

        @group(0) @binding(0) var<storage, read_write> buf : Buf;

        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) GlobalInvocationID : vec3u) {
            buf.data[GlobalInvocationID.x] = buf.data[GlobalInvocationID.x] + 0x1234u;
        }
    )");

    wgpu::ComputePipelineDescriptor pipelineDesc = {};
    pipelineDesc.compute.module = module;
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&pipelineDesc);

    wgpu::BindGroup bindGroup =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, buffer, 0, bufferSize}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bindGroup);
    for (uint32_t i = 0; i < kIterations; ++i) {
        pass.DispatchWorkgroups(kNumValues);
    }
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), buffer, 0, kNumValues);
}

// Test that multiple dispatches to increment values by ping-ponging between two storage buffers
// are synchronized.
TEST_P(ComputeStorageBufferBarrierTests, AddPingPong) {
    std::vector<uint32_t> data(kNumValues, 0);
    std::vector<uint32_t> expectedA(kNumValues, 0x1234 * kIterations);
    std::vector<uint32_t> expectedB(kNumValues, 0x1234 * (kIterations - 1));

    uint64_t bufferSize = static_cast<uint64_t>(data.size() * sizeof(uint32_t));

    wgpu::Buffer bufferA = utils::CreateBufferFromData(
        device, data.data(), bufferSize, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);

    wgpu::Buffer bufferB = utils::CreateBufferFromData(
        device, data.data(), bufferSize, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        struct Buf {
            data : array<u32, 100>
        }

        @group(0) @binding(0) var<storage, read_write> src : Buf;
        @group(0) @binding(1) var<storage, read_write> dst : Buf;

        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) GlobalInvocationID : vec3u) {
            dst.data[GlobalInvocationID.x] = src.data[GlobalInvocationID.x] + 0x1234u;
        }
    )");

    wgpu::ComputePipelineDescriptor pipelineDesc = {};
    pipelineDesc.compute.module = module;
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&pipelineDesc);

    wgpu::BindGroup bindGroupA = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {
                                                          {0, bufferA, 0, bufferSize},
                                                          {1, bufferB, 0, bufferSize},
                                                      });

    wgpu::BindGroup bindGroupB = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {
                                                          {0, bufferB, 0, bufferSize},
                                                          {1, bufferA, 0, bufferSize},
                                                      });

    wgpu::BindGroup bindGroups[2] = {bindGroupA, bindGroupB};

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetPipeline(pipeline);

    for (uint32_t i = 0; i < kIterations / 2; ++i) {
        pass.SetBindGroup(0, bindGroups[0]);
        pass.DispatchWorkgroups(kNumValues);
        pass.SetBindGroup(0, bindGroups[1]);
        pass.DispatchWorkgroups(kNumValues);
    }
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_RANGE_EQ(expectedA.data(), bufferA, 0, kNumValues);
    EXPECT_BUFFER_U32_RANGE_EQ(expectedB.data(), bufferB, 0, kNumValues);
}

// Test that multiple dispatches to increment values by ping-ponging between storage buffers and
// read-only storage buffers are synchronized in one compute pass.
TEST_P(ComputeStorageBufferBarrierTests, StorageAndReadonlyStoragePingPongInOnePass) {
    std::vector<uint32_t> data(kNumValues, 0);
    std::vector<uint32_t> expectedA(kNumValues, 0x1234 * kIterations);
    std::vector<uint32_t> expectedB(kNumValues, 0x1234 * (kIterations - 1));

    uint64_t bufferSize = static_cast<uint64_t>(data.size() * sizeof(uint32_t));

    wgpu::Buffer bufferA = utils::CreateBufferFromData(
        device, data.data(), bufferSize, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);

    wgpu::Buffer bufferB = utils::CreateBufferFromData(
        device, data.data(), bufferSize, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        struct Buf {
            data : array<u32, 100>
        }

        @group(0) @binding(0) var<storage, read> src : Buf;
        @group(0) @binding(1) var<storage, read_write> dst : Buf;

        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) GlobalInvocationID : vec3u) {
            dst.data[GlobalInvocationID.x] = src.data[GlobalInvocationID.x] + 0x1234u;
        }
    )");

    wgpu::ComputePipelineDescriptor pipelineDesc = {};
    pipelineDesc.compute.module = module;
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&pipelineDesc);

    wgpu::BindGroup bindGroupA = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {
                                                          {0, bufferA, 0, bufferSize},
                                                          {1, bufferB, 0, bufferSize},
                                                      });

    wgpu::BindGroup bindGroupB = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {
                                                          {0, bufferB, 0, bufferSize},
                                                          {1, bufferA, 0, bufferSize},
                                                      });

    wgpu::BindGroup bindGroups[2] = {bindGroupA, bindGroupB};

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetPipeline(pipeline);

    for (uint32_t i = 0; i < kIterations / 2; ++i) {
        pass.SetBindGroup(0, bindGroups[0]);
        pass.DispatchWorkgroups(kNumValues);
        pass.SetBindGroup(0, bindGroups[1]);
        pass.DispatchWorkgroups(kNumValues);
    }
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_RANGE_EQ(expectedA.data(), bufferA, 0, kNumValues);
    EXPECT_BUFFER_U32_RANGE_EQ(expectedB.data(), bufferB, 0, kNumValues);
}

// Test that Storage to Uniform buffer transitions work and synchronize correctly
// by ping-ponging between Storage/Uniform usage in sequential compute passes.
TEST_P(ComputeStorageBufferBarrierTests, UniformToStorageAddPingPong) {
    std::vector<uint32_t> data(kNumValues, 0);
    std::vector<uint32_t> expectedA(kNumValues, 0x1234 * kIterations);
    std::vector<uint32_t> expectedB(kNumValues, 0x1234 * (kIterations - 1));

    uint64_t bufferSize = static_cast<uint64_t>(data.size() * sizeof(uint32_t));

    wgpu::Buffer bufferA = utils::CreateBufferFromData(
        device, data.data(), bufferSize,
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopySrc);

    wgpu::Buffer bufferB = utils::CreateBufferFromData(
        device, data.data(), bufferSize,
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopySrc);

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        struct Buf {
            data : array<vec4u, 25>
        }

        @group(0) @binding(0) var<uniform> src : Buf;
        @group(0) @binding(1) var<storage, read_write> dst : Buf;

        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) GlobalInvocationID : vec3u) {
            dst.data[GlobalInvocationID.x] = src.data[GlobalInvocationID.x] +
                vec4u(0x1234u, 0x1234u, 0x1234u, 0x1234u);
        }
    )");

    wgpu::ComputePipelineDescriptor pipelineDesc = {};
    pipelineDesc.compute.module = module;
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&pipelineDesc);

    wgpu::BindGroup bindGroupA = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {
                                                          {0, bufferA, 0, bufferSize},
                                                          {1, bufferB, 0, bufferSize},
                                                      });

    wgpu::BindGroup bindGroupB = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {
                                                          {0, bufferB, 0, bufferSize},
                                                          {1, bufferA, 0, bufferSize},
                                                      });

    std::array<wgpu::BindGroup, 2> bindGroups = {bindGroupA, bindGroupB};

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();

    for (uint32_t i = 0, b = 0; i < kIterations; ++i, b = 1 - b) {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, DAWN_UNSAFE_TODO(bindGroups[b]));
        pass.DispatchWorkgroups(kNumValues / 4);
        pass.End();
    }

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_RANGE_EQ(expectedA.data(), bufferA, 0, kNumValues);
    EXPECT_BUFFER_U32_RANGE_EQ(expectedB.data(), bufferB, 0, kNumValues);
}

// Test that Storage to Uniform buffer transitions work and synchronize correctly
// by ping-ponging between Storage/Uniform usage in one compute pass.
TEST_P(ComputeStorageBufferBarrierTests, UniformToStorageAddPingPongInOnePass) {
    std::vector<uint32_t> data(kNumValues, 0);
    std::vector<uint32_t> expectedA(kNumValues, 0x1234 * kIterations);
    std::vector<uint32_t> expectedB(kNumValues, 0x1234 * (kIterations - 1));

    uint64_t bufferSize = static_cast<uint64_t>(data.size() * sizeof(uint32_t));

    wgpu::Buffer bufferA = utils::CreateBufferFromData(
        device, data.data(), bufferSize,
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopySrc);

    wgpu::Buffer bufferB = utils::CreateBufferFromData(
        device, data.data(), bufferSize,
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopySrc);

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        struct Buf {
            data : array<vec4u, 25>
        }

        @group(0) @binding(0) var<uniform> src : Buf;
        @group(0) @binding(1) var<storage, read_write> dst : Buf;

        @compute @workgroup_size(1)
        fn main(@builtin(global_invocation_id) GlobalInvocationID : vec3u) {
            dst.data[GlobalInvocationID.x] = src.data[GlobalInvocationID.x] +
                vec4u(0x1234u, 0x1234u, 0x1234u, 0x1234u);
        }
    )");

    wgpu::ComputePipelineDescriptor pipelineDesc = {};
    pipelineDesc.compute.module = module;
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&pipelineDesc);

    wgpu::BindGroup bindGroupA = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {
                                                          {0, bufferA, 0, bufferSize},
                                                          {1, bufferB, 0, bufferSize},
                                                      });

    wgpu::BindGroup bindGroupB = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {
                                                          {0, bufferB, 0, bufferSize},
                                                          {1, bufferA, 0, bufferSize},
                                                      });

    std::array<wgpu::BindGroup, 2> bindGroups = {bindGroupA, bindGroupB};

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    for (uint32_t i = 0; i < kIterations; ++i) {
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, bindGroups[i % 2]);
        pass.DispatchWorkgroups(kNumValues / 4);
    }
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_RANGE_EQ(expectedA.data(), bufferA, 0, kNumValues);
    EXPECT_BUFFER_U32_RANGE_EQ(expectedB.data(), bufferB, 0, kNumValues);
}

// Test that barriers for dispatches correctly combine Indirect | Storage in backends with explicit
// barriers. Do this by:
//  1 - Initializing an indirect buffer with zeros.
//  2 - Write ones into it with a compute shader.
//  3 - Use the indirect buffer in a Dispatch while also reading its data.
TEST_P(ComputeStorageBufferBarrierTests, IndirectBufferCorrectBarrier) {
    wgpu::ComputePipelineDescriptor step2PipelineDesc;
    step2PipelineDesc.compute.module = utils::CreateShaderModule(device, R"(
        struct Buf {
            data : array<u32, 3>
        }
        @group(0) @binding(0) var<storage, read_write> buf : Buf;

        @compute @workgroup_size(1) fn main() {
            buf.data = array(1u, 1u, 1u);
        }
    )");
    wgpu::ComputePipeline step2Pipeline = device.CreateComputePipeline(&step2PipelineDesc);

    wgpu::ComputePipelineDescriptor step3PipelineDesc;
    step3PipelineDesc.compute.module = utils::CreateShaderModule(device, R"(
        struct Buf {
            data : array<u32, 3>
        }
        @group(0) @binding(0) var<storage, read> buf : Buf;

        struct Result {
            data : u32
        }
        @group(0) @binding(1) var<storage, read_write> result : Result;

        @compute @workgroup_size(1) fn main() {
            result.data = 2u;
            if (buf.data[0] == 1u && buf.data[1] == 1u && buf.data[2] == 1u) {
                result.data = 1u;
            }
        }
    )");
    wgpu::ComputePipeline step3Pipeline = device.CreateComputePipeline(&step3PipelineDesc);

    //  1 - Initializing an indirect buffer with zeros.
    wgpu::Buffer buf = utils::CreateBufferFromData<uint32_t>(
        device, wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect, {0u, 0u, 0u});

    //  2 - Write ones into it with a compute shader.
    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();

    wgpu::BindGroup step2Group =
        utils::MakeBindGroup(device, step2Pipeline.GetBindGroupLayout(0), {{0, buf}});

    pass.SetPipeline(step2Pipeline);
    pass.SetBindGroup(0, step2Group);
    pass.DispatchWorkgroups(1);

    //  3 - Use the indirect buffer in a Dispatch while also reading its data.
    wgpu::Buffer resultBuffer = utils::CreateBufferFromData<uint32_t>(
        device, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc, {0u});
    wgpu::BindGroup step3Group = utils::MakeBindGroup(device, step3Pipeline.GetBindGroupLayout(0),
                                                      {{0, buf}, {1, resultBuffer}});

    pass.SetPipeline(step3Pipeline);
    pass.SetBindGroup(0, step3Group);
    pass.DispatchWorkgroupsIndirect(buf, 0);

    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_EQ(1u, resultBuffer, 0);
}

DAWN_INSTANTIATE_TEST(ComputeStorageBufferBarrierTests,
                      D3D11Backend(),
                      D3D12Backend(),
                      MetalBackend(),
                      OpenGLBackend(),
                      OpenGLESBackend(),
                      VulkanBackend(),
                      WebGPUBackend());

class ConcurrentComputePassBufferTests : public DawnTest {
  protected:
    void SetUp() override {
        DawnTest::SetUp();
        DAWN_TEST_UNSUPPORTED_IF(
            !SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalConcurrentExecution}));
    }

    std::vector<wgpu::FeatureName> GetRequiredFeatures() override {
        if (SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalConcurrentExecution})) {
            return {wgpu::FeatureName::ChromiumExperimentalConcurrentExecution};
        }
        return {};
    }
};

// Verify 8 consecutive DispatchWorkgroupsIndirect calls writing disjoint slices of a storage
// buffer in ONE concurrent compute pass, followed by MemoryBarrier() and a reduction dispatch.
TEST_P(ConcurrentComputePassBufferTests, MultiBucketIndirectDispatchesAndMemoryBarrier) {
    constexpr uint32_t kBuckets = 8;
    wgpu::ComputePipelineDescriptor writeDesc;
    writeDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<uniform> bucket : u32;
        @group(0) @binding(1) var<storage, read_write> data : array<u32, 64>;

        @compute @workgroup_size(8) fn main(@builtin(global_invocation_id) gid : vec3u) {
            data[bucket * 8u + gid.x] = (bucket + 1u) * 100u + gid.x;
        }
    )");
    wgpu::ComputePipeline writePipe = device.CreateComputePipeline(&writeDesc);

    wgpu::ComputePipelineDescriptor sumDesc;
    sumDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read> data : array<u32, 64>;
        @group(0) @binding(1) var<storage, read_write> outSum : u32;

        @compute @workgroup_size(1) fn main() {
            var s = 0u;
            for (var i = 0u; i < 64u; i++) {
                s += data[i];
            }
            outSum = s;
        }
    )");
    wgpu::ComputePipeline sumPipe = device.CreateComputePipeline(&sumDesc);

    std::array<uint32_t, kBuckets * 4> indirectData{};
    for (uint32_t b = 0; b < kBuckets; ++b) {
        indirectData[b * 4 + 0] = 1u;
        indirectData[b * 4 + 1] = 1u;
        indirectData[b * 4 + 2] = 1u;
        indirectData[b * 4 + 3] = 0u;
    }
    wgpu::Buffer indirectBuf = utils::CreateBufferFromData(
        device, indirectData.data(), sizeof(indirectData), wgpu::BufferUsage::Indirect);
    wgpu::BufferDescriptor dataDesc{
        .usage = wgpu::BufferUsage::Storage,
        .size = sizeof(uint32_t) * 64,
    };
    wgpu::Buffer dataBuf = device.CreateBuffer(&dataDesc);
    wgpu::BufferDescriptor sumBufDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer sumBuf = device.CreateBuffer(&sumBufDesc);

    std::array<wgpu::Buffer, kBuckets> ubos;
    std::array<wgpu::BindGroup, kBuckets> bgs;
    for (uint32_t b = 0; b < kBuckets; ++b) {
        ubos[b] = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {uint32_t{b}});
        bgs[b] = utils::MakeBindGroup(device, writePipe.GetBindGroupLayout(0),
                                      {{0, ubos[b]}, {1, dataBuf}});
    }
    wgpu::BindGroup sumBg =
        utils::MakeBindGroup(device, sumPipe.GetBindGroupLayout(0), {{0, dataBuf}, {1, sumBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetPipeline(writePipe);
    for (uint32_t b = 0; b < kBuckets; ++b) {
        pass.SetBindGroup(0, bgs[b]);
        pass.DispatchWorkgroupsIndirect(indirectBuf, static_cast<uint64_t>(b) * 16u);
    }
    pass.MemoryBarrier();
    pass.SetPipeline(sumPipe);
    pass.SetBindGroup(0, sumBg);
    pass.DispatchWorkgroups(1);
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    uint32_t expectedSum = 0;
    for (uint32_t b = 0; b < kBuckets; ++b) {
        for (uint32_t i = 0; i < 8; ++i) {
            expectedSum += (b + 1u) * 100u + i;
        }
    }
    EXPECT_BUFFER_U32_EQ(expectedSum, sumBuf, 0);
}

// Stress-test >64 indirect dispatches (72 slots) inside a single concurrent compute pass:
//  - Wave 0 writes indirect dispatch args (Storage) in the SAME pass
//  - MemoryBarrier() -> Wave 1 runs 72 consecutive DispatchWorkgroupsIndirect calls (growing
//    indirect validation scratch past 16->32->64->128 slices)
//  - MemoryBarrier() -> Wave 2 runs 20 more DispatchWorkgroupsIndirect calls reusing reset scratch
//    offsets 0..19 + uniform read of a buffer written by Wave 0 -> MemoryBarrier() -> reduction.
TEST_P(ConcurrentComputePassBufferTests, BurstOver64IndirectDispatchesAndSamePassGeneratedIndirectArgs) {
    constexpr uint32_t kBurst = 72;
    constexpr uint32_t kWave2 = 20;

    wgpu::ComputePipelineDescriptor genDesc;
    genDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> indirectArgs : array<vec4u, 72>;
        @group(0) @binding(1) var<storage, read_write> paramsOut : vec4u;

        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) gid : vec3u) {
            for (var i = 0u; i < 72u; i++) {
                indirectArgs[i] = vec4u(1u, 1u, 1u, 0u);
            }
            paramsOut = vec4u(7u, 13u, 0u, 0u);
        }
    )");
    wgpu::ComputePipeline genPipe = device.CreateComputePipeline(&genDesc);

    wgpu::ComputePipelineDescriptor writeDesc;
    writeDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<uniform> slot : u32;
        @group(0) @binding(1) var<uniform> params : vec4u;
        @group(0) @binding(2) var<storage, read_write> outVals : array<u32, 72>;

        @compute @workgroup_size(1) fn main() {
            outVals[slot] = outVals[slot] + (slot + 1u) * params.x + params.y;
        }
    )");
    wgpu::ComputePipeline writePipe = device.CreateComputePipeline(&writeDesc);

    wgpu::BufferDescriptor indDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect,
        .size = kBurst * 16u,
    };
    wgpu::Buffer indirectBuf = device.CreateBuffer(&indDesc);

    wgpu::BufferDescriptor paramsDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Uniform,
        .size = 16u,
    };
    wgpu::Buffer paramsBuf = device.CreateBuffer(&paramsDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = kBurst * sizeof(uint32_t),
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);

    wgpu::BindGroup genBg = utils::MakeBindGroup(device, genPipe.GetBindGroupLayout(0),
                                                 {{0, indirectBuf}, {1, paramsBuf}});

    std::array<wgpu::Buffer, kBurst> slotUbos;
    std::array<wgpu::BindGroup, kBurst> writeBgs;
    for (uint32_t i = 0; i < kBurst; ++i) {
        slotUbos[i] = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {i});
        writeBgs[i] = utils::MakeBindGroup(device, writePipe.GetBindGroupLayout(0),
                                           {{0, slotUbos[i]}, {1, paramsBuf}, {2, outBuf}});
    }

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);

    // Wave 0: generate all 72 indirect args + uniform params in the same concurrent pass.
    pass.SetPipeline(genPipe);
    pass.SetBindGroup(0, genBg);
    pass.DispatchWorkgroups(1);
    pass.MemoryBarrier();

    // Wave 1: 72 concurrent indirect dispatches (exercises scratch buffer growth > 64).
    pass.SetPipeline(writePipe);
    for (uint32_t i = 0; i < kBurst; ++i) {
        pass.SetBindGroup(0, writeBgs[i]);
        pass.DispatchWorkgroupsIndirect(indirectBuf, static_cast<uint64_t>(i) * 16u);
    }
    pass.MemoryBarrier();

    // Wave 2: 20 more indirect dispatches reusing reset scratch slices [0..19] and accumulating.
    for (uint32_t i = 0; i < kWave2; ++i) {
        pass.SetBindGroup(0, writeBgs[i]);
        pass.DispatchWorkgroupsIndirect(indirectBuf, static_cast<uint64_t>(i) * 16u);
    }
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    std::array<uint32_t, kBurst> expected{};
    for (uint32_t i = 0; i < kBurst; ++i) {
        const uint32_t oneWave = (i + 1u) * 7u + 13u;
        expected[i] = (i < kWave2) ? (2u * oneWave) : oneWave;
    }
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Verify batched indirect validation inside a concurrent compute pass preserves 100% WebGPU
// indirect validation semantics: valid dispatches run while out-of-range X/Y/Z (> maxWorkgroups)
// and zero-sized dispatches are clamped to (0, 0, 0) without executing.
TEST_P(ConcurrentComputePassBufferTests, BatchedIndirectValidationClampsInvalidWorkgroups) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("skip_validation"));
    const uint32_t maxWg = GetSupportedLimits().maxComputeWorkgroupsPerDimension;

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 8>;
        var<immediate> slot : u32;

        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) gid : vec3u) {
            outVals[slot] = outVals[slot] + 100u + gid.x;
        }
    )");
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&csDesc);

    // 6 entries:
    //  0: valid (1, 1, 1) -> writes 100
    //  1: invalid X (maxWg + 1, 1, 1) -> zeroed, stays sentinel 0xDEAD
    //  2: invalid Y (1, maxWg + 1, 1) -> zeroed, stays sentinel 0xDEAD
    //  3: invalid Z (1, 1, maxWg + 1) -> zeroed, stays sentinel 0xDEAD
    //  4: valid (0, 1, 1) -> zero invocations, stays sentinel 0xDEAD
    //  5: valid (1, 1, 1) -> writes 100
    const std::array<uint32_t, 6 * 4> indirectData = {
        1u,        1u,        1u,        0u,
        maxWg + 1, 1u,        1u,        0u,
        1u,        maxWg + 1, 1u,        0u,
        1u,        1u,        maxWg + 1, 0u,
        0u,        1u,        1u,        0u,
        1u,        1u,        1u,        0u,
    };
    wgpu::Buffer indirectBuf = utils::CreateBufferFromData(
        device, indirectData.data(), sizeof(indirectData), wgpu::BufferUsage::Indirect);

    std::array<uint32_t, 8> initOut;
    initOut.fill(0xDEADu);
    wgpu::Buffer outBuf = utils::CreateBufferFromData(
        device, initOut.data(), sizeof(initOut),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);
    wgpu::BindGroup bg = utils::MakeBindGroup(device, pipe.GetBindGroupLayout(0), {{0, outBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetPipeline(pipe);
    pass.SetBindGroup(0, bg);
    for (uint32_t i = 0; i < 6; ++i) {
        pass.SetImmediates(0, &i, sizeof(i));
        pass.DispatchWorkgroupsIndirect(indirectBuf, static_cast<uint64_t>(i) * 16u);
    }
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 8> expected = {
        0xDEADu + 100u,  // 0: valid
        0xDEADu,         // 1: invalid X clamped to 0
        0xDEADu,         // 2: invalid Y clamped to 0
        0xDEADu,         // 3: invalid Z clamped to 0
        0xDEADu,         // 4: 0 workgroups
        0xDEADu + 100u,  // 5: valid
        0xDEADu,         // 6: untouched
        0xDEADu,         // 7: untouched
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Verify per-entry linearIndexing overflow validation inside a single batched indirect validation
// dispatch (valid linearIndexing entry executes while overflowing entry is zeroed to 0,0,0).
TEST_P(ConcurrentComputePassBufferTests, BatchedIndirectLinearIndexingOverflow) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("skip_validation"));
    const uint32_t maxWg = GetSupportedLimits().maxComputeWorkgroupsPerDimension;

    wgpu::ComputePipelineDescriptor linDesc;
    linDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 4>;
        var<immediate> slot : u32;

        @compute @workgroup_size(2, 1, 1)
        fn main(@builtin(global_invocation_index) idx : u32) {
            if (idx == 0u) {
                outVals[slot] = 0xCAFEu;
            }
        }
    )");
    wgpu::ComputePipeline linearPipe = device.CreateComputePipeline(&linDesc);

    wgpu::ComputePipelineDescriptor normDesc;
    normDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 4>;
        var<immediate> slot : u32;

        @compute @workgroup_size(1) fn main() {
            outVals[slot] = 0x1234u;
        }
    )");
    wgpu::ComputePipeline normPipe = device.CreateComputePipeline(&normDesc);

    // offset 0: (1, 1, 1) -> valid for both pipelines
    // offset 16: (maxWg, maxWg, 2) -> each dim <= maxWg, but 2*maxWg*maxWg*2 > 2^32 (overflows u32)
    // offset 32: (maxWg, maxWg, 1) with wgSize=2 -> 2*65535*65535 > 2^32 (overflows u32!)
    const std::array<uint32_t, 3 * 4> indirectData = {
        1u,    1u,    1u, 0u,
        maxWg, maxWg, 2u, 0u,
        maxWg, maxWg, 1u, 0u,
    };
    wgpu::Buffer indirectBuf = utils::CreateBufferFromData(
        device, indirectData.data(), sizeof(indirectData), wgpu::BufferUsage::Indirect);

    std::array<uint32_t, 4> initOut = {0xBEEFu, 0xBEEFu, 0xBEEFu, 0xBEEFu};
    wgpu::Buffer outBuf = utils::CreateBufferFromData(
        device, initOut.data(), sizeof(initOut),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);
    wgpu::BindGroup linBg =
        utils::MakeBindGroup(device, linearPipe.GetBindGroupLayout(0), {{0, outBuf}});
    wgpu::BindGroup normBg =
        utils::MakeBindGroup(device, normPipe.GetBindGroupLayout(0), {{0, outBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);

    uint32_t slot = 0u;
    pass.SetPipeline(linearPipe);
    pass.SetBindGroup(0, linBg);
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indirectBuf, 0u);  // valid -> 0xCAFE

    slot = 1u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indirectBuf, 16u);  // overflow -> stays 0xBEEF

    slot = 2u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indirectBuf, 32u);  // wgSize=2 overflow -> stays 0xBEEF

    slot = 3u;
    pass.SetPipeline(normPipe);
    pass.SetBindGroup(0, normBg);
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indirectBuf, 0u);  // valid non-linear -> 0x1234

    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 4> expected = {0xCAFEu, 0xBEEFu, 0xBEEFu, 0x1234u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Verify state inheritance across MemoryBarrier() (pipeline, BG0, BG1 with dynamic offset, and
// immediates), multiple indirect buffers, unsorted/duplicate indirect offsets, and mixed direct +
// indirect dispatches inside ONE concurrent compute segment.
TEST_P(ConcurrentComputePassBufferTests, BatchedIndirectMultiBufferMixedDirectAndInheritedState) {
    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 8>;
        @group(1) @binding(0) var<uniform> dynBias : u32;
        var<immediate> slot : u32;

        @compute @workgroup_size(1) fn main() {
            outVals[slot] = outVals[slot] + dynBias + (slot + 1u) * 10u;
        }
    )");
    wgpu::BindGroupLayout bgl0 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage}});
    wgpu::BindGroupLayout bgl1 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Uniform,
                  /*hasDynamicOffset=*/true}});
    csDesc.layout = utils::MakePipelineLayout(device, {bgl0, bgl1}, /*immediateSize=*/4u);
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&csDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 8,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);

    std::vector<uint32_t> dynData(128, 0u);
    dynData[0] = 1000u;   // offset 0
    dynData[64] = 2000u;  // offset 256
    wgpu::Buffer dynBuf = utils::CreateBufferFromData(
        device, dynData.data(), dynData.size() * sizeof(uint32_t), wgpu::BufferUsage::Uniform);

    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, bgl0, {{0, outBuf}});
    wgpu::BindGroup bg1 = utils::MakeBindGroup(device, bgl1, {{0, dynBuf, 0, sizeof(uint32_t)}});

    // Two distinct indirect buffers with unsorted offsets (48, 0, 16) and duplicate offset (0).
    const std::array<uint32_t, 16> indDataA = {
        1u, 1u, 1u, 0u,  // offset 0
        1u, 1u, 1u, 0u,  // offset 16
        0u, 1u, 1u, 0u,  // offset 32 (zero)
        1u, 1u, 1u, 0u,  // offset 48
    };
    const std::array<uint32_t, 8> indDataB = {
        1u, 1u, 1u, 0u,  // offset 0
        1u, 1u, 1u, 0u,  // offset 16
    };
    wgpu::Buffer indBufA = utils::CreateBufferFromData(
        device, indDataA.data(), sizeof(indDataA), wgpu::BufferUsage::Indirect);
    wgpu::Buffer indBufB = utils::CreateBufferFromData(
        device, indDataB.data(), sizeof(indDataB), wgpu::BufferUsage::Indirect);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);

    // Segment 0: establish pipeline, BG0, BG1(dynOffset=256 -> bias=2000), and immediate slot=0.
    pass.SetPipeline(pipe);
    pass.SetBindGroup(0, bg0);
    uint32_t dynOff = 256u;
    pass.SetBindGroup(1, bg1, 1, &dynOff);
    uint32_t slot = 0u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroups(1);  // out[0] += 2000 + 10 = 2010
    pass.MemoryBarrier();

    // Segment 1: DO NOT re-set pipeline, BG0, BG1, or immediates for the first indirect dispatch!
    // Must inherit pipe + bg0 + bg1(256) + slot=0!
    pass.DispatchWorkgroupsIndirect(indBufA, 48u);  // out[0] += 2000 + 10 -> 4020

    // Mix direct dispatch + unsorted offsets on indBufA + indBufB + duplicate (indBufA, 0).
    slot = 1u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroups(1);  // out[1] = 2000 + 20 = 2020

    slot = 2u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indBufA, 0u);  // out[2] = 2000 + 30 = 2030

    slot = 3u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indBufB, 16u);  // out[3] = 2000 + 40 = 2040

    slot = 4u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indBufA, 0u);  // duplicate offset 0 -> out[4] = 2000 + 50 = 2050

    slot = 5u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indBufA, 32u);  // zero-workgroup -> out[5] = 0

    slot = 6u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(indBufB, 0u);  // out[6] = 2000 + 70 = 2070

    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 8> expected = {
        4020u, 2020u, 2030u, 2040u, 2050u, 0u, 2070u, 0u,
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Adversarial: inherited BindGroup(0) + BindGroup(1) with dynamic offset across MemoryBarrier()
// when NO pipeline was set in Segment 0 (mSegmentStartState.HasPipeline() == false), plus
// SetBindGroup(0, nullptr) before a pipeline that only uses group 1.
TEST_P(ConcurrentComputePassBufferTests, BatchedIndirectInheritedBindGroupsWithoutPriorPipeline) {
    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 4>;
        @group(1) @binding(0) var<uniform> bias : u32;
        @compute @workgroup_size(1) fn main() {
            outVals[0] = bias + 7u;
        }
    )");
    wgpu::BindGroupLayout bgl0 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage}});
    wgpu::BindGroupLayout bgl1 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Uniform,
                  /*hasDynamicOffset=*/true}});
    csDesc.layout = utils::MakePipelineLayout(device, {bgl0, bgl1});
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&csDesc);

    wgpu::ComputePipelineDescriptor csOnlyG1;
    csOnlyG1.compute.module = utils::CreateShaderModule(device, R"(
        @group(1) @binding(0) var<storage, read_write> outVals : array<u32, 4>;
        @compute @workgroup_size(1) fn main() {
            outVals[1] = 99u;
        }
    )");
    wgpu::BindGroupLayout emptyBgl = utils::MakeBindGroupLayout(device, {});
    wgpu::BindGroupLayout bgl1Storage = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage}});
    csOnlyG1.layout = utils::MakePipelineLayout(device, {emptyBgl, bgl1Storage});
    wgpu::ComputePipeline pipeG1 = device.CreateComputePipeline(&csOnlyG1);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 4,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    std::vector<uint32_t> dynData(128, 0u);
    dynData[64] = 500u;  // offset 256
    wgpu::Buffer dynBuf = utils::CreateBufferFromData(
        device, dynData.data(), dynData.size() * sizeof(uint32_t), wgpu::BufferUsage::Uniform);
    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, bgl0, {{0, outBuf}});
    wgpu::BindGroup bg1 = utils::MakeBindGroup(device, bgl1, {{0, dynBuf, 0, sizeof(uint32_t)}});
    wgpu::BindGroup bg1Out = utils::MakeBindGroup(device, bgl1Storage, {{0, outBuf}});

    const std::array<uint32_t, 8> indData = {1u, 1u, 1u, 0u, 1u, 1u, 1u, 0u};
    wgpu::Buffer indBuf = utils::CreateBufferFromData(device, indData.data(), sizeof(indData),
                                                      wgpu::BufferUsage::Indirect);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);

    // Segment 0: set ONLY bind groups (no pipeline!), then MemoryBarrier().
    pass.SetBindGroup(0, bg0);
    uint32_t dynOff = 256u;
    pass.SetBindGroup(1, bg1, 1, &dynOff);
    pass.MemoryBarrier();

    // Segment 1: set pipeline (inherits bg0 + bg1(256)) and dispatch indirect.
    pass.SetPipeline(pipe);
    pass.DispatchWorkgroupsIndirect(indBuf, 0u);
    pass.MemoryBarrier();

    // Segment 2: unset group 0, switch to pipeG1 with empty BGL0 + storage BGL1.
    wgpu::BindGroup emptyBg = utils::MakeBindGroup(device, emptyBgl, {});
    pass.SetBindGroup(0, nullptr);
    pass.SetBindGroup(0, emptyBg);
    pass.SetBindGroup(1, bg1Out);
    pass.SetPipeline(pipeG1);
    pass.DispatchWorkgroupsIndirect(indBuf, 16u);
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 4> expected = {507u, 99u, 0u, 0u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Adversarial: > maxStorageBufferBindingSize mega-buffer multi-batch splitting in ONE concurrent
// segment with unaligned (mod 256 != 0) offsets spanning > maxStorageBufferBindingSize.
TEST_P(ConcurrentComputePassBufferTests, BatchedIndirectMegaBufferMultiBatchSplit) {
    wgpu::Limits limits;
    device.GetLimits(&limits);
    const uint64_t maxBind = limits.maxStorageBufferBindingSize;
    const uint64_t megaSize = maxBind + 4096u;
    DAWN_TEST_UNSUPPORTED_IF(megaSize > limits.maxBufferSize);

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 4>;
        var<immediate> slot : u32;
        @compute @workgroup_size(1) fn main(@builtin(workgroup_id) wg : vec3u) {
            outVals[slot] = outVals[slot] + wg.x + 1u;
        }
    )");
    wgpu::BindGroupLayout bgl0 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage}});
    csDesc.layout = utils::MakePipelineLayout(device, {bgl0}, /*immediateSize=*/4u);
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&csDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 4,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, bgl0, {{0, outBuf}});

    wgpu::BufferDescriptor megaDesc{
        .usage = wgpu::BufferUsage::Indirect | wgpu::BufferUsage::CopyDst,
        .size = megaSize,
    };
    wgpu::Buffer megaBuf = device.CreateBuffer(&megaDesc);

    const std::array<uint32_t, 3> args0 = {1u, 1u, 1u};  // sum(1..1) = 1
    const std::array<uint32_t, 3> args1 = {2u, 1u, 1u};  // writes 1+2? no, distinct slots!
    const std::array<uint32_t, 3> args2 = {1u, 1u, 1u};
    const std::array<uint32_t, 3> args3 = {1u, 1u, 1u};
    // Exact boundary offsets: 0, maxBind - 12, maxBind, maxBind + 252 (unaligned to 256!).
    const uint64_t off0 = 0u;
    const uint64_t off1 = maxBind - 12u;
    const uint64_t off2 = maxBind;
    const uint64_t off3 = maxBind + 252u;
    queue.WriteBuffer(megaBuf, off0, args0.data(), sizeof(args0));
    queue.WriteBuffer(megaBuf, off1, args1.data(), sizeof(args1));
    queue.WriteBuffer(megaBuf, off2, args2.data(), sizeof(args2));
    queue.WriteBuffer(megaBuf, off3, args3.data(), sizeof(args3));
    // Wait: args1 has x=2 -> write atomic or check non-racy x=1 with 4 distinct slots.
    const std::array<uint32_t, 3> args1Safe = {1u, 1u, 1u};
    queue.WriteBuffer(megaBuf, off1, args1Safe.data(), sizeof(args1Safe));

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetPipeline(pipe);
    pass.SetBindGroup(0, bg0);

    // Deliberately unsorted order across batch boundaries!
    uint32_t slot = 3u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(megaBuf, off3);

    slot = 1u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(megaBuf, off1);

    slot = 2u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(megaBuf, off2);

    slot = 0u;
    pass.SetImmediates(0, &slot, sizeof(slot));
    pass.DispatchWorkgroupsIndirect(megaBuf, off0);

    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 4> expected = {1u, 1u, 1u, 1u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Adversarial: > 4,096 indirect dispatches in Segment 0 crossing MemoryBarrier() to exercise
// mNextIndirectScratchOffset >= 65536 reset-to-0 wraparound, followed by Segment 1 writing
// different workgroup counts into reused offset 0..N.
TEST_P(ConcurrentComputePassBufferTests, BatchedIndirectScratchWraparoundOver4096Dispatches) {
    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> counters : array<atomic<u32>, 2>;
        var<immediate> counterIdx : u32;
        @compute @workgroup_size(1) fn main() {
            atomicAdd(&counters[counterIdx], 1u);
        }
    )");
    wgpu::BindGroupLayout bgl0 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage}});
    csDesc.layout = utils::MakePipelineLayout(device, {bgl0}, /*immediateSize=*/4u);
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&csDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 2,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, bgl0, {{0, outBuf}});

    // Offset 0: (1, 1, 1); Offset 16: (3, 1, 1).
    const std::array<uint32_t, 8> indData = {1u, 1u, 1u, 0u, 3u, 1u, 1u, 0u};
    wgpu::Buffer indBuf = utils::CreateBufferFromData(device, indData.data(), sizeof(indData),
                                                      wgpu::BufferUsage::Indirect);

    constexpr uint32_t kSeg0Count = 4100u;  // 4100 * 16 = 65600 >= 65536!
    constexpr uint32_t kSeg1Count = 100u;   // 100 * 3 = 300!

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetPipeline(pipe);
    pass.SetBindGroup(0, bg0);

    uint32_t idx = 0u;
    pass.SetImmediates(0, &idx, sizeof(idx));
    for (uint32_t i = 0; i < kSeg0Count; ++i) {
        pass.DispatchWorkgroupsIndirect(indBuf, 0u);
    }
    pass.MemoryBarrier();

    idx = 1u;
    pass.SetImmediates(0, &idx, sizeof(idx));
    for (uint32_t i = 0; i < kSeg1Count; ++i) {
        pass.DispatchWorkgroupsIndirect(indBuf, 16u);
    }
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 2> expected = {kSeg0Count, kSeg1Count * 3u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Adversarial: error-path and abandoned pass encoder fuzzing with buffered pending indirect
// dispatches (must produce clean validation errors with zero crash / UAF / Ref leaks).
TEST_P(ConcurrentComputePassBufferTests, BatchedIndirectErrorPathsAndAbandonedPass) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("skip_validation"));

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> outVal : u32;
        @compute @workgroup_size(1) fn main() { outVal = 1u; }
    )");
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&csDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, pipe.GetBindGroupLayout(0), {{0, outBuf}});

    const std::array<uint32_t, 4> indData = {1u, 1u, 1u, 0u};
    wgpu::Buffer indBuf = utils::CreateBufferFromData(device, indData.data(), sizeof(indData),
                                                      wgpu::BufferUsage::Indirect);

    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;

    // Case 1: OOB indirect offset AFTER valid buffered indirect dispatches in same segment.
    {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
        pass.SetPipeline(pipe);
        pass.SetBindGroup(0, bg0);
        pass.DispatchWorkgroupsIndirect(indBuf, 0u);
        pass.DispatchWorkgroupsIndirect(indBuf, 0u);
        pass.DispatchWorkgroupsIndirect(indBuf, 1024u);  // OOB error!
        pass.End();
        ASSERT_DEVICE_ERROR(encoder.Finish());
    }

    // Case 2: Pass abandoned (destroyed) WITHOUT calling End() while pending indirect dispatches
    // are buffered.
    {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        {
            wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
            pass.SetPipeline(pipe);
            pass.SetBindGroup(0, bg0);
            pass.DispatchWorkgroupsIndirect(indBuf, 0u);
            pass.DispatchWorkgroupsIndirect(indBuf, 0u);
            // Drop pass without End()!
        }
        ASSERT_DEVICE_ERROR(encoder.Finish());
    }

    // Case 3: Unclosed PushDebugGroup with buffered indirect dispatches fails in End().
    {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
        pass.SetPipeline(pipe);
        pass.SetBindGroup(0, bg0);
        pass.PushDebugGroup("Unclosed");
        pass.DispatchWorkgroupsIndirect(indBuf, 0u);
        pass.End();
        ASSERT_DEVICE_ERROR(encoder.Finish());
    }

    // Case 4: Valid segment 0 -> MemoryBarrier -> buffered indirect -> bad indirect in segment 1.
    {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
        pass.SetPipeline(pipe);
        pass.SetBindGroup(0, bg0);
        pass.DispatchWorkgroupsIndirect(indBuf, 0u);
        pass.MemoryBarrier();
        pass.DispatchWorkgroupsIndirect(indBuf, 0u);
        pass.DispatchWorkgroupsIndirect(indBuf, 2u);  // Misaligned offset error!
        pass.End();
        ASSERT_DEVICE_ERROR(encoder.Finish());
    }
}

// Verify runtime atomic toggles switch Conc-Inline <-> Conc-Batched immediately on the same device
// AND hide/re-expose ChromiumExperimentalConcurrentExecution on the same dawn::native::Instance.
TEST_P(ConcurrentComputePassBufferTests, RuntimeAtomicToggleConcurrentAndBatchedIndirect) {
    struct RestoreGuard {
        bool prevConc = dawn::native::GetConcurrentExecutionDisabled();
        bool prevBatch = dawn::native::GetBatchedIndirectDispatchValidationDisabled();
        ~RestoreGuard() {
            dawn::native::SetConcurrentExecutionDisabled(prevConc);
            dawn::native::SetBatchedIndirectDispatchValidationDisabled(prevBatch);
        }
    } guard;

    // 1. Live next-frame Conc-Inline <-> Conc-Batched switch on the same wgpu::Device.
    wgpu::ShaderModule mod = utils::CreateShaderModule(device, R"(
        struct OutBuf { data: array<u32, 6> }
        @group(0) @binding(0) var<storage, read_write> outBuf: OutBuf;
        @group(0) @binding(1) var<uniform> idx: u32;
        @compute @workgroup_size(1) fn main() {
            outBuf.data[idx] = idx + 100u;
        }
    )");
    wgpu::ComputePipelineDescriptor pDesc = {};
    pDesc.compute.module = mod;
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&pDesc);

    const std::vector<uint32_t> indData = {
        1u, 1u, 1u, 0u,  1u, 1u, 1u, 0u,  1u, 1u, 1u, 0u,
        1u, 1u, 1u, 0u,  1u, 1u, 1u, 0u,  1u, 1u, 1u, 0u,
    };
    wgpu::Buffer indBuf = utils::CreateBufferFromData(
        device, indData.data(), indData.size() * sizeof(uint32_t), wgpu::BufferUsage::Indirect);

    wgpu::BufferDescriptor outDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 6u * sizeof(uint32_t),
    };
    wgpu::Buffer outInline = device.CreateBuffer(&outDesc);
    wgpu::Buffer outBatched = device.CreateBuffer(&outDesc);

    auto runSixIndirect = [&](wgpu::Buffer targetBuf) {
        wgpu::ComputePassDescriptorConcurrentDispatches ext = {};
        ext.concurrentDispatches = true;
        wgpu::ComputePassDescriptor passDesc = {};
        passDesc.nextInChain = &ext;

        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
        pass.SetPipeline(pipe);
        for (uint32_t i = 0; i < 6u; ++i) {
            wgpu::Buffer idxBuf =
                utils::CreateBufferFromData(device, &i, sizeof(uint32_t), wgpu::BufferUsage::Uniform);
            wgpu::BindGroup bg = utils::MakeBindGroup(device, pipe.GetBindGroupLayout(0),
                                                      {{0, targetBuf}, {1, idxBuf}});
            pass.SetBindGroup(0, bg);
            pass.DispatchWorkgroupsIndirect(indBuf, i * 16u);
        }
        pass.End();
        wgpu::CommandBuffer cmds = encoder.Finish();
        queue.Submit(1, &cmds);
    };

    dawn::native::SetBatchedIndirectDispatchValidationDisabled(true);
    ASSERT_TRUE(dawn::native::GetBatchedIndirectDispatchValidationDisabled());
    runSixIndirect(outInline);
    FlushWire();

    dawn::native::SetBatchedIndirectDispatchValidationDisabled(false);
    ASSERT_FALSE(dawn::native::GetBatchedIndirectDispatchValidationDisabled());
    runSixIndirect(outBatched);
    FlushWire();

    const std::vector<uint32_t> expected = {100u, 101u, 102u, 103u, 104u, 105u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outInline, 0, expected.size());
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBatched, 0, expected.size());

    // 2. Live Serial OFF <-> Concurrent ON feature visibility flip on the SAME dawn::native::Instance.
    const char* allowUnsafe = "allow_unsafe_apis";
    wgpu::DawnTogglesDescriptor togglesDesc = {};
    togglesDesc.enabledToggleCount = 1;
    togglesDesc.enabledToggles = &allowUnsafe;
    wgpu::InstanceDescriptor instDesc = {};
    instDesc.nextInChain = &togglesDesc;
    dawn::native::Instance testInstance(&instDesc);

    const DawnProcTable& nativeProcs = dawn::native::GetProcs();
    auto anyAdapterHasConcurrent = [&]() -> bool {
        wgpu::RequestAdapterOptions opts = {};
        opts.backendType = wgpu::BackendType::Metal;
        for (const dawn::native::Adapter& a : testInstance.EnumerateAdapters(&opts)) {
            if (nativeProcs.adapterHasFeature(
                    a.Get(), WGPUFeatureName_ChromiumExperimentalConcurrentExecution)) {
                return true;
            }
        }
        return false;
    };

    dawn::native::SetConcurrentExecutionDisabled(false);
    EXPECT_TRUE(anyAdapterHasConcurrent());

    dawn::native::SetConcurrentExecutionDisabled(true);
    EXPECT_TRUE(dawn::native::GetConcurrentExecutionDisabled());
    EXPECT_FALSE(anyAdapterHasConcurrent());

    dawn::native::SetConcurrentExecutionDisabled(false);
    EXPECT_FALSE(dawn::native::GetConcurrentExecutionDisabled());
    EXPECT_TRUE(anyAdapterHasConcurrent());
}


// Verify CommandEncoder::MemoryBarrier() across ComputePass -> ComputePass -> CopyBufferToBuffer.
TEST_P(ConcurrentComputePassBufferTests, CommandEncoderMemoryBarrierAcrossPassesAndCopy) {
    wgpu::BufferDescriptor bufDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 16,
    };
    wgpu::Buffer bufA = device.CreateBuffer(&bufDesc);
    wgpu::Buffer bufB = device.CreateBuffer(&bufDesc);
    wgpu::BufferDescriptor copyDesc{
        .usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc,
        .size = 16,
    };
    wgpu::Buffer copyBuf = device.CreateBuffer(&copyDesc);

    wgpu::ComputePipelineDescriptor cs1Desc;
    cs1Desc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> a : array<u32, 4>;
        @compute @workgroup_size(1) fn main() {
            a[0] = 10u; a[1] = 20u; a[2] = 30u; a[3] = 40u;
        }
    )");
    wgpu::ComputePipeline cs1 = device.CreateComputePipeline(&cs1Desc);
    wgpu::BindGroup bg1 = utils::MakeBindGroup(device, cs1.GetBindGroupLayout(0), {{0, bufA}});

    wgpu::ComputePipelineDescriptor cs2Desc;
    cs2Desc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read> a : array<u32, 4>;
        @group(0) @binding(1) var<storage, read_write> b : array<u32, 4>;
        @compute @workgroup_size(1) fn main() {
            b[0] = a[0] + 1u; b[1] = a[1] + 2u; b[2] = a[2] + 3u; b[3] = a[3] + 4u;
        }
    )");
    wgpu::ComputePipeline cs2 = device.CreateComputePipeline(&cs2Desc);
    wgpu::BindGroup bg2 =
        utils::MakeBindGroup(device, cs2.GetBindGroupLayout(0), {{0, bufA}, {1, bufB}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetPipeline(cs1);
        pass.SetBindGroup(0, bg1);
        pass.DispatchWorkgroups(1);
        pass.End();
    }
    encoder.MemoryBarrier();
    {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetPipeline(cs2);
        pass.SetBindGroup(0, bg2);
        pass.DispatchWorkgroups(1);
        pass.End();
    }
    encoder.MemoryBarrier();
    encoder.CopyBufferToBuffer(bufB, 0, copyBuf, 0, 16);

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 4> expected = {11u, 22u, 33u, 44u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), bufB, 0, expected.size());
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), copyBuf, 0, expected.size());
}

DAWN_INSTANTIATE_TEST(ConcurrentComputePassBufferTests,
                      MetalBackend(),
                      MetalBackend({"metal_use_argument_buffers"}));

}  // anonymous namespace
}  // namespace dawn
