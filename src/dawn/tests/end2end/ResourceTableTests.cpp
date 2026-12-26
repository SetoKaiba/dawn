// Copyright 2025 The Dawn & Tint Authors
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

#include <string>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "absl/strings/str_format.h"
#include "src/dawn/common/Enumerator.h"
#include "src/dawn/common/Range.h"
#include "src/dawn/tests/DawnTest.h"
#include "src/dawn/utils/ComboRenderBundleEncoderDescriptor.h"
#include "src/dawn/utils/ComboRenderPipelineDescriptor.h"
#include "src/dawn/utils/ScopedIgnoreValidationErrors.h"
#include "src/dawn/utils/WGPUHelpers.h"
#include "src/utils/numeric.h"

namespace dawn {
namespace {

// The number of unique default samplers on D3D12, derived form ResourceTableDefaultResources.
// These necessarily take up a couple of slots in a resource table.
constexpr uint32_t kUniqueDefaultSamplers = 2;
// On D3D12, the max number of unique sampler descriptors available to the user in a ResourceTable.
constexpr uint32_t kD3D12MaxUniqueSamplers = 2048 - kUniqueDefaultSamplers;

class ResourceTableTests : public DawnTest {
  protected:
    void SetUp() override {
        DawnTest::SetUp();
        DAWN_TEST_UNSUPPORTED_IF(
            !SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalSamplingResourceTable}));

        // Swiftshader doesn't support variable count descriptor sets used in draw operations. In
        // vk::DescriptorSet::ParseDescriptors it iterates over all the descriptors to prep various
        // things but iterates over the whole size defined in the vkDescriptorSetLayout instead of
        // taking into account the variable count.
        DAWN_SUPPRESS_TEST_IF(IsSwiftshader());
    }

    std::vector<wgpu::FeatureName> GetRequiredFeatures() override {
        if (SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalSamplingResourceTable})) {
            return {wgpu::FeatureName::ChromiumExperimentalSamplingResourceTable};
        }
        return {};
    }

    wgpu::ResourceTable MakeResourceTable(
        uint32_t size,
        std::vector<std::pair<uint32_t, wgpu::BindingResource>> resources = {}) {
        wgpu::ResourceTableDescriptor desc;
        desc.size = size;
        wgpu::ResourceTable table = device.CreateResourceTable(&desc);

        for (auto& [slot, resource] : resources) {
            EXPECT_EQ(wgpu::Status::Success, table.Update(slot, &resource));
        }

        return table;
    }

    wgpu::TextureView CreateViewForTable(const wgpu::Texture& tex) {
        wgpu::TextureViewDescriptor desc;
        desc.usage = wgpu::TextureUsage::TextureBinding;
        return tex.CreateView(&desc);
    }

    std::vector<wgpu::BindGroupEntry> MakeBindGroupEntries(
        std::vector<std::pair<uint32_t, wgpu::BindingResource>> resources) {
        std::vector<wgpu::BindGroupEntry> entries;
        for (auto& r : resources) {
            wgpu::BindGroupEntry entry;
            entry.binding = r.first;
            DAWN_ASSERT(r.second.textureView);
            entry.textureView = r.second.textureView;
            entries.push_back(entry);
        }
        return entries;
    }

    wgpu::PipelineLayout MakePipelineLayoutWithTable(std::vector<wgpu::BindGroupLayout> bgls = {},
                                                     uint32_t immediateSize = 0) {
        wgpu::PipelineLayoutResourceTable plTable;
        plTable.usesResourceTable = true;

        wgpu::PipelineLayoutDescriptor desc{
            .nextInChain = &plTable,
            .bindGroupLayoutCount = bgls.size(),
            .bindGroupLayouts = bgls.data(),
            .immediateSize = immediateSize,
        };

        return device.CreatePipelineLayout(&desc);
    }

    // Test that the `table` has resources of `wgslType` in the `expected` slots.
    // If provided, creates a bind group 1 with 'bindGroupEntries' with resources of type
    // `bindGroupWgslType`.
    void TestHasResource(wgpu::ResourceTable table,
                         std::vector<bool> expected,
                         std::string wgslType = "texture_2d<f32>",
                         std::vector<wgpu::BindGroupEntry> bindGroupEntries = {},
                         std::string bindGroupWgslType = "texture_2d<f32>") {
        ASSERT_EQ(table.GetSize(), expected.size());

        std::string shader = R"(
            enable chromium_experimental_resource_table;

            @group(0) @binding(0) var<storage, read_write> results : array<u32>;
            var<immediate> resourceCount : u32;
            @compute @workgroup_size(1) fn main() {
                for (var i = 0u; i < resourceCount; i++) {
                    results[i] = u32(hasResource<)" +
                             wgslType + R"(>(i));
                }

                referenceTextures();
            }
        )";

        // If provided, add bindings in group(1)
        if (!bindGroupEntries.empty()) {
            for (auto entry : bindGroupEntries) {
                shader += absl::StrFormat("@group(1) @binding(%1$u) var tex%1$u : %2$s;\n",
                                          entry.binding, bindGroupWgslType);
            }
            shader += "fn referenceTextures() {\n";
            for (auto entry : bindGroupEntries) {
                shader +=
                    absl::StrFormat("let d%1$u = textureDimensions(tex%1$u);\n", entry.binding);
            }
            shader += "}\n";
        } else {
            shader += "fn referenceTextures() {}\n";
        }

        // Create the test pipeline.
        wgpu::ShaderModule module = utils::CreateShaderModule(device, shader);
        wgpu::ComputePipelineDescriptor csDesc = {.compute = {
                                                      .module = module,
                                                  }};
        wgpu::ComputePipeline testPipeline = device.CreateComputePipeline(&csDesc);

        // Create the result buffer.
        wgpu::BufferDescriptor bDesc = {
            .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
            .size = sizeof(uint32_t) * expected.size(),
        };
        wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
        wgpu::BindGroup resultBG =
            utils::MakeBindGroup(device, testPipeline.GetBindGroupLayout(0), {{0, resultBuffer}});
        uint32_t resourceCount = table.GetSize();

        wgpu::BindGroup bindGroupToHideSlots;
        if (!bindGroupEntries.empty()) {
            wgpu::BindGroupDescriptor descriptor;
            descriptor.layout = testPipeline.GetBindGroupLayout(1);
            descriptor.entryCount = checked_cast<uint32_t>(bindGroupEntries.size());
            descriptor.entries = bindGroupEntries.data();
            bindGroupToHideSlots = device.CreateBindGroup(&descriptor);
        }

        // Run the test.
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetImmediates(0, &resourceCount, sizeof(resourceCount));
        pass.SetBindGroup(0, resultBG);
        if (bindGroupToHideSlots) {
            pass.SetBindGroup(1, bindGroupToHideSlots);
        }
        pass.SetPipeline(testPipeline);
        pass.DispatchWorkgroups(1);
        pass.End();

        wgpu::CommandBuffer commands = encoder.Finish();
        device.GetQueue().Submit(1, &commands);

        // Check we have the expected results.
        std::vector<uint32_t> expectedU32;
        for (bool b : expected) {
            expectedU32.push_back(b ? 1u : 0u);
        }

        EXPECT_BUFFER_U32_RANGE_EQ(expectedU32.data(), resultBuffer, 0, expectedU32.size())
            << " for WGSL type " << wgslType;
    }

    void DoSomeWorkInSubmit() {
        wgpu::BufferDescriptor bufDesc = {
            .usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc,
            .size = 4,
        };
        wgpu::Buffer src = device.CreateBuffer(&bufDesc);
        wgpu::Buffer dst = device.CreateBuffer(&bufDesc);

        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        encoder.CopyBufferToBuffer(src, 0, dst, 0, 4);

        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    }

    wgpu::TextureView MakeU8View(uint8_t value) {
        // Create the texture.
        wgpu::TextureDescriptor tDesc{
            .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst,
            .size = {1, 1},
            .format = wgpu::TextureFormat::R8Uint,
        };
        wgpu::Texture tex = device.CreateTexture(&tDesc);

        // Write the u8
        wgpu::TexelCopyTextureInfo srcInfo = utils::CreateTexelCopyTextureInfo(tex);
        wgpu::TexelCopyBufferLayout dstInfo = {};
        wgpu::Extent3D copySize = {1, 1, 1};
        queue.WriteTexture(&srcInfo, &value, 1, &dstInfo, &copySize);

        // Return a view to the texture.
        return tex.CreateView();
    }

    // For each table in `cases`, sets the `table` and dipatches on a compute pass encoder,
    // and validates that each `table` has a texture_2d<u32> iff the `expected` has a value, and
    // that the textures have the expected value, if any.
    struct TableAndExpected {
        wgpu::ResourceTable table;
        std::vector<std::optional<uint8_t>> expected;
    };
    void TestHasU8BindingsCompute(std::vector<TableAndExpected> cases) {
        wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
            enable chromium_experimental_resource_table;

            @group(0) @binding(0) var<storage, read_write> results : array<u32>;
            struct Immediates {
                resourceCount : u32,
                offset : u32,
            }
            var<immediate> immediates : Immediates;
            @compute @workgroup_size(1) fn main() {
                for (var i = 0u; i < immediates.resourceCount; i++) {
                    if !hasResource<texture_2d<u32>>(i) {
                        results[immediates.offset + i] = 0xBEEF;
                    } else {
                        let tex = getResource<texture_2d<u32>>(i);
                        results[immediates.offset + i] = textureLoad(tex, vec2(0), 0).x;
                    }
                }
            }
        )");

        // Make the result buffer large enough for all cases
        size_t resultSize = 0;
        for (auto& [table, expected] : cases) {
            ASSERT_EQ(table.GetSize(), expected.size());
            resultSize += expected.size();
        }

        wgpu::ComputePipelineDescriptor csDesc = {.compute = {
                                                      .module = module,
                                                  }};
        wgpu::ComputePipeline testPipeline = device.CreateComputePipeline(&csDesc);

        // Create the result buffer.
        wgpu::BufferDescriptor bDesc = {
            .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
            .size = sizeof(uint32_t) * resultSize,
        };
        wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
        wgpu::BindGroup resultBG =
            utils::MakeBindGroup(device, testPipeline.GetBindGroupLayout(0), {{0, resultBuffer}});

        // Run the test.
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        uint32_t offset = 0;
        for (auto& [table, expected] : cases) {
            pass.SetResourceTable(table);

            uint32_t immediates[] = {table.GetSize(), offset};
            pass.SetImmediates(0, &immediates, sizeof(immediates));
            offset += expected.size();

            pass.SetBindGroup(0, resultBG);

            pass.SetPipeline(testPipeline);
            pass.DispatchWorkgroups(1);
        }
        pass.End();

        wgpu::CommandBuffer commands = encoder.Finish();
        device.GetQueue().Submit(1, &commands);

        // Check we have the expected results.
        std::vector<uint32_t> expectedU32;
        for (auto& [_, expected] : cases) {
            for (auto optValue : expected) {
                expectedU32.push_back(optValue ? *optValue : 0xBEEFu);
            }
        }

        EXPECT_BUFFER_U32_RANGE_EQ(expectedU32.data(), resultBuffer, 0, expectedU32.size());
    }

    // Sets the `table` and dipatches on a render pass/bundle encoder, and validates that `table`
    // has a texture_2d<u32> iff `expected` has a value, and that the textures have the expected
    // value, if any.
    void TestHasU8BindingsRender(wgpu::ResourceTable table,
                                 std::vector<std::optional<uint8_t>> expected,
                                 bool useRenderBundles = false) {
        wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
            enable chromium_experimental_resource_table;

            @vertex fn vs() -> @builtin(position) vec4f {
                return vec4f(0, 0, 0.5, 0.5);
            }

            @group(0) @binding(0) var<storage, read_write> results : array<u32>;
            var<immediate> resourceCount : u32;

            @fragment fn main() -> @location(0) vec4f {
                for (var i = 0u; i < resourceCount; i++) {
                    if !hasResource<texture_2d<u32>>(i) {
                        results[i] = 0xBEEF;
                    } else {
                        let tex = getResource<texture_2d<u32>>(i);
                        results[i] = textureLoad(tex, vec2(0), 0).x;
                    }
                }
                return vec4();
            }
        )");

        wgpu::BindGroupLayout resultBGL = utils::MakeBindGroupLayout(
            device, {{0, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Storage}});

        wgpu::RenderPipeline testPipeline;
        {
            utils::ComboRenderPipelineDescriptor desc;
            desc.layout = MakePipelineLayoutWithTable({resultBGL}, 8);
            desc.vertex.module = module;
            desc.cFragment.module = module;
            desc.primitive.topology = wgpu::PrimitiveTopology::PointList;
            testPipeline = device.CreateRenderPipeline(&desc);
        }

        // Create the result buffer.
        wgpu::BufferDescriptor bDesc = {
            .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
            .size = sizeof(uint32_t) * expected.size(),
        };
        wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
        wgpu::BindGroup resultBG = utils::MakeBindGroup(device, resultBGL, {{0, resultBuffer}});

        // Run the test.
        auto rp = utils::CreateBasicRenderPass(device, 1, 1);
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rp.renderPassInfo);
        pass.SetResourceTable(table);

        if (useRenderBundles) {
            utils::ComboRenderBundleEncoderDescriptor desc = {};
            desc.SetUsesResourceTable();
            desc.colorFormatCount = 1;
            desc.cColorFormats[0] = rp.colorFormat;
            wgpu::RenderBundleEncoder rbe = device.CreateRenderBundleEncoder(&desc);

            uint32_t immediates = table.GetSize();
            rbe.SetImmediates(0, &immediates, sizeof(immediates));
            rbe.SetBindGroup(0, resultBG);
            rbe.SetPipeline(testPipeline);
            rbe.Draw(1);

            wgpu::RenderBundle bundle = rbe.Finish();
            pass.ExecuteBundles(1, &bundle);
        } else {
            uint32_t immediates = table.GetSize();
            pass.SetImmediates(0, &immediates, sizeof(immediates));
            pass.SetBindGroup(0, resultBG);
            pass.SetPipeline(testPipeline);
            pass.Draw(1);
        }
        pass.End();

        wgpu::CommandBuffer commands = encoder.Finish();
        device.GetQueue().Submit(1, &commands);

        // Check we have the expected results.
        std::vector<uint32_t> expectedU32;
        for (auto optValue : expected) {
            expectedU32.push_back(optValue ? *optValue : 0xBEEFu);
        }

        EXPECT_BUFFER_U32_RANGE_EQ(expectedU32.data(), resultBuffer, 0, expectedU32.size());
    }

    // Convenience that tests cases using compute, render, and render bundle encoders
    void TestHasU8BindingsAll(wgpu::ResourceTable table,
                              std::vector<std::optional<uint8_t>> expected) {
        TestHasU8BindingsCompute({{table, expected}});
        TestHasU8BindingsRender(table, expected, true);
        TestHasU8BindingsRender(table, expected, false);
    }

    // Creates a sampler by address mode
    wgpu::Sampler CreateSampler(wgpu::AddressMode mode,
                                wgpu::CompareFunction compare = wgpu::CompareFunction::Undefined) {
        wgpu::SamplerDescriptor descriptor = {};
        descriptor.addressModeU = mode;
        descriptor.addressModeV = mode;
        descriptor.addressModeW = mode;
        descriptor.compare = compare;
        return device.CreateSampler(&descriptor);
    }

    // Creates a 2x2 checkerboard texture, with red in the top left and bottom right corners, green
    // in the other two.
    wgpu::Texture CreateCheckerboardTexture() {
        wgpu::TextureDescriptor descriptor;
        descriptor.dimension = wgpu::TextureDimension::e2D;
        descriptor.size = {2, 2};
        descriptor.format = wgpu::TextureFormat::RGBA8Unorm;
        descriptor.usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::TextureBinding;
        auto texture = device.CreateTexture(&descriptor);

        const uint32_t rowPixels = kTextureBytesPerRowAlignment / sizeof(utils::RGBA8);
        std::array<utils::RGBA8, static_cast<size_t>(rowPixels) * 2> pixels;
        pixels[0] = pixels[rowPixels + 1] = utils::RGBA8::kRed;
        pixels[1] = pixels[rowPixels] = utils::RGBA8::kGreen;

        wgpu::TexelCopyTextureInfo srcInfo =
            utils::CreateTexelCopyTextureInfo(texture, 0, {0, 0, 0});
        wgpu::TexelCopyBufferLayout dstInfo = {};
        dstInfo.bytesPerRow = kTextureBytesPerRowAlignment;
        wgpu::Extent3D copySize = {2, 2, 1};
        queue.WriteTexture(&srcInfo, pixels.data(), pixels.size() * sizeof(utils::RGBA8), &dstInfo,
                           &copySize);

        return texture;
    }

    wgpu::Texture CreateColorTexture(utils::RGBA8 color) {
        wgpu::TextureDescriptor descriptor;
        descriptor.dimension = wgpu::TextureDimension::e2D;
        descriptor.size = {1, 1};
        descriptor.format = wgpu::TextureFormat::RGBA8Unorm;
        descriptor.usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::TextureBinding;
        auto texture = device.CreateTexture(&descriptor);

        const uint32_t rowPixels = kTextureBytesPerRowAlignment / sizeof(utils::RGBA8);
        std::array<utils::RGBA8, rowPixels> pixels;
        pixels[0] = color;

        wgpu::TexelCopyTextureInfo srcInfo =
            utils::CreateTexelCopyTextureInfo(texture, 0, {0, 0, 0});
        wgpu::TexelCopyBufferLayout dstInfo = {};
        dstInfo.bytesPerRow = kTextureBytesPerRowAlignment;
        wgpu::Extent3D copySize = {1, 1, 1};
        queue.WriteTexture(&srcInfo, pixels.data(), pixels.size() * sizeof(utils::RGBA8), &dstInfo,
                           &copySize);

        return texture;
    }

    wgpu::Sampler CreateUniqueSampler(uint32_t i) {
        // Make samplers unique by making one of the values different for each
        wgpu::SamplerDescriptor descriptor;
        descriptor.lodMinClamp = (i + 1) / 1000.0f;
        return device.CreateSampler(&descriptor);
    }
};

// Test that creating resource tables doesn't crash in backends.
TEST_P(ResourceTableTests, ResourceTableCreation) {
    // Creating an empty resource table.
    MakeResourceTable(0);

    // Creating a resource table with a few entries.
    MakeResourceTable(36);

    // Creating a resource table with the maximum number of entries.
    MakeResourceTable(kMaxResourceTableSize);
}

// Test that creating pipeline layouts with resources tables doesn't crash in backends.
TEST_P(ResourceTableTests, PipelineLayoutWithResourceTableCreation) {
    // Make layouts with no BGLs with / without immediates.
    MakePipelineLayoutWithTable({}, 0);
    MakePipelineLayoutWithTable({}, 4);

    // Make layouts with one BGL, with / without immediates.
    wgpu::BindGroupLayout testBgl = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform}});
    MakePipelineLayoutWithTable({testBgl}, 0);
    MakePipelineLayoutWithTable({testBgl}, 4);

    // Make layouts with max BGLs (3 because the resource tables "consumes" one bind group), with /
    // without immediates.
    MakePipelineLayoutWithTable({testBgl, testBgl, testBgl}, 0);
    MakePipelineLayoutWithTable({testBgl, testBgl, testBgl}, 4);
}

// Test that creating pipelines that use resource tables doesn't crash in backends.
TEST_P(ResourceTableTests, ShaderWithResourceTableCreation) {
    wgpu::ComputePipelineDescriptor csDesc;

    // Test compiling a pipeline using only the resource table.
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(1) fn main() {
            _ = hasResource<texture_2d<f32>>(0);
        }
    )");
    device.CreateComputePipeline(&csDesc);

    // Test compiling a pipeline using the resource table and a bindgroup.
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @group(0) @binding(0) var t0 : texture_2d<f32>;
        @compute @workgroup_size(1) fn main() {
            _ = hasResource<texture_2d<f32>>(0);
            _ = t0;
        }
    )");
    device.CreateComputePipeline(&csDesc);

    // Test compiling a pipeline using the resource table and many bindgroup.
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @group(0) @binding(0) var t0 : texture_2d<f32>;
        @group(1) @binding(0) var t1 : texture_2d<f32>;
        @group(2) @binding(0) var t2 : texture_2d<f32>;
        @compute @workgroup_size(1) fn main() {
            _ = hasResource<texture_2d<f32>>(0);
            _ = t0;
            _ = t1;
            _ = t2;
        }
    )");
    device.CreateComputePipeline(&csDesc);
}

// Test that creating resource tables of different sizes doesn't end up reusing incorrectly sized
// allocations.
TEST_P(ResourceTableTests, RecyclingDoesntReuseTooSmallAllocation) {
    for (uint32_t i = 0; i < 10; i++) {
        MakeResourceTable(i);

        // Wait to ensure some deallocation happens and has a chance to cause incorrect recycling.
        WaitForAllOperations();
    }
}

// Test WGSL `hasResource` reflects the state of the resource table.
TEST_P(ResourceTableTests, HasResourceOneTexture) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::RGBA8Unorm,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table =
        MakeResourceTable(3, {{1, {.textureView = CreateViewForTable(tex)}}});
    auto bge = MakeBindGroupEntries({{0, {.textureView = tex.CreateView()}}});

    // Table bound textures are visible by default
    TestHasResource(table, {false, true, false}, "texture_2d<f32>");

    // If the texture is also in a bind group as writable, it hides the same texture in the table
    TestHasResource(table, {false, false, false}, "texture_2d<f32>", bge,
                    "texture_storage_2d<rgba8unorm, write>");

    // But if it's bound as readonly, it doesn't hide it
    TestHasResource(table, {false, true, false}, "texture_2d<f32>", bge, "texture_2d<f32>");
}

// Test WGSL `hasResource` reflects the state of the resource table.
TEST_P(ResourceTableTests, HasResourceFilterableToUnfilterable) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R8Unorm,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table = MakeResourceTable(3, {{1, {.textureView = tex.CreateView()}}});

    TestHasResource(table, {false, true, false}, "texture_2d<f32>");
}

// Test that calling texture.Destroy() implicitly hides it.
// Note: Similar tests for EndAccess are implemented in SharedTextureMemoryResourceTableTests.
TEST_P(ResourceTableTests, HasResourceOneTextureDestroy) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R8Unorm,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table = MakeResourceTable(3, {{1, {.textureView = tex.CreateView()}}});

    // Has one valid entry
    TestHasResource(table, {false, true, false});

    // After texture destruction it has the no more valid entries.
    tex.Destroy();
    TestHasResource(table, {false, false, false});
}

// Test that a texture used multiple times in the same table has its availability correctly updated.
TEST_P(ResourceTableTests, HasResourceSameTextureMultipleTimes) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::RGBA8Unorm,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table =
        MakeResourceTable(4, {
                                 {1, {.textureView = CreateViewForTable(tex)}},
                                 {3, {.textureView = CreateViewForTable(tex)}},
                             });

    auto bge = MakeBindGroupEntries({{0, {.textureView = tex.CreateView()}}});

    // Table bound textures are visible by default
    TestHasResource(table, {false, true, false, true});

    // If the texture is also in a bind group as writable, it hides the same texture in the table
    TestHasResource(table, {false, false, false, false}, "texture_2d<f32>", bge,
                    "texture_storage_2d<rgba8unorm, write>");

    // But if it's bound as readonly, it doesn't hide it
    TestHasResource(table, {false, true, false, true}, "texture_2d<f32>", bge, "texture_2d<f32>");
}

// Test that updating a table with an already destroyed texture works, but doesn't show that entry
// as available.
// Note: Similar tests for EndAccess are implemented in SharedTextureMemoryResourceTableTests.
TEST_P(ResourceTableTests, HasResourceUpdateWithTextureAlreadyDestroyed) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R8Unorm,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);
    tex.Destroy();

    wgpu::ResourceTable table = MakeResourceTable(1, {{0, {.textureView = tex.CreateView()}}});

    TestHasResource(table, {false});
}

// Test that a texture used in multiple resource tables has its availability correctly updated.
// Note: Similar tests for EndAccess are implemented in SharedTextureMemoryResourceTableTests.
TEST_P(ResourceTableTests, HasResourceSameTextureMultipleTables) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R8Unorm,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table1 = MakeResourceTable(3, {{1, {.textureView = tex.CreateView()}}});
    wgpu::ResourceTable table2 = MakeResourceTable(1, {{0, {.textureView = tex.CreateView()}}});

    // Table bound textures are visible by default
    TestHasResource(table1, {false, true, false});
    TestHasResource(table2, {true});

    // After destroying one table, the other still has the texture available.
    table1.Destroy();
    TestHasResource(table2, {true});
}

// Test that texture availabililty is controlled per-texture.
TEST_P(ResourceTableTests, HasResourceMultipleTexturesTable) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::RGBA8Unorm,
    };
    wgpu::Texture tex0 = device.CreateTexture(&tDesc);
    wgpu::Texture tex1 = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table =
        MakeResourceTable(2, {
                                 {0, {.textureView = CreateViewForTable(tex0)}},
                                 {1, {.textureView = CreateViewForTable(tex1)}},
                             });
    auto bge0 = MakeBindGroupEntries({{5, {.textureView = tex0.CreateView()}}});
    auto bge1 = MakeBindGroupEntries({{6, {.textureView = tex1.CreateView()}}});
    auto bgeBoth = MakeBindGroupEntries(
        {{5, {.textureView = tex0.CreateView()}}, {6, {.textureView = tex1.CreateView()}}});

    // Both visible by default
    TestHasResource(table, {true, true}, "texture_2d<f32>");

    // Both hidden if both are writable in bindgroup
    TestHasResource(table, {false, false}, "texture_2d<f32>", bgeBoth,
                    "texture_storage_2d<rgba8unorm, write>");

    // First hidden if first is writable in bindgroup
    TestHasResource(table, {false, true}, "texture_2d<f32>", bge0,
                    "texture_storage_2d<rgba8unorm, write>");

    // Second hidden if second is writable in bindgroup
    TestHasResource(table, {true, false}, "texture_2d<f32>", bge1,
                    "texture_storage_2d<rgba8unorm, write>");

    // Both visible if both are readonly in bindgroup
    TestHasResource(table, {true, true}, "texture_2d<f32>", bgeBoth, "texture_2d<f32>");
}

// Test that writing to a texture in a render pass implicitly hides it in the resource table.
// TODO(crbug.com/522749739): TestHasResource is used to test this with compute shaders. Consider
// making TestHasResource test both for compute and render passes.
TEST_P(ResourceTableTests, ImplicitHidingRender) {
    // TODO(https://issues.chromium.org/issues/530631417): Fails on PowerVR DXT-48-1536
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsImgTec() && IsVulkan());

    wgpu::ShaderModule vsModule = utils::CreateShaderModule(device, R"(
        @vertex fn main(@builtin(vertex_index) VertexIndex : u32) -> @builtin(position) vec4f {
            var pos = array<vec2f, 3>(
                vec2f(-1.0, -1.0),
                vec2f(3.0, -1.0),
                vec2f(-1.0, 3.0)
            );
            return vec4f(pos[VertexIndex], 0.0, 1.0);
        }
    )");

    wgpu::ShaderModule fsModule = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<u32>;

        @fragment fn main() -> @location(0) u32 {
            let hasRead = hasResource<texture_2d<u32>>(0);
            results[0] = u32(hasRead);
            return 0u;
        }
    )");

    utils::ComboRenderPipelineDescriptor descriptor;
    descriptor.vertex.module = vsModule;
    descriptor.cFragment.module = fsModule;
    descriptor.cFragment.targetCount = 1;
    descriptor.cTargets[0].format = wgpu::TextureFormat::R32Uint;
    descriptor.layout = nullptr;

    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&descriptor);

    // Create textures.
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment |
                 wgpu::TextureUsage::CopyDst,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture texA = device.CreateTexture(&tDesc);
    wgpu::Texture texB = device.CreateTexture(&tDesc);

    // Create result buffer.
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 1 * sizeof(uint32_t),
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);

    // Create resource table containing texA.
    wgpu::ResourceTable table =
        MakeResourceTable(1, {{0, {.textureView = CreateViewForTable(texA)}}});

    auto draw = [&](wgpu::Texture writeToTexture, bool expectHasResource) {
        wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                  {
                                                      {0, resultBuffer},
                                                  });

        wgpu::RenderPassColorAttachment attachment = {
            .view = writeToTexture.CreateView(),
            .loadOp = wgpu::LoadOp::Clear,
            .storeOp = wgpu::StoreOp::Store,
            .clearValue = {0, 0, 0, 0},
        };
        wgpu::RenderPassDescriptor rpDesc = {
            .colorAttachmentCount = 1,
            .colorAttachments = &attachment,
        };

        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rpDesc);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, bg);
        pass.SetResourceTable(table);
        pass.Draw(3);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);

        uint32_t expected[] = {expectHasResource ? 1u : 0u};
        EXPECT_BUFFER_U32_RANGE_EQ(expected, resultBuffer, 0, 1);
    };

    // Read texA, write texB (different textures), hasResource(texA) should return true
    draw(texB, true);

    // Read texA, write texA (same texture), hasResource(texA) should return false (hidden)
    draw(texA, false);
}

// Test that we can hide a resource for one dispatch (using a storage texture write)
// and dynamically unhide it for the next dispatch (by removing the storage write)
// all within a single compute pass.
TEST_P(ResourceTableTests, ImplicitHidingComputeMidPass) {
    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<u32>;
        @group(0) @binding(1) var writeTex : texture_storage_2d<r32uint, write>;
        @group(0) @binding(2) var<uniform> dispatchIndex : u32;

        @compute @workgroup_size(1) fn main() {
            let hasRead = hasResource<texture_2d<u32>>(0);
            results[dispatchIndex] = u32(hasRead);
            if (dispatchIndex == 0u) {
                textureStore(writeTex, vec2u(0, 0), vec4u(123, 0, 0, 0));
            }
        }
    )");

    wgpu::ComputePipelineDescriptor csDesc = {.compute = {
                                                  .module = module,
                                              }};
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    // Create textures.
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture texA = device.CreateTexture(&tDesc);
    wgpu::Texture texB = device.CreateTexture(&tDesc);

    // Create result buffer (4 elements: [hasRead0, val0, hasRead1, val1]).
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 2 * sizeof(uint32_t),
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);

    // Create uniform buffers for dispatch indices.
    wgpu::Buffer dispatchIndex0 =
        utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {0u});
    wgpu::Buffer dispatchIndex1 =
        utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {1u});

    // Create resource table containing texA.
    wgpu::ResourceTable table =
        MakeResourceTable(1, {{0, {.textureView = CreateViewForTable(texA)}}});

    // Create bind groups.
    // bg0 writes to texA (causes hiding)
    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                               {
                                                   {0, resultBuffer},
                                                   {1, texA.CreateView()},
                                                   {2, dispatchIndex0},
                                               });
    // bg1 writes to texB instead of texA (causes unhiding of texA)
    wgpu::BindGroup bg1 = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                               {
                                                   {0, resultBuffer},
                                                   {1, texB.CreateView()},
                                                   {2, dispatchIndex1},
                                               });

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetPipeline(pipeline);
    pass.SetResourceTable(table);

    // Dispatch 1: texA is bound for writing, should be hidden.
    pass.SetBindGroup(0, bg0);
    pass.DispatchWorkgroups(1);

    // Dispatch 2: texA is no longer bound for writing, should be unhidden.
    pass.SetBindGroup(0, bg1);
    pass.DispatchWorkgroups(1);

    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    uint32_t expected[] = {
        0,  // hidden
        1   // visible
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expected, resultBuffer, 0, 2);
}

// Test that writing to a texture as a render attachment hides it for the entire render pass,
// and changing bind groups mid-pass does NOT unhide it.
// TODO(crbug.com/522749739): Also test writing to a depth attachment, including depthReadOnly.
TEST_P(ResourceTableTests, ImplicitHidingRenderMidPass) {
    wgpu::ShaderModule vsModule = utils::CreateShaderModule(device, R"(
        @vertex fn main(@builtin(vertex_index) VertexIndex : u32) -> @builtin(position) vec4f {
            var pos = array<vec2f, 3>(
                vec2f(-1.0, -1.0),
                vec2f(3.0, -1.0),
                vec2f(-1.0, 3.0)
            );
            return vec4f(pos[VertexIndex], 0.0, 1.0);
        }
    )");

    wgpu::ShaderModule fsModule = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<u32>;
        @group(0) @binding(1) var<uniform> drawIndex : u32;
        @group(0) @binding(2) var writeTex : texture_storage_2d<r32uint, write>;

        @fragment fn main() -> @location(0) u32 {
            let hasRead = hasResource<texture_2d<u32>>(0);
            results[drawIndex] = u32(hasRead);
            if (drawIndex == 0u) {
                textureStore(writeTex, vec2u(0, 0), vec4u(123, 0, 0, 0));
            }
            return 0u;
        }
    )");

    utils::ComboRenderPipelineDescriptor desc;
    desc.vertex.module = vsModule;
    desc.cFragment.module = fsModule;
    desc.cFragment.targetCount = 1;
    desc.cTargets[0].format = wgpu::TextureFormat::R32Uint;
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&desc);

    // Create textures.
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture texA = device.CreateTexture(&tDesc);
    wgpu::Texture texB = device.CreateTexture(&tDesc);

    // Create result buffer.
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 2 * sizeof(uint32_t),
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);

    // Create uniform buffers for draw indices.
    wgpu::Buffer drawIndex0 = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {0u});
    wgpu::Buffer drawIndex1 = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {1u});

    // Create resource table containing texA.
    wgpu::ResourceTable table =
        MakeResourceTable(1, {{0, {.textureView = CreateViewForTable(texA)}}});

    // Create bind groups.
    // bg0 writes to texA (causes hiding)
    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                               {
                                                   {0, resultBuffer},
                                                   {1, drawIndex0},
                                                   {2, texA.CreateView()},
                                               });
    // bg1 writes to texB instead of texA
    wgpu::BindGroup bg1 = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                               {
                                                   {0, resultBuffer},
                                                   {1, drawIndex1},
                                                   {2, texB.CreateView()},
                                               });

    utils::BasicRenderPass rp =
        utils::CreateBasicRenderPass(device, 1, 1, wgpu::TextureFormat::R32Uint);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rp.renderPassInfo);
    pass.SetPipeline(pipeline);
    pass.SetResourceTable(table);

    // Draw 1: writes to texA. texA should be hidden.
    pass.SetBindGroup(0, bg0);
    pass.Draw(3);

    // Draw 2: does not write to texA. But because it's a render pass, texA must remain hidden.
    pass.SetBindGroup(0, bg1);
    pass.Draw(3);

    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    uint32_t expected[] = {
        0,  // hidden
        0   // still hidden
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expected, resultBuffer, 0, 2);
}

constexpr auto kWgslSampledTextureTypes = std::array{
    "texture_1d<f32>",
    "texture_1d<i32>",
    "texture_1d<u32>",
    "texture_2d<f32>",
    "texture_2d<i32>",
    "texture_2d<u32>",
    "texture_2d_array<f32>",
    "texture_2d_array<i32>",
    "texture_2d_array<u32>",
    "texture_cube<f32>",
    "texture_cube<i32>",
    "texture_cube<u32>",
    "texture_cube_array<f32>",
    "texture_cube_array<i32>",
    "texture_cube_array<u32>",
    "texture_3d<f32>",
    "texture_3d<i32>",
    "texture_3d<u32>",

    "texture_multisampled_2d<f32>",
    "texture_multisampled_2d<i32>",
    "texture_multisampled_2d<u32>",

    "texture_depth_2d",
    "texture_depth_2d_array",
    "texture_depth_cube",
    "texture_depth_cube_array",
    "texture_depth_multisampled_2d",

    "sampler",
    "sampler_comparison",
};

struct ResourceDescForTypeIDCase {
    // Set of all WGSL types that can be validly bound to the underlying resource described by
    // `desc`.
    std::unordered_set<std::string_view> wgslTypes;

    struct TextureDesc {
        wgpu::TextureFormat format;
        wgpu::TextureDimension dimension;
        wgpu::TextureViewDimension viewDimension = wgpu::TextureViewDimension::Undefined;
        uint32_t sampleCount = 1;
        wgpu::TextureAspect viewAspect = wgpu::TextureAspect::All;
    };
    struct SamplerDesc {
        bool filtering = false;
        bool comparison = false;
    };
    // The descriptor used to create the resource
    std::variant<TextureDesc, SamplerDesc> desc;

    // Create a view for a texture for this case.
    wgpu::TextureView CreateTestView(const wgpu::Device& device) {
        auto& d = std::get<TextureDesc>(desc);

        wgpu::TextureDescriptor tDesc = {
            .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopySrc,
            .dimension = d.dimension,
            .size = {1, 1, 1},
            .format = d.format,
            .sampleCount = d.sampleCount,
        };
        if (d.viewDimension == wgpu::TextureViewDimension::Cube ||
            d.viewDimension == wgpu::TextureViewDimension::CubeArray) {
            tDesc.size.depthOrArrayLayers = 6;
        }
        if (d.sampleCount != 1) {
            tDesc.usage |= wgpu::TextureUsage::RenderAttachment;
        }

        wgpu::TextureViewDescriptor vDesc{
            .dimension = d.viewDimension,
            .aspect = d.viewAspect,
            .usage = wgpu::TextureUsage::TextureBinding,
        };

        wgpu::Texture texture = device.CreateTexture(&tDesc);
        return texture.CreateView(&vDesc);
    }

    // Create a sampler for this case.
    wgpu::Sampler CreateTestSampler(const wgpu::Device& device) {
        auto& d = std::get<SamplerDesc>(desc);

        wgpu::SamplerDescriptor sDesc{};
        if (d.filtering) {
            sDesc.magFilter = wgpu::FilterMode::Linear;
            sDesc.minFilter = wgpu::FilterMode::Linear;
            sDesc.mipmapFilter = wgpu::MipmapFilterMode::Linear;
        }
        if (d.comparison) {
            sDesc.compare = wgpu::CompareFunction::Less;
        }
        return device.CreateSampler(&sDesc);
    }
};

std::vector<ResourceDescForTypeIDCase> MakeDescForTypeIDCases() {
    std::vector<ResourceDescForTypeIDCase> cases;

    using TextureDesc = ResourceDescForTypeIDCase::TextureDesc;
    using SamplerDesc = ResourceDescForTypeIDCase::SamplerDesc;

    // Regular 1D textures.
    cases.push_back({.wgslTypes = {{"texture_1d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA8Unorm,
                         .dimension = wgpu::TextureDimension::e1D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_1d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Float,
                         .dimension = wgpu::TextureDimension::e1D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_1d<i32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Sint,
                         .dimension = wgpu::TextureDimension::e1D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_1d<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Uint,
                         .dimension = wgpu::TextureDimension::e1D,
                     }});

    // Regular 2D textures.
    cases.push_back({.wgslTypes = {{"texture_2d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA8Unorm,
                         .dimension = wgpu::TextureDimension::e2D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_2d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_2d<i32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Sint,
                         .dimension = wgpu::TextureDimension::e2D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_2d<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Uint,
                         .dimension = wgpu::TextureDimension::e2D,
                     }});

    // Regular 2D array textures.
    cases.push_back({.wgslTypes = {{"texture_2d_array<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA8Unorm,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::e2DArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_2d_array<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::e2DArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_2d_array<i32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Sint,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::e2DArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_2d_array<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Uint,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::e2DArray,
                     }});

    // Regular cube textures.
    cases.push_back({.wgslTypes = {{"texture_cube<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA8Unorm,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::Cube,
                     }});
    cases.push_back({.wgslTypes = {{"texture_cube<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::Cube,
                     }});
    cases.push_back({.wgslTypes = {{"texture_cube<i32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Sint,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::Cube,
                     }});
    cases.push_back({.wgslTypes = {{"texture_cube<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Uint,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::Cube,
                     }});

    // Regular cube array textures.
    cases.push_back({.wgslTypes = {{"texture_cube_array<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA8Unorm,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::CubeArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_cube_array<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::CubeArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_cube_array<i32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Sint,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::CubeArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_cube_array<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Uint,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::CubeArray,
                     }});

    // Regular 3d textures.
    cases.push_back({.wgslTypes = {{"texture_3d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA8Unorm,
                         .dimension = wgpu::TextureDimension::e3D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_3d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Float,
                         .dimension = wgpu::TextureDimension::e3D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_3d<i32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Sint,
                         .dimension = wgpu::TextureDimension::e3D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_3d<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA32Uint,
                         .dimension = wgpu::TextureDimension::e3D,
                     }});

    // Color multisampled textures.
    cases.push_back({.wgslTypes = {{"texture_multisampled_2d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA8Unorm,
                         .dimension = wgpu::TextureDimension::e2D,
                         .sampleCount = 4,
                     }});
    cases.push_back({.wgslTypes = {{"texture_multisampled_2d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA16Float,
                         .dimension = wgpu::TextureDimension::e2D,
                         .sampleCount = 4,
                     }});
    cases.push_back({.wgslTypes = {{"texture_multisampled_2d<i32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA16Sint,
                         .dimension = wgpu::TextureDimension::e2D,
                         .sampleCount = 4,
                     }});
    cases.push_back({.wgslTypes = {{"texture_multisampled_2d<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::RGBA16Uint,
                         .dimension = wgpu::TextureDimension::e2D,
                         .sampleCount = 4,
                     }});

    // Depth textures (including multisampled).
    cases.push_back({.wgslTypes = {{"texture_depth_2d"}, {"texture_2d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Depth32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_depth_2d_array"}, {"texture_2d_array<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Depth32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::e2DArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_depth_cube"}, {"texture_cube<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Depth32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::Cube,
                     }});
    cases.push_back({.wgslTypes = {{"texture_depth_cube_array"}, {"texture_cube_array<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Depth32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::CubeArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_depth_multisampled_2d"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Depth32Float,
                         .dimension = wgpu::TextureDimension::e2D,
                         .sampleCount = 4,
                     }});

    // Stencil textures can be used as 2D.
    cases.push_back({.wgslTypes = {{"texture_2d<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Stencil8,
                         .dimension = wgpu::TextureDimension::e2D,
                     }});
    cases.push_back({.wgslTypes = {{"texture_2d_array<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Stencil8,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::e2DArray,
                     }});
    cases.push_back({.wgslTypes = {{"texture_cube<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Stencil8,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::Cube,
                     }});
    cases.push_back({.wgslTypes = {{"texture_cube_array<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Stencil8,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewDimension = wgpu::TextureViewDimension::CubeArray,
                     }});

    // Depth-stencil textures with only one aspect selected.
    cases.push_back({.wgslTypes = {{"texture_depth_2d"}, {"texture_2d<f32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Depth24PlusStencil8,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewAspect = wgpu::TextureAspect::DepthOnly,
                     }});
    cases.push_back({.wgslTypes = {{"texture_2d<u32>"}},
                     .desc = TextureDesc{
                         .format = wgpu::TextureFormat::Depth24PlusStencil8,
                         .dimension = wgpu::TextureDimension::e2D,
                         .viewAspect = wgpu::TextureAspect::StencilOnly,
                     }});

    // Non-filtering sampler
    cases.push_back({
        .wgslTypes = {{"sampler"}},
        .desc = SamplerDesc{},
    });
    // Filtering sampler
    cases.push_back({
        .wgslTypes = {{"sampler"}},
        .desc =
            SamplerDesc{
                .filtering = true,
            },
    });
    // Comparison sampler
    cases.push_back({
        .wgslTypes = {{"sampler_comparison"}},
        .desc =
            SamplerDesc{
                .comparison = true,
            },
    });

    return cases;
}

// Test that hasResource() works as expected for all supported resources in WGSL.
TEST_P(ResourceTableTests, HasResourceCompatibilityAllTypes) {
    // We rely on RGBA32Float being unfilterable for this test so that we can test both filterable /
    // unfilterable float without needing any additional extensions.
    DAWN_ASSERT(!device.HasFeature(wgpu::FeatureName::Float32Filterable));

    auto cases = MakeDescForTypeIDCases();

    // Make a resource table with all of our test texture views.
    wgpu::ResourceTable table = MakeResourceTable(cases.size());
    for (auto [i, c] : Enumerate(cases)) {
        if (std::holds_alternative<ResourceDescForTypeIDCase::TextureDesc>(c.desc)) {
            wgpu::BindingResource resource = {.textureView = c.CreateTestView(device)};
            EXPECT_EQ(wgpu::Status::Success, table.Update(i, &resource));
        } else if (std::holds_alternative<ResourceDescForTypeIDCase::SamplerDesc>(c.desc)) {
            wgpu::BindingResource resource = {.sampler = c.CreateTestSampler(device)};
            EXPECT_EQ(wgpu::Status::Success, table.Update(i, &resource));
        }
    }

    // Test hasResource returning for each of the supported WGSL types, against each resource.
    for (auto wgslType : kWgslSampledTextureTypes) {
        std::vector<bool> expected;
        expected.reserve(cases.size());
        for (auto& c : cases) {
            // The reasons wgslTypes is a vector is because some textures can be
            // both filterable and non-filterable, so hasResource will return true for both types on
            // the one table entry with such a texture.
            expected.push_back(c.wgslTypes.contains(wgslType));
        }

        TestHasResource(table, expected, wgslType);
    }
}

// Test that calling hasResource() with values outside of the resource table size returns false.
TEST_P(ResourceTableTests, HasResourceOOBIsFalse) {
    // Create the test pipeline
    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> result : array<u32, 4>;
        var<immediate> resourceCount : u32;
        @compute @workgroup_size(1) fn getArrayLengths() {
            result[0] = u32(hasResource<texture_2d<f32>>(resourceCount - 1));
            result[1] = u32(hasResource<texture_2d<f32>>(resourceCount));

            // Check against all the slots where the default resources are.
            var result2 = 0u;
            for (var i = 1u; i < 100; i++) {
                result2 += u32(hasResource<texture_2d<f32>>(resourceCount + i));
            }
            result[2] = result2;

            result[3] = u32(hasResource<texture_2d<f32>>(resourceCount + 10000000));
        }
    )");
    wgpu::ComputePipelineDescriptor csDesc = {.compute = {
                                                  .module = module,
                                              }};
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    // Create the test resource table.
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R8Unorm,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table = MakeResourceTable(3, {
                                                         {0, {.textureView = tex.CreateView()}},
                                                         {1, {.textureView = tex.CreateView()}},
                                                         {2, {.textureView = tex.CreateView()}},
                                                     });

    // Create the other test resources.
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 4 * sizeof(uint32_t),
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
    wgpu::BindGroup resultBG =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, resultBuffer}});
    uint32_t resourceCount = table.GetSize();

    // Run the test and check results are the expected ones.
    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetImmediates(0, &resourceCount, sizeof(resourceCount));
    pass.SetBindGroup(0, resultBG);
    pass.SetPipeline(pipeline);
    pass.DispatchWorkgroups(1);
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    device.GetQueue().Submit(1, &commands);

    EXPECT_BUFFER_U32_EQ(1, resultBuffer, 0);
    EXPECT_BUFFER_U32_EQ(0, resultBuffer, 4);
    EXPECT_BUFFER_U32_EQ(0, resultBuffer, 8);
    EXPECT_BUFFER_U32_EQ(0, resultBuffer, 12);
}

// Check that the default bindings are of size 1 and filled with zeroes. This is not an exhaustive
// test (that's for the CTS) but tries to check a few different interesting cases (MS, DS, Cube, 2D
// array).
TEST_P(ResourceTableTests, DefaultBindingsAreZeroAndSizeOne) {
    // Create the test pipeline
    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> error : u32;
        @group(0) @binding(1) var s : sampler;

        var<private> checkIndex = 0u;
        fn check(b : bool) {
            if (!b && error == 0) {
                error = 1 + checkIndex;
            }
            checkIndex++;
        }

        @compute @workgroup_size(1) fn checkDefault() {
            // Default texture_2d<f32>
            {
                check(!hasResource<texture_2d<f32>>(0));
                let t = getResource<texture_2d<f32>>(0);
                check(all(textureDimensions(t) == vec2(1)));
                check(textureNumLevels(t) == 1);
                check(all(textureLoad(t, vec2(0), 0) == vec4(0, 0, 0, 1)));
            }

            // Default texture_multisampled_2d
            {
                check(!hasResource<texture_multisampled_2d<u32>>(0));
                let t = getResource<texture_multisampled_2d<u32>>(0);
                check(all(textureDimensions(t) == vec2(1)));
                check(textureNumSamples(t) == 4);
                check(all(textureLoad(t, vec2(0), 0) == vec4(0, 0, 0, 1)));
            }

            // Default texture_depth_cube
            {
                check(!hasResource<texture_depth_cube>(0));
                let t = getResource<texture_depth_cube>(0);
                check(all(textureDimensions(t) == vec2(1)));
                check(textureNumLevels(t) == 1);
                check(textureSampleLevel(t, s, vec3(0), 0) == 0);
            }

            // Default texture_2d_array<i32>
            {
                check(!hasResource<texture_2d_array<i32>>(0));
                let t = getResource<texture_2d_array<i32>>(0);
                check(all(textureDimensions(t) == vec2(1)));
                check(textureNumLevels(t) == 1);
                check(textureNumLayers(t) == 1);
                check(all(textureLoad(t, vec2(0), 0, 0) == vec4(0, 0, 0, 1)));
            }
        }
    )");
    wgpu::ComputePipelineDescriptor csDesc = {.compute = {
                                                  .module = module,
                                              }};
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    // Create the test resources.
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer errorBuffer = device.CreateBuffer(&bDesc);

    wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                              {
                                                  {0, errorBuffer},
                                                  {1, device.CreateSampler()},
                                              });
    wgpu::ResourceTable table = MakeResourceTable(0);

    // Run the test and check results are the expected ones.
    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetBindGroup(0, bg);
    pass.SetPipeline(pipeline);
    pass.DispatchWorkgroups(1);
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    device.GetQueue().Submit(1, &commands);

    EXPECT_BUFFER_U32_EQ(0, errorBuffer, 0);
}

// Test that a resource table texture can be sampled by a resource table sampler.
TEST_P(ResourceTableTests, Sampler) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());

    // Create a 1x1 texture with a single red pixel.
    wgpu::TextureDescriptor texDesc;
    texDesc.size = {1, 1};
    texDesc.format = wgpu::TextureFormat::RGBA8Unorm;
    texDesc.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
    wgpu::Texture texture = device.CreateTexture(&texDesc);

    const utils::RGBA8 red = utils::RGBA8::kRed;
    wgpu::TexelCopyTextureInfo srcInfo = utils::CreateTexelCopyTextureInfo(texture, 0, {0, 0, 0});
    wgpu::TexelCopyBufferLayout dstInfo = {};
    wgpu::Extent3D copySize = {1, 1, 1};
    queue.WriteTexture(&srcInfo, &red, sizeof(red), &dstInfo, &copySize);

    wgpu::Sampler sampler = device.CreateSampler();

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @vertex fn vs() -> @builtin(position) vec4f {
            return vec4f(0, 0, 0.5, 0.5);
        }

        @fragment fn fs() -> @location(0) vec4f {
            let s = getResource<sampler>(0);
            let t = getResource<texture_2d<f32>>(1);
            return textureSample(t, s, vec2f(0.5, 0.5));
        }
    )");

    // Create the pipeline.
    utils::ComboRenderPipelineDescriptor pDesc;
    pDesc.vertex.module = module;
    pDesc.cFragment.module = module;
    pDesc.cTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
    pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

    wgpu::ResourceTable table = MakeResourceTable(2, {
                                                         {0, {.sampler = sampler}},
                                                         {1, {.textureView = texture.CreateView()}},
                                                     });

    // Create a 1x1 render target to verify the result.
    utils::BasicRenderPass renderPass = utils::CreateBasicRenderPass(device, 1, 1);

    // Render.
    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass.renderPassInfo);
    pass.SetPipeline(pipeline);
    pass.SetResourceTable(table);
    pass.Draw(1);
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    // Verify the result is red.
    EXPECT_PIXEL_RGBA8_EQ(red, renderPass.color, 0, 0);
}

// Test that a resource table texture can be sampled by multiple resource table samplers.
TEST_P(ResourceTableTests, MultipleSamplers) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());
    // TODO(https://crbug.com/510904606): Fails on LLVMPipe
    DAWN_SUPPRESS_TEST_IF(IsMesaSoftware());

    struct Case {
        size_t tableSize;
        uint32_t samplerIndex0;
        uint32_t samplerIndex1;
        uint32_t samplerIndex2;
        uint32_t textureIndex;
    };
    constexpr auto kMax = kMaxResourceTableSize;
    Case cases[] = {
        {4, 0, 1, 2, 3},
        {2048, 2048 - 1, 2048 - 2, 2048 - 3, 2048 - 4},
        {kMax, kMax - 1, kMax - 2, kMax - 3, kMax - 4},
        {2048, 2048 / 4 * 1 - 1, 2048 / 4 * 2 - 1, 2048 / 4 * 3 - 1, 2048 / 4 * 4 - 1},
        {kMax, kMax / 4 * 1 - 1, kMax / 4 * 2 - 1, kMax / 4 * 3 - 1, kMax / 4 * 4 - 1},
    };

    for (auto c : cases) {
        wgpu::ShaderModule module =
            utils::CreateShaderModule(device, absl::StrFormat(R"(
            enable chromium_experimental_resource_table;

            @group(0) @binding(0) var<storage, read_write> results : array<vec4f>;

            @vertex fn vs() -> @builtin(position) vec4f {
                return vec4f(0, 0, 0.5, 0.5);
            }

            @fragment fn fs() -> @location(0) vec4f {
                let samplerRepeat = getResource<sampler>(%u);
                let samplerMirror = getResource<sampler>(%u);
                let samplerClamp = getResource<sampler>(%u);
                let t = getResource<texture_2d<f32>>(%u);

                results[0] = textureSample(t, samplerRepeat, vec2f(1, 0));
                results[1] = textureSample(t, samplerRepeat, vec2f(1.5, 0));

                results[2] = textureSample(t, samplerMirror, vec2f(1, 0));
                results[3] = textureSample(t, samplerMirror, vec2f(1.5, 0));

                results[4] = textureSample(t, samplerClamp, vec2f(1, 0));
                results[5] = textureSample(t, samplerClamp, vec2f(1.5, 0));

                return vec4f(0);
            }
        )",
                                                              c.samplerIndex0, c.samplerIndex1,
                                                              c.samplerIndex2, c.textureIndex));

        // Create the pipeline.
        utils::ComboRenderPipelineDescriptor pDesc;
        pDesc.vertex.module = module;
        pDesc.cFragment.module = module;
        pDesc.cTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
        pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
        wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

        // Create the texture
        wgpu::Texture texture = CreateCheckerboardTexture();

        // Create 3 samplers
        wgpu::Sampler samplerRepeat = CreateSampler(wgpu::AddressMode::Repeat);
        wgpu::Sampler samplerMirror = CreateSampler(wgpu::AddressMode::MirrorRepeat);
        wgpu::Sampler samplerClamp = CreateSampler(wgpu::AddressMode::ClampToEdge);

        // Create the result buffer resource
        wgpu::BufferDescriptor bDesc = {
            .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
            .size = sizeof(float) * 4 * 6,  // 6 vec4fs
        };
        wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
        wgpu::BindGroup resultBG =
            utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, resultBuffer}});

        // Create resource table and add the samplers and texture view to it
        wgpu::ResourceTable table = MakeResourceTable(
            c.tableSize, {
                             {c.samplerIndex0, {.sampler = samplerRepeat}},
                             {c.samplerIndex1, {.sampler = samplerMirror}},
                             {c.samplerIndex2, {.sampler = samplerClamp}},
                             {c.textureIndex, {.textureView = texture.CreateView()}},
                         });

        utils::BasicRenderPass renderPass = utils::CreateBasicRenderPass(device, 1, 1);

        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass.renderPassInfo);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, resultBG);
        pass.SetResourceTable(table);
        pass.Draw(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);

        float expectedGreen[4] = {0.0, 1.0, 0.0, 1.0};
        float expectedRed[4] = {1.0, 0.0, 0.0, 1.0};

        // repeat: 1,0 -> red, 1.5,0 -> green
        EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 0ULL * 4 * sizeof(float), 4);
        EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 1ULL * 4 * sizeof(float), 4);

        // mirror: 1,0 -> green, 1.5,0 -> red
        EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 2ULL * 4 * sizeof(float), 4);
        EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 3ULL * 4 * sizeof(float), 4);

        // clamp: 1,0 -> green, 1.5,0 -> green
        EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 4ULL * 4 * sizeof(float), 4);
        EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 5ULL * 4 * sizeof(float), 4);
    }
}

// Test that default samplers are correctly created, and accessed when an invalid index it provided.
TEST_P(ResourceTableTests, UseDefaultSamplers) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());

    auto CreateDepthTexture = [&]() {
        wgpu::TextureDescriptor descriptor;
        // descriptor.dimension = wgpu::TextureDimension::e2D;
        descriptor.size = {1, 1};
        descriptor.format = wgpu::TextureFormat::Depth24Plus;
        descriptor.usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::TextureBinding;
        return device.CreateTexture(&descriptor);
    };

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<vec4f>;

        @vertex fn vs() -> @builtin(position) vec4f {
            return vec4f(0, 0, 0.5, 0.5);
        }

        @fragment fn fs() -> @location(0) vec4f {
            let t = getResource<texture_2d<f32>>(0);
            let dt = getResource<texture_depth_2d>(1);

            let samplerNonFiltering = getResource<sampler>(2);
            let samplerFiltering = getResource<sampler>(3);
            let samplerComparison = getResource<sampler_comparison>(4);

            results[0] = textureSample(t, samplerNonFiltering, vec2f(0.5, 0.5));
            results[1] = textureSample(t, samplerNonFiltering, vec2f(0.6, 0.6));

            results[2] = textureSample(t, samplerFiltering, vec2f(0.5, 0.5));
            results[3] = textureSample(t, samplerFiltering, vec2f(0.6, 0.6));

            let c = textureSampleCompare(dt, samplerComparison, vec2f(0.5, 0.5), 0.5);
            results[4] = vec4f(c, 42.0f, c, 83.5f);

            return vec4f(0);
        }
    )");

    // Create the pipeline.
    utils::ComboRenderPipelineDescriptor pDesc;
    pDesc.vertex.module = module;
    pDesc.cFragment.module = module;
    pDesc.cTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
    pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

    // Create the textures
    wgpu::Texture colorTexture = CreateCheckerboardTexture();
    wgpu::Texture depthTexture = CreateDepthTexture();

    // Create the result buffer resource
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(float) * 4 * 5,  // 5 vec4fs
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
    wgpu::BindGroup resultBG =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, resultBuffer}});

    // Create resource table and only textures to it, no samplers, so that the default
    // samplers get used
    wgpu::ResourceTable table =
        MakeResourceTable(10, {
                                  {0, {.textureView = colorTexture.CreateView()}},
                                  {1, {.textureView = depthTexture.CreateView()}},
                              });

    utils::BasicRenderPass renderPass = utils::CreateBasicRenderPass(device, 1, 1);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass.renderPassInfo);
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, resultBG);
    pass.SetResourceTable(table);
    pass.Draw(1);
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    float expectedRed[4] = {1.0, 0.0, 0.0, 1.0};
    float expectedGreen[4] = {1.0, 0.0, 0.0, 1.0};

    // The default non-filtering sampler should return red at (0.5, 0.5), and green at (0.6, 0.6)
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 0ULL * 4 * sizeof(float), 4);
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 1ULL * 4 * sizeof(float), 4);

    // The default filtering sampler is actually a non-filtering one, so should return the same
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 2ULL * 4 * sizeof(float), 4);
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 3ULL * 4 * sizeof(float), 4);

    // The comparison sampler is an 'always' one, so it should return 1.0, which the shader returns
    // in two of the vector elements.
    float expectedCompare[4] = {1.0, 42.0, 1.0, 83.5};
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedCompare, resultBuffer, 4ULL * 4 * sizeof(float), 4);
}

// Test that removing then adding a new sampler in a slot that already has a sampler of the same
// type (e.g. filterable) works as expected. This ensures, for example, that the metadata buffer
// gets an updated sampler index on D3D12.
TEST_P(ResourceTableTests, RemoveThenAddSamplerInSameSlot) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());
    // TODO(https://crbug.com/510904606): Fails on LLVMPipe
    DAWN_SUPPRESS_TEST_IF(IsMesaSoftware());

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<vec4f>;

        @vertex fn vs() -> @builtin(position) vec4f {
            return vec4f(0, 0, 0.5, 0.5);
        }

        @fragment fn fs() -> @location(0) vec4f {
            let t = getResource<texture_2d<f32>>(0);
            let s = getResource<sampler>(1);

            results[0] = textureSample(t, s, vec2f(1, 0));
            results[1] = textureSample(t, s, vec2f(1.5, 0));
            return vec4f(0);
        }
    )");

    // Create the pipeline.
    utils::ComboRenderPipelineDescriptor pDesc;
    pDesc.vertex.module = module;
    pDesc.cFragment.module = module;
    pDesc.cTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
    pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

    // Create texture
    wgpu::Texture texture = CreateCheckerboardTexture();

    // Create samplers
    wgpu::Sampler samplerRepeat = CreateSampler(wgpu::AddressMode::Repeat);
    wgpu::Sampler samplerMirror = CreateSampler(wgpu::AddressMode::MirrorRepeat);

    // Create the result buffer resource
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(float) * 4 * 2,  // 2 vec4fs
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
    wgpu::BindGroup resultBG =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, resultBuffer}});

    // Create resource table
    wgpu::ResourceTable table = MakeResourceTable(2, {
                                                         {0, {.textureView = texture.CreateView()}},
                                                     });

    utils::BasicRenderPass renderPass = utils::CreateBasicRenderPass(device, 1, 1);

    auto draw = [&]() {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass.renderPassInfo);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, resultBG);
        pass.SetResourceTable(table);
        pass.Draw(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    };

    wgpu::BindingResource res;
    float expectedGreen[4] = {0.0, 1.0, 0.0, 1.0};
    float expectedRed[4] = {1.0, 0.0, 0.0, 1.0};

    // Add repeat sampler and draw
    res = {.sampler = samplerRepeat};
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &res));
    draw();

    // repeat: 1,0 -> red, 1.5,0 -> green
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 0ULL * 4 * sizeof(float), 4);
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 1ULL * 4 * sizeof(float), 4);

    // Now test removing then adding mirror sampler
    EXPECT_EQ(wgpu::Status::Success, table.Remove(1));
    WaitForAllOperations();
    res = {.sampler = samplerMirror};
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &res));
    draw();

    // mirror: 1,0 -> green, 1.5,0 -> red
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 0ULL * 4 * sizeof(float), 4);
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 1ULL * 4 * sizeof(float), 4);
}

// Test that adding and removing samplers in the same slot between draws ensure that
// backends only see the effective diff (first one added to last one added).
TEST_P(ResourceTableTests, RemoveThenAddSamplerMultipleInSameSlot) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<vec4f>;

        @vertex fn vs() -> @builtin(position) vec4f {
            return vec4f(0, 0, 0.5, 0.5);
        }

        @fragment fn fs() -> @location(0) vec4f {
            let t = getResource<texture_2d<f32>>(0);
            let s = getResource<sampler>(1);

            results[0] = textureSample(t, s, vec2f(1, 0));
            results[1] = textureSample(t, s, vec2f(1.5, 0));
            return vec4f(0);
        }
    )");

    // Create the pipeline.
    utils::ComboRenderPipelineDescriptor pDesc;
    pDesc.vertex.module = module;
    pDesc.cFragment.module = module;
    pDesc.cTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
    pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

    // Create texture
    wgpu::Texture texture = CreateCheckerboardTexture();

    // Create samplers
    wgpu::Sampler samplerRepeat = CreateSampler(wgpu::AddressMode::Repeat);
    wgpu::Sampler samplerMirror[] = {
        // Create different types to make sure they don't get de-duped
        CreateSampler(wgpu::AddressMode::MirrorRepeat, wgpu::CompareFunction::Always),
        CreateSampler(wgpu::AddressMode::MirrorRepeat, wgpu::CompareFunction::Equal),
        CreateSampler(wgpu::AddressMode::MirrorRepeat, wgpu::CompareFunction::GreaterEqual)};
    wgpu::Sampler samplerClamp = CreateSampler(wgpu::AddressMode::ClampToEdge);

    // Create the result buffer resource
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(float) * 4 * 2,  // 2 vec4fs
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
    wgpu::BindGroup resultBG =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, resultBuffer}});

    // Create resource table and add the samplers and texture view to it
    wgpu::ResourceTable table = MakeResourceTable(2, {
                                                         {0, {.textureView = texture.CreateView()}},
                                                     });

    utils::BasicRenderPass renderPass = utils::CreateBasicRenderPass(device, 1, 1);

    auto draw = [&]() {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass.renderPassInfo);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, resultBG);
        pass.SetResourceTable(table);
        pass.Draw(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    };

    wgpu::BindingResource res;
    float expectedGreen[4] = {0.0, 1.0, 0.0, 1.0};
    float expectedRed[4] = {1.0, 0.0, 0.0, 1.0};

    // Add repeat sampler and draw
    res = {.sampler = samplerRepeat};
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &res));
    draw();

    // repeat: 1,0 -> red, 1.5,0 -> green
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 0ULL * 4 * sizeof(float), 4);
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 1ULL * 4 * sizeof(float), 4);

    // Remove then add mirror samplers
    for (auto sampler : samplerMirror) {
        EXPECT_EQ(wgpu::Status::Success, table.Remove(1));
        WaitForAllOperations();
        res = {.sampler = sampler};
        EXPECT_EQ(wgpu::Status::Success, table.Update(1, &res));
    }

    // Finally, remove and add clamp sampler
    EXPECT_EQ(wgpu::Status::Success, table.Remove(1));
    WaitForAllOperations();
    res = {.sampler = samplerClamp};
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &res));

    // Now draw. Backends should basically ignore the adding and removal of the mirror sampler.
    draw();

    // clamp: 1,0 -> green, 1.5,0 -> green
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 0ULL * 4 * sizeof(float), 4);
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 1ULL * 4 * sizeof(float), 4);
}

// Test what happens when we add more than kD3D12MaxUniqueSamplers unique samplers
TEST_P(ResourceTableTests, AddUniqueSamplersOverLimit) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(1) fn main() {
            _ = hasResource<texture_2d<f32>>(0);
        }
    )");
    auto pipeline = device.CreateComputePipeline(&csDesc);

    auto dispatch = [&](wgpu::ResourceTable table, bool shouldSucceed = true) {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(pipeline);
        pass.DispatchWorkgroups(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        if (shouldSucceed) {
            queue.Submit(1, &commands);
        } else {
            EXPECT_DEVICE_LOSS(queue.Submit(1, &commands));
        }
    };

    wgpu::ResourceTable table = MakeResourceTable(2049);

    // Initial draw so that default resources are processed
    dispatch(table);

    // Add kD3D12MaxUniqueSamplers, should all succeed
    for (auto i : Range(kD3D12MaxUniqueSamplers)) {
        wgpu::BindingResource br{.sampler = CreateUniqueSampler(i)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(i, &br));
    }

    dispatch(table);

    // Now add one more, should fail
    {
        wgpu::BindingResource br{.sampler = CreateUniqueSampler(kD3D12MaxUniqueSamplers)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(kD3D12MaxUniqueSamplers, &br));
    }

    bool shouldSucceed = !IsD3D12();
    dispatch(table, shouldSucceed);
}

// Test that adding a sampler, draw, then remove and add a duplicate sampler and draw works. This
// tests that deduplication logic handles when no more refs are left to a sampler, and then a
// duplicate sampler is added back. On D3D12, internally this may result in a new sampler index,
// which should be fine.
TEST_P(ResourceTableTests, RemoveAddDuplicateSampler) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(1) fn main() {
            _ = hasResource<texture_2d<f32>>(0);
        }
    )");
    auto pipeline = device.CreateComputePipeline(&csDesc);

    auto dispatch = [&](wgpu::ResourceTable table) {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(pipeline);
        pass.DispatchWorkgroups(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    };

    wgpu::ResourceTable table = MakeResourceTable(2);

    // Initial draw so that default resources are processed
    dispatch(table);

    {
        // Add a unique sampler in slot 1
        wgpu::BindingResource br{.sampler = CreateUniqueSampler(42)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(1, &br));
    }
    dispatch(table);

    {
        // Remove the sampler in slot 1
        EXPECT_EQ(wgpu::Status::Success, table.Remove(1));

        WaitForAllOperations();

        // Add another sampler in slot 0
        // This is to coax the backend into potentially assigning a different sampler index for this
        // same sampler.
        wgpu::BindingResource br{.sampler = CreateUniqueSampler(123)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(0, &br));

        // Add back the origin sampler in slot 1
        wgpu::BindingResource br2{.sampler = CreateUniqueSampler(42)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(1, &br2));
    }

    dispatch(table);
}

// On D3D12 the number of sampler descriptors in a GPU heap is limited to 2048. We deduplicate
// samplers, so test that we can add more than 2048 samplers to the resource table, as long as there
// are duplicates. We test this by creating a table of size 2*2048, add 2048 unique samplers in the
// first half of the table, then add the same set of sampers in the second half of the table.
TEST_P(ResourceTableTests, AddDuplicateSamplersTwice) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(1) fn main() {
            _ = hasResource<texture_2d<f32>>(0);
        }
    )");
    auto pipeline = device.CreateComputePipeline(&csDesc);

    auto dispatch = [&](wgpu::ResourceTable table) {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(pipeline);
        pass.DispatchWorkgroups(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    };

    // Make a table with double the max number of unique samplers on D3D12.
    wgpu::ResourceTable table = MakeResourceTable(kD3D12MaxUniqueSamplers * 2);

    // Add samplers to slots 0..kD3D12MaxUniqueSamplers-1
    for (uint32_t i : Range(kD3D12MaxUniqueSamplers)) {
        wgpu::BindingResource br{.sampler = CreateUniqueSampler(i)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(i, &br));
    }

    // Draw so that the CPU to GPU sampler heap creation and copy occurs.
    dispatch(table);

    // Add the same samplers to slots kD3D12MaxUniqueSamplers..kD3D12MaxUniqueSamplers*2-1
    for (uint32_t i : Range(kD3D12MaxUniqueSamplers)) {
        wgpu::BindingResource br{.sampler = CreateUniqueSampler(i)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(i + kD3D12MaxUniqueSamplers, &br));
    }

    // Draw again. If we didn't handle removal of samplers correctly, this will fail
    // for surpassing the 2048 sampler descriptor per heap limit.
    dispatch(table);
}

// On D3D12 the number of sampler descriptors in a GPU heap is limited to 2048. This test
// allocates a resource table larger than that, adds 2048 unique samplers, draws, removes them all,
// then adds 2048 unique samplers (different from the first set) again in different slots,
// and draws again, making sure this is supported. Effectively, this tests that the resource table
// correctly handles removal of samplers.
TEST_P(ResourceTableTests, AddAndRemoveMaxSamplersTwice) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());
    // TODO(https://issues.chromium.org/issues/512829734): Fails on Vulkan if
    // VkPhysicalDeviceLimits::maxSamplerAllocationCount <= 4K
    DAWN_SUPPRESS_TEST_IF(IsVulkan() && IsWindows() && IsIntel());

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(1) fn main() {
            _ = hasResource<texture_2d<f32>>(0);
        }
    )");
    auto pipeline = device.CreateComputePipeline(&csDesc);

    auto dispatch = [&](wgpu::ResourceTable table) {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(pipeline);
        pass.DispatchWorkgroups(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    };

    // Make a table with double the max number of samplers on D3D12.
    wgpu::ResourceTable table = MakeResourceTable(kD3D12MaxUniqueSamplers * 2);

    // Add samplers to slots 0..kD3D12MaxUniqueSamplers-1
    for (uint32_t i : Range(kD3D12MaxUniqueSamplers)) {
        // Make samplers unique by making one of the values different for each
        wgpu::BindingResource br{.sampler = CreateUniqueSampler(i)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(i, &br));
    }

    // Draw so that the CPU to GPU sampler heap creation and copy occurs.
    dispatch(table);

    // Remove all samplers
    for (uint32_t i : Range(kD3D12MaxUniqueSamplers)) {
        EXPECT_EQ(wgpu::Status::Success, table.Remove(i));
    }

    // Add different samplers to slots kD3D12MaxUniqueSamplers..kD3D12MaxUniqueSamplers*2-1
    for (uint32_t i : Range(kD3D12MaxUniqueSamplers)) {
        wgpu::BindingResource br{.sampler = CreateUniqueSampler(kD3D12MaxUniqueSamplers + i)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(i + kD3D12MaxUniqueSamplers, &br));
    }

    // Draw again. If we didn't handle removal of samplers correctly, this will fail
    // for surpassing the 2048 sampler descriptor per heap limit.
    dispatch(table);
}

// Test that removing then adding a texture in a slot works as expected.
TEST_P(ResourceTableTests, RemoveThenAddTextureInSameSlot) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<vec4f>;

        @vertex fn vs() -> @builtin(position) vec4f {
            return vec4f(0, 0, 0.5, 0.5);
        }

        @fragment fn fs() -> @location(0) vec4f {
            let t = getResource<texture_2d<f32>>(0);
            let s = getResource<sampler>(1);
            results[0] = textureSample(t, s, vec2f(0.5, 0.5));
            return vec4f(0);
        }
    )");

    // Create the pipeline.
    utils::ComboRenderPipelineDescriptor pDesc;
    pDesc.vertex.module = module;
    pDesc.cFragment.module = module;
    pDesc.cTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
    pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

    // Create textures
    wgpu::Texture textureRed = CreateColorTexture(utils::RGBA8::kRed);
    wgpu::Texture textureGreen = CreateColorTexture(utils::RGBA8::kGreen);

    // Create the result buffer resource
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(float) * 4,  // 1 vec4fs
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
    wgpu::BindGroup resultBG =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, resultBuffer}});

    // Create resource table
    wgpu::ResourceTable table = MakeResourceTable(1);

    utils::BasicRenderPass renderPass = utils::CreateBasicRenderPass(device, 1, 1);

    auto draw = [&]() {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass.renderPassInfo);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, resultBG);
        pass.SetResourceTable(table);
        pass.Draw(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    };

    wgpu::BindingResource res;
    float expectedRed[4] = {1.0, 0.0, 0.0, 1.0};
    float expectedGreen[4] = {0.0, 1.0, 0.0, 1.0};

    // Add red texture and draw
    res = {.textureView = textureRed.CreateView()};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &res));
    draw();
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 0, 4);

    // Now test removing and adding the green texture in the same slot
    EXPECT_EQ(wgpu::Status::Success, table.Remove(0));
    WaitForAllOperations();
    res = {.textureView = textureGreen.CreateView()};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &res));
    draw();
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedGreen, resultBuffer, 0, 4);
}

// Test that adding and removing textures in the same slot between draws ensure that
// backends only see the effective diff (first one added to last one added).
TEST_P(ResourceTableTests, RemoveThenAddTextureMultipleInSameSlot) {
    // TODO(https://issues.chromium.org/issues/490066027): Fails on Mali G78
    DAWN_SUPPRESS_TEST_IF(IsAndroid() && IsARM());

    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<vec4f>;

        @vertex fn vs() -> @builtin(position) vec4f {
            return vec4f(0, 0, 0.5, 0.5);
        }

        @fragment fn fs() -> @location(0) vec4f {
            let t = getResource<texture_2d<f32>>(0);
            let s = getResource<sampler>(1);
            results[0] = textureSample(t, s, vec2f(0.5, 0.5));
            return vec4f(0);
        }
    )");

    // Create the pipeline.
    utils::ComboRenderPipelineDescriptor pDesc;
    pDesc.vertex.module = module;
    pDesc.cFragment.module = module;
    pDesc.cTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
    pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
    wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

    // Create textures
    wgpu::Texture textureRed = CreateColorTexture(utils::RGBA8::kRed);
    wgpu::Texture textureGreen = CreateColorTexture(utils::RGBA8::kGreen);
    wgpu::Texture textureBlue = CreateColorTexture(utils::RGBA8::kBlue);

    // Create the result buffer resource
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(float) * 4,  // 1 vec4fs
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
    wgpu::BindGroup resultBG =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, resultBuffer}});

    // Create resource table
    wgpu::ResourceTable table = MakeResourceTable(1);

    utils::BasicRenderPass renderPass = utils::CreateBasicRenderPass(device, 1, 1);

    auto draw = [&]() {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&renderPass.renderPassInfo);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, resultBG);
        pass.SetResourceTable(table);
        pass.Draw(1);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    };

    wgpu::BindingResource res;
    float expectedRed[4] = {1.0, 0.0, 0.0, 1.0};
    float expectedBlue[4] = {0.0, 0.0, 1.0, 1.0};

    // Add red texture and draw
    res = {.textureView = textureRed.CreateView()};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &res));
    draw();
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedRed, resultBuffer, 0, 4);

    // Remove then add green texture (this could be done in a loop with multiple textures)
    EXPECT_EQ(wgpu::Status::Success, table.Remove(0));
    WaitForAllOperations();
    res = {.textureView = textureGreen.CreateView()};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &res));

    // Now test removing and adding the blue texture in the same slot
    EXPECT_EQ(wgpu::Status::Success, table.Remove(0));
    WaitForAllOperations();
    res = {.textureView = textureBlue.CreateView()};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &res));
    draw();
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expectedBlue, resultBuffer, 0, 4);
}

// Check that zero-initialization of the resources happens implicitly
TEST_P(ResourceTableTests, ImplicitZeroInit) {
    // Create the pipeline reading back from the texture.
    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> result : u32;

        @compute @workgroup_size(1) fn readbackPixel() {
            let errorIfNotPresent = u32(!hasResource<texture_2d<u32>>(0));
            let tex = getResource<texture_2d<u32>>(0);
            let texel = textureLoad(tex, vec2u(0), 0).r;
            result = errorIfNotPresent + texel;
        }
    )");

    wgpu::ComputePipelineDescriptor csDesc = {.compute = {
                                                  .module = module,
                                              }};
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    // Create the test resource table.
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::TextureViewDescriptor vDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table =
        MakeResourceTable(1, {{0, {.textureView = tex.CreateView(&vDesc)}}});

    // Create the other test resources.
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);

    wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                              {
                                                  {0, resultBuffer},
                                              });

    // Check that the initial zero init happens implicitly.
    {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetBindGroup(0, bg);
        pass.SetPipeline(pipeline);
        pass.DispatchWorkgroups(1);
        pass.End();

        wgpu::CommandBuffer commands = encoder.Finish();
        device.GetQueue().Submit(1, &commands);

        EXPECT_BUFFER_U32_EQ(0, resultBuffer, 0);
    }

    // Use a render pass discard to mark the texture as uninitialized again. Use a LoadOp::Clear to
    // set some non-zero value in the texture which hopefully would tell us if the lazy clear didn't
    // happen.
    {
        wgpu::RenderPassColorAttachment attachment = {
            .view = tex.CreateView(),
            .loadOp = wgpu::LoadOp::Clear,
            .storeOp = wgpu::StoreOp::Discard,
            .clearValue = {.r = 1.0, .g = 0.0, .b = 0.0, .a = 0.0},
        };
        wgpu::RenderPassDescriptor rpDesc = {
            .colorAttachmentCount = 1,
            .colorAttachments = &attachment,
        };

        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rpDesc);
        pass.End();
        wgpu::CommandBuffer commands = encoder.Finish();
        device.GetQueue().Submit(1, &commands);
    }

    // Check that the zero init happens implicitly after a discard.
    {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetBindGroup(0, bg);
        pass.SetPipeline(pipeline);
        pass.DispatchWorkgroups(1);
        pass.End();

        wgpu::CommandBuffer commands = encoder.Finish();
        device.GetQueue().Submit(1, &commands);

        EXPECT_BUFFER_U32_EQ(0, resultBuffer, 0);
    }
}

// Check that a resource table slot can be updated only after all commands submitted prior to
// Remove are completed.
TEST_P(ResourceTableTests, UpdateAfterRemoveRequiresGPUIsFinished) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);
    wgpu::BindingResource resource{.textureView = tex.CreateView()};

    wgpu::ResourceTable table = MakeResourceTable(1);
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));

    // Removing while the table is still potentially in used by the GPU is an error. But immediately
    // after we know that the GPU is finished, it is valid.
    bool updateValid = false;
    DoSomeWorkInSubmit();
    queue.OnSubmittedWorkDone(
        wgpu::CallbackMode::AllowSpontaneous,
        [&](wgpu::QueueWorkDoneStatus, wgpu::StringView) { updateValid = true; });
    EXPECT_EQ(wgpu::Status::Success, table.Remove(0));

    if (updateValid) {
        EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));
        updateValid = false;
    } else {
        EXPECT_EQ(wgpu::Status::Error, table.Update(0, &resource));
    }

    WaitForAllOperations();

    if (updateValid) {
        EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));
    } else {
        EXPECT_EQ(wgpu::Status::Error, table.Update(0, &resource));
    }
}

// Check that a resource table slot can be updated only after all commands submitted prior to
// Remove are completed.
TEST_P(ResourceTableTests, UpdateAfterRemoveRequiresGPUIsFinished_ErrorBindGroup) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("skip_validation"));

    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);
    wgpu::BindingResource resource{.textureView = tex.CreateView()};

    // Make an error resource table.
    wgpu::RenderPassMaxDrawCount maxDraw;
    maxDraw.maxDrawCount = 1000;
    wgpu::ResourceTableDescriptor desc{
        .nextInChain = &maxDraw,
        .size = 1,
    };
    wgpu::ResourceTable table;
    ASSERT_DEVICE_ERROR(table = device.CreateResourceTable(&desc));

    {
        // Ignore all validation errors for this test as they are tested in other places, and we're
        // checking immediate validation returned as a wgpu::Status and supposed to be the same for
        // valid and invalid objects.
        utils::ScopedIgnoreValidationErrors ignoreErrors(device);

        EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));

        // Removing while the table is still potentially in used by the GPU is an error. But
        // immediately after we know that the GPU is finished, it is valid.
        bool updateValid = false;
        DoSomeWorkInSubmit();
        queue.OnSubmittedWorkDone(
            wgpu::CallbackMode::AllowSpontaneous,
            [&](wgpu::QueueWorkDoneStatus, wgpu::StringView) { updateValid = true; });
        EXPECT_EQ(wgpu::Status::Success, table.Remove(0));

        if (updateValid) {
            EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));
            updateValid = false;
        } else {
            EXPECT_EQ(wgpu::Status::Error, table.Update(0, &resource));
        }

        WaitForAllOperations();

        if (updateValid) {
            EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));
        } else {
            EXPECT_EQ(wgpu::Status::Error, table.Update(0, &resource));
        }
    }
}

// Check that Update and Insert make the new binding visible in the resource table.
TEST_P(ResourceTableTests, UpdateAndInsertMakeBindingVisible) {
    wgpu::ResourceTable table = MakeResourceTable(2);

    // Before we do anything, the table has no valid entries.
    TestHasU8BindingsAll(table, {{}, {}});

    // Update makes the entry visible.
    wgpu::BindingResource resource0 = {.textureView = MakeU8View(17)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource0));
    TestHasU8BindingsAll(table, {{17}, {}});

    // Insert makes the entry visible.
    wgpu::BindingResource resource1 = {.textureView = MakeU8View(42)};
    EXPECT_EQ(1u, table.Insert(&resource1));
    TestHasU8BindingsAll(table, {{17}, {42}});
}

// Check that Remove instantly makes the binding not visible, both for entries added with
// Update and Insert.
TEST_P(ResourceTableTests, RemoveMakeBindingInvalid) {
    // Fill a resource table with both Update and Insert.
    wgpu::ResourceTable table = MakeResourceTable(2);

    wgpu::BindingResource resource0 = {.textureView = MakeU8View(100)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource0));

    wgpu::BindingResource resource1 = {.textureView = MakeU8View(101)};
    EXPECT_EQ(1u, table.Insert(&resource1));

    // Before we remove bindings, they are all valid.
    TestHasU8BindingsAll(table, {{100}, {101}});

    // Remove immediately makes bindings invalid.
    EXPECT_EQ(wgpu::Status::Success, table.Remove(1));
    TestHasU8BindingsAll(table, {{100}, {}});
    EXPECT_EQ(wgpu::Status::Success, table.Remove(0));
    TestHasU8BindingsAll(table, {{}, {}});
}

// Check that removing a binding and adding a different one works.
TEST_P(ResourceTableTests, ReplaceBinding) {
    // Create the test resource table.
    wgpu::ResourceTable table = MakeResourceTable(1);
    wgpu::BindingResource resource = {.textureView = MakeU8View(19)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));

    // Test removing a binding that was previously there.
    TestHasU8BindingsAll(table, {{19}});
    EXPECT_EQ(wgpu::Status::Success, table.Remove(0));
    TestHasU8BindingsAll(table, {{}});

    /// Add it back a new entry, the shader should be seeing the updated entry.
    WaitForAllOperations();

    wgpu::BindingResource newResource = {.textureView = MakeU8View(23)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &newResource));
    TestHasU8BindingsAll(table, {{23}});
}

// Check that removing a binding and adding it back works.
TEST_P(ResourceTableTests, ReplaceWithSameBinding) {
    // Create the test resource table.
    wgpu::ResourceTable table = MakeResourceTable(1);
    wgpu::BindingResource resource = {.textureView = MakeU8View(19)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));

    // Test removing a binding that was previously there.
    TestHasU8BindingsAll(table, {{19}});
    EXPECT_EQ(wgpu::Status::Success, table.Remove(0));
    TestHasU8BindingsAll(table, {{}});

    /// Add it back a new entry, the shader should be seeing the updated entry.
    WaitForAllOperations();

    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));
    TestHasU8BindingsAll(table, {{19}});
}

// Check that setting multiple resource table, on per dispatch, on a single pass works.
TEST_P(ResourceTableTests, SingleComputePassMultipleResourceTables) {
    std::vector<wgpu::BindingResource> resources;

    wgpu::ResourceTable table0 = MakeResourceTable(2);
    resources.push_back(wgpu::BindingResource{.textureView = MakeU8View(17)});
    EXPECT_EQ(wgpu::Status::Success, table0.Update(0, &resources.back()));
    resources.push_back(wgpu::BindingResource{.textureView = MakeU8View(18)});
    EXPECT_EQ(wgpu::Status::Success, table0.Update(1, &resources.back()));

    wgpu::ResourceTable table1 = MakeResourceTable(3);
    resources.push_back(wgpu::BindingResource{.textureView = MakeU8View(27)});
    EXPECT_EQ(wgpu::Status::Success, table1.Update(0, &resources.back()));
    // Leave slot 1 empty
    resources.push_back(wgpu::BindingResource{.textureView = MakeU8View(29)});
    EXPECT_EQ(wgpu::Status::Success, table1.Update(2, &resources.back()));

    wgpu::ResourceTable table2 = MakeResourceTable(4);
    resources.push_back(wgpu::BindingResource{.textureView = MakeU8View(37)});
    EXPECT_EQ(wgpu::Status::Success, table2.Update(0, &resources.back()));
    resources.push_back(wgpu::BindingResource{.textureView = MakeU8View(38)});
    EXPECT_EQ(wgpu::Status::Success, table2.Update(1, &resources.back()));
    // Leave slot 2 empty
    resources.push_back(wgpu::BindingResource{.textureView = MakeU8View(40)});
    EXPECT_EQ(wgpu::Status::Success, table2.Update(3, &resources.back()));

    auto case0 = TableAndExpected(table0, {{17, 18}});
    auto case1 = TableAndExpected(table1, {{27, {}, 29}});
    auto case2 = TableAndExpected(table2, {{37, 38, {}, 40}});

    TestHasU8BindingsCompute({case0, case1, case2});
    TestHasU8BindingsCompute({case1, case0, case2});
    TestHasU8BindingsCompute({case2, case1, case0});
}

// Check that logic to dirty or reuse VkDescriptorSet takes into account the resource table in the
// Vulkan backend.
TEST_P(ResourceTableTests, SwitchUseResourceTableAndNot) {
    wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @vertex fn vs() -> @builtin(position) vec4f {
            return vec4f(0, 0, 0.5, 0.5);
        }

        @group(0) @binding(0) var<storage, read_write> results : array<u32>;
        var<immediate> resultIndex : u32;

        @fragment fn yes_resource_table() -> @location(0) vec4f {
            results[resultIndex] = 10 + u32(hasResource<texture_2d<f32>>(resultIndex));
            return vec4();
        }

        @fragment fn no_resource_table() -> @location(0) vec4f {
            results[resultIndex] = 42;
            return vec4();
        }
    )");

    wgpu::BindGroupLayout resultBGL = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Storage}});

    wgpu::RenderPipeline resourceTablePipeline;
    {
        utils::ComboRenderPipelineDescriptor desc;
        desc.layout = MakePipelineLayoutWithTable({resultBGL}, 4);
        desc.vertex.module = module;
        desc.cFragment.module = module;
        desc.cFragment.entryPoint = "yes_resource_table";
        desc.primitive.topology = wgpu::PrimitiveTopology::PointList;
        resourceTablePipeline = device.CreateRenderPipeline(&desc);
    }

    wgpu::RenderPipeline noResourceTablePipeline;
    {
        utils::ComboRenderPipelineDescriptor desc;
        desc.layout = utils::MakeBasicPipelineLayout(device, &resultBGL, 4);
        desc.vertex.module = module;
        desc.cFragment.module = module;
        desc.cFragment.entryPoint = "no_resource_table";
        desc.primitive.topology = wgpu::PrimitiveTopology::PointList;
        noResourceTablePipeline = device.CreateRenderPipeline(&desc);
    }

    // Create the result buffer resource.
    wgpu::BufferDescriptor bDesc = {
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 3,
    };
    wgpu::Buffer resultBuffer = device.CreateBuffer(&bDesc);
    wgpu::BindGroup resultBG = utils::MakeBindGroup(device, resultBGL, {{0, resultBuffer}});

    // Create and populate the resource table.
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTable table = MakeResourceTable(0);

    // Encode render commands that switch between the two pipelines. The resultBGL index in the
    // Vulkan backend will be pushed by 1 if the pipeline uses the resource table, so we check that
    // the invalidation of VkDescriptorSet inheritance works correctly.
    uint32_t resultIndex = 0;
    auto rp = utils::CreateBasicRenderPass(device, 1, 1);
    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rp.renderPassInfo);
    pass.SetResourceTable(table);
    pass.SetBindGroup(0, resultBG);

    // Start by not using the resource table.
    pass.SetPipeline(noResourceTablePipeline);
    pass.SetImmediates(0, &resultIndex, sizeof(resultIndex));
    pass.Draw(1);
    resultIndex++;

    pass.SetPipeline(resourceTablePipeline);
    pass.SetImmediates(0, &resultIndex, sizeof(resultIndex));
    pass.Draw(1);
    resultIndex++;

    // And back to not using it.
    pass.SetPipeline(noResourceTablePipeline);
    pass.SetImmediates(0, &resultIndex, sizeof(resultIndex));
    pass.Draw(1);
    resultIndex++;

    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_EQ(42, resultBuffer, 0);
    EXPECT_BUFFER_U32_EQ(10, resultBuffer, 4);
    EXPECT_BUFFER_U32_EQ(42, resultBuffer, 8);
}

// Check that Device::Destroy calls DestroyImpl on the ResourceTables
// Regression test for https://crbug.com/564921047
TEST_P(ResourceTableTests, DestroyDeviceThenResourceTable) {
    wgpu::ResourceTable table = MakeResourceTable(0);
    DestroyDevice();
    table.Destroy();
}

DAWN_INSTANTIATE_TEST(ResourceTableTests, D3D12Backend(), MetalBackend(), VulkanBackend());

// Test that a resource used in a bindful way outside of a usage scope will get correctly barriered
// the next time it is used in a resource table.
enum class BindlessReadKind {
    Compute,
    Render,
};
std::ostream& operator<<(std::ostream& os, BindlessReadKind read) {
    switch (read) {
        case BindlessReadKind::Compute:
            return (os << "Compute");
        case BindlessReadKind::Render:
            return (os << "Render");
    }
}

enum class BindfulWriteKind {
    Render,
    Copy,
    RenderStorage,
    ComputeStorage,
};
std::ostream& operator<<(std::ostream& os, BindfulWriteKind write) {
    switch (write) {
        case BindfulWriteKind::Render:
            return (os << "Render");
        case BindfulWriteKind::Copy:
            return (os << "Copy");
        case BindfulWriteKind::RenderStorage:
            return (os << "RenderStorage");
        case BindfulWriteKind::ComputeStorage:
            return (os << "ComputeStorage");
    }
}

DAWN_TEST_PARAM_STRUCT(BindfulInteractionParams, BindlessReadKind, BindfulWriteKind);

class ResourceTableBindfulInteractionTests : public DawnTestWithParams<BindfulInteractionParams> {
  protected:
    void SetUp() override {
        DawnTestWithParams<BindfulInteractionParams>::SetUp();
        DAWN_TEST_UNSUPPORTED_IF(
            !SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalSamplingResourceTable}));

        // Swiftshader doesn't support variable count descriptor sets used in draw operations. In
        // vk::DescriptorSet::ParseDescriptors it iterates over all the descriptors to prep various
        // things but iterates over the whole size defined in the vkDescriptorSetLayout instead of
        // taking into account the variable count.
        DAWN_SUPPRESS_TEST_IF(IsSwiftshader());
    }

    std::vector<wgpu::FeatureName> GetRequiredFeatures() override {
        if (SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalSamplingResourceTable})) {
            return {wgpu::FeatureName::ChromiumExperimentalSamplingResourceTable};
        }
        return {};
    }

    void DoTest(BindlessReadKind read, BindfulWriteKind write) {
        switch (read) {
            case BindlessReadKind::Compute:
                DoComputeTest(write);
                break;
            case BindlessReadKind::Render:
                DoRenderTest(write);
                break;
        }
    }

  private:
    // Makes the texture that we'll use for the test and put it in a single-entry ResourceTable.
    std::pair<wgpu::Texture, wgpu::ResourceTable> CreateTestTextureAndTable(BindfulWriteKind write,
                                                                            uint32_t initialValue) {
        // Create and initialize the texture.
        wgpu::TextureDescriptor tDesc = {
            .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst |
                     TextureUsageForWriteKind(write),
            .size = {1, 1},
            .format = wgpu::TextureFormat::R32Uint,
        };
        wgpu::Texture texture = device.CreateTexture(&tDesc);

        wgpu::TexelCopyTextureInfo srcInfo = utils::CreateTexelCopyTextureInfo(texture);
        wgpu::TexelCopyBufferLayout dstInfo = {};
        wgpu::Extent3D copySize = {1, 1, 1};
        queue.WriteTexture(&srcInfo, &initialValue, sizeof(initialValue), &dstInfo, &copySize);

        // Create and initialize the resource table.
        wgpu::ResourceTableDescriptor tableDesc;
        tableDesc.size = 1;
        wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);

        wgpu::TextureViewDescriptor vDesc = {.usage = wgpu::TextureUsage::TextureBinding};
        wgpu::BindingResource resource = {.textureView = texture.CreateView(&vDesc)};
        EXPECT_EQ(wgpu::Status::Success, table.Update(0, &resource));

        return {std::move(texture), std::move(table)};
    }

    void DoComputeTest(BindfulWriteKind write) {
        auto [texture, table] = CreateTestTextureAndTable(write, 0xBEEFu);

        // Pipeline that writes the getResource<>(0)'s content in the result buffer.
        wgpu::ComputePipelineDescriptor pDesc;
        pDesc.compute.module = utils::CreateShaderModule(device, R"(
            enable chromium_experimental_resource_table;

            @group(0) @binding(0) var<storage, read_write> result : u32;
            @compute @workgroup_size(1) fn main() {
                let tex = getResource<texture_2d<u32>>(0);
                result = textureLoad(tex, vec2(0), 0).x;
            }
        )");
        wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&pDesc);

        // The result storage buffer and BindGroup.
        wgpu::BufferDescriptor bDesc = {
            .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
            .size = sizeof(uint32_t) * 2,
        };
        wgpu::Buffer beefBuffer = device.CreateBuffer(&bDesc);
        wgpu::Buffer cafeBuffer = device.CreateBuffer(&bDesc);

        // Sample the texture bindlessly, write to it bindfully, then sample bindlessly again.
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();

        {
            wgpu::BindGroup resultBG =
                utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, beefBuffer}});

            wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
            pass.SetBindGroup(0, resultBG);
            pass.SetResourceTable(table);
            pass.SetPipeline(pipeline);

            pass.DispatchWorkgroups(1);
            pass.End();
        }

        EncodeBindfulWrite(encoder, texture, write, 0xCAFEu);

        {
            wgpu::BindGroup resultBG =
                utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, cafeBuffer}});

            wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
            pass.SetBindGroup(0, resultBG);
            pass.SetResourceTable(table);
            pass.SetPipeline(pipeline);

            pass.DispatchWorkgroups(1);
            pass.End();
        }

        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);

        // Check results
        EXPECT_BUFFER_U32_EQ(0xBEEFu, beefBuffer, 0);
        EXPECT_BUFFER_U32_EQ(0xCAFEu, cafeBuffer, 0);
    }

    void DoRenderTest(BindfulWriteKind write) {
        auto [texture, table] = CreateTestTextureAndTable(write, 0xBEEFu);

        // Pipeline that writes the getResource<>(0)'s content at an offset in a storage buffer.
        wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
            enable chromium_experimental_resource_table;

            @vertex fn vs() -> @builtin(position) vec4f {
                return vec4f(0, 0, 0.5, 0.5);
            }
            @fragment fn fs() -> @location(0) u32 {
                let tex = getResource<texture_2d<u32>>(0);
                return textureLoad(tex, vec2(0), 0).x;
            }
        )");

        utils::ComboRenderPipelineDescriptor pDesc;
        pDesc.vertex.module = module;
        pDesc.cFragment.module = module;
        pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
        pDesc.cTargets[0].format = wgpu::TextureFormat::R32Uint;
        wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

        // Sample the texture bindlessly, write to it bindfully, then sample bindlessly again.
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();

        wgpu::Texture beefTexture;
        {
            utils::BasicRenderPass rp =
                utils::CreateBasicRenderPass(device, 1, 1, wgpu::TextureFormat::R32Uint);
            beefTexture = rp.color;

            wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rp.renderPassInfo);
            pass.SetResourceTable(table);
            pass.SetPipeline(pipeline);
            pass.Draw(1);
            pass.End();
        }

        EncodeBindfulWrite(encoder, texture, write, 0xCAFEu);

        wgpu::Texture cafeTexture;
        {
            utils::BasicRenderPass rp =
                utils::CreateBasicRenderPass(device, 1, 1, wgpu::TextureFormat::R32Uint);
            cafeTexture = rp.color;

            wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rp.renderPassInfo);
            pass.SetResourceTable(table);
            pass.SetPipeline(pipeline);
            pass.Draw(1);
            pass.End();
        }

        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);

        // Check results
        EXPECT_PIXEL_U32_EQ(uint32_t{0xBEEF}, beefTexture, 0, 0);
        EXPECT_PIXEL_U32_EQ(uint32_t{0xCAFE}, cafeTexture, 0, 0);
    }

    wgpu::TextureUsage TextureUsageForWriteKind(BindfulWriteKind kind) {
        switch (kind) {
            case BindfulWriteKind::Render:
                return wgpu::TextureUsage::RenderAttachment;
            case BindfulWriteKind::Copy:
                return wgpu::TextureUsage::CopyDst;
            case BindfulWriteKind::ComputeStorage:
            case BindfulWriteKind::RenderStorage:
                return wgpu::TextureUsage::StorageBinding;
        }
    }

    void EncodeBindfulWrite(wgpu::CommandEncoder encoder,
                            wgpu::Texture texture,
                            BindfulWriteKind kind,
                            uint32_t value) {
        switch (kind) {
            case BindfulWriteKind::Render:
                EncodeBindfulRender(encoder, texture, value);
                break;
            case BindfulWriteKind::Copy:
                EncodeBindfulCopy(encoder, texture, value);
                break;
            case BindfulWriteKind::RenderStorage:
                EncodeBindfulRenderStorageWrite(encoder, texture, value);
                break;
            case BindfulWriteKind::ComputeStorage:
                EncodeBindfulComputeStorageWrite(encoder, texture, value);
                break;
        }
    }

    void EncodeBindfulRender(wgpu::CommandEncoder encoder, wgpu::Texture texture, uint32_t value) {
        wgpu::RenderPassColorAttachment attachment{
            .view = texture.CreateView(),
            .loadOp = wgpu::LoadOp::Clear,
            .storeOp = wgpu::StoreOp::Store,
            .clearValue = {.r = static_cast<double>(value)},
        };
        wgpu::RenderPassDescriptor passDesc{
            .colorAttachmentCount = 1,
            .colorAttachments = &attachment,
        };
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&passDesc);
        pass.End();
    }

    void EncodeBindfulCopy(wgpu::CommandEncoder encoder, wgpu::Texture texture, uint32_t value) {
        wgpu::Buffer srcBuffer =
            utils::CreateBufferFromData(device, wgpu::BufferUsage::CopySrc, {value});

        wgpu::TexelCopyTextureInfo dstInfo = {.texture = texture};
        wgpu::TexelCopyBufferInfo srcInfo = {.buffer = srcBuffer};
        wgpu::Extent3D copySize = {1, 1};
        encoder.CopyBufferToTexture(&srcInfo, &dstInfo, &copySize);
    }

    void EncodeBindfulRenderStorageWrite(wgpu::CommandEncoder encoder,
                                         wgpu::Texture texture,
                                         uint32_t value) {
        wgpu::ShaderModule module = utils::CreateShaderModule(device, R"(
            @vertex fn vs() -> @builtin(position) vec4f {
                return vec4f(0, 0, 0.5, 0.5);
            }
            @group(0) @binding(0) var dst : texture_storage_2d<r32uint, write>;
            var<immediate> value : u32;
            @fragment fn fs() -> @location(0) vec4f {
                textureStore(dst, vec2i(0, 0), vec4u(value, 0, 0, 0));
                return vec4f();
            }
        )");

        utils::ComboRenderPipelineDescriptor pDesc;
        pDesc.vertex.module = module;
        pDesc.cFragment.module = module;
        pDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
        wgpu::RenderPipeline pipeline = device.CreateRenderPipeline(&pDesc);

        wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                  {{0, texture.CreateView()}});

        auto rp = utils::CreateBasicRenderPass(device, 1, 1);
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rp.renderPassInfo);
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, bg);
        pass.SetImmediates(0, &value, sizeof(value));
        pass.Draw(1);
        pass.End();
    }

    void EncodeBindfulComputeStorageWrite(wgpu::CommandEncoder encoder,
                                          wgpu::Texture texture,
                                          uint32_t value) {
        wgpu::ComputePipelineDescriptor csDesc;
        csDesc.compute.module = utils::CreateShaderModule(device, R"(
            @group(0) @binding(0) var dst : texture_storage_2d<r32uint, write>;
            var<immediate> value : u32;
            @compute @workgroup_size(1) fn cs() {
                textureStore(dst, vec2i(0, 0), vec4u(value, 0, 0, 0));
            }
        )");
        wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

        wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                  {{0, texture.CreateView()}});

        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetPipeline(pipeline);
        pass.SetBindGroup(0, bg);
        pass.SetImmediates(0, &value, sizeof(value));
        pass.DispatchWorkgroups(1);
        pass.End();
    }
};

TEST_P(ResourceTableBindfulInteractionTests, Test) {
    DoTest(GetParam().mBindlessReadKind, GetParam().mBindfulWriteKind);
}

DAWN_INSTANTIATE_TEST_P(ResourceTableBindfulInteractionTests,
                        {D3D12Backend(), MetalBackend(), VulkanBackend()},
                        {BindlessReadKind::Render, BindlessReadKind::Compute},
                        {BindfulWriteKind::Render, BindfulWriteKind::Copy,
                         BindfulWriteKind::ComputeStorage, BindfulWriteKind::RenderStorage});

// TODO(479179409): Add tests for dynamic validation of filterability
//   - BGL has tex2d, shader has tex1d, swap in default tex1d
//   - BGL has sampler_comparison, shader has sampler, swap in sampler
//   - BGL has unfilterable texture and filtering sampler, swap sampler to non_filternig
//   - BGL has unfilterable texture, bind-less filtering sampler, swap texture
//   - bind-less unfilterable texture, BGL has filtering sampler, swap sampler

class HeterogeneousResourceTableTests : public DawnTest {
  protected:
    void SetUp() override {
        DawnTest::SetUp();
        DAWN_TEST_UNSUPPORTED_IF(
            !SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable}));
    }

    std::vector<wgpu::FeatureName> GetRequiredFeatures() override {
        std::vector<wgpu::FeatureName> features;
        if (SupportsFeatures(
                {wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable})) {
            features.push_back(wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
        }
        if (SupportsFeatures({wgpu::FeatureName::TextureFormatsTier1})) {
            features.push_back(wgpu::FeatureName::TextureFormatsTier1);
        }
        return features;
    }

    wgpu::TextureView CreateSampledView(const wgpu::Texture& tex) {
        wgpu::TextureViewDescriptor desc;
        desc.usage = wgpu::TextureUsage::TextureBinding;
        return tex.CreateView(&desc);
    }

    wgpu::TextureView CreateStorageView(const wgpu::Texture& tex) {
        wgpu::TextureViewDescriptor desc;
        desc.usage = wgpu::TextureUsage::StorageBinding;
        return tex.CreateView(&desc);
    }
};

// Test format-less getResource<texture_storage_2d<f32, write>> writing into RGBA16Float,
// RGB10A2Unorm, and RG11B10Ufloat textures and reading back on the GPU.
TEST_P(HeterogeneousResourceTableTests, FormatlessStorageWriteMultipleFormats) {
    const bool hasTier1 = device.HasFeature(wgpu::FeatureName::TextureFormatsTier1);

    auto MakeStorageTex = [&](wgpu::TextureFormat format) {
        wgpu::TextureDescriptor desc{
            .usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding |
                     wgpu::TextureUsage::CopySrc,
            .size = {2, 2},
            .format = format,
        };
        return device.CreateTexture(&desc);
    };

    wgpu::Texture texRGBA16F = MakeStorageTex(wgpu::TextureFormat::RGBA16Float);
    wgpu::Texture texRGB10A2 = hasTier1 ? MakeStorageTex(wgpu::TextureFormat::RGB10A2Unorm)
                                        : MakeStorageTex(wgpu::TextureFormat::RGBA16Float);
    wgpu::Texture texRG11B10 = hasTier1 ? MakeStorageTex(wgpu::TextureFormat::RG11B10Ufloat)
                                        : MakeStorageTex(wgpu::TextureFormat::RGBA16Float);

    wgpu::ResourceTableDescriptor tableDesc{.size = 6};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);

    wgpu::BindingResource r0{.textureView = CreateStorageView(texRGBA16F)};
    wgpu::BindingResource r1{.textureView = CreateStorageView(texRGB10A2)};
    wgpu::BindingResource r2{.textureView = CreateStorageView(texRG11B10)};
    wgpu::BindingResource r3{.textureView = CreateSampledView(texRGBA16F)};
    wgpu::BindingResource r4{.textureView = CreateSampledView(texRGB10A2)};
    wgpu::BindingResource r5{.textureView = CreateSampledView(texRG11B10)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &r0));
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &r1));
    EXPECT_EQ(wgpu::Status::Success, table.Update(2, &r2));
    EXPECT_EQ(wgpu::Status::Success, table.Update(3, &r3));
    EXPECT_EQ(wgpu::Status::Success, table.Update(4, &r4));
    EXPECT_EQ(wgpu::Status::Success, table.Update(5, &r5));

    table.SetResourceUsage(texRGBA16F, wgpu::ResourceTableUsage::Writable);
    table.SetResourceUsage(texRGB10A2, wgpu::ResourceTableUsage::Writable);
    table.SetResourceUsage(texRG11B10, wgpu::ResourceTableUsage::Writable);

    wgpu::ComputePipelineDescriptor writeDesc;
    writeDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @compute @workgroup_size(1) fn main() {
            let t0 = getResource<texture_storage_2d<f32, write>>(0);
            let t1 = getResource<texture_storage_2d<f32, write>>(1);
            let t2 = getResource<texture_storage_2d<f32, write>>(2);
            textureStore(t0, vec2i(1, 0), vec4f(0.5, 1.0, 0.25, 1.0));
            textureStore(t1, vec2i(0, 1), vec4f(1.0, 0.0, 1.0, 1.0));
            textureStore(t2, vec2i(1, 1), vec4f(2.0, 0.5, 4.0, 1.0));
        }
    )");
    wgpu::ComputePipeline writePipeline = device.CreateComputePipeline(&writeDesc);

    wgpu::ComputePipelineDescriptor readDesc;
    readDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> outVals : array<vec4f, 3>;

        @compute @workgroup_size(1) fn main() {
            let t0 = getResource<texture_2d<f32>>(3);
            let t1 = getResource<texture_2d<f32>>(4);
            let t2 = getResource<texture_2d<f32>>(5);
            outVals[0] = textureLoad(t0, vec2i(1, 0), 0);
            outVals[1] = textureLoad(t1, vec2i(0, 1), 0);
            outVals[2] = textureLoad(t2, vec2i(1, 1), 0);
        }
    )");
    wgpu::ComputePipeline readPipeline = device.CreateComputePipeline(&readDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(float) * 12,
    };
    wgpu::Buffer outBuffer = device.CreateBuffer(&outDesc);
    wgpu::BindGroup readBG =
        utils::MakeBindGroup(device, readPipeline.GetBindGroupLayout(0), {{0, outBuffer}});

    wgpu::BufferDescriptor rawReadbackDesc{
        .usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc,
        .size = 256,
    };
    wgpu::Buffer rawRGBA16F = device.CreateBuffer(&rawReadbackDesc);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(writePipeline);
        pass.DispatchWorkgroups(1);
        pass.End();
    }

    encoder.SetResourceUsage(table, texRGBA16F, wgpu::ResourceTableUsage::ReadOnly);
    encoder.SetResourceUsage(table, texRGB10A2, wgpu::ResourceTableUsage::ReadOnly);
    encoder.SetResourceUsage(table, texRG11B10, wgpu::ResourceTableUsage::ReadOnly);

    {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(readPipeline);
        pass.SetBindGroup(0, readBG);
        pass.DispatchWorkgroups(1);
        pass.End();
    }

    {
        wgpu::TexelCopyTextureInfo src = utils::CreateTexelCopyTextureInfo(texRGBA16F, 0, {1, 0, 0});
        wgpu::TexelCopyBufferInfo dst = utils::CreateTexelCopyBufferInfo(rawRGBA16F, 0, 256);
        wgpu::Extent3D extent = {1, 1, 1};
        encoder.CopyTextureToBuffer(&src, &dst, &extent);
    }

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<float, 12> expected = {
        0.5f, 1.0f, 0.25f, 1.0f,  // RGBA16Float
        1.0f, 0.0f, 1.0f,  1.0f,  // RGB10A2Unorm
        2.0f, 0.5f, 4.0f,  1.0f,  // RG11B10Ufloat
    };
    EXPECT_BUFFER_FLOAT_RANGE_EQ(expected.data(), outBuffer, 0, expected.size());

    // Verify raw fp16 bits in RGBA16Float at (1, 0): 0.5=0x3800, 1.0=0x3C00, 0.25=0x3400, 1.0=0x3C00.
    const std::array<uint16_t, 4> expectedFp16 = {0x3800, 0x3C00, 0x3400, 0x3C00};
    EXPECT_BUFFER_U16_RANGE_EQ(expectedFp16.data(), rawRGBA16F, 0, expectedFp16.size());
}

// Test getResource<texture_storage_2d<u32, read_write>> read-modify-write and textureDimensions.
TEST_P(HeterogeneousResourceTableTests, StorageReadWriteAndDimensions) {
    constexpr uint32_t kWidth = 4;
    constexpr uint32_t kHeight = 2;

    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::CopyDst |
                 wgpu::TextureUsage::CopySrc,
        .size = {kWidth, kHeight},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    const uint32_t rowU32s = kTextureBytesPerRowAlignment / sizeof(uint32_t);
    std::vector<uint32_t> initData(rowU32s * kHeight, 0u);
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            initData[y * rowU32s + x] = (y * kWidth + x + 1u) * 10u;
        }
    }
    wgpu::TexelCopyTextureInfo dstInfo = utils::CreateTexelCopyTextureInfo(tex);
    wgpu::TexelCopyBufferLayout srcLayout = {.bytesPerRow = kTextureBytesPerRowAlignment};
    wgpu::Extent3D writeSize = {kWidth, kHeight, 1};
    queue.WriteTexture(&dstInfo, initData.data(), initData.size() * sizeof(uint32_t), &srcLayout,
                       &writeSize);

    wgpu::ResourceTableDescriptor tableDesc{.size = 1};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource res{.textureView = CreateStorageView(tex)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &res));
    table.SetResourceUsage(tex, wgpu::ResourceTableUsage::Writable);

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> info : array<u32, 4>;

        @compute @workgroup_size(4, 2)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let t = getResource<texture_storage_2d<u32, read_write>>(0);
            let dims = textureDimensions(t);
            if (gid.x == 0u && gid.y == 0u) {
                info[0] = dims.x;
                info[1] = dims.y;
                info[2] = u32(hasResource<texture_storage_2d<u32, read_write>>(0));
                info[3] = u32(hasResource<texture_storage_2d<u32, write>>(0));
            }
            if (gid.x < dims.x && gid.y < dims.y) {
                let prev = textureLoad(t, vec2i(gid.xy)).x;
                textureStore(t, vec2i(gid.xy), vec4u(prev + 100u + gid.x + gid.y * 10u, 0u, 0u, 0u));
            }
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    wgpu::BufferDescriptor infoDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 4,
    };
    wgpu::Buffer infoBuffer = device.CreateBuffer(&infoDesc);
    wgpu::BindGroup bg =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, infoBuffer}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);
    pass.DispatchWorkgroups(1);
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 4> expectedInfo = {kWidth, kHeight, 1u, 1u};
    EXPECT_BUFFER_U32_RANGE_EQ(expectedInfo.data(), infoBuffer, 0, expectedInfo.size());

    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            uint32_t expectedVal = (y * kWidth + x + 1u) * 10u + 100u + x + y * 10u;
            EXPECT_PIXEL_U32_EQ(expectedVal, tex, x, y);
        }
    }
}

// Test out-of-bounds and type-mismatch storage texture accesses fall back safely to default
// dummy storage textures without GPU hang, corruption, or validation errors.
TEST_P(HeterogeneousResourceTableTests, OutOfBoundsAndTypeMismatchSafeDummyWrite) {
    wgpu::TextureDescriptor f32Desc{
        .usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::CopySrc,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Float,
    };
    wgpu::Texture texF32 = device.CreateTexture(&f32Desc);

    wgpu::TextureDescriptor rgbaDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst |
                 wgpu::TextureUsage::CopySrc,
        .size = {1, 1},
        .format = wgpu::TextureFormat::RGBA8Unorm,
    };
    wgpu::Texture texRGBA = device.CreateTexture(&rgbaDesc);
    const utils::RGBA8 kSentinel(12, 34, 56, 78);
    {
        wgpu::TexelCopyTextureInfo dst = utils::CreateTexelCopyTextureInfo(texRGBA);
        wgpu::TexelCopyBufferLayout layout = {};
        wgpu::Extent3D size = {1, 1, 1};
        queue.WriteTexture(&dst, &kSentinel, sizeof(kSentinel), &layout, &size);
    }

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource r0{.textureView = CreateStorageView(texF32)};
    wgpu::BindingResource r1{.textureView = CreateSampledView(texRGBA)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &r0));
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &r1));
    table.SetResourceUsage(texF32, wgpu::ResourceTableUsage::Writable);

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> flags : array<u32, 6>;

        @compute @workgroup_size(1) fn main() {
            flags[0] = u32(hasResource<texture_storage_2d<f32, write>>(0));
            flags[1] = u32(hasResource<texture_storage_2d<u32, write>>(0));
            flags[2] = u32(hasResource<texture_storage_2d<f32, write>>(1));
            flags[3] = u32(hasResource<texture_storage_2d<f32, write>>(99));
            flags[4] = u32(hasResource<texture_storage_2d<f32, read_write>>(99));
            flags[5] = u32(hasResource<texture_2d<f32>>(1));

            // Type-mismatched and out-of-bounds writes must safely target default dummy storage.
            textureStore(getResource<texture_storage_2d<u32, write>>(0), vec2i(0, 0), vec4u(123u));
            textureStore(getResource<texture_storage_2d<f32, write>>(1), vec2i(0, 0), vec4f(9.0));
            textureStore(getResource<texture_storage_2d<f32, write>>(99), vec2i(0, 0), vec4f(7.0));
            textureStore(getResource<texture_storage_2d<f32, read_write>>(99), vec2i(0, 0), vec4f(5.0));

            // Valid write to slot 0.
            textureStore(getResource<texture_storage_2d<f32, write>>(0), vec2i(0, 0), vec4f(42.0, 0.0, 0.0, 0.0));
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    wgpu::BufferDescriptor flagsDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 6,
    };
    wgpu::Buffer flagsBuffer = device.CreateBuffer(&flagsDesc);
    wgpu::BindGroup bg =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, flagsBuffer}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);
    pass.DispatchWorkgroups(1);
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 6> expectedFlags = {1u, 0u, 0u, 0u, 0u, 1u};
    EXPECT_BUFFER_U32_RANGE_EQ(expectedFlags.data(), flagsBuffer, 0, expectedFlags.size());
    EXPECT_PIXEL_FLOAT_EQ(42.0f, texF32, 0, 0);
    EXPECT_PIXEL_RGBA8_EQ(kSentinel, texRGBA, 0, 0);
}

// Test SetResourceUsage(None / ReadOnly / Writable / ReadWrite) transitions (including before
// dispatch 0 and between dispatches inside a compute pass), RenderPass attachment auto-hiding,
// and ComputePass ReadWrite reading one storage-capable texture's sampled slot while writing
// another's storage slot.
TEST_P(HeterogeneousResourceTableTests, SetResourceUsageTransitionsAndRenderPassAutoHiding) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding |
                 wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopyDst |
                 wgpu::TextureUsage::CopySrc,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture texA = device.CreateTexture(&tDesc);
    wgpu::Texture texB = device.CreateTexture(&tDesc);

    auto InitU32Tex = [&](const wgpu::Texture& tex, uint32_t value) {
        wgpu::TexelCopyTextureInfo dst = utils::CreateTexelCopyTextureInfo(tex);
        wgpu::TexelCopyBufferLayout layout = {};
        wgpu::Extent3D size = {1, 1, 1};
        queue.WriteTexture(&dst, &value, sizeof(value), &layout, &size);
    };
    InitU32Tex(texA, 11u);
    InitU32Tex(texB, 22u);

    wgpu::ResourceTableDescriptor tableDesc{.size = 4};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource r0{.textureView = CreateSampledView(texA)};
    wgpu::BindingResource r1{.textureView = CreateStorageView(texA)};
    wgpu::BindingResource r2{.textureView = CreateSampledView(texB)};
    wgpu::BindingResource r3{.textureView = CreateStorageView(texB)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &r0));
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &r1));
    EXPECT_EQ(wgpu::Status::Success, table.Update(2, &r2));
    EXPECT_EQ(wgpu::Status::Success, table.Update(3, &r3));

    // Step A pipeline: records visibility bits at immediate offset and optionally writes/copies.
    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> results : array<u32>;
        var<immediate> mode : u32;

        @compute @workgroup_size(1) fn main() {
            let base = mode * 4u;
            results[base + 0u] = u32(hasResource<texture_2d<u32>>(0));
            results[base + 1u] = u32(hasResource<texture_storage_2d<u32, read_write>>(1));
            results[base + 2u] = u32(hasResource<texture_2d<u32>>(2));
            results[base + 3u] = u32(hasResource<texture_storage_2d<u32, read_write>>(3));

            if (mode == 2u) {
                // texA is Writable: write 33u to texA storage slot 1.
                let dstA = getResource<texture_storage_2d<u32, write>>(1);
                textureStore(dstA, vec2i(0, 0), vec4u(33u, 0u, 0u, 0u));
            } else if (mode == 3u) {
                // Both texA and texB are WritableUnsynchronized: read texA storage slot 1 and
                // write texB storage slot 3.
                let srcA = getResource<texture_storage_2d<u32, read_write>>(1);
                let dstB = getResource<texture_storage_2d<u32, write>>(3);
                let v = textureLoad(srcA, vec2i(0, 0)).x;
                textureStore(dstB, vec2i(0, 0), vec4u(v + 100u, 0u, 0u, 0u));
            } else if (mode == 4u) {
                // After RenderPass cleared texB to 77u, read texB via storage slot 3.
                let srcB = getResource<texture_storage_2d<u32, read_write>>(3);
                results[base + 3u] = textureLoad(srcB, vec2i(0, 0)).x;
            }
        }
    )");
    wgpu::ComputePipeline csPipeline = device.CreateComputePipeline(&csDesc);

    // Step B render pipeline: renders into texB (clearing to 77u) while inspecting ResourceTable.
    wgpu::ShaderModule renderModule = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @vertex fn vs() -> @builtin(position) vec4f {
            return vec4f(0.0, 0.0, 0.5, 1.0);
        }

        @group(0) @binding(0) var<storage, read_write> renderOut : array<u32, 3>;

        @fragment fn fs() -> @location(0) u32 {
            renderOut[0] = u32(hasResource<texture_2d<u32>>(0));
            renderOut[1] = u32(hasResource<texture_2d<u32>>(2));
            renderOut[2] = textureLoad(getResource<texture_2d<u32>>(0), vec2i(0, 0), 0).x;
            return 77u;
        }
    )");
    utils::ComboRenderPipelineDescriptor rpDesc;
    rpDesc.vertex.module = renderModule;
    rpDesc.cFragment.module = renderModule;
    rpDesc.cFragment.targetCount = 1;
    rpDesc.cTargets[0].format = wgpu::TextureFormat::R32Uint;
    rpDesc.primitive.topology = wgpu::PrimitiveTopology::PointList;
    wgpu::RenderPipeline renderPipeline = device.CreateRenderPipeline(&rpDesc);

    wgpu::BufferDescriptor resultsDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 20,
    };
    wgpu::Buffer resultsBuffer = device.CreateBuffer(&resultsDesc);
    wgpu::BindGroup csBG =
        utils::MakeBindGroup(device, csPipeline.GetBindGroupLayout(0), {{0, resultsBuffer}});

    wgpu::BufferDescriptor renderOutDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 3,
    };
    wgpu::Buffer renderOutBuffer = device.CreateBuffer(&renderOutDesc);
    wgpu::BindGroup rpBG =
        utils::MakeBindGroup(device, renderPipeline.GetBindGroupLayout(0), {{0, renderOutBuffer}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(csPipeline);
        pass.SetBindGroup(0, csBG);

        // Dispatch 0: SetResourceUsage BEFORE dispatch 0 -> texA = None (texB remains ReadOnly).
        pass.SetResourceUsage(table, texA, wgpu::ResourceTableUsage::None);
        uint32_t mode = 0u;
        pass.SetImmediates(0, &mode, sizeof(mode));
        pass.DispatchWorkgroups(1);

        // Dispatch 1: texA = ReadOnly.
        pass.SetResourceUsage(table, texA, wgpu::ResourceTableUsage::ReadOnly);
        mode = 1u;
        pass.SetImmediates(0, &mode, sizeof(mode));
        pass.DispatchWorkgroups(1);

        // Dispatch 2: texA = Writable (writes 33u into texA).
        pass.SetResourceUsage(table, texA, wgpu::ResourceTableUsage::Writable);
        mode = 2u;
        pass.SetImmediates(0, &mode, sizeof(mode));
        pass.DispatchWorkgroups(1);

        // Dispatch 3: texA = WritableUnsynchronized, texB = WritableUnsynchronized
        // (reads texA=33u from storage slot 1 after MemoryBarrier, writes texB=133u).
        pass.SetResourceUsage(table, texA, wgpu::ResourceTableUsage::WritableUnsynchronized);
        pass.SetResourceUsage(table, texB, wgpu::ResourceTableUsage::WritableUnsynchronized);
        pass.MemoryBarrier();
        mode = 3u;
        pass.SetImmediates(0, &mode, sizeof(mode));
        pass.DispatchWorkgroups(1);

        pass.End();
    }

    // Verify texB got 133u before RenderPass overwrites it.
    wgpu::BufferDescriptor midTexBDesc{
        .usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc,
        .size = 256,
    };
    wgpu::Buffer midTexB = device.CreateBuffer(&midTexBDesc);
    {
        wgpu::TexelCopyTextureInfo src = utils::CreateTexelCopyTextureInfo(texB);
        wgpu::TexelCopyBufferInfo dst = utils::CreateTexelCopyBufferInfo(midTexB, 0, 256);
        wgpu::Extent3D extent = {1, 1, 1};
        encoder.CopyTextureToBuffer(&src, &dst, &extent);
    }

    // Step B: CommandEncoder::SetResourceUsage + RenderPass attachment auto-hiding on texB.
    encoder.SetResourceUsage(table, texA, wgpu::ResourceTableUsage::ReadOnly);
    {
        wgpu::RenderPassColorAttachment colorAttachment{
            .view = texB.CreateView(),
            .loadOp = wgpu::LoadOp::Clear,
            .storeOp = wgpu::StoreOp::Store,
            .clearValue = {.r = 0.0, .g = 0.0, .b = 0.0, .a = 0.0},
        };
        wgpu::RenderPassDescriptor rpInfo{
            .colorAttachmentCount = 1,
            .colorAttachments = &colorAttachment,
        };
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rpInfo);
        pass.SetResourceTable(table);
        pass.SetPipeline(renderPipeline);
        pass.SetBindGroup(0, rpBG);
        pass.Draw(1);
        pass.End();
    }

    // Step C: After RenderPass, texB (still ReadWrite) must be unhidden and read back 77u.
    {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(csPipeline);
        pass.SetBindGroup(0, csBG);
        uint32_t mode = 4u;
        pass.SetImmediates(0, &mode, sizeof(mode));
        pass.DispatchWorkgroups(1);
        pass.End();
    }

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 20> expectedResults = {
        0u, 0u, 1u, 0u,   // mode 0: texA=None, texB=ReadOnly
        1u, 0u, 1u, 0u,   // mode 1: texA=ReadOnly, texB=ReadOnly
        0u, 1u, 1u, 0u,   // mode 2: texA=Writable, texB=ReadOnly
        0u, 1u, 0u, 1u,   // mode 3: texA=WritableUnsynchronized, texB=WritableUnsynchronized
        1u, 0u, 0u, 77u,  // mode 4: texA=ReadOnly, texB=WritableUnsynchronized (unhidden -> 77u)
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expectedResults.data(), resultsBuffer, 0, expectedResults.size());
    EXPECT_BUFFER_U32_EQ(133u, midTexB, 0);

    const std::array<uint32_t, 3> expectedRenderOut = {1u, 0u, 33u};
    EXPECT_BUFFER_U32_RANGE_EQ(expectedRenderOut.data(), renderOutBuffer, 0,
                               expectedRenderOut.size());
    EXPECT_PIXEL_U32_EQ(33u, texA, 0, 0);
    EXPECT_PIXEL_U32_EQ(77u, texB, 0, 0);
}

// Test ResourceTable alongside multiple bind groups when rebinding later bind groups.
TEST_P(HeterogeneousResourceTableTests, MultipleBindGroupsRebindWithResourceTable) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);
    uint32_t texVal = 7u;
    wgpu::TexelCopyTextureInfo dstInfo = utils::CreateTexelCopyTextureInfo(tex);
    wgpu::TexelCopyBufferLayout layout = {};
    wgpu::Extent3D size = {1, 1, 1};
    queue.WriteTexture(&dstInfo, &texVal, sizeof(texVal), &layout, &size);

    wgpu::ResourceTableDescriptor tableDesc{.size = 1};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource res{.textureView = CreateSampledView(tex)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &res));

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read> bufA : u32;
        @group(1) @binding(0) var<storage, read> bufB : u32;
        @group(2) @binding(0) var<storage, read_write> outBuf : u32;

        @compute @workgroup_size(1) fn main() {
            let t = getResource<texture_2d<u32>>(0);
            outBuf = bufA + bufB + textureLoad(t, vec2i(0, 0), 0).x;
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    wgpu::Buffer bufA =
        utils::CreateBufferFromData(device, wgpu::BufferUsage::Storage, {uint32_t{1000u}});
    wgpu::Buffer bufB1 =
        utils::CreateBufferFromData(device, wgpu::BufferUsage::Storage, {uint32_t{1u}});
    wgpu::Buffer bufB2 =
        utils::CreateBufferFromData(device, wgpu::BufferUsage::Storage, {uint32_t{2u}});
    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer out1 = device.CreateBuffer(&outDesc);
    wgpu::Buffer out2 = device.CreateBuffer(&outDesc);

    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, bufA}});
    wgpu::BindGroup bg1a =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(1), {{0, bufB1}});
    wgpu::BindGroup bg1b =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(1), {{0, bufB2}});
    wgpu::BindGroup bg2a =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(2), {{0, out1}});
    wgpu::BindGroup bg2b =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(2), {{0, out2}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg0);
    pass.SetBindGroup(1, bg1a);
    pass.SetBindGroup(2, bg2a);
    pass.DispatchWorkgroups(1);

    // Rebind only @group(1) and @group(2); @group(0) must stay intact.
    pass.SetBindGroup(1, bg1b);
    pass.SetBindGroup(2, bg2b);
    pass.DispatchWorkgroups(1);
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_EQ(1008u, out1, 0);
    EXPECT_BUFFER_U32_EQ(1009u, out2, 0);
}

// Test storage_buffer<read> and storage_buffer<read_write> bufferLoad/2/4, bufferStore/2/4,
// bufferLength, 4-byte aligned (non-16B) vector offsets, and non-zero binding offset/subrange.
TEST_P(HeterogeneousResourceTableTests, StorageBufferLoadStoreLengthAndSubrange) {
    std::array<uint32_t, 16> srcData{};
    for (uint32_t i = 0; i < 16; ++i) {
        srcData[i] = 10u + i;
    }
    wgpu::Buffer srcBuf = utils::CreateBufferFromData(
        device, srcData.data(), sizeof(srcData),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);

    wgpu::BufferDescriptor dstDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 64,
    };
    wgpu::Buffer dstBuf = device.CreateBuffer(&dstDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 4};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource r0{.buffer = srcBuf};  // whole 64B: [10..25]
    wgpu::BindingResource r1{.buffer = srcBuf, .offset = 8, .size = 32};  // subrange 32B: [12..19]
    wgpu::BindingResource r2{.buffer = dstBuf};                           // whole 64B
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &r0));
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &r1));
    EXPECT_EQ(wgpu::Status::Success, table.Update(2, &r2));
    table.SetBufferUsage(dstBuf, wgpu::ResourceTableUsage::Writable);

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @compute @workgroup_size(1) fn main() {
            let full_ro : storage_buffer<read> = getResource<storage_buffer<read>>(0u);
            let sub_ro : storage_buffer<read> = getResource<storage_buffer<read>>(1u);
            let dst : storage_buffer<read_write> = getResource<storage_buffer<read_write>>(2u);

            let v0 = bufferLoad(sub_ro, 0u);          // 12
            let v2 = bufferLoad2(sub_ro, 4u);         // (13, 14) at non-8B offset
            let v4 = bufferLoad4(sub_ro, 12u);        // (15, 16, 17, 18) at non-16B offset
            let vLast = bufferLoad(sub_ro, 28u);      // 19

            bufferStore(dst, 0u, v0);                 // dst[0] = 12
            bufferStore2(dst, 4u, v2);                // dst[1..2] = 13, 14 (non-8B offset)
            bufferStore4(dst, 12u, v4);               // dst[3..6] = 15, 16, 17, 18 (non-16B offset)
            bufferStore(dst, 28u, vLast);             // dst[7] = 19
            bufferStore(dst, 32u, bufferLength(full_ro));  // dst[8] = 64
            bufferStore(dst, 36u, bufferLength(sub_ro));   // dst[9] = 32
            bufferStore(dst, 40u, bufferLength(dst));      // dst[10] = 64
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetPipeline(pipeline);
    pass.DispatchWorkgroups(1);
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 11> expected = {12u, 13u, 14u, 15u, 16u, 17u,
                                               18u, 19u, 64u, 32u, 64u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), dstBuf, 0, expected.size());
}

// Test ConvertsFrom (storage_buffer<read> accepts ReadOnly, Writable, and WritableUnsynchronized;
// storage_buffer<read_write> accepts only Writable and WritableUnsynchronized) and SetBufferUsage.
TEST_P(HeterogeneousResourceTableTests, StorageBufferConvertsFromAndUsageTransitions) {
    const std::array<uint32_t, 4> initA = {111u, 222u, 333u, 444u};
    wgpu::Buffer bufA = utils::CreateBufferFromData(
        device, initA.data(), sizeof(initA),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);
    wgpu::BufferDescriptor bufBDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 16,
    };
    wgpu::Buffer bufB = device.CreateBuffer(&bufBDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 16,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource rA{.buffer = bufA};
    wgpu::BindingResource rB{.buffer = bufB};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &rA));
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &rB));

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> outData : array<u32, 16>;
        var<immediate> mode : u32;

        @compute @workgroup_size(1) fn main() {
            let base = mode * 4u;
            outData[base + 0u] = u32(hasResource<storage_buffer<read>>(0u));
            outData[base + 1u] = u32(hasResource<storage_buffer<read_write>>(0u));
            outData[base + 2u] = u32(hasResource<storage_buffer<read>>(1u));
            outData[base + 3u] = u32(hasResource<storage_buffer<read_write>>(1u));

            if (mode == 0u) {
                // bufA is ReadOnly: read_write store must target default buffer, NOT bufA!
                bufferStore(getResource<storage_buffer<read_write>>(0u), 0u, 999u);
            } else if (mode == 1u) {
                // bufA is Writable, bufB is WritableUnsynchronized.
                let a_rw = getResource<storage_buffer<read_write>>(0u);
                let b_rw = getResource<storage_buffer<read_write>>(1u);
                let oldA = bufferLoad(a_rw, 0u);
                bufferStore(a_rw, 0u, oldA + 444u);  // 555
                bufferStore(b_rw, 0u, 777u);
            } else if (mode == 2u) {
                // Both bufA and bufB are WritableUnsynchronized: read BOTH via storage_buffer<read>!
                let a_ro = getResource<storage_buffer<read>>(0u);
                let b_ro = getResource<storage_buffer<read>>(1u);
                outData[base + 3u] = bufferLoad(a_ro, 0u) + bufferLoad(b_ro, 0u);  // 1332
            }
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);
    wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, outBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);

    // Mode 0: both ReadOnly (default).
    uint32_t mode = 0u;
    pass.SetImmediates(0, &mode, sizeof(mode));
    pass.DispatchWorkgroups(1);

    // Mode 1: bufA = Writable, bufB = WritableUnsynchronized.
    pass.SetBufferUsage(table, bufA, wgpu::ResourceTableUsage::Writable);
    pass.SetBufferUsage(table, bufB, wgpu::ResourceTableUsage::WritableUnsynchronized);
    mode = 1u;
    pass.SetImmediates(0, &mode, sizeof(mode));
    pass.DispatchWorkgroups(1);

    // Mode 2: toggle bufA Writable -> WritableUnsynchronized + MemoryBarrier, read via <read>.
    pass.SetBufferUsage(table, bufA, wgpu::ResourceTableUsage::WritableUnsynchronized);
    pass.MemoryBarrier();
    mode = 2u;
    pass.SetImmediates(0, &mode, sizeof(mode));
    pass.DispatchWorkgroups(1);

    // Mode 3: bufA = None, bufB = ReadOnly.
    pass.SetBufferUsage(table, bufA, wgpu::ResourceTableUsage::None);
    pass.SetBufferUsage(table, bufB, wgpu::ResourceTableUsage::ReadOnly);
    mode = 3u;
    pass.SetImmediates(0, &mode, sizeof(mode));
    pass.DispatchWorkgroups(1);

    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 16> expectedOut = {
        1u, 0u, 1u, 0u,     // mode 0: ReadOnly, ReadOnly
        1u, 1u, 1u, 1u,     // mode 1: Writable, WritableUnsynchronized (ConvertsFrom!)
        1u, 1u, 1u, 1332u,  // mode 2: both WritableUnsynchronized, read via storage_buffer<read>
        0u, 0u, 1u, 0u,     // mode 3: None, ReadOnly
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expectedOut.data(), outBuf, 0, expectedOut.size());
    EXPECT_BUFFER_U32_EQ(555u, bufA, 0);
    EXPECT_BUFFER_U32_EQ(777u, bufB, 0);
}

// Test out-of-bounds slot/offset clamping, uint32 wraparound safety, and default read/rw isolation.
TEST_P(HeterogeneousResourceTableTests, StorageBufferOutOfBoundsClampingAndDefaultIsolation) {
    const std::array<uint32_t, 4> initVals = {0x11u, 0x22u, 0x33u, 0x44u};
    wgpu::Buffer buf = utils::CreateBufferFromData(
        device, initVals.data(), sizeof(initVals),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 16,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource r0{.buffer = buf};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &r0));
    table.SetBufferUsage(buf, wgpu::ResourceTableUsage::WritableUnsynchronized);

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> outData : array<u32, 16>;

        @compute @workgroup_size(1) fn main() {
            // Write to invalid slot's read_write default buffer; read-only default must stay 0!
            let bad_rw = getResource<storage_buffer<read_write>>(99u);
            bufferStore(bad_rw, 0u, 0xDEADBEEFu);
            let bad_ro = getResource<storage_buffer<read>>(99u);
            outData[0] = bufferLoad(bad_ro, 0u);
            outData[1] = bufferLength(bad_ro);

            // Empty slot 1 must report false and read 0.
            let empty_ro = getResource<storage_buffer<read>>(1u);
            outData[2] = u32(hasResource<storage_buffer<read>>(1u));
            outData[3] = bufferLoad(empty_ro, 0u);

            // Valid 16-byte buffer at slot 0: test OOB & u32 wraparound offsets.
            let b = getResource<storage_buffer<read_write>>(0u);
            outData[4] = bufferLoad(b, 16u);                  // exact OOB -> 0
            let oob2 = bufferLoad2(b, 12u);                   // 12 + 8 > 16 -> (0, 0)
            outData[5] = oob2.x | oob2.y;
            let oob4 = bufferLoad4(b, 4u);                    // 4 + 16 > 16 -> (0, 0, 0, 0)
            outData[6] = oob4.x | oob4.y | oob4.z | oob4.w;
            outData[7] = bufferLoad(b, 0xFFFFFFFCu);          // wraparound trap -> 0
            let wrap4 = bufferLoad4(b, 0xFFFFFFF0u);          // wraparound trap -> (0,0,0,0)
            outData[8] = wrap4.x | wrap4.y | wrap4.z | wrap4.w;

            // OOB & wraparound stores must be ignored and must not corrupt buf[0..3].
            bufferStore(b, 16u, 0xBADu);
            bufferStore2(b, 12u, vec2u(0xBADu));
            bufferStore4(b, 4u, vec4u(0xBADu));
            bufferStore(b, 0xFFFFFFFCu, 0xBADu);
            outData[9] = bufferAtomicAdd(b, 16u, 1u);
            outData[10] = bufferAtomicAdd(b, 0xFFFFFFFCu, 1u);
            outData[11] = bufferLoad(b, 0u);                  // still 0x11
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);
    wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, outBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);
    pass.DispatchWorkgroups(1);
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 12> expectedOut = {
        0u, 64u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0x11u,
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expectedOut.data(), outBuf, 0, expectedOut.size());
    EXPECT_BUFFER_U32_RANGE_EQ(initVals.data(), buf, 0, initVals.size());
}

// Test all 11 bufferAtomic* builtins across 64 concurrent threads.
TEST_P(HeterogeneousResourceTableTests, StorageBufferAtomics) {
    const std::array<uint32_t, 12> initData = {
        0u,           // [0] Add -> 64*65/2 = 2080
        10000u,       // [1] Sub -> 10000 - 64*10 = 9360
        0u,           // [2] Max -> 63*3 + 5 = 194
        9999u,        // [3] Min -> 17
        0xFFFFFFFFu,  // [4] And -> 0xFFFFFF00u
        0u,           // [5] Or  -> 0x0000FFFFu
        0u,           // [6] Xor -> 0b111 = 7u
        42u,          // [7] Exchange -> 99, CAS(50->123) fail, CAS(99->777) ok -> 777
        0u,           // [8] old1 (42)
        0u,           // [9] old2 (99)
        0u,           // [10] old3 (99)
        0u,           // [11] atomicLoad(777)
    };
    wgpu::Buffer atomicBuf = utils::CreateBufferFromData(
        device, initData.data(), sizeof(initData),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 1};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource r0{.buffer = atomicBuf};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &r0));
    table.SetBufferUsage(atomicBuf, wgpu::ResourceTableUsage::WritableUnsynchronized);

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid : vec3u) {
            let tid = gid.x;
            let b = getResource<storage_buffer<read_write>>(0u);

            _ = bufferAtomicAdd(b, 0u, tid + 1u);
            _ = bufferAtomicSub(b, 4u, 10u);
            _ = bufferAtomicMax(b, 8u, tid * 3u + 5u);
            _ = bufferAtomicMin(b, 12u, tid + 17u);
            if (tid < 8u) {
                _ = bufferAtomicAnd(b, 16u, ~(1u << tid));
            }
            if (tid < 16u) {
                _ = bufferAtomicOr(b, 20u, 1u << tid);
            }
            if (tid < 3u) {
                _ = bufferAtomicXor(b, 24u, 1u << tid);
            }
            if (tid == 0u) {
                let old1 = bufferAtomicExchange(b, 28u, 99u);
                let old2 = bufferAtomicCompareExchange(b, 28u, 50u, 123u);
                let old3 = bufferAtomicCompareExchange(b, 28u, 99u, 777u);
                let loaded = bufferAtomicLoad(b, 28u);
                bufferAtomicStore(b, 32u, old1);
                bufferAtomicStore(b, 36u, old2);
                bufferAtomicStore(b, 40u, old3);
                bufferAtomicStore(b, 44u, loaded);
            }
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetPipeline(pipeline);
    pass.DispatchWorkgroups(1);
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 12> expected = {
        2080u, 9360u, 194u, 17u, 0xFFFFFF00u, 0x0000FFFFu, 7u, 777u, 42u, 99u, 99u, 777u,
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), atomicBuf, 0, expected.size());
}

// Test CommandEncoder::MemoryBarrier() across ComputePass -> ComputePass -> RenderPass (Vertex
// reads WritableUnsynchronized buffer via ConvertsFrom, Fragment uses discard + read_write store)
// -> CopyBufferToBuffer.
TEST_P(HeterogeneousResourceTableTests, CommandEncoderMemoryBarrierInterPassAndRenderPass) {
    wgpu::BufferDescriptor bufDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 16,
    };
    wgpu::Buffer bufA = device.CreateBuffer(&bufDesc);
    wgpu::Buffer bufB = device.CreateBuffer(&bufDesc);
    wgpu::Buffer bufC = device.CreateBuffer(&bufDesc);
    wgpu::BufferDescriptor copyDesc{
        .usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc,
        .size = 16,
    };
    wgpu::Buffer copyBuf = device.CreateBuffer(&copyDesc);

    wgpu::TextureDescriptor rtDesc{
        .usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc,
        .size = {2, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture rtTex = device.CreateTexture(&rtDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 3};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource rA{.buffer = bufA};
    wgpu::BindingResource rB{.buffer = bufB};
    wgpu::BindingResource rC{.buffer = bufC};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &rA));
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &rB));
    EXPECT_EQ(wgpu::Status::Success, table.Update(2, &rC));
    table.SetBufferUsage(bufA, wgpu::ResourceTableUsage::WritableUnsynchronized);
    table.SetBufferUsage(bufB, wgpu::ResourceTableUsage::WritableUnsynchronized);
    table.SetBufferUsage(bufC, wgpu::ResourceTableUsage::WritableUnsynchronized);

    wgpu::ComputePipelineDescriptor cs1Desc;
    cs1Desc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(1) fn main() {
            let a = getResource<storage_buffer<read_write>>(0u);
            bufferStore4(a, 0u, vec4u(10u, 20u, 30u, 40u));
        }
    )");
    wgpu::ComputePipeline cs1 = device.CreateComputePipeline(&cs1Desc);

    wgpu::ComputePipelineDescriptor cs2Desc;
    cs2Desc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(1) fn main() {
            let a = getResource<storage_buffer<read>>(0u);
            let b = getResource<storage_buffer<read_write>>(1u);
            let v = bufferLoad4(a, 0u);
            bufferStore4(b, 0u, v + vec4u(1u, 2u, 3u, 4u));
        }
    )");
    wgpu::ComputePipeline cs2 = device.CreateComputePipeline(&cs2Desc);

    wgpu::ShaderModule renderModule = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        struct VsOut {
            @builtin(position) pos : vec4f,
            @location(0) @interpolate(flat) vsVal : u32,
        };

        @vertex fn vs(@builtin(vertex_index) vid : u32) -> VsOut {
            // Read WritableUnsynchronized bufB from Vertex shader via ConvertsFrom!
            let b = getResource<storage_buffer<read>>(1u);
            let v = bufferLoad(b, 0u) + bufferLoad(b, 4u);  // 11 + 22 = 33
            var positions = array<vec2f, 3>(
                vec2f(-1.0, -1.0),
                vec2f(3.0, -1.0),
                vec2f(-1.0, 3.0),
            );
            var out : VsOut;
            out.pos = vec4f(positions[vid], 0.0, 1.0);
            out.vsVal = v;
            return out;
        }

        @fragment fn fs(in : VsOut) -> @location(0) u32 {
            let b = getResource<storage_buffer<read>>(1u);
            let c = getResource<storage_buffer<read_write>>(2u);
            if (in.pos.x >= 1.0) {
                discard;
            }
            let z = bufferLoad(b, 8u);   // 33
            let w = bufferLoad(b, 12u);  // 44
            bufferStore4(c, 0u, vec4u(in.vsVal, z, w, in.vsVal + z + w));
            return 99u;
        }
    )");
    utils::ComboRenderPipelineDescriptor rpDesc;
    rpDesc.vertex.module = renderModule;
    rpDesc.cFragment.module = renderModule;
    rpDesc.cFragment.targetCount = 1;
    rpDesc.cTargets[0].format = wgpu::TextureFormat::R32Uint;
    wgpu::RenderPipeline renderPipeline = device.CreateRenderPipeline(&rpDesc);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    // Pass 1: write bufA
    {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(cs1);
        pass.DispatchWorkgroups(1);
        pass.End();
    }
    encoder.MemoryBarrier();
    // Pass 2: read bufA, write bufB
    {
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(cs2);
        pass.DispatchWorkgroups(1);
        pass.End();
    }
    encoder.MemoryBarrier();
    // Pass 3: RenderPass reads bufB (Vertex+Fragment) & writes bufC (Fragment with discard)
    {
        wgpu::RenderPassColorAttachment colorAttachment{
            .view = rtTex.CreateView(),
            .loadOp = wgpu::LoadOp::Clear,
            .storeOp = wgpu::StoreOp::Store,
            .clearValue = {.r = 5.0, .g = 0.0, .b = 0.0, .a = 0.0},
        };
        wgpu::RenderPassDescriptor rpInfo{
            .colorAttachmentCount = 1,
            .colorAttachments = &colorAttachment,
        };
        wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rpInfo);
        pass.SetResourceTable(table);
        pass.SetPipeline(renderPipeline);
        pass.Draw(3);
        pass.End();
    }
    encoder.MemoryBarrier();
    encoder.CopyBufferToBuffer(bufC, 0, copyBuf, 0, 16);

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 4> expectedB = {11u, 22u, 33u, 44u};
    const std::array<uint32_t, 4> expectedC = {33u, 33u, 44u, 110u};
    EXPECT_BUFFER_U32_RANGE_EQ(expectedB.data(), bufB, 0, expectedB.size());
    EXPECT_BUFFER_U32_RANGE_EQ(expectedC.data(), bufC, 0, expectedC.size());
    EXPECT_BUFFER_U32_RANGE_EQ(expectedC.data(), copyBuf, 0, expectedC.size());
    EXPECT_PIXEL_U32_EQ(99u, rtTex, 0, 0);
    EXPECT_PIXEL_U32_EQ(5u, rtTex, 1, 0);
}

// Test buffer.Destroy() auto-hiding and BindGroup writable buffer auto-hiding / unhiding.
TEST_P(HeterogeneousResourceTableTests, StorageBufferDestroyAndBindGroupAutoHiding) {
    const std::array<uint32_t, 4> initA = {10u, 0u, 0u, 0u};
    const std::array<uint32_t, 4> initB = {20u, 0u, 0u, 0u};
    wgpu::Buffer bufA = utils::CreateBufferFromData(
        device, initA.data(), sizeof(initA),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);
    wgpu::Buffer bufB = utils::CreateBufferFromData(
        device, initB.data(), sizeof(initB),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);
    wgpu::BufferDescriptor scratchDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 16,
    };
    wgpu::Buffer scratchBuf = device.CreateBuffer(&scratchDesc);
    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 9,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource rA{.buffer = bufA};
    wgpu::BindingResource rB{.buffer = bufB};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &rA));
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &rB));

    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> rwTarget : array<u32, 4>;
        @group(0) @binding(1) var<storage, read_write> outData : array<u32, 9>;
        var<immediate> step : u32;

        @compute @workgroup_size(1) fn main() {
            let base = step * 3u;
            outData[base + 0u] = u32(hasResource<storage_buffer<read>>(0u));
            outData[base + 1u] = u32(hasResource<storage_buffer<read>>(1u));
            if (step == 0u) {
                // bufA is bound as rwTarget -> slot 0 auto-hidden; write 777 via BindGroup.
                rwTarget[0] = 777u;
                outData[base + 2u] = bufferLoad(getResource<storage_buffer<read>>(1u), 0u);  // 20
            } else if (step == 1u) {
                // scratchBuf is rwTarget -> slot 0 unhidden; read back 777 from ResourceTable!
                outData[base + 2u] = bufferLoad(getResource<storage_buffer<read>>(0u), 0u);  // 777
            } else {
                // bufB destroyed -> slot 1 hidden; bufferLoad safely returns 0.
                outData[base + 2u] = bufferLoad(getResource<storage_buffer<read>>(1u), 0u);  // 0
            }
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);
    wgpu::BindGroup bgWithBufA = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                      {{0, bufA}, {1, outBuf}});
    wgpu::BindGroup bgWithScratch = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0),
                                                         {{0, scratchBuf}, {1, outBuf}});

    // Submit 1: step 0 (auto-hide bufA) + step 1 (unhide bufA in same compute pass!).
    {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(pipeline);

        uint32_t step = 0u;
        pass.SetBindGroup(0, bgWithBufA);
        pass.SetImmediates(0, &step, sizeof(step));
        pass.DispatchWorkgroups(1);

        step = 1u;
        pass.SetBindGroup(0, bgWithScratch);
        pass.SetImmediates(0, &step, sizeof(step));
        pass.DispatchWorkgroups(1);
        pass.End();

        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    }

    // Destroy bufB and run step 2.
    bufB.Destroy();
    {
        wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
        pass.SetResourceTable(table);
        pass.SetPipeline(pipeline);

        uint32_t step = 2u;
        pass.SetBindGroup(0, bgWithScratch);
        pass.SetImmediates(0, &step, sizeof(step));
        pass.DispatchWorkgroups(1);
        pass.End();

        wgpu::CommandBuffer commands = encoder.Finish();
        queue.Submit(1, &commands);
    }

    const std::array<uint32_t, 9> expectedOut = {
        0u, 1u, 20u,   // step 0: bufA auto-hidden by BindGroup, bufB visible -> 20
        1u, 1u, 777u,  // step 1: bufA unhidden -> reads 777 written by step 0
        1u, 0u, 0u,    // step 2: bufB destroyed -> hidden, reads 0
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expectedOut.data(), outBuf, 0, expectedOut.size());
}

// Verify branchless bufferLoad/2/4 OOB clamping on both a tiny 4-byte storage buffer and a
// 4-byte subrange slice at the very end of a larger storage buffer (must return 0 with zero
// Metal validation errors thanks to +16B Metal storage buffer tail padding).
TEST_P(HeterogeneousResourceTableTests, StorageBufferTinyAndTailSliceBranchlessOOBLoads) {
    const uint32_t tinyVal = 0x12345678u;
    wgpu::Buffer tinyBuf = utils::CreateBufferFromData(
        device, &tinyVal, sizeof(tinyVal), wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);

    std::array<uint32_t, 16> bigData{};
    bigData[15] = 0x9ABCDEF0u;
    wgpu::Buffer bigBuf = utils::CreateBufferFromData(
        device, bigData.data(), sizeof(bigData),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);

    wgpu::ResourceTableDescriptor tableDesc{.size = 4};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);

    wgpu::BindingResource tinyRes{.buffer = tinyBuf, .offset = 0, .size = 4};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &tinyRes));
    wgpu::BindingResource tailSliceRes{.buffer = bigBuf, .offset = 60, .size = 4};
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &tailSliceRes));

    wgpu::ComputePipelineDescriptor pDesc;
    pDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> out : array<u32, 16>;

        @compute @workgroup_size(1)
        fn main() {
            let b0 = getResource<storage_buffer<read>>(0u);
            let b1 = getResource<storage_buffer<read>>(1u);
            let bMissing = getResource<storage_buffer<read>>(2u);

            out[0] = bufferLoad(b0, 0u);
            out[1] = bufferLoad(b0, 4u);
            let b0_2 = bufferLoad2(b0, 0u);
            out[2] = b0_2.x | b0_2.y;
            let b0_4 = bufferLoad4(b0, 0u);
            out[3] = b0_4.x | b0_4.y | b0_4.z | b0_4.w;
            out[4] = bufferLength(b0);

            out[5] = bufferLoad(b1, 0u);
            out[6] = bufferLoad(b1, 4u);
            let b1_2 = bufferLoad2(b1, 0u);
            out[7] = b1_2.x | b1_2.y;
            let b1_4 = bufferLoad4(b1, 0u);
            out[8] = b1_4.x | b1_4.y | b1_4.z | b1_4.w;
            out[9] = bufferLength(b1);

            out[10] = bufferLoad(bMissing, 0u);
            out[11] = bufferLength(bMissing);
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&pDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = 16 * sizeof(uint32_t),
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::BindGroup bg =
        utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, outBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);
    pass.DispatchWorkgroups(1);
    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    const std::array<uint32_t, 12> expected = {
        tinyVal, 0u, 0u, 0u, 4u,
        0x9ABCDEF0u, 0u, 0u, 0u, 4u,
        0u, 64u,
    };
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Verify mixed texture-using and buffer-only ResourceTable compute dispatches within a single
// compute pass when the buffer-only dispatch writes to a ResourceTable texture via a BindGroup.
TEST_P(HeterogeneousResourceTableTests,
       MixedTextureAndBufferOnlyComputeDispatchesWithBindGroupWritableTexture) {
    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding |
                 wgpu::TextureUsage::CopyDst,
        .size = {1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);
    const uint32_t initTexVal = 42u;
    wgpu::TexelCopyTextureInfo dstInfo = utils::CreateTexelCopyTextureInfo(tex);
    wgpu::TexelCopyBufferLayout srcLayout = {};
    wgpu::Extent3D extent = {1, 1, 1};
    queue.WriteTexture(&dstInfo, &initTexVal, sizeof(initTexVal), &srcLayout, &extent);

    const uint32_t addVal = 57u;
    wgpu::Buffer srcBuf = utils::CreateBufferFromData(
        device, &addVal, sizeof(addVal), wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);

    wgpu::ResourceTableDescriptor tableDesc{.size = 4};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::TextureViewDescriptor roViewDesc{.usage = wgpu::TextureUsage::TextureBinding};
    wgpu::BindingResource texRes{.textureView = tex.CreateView(&roViewDesc)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &texRes));
    wgpu::BindingResource bufRes{.buffer = srcBuf, .offset = 0, .size = 4};
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &bufRes));

    // Dispatch 0 & 2: reads texture from ResourceTable (usesResourceTableTextures == true).
    wgpu::ComputePipelineDescriptor readDesc;
    readDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @group(0) @binding(0) var<storage, read_write> out : u32;
        @compute @workgroup_size(1) fn main() {
            let t = getResource<texture_2d<u32>>(0u);
            out = textureLoad(t, vec2u(0u, 0u), 0).x;
        }
    )");
    wgpu::ComputePipeline readPipe = device.CreateComputePipeline(&readDesc);

    // Dispatch 1: buffer-only ResourceTable shader (usesResourceTableTextures == false) that
    // writes to `tex` through a regular BindGroup storage texture.
    wgpu::ComputePipelineDescriptor writeDesc;
    writeDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @group(0) @binding(0) var dstTex : texture_storage_2d<r32uint, write>;
        @compute @workgroup_size(1) fn main() {
            let b = getResource<storage_buffer<read>>(1u);
            let v = bufferLoad(b, 0u);
            textureStore(dstTex, vec2u(0u, 0u), vec4u(42u + v, 0u, 0u, 0u));
        }
    )");
    wgpu::ComputePipeline writePipe = device.CreateComputePipeline(&writeDesc);

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer beforeBuf = device.CreateBuffer(&outDesc);
    wgpu::Buffer afterBuf = device.CreateBuffer(&outDesc);

    wgpu::BindGroup bgBefore =
        utils::MakeBindGroup(device, readPipe.GetBindGroupLayout(0), {{0, beforeBuf}});
    wgpu::BindGroup bgAfter =
        utils::MakeBindGroup(device, readPipe.GetBindGroupLayout(0), {{0, afterBuf}});
    wgpu::TextureViewDescriptor rwViewDesc{.usage = wgpu::TextureUsage::StorageBinding};
    wgpu::BindGroup bgWrite = utils::MakeBindGroup(device, writePipe.GetBindGroupLayout(0),
                                                   {{0, tex.CreateView(&rwViewDesc)}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetResourceTable(table);

    pass.SetPipeline(readPipe);
    pass.SetBindGroup(0, bgBefore);
    pass.DispatchWorkgroups(1);

    pass.SetPipeline(writePipe);
    pass.SetBindGroup(0, bgWrite);
    pass.DispatchWorkgroups(1);

    pass.SetPipeline(readPipe);
    pass.SetBindGroup(0, bgAfter);
    pass.DispatchWorkgroups(1);

    pass.End();
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_EQ(42u, beforeBuf, 0);
    EXPECT_BUFFER_U32_EQ(99u, afterBuf, 0);
}

DAWN_INSTANTIATE_TEST(HeterogeneousResourceTableTests, MetalBackend());

// Regression test for Metal BindGroupTracker::Apply() argument buffer slot assignment when
// rebinding non-zero bind groups without dirtying @group(0) (including dynamic offsets).
class ResourceTableBindGroupRebindTests : public DawnTest {};

TEST_P(ResourceTableBindGroupRebindTests, RebindNonZeroGroupPreservesGroup0) {
    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read> bufA : u32;
        @group(1) @binding(0) var<storage, read> bufB : u32;
        @group(2) @binding(0) var<storage, read_write> outBuf : u32;

        @compute @workgroup_size(1) fn main() {
            outBuf = bufA + bufB;
        }
    )");
    wgpu::BindGroupLayout bgl0 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::ReadOnlyStorage,
                  /*hasDynamicOffset=*/true}});
    wgpu::BindGroupLayout bgl1 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::ReadOnlyStorage}});
    wgpu::BindGroupLayout bgl2 = utils::MakeBindGroupLayout(
        device, {{0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage}});
    csDesc.layout = utils::MakePipelineLayout(device, {bgl0, bgl1, bgl2});
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    std::vector<uint32_t> bufAData(128, 0u);
    bufAData[0] = 1000u;
    bufAData[64] = 2000u;  // 256-byte offset
    wgpu::Buffer bufA =
        utils::CreateBufferFromData(device, bufAData.data(), bufAData.size() * sizeof(uint32_t),
                                    wgpu::BufferUsage::Storage);
    wgpu::Buffer bufB1 =
        utils::CreateBufferFromData(device, wgpu::BufferUsage::Storage, {uint32_t{1u}});
    wgpu::Buffer bufB2 =
        utils::CreateBufferFromData(device, wgpu::BufferUsage::Storage, {uint32_t{2u}});
    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer out1 = device.CreateBuffer(&outDesc);
    wgpu::Buffer out2 = device.CreateBuffer(&outDesc);

    wgpu::BindGroup bg0 = utils::MakeBindGroup(device, bgl0, {{0, bufA, 0, sizeof(uint32_t)}});
    wgpu::BindGroup bg1a = utils::MakeBindGroup(device, bgl1, {{0, bufB1}});
    wgpu::BindGroup bg1b = utils::MakeBindGroup(device, bgl1, {{0, bufB2}});
    wgpu::BindGroup bg2a = utils::MakeBindGroup(device, bgl2, {{0, out1}});
    wgpu::BindGroup bg2b = utils::MakeBindGroup(device, bgl2, {{0, out2}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass();
    pass.SetPipeline(pipeline);
    uint32_t dynOffset = 256u;
    pass.SetBindGroup(0, bg0, 1, &dynOffset);
    pass.SetBindGroup(1, bg1a);
    pass.SetBindGroup(2, bg2a);
    pass.DispatchWorkgroups(1);

    // Rebind ONLY @group(1) and @group(2); @group(0) (including its dynamic offset buffer slot)
    // is NOT dirty and must NOT be clobbered.
    pass.SetBindGroup(1, bg1b);
    pass.SetBindGroup(2, bg2b);
    pass.DispatchWorkgroups(1);
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_EQ(2001u, out1, 0);
    EXPECT_BUFFER_U32_EQ(2002u, out2, 0);
}

DAWN_INSTANTIATE_TEST(ResourceTableBindGroupRebindTests,
                      MetalBackend(),
                      MetalBackend({"metal_use_argument_buffers"}));

class ConcurrentComputePassTests : public DawnTest {
  protected:
    void SetUp() override {
        DawnTest::SetUp();
        DAWN_TEST_UNSUPPORTED_IF(
            !SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalConcurrentExecution,
                               wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable}));
    }

    std::vector<wgpu::FeatureName> GetRequiredFeatures() override {
        std::vector<wgpu::FeatureName> features;
        if (SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalConcurrentExecution})) {
            features.push_back(wgpu::FeatureName::ChromiumExperimentalConcurrentExecution);
        }
        if (SupportsFeatures({wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable})) {
            features.push_back(wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
        }
        return features;
    }

    wgpu::TextureView CreateSampledView(const wgpu::Texture& texture) {
        wgpu::TextureViewDescriptor desc;
        desc.usage = wgpu::TextureUsage::TextureBinding;
        return texture.CreateView(&desc);
    }

    wgpu::TextureView CreateStorageView(const wgpu::Texture& texture) {
        wgpu::TextureViewDescriptor desc;
        desc.usage = wgpu::TextureUsage::StorageBinding;
        return texture.CreateView(&desc);
    }
};

// Verify sequential RAW/WAW/WAR storage-buffer dependencies inside a single concurrent compute
// pass using explicit MemoryBarrier().
TEST_P(ConcurrentComputePassTests, StorageBufferChainWithMemoryBarrier) {
    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> data : array<u32, 64>;
        var<workgroup> prevVals : array<u32, 64>;

        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid : vec3u) {
            let idx = gid.x;
            prevVals[idx] = data[idx];
            workgroupBarrier();
            let prev = prevVals[(idx + 63u) & 63u];
            data[idx] = prev + idx + 1u;
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    std::array<uint32_t, 64> initial{};
    for (uint32_t i = 0; i < 64; ++i) {
        initial[i] = i + 1u;
    }
    wgpu::Buffer buf = utils::CreateBufferFromData(
        device, initial.data(), sizeof(initial),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);
    wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, buf}});

    constexpr uint32_t kSteps = 16;
    std::array<uint32_t, 64> expected = initial;
    for (uint32_t s = 0; s < kSteps; ++s) {
        std::array<uint32_t, 64> next{};
        for (uint32_t i = 0; i < 64; ++i) {
            next[i] = expected[(i + 63u) & 63u] + i + 1u;
        }
        expected = next;
    }

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);
    for (uint32_t s = 0; s < kSteps; ++s) {
        if (s > 0) {
            pass.MemoryBarrier();
        }
        pass.DispatchWorkgroups(1);
    }
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), buf, 0, expected.size());
}

// Verify 6 back-to-back DispatchWorkgroupsIndirect calls writing disjoint tiles of an RW
// heterogeneous ResourceTable texture in ONE concurrent compute pass (zero barriers between
// disjoint buckets), followed by an explicit in-pass MemoryBarrier() and a sampled readback
// compute dispatch in the SAME pass.
TEST_P(ConcurrentComputePassTests, HeterogeneousResourceTableDisjointIndirectAndMemoryBarrier) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("metal_use_argument_buffers"));
    constexpr uint32_t kBuckets = 6;
    constexpr uint32_t kWidth = 48;
    constexpr uint32_t kHeight = 8;

    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding |
                 wgpu::TextureUsage::CopySrc,
        .size = {kWidth, kHeight},
        .format = wgpu::TextureFormat::RGBA32Float,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource sampledRes{.textureView = CreateSampledView(tex)};
    wgpu::BindingResource storageRes{.textureView = CreateStorageView(tex)};
    EXPECT_EQ(wgpu::Status::Success, table.Update(0, &sampledRes));
    EXPECT_EQ(wgpu::Status::Success, table.Update(1, &storageRes));

    // Writer shader: each bucket writes an 8x8 tile at x in [bucket*8, (bucket+1)*8)
    wgpu::ShaderModule writerModule = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<uniform> bucketId : u32;

        @compute @workgroup_size(8, 8)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let dst = getResource<texture_storage_2d<f32, write>>(1);
            let x = bucketId * 8u + gid.x;
            let y = gid.y;
            let val = f32((bucketId + 1u) * 100u + y * 8u + gid.x);
            textureStore(dst, vec2u(x, y), vec4f(val, f32(bucketId), 1.0, 1.0));
        }
    )");

    // Reader shader: samples the same texture via slot 0 and sums each bucket's 8x8 tile.
    wgpu::ShaderModule readerModule = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> bucketSums : array<u32, 6>;

        @compute @workgroup_size(6)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let b = gid.x;
            let src = getResource<texture_2d<f32>>(0);
            var sum = 0u;
            for (var y = 0u; y < 8u; y++) {
                for (var x = 0u; x < 8u; x++) {
                    let v = textureLoad(src, vec2u(b * 8u + x, y), 0);
                    sum += u32(v.x + 0.5);
                }
            }
            bucketSums[b] = sum;
        }
    )");

    wgpu::ComputePipelineDescriptor writerDesc;
    writerDesc.compute.module = writerModule;
    wgpu::ComputePipeline writerPipeline = device.CreateComputePipeline(&writerDesc);

    wgpu::ComputePipelineDescriptor readerDesc;
    readerDesc.compute.module = readerModule;
    wgpu::ComputePipeline readerPipeline = device.CreateComputePipeline(&readerDesc);

    // 6 indirect dispatch commands (each 1x1x1 workgroup), packed at 16-byte stride
    std::array<uint32_t, kBuckets * 4> indirectData{};
    for (uint32_t b = 0; b < kBuckets; ++b) {
        indirectData[b * 4 + 0] = 1u;
        indirectData[b * 4 + 1] = 1u;
        indirectData[b * 4 + 2] = 1u;
        indirectData[b * 4 + 3] = 0u;
    }
    wgpu::Buffer indirectBuf = utils::CreateBufferFromData(
        device, indirectData.data(), sizeof(indirectData), wgpu::BufferUsage::Indirect);

    std::array<wgpu::Buffer, kBuckets> bucketUbos;
    std::array<wgpu::BindGroup, kBuckets> bucketBgs;
    for (uint32_t b = 0; b < kBuckets; ++b) {
        bucketUbos[b] =
            utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {uint32_t{b}});
        bucketBgs[b] = utils::MakeBindGroup(device, writerPipeline.GetBindGroupLayout(0),
                                            {{0, bucketUbos[b]}});
    }

    wgpu::BufferDescriptor sumDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * kBuckets,
    };
    wgpu::Buffer sumBuf = device.CreateBuffer(&sumDesc);
    wgpu::BindGroup readerBg =
        utils::MakeBindGroup(device, readerPipeline.GetBindGroupLayout(0), {{0, sumBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    encoder.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::WritableUnsynchronized);

    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetResourceTable(table);
    pass.SetPipeline(writerPipeline);
    for (uint32_t b = 0; b < kBuckets; ++b) {
        pass.SetBindGroup(0, bucketBgs[b]);
        pass.DispatchWorkgroupsIndirect(indirectBuf, static_cast<uint64_t>(b) * 16u);
    }

    // Explicit barrier and transition to ReadOnly before reading all 6 tiles via sampled slot 0.
    pass.MemoryBarrier();
    pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::ReadOnly);
    pass.SetPipeline(readerPipeline);
    pass.SetBindGroup(0, readerBg);
    pass.DispatchWorkgroups(1);
    pass.End();

    encoder.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::ReadOnly);

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    std::array<uint32_t, kBuckets> expectedSums{};
    for (uint32_t b = 0; b < kBuckets; ++b) {
        uint32_t sum = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            sum += (b + 1u) * 100u + i;
        }
        expectedSums[b] = sum;
    }
    EXPECT_BUFFER_U32_RANGE_EQ(expectedSums.data(), sumBuf, 0, expectedSums.size());
}

// Verify cross-pass sync into a concurrent compute pass followed by in-pass MemoryBarrier().
TEST_P(ConcurrentComputePassTests, CrossPassSyncWithConcurrentPass) {
    wgpu::ComputePipelineDescriptor csDesc;
    csDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read_write> data : array<u32, 4>;

        @compute @workgroup_size(4) fn main(@builtin(global_invocation_id) gid : vec3u) {
            data[gid.x] = data[gid.x] * 2u + 1u;
        }
    )");
    wgpu::ComputePipeline pipeline = device.CreateComputePipeline(&csDesc);

    std::array<uint32_t, 4> init{1u, 2u, 3u, 4u};
    wgpu::Buffer buf = utils::CreateBufferFromData(
        device, init.data(), sizeof(init),
        wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc);
    wgpu::BindGroup bg = utils::MakeBindGroup(device, pipeline.GetBindGroupLayout(0), {{0, buf}});

    wgpu::Buffer indBuf = utils::CreateBufferFromData(
        device, wgpu::BufferUsage::Indirect, {1u, 1u, 1u, 0u, 1u, 1u, 1u, 0u});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    // Pass 1 (serial): x -> 2x + 1  => {3, 5, 7, 9}
    {
        wgpu::ComputePassEncoder pass1 = encoder.BeginComputePass();
        pass1.SetPipeline(pipeline);
        pass1.SetBindGroup(0, bg);
        pass1.DispatchWorkgroups(1);
        pass1.End();
    }
    // Pass 2 (concurrent): two indirect waves with MemoryBarrier() => {7, 11, 15, 19} -> {15, 23, 31, 39}
    {
        wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
        concurrentExt.concurrentDispatches = true;
        wgpu::ComputePassDescriptor passDesc;
        passDesc.nextInChain = &concurrentExt;
        wgpu::ComputePassEncoder pass2 = encoder.BeginComputePass(&passDesc);
        pass2.SetPipeline(pipeline);
        pass2.SetBindGroup(0, bg);
        pass2.DispatchWorkgroupsIndirect(indBuf, 0);
        pass2.MemoryBarrier();
        pass2.DispatchWorkgroupsIndirect(indBuf, 16);
        pass2.End();
    }
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    std::array<uint32_t, 4> expected{15u, 23u, 31u, 39u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), buf, 0, expected.size());
}

// Adversarial test for Bug 1A: a texture present in ResourceTable is ALSO bound as a writable
// BindGroup storage texture across 4 dispatches in ONE concurrent compute pass. Verify no
// per-dispatch pass splitting occurs, data is written cleanly, and a subsequent pass unhides
// the texture in ResourceTable so sampled reads see the written values.
TEST_P(ConcurrentComputePassTests, BindGroupWritableTextureInResourceTableSinglePass) {
    wgpu::TextureDescriptor texDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding |
                 wgpu::TextureUsage::CopyDst,
        .size = {4, 1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture tex = device.CreateTexture(&texDesc);

    wgpu::ResourceTableDescriptor tableDesc;
    tableDesc.size = 1;
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::TextureViewDescriptor sampledViewDesc{.usage = wgpu::TextureUsage::TextureBinding};
    wgpu::BindingResource sampledRes{.textureView = tex.CreateView(&sampledViewDesc)};
    ASSERT_EQ(wgpu::Status::Success, table.Update(0, &sampledRes));

    wgpu::ComputePipelineDescriptor writeDesc;
    writeDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<uniform> slotIdx : u32;
        @group(0) @binding(1) var dstTex : texture_storage_2d<r32uint, write>;

        @compute @workgroup_size(1) fn main() {
            // Reference resource table so pipeline layout uses it while writing dstTex via BindGroup.
            let _has = hasResource<texture_2d<u32>>(0u);
            let bonus = select(0u, 1000u, _has);
            textureStore(dstTex, vec2u(slotIdx, 0u), vec4u((slotIdx + 1u) * 11u + bonus, 0u, 0u, 0u));
        }
    )");
    wgpu::ComputePipeline writePipe = device.CreateComputePipeline(&writeDesc);

    wgpu::ComputePipelineDescriptor readDesc;
    readDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 4>;

        @compute @workgroup_size(4) fn main(@builtin(global_invocation_id) gid : vec3u) {
            let t = getResource<texture_2d<u32>>(0u);
            outVals[gid.x] = textureLoad(t, vec2u(gid.x, 0u), 0).x;
        }
    )");
    wgpu::ComputePipeline readPipe = device.CreateComputePipeline(&readDesc);

    wgpu::TextureViewDescriptor storageViewDesc{.usage = wgpu::TextureUsage::StorageBinding};
    wgpu::TextureView storageView = tex.CreateView(&storageViewDesc);

    std::array<wgpu::Buffer, 4> ubos;
    std::array<wgpu::BindGroup, 4> writeBgs;
    for (uint32_t i = 0; i < 4; ++i) {
        ubos[i] = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {i});
        writeBgs[i] = utils::MakeBindGroup(device, writePipe.GetBindGroupLayout(0),
                                           {{0, ubos[i]}, {1, storageView}});
    }

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 4,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::BindGroup readBg =
        utils::MakeBindGroup(device, readPipe.GetBindGroupLayout(0), {{0, outBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    // Pass 1 (concurrent): 4 dispatches with tex writable in BindGroup AND present in ResourceTable.
    // Because tex is writable in BindGroup, it MUST be hidden in ResourceTable (bonus == 0).
    {
        wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
        concurrentExt.concurrentDispatches = true;
        wgpu::ComputePassDescriptor passDesc;
        passDesc.nextInChain = &concurrentExt;
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
        pass.SetResourceTable(table);
        pass.SetPipeline(writePipe);
        for (uint32_t i = 0; i < 4; ++i) {
            pass.SetBindGroup(0, writeBgs[i]);
            pass.DispatchWorkgroups(1);
        }
        pass.End();
    }
    // Pass 2 (concurrent): tex is no longer writable in BindGroup -> MUST unhide in ResourceTable!
    {
        wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
        concurrentExt.concurrentDispatches = true;
        wgpu::ComputePassDescriptor passDesc;
        passDesc.nextInChain = &concurrentExt;
        wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
        pass.SetResourceTable(table);
        pass.SetPipeline(readPipe);
        pass.SetBindGroup(0, readBg);
        pass.DispatchWorkgroups(1);
        pass.End();
    }

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    std::array<uint32_t, 4> expected{11u, 22u, 33u, 44u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Adversarial test for Bug 1B: pass-level SetResourceUsage before Dispatch 0 + redundant no-op
// SetResourceUsage mid-pass inside a concurrent compute pass with MemoryBarrier().
TEST_P(ConcurrentComputePassTests, PassLevelSetResourceUsageNoOpAndPreDispatch0) {
    wgpu::TextureDescriptor texDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {4, 1, 1},
        .format = wgpu::TextureFormat::R32Uint,
    };
    wgpu::Texture tex = device.CreateTexture(&texDesc);

    wgpu::ResourceTableDescriptor tableDesc;
    tableDesc.size = 2;
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::TextureViewDescriptor sampledViewDesc{.usage = wgpu::TextureUsage::TextureBinding};
    wgpu::TextureViewDescriptor storageViewDesc{.usage = wgpu::TextureUsage::StorageBinding};
    wgpu::BindingResource sampledRes{.textureView = tex.CreateView(&sampledViewDesc)};
    wgpu::BindingResource storageRes{.textureView = tex.CreateView(&storageViewDesc)};
    ASSERT_EQ(wgpu::Status::Success, table.Update(0, &sampledRes));
    ASSERT_EQ(wgpu::Status::Success, table.Update(1, &storageRes));

    wgpu::ComputePipelineDescriptor writeDesc;
    writeDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<uniform> xIdx : u32;

        @compute @workgroup_size(1) fn main() {
            let dst = getResource<texture_storage_2d<u32, write>>(1u);
            textureStore(dst, vec2u(xIdx, 0u), vec4u((xIdx + 1u) * 77u, 0u, 0u, 0u));
        }
    )");
    wgpu::ComputePipeline writePipe = device.CreateComputePipeline(&writeDesc);

    wgpu::ComputePipelineDescriptor readDesc;
    readDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 4>;

        @compute @workgroup_size(4) fn main(@builtin(global_invocation_id) gid : vec3u) {
            let src = getResource<texture_storage_2d<u32, read_write>>(1u);
            outVals[gid.x] = textureLoad(src, vec2u(gid.x, 0u)).x;
        }
    )");
    wgpu::ComputePipeline readPipe = device.CreateComputePipeline(&readDesc);

    std::array<wgpu::Buffer, 4> ubos;
    std::array<wgpu::BindGroup, 4> writeBgs;
    for (uint32_t i = 0; i < 4; ++i) {
        ubos[i] = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {i});
        writeBgs[i] =
            utils::MakeBindGroup(device, writePipe.GetBindGroupLayout(0), {{0, ubos[i]}});
    }

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 4,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::BindGroup readBg =
        utils::MakeBindGroup(device, readPipe.GetBindGroupLayout(0), {{0, outBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetResourceTable(table);
    // Pass-level SetResourceUsage BEFORE Dispatch 0 (real change: ReadOnly -> WritableUnsynchronized).
    pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::WritableUnsynchronized);
    pass.SetPipeline(writePipe);
    for (uint32_t i = 0; i < 4; ++i) {
        // Redundant no-op SetResourceUsage mid-pass MUST NOT trigger spurious encoder splits.
        pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::WritableUnsynchronized);
        pass.SetBindGroup(0, writeBgs[i]);
        pass.DispatchWorkgroups(1);
    }
    pass.MemoryBarrier();
    pass.SetPipeline(readPipe);
    pass.SetBindGroup(0, readBg);
    pass.DispatchWorkgroups(1);
    pass.End();
    encoder.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::ReadOnly);

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    std::array<uint32_t, 4> expected{77u, 154u, 231u, 308u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Verify pass-level SetResourceUsage before Dispatch 0 combined with 6 batched indirect dispatches
// keeps validation + user indirect buckets inside ONE concurrent encoder without losing writes.
TEST_P(ConcurrentComputePassTests, BatchedIndirectPassLevelSetResourceUsagePreDispatch0) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("metal_use_argument_buffers"));
    constexpr uint32_t kBuckets = 6;
    constexpr uint32_t kWidth = 48;
    constexpr uint32_t kHeight = 8;

    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {kWidth, kHeight},
        .format = wgpu::TextureFormat::RGBA32Float,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource sampledRes{.textureView = CreateSampledView(tex)};
    wgpu::BindingResource storageRes{.textureView = CreateStorageView(tex)};
    ASSERT_EQ(wgpu::Status::Success, table.Update(0, &sampledRes));
    ASSERT_EQ(wgpu::Status::Success, table.Update(1, &storageRes));

    wgpu::ComputePipelineDescriptor writerDesc;
    writerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<uniform> bucketId : u32;

        @compute @workgroup_size(8, 8)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let dst = getResource<texture_storage_2d<f32, write>>(1);
            let x = bucketId * 8u + gid.x;
            let y = gid.y;
            let val = f32((bucketId + 1u) * 200u + y * 8u + gid.x);
            textureStore(dst, vec2u(x, y), vec4f(val, 0.0, 0.0, 1.0));
        }
    )");
    wgpu::ComputePipeline writerPipe = device.CreateComputePipeline(&writerDesc);

    wgpu::ComputePipelineDescriptor readerDesc;
    readerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @group(0) @binding(0) var<storage, read_write> bucketSums : array<u32, 6>;

        @compute @workgroup_size(6)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let b = gid.x;
            let src = getResource<texture_2d<f32>>(0);
            var sum = 0u;
            for (var y = 0u; y < 8u; y++) {
                for (var x = 0u; x < 8u; x++) {
                    sum += u32(textureLoad(src, vec2u(b * 8u + x, y), 0).x + 0.5);
                }
            }
            bucketSums[b] = sum;
        }
    )");
    wgpu::ComputePipeline readerPipe = device.CreateComputePipeline(&readerDesc);

    std::array<uint32_t, kBuckets * 4> indirectData{};
    for (uint32_t b = 0; b < kBuckets; ++b) {
        indirectData[b * 4 + 0] = 1u;
        indirectData[b * 4 + 1] = 1u;
        indirectData[b * 4 + 2] = 1u;
    }
    wgpu::Buffer indirectBuf = utils::CreateBufferFromData(
        device, indirectData.data(), sizeof(indirectData), wgpu::BufferUsage::Indirect);

    std::array<wgpu::Buffer, kBuckets> ubos;
    std::array<wgpu::BindGroup, kBuckets> bgs;
    for (uint32_t b = 0; b < kBuckets; ++b) {
        ubos[b] = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {b});
        bgs[b] = utils::MakeBindGroup(device, writerPipe.GetBindGroupLayout(0), {{0, ubos[b]}});
    }

    wgpu::BufferDescriptor sumDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * kBuckets,
    };
    wgpu::Buffer sumBuf = device.CreateBuffer(&sumDesc);
    wgpu::BindGroup readerBg =
        utils::MakeBindGroup(device, readerPipe.GetBindGroupLayout(0), {{0, sumBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetResourceTable(table);
    pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::WritableUnsynchronized);
    pass.SetPipeline(writerPipe);
    for (uint32_t b = 0; b < kBuckets; ++b) {
        pass.SetBindGroup(0, bgs[b]);
        pass.DispatchWorkgroupsIndirect(indirectBuf, static_cast<uint64_t>(b) * 16u);
    }
    pass.MemoryBarrier();
    pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::ReadOnly);
    pass.SetPipeline(readerPipe);
    pass.SetBindGroup(0, readerBg);
    pass.DispatchWorkgroups(1);
    pass.End();
    encoder.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::ReadOnly);

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    std::array<uint32_t, kBuckets> expectedSums{};
    for (uint32_t b = 0; b < kBuckets; ++b) {
        uint32_t s = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            s += (b + 1u) * 200u + i;
        }
        expectedSums[b] = s;
    }
    EXPECT_BUFFER_U32_RANGE_EQ(expectedSums.data(), sumBuf, 0, expectedSums.size());
}

// Adversarial: PushDebugGroup open across pre-Dispatch-0 SetResourceUsage AND mid-pass
// SetResourceUsage encoder reopen on Metal (must not produce unbalanced push/pop debug groups
// under MTL_DEBUG_LAYER=1).
TEST_P(ConcurrentComputePassTests, DebugGroupAcrossPreDispatch0AndMidPassSetResourceUsage) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("metal_use_argument_buffers"));

    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {8, 8},
        .format = wgpu::TextureFormat::RGBA32Float,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource sampledRes{.textureView = CreateSampledView(tex)};
    wgpu::BindingResource storageRes{.textureView = CreateStorageView(tex)};
    ASSERT_EQ(wgpu::Status::Success, table.Update(0, &sampledRes));
    ASSERT_EQ(wgpu::Status::Success, table.Update(1, &storageRes));

    wgpu::ComputePipelineDescriptor writerDesc;
    writerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(8, 8)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let dst = getResource<texture_storage_2d<f32, write>>(1);
            textureStore(dst, gid.xy, vec4f(42.0, 0.0, 0.0, 1.0));
        }
    )");
    wgpu::ComputePipeline writerPipe = device.CreateComputePipeline(&writerDesc);

    wgpu::ComputePipelineDescriptor readerDesc;
    readerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @group(0) @binding(0) var<storage, read_write> outVal : u32;
        @compute @workgroup_size(1)
        fn main() {
            let src = getResource<texture_2d<f32>>(0);
            outVal = u32(textureLoad(src, vec2u(3u, 5u), 0).x + 0.5);
        }
    )");
    wgpu::ComputePipeline readerPipe = device.CreateComputePipeline(&readerDesc);

    const std::array<uint32_t, 8> indData = {1u, 1u, 1u, 0u, 1u, 1u, 1u, 0u};
    wgpu::Buffer indBuf = utils::CreateBufferFromData(device, indData.data(), sizeof(indData),
                                                      wgpu::BufferUsage::Indirect);
    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::BindGroup readerBg =
        utils::MakeBindGroup(device, readerPipe.GetBindGroupLayout(0), {{0, outBuf}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);

    pass.PushDebugGroup("OuterConcurrentPass");
    pass.SetResourceTable(table);
    pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::WritableUnsynchronized);
    pass.SetPipeline(writerPipe);
    pass.DispatchWorkgroupsIndirect(indBuf, 0u);
    pass.MemoryBarrier();
    pass.PushDebugGroup("InnerReadback");
    pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::ReadOnly);
    pass.SetPipeline(readerPipe);
    pass.SetBindGroup(0, readerBg);
    pass.DispatchWorkgroupsIndirect(indBuf, 16u);
    pass.PopDebugGroup();
    pass.PopDebugGroup();
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);
    EXPECT_BUFFER_U32_EQ(42u, outBuf, 0);
}

// Adversarial: Two ResourceTables both calling SetResourceUsage before Dispatch 0 followed by
// batched indirect dispatches using both tables.
TEST_P(ConcurrentComputePassTests, MultipleResourceTablesPreDispatch0SetResourceUsage) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("metal_use_argument_buffers"));

    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {4, 4},
        .format = wgpu::TextureFormat::RGBA32Float,
    };
    wgpu::Texture texA = device.CreateTexture(&tDesc);
    wgpu::Texture texB = device.CreateTexture(&tDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable tableA = device.CreateResourceTable(&tableDesc);
    wgpu::ResourceTable tableB = device.CreateResourceTable(&tableDesc);
    wgpu::BindingResource sampledA{.textureView = CreateSampledView(texA)};
    wgpu::BindingResource storageA{.textureView = CreateStorageView(texA)};
    wgpu::BindingResource sampledB{.textureView = CreateSampledView(texB)};
    wgpu::BindingResource storageB{.textureView = CreateStorageView(texB)};
    ASSERT_EQ(wgpu::Status::Success, tableA.Update(0, &sampledA));
    ASSERT_EQ(wgpu::Status::Success, tableA.Update(1, &storageA));
    ASSERT_EQ(wgpu::Status::Success, tableB.Update(0, &sampledB));
    ASSERT_EQ(wgpu::Status::Success, tableB.Update(1, &storageB));

    wgpu::ComputePipelineDescriptor writerDesc;
    writerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @group(0) @binding(0) var<uniform> val : u32;
        @compute @workgroup_size(4, 4)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let dst = getResource<texture_storage_2d<f32, write>>(1);
            textureStore(dst, gid.xy, vec4f(f32(val), 0.0, 0.0, 1.0));
        }
    )");
    wgpu::ComputePipeline writerPipe = device.CreateComputePipeline(&writerDesc);

    wgpu::ComputePipelineDescriptor readerDesc;
    readerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @group(0) @binding(0) var<storage, read_write> outVals : array<u32, 2>;
        @group(0) @binding(1) var<uniform> idx : u32;
        @compute @workgroup_size(1)
        fn main() {
            let src = getResource<texture_2d<f32>>(0);
            outVals[idx] = u32(textureLoad(src, vec2u(1u, 2u), 0).x + 0.5);
        }
    )");
    wgpu::ComputePipeline readerPipe = device.CreateComputePipeline(&readerDesc);

    const std::array<uint32_t, 8> indData = {1u, 1u, 1u, 0u, 1u, 1u, 1u, 0u};
    wgpu::Buffer indBuf = utils::CreateBufferFromData(device, indData.data(), sizeof(indData),
                                                      wgpu::BufferUsage::Indirect);
    wgpu::Buffer valA = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {111u});
    wgpu::Buffer valB = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {222u});
    wgpu::BindGroup writeBgA =
        utils::MakeBindGroup(device, writerPipe.GetBindGroupLayout(0), {{0, valA}});
    wgpu::BindGroup writeBgB =
        utils::MakeBindGroup(device, writerPipe.GetBindGroupLayout(0), {{0, valB}});

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * 2,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::Buffer idx0 = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {0u});
    wgpu::Buffer idx1 = utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {1u});
    wgpu::BindGroup readBg0 =
        utils::MakeBindGroup(device, readerPipe.GetBindGroupLayout(0), {{0, outBuf}, {1, idx0}});
    wgpu::BindGroup readBg1 =
        utils::MakeBindGroup(device, readerPipe.GetBindGroupLayout(0), {{0, outBuf}, {1, idx1}});

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetResourceUsage(tableA, texA, wgpu::ResourceTableUsage::WritableUnsynchronized);
    pass.SetResourceUsage(tableB, texB, wgpu::ResourceTableUsage::WritableUnsynchronized);
    pass.SetPipeline(writerPipe);
    pass.SetResourceTable(tableA);
    pass.SetBindGroup(0, writeBgA);
    pass.DispatchWorkgroupsIndirect(indBuf, 0u);
    pass.SetResourceTable(tableB);
    pass.SetBindGroup(0, writeBgB);
    pass.DispatchWorkgroupsIndirect(indBuf, 16u);
    pass.MemoryBarrier();
    pass.SetResourceUsage(tableA, texA, wgpu::ResourceTableUsage::ReadOnly);
    pass.SetResourceUsage(tableB, texB, wgpu::ResourceTableUsage::ReadOnly);
    pass.SetPipeline(readerPipe);
    pass.SetResourceTable(tableA);
    pass.SetBindGroup(0, readBg0);
    pass.DispatchWorkgroups(1);
    pass.SetResourceTable(tableB);
    pass.SetBindGroup(0, readBg1);
    pass.DispatchWorkgroups(1);
    pass.End();
    encoder.SetResourceUsage(tableA, texA, wgpu::ResourceTableUsage::ReadOnly);
    encoder.SetResourceUsage(tableB, texB, wgpu::ResourceTableUsage::ReadOnly);

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);
    const std::array<uint32_t, 2> expected = {111u, 222u};
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

// Verify 4 disjoint dispatches writing separate WritableUnsynchronized storage buffers in a
// single concurrent compute pass (zero BindGroups, zero usage transitions, zero encoder splits),
// followed by pass.MemoryBarrier() and a consumer dispatch reading all 4 via storage_buffer<read>.
TEST_P(ConcurrentComputePassTests, StorageBufferWritableUnsynchronizedConcurrentAndMemoryBarrier) {
    constexpr uint32_t kNumBuffers = 4;
    constexpr uint32_t kElems = 64;

    wgpu::ResourceTableDescriptor tableDesc{.size = kNumBuffers + 1};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);

    std::array<wgpu::Buffer, kNumBuffers> dataBufs;
    for (uint32_t i = 0; i < kNumBuffers; ++i) {
        wgpu::BufferDescriptor bDesc{
            .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
            .size = sizeof(uint32_t) * kElems,
        };
        dataBufs[i] = device.CreateBuffer(&bDesc);
        wgpu::BindingResource res{.buffer = dataBufs[i]};
        ASSERT_EQ(wgpu::Status::Success, table.Update(i, &res));
        table.SetBufferUsage(dataBufs[i], wgpu::ResourceTableUsage::WritableUnsynchronized);
    }

    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t) * kNumBuffers,
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::BindingResource outRes{.buffer = outBuf};
    ASSERT_EQ(wgpu::Status::Success, table.Update(kNumBuffers, &outRes));
    table.SetBufferUsage(outBuf, wgpu::ResourceTableUsage::WritableUnsynchronized);

    wgpu::ComputePipelineDescriptor writerDesc;
    writerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        requires immediate_address_space;

        var<immediate> slot : u32;

        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let dst = getResource<storage_buffer<read_write>>(slot);
            bufferStore(dst, gid.x * 4u, (slot + 1u) * 100u + gid.x);
        }
    )");
    wgpu::ComputePipeline writerPipe = device.CreateComputePipeline(&writerDesc);

    wgpu::ComputePipelineDescriptor readerDesc;
    readerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;

        @compute @workgroup_size(4)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let slot = gid.x;
            let src = getResource<storage_buffer<read>>(slot);
            let dst = getResource<storage_buffer<read_write>>(4u);
            var sum = 0u;
            for (var i = 0u; i < 16u; i++) {
                let v = bufferLoad4(src, i * 16u);
                sum += v.x + v.y + v.z + v.w;
            }
            bufferStore(dst, slot * 4u, sum);
        }
    )");
    wgpu::ComputePipeline readerPipe = device.CreateComputePipeline(&readerDesc);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::ComputePassDescriptor passDesc;
    passDesc.nextInChain = &concurrentExt;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc);
    pass.SetResourceTable(table);
    pass.SetPipeline(writerPipe);
    for (uint32_t i = 0; i < kNumBuffers; ++i) {
        pass.SetImmediates(0, &i, sizeof(i));
        pass.DispatchWorkgroups(1);
    }
    pass.MemoryBarrier();
    pass.SetPipeline(readerPipe);
    pass.DispatchWorkgroups(1);
    pass.End();

    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    std::array<uint32_t, kNumBuffers> expected{};
    for (uint32_t i = 0; i < kNumBuffers; ++i) {
        uint32_t s = 0;
        for (uint32_t j = 0; j < kElems; ++j) {
            s += (i + 1u) * 100u + j;
        }
        expected[i] = s;
    }
    EXPECT_BUFFER_U32_RANGE_EQ(expected.data(), outBuf, 0, expected.size());
}

DAWN_INSTANTIATE_TEST(ConcurrentComputePassTests, MetalBackend());

class ConcurrentComputePassTimestampTests : public DawnTest {
  protected:
    void SetUp() override {
        DawnTest::SetUp();
        DAWN_TEST_UNSUPPORTED_IF(!SupportsFeatures(
            {wgpu::FeatureName::ChromiumExperimentalConcurrentExecution,
             wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable,
             wgpu::FeatureName::TimestampQuery}));
    }

    std::vector<wgpu::FeatureName> GetRequiredFeatures() override {
        std::vector<wgpu::FeatureName> features;
        for (auto f : {wgpu::FeatureName::ChromiumExperimentalConcurrentExecution,
                       wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable,
                       wgpu::FeatureName::TimestampQuery}) {
            if (SupportsFeatures({f})) {
                features.push_back(f);
            }
        }
        return features;
    }
};

// Adversarial: pass-level timestampWrites with mid-pass SetResourceUsage encoder reopen.
// Encoder 1 runs a trivial 1-WG write; mid-pass SetResourceUsage reopens Encoder 2 which runs
// a heavy compute loop; Pass 2 immediately records timestamp[2].
// Pass 1's endOfPassWriteIndex (ts[1]) MUST cover Encoder 2 (not freeze at end of Encoder 1!).
TEST_P(ConcurrentComputePassTimestampTests, MidPassSetResourceUsagePreservesEndOfPassTimestamp) {
    DAWN_TEST_UNSUPPORTED_IF(HasToggleEnabled("metal_use_argument_buffers"));

    wgpu::TextureDescriptor tDesc{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding,
        .size = {8, 8},
        .format = wgpu::TextureFormat::RGBA32Float,
    };
    wgpu::Texture tex = device.CreateTexture(&tDesc);

    wgpu::ResourceTableDescriptor tableDesc{.size = 2};
    wgpu::ResourceTable table = device.CreateResourceTable(&tableDesc);
    wgpu::TextureViewDescriptor sampledDesc{.usage = wgpu::TextureUsage::TextureBinding};
    wgpu::TextureViewDescriptor storageDesc{.usage = wgpu::TextureUsage::StorageBinding};
    wgpu::BindingResource sampledRes{.textureView = tex.CreateView(&sampledDesc)};
    wgpu::BindingResource storageRes{.textureView = tex.CreateView(&storageDesc)};
    ASSERT_EQ(wgpu::Status::Success, table.Update(0, &sampledRes));
    ASSERT_EQ(wgpu::Status::Success, table.Update(1, &storageRes));

    wgpu::ComputePipelineDescriptor writerDesc;
    writerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @compute @workgroup_size(8, 8)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let dst = getResource<texture_storage_2d<f32, write>>(1);
            textureStore(dst, gid.xy, vec4f(77.0, 0.0, 0.0, 1.0));
        }
    )");
    wgpu::ComputePipeline writerPipe = device.CreateComputePipeline(&writerDesc);

    // Heavy compute work in Encoder 2 so its GPU duration is >> Encoder 1 (~milliseconds).
    wgpu::ComputePipelineDescriptor readerDesc;
    readerDesc.compute.module = utils::CreateShaderModule(device, R"(
        enable chromium_experimental_resource_table;
        @group(0) @binding(0) var<storage, read_write> outVal : u32;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid : vec3u) {
            let src = getResource<texture_2d<f32>>(0);
            var acc = 0.0;
            for (var i = 0u; i < 32768u; i++) {
                acc += textureLoad(src, vec2u((i + gid.x) & 7u, ((i >> 3u) + gid.y) & 7u), 0).x;
            }
            if (gid.x == 0u && gid.y == 0u) {
                outVal = u32(acc / 32768.0 + 0.5);
            }
        }
    )");
    wgpu::ComputePipeline readerPipe = device.CreateComputePipeline(&readerDesc);

    wgpu::ComputePipelineDescriptor noopDesc;
    noopDesc.compute.module = utils::CreateShaderModule(device, R"(
        @group(0) @binding(0) var<storage, read> srcVal : u32;
        @group(0) @binding(1) var<storage, read_write> marker : u32;
        @compute @workgroup_size(1) fn main() { marker = srcVal + 1u; }
    )");
    wgpu::ComputePipeline noopPipe = device.CreateComputePipeline(&noopDesc);

    const std::array<uint32_t, 8> indData = {1u, 1u, 1u, 0u, 256u, 1u, 1u, 0u};
    wgpu::Buffer indBuf = utils::CreateBufferFromData(device, indData.data(), sizeof(indData),
                                                      wgpu::BufferUsage::Indirect);
    wgpu::BufferDescriptor outDesc{
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
        .size = sizeof(uint32_t),
    };
    wgpu::Buffer outBuf = device.CreateBuffer(&outDesc);
    wgpu::Buffer markerBuf = device.CreateBuffer(&outDesc);
    wgpu::BindGroup readerBg =
        utils::MakeBindGroup(device, readerPipe.GetBindGroupLayout(0), {{0, outBuf}});
    wgpu::BindGroup noopBg =
        utils::MakeBindGroup(device, noopPipe.GetBindGroupLayout(0), {{0, outBuf}, {1, markerBuf}});

    wgpu::QuerySetDescriptor qsDesc{
        .type = wgpu::QueryType::Timestamp,
        .count = 4,
    };
    wgpu::QuerySet qs = device.CreateQuerySet(&qsDesc);
    wgpu::BufferDescriptor resolveDesc{
        .usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc,
        .size = 4 * sizeof(uint64_t),
    };
    wgpu::Buffer resolveBuf = device.CreateBuffer(&resolveDesc);
    wgpu::BufferDescriptor readbackDesc{
        .usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead,
        .size = 4 * sizeof(uint64_t),
    };
    wgpu::Buffer readbackBuf = device.CreateBuffer(&readbackDesc);

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    wgpu::ComputePassDescriptorConcurrentDispatches concurrentExt;
    concurrentExt.concurrentDispatches = true;
    wgpu::PassTimestampWrites tsWrites1{
        .querySet = qs,
        .beginningOfPassWriteIndex = 0,
        .endOfPassWriteIndex = 1,
    };
    wgpu::ComputePassDescriptor passDesc1;
    passDesc1.nextInChain = &concurrentExt;
    passDesc1.timestampWrites = &tsWrites1;
    wgpu::ComputePassEncoder pass = encoder.BeginComputePass(&passDesc1);

    pass.SetResourceTable(table);
    pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::WritableUnsynchronized);
    pass.SetPipeline(writerPipe);
    pass.DispatchWorkgroupsIndirect(indBuf, 0u);
    pass.MemoryBarrier();
    pass.SetResourceUsage(table, tex, wgpu::ResourceTableUsage::ReadOnly);
    pass.SetPipeline(readerPipe);
    pass.SetBindGroup(0, readerBg);
    pass.DispatchWorkgroupsIndirect(indBuf, 16u);
    pass.End();

    wgpu::PassTimestampWrites tsWrites2{
        .querySet = qs,
        .beginningOfPassWriteIndex = 2,
        .endOfPassWriteIndex = 3,
    };
    wgpu::ComputePassDescriptor passDesc2;
    passDesc2.timestampWrites = &tsWrites2;
    wgpu::ComputePassEncoder pass2 = encoder.BeginComputePass(&passDesc2);
    pass2.SetPipeline(noopPipe);
    pass2.SetBindGroup(0, noopBg);
    pass2.DispatchWorkgroups(1);
    pass2.End();

    encoder.ResolveQuerySet(qs, 0, 4, resolveBuf, 0);
    encoder.CopyBufferToBuffer(resolveBuf, 0, readbackBuf, 0, 4 * sizeof(uint64_t));
    wgpu::CommandBuffer commands = encoder.Finish();
    queue.Submit(1, &commands);

    EXPECT_BUFFER_U32_EQ(77u, outBuf, 0);
    EXPECT_BUFFER_U32_EQ(78u, markerBuf, 0);

    MapAsyncAndWait(readbackBuf, wgpu::MapMode::Read, 0, 4 * sizeof(uint64_t));
    const uint64_t* ts = static_cast<const uint64_t*>(readbackBuf.GetConstMappedRange());
    const uint64_t pass1Duration = ts[1] - ts[0];
    const uint64_t gapToPass2 = ts[2] - ts[1];
    // Pass 1 includes the heavy 256-WG x 32K-iter loop in Encoder 2; the gap between Pass 1 end
    // and Pass 2 begin must NOT contain the heavy loop (i.e. pass1Duration > gapToPass2).
    EXPECT_GT(ts[0], 0u);
    EXPECT_GE(ts[1], ts[0]);
    EXPECT_GE(ts[2], ts[1]);
    EXPECT_GE(ts[3], ts[2]);
    EXPECT_GT(pass1Duration, gapToPass2)
        << "pass1Duration=" << pass1Duration << " gapToPass2=" << gapToPass2
        << " (ts=[" << ts[0] << ", " << ts[1] << ", " << ts[2] << ", " << ts[3] << "])";
    readbackBuf.Unmap();
}

DAWN_INSTANTIATE_TEST(ConcurrentComputePassTimestampTests, MetalBackend());


}  // anonymous namespace
}  // namespace dawn
