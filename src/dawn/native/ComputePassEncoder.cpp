// Copyright 2018 The Dawn & Tint Authors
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

#include "src/dawn/native/ComputePassEncoder.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>

#include "dawn/native/ObjectType_autogen.h"
#include "dawn/native/ValidationUtils_autogen.h"
#include "src/dawn/common/Math.h"
#include "src/dawn/common/Range.h"
#include "src/dawn/common/Strings.h"
#include "src/dawn/native/Adapter.h"
#include "src/dawn/native/BindGroup.h"
#include "src/dawn/native/BindGroupLayout.h"
#include "src/dawn/native/Buffer.h"
#include "src/dawn/native/ChainUtils.h"
#include "src/dawn/native/CommandEncoder.h"
#include "src/dawn/native/CommandValidation.h"
#include "src/dawn/native/Commands.h"
#include "src/dawn/native/ComputePipeline.h"
#include "src/dawn/native/Device.h"
#include "src/dawn/native/InternalPipelineStore.h"
#include "src/dawn/native/PassResourceUsageTracker.h"
#include "src/dawn/native/QuerySet.h"
#include "src/dawn/native/Queue.h"
#include "src/dawn/native/ResourceTable.h"
#include "src/dawn/native/Texture.h"
#include "src/dawn/native/utils/NativeHelpers.h"
#include "src/utils/compiler.h"

namespace dawn::native {

namespace {

ResultOrError<ComputePipelineBase*> GetOrCreateIndirectDispatchValidationPipeline(
    DeviceBase* device) {
    InternalPipelineStore* store = device->GetInternalPipelineStore();

    if (store->dispatchIndirectValidationPipeline != nullptr) {
        return store->dispatchIndirectValidationPipeline.Get();
    }

    // TODO(https://crbug.com/dawn/488346117): Use immediates instead of uniform.
    // TODO(https://crbug.com/dawn/1108): Propagate validation feedback from this
    // shader in various failure modes.
    // Type 'bool' cannot be used in address space 'uniform' as it is non-host-shareable.
    Ref<ShaderModuleBase> shaderModule;
    DAWN_TRY_ASSIGN(shaderModule, utils::CreateShaderModule(device, DAWN_MULTILINE(
        struct UniformParams {
            maxComputeWorkgroupsPerDimension: u32,
            clientOffsetInU32: u32,
            enableValidation: u32,
            duplicateNumWorkgroups: u32,
            linearIndexing: u32,
            overflowValue: u32,
        }

        struct IndirectParams {
            data: array<u32>
        }

        struct ValidatedParams {
            data: array<u32>
        }

        @group(0) @binding(0) var<uniform> uniformParams: UniformParams;
        @group(0) @binding(1) var<storage, read_write> clientParams: IndirectParams;
        @group(0) @binding(2) var<storage, read_write> validatedParams: ValidatedParams;

        @compute @workgroup_size(1, 1, 1)
        fn main() {
            var workgroups = vec3u(clientParams.data[uniformParams.clientOffsetInU32 + 0],
                                   clientParams.data[uniformParams.clientOffsetInU32 + 1],
                                   clientParams.data[uniformParams.clientOffsetInU32 + 2]);
            if (uniformParams.enableValidation > 0u) {
                var invalid = false;
                if (max(workgroups.x, max(workgroups.y, workgroups.z)) > uniformParams.maxComputeWorkgroupsPerDimension) {
                    invalid = true;
                } else if (uniformParams.linearIndexing > 0u) {
                    invalid |= workgroups.x > (uniformParams.overflowValue / workgroups.y);
                    let xy = workgroups.x * workgroups.y;
                    invalid |= xy > (uniformParams.overflowValue / workgroups.z);
                }

                if (invalid) {
                    workgroups = vec3u(0);
                }
            }
            validatedParams.data[0] = workgroups.x;
            validatedParams.data[1] = workgroups.y;
            validatedParams.data[2] = workgroups.z;
            if (uniformParams.duplicateNumWorkgroups > 0u) {
                validatedParams.data[3] = workgroups.x;
                validatedParams.data[4] = workgroups.y;
                validatedParams.data[5] = workgroups.z;
            }
        }
    )));

    Ref<BindGroupLayoutBase> bindGroupLayout;
    DAWN_TRY_ASSIGN(bindGroupLayout,
                    utils::MakeBindGroupLayout(
                        device,
                        {
                            {0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Uniform},
                            {1, wgpu::ShaderStage::Compute, kInternalStorageBufferBinding},
                            {2, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage},
                        },
                        /* allowInternalBinding */ true));

    Ref<PipelineLayoutBase> pipelineLayout;
    DAWN_TRY_ASSIGN(pipelineLayout, utils::MakeBasicPipelineLayout(device, bindGroupLayout));

    ComputePipelineDescriptor computePipelineDescriptor = {};
    computePipelineDescriptor.layout = pipelineLayout.Get();
    computePipelineDescriptor.compute.module = shaderModule.Get();
    computePipelineDescriptor.compute.entryPoint = "main";

    DAWN_TRY_ASSIGN(store->dispatchIndirectValidationPipeline,
                    device->CreateComputePipeline(&computePipelineDescriptor));

    return store->dispatchIndirectValidationPipeline.Get();
}

constexpr uint32_t kBatchedIndirectValidationWorkgroupSize = 64u;
constexpr uint32_t kBatchFlagEnableValidation = 1u << 0u;
constexpr uint32_t kBatchFlagDuplicateNumWorkgroups = 1u << 1u;
constexpr uint32_t kBatchFlagLinearIndexing = 1u << 2u;

struct BatchedDispatchHeader {
    uint32_t maxComputeWorkgroupsPerDimension;
    uint32_t numDispatches;
};
static_assert(sizeof(BatchedDispatchHeader) == 8u);

struct BatchedDispatchEntry {
    uint32_t clientOffsetInU32;
    uint32_t validatedOffsetInU32;
    uint32_t flags;
    uint32_t overflowValue;
};
static_assert(sizeof(BatchedDispatchEntry) == 16u);

ResultOrError<ComputePipelineBase*> GetOrCreateBatchedIndirectDispatchValidationPipeline(
    DeviceBase* device) {
    InternalPipelineStore* store = device->GetInternalPipelineStore();

    if (store->dispatchIndirectBatchedValidationPipeline != nullptr) {
        return store->dispatchIndirectBatchedValidationPipeline.Get();
    }

    Ref<ShaderModuleBase> shaderModule;
    DAWN_TRY_ASSIGN(shaderModule, utils::CreateShaderModule(device, DAWN_MULTILINE(
        const kBatchFlagEnableValidation = 1u;
        const kBatchFlagDuplicateNumWorkgroups = 2u;
        const kBatchFlagLinearIndexing = 4u;

        struct DispatchEntry {
            clientOffsetInU32: u32,
            validatedOffsetInU32: u32,
            flags: u32,
            overflowValue: u32,
        }

        struct BatchParams {
            maxComputeWorkgroupsPerDimension: u32,
            numDispatches: u32,
            entries: array<DispatchEntry>,
        }

        struct IndirectParams {
            data: array<u32>,
        }

        @group(0) @binding(0) var<storage, read> batchParams: BatchParams;
        @group(0) @binding(1) var<storage, read_write> clientParams: IndirectParams;
        @group(0) @binding(2) var<storage, read_write> validatedParams: IndirectParams;

        @compute @workgroup_size(64, 1, 1)
        fn main(@builtin(global_invocation_id) id: vec3u) {
            if (id.x >= batchParams.numDispatches) {
                return;
            }
            let entry = batchParams.entries[id.x];
            let inIdx = entry.clientOffsetInU32;
            var workgroups = vec3u(clientParams.data[inIdx + 0u],
                                   clientParams.data[inIdx + 1u],
                                   clientParams.data[inIdx + 2u]);
            if ((entry.flags & kBatchFlagEnableValidation) != 0u) {
                var invalid = false;
                if (max(workgroups.x, max(workgroups.y, workgroups.z)) >
                    batchParams.maxComputeWorkgroupsPerDimension) {
                    invalid = true;
                } else if ((entry.flags & kBatchFlagLinearIndexing) != 0u) {
                    invalid |= workgroups.x > (entry.overflowValue / workgroups.y);
                    let xy = workgroups.x * workgroups.y;
                    invalid |= xy > (entry.overflowValue / workgroups.z);
                }

                if (invalid) {
                    workgroups = vec3u(0u);
                }
            }
            let outIdx = entry.validatedOffsetInU32;
            validatedParams.data[outIdx + 0u] = workgroups.x;
            validatedParams.data[outIdx + 1u] = workgroups.y;
            validatedParams.data[outIdx + 2u] = workgroups.z;
            if ((entry.flags & kBatchFlagDuplicateNumWorkgroups) != 0u) {
                validatedParams.data[outIdx + 3u] = workgroups.x;
                validatedParams.data[outIdx + 4u] = workgroups.y;
                validatedParams.data[outIdx + 5u] = workgroups.z;
            }
        }
    )));

    Ref<BindGroupLayoutBase> bindGroupLayout;
    DAWN_TRY_ASSIGN(bindGroupLayout,
                    utils::MakeBindGroupLayout(
                        device,
                        {
                            {0, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::ReadOnlyStorage},
                            {1, wgpu::ShaderStage::Compute, kInternalStorageBufferBinding},
                            {2, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Storage},
                        },
                        /* allowInternalBinding */ true));

    Ref<PipelineLayoutBase> pipelineLayout;
    DAWN_TRY_ASSIGN(pipelineLayout, utils::MakeBasicPipelineLayout(device, bindGroupLayout));

    ComputePipelineDescriptor computePipelineDescriptor = {};
    computePipelineDescriptor.layout = pipelineLayout.Get();
    computePipelineDescriptor.compute.module = shaderModule.Get();
    computePipelineDescriptor.compute.entryPoint = "main";

    DAWN_TRY_ASSIGN(store->dispatchIndirectBatchedValidationPipeline,
                    device->CreateComputePipeline(&computePipelineDescriptor));

    return store->dispatchIndirectBatchedValidationPipeline.Get();
}

}  // namespace

ComputePassEncoder::ComputePassEncoder(DeviceBase* device,
                                       const ComputePassDescriptor* descriptor,
                                       CommandEncoder* commandEncoder,
                                       EncodingContext* encodingContext)
    : ProgrammableEncoder(device, descriptor->label, encodingContext),
      mUsageTracker(device->GetNextPassTrackerID()),
      mCommandEncoder(commandEncoder) {
    UnpackedPtr<ComputePassDescriptor> unpacked = Unpack(descriptor);
    if (auto* concurrentExt = unpacked.Get<ComputePassDescriptorConcurrentDispatches>()) {
        mConcurrentDispatches = concurrentExt->concurrentDispatches;
    }
    mUseBatchedIndirectValidation =
        mConcurrentDispatches && NeedsIndirectGPUValidation() &&
        !GetBatchedIndirectDispatchValidationDisabled();
    if (mUseBatchedIndirectValidation) {
        // Commit BeginComputePassCmd so Segment 0 starts in a clean CommandAllocator.
        mEncodingContext->CommitPendingCommands();
    }
    GetObjectTrackingList()->Track(this);
}

ComputePassEncoder::~ComputePassEncoder() {
    mEncodingContext = nullptr;
}

// static
Ref<ComputePassEncoder> ComputePassEncoder::Create(DeviceBase* device,
                                                   const ComputePassDescriptor* descriptor,
                                                   CommandEncoder* commandEncoder,
                                                   EncodingContext* encodingContext) {
    return AcquireRef(new ComputePassEncoder(device, descriptor, commandEncoder, encodingContext));
}

ComputePassEncoder::ComputePassEncoder(DeviceBase* device,
                                       CommandEncoder* commandEncoder,
                                       EncodingContext* encodingContext,
                                       ErrorTag errorTag,
                                       StringView label)
    : ProgrammableEncoder(device, encodingContext, errorTag, label),
      mUsageTracker(kInvalidPassTrackerID),
      mCommandEncoder(commandEncoder) {}

// static
Ref<ComputePassEncoder> ComputePassEncoder::MakeError(DeviceBase* device,
                                                      CommandEncoder* commandEncoder,
                                                      EncodingContext* encodingContext,
                                                      StringView label) {
    return AcquireRef(
        new ComputePassEncoder(device, commandEncoder, encodingContext, ObjectBase::kError, label));
}

void ComputePassEncoder::DestroyImpl(DestroyReason reason) {
    mCommandBufferState.End();
    mSegmentStartState.End();
    mPendingIndirectDispatches.clear();
    mSegmentDispatchUsages.clear();
    mUseBatchedIndirectValidation = false;
    mUsageTracker = ComputePassResourceUsageTracker(kInvalidPassTrackerID);

    // Ensure that the pass has exited. This is done for passes only since validation requires
    // they exit before destruction while bundles do not.
    mEncodingContext->EnsurePassExited(this);
}

ObjectType ComputePassEncoder::GetType() const {
    return ObjectType::ComputePassEncoder;
}

void ComputePassEncoder::APIEnd() {
    if (mEnded && IsValidationEnabled()) {
        GetDevice()->HandleEncoderError(DAWN_VALIDATION_ERROR("%s was already ended.", this));
        return;
    }

    mEnded = true;
    mCommandBufferState.End();

    if (mEncodingContext->TryEncode(
            this,
            [&](CommandAllocator* allocator) -> MaybeUnknownError {
                if (IsValidationEnabled()) {
                    DAWN_TRY(ValidateProgrammableEncoderEnd());
                }

                DAWN_TRY(FlushConcurrentIndirectSegment());
                mSegmentStartState.End();

                allocator->Allocate<EndComputePassCmd>(Command::EndComputePass);

                return {};
            },
            "encoding %s.End().", this)) {
        mEncodingContext->ExitComputePass(this, mUsageTracker.AcquireResourceUsage());
    } else {
        mPendingIndirectDispatches.clear();
        mSegmentDispatchUsages.clear();
        mSegmentStartState.End();
    }
}

void ComputePassEncoder::APIDispatchWorkgroups(uint32_t workgroupCountX,
                                               uint32_t workgroupCountY,
                                               uint32_t workgroupCountZ) {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeValError {
            if (IsValidationEnabled()) {
                if (workgroupCountX == 0 || workgroupCountY == 0 || workgroupCountZ == 0) {
                    GetDevice()->EmitWarningOnce(absl::StrFormat(
                        "Calling %s.DispatchWorkgroups with a workgroup count of 0 is unusual.",
                        this));
                }

                DAWN_TRY(mCommandBufferState.ValidateCanDispatch());

                uint32_t maxComputeWorkgroupsPerDimension =
                    GetDevice()->GetLimits().v1.maxComputeWorkgroupsPerDimension;

                DAWN_INVALID_IF(
                    workgroupCountX > maxComputeWorkgroupsPerDimension,
                    "Dispatch workgroup count X (%u) exceeds max compute "
                    "workgroups per dimension (%u).%s",
                    workgroupCountX, maxComputeWorkgroupsPerDimension,
                    DAWN_INCREASE_LIMIT_MESSAGE(GetDevice()->GetAdapter()->GetLimits().v1,
                                                maxComputeWorkgroupsPerDimension, workgroupCountX));

                DAWN_INVALID_IF(
                    workgroupCountY > maxComputeWorkgroupsPerDimension,
                    "Dispatch workgroup count Y (%u) exceeds max compute "
                    "workgroups per dimension (%u).%s",
                    workgroupCountY, maxComputeWorkgroupsPerDimension,
                    DAWN_INCREASE_LIMIT_MESSAGE(GetDevice()->GetAdapter()->GetLimits().v1,
                                                maxComputeWorkgroupsPerDimension, workgroupCountY));

                DAWN_INVALID_IF(
                    workgroupCountZ > maxComputeWorkgroupsPerDimension,
                    "Dispatch workgroup count Z (%u) exceeds max compute "
                    "workgroups per dimension (%u).%s",
                    workgroupCountZ, maxComputeWorkgroupsPerDimension,
                    DAWN_INCREASE_LIMIT_MESSAGE(GetDevice()->GetAdapter()->GetLimits().v1,
                                                maxComputeWorkgroupsPerDimension, workgroupCountZ));

                auto pipeline = mCommandBufferState.GetComputePipeline();
                if (pipeline->UsesLinearIndexing()) {
                    // Validate without assumptions on the range of the various uint32_t limits, as
                    // they may be increased from default values.
                    const auto wgSize = pipeline->GetWorkgroupSize();
                    const uint64_t wgInvocations =
                        pipeline->UsesGlobalInvocationIndex()
                            ? wgSize.width * wgSize.height * wgSize.depthOrArrayLayers
                            : 1u;
                    const uint64_t factorWGAndX = wgInvocations * workgroupCountX;
                    const uint64_t factorYAndZ =
                        static_cast<uint64_t>(workgroupCountY) * workgroupCountZ;
                    bool overflow = factorWGAndX > std::numeric_limits<uint32_t>::max();
                    overflow |= factorYAndZ > std::numeric_limits<uint32_t>::max();
                    overflow |= factorWGAndX * factorYAndZ > std::numeric_limits<uint32_t>::max();
                    DAWN_INVALID_IF(
                        overflow,
                        "Dispatch using linear_indexing built-in value would "
                        "exceed unsigned 32-bit range. (num WGs = [%u, %u, %u], wg size "
                        "= [%u, %u, %u])",
                        workgroupCountX, workgroupCountY, workgroupCountZ, wgSize.width,
                        wgSize.height, wgSize.depthOrArrayLayers);
                }

                if (!GetDevice()->HasFlexibleTextureViews()) {
                    DAWN_TRY(mCommandBufferState.ValidateNoDifferentTextureViewsOnSameTexture());
                }
            }

            // Record the synchronization scope for Dispatch, which is just the current
            // bindgroups and resource table.
            AddDispatchSyncScope();

            DispatchCmd* dispatch = allocator->Allocate<DispatchCmd>(Command::Dispatch);
            dispatch->x = workgroupCountX;
            dispatch->y = workgroupCountY;
            dispatch->z = workgroupCountZ;

            return {};
        },
        "encoding %s.DispatchWorkgroups(%u, %u, %u).", this, workgroupCountX, workgroupCountY,
        workgroupCountZ);
}

ResultOrError<std::pair<Ref<BufferBase>, uint64_t>>
ComputePassEncoder::TransformIndirectDispatchBuffer(Ref<BufferBase> indirectBuffer,
                                                    uint64_t indirectOffset) {
    DeviceBase* device = GetDevice();
    // This function creates new resources, need to lock the Device.
    // TODO(crbug.com/dawn/1618): In future, all temp resources should be created at Command Submit
    // time, so the locking would be removed from here at that point.
    auto deviceGuard = GetDevice()->GetGuard();

    const bool shouldDuplicateNumWorkgroups =
        device->ShouldDuplicateNumWorkgroupsForDispatchIndirect(
            mCommandBufferState.GetComputePipeline());
    if (!IsValidationEnabled() && !shouldDuplicateNumWorkgroups) {
        return std::make_pair(indirectBuffer, indirectOffset);
    }
    const bool usesLinearIndexing = mCommandBufferState.GetComputePipeline()->UsesLinearIndexing();
    const bool usesGlobalIndex =
        mCommandBufferState.GetComputePipeline()->UsesGlobalInvocationIndex();
    const auto wgSize = mCommandBufferState.GetComputePipeline()->GetWorkgroupSize();
    const uint32_t wgInvocations = wgSize.width * wgSize.height * wgSize.depthOrArrayLayers;
    uint32_t overflowValue = std::numeric_limits<uint32_t>::max();
    if (usesGlobalIndex) {
        overflowValue /= wgInvocations;
    }

    // Save the previous command buffer state so it can be restored after the
    // validation inserts additional commands.
    CommandBufferStateTracker previousState = mCommandBufferState;

    auto* const store = device->GetInternalPipelineStore();

    Ref<ComputePipelineBase> validationPipeline;
    DAWN_TRY_ASSIGN(validationPipeline, GetOrCreateIndirectDispatchValidationPipeline(device));

    Ref<BindGroupLayoutBase> layout;
    DAWN_TRY_ASSIGN(layout, validationPipeline->GetBindGroupLayout(0));

    uint32_t storageBufferOffsetAlignment = device->GetLimits().v1.minStorageBufferOffsetAlignment;

    // Let the offset be the indirectOffset, aligned down to |storageBufferOffsetAlignment|.
    const uint32_t clientOffsetFromAlignedBoundary = indirectOffset % storageBufferOffsetAlignment;
    const uint64_t clientOffsetAlignedDown = indirectOffset - clientOffsetFromAlignedBoundary;
    const uint64_t clientIndirectBindingOffset = clientOffsetAlignedDown;

    // Let the size of the binding be the additional offset, plus the size.
    const uint64_t clientIndirectBindingSize =
        kDispatchIndirectSize + clientOffsetFromAlignedBoundary;

    // Neither 'enableValidation' nor 'duplicateNumWorkgroups' can be declared as 'bool' as
    // currently in WGSL type 'bool' cannot be used in address space 'uniform' as 'it is
    // non-host-shareable'.
    struct UniformParams {
        uint32_t maxComputeWorkgroupsPerDimension;
        uint32_t clientOffsetInU32;
        uint32_t enableValidation;
        uint32_t duplicateNumWorkgroups;
        uint32_t linearIndexing;
        uint32_t overflowValue;
    };

    // Create a uniform buffer to hold parameters for the shader.
    Ref<BufferBase> uniformBuffer;
    {
        UniformParams params = {};
        params.maxComputeWorkgroupsPerDimension =
            device->GetLimits().v1.maxComputeWorkgroupsPerDimension;
        params.clientOffsetInU32 = clientOffsetFromAlignedBoundary / sizeof(uint32_t);
        params.enableValidation = static_cast<uint32_t>(IsValidationEnabled());
        params.duplicateNumWorkgroups = static_cast<uint32_t>(shouldDuplicateNumWorkgroups);
        params.linearIndexing = static_cast<uint32_t>(usesLinearIndexing);
        params.overflowValue = overflowValue;

        DAWN_TRY_ASSIGN(uniformBuffer,
                        utils::CreateBufferFromData(device, wgpu::BufferUsage::Uniform, {params}));
    }

    // Reserve space in the scratch buffer to hold the validated indirect params.
    ScratchBuffer& scratchBuffer = store->scratchIndirectStorage;
    const uint64_t scratchBufferSize =
        shouldDuplicateNumWorkgroups ? 2 * kDispatchIndirectSize : kDispatchIndirectSize;
    uint64_t scratchOffset = 0;
    if (mConcurrentDispatches) {
        const uint64_t sliceStride = Align(scratchBufferSize, storageBufferOffsetAlignment);
        scratchOffset = mNextIndirectScratchOffset;
        mNextIndirectScratchOffset += sliceStride;
        const uint64_t required = std::max(scratchOffset + scratchBufferSize, 16 * sliceStride);
        const uint64_t minCapacity = IsPowerOfTwo(required) ? required : NextPowerOfTwo(required);
        DAWN_TRY(scratchBuffer.EnsureCapacity(minCapacity));
    } else {
        DAWN_TRY(scratchBuffer.EnsureCapacity(scratchBufferSize));
    }
    Ref<BufferBase> validatedIndirectBuffer = scratchBuffer.GetBuffer();

    Ref<BindGroupBase> validationBindGroup;
    DAWN_ASSERT(indirectBuffer->GetInternalUsage() & kInternalStorageBuffer);
    DAWN_TRY_ASSIGN(validationBindGroup,
                    utils::MakeBindGroup(device, layout,
                                         {
                                             {0, uniformBuffer},
                                             {1, indirectBuffer, clientIndirectBindingOffset,
                                              clientIndirectBindingSize},
                                             {2, validatedIndirectBuffer, scratchOffset,
                                              scratchBufferSize},
                                         },
                                         UsageValidationMode::Internal));

    // Issue commands to validate the indirect buffer.
    APISetPipeline(validationPipeline.Get());
    APISetBindGroup(0, validationBindGroup.Get());
    APIDispatchWorkgroups(1);

    // Restore the state.
    RestoreCommandBufferState(std::move(previousState));

    // Return the new indirect buffer and indirect buffer offset.
    return std::make_pair(std::move(validatedIndirectBuffer), scratchOffset);
}

MaybeError ComputePassEncoder::FlushConcurrentIndirectSegment() {
    MaybeError res = FlushConcurrentIndirectSegmentImpl();
    if (res.IsError()) {
        mPendingIndirectDispatches.clear();
        mSegmentDispatchUsages.clear();
        mSegmentStartState.End();
    }
    return res;
}

MaybeError ComputePassEncoder::FlushConcurrentIndirectSegmentImpl() {
    if (!mUseBatchedIndirectValidation) {
        return {};
    }

    if (mPendingIndirectDispatches.empty()) {
        for (SyncScopeResourceUsage& scope : mSegmentDispatchUsages) {
            mUsageTracker.AddDispatch(std::move(scope));
        }
        mSegmentDispatchUsages.clear();
        mEncodingContext->CommitPendingCommands();
        return {};
    }

    DeviceBase* device = GetDevice();
    auto deviceGuard = device->GetGuard();

    auto* const store = device->GetInternalPipelineStore();
    Ref<ComputePipelineBase> validationPipeline;
    DAWN_TRY_ASSIGN(validationPipeline, GetOrCreateBatchedIndirectDispatchValidationPipeline(device));

    Ref<BindGroupLayoutBase> layout;
    DAWN_TRY_ASSIGN(layout, validationPipeline->GetBindGroupLayout(0));

    const uint32_t storageBufferOffsetAlignment =
        device->GetLimits().v1.minStorageBufferOffsetAlignment;
    const uint64_t maxStorageBindingSize = device->GetLimits().v1.maxStorageBufferBindingSize;
    const uint32_t maxWorkgroupsPerDim =
        device->GetLimits().v1.maxComputeWorkgroupsPerDimension;
    const uint64_t maxEntriesByDispatch =
        static_cast<uint64_t>(maxWorkgroupsPerDim) * kBatchedIndirectValidationWorkgroupSize;
    const uint64_t maxEntriesByBatchBuffer =
        (maxStorageBindingSize - sizeof(BatchedDispatchHeader)) / sizeof(BatchedDispatchEntry);
    const size_t maxEntriesPerBatch = static_cast<size_t>(std::min(
        {maxEntriesByDispatch, maxEntriesByBatchBuffer,
         uint64_t{std::numeric_limits<uint32_t>::max()}}));

    // Sort pending indirect dispatches by (clientIndirectBuffer, clientIndirectOffset) so all
    // entries sharing an indirect buffer are coalesced into minimal batched validation dispatches
    // with contiguous scratch slots.
    std::vector<size_t> order(mPendingIndirectDispatches.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const PendingIndirectDispatch& ea = mPendingIndirectDispatches[a];
        const PendingIndirectDispatch& eb = mPendingIndirectDispatches[b];
        if (ea.clientIndirectBuffer.Get() != eb.clientIndirectBuffer.Get()) {
            return ea.clientIndirectBuffer.Get() < eb.clientIndirectBuffer.Get();
        }
        return ea.clientIndirectOffset < eb.clientIndirectOffset;
    });

    uint64_t segmentScratchCursor = mNextIndirectScratchOffset;
    for (size_t idx : order) {
        PendingIndirectDispatch& entry = mPendingIndirectDispatches[idx];
        entry.scratchOffset = segmentScratchCursor;
        segmentScratchCursor += Align(static_cast<uint64_t>(entry.scratchSize), uint64_t{16});
    }

    ScratchBuffer& scratchBuffer = store->scratchIndirectStorage;
    const uint64_t required = std::max(segmentScratchCursor, uint64_t{4096});
    const uint64_t maxBufferSize = device->GetLimits().v1.maxBufferSize;
    uint64_t minCapacity = IsPowerOfTwo(required) ? required : NextPowerOfTwo(required);
    if (required <= maxBufferSize && minCapacity > maxBufferSize) {
        minCapacity = maxBufferSize;
    }
    DAWN_TRY(scratchBuffer.EnsureCapacity(minCapacity));
    Ref<BufferBase> validatedIndirectBuffer = scratchBuffer.GetBuffer();

    struct PreparedBatch {
        Ref<BindGroupBase> bindGroup;
        uint32_t workgroupCount = 1;
    };
    std::vector<PreparedBatch> preparedBatches;

    size_t i = 0;
    while (i < order.size()) {
        const PendingIndirectDispatch& first = mPendingIndirectDispatches[order[i]];
        BufferBase* clientBuf = first.clientIndirectBuffer.Get();
        DAWN_ASSERT(clientBuf->GetInternalUsage() & kInternalStorageBuffer);

        const uint64_t clientBindOffset =
            first.clientIndirectOffset -
            (first.clientIndirectOffset % storageBufferOffsetAlignment);
        const uint64_t scratchBindOffset =
            first.scratchOffset - (first.scratchOffset % storageBufferOffsetAlignment);
        uint64_t maxClientEnd = first.clientIndirectOffset + kDispatchIndirectSize;
        uint64_t maxScratchEnd = first.scratchOffset + first.scratchSize;

        size_t j = i + 1;
        while (j < order.size() && (j - i) < maxEntriesPerBatch) {
            const PendingIndirectDispatch& next = mPendingIndirectDispatches[order[j]];
            if (next.clientIndirectBuffer.Get() != clientBuf) {
                break;
            }
            const uint64_t nextClientEnd = next.clientIndirectOffset + kDispatchIndirectSize;
            const uint64_t nextScratchEnd = next.scratchOffset + next.scratchSize;
            if (nextClientEnd - clientBindOffset > maxStorageBindingSize ||
                nextScratchEnd - scratchBindOffset > maxStorageBindingSize) {
                break;
            }
            maxClientEnd = std::max(maxClientEnd, nextClientEnd);
            maxScratchEnd = std::max(maxScratchEnd, nextScratchEnd);
            ++j;
        }

        const uint32_t batchCount = static_cast<uint32_t>(j - i);
        const uint64_t clientBindSize = maxClientEnd - clientBindOffset;
        const uint64_t scratchBindSize = maxScratchEnd - scratchBindOffset;

        std::vector<std::byte> batchBytes(sizeof(BatchedDispatchHeader) +
                                          static_cast<size_t>(batchCount) *
                                              sizeof(BatchedDispatchEntry));
        BatchedDispatchHeader header = {
            .maxComputeWorkgroupsPerDimension = maxWorkgroupsPerDim,
            .numDispatches = batchCount,
        };
        std::memcpy(batchBytes.data(), &header, sizeof(header));
        for (size_t k = i; k < j; ++k) {
            const PendingIndirectDispatch& e = mPendingIndirectDispatches[order[k]];
            BatchedDispatchEntry de = {
                .clientOffsetInU32 =
                    static_cast<uint32_t>((e.clientIndirectOffset - clientBindOffset) /
                                          sizeof(uint32_t)),
                .validatedOffsetInU32 =
                    static_cast<uint32_t>((e.scratchOffset - scratchBindOffset) / sizeof(uint32_t)),
                .flags = e.flags,
                .overflowValue = e.overflowValue,
            };
            std::memcpy(batchBytes.data() + sizeof(BatchedDispatchHeader) +
                            (k - i) * sizeof(BatchedDispatchEntry),
                        &de, sizeof(de));
        }

        const uint64_t batchByteSize = static_cast<uint64_t>(batchBytes.size());
        const uint64_t alignedBatchSize =
            Align(batchByteSize, static_cast<uint64_t>(storageBufferOffsetAlignment));
        const ExecutionSerial pendingSerial = device->GetQueue()->GetPendingCommandSerial();
        const ExecutionSerial completedSerial = device->GetQueue()->GetCompletedCommandSerial();

        Ref<BufferBase> batchParamsBuffer;
        uint64_t batchParamsOffset = 0;
        if (store->activeBatchParamsChunk < store->dispatchIndirectBatchParamsPool.size()) {
            auto& activeChunk = store->dispatchIndirectBatchParamsPool[store->activeBatchParamsChunk];
            // Only bump-allocate from the active chunk within the SAME ExecutionSerial so Metal
            // Blit UploadData never writes into an MTLBuffer that a prior in-flight GPU frame is
            // still reading (avoiding cross-frame whole-buffer WAR hazard stalls).
            if (activeChunk.buffer != nullptr &&
                activeChunk.lastUsedSerial == pendingSerial &&
                activeChunk.cursor + alignedBatchSize <= activeChunk.size) {
                batchParamsBuffer = activeChunk.buffer;
                batchParamsOffset = activeChunk.cursor;
                activeChunk.cursor += alignedBatchSize;
            }
        }
        if (batchParamsBuffer == nullptr) {
            for (size_t ci = 0; ci < store->dispatchIndirectBatchParamsPool.size(); ++ci) {
                auto& cand = store->dispatchIndirectBatchParamsPool[ci];
                // Require BOTH the encode-time lastUsedSerial AND the submit-time BufferBase
                // GetLastUsageSerial() to be completed (and strictly < pendingSerial), plus
                // refcount == 1 (only the pool holds a ref), so a chunk recorded in serial S and
                // submitted in a later serial S+1 (then released while S+1 is in flight) is never
                // overwritten by UploadData while still being read on the GPU.
                if (cand.buffer != nullptr && cand.size >= alignedBatchSize) {
                    const ExecutionSerial bufLastUsed = cand.buffer->GetLastUsageSerial();
                    if (cand.lastUsedSerial <= completedSerial &&
                        cand.lastUsedSerial < pendingSerial &&
                        bufLastUsed <= completedSerial &&
                        bufLastUsed < pendingSerial &&
                        cand.buffer->GetRefCountForTesting() == 1) {
                        batchParamsBuffer = cand.buffer;
                        batchParamsOffset = 0;
                        cand.cursor = alignedBatchSize;
                        cand.lastUsedSerial = pendingSerial;
                        store->activeBatchParamsChunk = ci;
                        break;
                    }
                }
            }
        }
        if (batchParamsBuffer == nullptr) {
            const uint64_t minChunkSize = std::max(uint64_t{65536}, alignedBatchSize);
            const uint64_t chunkSize =
                IsPowerOfTwo(minChunkSize) ? minChunkSize : NextPowerOfTwo(minChunkSize);
            BufferDescriptor chunkDesc;
            chunkDesc.label = "DispatchIndirectValidationBatchParamsRing";
            chunkDesc.size = chunkSize;
            chunkDesc.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            DAWN_TRY_ASSIGN(batchParamsBuffer, device->CreateBuffer(&chunkDesc));
            store->dispatchIndirectBatchParamsPool.push_back(
                {batchParamsBuffer, chunkSize, alignedBatchSize, pendingSerial});
            store->activeBatchParamsChunk = store->dispatchIndirectBatchParamsPool.size() - 1;
            batchParamsOffset = 0;
        }
        DAWN_TRY(batchParamsBuffer->UploadData(batchParamsOffset, batchBytes));

        Ref<BindGroupBase> validationBindGroup;
        DAWN_TRY_ASSIGN(
            validationBindGroup,
            utils::MakeBindGroup(device, layout,
                                 {
                                     {0, batchParamsBuffer, batchParamsOffset, batchByteSize},
                                     {1, clientBuf, clientBindOffset, clientBindSize},
                                     {2, validatedIndirectBuffer, scratchBindOffset,
                                      scratchBindSize},
                                 },
                                 UsageValidationMode::Internal));

        const uint32_t workgroupCount =
            (batchCount + kBatchedIndirectValidationWorkgroupSize - 1u) /
            kBatchedIndirectValidationWorkgroupSize;
        preparedBatches.push_back({std::move(validationBindGroup), workgroupCount});
        i = j;
    }

    // All fallible GPU resource allocations succeeded; patch commands and splice prefix
    // validation dispatches + single scratch barrier ahead of the segment's user commands.
    mUsageTracker.AddReferencedBuffer(validatedIndirectBuffer.Get());
    for (PendingIndirectDispatch& entry : mPendingIndirectDispatches) {
        entry.cmd->indirectBuffer = validatedIndirectBuffer;
        entry.cmd->indirectOffset = entry.scratchOffset;
        entry.cmd->needsIndirectBufferBarrier = false;

        SyncScopeResourceUsage& scope = mSegmentDispatchUsages[entry.segmentUsageIndex];
        scope.buffers.push_back(validatedIndirectBuffer.Get());
        scope.bufferSyncInfos.push_back(
            {kIndirectBufferForBackendResourceTracking, wgpu::ShaderStage::None});
    }

    CommandAllocator segmentCommands = mEncodingContext->TakePendingCommands();
    CommandAllocator* prefix = mEncodingContext->GetPendingCommands();

    {
        SetComputePipelineCmd* pipeCmd =
            prefix->Allocate<SetComputePipelineCmd>(Command::SetComputePipeline);
        pipeCmd->pipeline = validationPipeline;
    }

    for (const PreparedBatch& batch : preparedBatches) {
        RecordSetBindGroup(prefix, BindGroupIndex{0u}, batch.bindGroup.Get(), {});
        DispatchCmd* dispCmd = prefix->Allocate<DispatchCmd>(Command::Dispatch);
        dispCmd->x = batch.workgroupCount;
        dispCmd->y = 1u;
        dispCmd->z = 1u;

        mUsageTracker.AddResourcesReferencedByBindGroup(batch.bindGroup.Get());
        DispatchResourceUsageTracker valScope;
        valScope.AddBindGroup(batch.bindGroup.Get());
        mUsageTracker.AddDispatch(valScope.AcquireSyncScopeUsage());
    }

    {
        ComputePassIndirectBufferBarrierCmd* barCmd =
            prefix->Allocate<ComputePassIndirectBufferBarrierCmd>(
                Command::ComputePassIndirectBufferBarrier);
        barCmd->buffer = validatedIndirectBuffer;
    }

    // Restore the command-buffer state that was active at the start of this segment so any
    // inherited pipeline or bind groups remain intact for segmentCommands.
    if (mSegmentStartState.HasPipeline()) {
        SetComputePipelineCmd* restorePipe =
            prefix->Allocate<SetComputePipelineCmd>(Command::SetComputePipeline);
        restorePipe->pipeline = mSegmentStartState.GetComputePipeline();
    }
    for (auto bgIdx : Range(kMaxBindGroupsTyped)) {
        BindGroupBase* bg = mSegmentStartState.GetBindGroup(bgIdx);
        if (bg != nullptr) {
            RecordSetBindGroup(prefix, bgIdx, bg, mSegmentStartState.GetDynamicOffsets(bgIdx));
        }
    }

    mEncodingContext->CommitPendingCommands();
    mEncodingContext->AppendCommittedCommands(std::move(segmentCommands));

    for (SyncScopeResourceUsage& scope : mSegmentDispatchUsages) {
        mUsageTracker.AddDispatch(std::move(scope));
    }
    mSegmentDispatchUsages.clear();
    mPendingIndirectDispatches.clear();
    mNextIndirectScratchOffset = segmentScratchCursor;
    return {};
}

void ComputePassEncoder::APIDispatchWorkgroupsIndirect(BufferBase* indirectBuffer,
                                                       uint64_t indirectOffset) {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeUnknownError {
            if (IsValidationEnabled()) {
                DAWN_TRY(GetDevice()->ValidateObject(indirectBuffer));
                DAWN_TRY(ValidateCanUseAs(indirectBuffer, wgpu::BufferUsage::Indirect));
                DAWN_TRY(mCommandBufferState.ValidateCanDispatch());

                DAWN_INVALID_IF(indirectOffset % 4 != 0,
                                "Indirect offset (%u) is not a multiple of 4.", indirectOffset);

                DAWN_INVALID_IF(
                    indirectOffset >= indirectBuffer->GetSize() ||
                        indirectOffset + kDispatchIndirectSize > indirectBuffer->GetSize(),
                    "Indirect offset (%u) and dispatch size (%u) exceeds the indirect buffer "
                    "size (%u).",
                    indirectOffset, kDispatchIndirectSize, indirectBuffer->GetSize());

                if (!GetDevice()->HasFlexibleTextureViews()) {
                    DAWN_TRY(mCommandBufferState.ValidateNoDifferentTextureViewsOnSameTexture());
                }
            }

            DispatchResourceUsageTracker scope;
            mUsageTracker.AddReferencedBuffer(indirectBuffer);
            Ref<BufferBase> indirectBufferRef = indirectBuffer;

            bool needsIndirectBufferBarrier = false;
            if (mUseBatchedIndirectValidation) {
                DeviceBase* device = GetDevice();
                ComputePipelineBase* pipeline = mCommandBufferState.GetComputePipeline();
                const bool shouldDuplicateNumWorkgroups =
                    device->ShouldDuplicateNumWorkgroupsForDispatchIndirect(pipeline);
                const bool enableValidation = IsValidationEnabled();

                if (!enableValidation && !shouldDuplicateNumWorkgroups) {
                    scope.BufferUsedAs(
                        indirectBuffer,
                        wgpu::BufferUsage::Indirect | kIndirectBufferForBackendResourceTracking);
                    AddDispatchSyncScope(std::move(scope));

                    DispatchIndirectCmd* dispatch =
                        allocator->Allocate<DispatchIndirectCmd>(Command::DispatchIndirect);
                    dispatch->indirectBuffer = std::move(indirectBufferRef);
                    dispatch->indirectOffset = indirectOffset;
                    dispatch->needsIndirectBufferBarrier = false;
                    return {};
                }

                const bool usesLinearIndexing = pipeline->UsesLinearIndexing();
                const bool usesGlobalIndex = pipeline->UsesGlobalInvocationIndex();
                const auto wgSize = pipeline->GetWorkgroupSize();
                const uint32_t wgInvocations =
                    wgSize.width * wgSize.height * wgSize.depthOrArrayLayers;
                uint32_t overflowValue = std::numeric_limits<uint32_t>::max();
                if (usesGlobalIndex) {
                    overflowValue /= wgInvocations;
                }

                uint32_t flags = 0u;
                if (enableValidation) {
                    flags |= kBatchFlagEnableValidation;
                }
                if (shouldDuplicateNumWorkgroups) {
                    flags |= kBatchFlagDuplicateNumWorkgroups;
                }
                if (usesLinearIndexing) {
                    flags |= kBatchFlagLinearIndexing;
                }

                // Track the client indirect buffer for frontend validation now; the validated
                // scratch buffer tracking entry will be attached when this segment flushes.
                scope.BufferUsedAs(indirectBuffer, kIndirectBufferForFrontendValidation);
                AddDispatchSyncScope(std::move(scope));
                const size_t usageIndex = mSegmentDispatchUsages.size() - 1u;

                DispatchIndirectCmd* dispatch =
                    allocator->Allocate<DispatchIndirectCmd>(Command::DispatchIndirect);
                dispatch->indirectBuffer = indirectBuffer;
                dispatch->indirectOffset = indirectOffset;
                dispatch->needsIndirectBufferBarrier = false;

                PendingIndirectDispatch pending = {};
                pending.cmd = dispatch;
                pending.clientIndirectBuffer = std::move(indirectBufferRef);
                pending.clientIndirectOffset = indirectOffset;
                pending.scratchSize = static_cast<uint32_t>(shouldDuplicateNumWorkgroups
                                                                ? 2 * kDispatchIndirectSize
                                                                : kDispatchIndirectSize);
                pending.flags = flags;
                pending.overflowValue = overflowValue;
                pending.segmentUsageIndex = usageIndex;
                mPendingIndirectDispatches.push_back(std::move(pending));
                return {};
            }

            if (NeedsIndirectGPUValidation()) {
                // Get applied indirect buffer with necessary changes on the original indirect
                // buffer. For example,
                // - Validate each indirect dispatch with a single dispatch to copy the indirect
                //   buffer params into a scratch buffer if they're valid, and otherwise zero them
                //   out.
                // - Duplicate all the indirect dispatch parameters to support @num_workgroups on
                //   D3D12.
                // - Directly return the original indirect dispatch buffer if we don't need any
                //   transformations on it.
                DAWN_TRY_ASSIGN(std::tie(indirectBufferRef, indirectOffset),
                                TransformIndirectDispatchBuffer(indirectBufferRef, indirectOffset));

                // If we have created a new scratch dispatch indirect buffer in
                // TransformIndirectDispatchBuffer(), we need to track it in mUsageTracker.
                if (indirectBufferRef.Get() != indirectBuffer) {
                    needsIndirectBufferBarrier = mConcurrentDispatches;
                    // |indirectBufferRef| was replaced with a scratch buffer, so we just need to
                    // track it for backend resource tracking and not for frontend validation.
                    scope.BufferUsedAs(indirectBufferRef.Get(),
                                       kIndirectBufferForBackendResourceTracking);
                    mUsageTracker.AddReferencedBuffer(indirectBufferRef.Get());

                    // Then we can just track indirectBuffer for frontend validation and ignore its
                    // indirect buffer usage in backend resource tracking.
                    scope.BufferUsedAs(indirectBuffer, kIndirectBufferForFrontendValidation);
                } else {
                    scope.BufferUsedAs(
                        indirectBuffer,
                        wgpu::BufferUsage::Indirect | kIndirectBufferForBackendResourceTracking);
                }
            } else {
                scope.BufferUsedAs(indirectBuffer, wgpu::BufferUsage::Indirect);
            }

            AddDispatchSyncScope(std::move(scope));

            DispatchIndirectCmd* dispatch =
                allocator->Allocate<DispatchIndirectCmd>(Command::DispatchIndirect);
            dispatch->indirectBuffer = std::move(indirectBufferRef);
            dispatch->indirectOffset = indirectOffset;
            dispatch->needsIndirectBufferBarrier = needsIndirectBufferBarrier;
            return {};
        },
        "encoding %s.DispatchWorkgroupsIndirect(%s, %u).", this, indirectBuffer, indirectOffset);
}

void ComputePassEncoder::APISetPipeline(ComputePipelineBase* pipeline) {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeValError {
            if (IsValidationEnabled()) {
                DAWN_TRY(GetDevice()->ValidateObject(pipeline));
            }

            mCommandBufferState.SetComputePipeline(pipeline);

            SetComputePipelineCmd* cmd =
                allocator->Allocate<SetComputePipelineCmd>(Command::SetComputePipeline);
            cmd->pipeline = pipeline;

            return {};
        },
        "encoding %s.SetPipeline(%s).", this, pipeline);
}

void ComputePassEncoder::APISetResourceTable(ResourceTableBase* table) {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeValError {
            if (GetDevice()->IsValidationEnabled()) {
                DAWN_INVALID_IF(
                    !GetDevice()->HasFeature(Feature::ChromiumExperimentalSamplingResourceTable) &&
                        !GetDevice()->HasFeature(
                            Feature::ChromiumExperimentalHeterogeneousResourceTable),
                    "setResourceTable requires the %s or %s feature enabled.",
                    wgpu::FeatureName::ChromiumExperimentalSamplingResourceTable,
                    wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
                if (table) {
                    DAWN_TRY(GetDevice()->ValidateObject(table));
                }
            }

            mCommandBufferState.SetResourceTable(table);
            if (table) {
                // Add table for submit validation. Note that we add the currently used table to the
                // usage tracker in AddDispatchSyncScope for command processing.
                mUsageTracker.AddReferencedResourceTable(table);
            }

            SetResourceTableCmd* cmd =
                allocator->Allocate<SetResourceTableCmd>(Command::SetResourceTable);
            cmd->table = table;
            return {};
        },
        "encoding %s.SetResourceTable(%s).", this, table);
}

void ComputePassEncoder::APISetResourceUsage(ResourceTableBase* table,
                                             TextureBase* texture,
                                             wgpu::ResourceTableUsage usage) {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeUnknownError {
            if (GetDevice()->IsValidationEnabled()) {
                DAWN_INVALID_IF(
                    !GetDevice()->HasFeature(
                        Feature::ChromiumExperimentalHeterogeneousResourceTable),
                    "setResourceUsage requires the %s feature enabled.",
                    wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
                DAWN_TRY(GetDevice()->ValidateObject(table));
                DAWN_TRY(GetDevice()->ValidateObject(texture));
                DAWN_TRY(ValidateResourceTableUsage(usage));
            }

            DAWN_TRY(FlushConcurrentIndirectSegment());

            mUsageTracker.AddReferencedResourceTable(table);

            SetResourceTableUsageCmd* cmd =
                allocator->Allocate<SetResourceTableUsageCmd>(Command::SetResourceTableUsage);
            cmd->table = table;
            cmd->texture = texture;
            cmd->usage = usage;

            if (mUseBatchedIndirectValidation) {
                mEncodingContext->CommitPendingCommands();
                mSegmentStartState = mCommandBufferState;
            }
            return {};
        },
        "encoding %s.SetResourceUsage(%s, %s, %s).", this, table, texture, usage);
}

void ComputePassEncoder::APISetBufferUsage(ResourceTableBase* table,
                                           BufferBase* buffer,
                                           wgpu::ResourceTableUsage usage) {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeUnknownError {
            if (GetDevice()->IsValidationEnabled()) {
                DAWN_INVALID_IF(
                    !GetDevice()->HasFeature(
                        Feature::ChromiumExperimentalHeterogeneousResourceTable),
                    "setBufferUsage requires the %s feature enabled.",
                    wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
                DAWN_TRY(GetDevice()->ValidateObject(table));
                DAWN_TRY(GetDevice()->ValidateObject(buffer));
                DAWN_INVALID_IF(!(buffer->GetUsage() & wgpu::BufferUsage::Storage),
                                "Buffer %s usage (%s) does not include %s.", buffer,
                                buffer->GetUsage(), wgpu::BufferUsage::Storage);
                DAWN_TRY(ValidateResourceTableUsage(usage));
            }

            DAWN_TRY(FlushConcurrentIndirectSegment());

            mUsageTracker.AddReferencedResourceTable(table);

            SetResourceTableBufferUsageCmd* cmd =
                allocator->Allocate<SetResourceTableBufferUsageCmd>(
                    Command::SetResourceTableBufferUsage);
            cmd->table = table;
            cmd->buffer = buffer;
            cmd->usage = usage;

            if (mUseBatchedIndirectValidation) {
                mEncodingContext->CommitPendingCommands();
                mSegmentStartState = mCommandBufferState;
            }
            return {};
        },
        "encoding %s.SetBufferUsage(%s, %s, %s).", this, table, buffer, usage);
}

void ComputePassEncoder::APIMemoryBarrier() {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeUnknownError {
            if (IsValidationEnabled()) {
                const bool hasConcurrentFeature =
                    GetDevice()->HasFeature(Feature::ChromiumExperimentalConcurrentExecution);
                const bool hasHeteroTableFeature = GetDevice()->HasFeature(
                    Feature::ChromiumExperimentalHeterogeneousResourceTable);
                DAWN_INVALID_IF(
                    !hasConcurrentFeature && !hasHeteroTableFeature,
                    "memoryBarrier requires the %s or %s feature enabled.",
                    wgpu::FeatureName::ChromiumExperimentalConcurrentExecution,
                    wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
                DAWN_INVALID_IF(
                    !mConcurrentDispatches && !hasHeteroTableFeature,
                    "memoryBarrier can only be called on a compute pass with concurrentDispatches "
                    "enabled (unless %s is enabled).",
                    wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
            }

            DAWN_TRY(FlushConcurrentIndirectSegment());

            allocator->Allocate<ComputePassMemoryBarrierCmd>(Command::ComputePassMemoryBarrier);
            if (mUseBatchedIndirectValidation) {
                mEncodingContext->CommitPendingCommands();
                mSegmentStartState = mCommandBufferState;
                if (mNextIndirectScratchOffset >= 65536u) {
                    mNextIndirectScratchOffset = 0u;
                }
            } else {
                mNextIndirectScratchOffset = 0u;
            }
            return {};
        },
        "encoding %s.MemoryBarrier().", this);
}

void ComputePassEncoder::APISetBindGroup(uint32_t groupIndexIn,
                                         BindGroupBase* group,
                                         ityp::span<BindingIndex, const uint32_t> dynamicOffsets) {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeValError {
            BindGroupIndex groupIndex(groupIndexIn);

            if (IsValidationEnabled()) {
                DAWN_TRY(ValidateSetBindGroup(groupIndex, group, dynamicOffsets));
            }

            if (group == nullptr) {
                mCommandBufferState.UnsetBindGroup(groupIndex);
            } else {
                mUsageTracker.AddResourcesReferencedByBindGroup(group);
                RecordSetBindGroup(allocator, groupIndex, group, dynamicOffsets);
                mCommandBufferState.SetBindGroup(groupIndex, group, dynamicOffsets);
            }

            return {};
        },
        "encoding %s.SetBindGroup(%u, %s, %u, ...).", this, groupIndexIn, group,
        dynamicOffsets.size());
}

void ComputePassEncoder::APISetImmediates(uint32_t offset, Span<const std::byte> data) {
    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeValError {
            if (IsValidationEnabled()) {
                DAWN_TRY(ValidateSetImmediates(offset, data.size()));
            }

            RecordSetImmediates(allocator, offset, data);
            mCommandBufferState.SetImmediateData(offset, data.size());
            return {};
        },
        "encoding %s.SetImmediates(%u, %u, ...).", this, offset, data.size());
}

void ComputePassEncoder::APIWriteTimestamp(QuerySetBase* querySet, uint32_t queryIndexUntyped) {
    QueryIndex queryIndex{queryIndexUntyped};

    mEncodingContext->TryEncode(
        this,
        [&](CommandAllocator* allocator) -> MaybeUnknownError {
            if (IsValidationEnabled()) {
                DAWN_TRY(ValidateTimestampQuery(
                    GetDevice(), querySet, queryIndex,
                    Feature::ChromiumExperimentalTimestampQueryInsidePasses));
            }

            DAWN_TRY(FlushConcurrentIndirectSegment());

            mCommandEncoder->TrackUsedQuerySet(querySet);

            WriteTimestampCmd* cmd =
                allocator->Allocate<WriteTimestampCmd>(Command::WriteTimestamp);
            cmd->querySet = querySet;
            cmd->queryIndex = queryIndex;

            if (mUseBatchedIndirectValidation) {
                mEncodingContext->CommitPendingCommands();
                mSegmentStartState = mCommandBufferState;
            }
            return {};
        },
        "encoding %s.WriteTimestamp(%s, %u).", this, querySet, queryIndex);
}

void ComputePassEncoder::AddDispatchSyncScope(DispatchResourceUsageTracker scope) {
    PipelineLayoutBase* layout = mCommandBufferState.GetPipelineLayout();
    for (BindGroupIndex i : layout->GetBindGroupLayoutsMask()) {
        scope.AddBindGroup(mCommandBufferState.GetBindGroup(i));
    }
    if (mCommandBufferState.GetPipelineLayout()->UsesResourceTable()) {
        ResourceTableBase* table = mCommandBufferState.GetResourceTable();
        DAWN_ASSERT(table != nullptr);
        scope.SetUsedResourceTable(table);
        if (mCommandBufferState.GetComputePipeline()->UsesResourceTableTextures()) {
            scope.MarkResourceTableTexturesUsed();
        }
    }
    if (mUseBatchedIndirectValidation) {
        mSegmentDispatchUsages.push_back(scope.AcquireSyncScopeUsage());
    } else {
        mUsageTracker.AddDispatch(scope.AcquireSyncScopeUsage());
    }
}

void ComputePassEncoder::RestoreCommandBufferState(CommandBufferStateTracker state) {
    // Encode commands for the backend to restore the pipeline and bind groups.
    if (state.HasPipeline()) {
        APISetPipeline(state.GetComputePipeline());
    }
    for (auto i : Range(kMaxBindGroupsTyped)) {
        BindGroupBase* bg = state.GetBindGroup(i);
        if (bg != nullptr) {
            APISetBindGroup(static_cast<uint32_t>(i), bg, state.GetDynamicOffsets(i));
        }
    }

    // Restore the frontend state tracking information.
    mCommandBufferState = std::move(state);
}

CommandBufferStateTracker* ComputePassEncoder::GetCommandBufferStateTrackerForTesting() {
    return &mCommandBufferState;
}

}  // namespace dawn::native
