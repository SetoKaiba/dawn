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

#include "src/dawn/native/ResourceTable.h"

#include <limits>
#include <utility>

#include "dawn/native/ValidationUtils_autogen.h"
#include "src/dawn/common/Enumerator.h"
#include "src/dawn/common/MatchVariant.h"
#include "src/dawn/common/Range.h"
#include "src/dawn/native/Buffer.h"
#include "src/dawn/native/Device.h"
#include "src/dawn/native/Queue.h"
#include "src/dawn/native/ResourceTableDefaultResources.h"
#include "src/dawn/native/Texture.h"
#include "src/utils/compiler.h"
#include "tint/tint.h"

namespace dawn::native {

namespace {

bool ComputeSlotVisible(bool baseVisible, wgpu::ResourceTableUsage usage, bool isStorageSlot) {
    if (!baseVisible) {
        return false;
    }
    switch (usage) {
        case wgpu::ResourceTableUsage::None:
            return false;
        case wgpu::ResourceTableUsage::ReadOnly:
            return !isStorageSlot;
        case wgpu::ResourceTableUsage::Writable:
        case wgpu::ResourceTableUsage::WritableUnsynchronized:
            return isStorageSlot;
    }
    DAWN_UNREACHABLE();
}

tint::ResourceType ComputeBufferTypeId(wgpu::ResourceTableUsage usage, bool visible) {
    if (!visible) {
        return tint::ResourceType::kEmpty;
    }
    switch (usage) {
        case wgpu::ResourceTableUsage::None:
            return tint::ResourceType::kEmpty;
        case wgpu::ResourceTableUsage::ReadOnly:
            return tint::ResourceType::kStorageBuffer_read;
        case wgpu::ResourceTableUsage::Writable:
        case wgpu::ResourceTableUsage::WritableUnsynchronized:
            return tint::ResourceType::kStorageBuffer_read_write;
    }
    DAWN_UNREACHABLE();
}

bool SameVisibilityAndResidency(wgpu::ResourceTableUsage a, wgpu::ResourceTableUsage b) {
    return (a == wgpu::ResourceTableUsage::Writable &&
            b == wgpu::ResourceTableUsage::WritableUnsynchronized) ||
           (a == wgpu::ResourceTableUsage::WritableUnsynchronized &&
            b == wgpu::ResourceTableUsage::Writable);
}

// Helper to retrieve a Ref<T> out of a variant. Returns an empty Ref if the variant doesn't hold
// Ref<T>, otherwise it returns the variant value.
template <typename T, typename Variant>
Ref<T> GetRef(Variant&& variant) {
    auto* p = std::get_if<Ref<T>>(&variant);
    if (!p) {
        return {};
    }
    return *p;
}

MaybeValError ValidateBindingResource(const DeviceBase* device, const BindingResource* resource) {
    DAWN_INVALID_IF(resource->nextInChain != nullptr, "nextInChain is not null.");

    uint32_t resourceCount = uint32_t{resource->buffer != nullptr} +
                             uint32_t{resource->textureView != nullptr} +
                             uint32_t{resource->sampler != nullptr};
    DAWN_INVALID_IF(resourceCount != 1,
                    "%i resources are specified (when there must be exactly 1).", resourceCount);

    if (BufferBase* buffer = resource->buffer) {
        DAWN_INVALID_IF(
            !device->HasFeature(Feature::ChromiumExperimentalHeterogeneousResourceTable),
            "Storage buffers in a resource table require the %s feature enabled.",
            wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
        DAWN_TRY(device->ValidateObject(buffer));
        DAWN_INVALID_IF(!(buffer->GetUsage() & wgpu::BufferUsage::Storage),
                        "Buffer %s usage (%s) does not include %s.", buffer, buffer->GetUsage(),
                        wgpu::BufferUsage::Storage);

        uint64_t bufferSize = buffer->GetSize();
        DAWN_INVALID_IF(resource->offset > bufferSize,
                        "Buffer %s binding offset (%u) exceeds buffer size (%u).", buffer,
                        resource->offset, bufferSize);
        DAWN_INVALID_IF(resource->offset % 4 != 0,
                        "Buffer %s binding offset (%u) is not a multiple of 4.", buffer,
                        resource->offset);

        uint64_t effectiveSize =
            (resource->size == wgpu::kWholeSize) ? (bufferSize - resource->offset) : resource->size;
        DAWN_INVALID_IF(effectiveSize < 4,
                        "Buffer %s binding size (%u) must be at least 4 bytes.", buffer,
                        effectiveSize);
        DAWN_INVALID_IF(effectiveSize % 4 != 0,
                        "Buffer %s binding size (%u) is not a multiple of 4.", buffer,
                        effectiveSize);
        DAWN_INVALID_IF(effectiveSize > bufferSize - resource->offset,
                        "Buffer %s binding range [%u, %u) exceeds buffer size (%u).", buffer,
                        resource->offset, resource->offset + effectiveSize, bufferSize);
        DAWN_INVALID_IF(effectiveSize > std::numeric_limits<uint32_t>::max(),
                        "Buffer %s binding size (%u) exceeds maximum 32-bit byte length.", buffer,
                        effectiveSize);
    } else if (TextureViewBase* view = resource->textureView) {
        // TODO(https://issues.chromium.org/473444515): Support texel buffers in FullResourceTable.
        DAWN_TRY(device->ValidateObject(view));

        Aspect aspect = view->GetAspects();
        DAWN_INVALID_IF(!HasOneBit(aspect),
                        "Multiple aspects (%s) selected in %s. Expected only 1.", aspect, view);

        wgpu::TextureUsage viewUsage = view->GetUsage() & kTextureViewOnlyUsages;
        if (viewUsage == wgpu::TextureUsage::StorageBinding &&
            device->HasFeature(Feature::ChromiumExperimentalHeterogeneousResourceTable)) {
            DAWN_INVALID_IF(view->GetTexture()->IsMultisampledTexture(),
                            "Multisampled storage texture %s is not supported in a resource table.",
                            view);
            DAWN_INVALID_IF(view->GetLevelCount() != 1,
                            "Storage texture %s mipLevelCount (%u) expected to be 1.", view,
                            view->GetLevelCount());
            DAWN_INVALID_IF(!view->IsSwizzleIdentity(),
                            "Swizzle of storage texture %s must be identity.", view);
            switch (view->GetDimension()) {
                case wgpu::TextureViewDimension::e1D:
                case wgpu::TextureViewDimension::e2D:
                case wgpu::TextureViewDimension::e2DArray:
                case wgpu::TextureViewDimension::e3D:
                    break;
                default:
                    return DAWN_VALIDATION_ERROR(
                        "Storage texture %s dimension (%s) is not supported in a resource table.",
                        view, view->GetDimension());
            }
            const Format& format = view->GetFormat();
            DAWN_INVALID_IF(
                !format.SupportsWriteOnlyStorageUsage() && !format.SupportsReadWriteStorageUsage(),
                "Storage texture %s format (%s) does not support writable storage usage.", view,
                format.format);
        } else {
            DAWN_INVALID_IF(viewUsage != wgpu::TextureUsage::TextureBinding,
                            "%s's usages (%s) are not exactly %s.", view, viewUsage,
                            wgpu::TextureUsage::TextureBinding);
        }

        DAWN_INVALID_IF(view->IsYCbCr(), "%s is YCbCr.", view);
    } else if (SamplerBase* sampler = resource->sampler) {
        DAWN_TRY(device->ValidateObject(sampler));
        DAWN_INVALID_IF(sampler->IsYCbCr(), "%s is YCbCr.", sampler);
    } else {
        DAWN_UNREACHABLE();
    }

    return {};
}

}  // anonymous namespace

MaybeValError ValidateResourceTableDescriptor(const DeviceBase* device,
                                              const ResourceTableDescriptor* descriptor) {
    DAWN_CHECK(descriptor);

    DAWN_INVALID_IF(
        !device->HasFeature(Feature::ChromiumExperimentalSamplingResourceTable) &&
            !device->HasFeature(Feature::ChromiumExperimentalHeterogeneousResourceTable),
        "Resource table used without the %s or %s feature enabled.",
        wgpu::FeatureName::ChromiumExperimentalSamplingResourceTable,
        wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);

    DAWN_INVALID_IF(descriptor->nextInChain != nullptr, "nextInChain is not nullptr.");

    return {};
}

ResourceTableBase::ResourceTableBase(DeviceBase* device, const ResourceTableDescriptor* descriptor)
    : ApiObjectBase(device, descriptor->label), mAPISize(ResourceTableSlot(descriptor->size)) {
    mSlots.resize(mAPISize + ResourceTableDefaultResources::GetCount());
    // This checks that the default SlotState constructor used in the resize operation will
    // initialize with the typeId of an empty slot.
    DAWN_ASSERT(ComputeTypeId({}) == SlotState{}.typeId);

    GetObjectTrackingList()->Track(this);
}

ResourceTableBase::ResourceTableBase(DeviceBase* device,
                                     const ResourceTableDescriptor* descriptor,
                                     ObjectBase::ErrorTag tag)
    : ApiObjectBase(device, tag, descriptor->label) {
    // Create the vector of SlotState even for an error resource table because we need to do state
    // tracking used for the validation of synchronous errors. However skip creating it for tables
    // above the limit because that's a special error case caught on the content-timeline as well.
    if (descriptor->size <= kMaxResourceTableSize) {
        mAPISize = ResourceTableSlot(descriptor->size);
        mSlots.resize(mAPISize);
    } else {
        mDestroyed = true;
    }
}

// static
Ref<ResourceTableBase> ResourceTableBase::MakeError(DeviceBase* device,
                                                    const ResourceTableDescriptor* descriptor) {
    return AcquireRef(new ResourceTableBase(device, descriptor, ObjectBase::kError));
}

ObjectType ResourceTableBase::GetType() const {
    return ObjectType::ResourceTable;
}

ResourceTableSlot ResourceTableBase::GetAPISize() const {
    return mAPISize;
}

ResourceTableSlot ResourceTableBase::GetSizeWithDefaultResources() const {
    return mSlots.size();
}

BufferBase* ResourceTableBase::GetMetadataBuffer() const {
    DAWN_CHECK(!mDestroyed);
    return mMetadataBuffer.Get();
}

bool ResourceTableBase::IsDestroyed() const {
    return mDestroyed;
}

MaybeValError ResourceTableBase::ValidateCanUseInSubmitNow() const {
    DAWN_CHECK(!IsError());
    DAWN_INVALID_IF(IsDestroyed(), "%s used while destroyed.", this);
    return {};
}

MaybeError ResourceTableBase::InitializeBase() {
    DeviceBase* device = GetDevice();

    // Create a storage buffer that will hold the shader-visible metadata for the dynamic array.
    // Standard layout:    [0] = mAPISize, [1 .. totalSlots] = typeId, [1+totalSlots .. 2*totalSlots] = byte_size.
    // Interleaved layout: [0] = mAPISize, [1] = 0, [2 + 2*slot] = typeId, [2 + 2*slot + 1] = byte_size.
    uint32_t totalSlots = uint32_t{GetSizeWithDefaultResources()};
    const bool interleaved = UseInterleavedMetadata();
    BufferDescriptor metadataDesc{
        .label = "resource table metadata",
        .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst,
        .size = sizeof(uint32_t) * ((interleaved ? 2u : 1u) + 2u * totalSlots),
        .mappedAtCreation = true,
    };
    DAWN_TRY_ASSIGN(mMetadataBuffer, device->CreateBuffer(&metadataDesc));

    // Initialize the metadata buffer with the arrayLength and a bunch of zeroes that correspond to
    // empty entries.
    static_assert(tint::ResourceType{} == tint::ResourceType::kEmpty);
    // TODO(https://crbug.com/435317394): We could rely on zero initialization if it is enabled, and
    // also apply the initial dirty slots in this mapping instead of on the first use of the
    // resource table.
    Span<uint32_t> data = mMetadataBuffer->GetMappedRangeSpan<uint32_t>();
    // Store APISize at element 0 in the metadata buffer, which will be used in the shader to index
    // default resources at APISize + resource type index.
    data[0] = uint32_t{mAPISize};
    std::ranges::fill(data.subspan(1), 0u);
    DAWN_TRY(mMetadataBuffer->Unmap());

    // Add the default resources at the end of the table.
    ResourceTableDefaultResources* defaultResources;
    DAWN_TRY_ASSIGN(defaultResources, device->GetOrCreateResourceTableDefaultsResource());

    for (auto [i, defaultResource] : Enumerate(defaultResources->GetResources())) {
        BindingResource entryContents;
        MatchVariant(
            defaultResource,
            [&](Ref<TextureViewBase> view) { entryContents.textureView = view.Get(); },
            [&](Ref<SamplerBase> sampler) { entryContents.sampler = sampler.Get(); },
            [&](Ref<BufferBase> buffer) {
                entryContents.buffer = buffer.Get();
                entryContents.offset = 0;
                entryContents.size = buffer->GetSize();
            });
        Update(mAPISize + i, &entryContents);
    }

    return {};
}

void ResourceTableBase::DestroyImpl(DestroyReason reason) {
    DAWN_CHECK(!mDestroyed);

    for (auto [texture, _] : mTextureState) {
        texture->RemoveResourceTableUse(this);
    }
    for (auto [buffer, _] : mBufferState) {
        buffer->RemoveResourceTableUse(this);
    }

    mSlots.clear();
    mDirtySlots.clear();
    mTextureState.clear();
    mBufferState.clear();
    mTextureUsages.clear();
    mBufferUsages.clear();
    mDirtyStateTextures.clear();
    mDirtyStateBuffers.clear();

    if (mMetadataBuffer != nullptr) {
        mMetadataBuffer->Destroy();
        mMetadataBuffer = nullptr;
    }

    mDestroyed = true;
}

void ResourceTableBase::APIDestroy() {
    // Handle error objects directly because Destroy() will skip calling DestroyImpl for them.
    if (IsError()) {
        mSlots.clear();
        mDirtySlots.clear();
        mTextureState.clear();
        mBufferState.clear();
        mTextureUsages.clear();
        mBufferUsages.clear();
        mDirtyStateTextures.clear();
        mDirtyStateBuffers.clear();
        mDestroyed = true;
    } else {
        Destroy();
    }
}

wgpu::Status ResourceTableBase::APIUpdate(uint32_t slotIn, const BindingResource* resource) {
    ResourceTableSlot slot = ResourceTableSlot(slotIn);
    if (!IsValidSlot(slot)) {
        return wgpu::Status::Error;
    }

    // Prevent replacing a slot that may be in use by the GPU.
    if (mSlots[slot].availableAfter > GetDevice()->GetQueue()->GetCompletedCommandSerial()) {
        return wgpu::Status::Error;
    }

    UpdateWithDeviceValidation(slot, resource, "Update");
    return wgpu::Status::Success;
}

uint32_t ResourceTableBase::APIInsert(const BindingResource* resource) {
    if (IsDestroyed()) {
        return wgpu::kInvalidBinding;
    }

    // TODO(https://crbug.com/435317394): This is O(n) in the number of slots. We could make it
    // O(logN) with a heap of the free slots that's maintained over time.
    ExecutionSerial completedSerial = GetDevice()->GetQueue()->GetCompletedCommandSerial();
    for (ResourceTableSlot slot : Range(mAPISize)) {
        if (mSlots[slot].availableAfter > completedSerial) {
            continue;
        }

        UpdateWithDeviceValidation(slot, resource, "Insert");
        return uint32_t{slot};
    }

    // No slot found, return the invalid binding.
    return wgpu::kInvalidBinding;
}

wgpu::Status ResourceTableBase::APIRemove(uint32_t slotIn) {
    ResourceTableSlot slot = ResourceTableSlot(slotIn);
    if (!IsValidSlot(slot)) {
        return wgpu::Status::Error;
    }

    // Always remove the slot, even if a validation error happens, so that we match client-side
    // validation.
    Remove(slot);

    std::ignore = GetDevice()->ConsumedError(GetDevice()->ValidateObject(this),
                                             "validating %s.Remove(%u)", this, slot);
    return wgpu::Status::Success;
}

uint32_t ResourceTableBase::APIGetSize() const {
    return uint32_t{mAPISize};
}

void ResourceTableBase::APISetResourceUsage(TextureBase* texture, wgpu::ResourceTableUsage usage) {
    if (GetDevice()->ConsumedError(
            ([&]() -> MaybeValError {
                DAWN_INVALID_IF(
                    !GetDevice()->HasFeature(
                        Feature::ChromiumExperimentalHeterogeneousResourceTable),
                    "setResourceUsage requires the %s feature enabled.",
                    wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
                DAWN_TRY(GetDevice()->ValidateObject(this));
                DAWN_INVALID_IF(IsDestroyed(), "%s is destroyed.", this);
                DAWN_TRY(GetDevice()->ValidateObject(texture));
                DAWN_TRY(ValidateResourceTableUsage(usage));
                return {};
            })(),
            "validating %s.SetResourceUsage(%s, %s)", this, texture, usage)) {
        return;
    }

    ApplyResourceUsage(texture, usage);
}

void ResourceTableBase::APISetBufferUsage(BufferBase* buffer, wgpu::ResourceTableUsage usage) {
    if (GetDevice()->ConsumedError(
            ([&]() -> MaybeValError {
                DAWN_INVALID_IF(
                    !GetDevice()->HasFeature(
                        Feature::ChromiumExperimentalHeterogeneousResourceTable),
                    "setBufferUsage requires the %s feature enabled.",
                    wgpu::FeatureName::ChromiumExperimentalHeterogeneousResourceTable);
                DAWN_TRY(GetDevice()->ValidateObject(this));
                DAWN_INVALID_IF(IsDestroyed(), "%s is destroyed.", this);
                DAWN_TRY(GetDevice()->ValidateObject(buffer));
                DAWN_INVALID_IF(!(buffer->GetUsage() & wgpu::BufferUsage::Storage),
                                "Buffer %s usage (%s) does not include %s.", buffer,
                                buffer->GetUsage(), wgpu::BufferUsage::Storage);
                DAWN_TRY(ValidateResourceTableUsage(usage));
                return {};
            })(),
            "validating %s.SetBufferUsage(%s, %s)", this, buffer, usage)) {
        return;
    }

    ApplyBufferUsage(buffer, usage);
}

void ResourceTableBase::ApplyResourceUsage(TextureBase* texture, wgpu::ResourceTableUsage usage) {
    if (mDestroyed || texture == nullptr || texture->IsDestroyed()) {
        return;
    }

    wgpu::ResourceTableUsage prevUsage = GetTextureUsage(texture);
    if (prevUsage == usage) {
        return;
    }

    if (usage == wgpu::ResourceTableUsage::ReadOnly) {
        mTextureUsages.erase(texture);
    } else {
        mTextureUsages[texture] = usage;
    }

    // Switching between Writable and WritableUnsynchronized keeps identical slot visibility and
    // Metal residency; only HasSynchronizedWritableResources() changes.
    if (!SameVisibilityAndResidency(prevUsage, usage)) {
        ++mUsageGeneration;
        if (mTextureState.contains(texture)) {
            mDirtyStateTextures.insert(texture);
        }
    }
}

void ResourceTableBase::ApplyBufferUsage(BufferBase* buffer, wgpu::ResourceTableUsage usage) {
    if (mDestroyed || buffer == nullptr || buffer->IsDestroyed()) {
        return;
    }

    wgpu::ResourceTableUsage prevUsage = GetBufferUsage(buffer);
    if (prevUsage == usage) {
        return;
    }

    if (usage == wgpu::ResourceTableUsage::ReadOnly) {
        mBufferUsages.erase(buffer);
    } else {
        mBufferUsages[buffer] = usage;
    }

    if (!SameVisibilityAndResidency(prevUsage, usage)) {
        ++mUsageGeneration;
        if (mBufferState.contains(buffer)) {
            mDirtyStateBuffers.insert(buffer);
        }
    }
}

wgpu::ResourceTableUsage ResourceTableBase::GetTextureUsage(const TextureBase* texture) const {
    auto iter = mTextureUsages.find(texture);
    if (iter == mTextureUsages.end()) {
        return wgpu::ResourceTableUsage::ReadOnly;
    }
    return iter->second;
}

wgpu::ResourceTableUsage ResourceTableBase::GetBufferUsage(const BufferBase* buffer) const {
    auto iter = mBufferUsages.find(buffer);
    if (iter == mBufferUsages.end()) {
        return wgpu::ResourceTableUsage::ReadOnly;
    }
    return iter->second;
}

bool ResourceTableBase::HasWritableTextures() const {
    for (const auto& [texture, usage] : mTextureUsages) {
        if ((usage == wgpu::ResourceTableUsage::Writable ||
             usage == wgpu::ResourceTableUsage::WritableUnsynchronized) &&
            mTextureState.contains(const_cast<TextureBase*>(texture))) {
            return true;
        }
    }
    return false;
}

bool ResourceTableBase::HasWritableBuffers() const {
    for (const auto& [buffer, usage] : mBufferUsages) {
        if ((usage == wgpu::ResourceTableUsage::Writable ||
             usage == wgpu::ResourceTableUsage::WritableUnsynchronized) &&
            mBufferState.contains(const_cast<BufferBase*>(buffer))) {
            return true;
        }
    }
    return false;
}

bool ResourceTableBase::HasSynchronizedWritableResources() const {
    for (const auto& [texture, usage] : mTextureUsages) {
        if (usage == wgpu::ResourceTableUsage::Writable &&
            mTextureState.contains(const_cast<TextureBase*>(texture))) {
            return true;
        }
    }
    for (const auto& [buffer, usage] : mBufferUsages) {
        if (usage == wgpu::ResourceTableUsage::Writable &&
            mBufferState.contains(const_cast<BufferBase*>(buffer))) {
            return true;
        }
    }
    return false;
}

bool ResourceTableBase::HasPendingUpdates() const {
    return !mDirtySlots.empty() || !mDirtyStateTextures.empty() || !mDirtyStateBuffers.empty();
}

bool ResourceTableBase::HasPendingUpdatesFor(
    const absl::flat_hash_set<TextureBase*>& writableTextures,
    const absl::flat_hash_set<BufferBase*>& writableBuffers) const {
    if (!mDirtySlots.empty()) {
        return true;
    }
    for (TextureBase* texture : mDirtyStateTextures) {
        if (!writableTextures.contains(texture)) {
            return true;
        }
    }
    for (BufferBase* buffer : mDirtyStateBuffers) {
        if (!writableBuffers.contains(buffer)) {
            return true;
        }
    }
    return false;
}

uint64_t ResourceTableBase::GetUsageGeneration() const {
    return mUsageGeneration;
}

// static
tint::ResourceType ResourceTableBase::ComputeTypeId(const Resource& resource) {
    return MatchVariant(
        resource, [&](std::monostate) { return tint::ResourceType::kEmpty; },
        [&](const BufferBinding&) { return tint::ResourceType::kStorageBuffer_read; },
        [&](const Ref<SamplerBase>& sampler) {
            if (sampler->IsComparison()) {
                return tint::ResourceType::kSampler_comparison;
            }
            if (sampler->IsFiltering()) {
                return tint::ResourceType::kSampler_filtering;
            }
            return tint::ResourceType::kSampler_non_filtering;
        },
        [&](const Ref<TextureViewBase>& view) {
            const TextureBase* texture = view->GetTexture();
            if ((view->GetUsage() & wgpu::TextureUsage::StorageBinding) &&
                !(view->GetUsage() & wgpu::TextureUsage::TextureBinding)) {
                const Format& format = view->GetFormat();
                const auto& aspect_info = format.GetAspectInfo(view->GetAspects());
                bool readWrite = format.SupportsReadWriteStorageUsage();
                switch (aspect_info.baseType) {
                    case TextureComponentType::Float:
                        switch (view->GetDimension()) {
                            case wgpu::TextureViewDimension::e1D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage1d_f32_read_write
                                           : tint::ResourceType::kTextureStorage1d_f32_write;
                            case wgpu::TextureViewDimension::e2D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage2d_f32_read_write
                                           : tint::ResourceType::kTextureStorage2d_f32_write;
                            case wgpu::TextureViewDimension::e2DArray:
                                return readWrite
                                           ? tint::ResourceType::
                                                 kTextureStorage2dArray_f32_read_write
                                           : tint::ResourceType::kTextureStorage2dArray_f32_write;
                            case wgpu::TextureViewDimension::e3D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage3d_f32_read_write
                                           : tint::ResourceType::kTextureStorage3d_f32_write;
                            default:
                                DAWN_UNREACHABLE();
                        }
                    case TextureComponentType::Sint:
                        switch (view->GetDimension()) {
                            case wgpu::TextureViewDimension::e1D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage1d_i32_read_write
                                           : tint::ResourceType::kTextureStorage1d_i32_write;
                            case wgpu::TextureViewDimension::e2D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage2d_i32_read_write
                                           : tint::ResourceType::kTextureStorage2d_i32_write;
                            case wgpu::TextureViewDimension::e2DArray:
                                return readWrite
                                           ? tint::ResourceType::
                                                 kTextureStorage2dArray_i32_read_write
                                           : tint::ResourceType::kTextureStorage2dArray_i32_write;
                            case wgpu::TextureViewDimension::e3D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage3d_i32_read_write
                                           : tint::ResourceType::kTextureStorage3d_i32_write;
                            default:
                                DAWN_UNREACHABLE();
                        }
                    case TextureComponentType::Uint:
                        switch (view->GetDimension()) {
                            case wgpu::TextureViewDimension::e1D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage1d_u32_read_write
                                           : tint::ResourceType::kTextureStorage1d_u32_write;
                            case wgpu::TextureViewDimension::e2D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage2d_u32_read_write
                                           : tint::ResourceType::kTextureStorage2d_u32_write;
                            case wgpu::TextureViewDimension::e2DArray:
                                return readWrite
                                           ? tint::ResourceType::
                                                 kTextureStorage2dArray_u32_read_write
                                           : tint::ResourceType::kTextureStorage2dArray_u32_write;
                            case wgpu::TextureViewDimension::e3D:
                                return readWrite
                                           ? tint::ResourceType::kTextureStorage3d_u32_read_write
                                           : tint::ResourceType::kTextureStorage3d_u32_write;
                            default:
                                DAWN_UNREACHABLE();
                        }
                    default:
                        DAWN_UNREACHABLE();
                }
            }
            if (texture->IsMultisampledTexture()) {
                DAWN_CHECK(view->GetDimension() == wgpu::TextureViewDimension::e2D);

                switch (view->GetAspects()) {
                    case Aspect::Color:
                        switch (view->GetFormat().GetAspectInfo(Aspect::Color).baseType) {
                            case TextureComponentType::Float:
                                return tint::ResourceType::kTextureMultisampled2d_f32;
                            case TextureComponentType::Uint:
                                return tint::ResourceType::kTextureMultisampled2d_u32;
                            case TextureComponentType::Sint:
                                return tint::ResourceType::kTextureMultisampled2d_i32;
                            default:
                                DAWN_UNREACHABLE();
                        }

                    case Aspect::Depth:
                        return tint::ResourceType::kTextureDepthMultisampled2d;
                    default:
                        DAWN_UNREACHABLE();
                }
            }

            if (view->GetAspects() == Aspect::Depth) {
                DAWN_CHECK(!texture->IsMultisampledTexture());

                switch (view->GetDimension()) {
                    case wgpu::TextureViewDimension::e2D:
                        return tint::ResourceType::kTextureDepth2d;
                    case wgpu::TextureViewDimension::e2DArray:
                        return tint::ResourceType::kTextureDepth2dArray;
                    case wgpu::TextureViewDimension::Cube:
                        return tint::ResourceType::kTextureDepthCube;
                    case wgpu::TextureViewDimension::CubeArray:
                        return tint::ResourceType::kTextureDepthCubeArray;
                    default:
                        DAWN_UNREACHABLE();
                }
            }

            const auto& aspect_info = view->GetFormat().GetAspectInfo(view->GetAspects());
            bool filterable = (aspect_info.supportedSampleTypes & SampleTypeBit::Float);
            switch (aspect_info.baseType) {
                case TextureComponentType::Float:
                    switch (view->GetDimension()) {
                        case wgpu::TextureViewDimension::e1D: {
                            if (filterable) {
                                return tint::ResourceType::kTexture1d_f32_filterable;
                            }
                            return tint::ResourceType::kTexture1d_f32_unfilterable;
                        }
                        case wgpu::TextureViewDimension::e2D: {
                            if (filterable) {
                                return tint::ResourceType::kTexture2d_f32_filterable;
                            }
                            return tint::ResourceType::kTexture2d_f32_unfilterable;
                        }
                        case wgpu::TextureViewDimension::e2DArray: {
                            if (filterable) {
                                return tint::ResourceType::kTexture2dArray_f32_filterable;
                            }
                            return tint::ResourceType::kTexture2dArray_f32_unfilterable;
                        }
                        case wgpu::TextureViewDimension::Cube: {
                            if (filterable) {
                                return tint::ResourceType::kTextureCube_f32_filterable;
                            }
                            return tint::ResourceType::kTextureCube_f32_unfilterable;
                        }
                        case wgpu::TextureViewDimension::CubeArray: {
                            if (filterable) {
                                return tint::ResourceType::kTextureCubeArray_f32_filterable;
                            }
                            return tint::ResourceType::kTextureCubeArray_f32_unfilterable;
                        }
                        case wgpu::TextureViewDimension::e3D: {
                            if (filterable) {
                                return tint::ResourceType::kTexture3d_f32_filterable;
                            }
                            return tint::ResourceType::kTexture3d_f32_unfilterable;
                        }
                        default:
                            DAWN_UNREACHABLE();
                    }
                case TextureComponentType::Uint:
                    switch (view->GetDimension()) {
                        case wgpu::TextureViewDimension::e1D:
                            return tint::ResourceType::kTexture1d_u32;
                        case wgpu::TextureViewDimension::e2D:
                            return tint::ResourceType::kTexture2d_u32;
                        case wgpu::TextureViewDimension::e2DArray:
                            return tint::ResourceType::kTexture2dArray_u32;
                        case wgpu::TextureViewDimension::Cube:
                            return tint::ResourceType::kTextureCube_u32;
                        case wgpu::TextureViewDimension::CubeArray:
                            return tint::ResourceType::kTextureCubeArray_u32;
                        case wgpu::TextureViewDimension::e3D:
                            return tint::ResourceType::kTexture3d_u32;
                        default:
                            DAWN_UNREACHABLE();
                    }
                case TextureComponentType::Sint:
                    switch (view->GetDimension()) {
                        case wgpu::TextureViewDimension::e1D:
                            return tint::ResourceType::kTexture1d_i32;
                        case wgpu::TextureViewDimension::e2D:
                            return tint::ResourceType::kTexture2d_i32;
                        case wgpu::TextureViewDimension::e2DArray:
                            return tint::ResourceType::kTexture2dArray_i32;
                        case wgpu::TextureViewDimension::Cube:
                            return tint::ResourceType::kTextureCube_i32;
                        case wgpu::TextureViewDimension::CubeArray:
                            return tint::ResourceType::kTextureCubeArray_i32;
                        case wgpu::TextureViewDimension::e3D:
                            return tint::ResourceType::kTexture3d_i32;
                        default:
                            DAWN_UNREACHABLE();
                    }
                default:
                    DAWN_UNREACHABLE();
            }
        });

    DAWN_UNREACHABLE();
}

bool ResourceTableBase::IsValidSlot(ResourceTableSlot slot) const {
    // Some validation is required to return a synchronous error. It needs to be able to run even on
    // error ResourceTables because it must act the same way as an implementation running on top of
    // the wire client-side and doesn't know if objects are errors or not.
    return !mDestroyed && slot < mAPISize;
}

void ResourceTableBase::Update(ResourceTableSlot slot, const BindingResource* contents) {
    DAWN_ASSERT(mSlots[slot].availableAfter <=
                GetDevice()->GetQueue()->GetCompletedCommandSerial());
    DAWN_CHECK(mSlots[slot].typeId == tint::ResourceType::kEmpty);
    mSlots[slot].availableAfter = kMaxExecutionSerial;
    SetEntry(slot, contents);
}

void ResourceTableBase::Remove(ResourceTableSlot slot) {
    // Prevent all accesses to the slot which means it will be possible to update it once all
    // current GPU work is finished.
    mSlots[slot].availableAfter = GetDevice()->GetQueue()->GetLastSubmittedCommandSerial();

    // Set the entry to be empty, which will unlink previously set resources.
    BindingResource nothing = {};
    SetEntry(slot, &nothing);
}

void ResourceTableBase::UpdateWithDeviceValidation(ResourceTableSlot slot,
                                                   const BindingResource* resource,
                                                   std::string_view methodName) {
    // Perform validation that produces a validation error, but unconditionally mark the slot as
    // used since we need to match client-side validation that doesn't perform these checks.
    if (GetDevice()->ConsumedError(  //
            ([&]() -> MaybeValError {
                DAWN_TRY(GetDevice()->ValidateObject(this));
                return ValidateBindingResource(GetDevice(), resource);
            })(),
            "validating %s.%s()", this, methodName)) {
        BindingResource nothing = {};
        Update(slot, &nothing);
    } else {
        Update(slot, resource);
    }
}

void ResourceTableBase::SetEntry(ResourceTableSlot slot, const BindingResource* contents) {
    SlotState& state = mSlots[slot];

    // Check the current state. If it's already set to the input value, early out.
    if (auto currView = GetRef<TextureViewBase>(state.resource)) {
        if (currView == contents->textureView && contents->buffer == nullptr &&
            contents->sampler == nullptr) {
            return;
        }

        if (currView != nullptr) {
            // Remove from mTextureState
            TextureBase* currTexture = currView->GetTexture();
            auto& slots = mTextureState[currTexture].slots;
            [[maybe_unused]] const bool erased = slots.erase(slot);
            DAWN_ASSERT(erased);
            // If it's the last slot, remove the entry
            if (slots.empty()) {
                mTextureState.erase(currTexture);
                if (mTextureUsages.erase(currTexture) > 0) {
                    ++mUsageGeneration;
                }
                // Also remove the mapping of texture to this table
                currTexture->RemoveResourceTableUse(this);
            }
        }
    } else if (auto sampler = GetRef<SamplerBase>(state.resource)) {
        if (sampler == contents->sampler && contents->buffer == nullptr &&
            contents->textureView == nullptr) {
            return;
        }
    } else if (auto* currBuf = std::get_if<BufferBinding>(&state.resource)) {
        if (contents->buffer != nullptr) {
            uint64_t newSize = (contents->size == wgpu::kWholeSize)
                                   ? (contents->buffer->GetSize() - contents->offset)
                                   : contents->size;
            BufferBinding newBinding{contents->buffer, contents->offset, newSize};
            if (*currBuf == newBinding) {
                return;
            }
        }

        if (slot < mAPISize && currBuf->buffer != nullptr) {
            BufferBase* oldBuffer = currBuf->buffer.Get();
            auto iter = mBufferState.find(oldBuffer);
            if (iter != mBufferState.end()) {
                auto& slots = iter->second.slots;
                [[maybe_unused]] const bool erased = slots.erase(slot);
                DAWN_ASSERT(erased);
                if (slots.empty()) {
                    mBufferState.erase(iter);
                    if (mBufferUsages.erase(oldBuffer) > 0) {
                        ++mUsageGeneration;
                    }
                    oldBuffer->RemoveResourceTableUse(this);
                }
            }
        }
    }

    // Update to new state
    state.resource = {};
    state.visible = false;
    state.typeId = tint::ResourceType::kEmpty;
    // Note: state.lastResource is only updated by AcquireDirtySlotUpdates

    if (TextureViewBase* inputView = contents->textureView) {
        TextureBase* inputTexture = inputView->GetTexture();
        // Add to mTextureState
        auto [iter, added] = mTextureState.try_emplace(inputTexture);
        TextureState& textureState = iter->second;
        if (added) {
            textureState.visible = !inputTexture->IsDestroyed() && inputTexture->HasAccess();
            // Add the mapping to this table on the texture
            inputTexture->AddResourceTableUse(this);
        }
        // Make it dirty to ensure it gets transitioned and slot visibility is reconciled.
        mDirtyStateTextures.insert(inputTexture);
        [[maybe_unused]] const bool inserted = textureState.slots.insert(slot).second;
        DAWN_ASSERT(inserted);

        state.resource = inputView;
        if (slot >= mAPISize) {
            state.visible = textureState.visible;
        } else {
            bool isStorageSlot = (inputView->GetUsage() & wgpu::TextureUsage::StorageBinding) != 0;
            state.visible = ComputeSlotVisible(textureState.visible, GetTextureUsage(inputTexture),
                                               isStorageSlot);
        }
        state.typeId = ComputeTypeId(state.resource);
    } else if (SamplerBase* sampler = contents->sampler) {
        state.resource = sampler;
        state.typeId = ComputeTypeId(state.resource);
    } else if (BufferBase* inputBuffer = contents->buffer) {
        uint64_t effectiveSize = (contents->size == wgpu::kWholeSize)
                                     ? (inputBuffer->GetSize() - contents->offset)
                                     : contents->size;
        state.resource = BufferBinding{inputBuffer, contents->offset, effectiveSize};
        if (slot >= mAPISize) {
            state.visible = !inputBuffer->IsDestroyed();
            state.typeId = ResourceTableDefaultResources::GetOrder()[slot - mAPISize];
        } else {
            auto [iter, added] = mBufferState.try_emplace(inputBuffer);
            BufferState& bufferState = iter->second;
            if (added) {
                bufferState.visible = !inputBuffer->IsDestroyed();
                inputBuffer->AddResourceTableUse(this);
            }
            mDirtyStateBuffers.insert(inputBuffer);
            [[maybe_unused]] const bool inserted = bufferState.slots.insert(slot).second;
            DAWN_ASSERT(inserted);

            wgpu::ResourceTableUsage usage = GetBufferUsage(inputBuffer);
            state.visible = bufferState.visible && (usage != wgpu::ResourceTableUsage::None);
            state.typeId = ComputeBufferTypeId(usage, state.visible);
        }
    }

    state.resourceDirty = true;
    MarkStateDirty(slot);
}

MaybeError ResourceTableBase::ApplyDirtySlotUpdatesWith(
    const absl::flat_hash_set<TextureBase*>& writableTextures,
    absl::FunctionRef<ApplyUpdateFn> ApplyUpdate) {
    return ApplyDirtySlotUpdatesWith(
        writableTextures, {},
        [&](const std::vector<MetadataUpdate>& metadataUpdates,
            const std::vector<ResourceDiff>& resourceDiffs,
            const absl::flat_hash_set<raw_ptr<TextureBase>>& texturesToTransition,
            const absl::flat_hash_set<raw_ptr<BufferBase>>&) -> MaybeError {
            return ApplyUpdate(metadataUpdates, resourceDiffs, texturesToTransition);
        });
}

MaybeError ResourceTableBase::ApplyDirtySlotUpdatesWith(
    const absl::flat_hash_set<TextureBase*>& writableTextures,
    const absl::flat_hash_set<BufferBase*>& writableBuffers,
    absl::FunctionRef<ApplyUpdateWithBuffersFn> ApplyUpdate) {
    Updates updates = AcquireDirtySlotUpdates(writableTextures, writableBuffers);

    DAWN_TRY(ApplyUpdate(updates.metadataUpdates, updates.resourceDiffs,
                         updates.texturesToTransition, updates.buffersToTransition));

    // The handling of updates.texturesToTransition may cause memory barriers that mark them
    // dirty again, when they have just been put in the correct state. Ignore this fake dirtying
    // by clearing mDirtyStateTextures.
#if defined(DAWN_ENABLE_ASSERTS)
    for (const auto& texture : mDirtyStateTextures) {
        DAWN_ASSERT(updates.texturesToTransition.contains(texture));
    }
#endif
    mDirtyStateTextures = std::move(updates.texturesDirtyAfterUpdate);
    mDirtyStateBuffers = std::move(updates.buffersDirtyAfterUpdate);
    return {};
}

ResourceTableBase::Updates ResourceTableBase::MakeResourcesVisibleExcept(
    const absl::flat_hash_set<TextureBase*>& writableTextures,
    const absl::flat_hash_set<BufferBase*>& writableBuffers) {
    // This function uses mDirtyStateTextures/mDirtyStateBuffers and writableTextures/writableBuffers
    // to figure out visibility for each texture and buffer in the table. Along with returning the
    // sets of resources to transition, this function also updates the visibility flag in
    // mTextureState/mBufferState so that SetEntry can set the right visibility on newly added slots.
    Updates updates;

    auto HandleDirtyTexture = [&](TextureBase* texture) {
        // The texture may not be in mTextureState if, for example, it was destroyed.
        auto iter = mTextureState.find(texture);
        if (iter == mTextureState.end()) {
            return;
        }
        auto& textureState = iter->second;

        // Update visible flag per slot based on base visibility, table usage, and slot type.
        bool baseVisible =
            !texture->IsDestroyed() && texture->HasAccess() && !writableTextures.contains(texture);
        wgpu::ResourceTableUsage tableUsage = GetTextureUsage(texture);

        bool anySlotVisible = false;
        for (ResourceTableSlot slot : textureState.slots) {
            SlotState& state = mSlots[slot];
            bool slotVisible = baseVisible;
            if (slot < mAPISize) {
                const Ref<TextureViewBase>& view = std::get<Ref<TextureViewBase>>(state.resource);
                bool isStorageSlot = (view->GetUsage() & wgpu::TextureUsage::StorageBinding) != 0;
                slotVisible = ComputeSlotVisible(baseVisible, tableUsage, isStorageSlot);
            }
            if (slotVisible) {
                anySlotVisible = true;
            }
            if (state.visible != slotVisible) {
                state.visible = slotVisible;
                MarkStateDirty(slot);
            }
        }

        // Used in SetEntry to initialize visibility on newly added slots for this texture.
        textureState.visible = baseVisible;

        if (anySlotVisible) {
            updates.texturesToTransition.insert(texture);
        }
    };

    auto HandleDirtyBuffer = [&](BufferBase* buffer) {
        auto iter = mBufferState.find(buffer);
        if (iter == mBufferState.end()) {
            return;
        }
        auto& bufferState = iter->second;

        bool baseVisible = !buffer->IsDestroyed() && !writableBuffers.contains(buffer);
        wgpu::ResourceTableUsage tableUsage = GetBufferUsage(buffer);
        bool slotVisible = baseVisible && (tableUsage != wgpu::ResourceTableUsage::None);
        tint::ResourceType newTypeId = ComputeBufferTypeId(tableUsage, slotVisible);

        for (ResourceTableSlot slot : bufferState.slots) {
            SlotState& state = mSlots[slot];
            if (state.visible != slotVisible || state.typeId != newTypeId) {
                state.visible = slotVisible;
                state.typeId = newTypeId;
                MarkStateDirty(slot);
            }
        }

        bufferState.visible = baseVisible;

        if (slotVisible) {
            updates.buffersToTransition.insert(buffer);
        }
    };

    // First handle the textures that have been dirtied since last draw/dispatch
    for (TextureBase* texture : mDirtyStateTextures) {
        HandleDirtyTexture(texture);
    }
    // Now that we've handled them, clear
    mDirtyStateTextures.clear();

    // Handle dirty buffers.
    for (BufferBase* buffer : mDirtyStateBuffers) {
        HandleDirtyBuffer(buffer);
    }
    mDirtyStateBuffers.clear();

    // Now process writable textures, hiding any that are in the table.
    // We also make sure to add them to texturesDirtyAfterUpdate so that if they're not writable
    // next call, we unhide them.
    for (TextureBase* texture : writableTextures) {
        if (mTextureState.contains(texture)) {
            HandleDirtyTexture(texture);
            updates.texturesDirtyAfterUpdate.insert(texture);
        }
    }

    // Same auto-hiding for buffers bound writable in a regular BindGroup in the same scope.
    for (BufferBase* buffer : writableBuffers) {
        if (mBufferState.contains(buffer)) {
            HandleDirtyBuffer(buffer);
            updates.buffersDirtyAfterUpdate.insert(buffer);
        }
    }

    return updates;
}

ResourceTableBase::Updates ResourceTableBase::AcquireDirtySlotUpdates(
    const absl::flat_hash_set<TextureBase*>& writableTextures,
    const absl::flat_hash_set<BufferBase*>& writableBuffers) {
    DAWN_CHECK(!mDestroyed);

    Updates updates = MakeResourcesVisibleExcept(writableTextures, writableBuffers);
    const uint32_t totalSlots = uint32_t{GetSizeWithDefaultResources()};

    for (ResourceTableSlot dirtySlot : mDirtySlots) {
        SlotState& state = mSlots[dirtySlot];
        DAWN_CHECK(state.dirty);
        state.dirty = false;

        // Set the value in the table to the type id. If the resource requires pinning/visibility,
        // we only set the type id if it's visible, else we clear it.
        tint::ResourceType effectiveType = state.typeId;
        uint32_t byteSize = 0u;
        if (std::holds_alternative<Ref<TextureViewBase>>(state.resource)) {
            effectiveType = state.visible ? state.typeId : tint::ResourceType::kEmpty;
        } else if (auto* bufBinding = std::get_if<BufferBinding>(&state.resource)) {
            effectiveType = state.visible ? state.typeId : tint::ResourceType::kEmpty;
            if (effectiveType != tint::ResourceType::kEmpty) {
                byteSize = static_cast<uint32_t>(bufBinding->size);
            }
        }

        // Add the update for the metadata buffer typeId section.
        const bool interleaved = UseInterleavedMetadata();
        uint32_t offset = interleaved ? (sizeof(uint32_t) * (2u + 2u * uint32_t{dirtySlot}))
                                      : (sizeof(uint32_t) * (uint32_t{dirtySlot} + 1u));
        updates.metadataUpdates.push_back({
            .slot = dirtySlot,
            .offset = offset,
            .data = to_underlying(effectiveType),
        });

        // Emit byte_size update when changed.
        if (state.lastMetadataByteSize != byteSize) {
            state.lastMetadataByteSize = byteSize;
            uint32_t byteSizeOffset =
                interleaved ? (offset + sizeof(uint32_t))
                            : (sizeof(uint32_t) * (1u + totalSlots + uint32_t{dirtySlot}));
            updates.metadataUpdates.push_back({
                .slot = dirtySlot,
                .offset = byteSizeOffset,
                .data = byteSize,
            });
        }

        // Compute whether a resource update is needed and skip adding it if unnecessary.
        if (!state.resourceDirty) {
            continue;
        }
        state.resourceDirty = false;

        ResourceDiff update{
            .slot = dirtySlot,
            .removed = state.lastResource,
            .added = state.resource,
        };

        // At least one of removed and added must be set
        DAWN_ASSERT(!(std::holds_alternative<std::monostate>(update.removed) &&
                      std::holds_alternative<std::monostate>(update.added)));

        updates.resourceDiffs.push_back(update);

        // Update the last resource for future slot updates
        state.lastResource = state.resource;
    }

    mDirtySlots.clear();
    return updates;
}

void ResourceTableBase::MarkStateDirty(ResourceTableSlot slot) {
    if (!mSlots[slot].dirty) {
        mDirtySlots.push_back(slot);
        mSlots[slot].dirty = true;
    }
}

void ResourceTableBase::OnTextureStateChange(TextureBase* texture) {
    DAWN_ASSERT(mTextureState.contains(texture));
    mDirtyStateTextures.insert(texture);
}

void ResourceTableBase::OnTextureDestroyed(TextureBase* texture) {
    auto iter = mTextureState.find(texture);
    DAWN_ASSERT(iter != mTextureState.end());
    // Make sure all slots for this texture are hidden
    for (auto slot : iter->second.slots) {
        SlotState& state = mSlots[slot];
        state.resource = std::monostate{};
        state.typeId = tint::ResourceType::kEmpty;
        state.visible = false;
        state.resourceDirty = true;
        MarkStateDirty(slot);
    }
    mTextureState.erase(iter);
    if (mTextureUsages.erase(texture) > 0) {
        ++mUsageGeneration;
    }
}

void ResourceTableBase::OnBufferDestroyed(BufferBase* buffer) {
    auto iter = mBufferState.find(buffer);
    if (iter == mBufferState.end()) {
        return;
    }
    for (auto slot : iter->second.slots) {
        SlotState& state = mSlots[slot];
        state.resource = std::monostate{};
        state.typeId = tint::ResourceType::kEmpty;
        state.visible = false;
        state.resourceDirty = true;
        MarkStateDirty(slot);
    }
    mBufferState.erase(iter);
    if (mBufferUsages.erase(buffer) > 0) {
        ++mUsageGeneration;
    }
}

}  // namespace dawn::native
