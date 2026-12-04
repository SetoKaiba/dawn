// Copyright 2026 The Dawn & Tint Authors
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

#include "src/dawn/native/metal/ResourceTableMTL.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "src/dawn/common/Enumerator.h"
#include "src/dawn/common/MatchVariant.h"
#include "src/dawn/native/DynamicUploader.h"
#include "src/dawn/native/ResourceTableDefaultResources.h"
#include "src/dawn/native/metal/BufferMTL.h"
#include "src/dawn/native/metal/CommandRecordingContext.h"
#include "src/dawn/native/metal/DeviceMTL.h"
#include "src/dawn/native/metal/QueueMTL.h"
#include "src/dawn/native/metal/SamplerMTL.h"
#include "src/dawn/native/metal/TextureMTL.h"
#include "src/dawn/native/metal/UtilsMetal.h"
#include "src/utils/span.h"
#include "tint/tint.h"

namespace dawn::native::metal {

// static
ResultOrError<Ref<ResourceTable>> ResourceTable::Create(Device* device,
                                                        const ResourceTableDescriptor* descriptor) {
    Ref<ResourceTable> table = AcquireRef(new ResourceTable(device, descriptor));
    DAWN_TRY(table->Initialize());
    return table;
}

ResourceTable::~ResourceTable() = default;

MaybeError ResourceTable::Initialize() {
    DAWN_TRY(ResourceTableBase::InitializeBase());

    Device* device = ToBackend(GetDevice());
    id<MTLDevice> mtlDevice = device->GetMTLDevice();

    uint32_t totalSlots = uint32_t{GetSizeWithDefaultResources()};
    NSUInteger tableByteLength = totalSlots * sizeof(uint64_t);
    if (tableByteLength == 0) {
        tableByteLength = sizeof(uint64_t);
    }

    mTableBuffer = AcquireNSPRef([mtlDevice newBufferWithLength:tableByteLength
                                                        options:MTLResourceStorageModeShared]);
    memset([*mTableBuffer contents], 0, tableByteLength);

    // Initialize default resource slots [mAPISize .. mAPISize + 60]
    ResourceTableDefaultResources* defaultResources;
    DAWN_TRY_ASSIGN(defaultResources, device->GetOrCreateResourceTableDefaultsResource());

    absl::flat_hash_set<id<MTLResource>> seenDefaultRead;
    absl::flat_hash_set<id<MTLResource>> seenDefaultWritable;
    auto AddDefaultTextureResources = [&](std::vector<id<MTLResource>>& dst,
                                          absl::flat_hash_set<id<MTLResource>>& seen,
                                          TextureView* texView) {
        id<MTLTexture> viewMtl = texView->GetMTLTexture();
        if (viewMtl != nil && seen.insert(viewMtl).second) {
            dst.push_back(viewMtl);
        }
        Texture* texture = ToBackend(texView->GetTexture());
        Aspect aspects = texture->GetFormat().aspects;
        const Aspect kNonPlanarAspects{~(Aspect::Plane0 | Aspect::Plane1 | Aspect::Plane2)};
        for (Aspect plane : {kNonPlanarAspects, Aspect::Plane0, Aspect::Plane1, Aspect::Plane2}) {
            Aspect aspect = aspects & plane;
            if (aspect != Aspect::None) {
                id<MTLTexture> planeTex = texture->GetMTLTexture(aspect);
                if (planeTex != nil && seen.insert(planeTex).second) {
                    dst.push_back(planeTex);
                }
            }
        }
    };

    uint64_t* rawSlots = reinterpret_cast<uint64_t*>([*mTableBuffer contents]);
    for (auto [i, defaultResource] : Enumerate(defaultResources->GetResources())) {
        uint32_t slot = uint32_t{GetAPISize() + i};
        MatchVariant(
            defaultResource,
            [&](Ref<TextureViewBase> view) {
                TextureView* texView = ToBackend(view.Get());
                id<MTLTexture> mtlTexture =
                    texView->GetTexture()->IsDestroyed() ? nil : texView->GetMTLTexture();
                rawSlots[slot] = (mtlTexture != nil) ? [mtlTexture gpuResourceID]._impl : 0;
                if (mtlTexture != nil) {
                    if ((view->GetUsage() & wgpu::TextureUsage::StorageBinding) != 0) {
                        AddDefaultTextureResources(mDefaultWritableResidentResources,
                                                   seenDefaultWritable, texView);
                    } else {
                        AddDefaultTextureResources(mDefaultReadResidentResources, seenDefaultRead,
                                                   texView);
                    }
                }
            },
            [&](Ref<SamplerBase> sampler) {
                Sampler* samp = ToBackend(sampler.Get());
                id<MTLSamplerState> mtlSampler = samp->GetMTLSamplerState();
                rawSlots[slot] = (mtlSampler != nil) ? [mtlSampler gpuResourceID]._impl : 0;
            },
            [&](Ref<BufferBase> buffer) {
                Buffer* buf = ToBackend(buffer.Get());
                id<MTLBuffer> mtlBuffer = buf->IsDestroyed() ? nil : buf->GetMTLBuffer();
                rawSlots[slot] = (mtlBuffer != nil) ? [mtlBuffer gpuAddress] : 0;
                if (mtlBuffer != nil) {
                    if (ResourceTableDefaultResources::GetOrder()[i] ==
                        tint::ResourceType::kStorageBuffer_read_write) {
                        if (seenDefaultWritable.insert(mtlBuffer).second) {
                            mDefaultWritableResidentResources.push_back(mtlBuffer);
                        }
                    } else {
                        if (seenDefaultRead.insert(mtlBuffer).second) {
                            mDefaultReadResidentResources.push_back(mtlBuffer);
                        }
                    }
                }
            });
    }

    return {};
}

void ResourceTable::DestroyImpl(DestroyReason reason) {
    ResourceTableBase::DestroyImpl(reason);
    mTableBuffer = nullptr;
    mSyncEvent = nullptr;
    mDefaultReadResidentResources.clear();
    mDefaultWritableResidentResources.clear();
    mReferencedTextureViews.clear();
    mReferencedBuffers.clear();
    mHiddenTextures.clear();
    mHiddenBuffers.clear();
    mActiveTextures.clear();
    mActiveBuffers.clear();
    mResidentReadResources.clear();
    mResidentWritableResources.clear();
    mLastUsageGeneration = 0;
    mResidentResourcesDirty = true;
}

void ResourceTable::SetLabelImpl() {
    SetDebugName(GetDevice(), *mTableBuffer, "Dawn_ResourceTable", GetLabel());
}

MaybeError ResourceTable::ApplyPendingUpdates(
    CommandRecordingContext* commandContext,
    const absl::flat_hash_set<TextureBase*>& writableTextures,
    const absl::flat_hash_set<BufferBase*>& writableBuffers,
    bool* outDidEmitSync) {
    if (outDidEmitSync != nullptr) {
        *outDidEmitSync = false;
    }
    if (mHiddenTextures != writableTextures) {
        mHiddenTextures = writableTextures;
        mResidentResourcesDirty = true;
    }
    if (mHiddenBuffers != writableBuffers) {
        mHiddenBuffers = writableBuffers;
        mResidentResourcesDirty = true;
    }
    return ApplyDirtySlotUpdatesWith(
        writableTextures, writableBuffers,
        [&](const std::vector<MetadataUpdate>& metadataUpdates,
            const std::vector<ResourceDiff>& resourceDiffs,
            const absl::flat_hash_set<raw_ptr<TextureBase>>& texturesToTransition,
            const absl::flat_hash_set<raw_ptr<BufferBase>>& buffersToTransition) -> MaybeError {
            bool didEmitSync = false;
            if (!texturesToTransition.empty()) {
                DAWN_TRY(TransitionResources(commandContext, texturesToTransition));
                didEmitSync = true;
            }
            if (!buffersToTransition.empty()) {
                if (TransitionBuffers(commandContext, buffersToTransition)) {
                    didEmitSync = true;
                }
            }
            if (!metadataUpdates.empty()) {
                DAWN_TRY(UpdateMetadataBuffer(commandContext, metadataUpdates));
                didEmitSync = true;
            }
            if (!resourceDiffs.empty()) {
                DAWN_TRY(UpdateResourceBindings(resourceDiffs));
            }
            if (outDidEmitSync != nullptr) {
                *outDidEmitSync = didEmitSync;
            }
            return {};
        });
}

MaybeError ResourceTable::ApplyPendingUpdates(Device* device) {
    CommandRecordingContext* commandContext =
        ToBackend(device->GetQueue())->GetPendingCommandContext();
    return ApplyPendingUpdates(commandContext, {}, {}, nullptr);
}

MaybeError ResourceTable::TransitionResources(
    CommandRecordingContext* commandContext,
    const absl::flat_hash_set<raw_ptr<TextureBase>>& textures) {
    for (const auto& texture : textures) {
        Texture* textureBackend = ToBackend(texture);
        DAWN_TRY(textureBackend->EnsureSubresourceContentInitialized(
            commandContext, textureBackend->GetAllSubresources()));
        textureBackend->SynchronizeTextureBeforeUse(commandContext);
    }
    return {};
}

bool ResourceTable::TransitionBuffers(CommandRecordingContext* commandContext,
                                      const absl::flat_hash_set<raw_ptr<BufferBase>>& buffers) {
    bool anyZeroInitialized = false;
    for (const auto& buffer : buffers) {
        Buffer* bufferBackend = ToBackend(buffer);
        if (bufferBackend->EnsureDataInitialized(commandContext)) {
            anyZeroInitialized = true;
        }
    }
    return anyZeroInitialized;
}

MaybeError ResourceTable::UpdateMetadataBuffer(CommandRecordingContext* commandContext,
                                               const std::vector<MetadataUpdate>& updates) {
    Device* device = ToBackend(GetDevice());
    Buffer* metadataBuffer = ToBackend(ResourceTableBase::GetMetadataBuffer());
    metadataBuffer->TrackUsage();
    id<MTLBuffer> dstMtlBuffer = metadataBuffer->GetMTLBuffer();

    return device->GetDynamicUploader()->WithUploadReservation(
        sizeof(uint32_t) * updates.size(), kCopyBufferToBufferOffsetAlignment,
        [&](UploadReservation reservation) -> MaybeError {
            Span<uint32_t> stagedData = ReinterpretSpan<uint32_t>(reservation.mappedData);
            id<MTLBuffer> srcMtlBuffer = ToBackend(reservation.buffer.Get())->GetMTLBuffer();

            id<MTLBlitCommandEncoder> blit = commandContext->EnsureBlit();
            for (auto [i, update] : Enumerate(updates)) {
                stagedData[i] = update.data;
                [blit copyFromBuffer:srcMtlBuffer
                         sourceOffset:reservation.offsetInBuffer + i * sizeof(uint32_t)
                             toBuffer:dstMtlBuffer
                    destinationOffset:update.offset
                                 size:sizeof(uint32_t)];
            }
            return {};
        });
}

MaybeError ResourceTable::UpdateResourceBindings(const std::vector<ResourceDiff>& diffs) {
    Device* device = ToBackend(GetDevice());
    if (mLastUsageSerial > device->GetQueue()->GetCompletedCommandSerial()) {
        NSUInteger bufferSize = [*mTableBuffer length];
        id<MTLBuffer> newBuffer =
            [device->GetMTLDevice() newBufferWithLength:bufferSize
                                                options:MTLResourceStorageModeShared];
        memcpy([newBuffer contents], [*mTableBuffer contents], bufferSize);
        mTableBuffer = AcquireNSPRef(newBuffer);
        mLastUsageSerial = kBeginningOfGPUTime;
    }

    uint64_t* rawSlots = reinterpret_cast<uint64_t*>([*mTableBuffer contents]);

    for (const ResourceDiff& diff : diffs) {
        uint32_t slot = uint32_t{diff.slot};
        bool isUserSlot = diff.slot < GetAPISize();

        // Remove old resource reference if present
        MatchVariant(
            diff.removed, [](std::monostate) {},
            [&](Ref<TextureViewBase> view) {
                if (isUserSlot) {
                    auto it = mReferencedTextureViews.find(view);
                    if (it != mReferencedTextureViews.end()) {
                        if (--it->second == 0) {
                            mReferencedTextureViews.erase(it);
                        }
                        mResidentResourcesDirty = true;
                    }
                }
            },
            [](Ref<SamplerBase>) {},
            [&](const BufferBinding& binding) {
                if (isUserSlot && binding.buffer != nullptr) {
                    auto it = mReferencedBuffers.find(binding.buffer);
                    if (it != mReferencedBuffers.end()) {
                        if (--it->second == 0) {
                            mReferencedBuffers.erase(it);
                        }
                        mResidentResourcesDirty = true;
                    }
                }
            });

        // Add new resource
        MatchVariant(
            diff.added, [&](std::monostate) { rawSlots[slot] = 0; },
            [&](Ref<TextureViewBase> view) {
                TextureView* texView = ToBackend(view.Get());
                id<MTLTexture> mtlTexture =
                    texView->GetTexture()->IsDestroyed() ? nil : texView->GetMTLTexture();
                rawSlots[slot] = (mtlTexture != nil) ? [mtlTexture gpuResourceID]._impl : 0;

                if (isUserSlot && !texView->GetTexture()->IsDestroyed()) {
                    mReferencedTextureViews[view]++;
                    mResidentResourcesDirty = true;
                }
            },
            [&](Ref<SamplerBase> sampler) {
                Sampler* samp = ToBackend(sampler.Get());
                id<MTLSamplerState> mtlSampler = samp->GetMTLSamplerState();
                rawSlots[slot] = (mtlSampler != nil) ? [mtlSampler gpuResourceID]._impl : 0;
            },
            [&](const BufferBinding& binding) {
                Buffer* buf = ToBackend(binding.buffer.Get());
                id<MTLBuffer> mtlBuffer =
                    (buf == nullptr || buf->IsDestroyed()) ? nil : buf->GetMTLBuffer();
                rawSlots[slot] = (mtlBuffer != nil) ? ([mtlBuffer gpuAddress] + binding.offset) : 0;

                if (isUserSlot && buf != nullptr && !buf->IsDestroyed()) {
                    mReferencedBuffers[binding.buffer]++;
                    mResidentResourcesDirty = true;
                }
            });
    }
    return {};
}

void ResourceTable::EncodeSync(CommandRecordingContext* commandContext) {
    Device* device = ToBackend(GetDevice());
    if (mSyncEvent == nil) {
        mSyncEvent = AcquireNSPRef([device->GetMTLDevice() newSharedEvent]);
    }
    if (mSyncEvent != nil) {
        uint64_t val = ++mSyncVal;
        id<MTLCommandBuffer> cmds = commandContext->GetCommands();
        if (cmds != nil) {
            [cmds encodeSignalEvent:*mSyncEvent value:val];
            [cmds encodeWaitForEvent:*mSyncEvent value:val];
        }
    }
}

id<MTLBuffer> ResourceTable::GetTableBuffer() const {
    return *mTableBuffer;
}

id<MTLBuffer> ResourceTable::GetMetadataBuffer() const {
    return ToBackend(ResourceTableBase::GetMetadataBuffer())->GetMTLBuffer();
}

id<MTLBuffer> ResourceTable::GetMetadataMTLBuffer() const {
    return GetMetadataBuffer();
}

void ResourceTable::RebuildResidentResources() const {
    mActiveTextures.clear();
    mActiveBuffers.clear();
    mResidentReadResources.clear();
    mResidentWritableResources.clear();

    mResidentReadResources.insert(mResidentReadResources.end(),
                                  mDefaultReadResidentResources.begin(),
                                  mDefaultReadResidentResources.end());
    mResidentWritableResources.insert(mResidentWritableResources.end(),
                                      mDefaultWritableResidentResources.begin(),
                                      mDefaultWritableResidentResources.end());

    absl::flat_hash_set<id<MTLResource>> seenRead(mDefaultReadResidentResources.begin(),
                                                  mDefaultReadResidentResources.end());
    absl::flat_hash_set<id<MTLResource>> seenWritable(mDefaultWritableResidentResources.begin(),
                                                      mDefaultWritableResidentResources.end());
    absl::flat_hash_set<TextureBase*> seenTextures;
    absl::flat_hash_set<BufferBase*> seenBuffers;

    auto AddTextureResources = [](std::vector<id<MTLResource>>& dst,
                                  absl::flat_hash_set<id<MTLResource>>& seen, TextureView* texView,
                                  Texture* texture) {
        id<MTLTexture> viewMtl = texView->GetMTLTexture();
        if (viewMtl != nil && seen.insert(viewMtl).second) {
            dst.push_back(viewMtl);
        }
        Aspect aspects = texture->GetFormat().aspects;
        const Aspect kNonPlanarAspects{~(Aspect::Plane0 | Aspect::Plane1 | Aspect::Plane2)};
        for (Aspect plane : {kNonPlanarAspects, Aspect::Plane0, Aspect::Plane1, Aspect::Plane2}) {
            Aspect aspect = aspects & plane;
            if (aspect != Aspect::None) {
                id<MTLTexture> planeTex = texture->GetMTLTexture(aspect);
                if (planeTex != nil && seen.insert(planeTex).second) {
                    dst.push_back(planeTex);
                }
            }
        }
    };

    for (const auto& [view, count] : mReferencedTextureViews) {
        if (count == 0 || view->GetTexture()->IsDestroyed()) {
            continue;
        }
        Texture* texture = ToBackend(view->GetTexture());
        if (mHiddenTextures.contains(texture)) {
            continue;
        }
        wgpu::ResourceTableUsage usage = GetTextureUsage(texture);
        if (usage == wgpu::ResourceTableUsage::None) {
            continue;
        }

        TextureView* texView = ToBackend(view.Get());
        bool isStorageView = (view->GetUsage() & wgpu::TextureUsage::StorageBinding) != 0;
        if (isStorageView) {
            if (usage == wgpu::ResourceTableUsage::Writable ||
                usage == wgpu::ResourceTableUsage::WritableUnsynchronized) {
                AddTextureResources(mResidentWritableResources, seenWritable, texView, texture);
                if (seenTextures.insert(texture).second) {
                    mActiveTextures.push_back(texture);
                }
            }
        } else {
            if (usage == wgpu::ResourceTableUsage::ReadOnly) {
                AddTextureResources(mResidentReadResources, seenRead, texView, texture);
                if (seenTextures.insert(texture).second) {
                    mActiveTextures.push_back(texture);
                }
            }
        }
    }

    for (const auto& [bufferRef, count] : mReferencedBuffers) {
        if (count == 0 || bufferRef->IsDestroyed()) {
            continue;
        }
        Buffer* buffer = ToBackend(bufferRef.Get());
        if (mHiddenBuffers.contains(buffer)) {
            continue;
        }
        wgpu::ResourceTableUsage usage = GetBufferUsage(buffer);
        if (usage == wgpu::ResourceTableUsage::None) {
            continue;
        }
        id<MTLBuffer> mtlBuffer = buffer->GetMTLBuffer();
        if (mtlBuffer == nil) {
            continue;
        }
        if (usage == wgpu::ResourceTableUsage::Writable ||
            usage == wgpu::ResourceTableUsage::WritableUnsynchronized) {
            if (seenWritable.insert(mtlBuffer).second) {
                mResidentWritableResources.push_back(mtlBuffer);
            }
        } else {
            if (seenRead.insert(mtlBuffer).second) {
                mResidentReadResources.push_back(mtlBuffer);
            }
        }
        if (seenBuffers.insert(buffer).second) {
            mActiveBuffers.push_back(buffer);
        }
    }

    mLastUsageGeneration = GetUsageGeneration();
    mResidentResourcesDirty = false;
}

const std::vector<TextureBase*>& ResourceTable::GetActiveTextures() const {
    if (mResidentResourcesDirty || mLastUsageGeneration != GetUsageGeneration()) {
        RebuildResidentResources();
    }
    return mActiveTextures;
}

void ResourceTable::MakeResourcesResident(id<MTLRenderCommandEncoder> encoder) const {
    if (mResidentResourcesDirty || mLastUsageGeneration != GetUsageGeneration()) {
        RebuildResidentResources();
    }
    for (BufferBase* buffer : mActiveBuffers) {
        ToBackend(buffer)->TrackUsage();
    }
    if (!mResidentReadResources.empty()) {
        [encoder useResources:mResidentReadResources.data()
                        count:mResidentReadResources.size()
                        usage:MTLResourceUsageRead
                       stages:MTLRenderStageVertex | MTLRenderStageFragment];
    }
    if (!mResidentWritableResources.empty()) {
        [encoder useResources:mResidentWritableResources.data()
                        count:mResidentWritableResources.size()
                        usage:MTLResourceUsageRead
                       stages:MTLRenderStageVertex];
        [encoder useResources:mResidentWritableResources.data()
                        count:mResidentWritableResources.size()
                        usage:MTLResourceUsageRead | MTLResourceUsageWrite
                       stages:MTLRenderStageFragment];
    }
}

void ResourceTable::MakeResourcesResident(id<MTLComputeCommandEncoder> encoder) const {
    if (mResidentResourcesDirty || mLastUsageGeneration != GetUsageGeneration()) {
        RebuildResidentResources();
    }
    for (BufferBase* buffer : mActiveBuffers) {
        ToBackend(buffer)->TrackUsage();
    }
    if (!mResidentReadResources.empty()) {
        [encoder useResources:mResidentReadResources.data()
                        count:mResidentReadResources.size()
                        usage:MTLResourceUsageRead];
    }
    if (!mResidentWritableResources.empty()) {
        [encoder useResources:mResidentWritableResources.data()
                        count:mResidentWritableResources.size()
                        usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
}

}  // namespace dawn::native::metal
