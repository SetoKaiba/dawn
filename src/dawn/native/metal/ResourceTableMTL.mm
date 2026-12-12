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

namespace {

inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

inline uint64_t MetadataWordHashLo(uint32_t wordIndex, uint32_t value) {
    return SplitMix64((static_cast<uint64_t>(wordIndex) << 32) ^ static_cast<uint64_t>(value));
}

inline uint64_t MetadataWordHashHi(uint32_t wordIndex, uint32_t value) {
    return SplitMix64((static_cast<uint64_t>(value) << 32) ^
                      (static_cast<uint64_t>(wordIndex) * 0x9e3779b1u) ^ 0xd1b54a32d192ed03ull);
}

constexpr size_t kMaxMetadataSnapshots = 32;

}  // namespace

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

    // Initialize CPU shadow copy of interleaved metadata ([0] = mAPISize, [1] = 0,
    // [2 + 2*slot] = typeId, [2 + 2*slot + 1] = byteLen) for zero-blit immutable MTLBuffer snapshots.
    const uint32_t metaWordCount = 2u + 2u * totalSlots;
    mMetadataShadow.assign(metaWordCount, 0u);
    mMetadataShadow[0] = uint32_t{GetAPISize()};
    mMetadataHashLo = (mMetadataShadow[0] != 0u) ? MetadataWordHashLo(0u, mMetadataShadow[0]) : 0u;
    mMetadataHashHi = (mMetadataShadow[0] != 0u) ? MetadataWordHashHi(0u, mMetadataShadow[0]) : 0u;
    mMetadataSnapshots.clear();
    mActiveMetadataSnapshot = SIZE_MAX;
    mSnapshotLruTick = 0;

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
                            mDefaultWritableResidentBuffers.push_back(mtlBuffer);
                        }
                    } else {
                        if (seenDefaultRead.insert(mtlBuffer).second) {
                            mDefaultReadResidentResources.push_back(mtlBuffer);
                            mDefaultReadResidentBuffers.push_back(mtlBuffer);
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
    mMetadataShadow.clear();
    mMetadataSnapshots.clear();
    mActiveMetadataSnapshot = SIZE_MAX;
    mMetadataHashLo = 0;
    mMetadataHashHi = 0;
    mSnapshotLruTick = 0;
    mSyncEvent = nullptr;
    mDefaultReadResidentResources.clear();
    mDefaultWritableResidentResources.clear();
    mDefaultReadResidentBuffers.clear();
    mDefaultWritableResidentBuffers.clear();
    mReferencedTextureViews.clear();
    mReferencedBuffers.clear();
    mHiddenTextures.clear();
    mHiddenBuffers.clear();
    mActiveTextures.clear();
    mActiveBuffers.clear();
    mBaseTextureEntries.clear();
    mBaseBufferEntries.clear();
    mBaseActiveTextures.clear();
    mBaseActiveBuffers.clear();
    mBaseReadResidentResources.clear();
    mBaseWritableResidentResources.clear();
    mBaseReadResidentBuffers.clear();
    mBaseWritableResidentBuffers.clear();
    mResidentReadResources.clear();
    mResidentWritableResources.clear();
    mResidentReadBuffers.clear();
    mResidentWritableBuffers.clear();
    mLastUsageGeneration = 0;
    mBaseResidentDirty = true;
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
                bool didTransitionTex = false;
                DAWN_TRY_ASSIGN(didTransitionTex,
                                TransitionResources(commandContext, texturesToTransition));
                if (didTransitionTex) {
                    didEmitSync = true;
                }
            }
            if (!buffersToTransition.empty()) {
                if (TransitionBuffers(commandContext, buffersToTransition)) {
                    didEmitSync = true;
                }
            }
            if (!metadataUpdates.empty()) {
                DAWN_TRY(UpdateMetadataBuffer(commandContext, metadataUpdates));
            } else if (mActiveMetadataSnapshot < mMetadataSnapshots.size()) {
                auto& snap = mMetadataSnapshots[mActiveMetadataSnapshot];
                snap.lastUsedSerial = ToBackend(GetDevice())->GetQueue()->GetPendingCommandSerial();
                snap.lruTick = ++mSnapshotLruTick;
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

ResultOrError<bool> ResourceTable::TransitionResources(
    CommandRecordingContext* commandContext,
    const absl::flat_hash_set<raw_ptr<TextureBase>>& textures) {
    bool didEmitWork = false;
    const bool lazyClear = GetDevice()->IsToggleEnabled(Toggle::LazyClearResourceOnFirstUse);
    for (const auto& texture : textures) {
        Texture* textureBackend = ToBackend(texture);
        if (lazyClear) {
            const SubresourceRange allSubresources = textureBackend->GetAllSubresources();
            if (!textureBackend->IsSubresourceContentInitialized(allSubresources)) {
                DAWN_TRY(textureBackend->EnsureSubresourceContentInitialized(commandContext,
                                                                             allSubresources));
                didEmitWork = true;
            }
        }
        if (textureBackend->GetSharedResourceMemoryContents() != nullptr) {
            textureBackend->SynchronizeTextureBeforeUse(commandContext);
            didEmitWork = true;
        }
    }
    return didEmitWork;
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

MaybeError ResourceTable::UpdateMetadataBuffer(CommandRecordingContext* /*commandContext*/,
                                               const std::vector<MetadataUpdate>& updates) {
    Device* device = ToBackend(GetDevice());
    const ExecutionSerial pendingSerial = device->GetQueue()->GetPendingCommandSerial();
    const ExecutionSerial completedSerial = device->GetQueue()->GetCompletedCommandSerial();

    for (const MetadataUpdate& u : updates) {
        const uint32_t wordIndex = u.offset / sizeof(uint32_t);
        DAWN_ASSERT(wordIndex < mMetadataShadow.size());
        const uint32_t oldVal = mMetadataShadow[wordIndex];
        if (oldVal != u.data) {
            if (oldVal != 0u) {
                mMetadataHashLo ^= MetadataWordHashLo(wordIndex, oldVal);
                mMetadataHashHi ^= MetadataWordHashHi(wordIndex, oldVal);
            }
            if (u.data != 0u) {
                mMetadataHashLo ^= MetadataWordHashLo(wordIndex, u.data);
                mMetadataHashHi ^= MetadataWordHashHi(wordIndex, u.data);
            }
            mMetadataShadow[wordIndex] = u.data;
        }
    }

    // Fast path: bind cached immutable snapshot for this exact metadata state (0 blits, 0 memcpy, 0 WAR stalls).
    for (size_t i = 0; i < mMetadataSnapshots.size(); ++i) {
        MetadataSnapshot& snap = mMetadataSnapshots[i];
        if (snap.hashLo == mMetadataHashLo && snap.hashHi == mMetadataHashHi) {
            snap.lastUsedSerial = pendingSerial;
            snap.lruTick = ++mSnapshotLruTick;
            mActiveMetadataSnapshot = i;
            return {};
        }
    }

    // Cache miss: recycle the oldest GPU-completed snapshot if at capacity, otherwise allocate a
    // distinct MTLResourceStorageModeShared buffer so active in-flight passes never WAR-alias.
    const NSUInteger byteLength = mMetadataShadow.size() * sizeof(uint32_t);
    size_t recycleIdx = SIZE_MAX;
    if (mMetadataSnapshots.size() >= kMaxMetadataSnapshots) {
        uint64_t oldestTick = UINT64_MAX;
        for (size_t i = 0; i < mMetadataSnapshots.size(); ++i) {
            if (mMetadataSnapshots[i].lastUsedSerial <= completedSerial &&
                mMetadataSnapshots[i].lruTick < oldestTick) {
                oldestTick = mMetadataSnapshots[i].lruTick;
                recycleIdx = i;
            }
        }
    }

    if (recycleIdx != SIZE_MAX) {
        MetadataSnapshot& snap = mMetadataSnapshots[recycleIdx];
        memcpy([*snap.buffer contents], mMetadataShadow.data(), byteLength);
        snap.hashLo = mMetadataHashLo;
        snap.hashHi = mMetadataHashHi;
        snap.lastUsedSerial = pendingSerial;
        snap.lruTick = ++mSnapshotLruTick;
        mActiveMetadataSnapshot = recycleIdx;
        return {};
    }

    id<MTLBuffer> newBuf = [device->GetMTLDevice() newBufferWithLength:byteLength
                                                               options:MTLResourceStorageModeShared];
    if (newBuf == nil) {
        return DAWN_OUT_OF_MEMORY_ERROR("Failed to allocate Metal ResourceTable metadata snapshot");
    }
    memcpy([newBuf contents], mMetadataShadow.data(), byteLength);
    MetadataSnapshot snap;
    snap.hashLo = mMetadataHashLo;
    snap.hashHi = mMetadataHashHi;
    snap.buffer = AcquireNSPRef(newBuf);
    snap.lastUsedSerial = pendingSerial;
    snap.lruTick = ++mSnapshotLruTick;
    mMetadataSnapshots.push_back(std::move(snap));
    mActiveMetadataSnapshot = mMetadataSnapshots.size() - 1;

    // If the cache temporarily grew past kMaxMetadataSnapshots while all entries were in-flight,
    // prune completed LRU entries so steady-state memory stays bounded.
    while (mMetadataSnapshots.size() > kMaxMetadataSnapshots) {
        size_t evictIdx = SIZE_MAX;
        uint64_t oldestTick = UINT64_MAX;
        for (size_t i = 0; i < mMetadataSnapshots.size(); ++i) {
            if (i != mActiveMetadataSnapshot &&
                mMetadataSnapshots[i].lastUsedSerial <= completedSerial &&
                mMetadataSnapshots[i].lruTick < oldestTick) {
                oldestTick = mMetadataSnapshots[i].lruTick;
                evictIdx = i;
            }
        }
        if (evictIdx == SIZE_MAX) {
            break;
        }
        mMetadataSnapshots.erase(mMetadataSnapshots.begin() + static_cast<ptrdiff_t>(evictIdx));
        if (mActiveMetadataSnapshot > evictIdx) {
            --mActiveMetadataSnapshot;
        }
    }
    return {};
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
                        mBaseResidentDirty = true;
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
                        mBaseResidentDirty = true;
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
                    mBaseResidentDirty = true;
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
                    mBaseResidentDirty = true;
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
    if (mActiveMetadataSnapshot < mMetadataSnapshots.size()) {
        return *mMetadataSnapshots[mActiveMetadataSnapshot].buffer;
    }
    return ToBackend(ResourceTableBase::GetMetadataBuffer())->GetMTLBuffer();
}

id<MTLBuffer> ResourceTable::GetMetadataMTLBuffer() const {
    return GetMetadataBuffer();
}

void ResourceTable::RebuildBaseResidentResources() const {
    mBaseTextureEntries.clear();
    mBaseBufferEntries.clear();
    mBaseActiveTextures.clear();
    mBaseActiveBuffers.clear();
    mBaseReadResidentResources = mDefaultReadResidentResources;
    mBaseWritableResidentResources = mDefaultWritableResidentResources;
    mBaseReadResidentBuffers = mDefaultReadResidentBuffers;
    mBaseWritableResidentBuffers = mDefaultWritableResidentBuffers;

    absl::flat_hash_map<TextureBase*, size_t> texEntryIndex;
    absl::flat_hash_set<id<MTLResource>> seenDefaultRead(mDefaultReadResidentResources.begin(),
                                                         mDefaultReadResidentResources.end());
    absl::flat_hash_set<id<MTLResource>> seenDefaultWritable(
        mDefaultWritableResidentResources.begin(), mDefaultWritableResidentResources.end());
    absl::flat_hash_set<id<MTLResource>> seenRead(seenDefaultRead);
    absl::flat_hash_set<id<MTLResource>> seenWritable(seenDefaultWritable);
    absl::flat_hash_set<BufferBase*> seenBuffers;

    auto AppendUniqueTexResources = [](std::vector<id<MTLResource>>& entryDst,
                                       std::vector<id<MTLResource>>& globalDst,
                                       absl::flat_hash_set<id<MTLResource>>& globalSeen,
                                       TextureView* texView, Texture* texture) {
        id<MTLTexture> viewMtl = texView->GetMTLTexture();
        if (viewMtl != nil && globalSeen.insert(viewMtl).second) {
            entryDst.push_back(viewMtl);
            globalDst.push_back(viewMtl);
        }
        Aspect aspects = texture->GetFormat().aspects;
        const Aspect kNonPlanarAspects{~(Aspect::Plane0 | Aspect::Plane1 | Aspect::Plane2)};
        for (Aspect plane : {kNonPlanarAspects, Aspect::Plane0, Aspect::Plane1, Aspect::Plane2}) {
            Aspect aspect = aspects & plane;
            if (aspect != Aspect::None) {
                id<MTLTexture> planeTex = texture->GetMTLTexture(aspect);
                if (planeTex != nil && globalSeen.insert(planeTex).second) {
                    entryDst.push_back(planeTex);
                    globalDst.push_back(planeTex);
                }
            }
        }
    };

    for (const auto& [view, count] : mReferencedTextureViews) {
        if (count == 0 || view->GetTexture()->IsDestroyed()) {
            continue;
        }
        Texture* texture = ToBackend(view->GetTexture());
        wgpu::ResourceTableUsage usage = GetTextureUsage(texture);
        if (usage == wgpu::ResourceTableUsage::None) {
            continue;
        }

        TextureView* texView = ToBackend(view.Get());
        const bool isStorageView = (view->GetUsage() & wgpu::TextureUsage::StorageBinding) != 0;
        const bool isWritableUsage = (usage == wgpu::ResourceTableUsage::Writable ||
                                      usage == wgpu::ResourceTableUsage::WritableUnsynchronized);
        if ((isStorageView && !isWritableUsage) ||
            (!isStorageView && usage != wgpu::ResourceTableUsage::ReadOnly)) {
            continue;
        }

        auto [it, inserted] = texEntryIndex.try_emplace(texture, mBaseTextureEntries.size());
        if (inserted) {
            mBaseTextureEntries.push_back({texture, {}, isStorageView});
            mBaseActiveTextures.push_back(texture);
        }
        BaseTextureResidencyEntry& entry = mBaseTextureEntries[it->second];
        if (isStorageView) {
            AppendUniqueTexResources(entry.resources, mBaseWritableResidentResources, seenWritable,
                                     texView, texture);
        } else {
            AppendUniqueTexResources(entry.resources, mBaseReadResidentResources, seenRead, texView,
                                     texture);
        }
    }

    for (const auto& [bufferRef, count] : mReferencedBuffers) {
        if (count == 0 || bufferRef->IsDestroyed()) {
            continue;
        }
        Buffer* buffer = ToBackend(bufferRef.Get());
        wgpu::ResourceTableUsage usage = GetBufferUsage(buffer);
        if (usage == wgpu::ResourceTableUsage::None) {
            continue;
        }
        id<MTLBuffer> mtlBuffer = buffer->GetMTLBuffer();
        if (mtlBuffer == nil) {
            continue;
        }
        const bool isWritable = (usage == wgpu::ResourceTableUsage::Writable ||
                                 usage == wgpu::ResourceTableUsage::WritableUnsynchronized);
        if (seenBuffers.insert(buffer).second) {
            mBaseActiveBuffers.push_back(buffer);
            id<MTLResource> addedRes = nil;
            if (isWritable) {
                if (seenWritable.insert(mtlBuffer).second) {
                    mBaseWritableResidentResources.push_back(mtlBuffer);
                    mBaseWritableResidentBuffers.push_back(mtlBuffer);
                    addedRes = mtlBuffer;
                }
            } else {
                if (seenRead.insert(mtlBuffer).second) {
                    mBaseReadResidentResources.push_back(mtlBuffer);
                    mBaseReadResidentBuffers.push_back(mtlBuffer);
                    addedRes = mtlBuffer;
                }
            }
            mBaseBufferEntries.push_back({buffer, addedRes, isWritable});
        }
    }

    mLastUsageGeneration = GetUsageGeneration();
    mBaseResidentDirty = false;
}

void ResourceTable::RebuildResidentResources() const {
    if (mBaseResidentDirty || mLastUsageGeneration != GetUsageGeneration()) {
        RebuildBaseResidentResources();
    }

    if (mHiddenTextures.empty() && mHiddenBuffers.empty()) {
        mActiveTextures = mBaseActiveTextures;
        mActiveBuffers = mBaseActiveBuffers;
        mResidentReadResources = mBaseReadResidentResources;
        mResidentWritableResources = mBaseWritableResidentResources;
        mResidentReadBuffers = mBaseReadResidentBuffers;
        mResidentWritableBuffers = mBaseWritableResidentBuffers;
        mResidentResourcesDirty = false;
        return;
    }

    mActiveTextures.clear();
    mActiveBuffers.clear();
    mResidentReadResources.assign(mDefaultReadResidentResources.begin(),
                                  mDefaultReadResidentResources.end());
    mResidentWritableResources.assign(mDefaultWritableResidentResources.begin(),
                                      mDefaultWritableResidentResources.end());
    mResidentReadBuffers.assign(mDefaultReadResidentBuffers.begin(),
                                mDefaultReadResidentBuffers.end());
    mResidentWritableBuffers.assign(mDefaultWritableResidentBuffers.begin(),
                                    mDefaultWritableResidentBuffers.end());
    mActiveTextures.reserve(mBaseActiveTextures.size());
    mActiveBuffers.reserve(mBaseActiveBuffers.size());
    mResidentReadResources.reserve(mBaseReadResidentResources.size());
    mResidentWritableResources.reserve(mBaseWritableResidentResources.size());
    mResidentReadBuffers.reserve(mBaseReadResidentBuffers.size());
    mResidentWritableBuffers.reserve(mBaseWritableResidentBuffers.size());

    for (const BaseTextureResidencyEntry& entry : mBaseTextureEntries) {
        if (!mHiddenTextures.empty() && mHiddenTextures.contains(entry.texture)) {
            continue;
        }
        mActiveTextures.push_back(entry.texture);
        auto& dst = entry.isWritable ? mResidentWritableResources : mResidentReadResources;
        dst.insert(dst.end(), entry.resources.begin(), entry.resources.end());
    }

    for (const BaseBufferResidencyEntry& entry : mBaseBufferEntries) {
        if (!mHiddenBuffers.empty() && mHiddenBuffers.contains(entry.buffer)) {
            continue;
        }
        mActiveBuffers.push_back(entry.buffer);
        if (entry.resource != nil) {
            auto& dst = entry.isWritable ? mResidentWritableResources : mResidentReadResources;
            dst.push_back(entry.resource);
            auto& dstBuf = entry.isWritable ? mResidentWritableBuffers : mResidentReadBuffers;
            dstBuf.push_back(entry.resource);
        }
    }

    mResidentResourcesDirty = false;
}

const std::vector<TextureBase*>& ResourceTable::GetActiveTextures() const {
    if (mResidentResourcesDirty || mLastUsageGeneration != GetUsageGeneration()) {
        RebuildResidentResources();
    }
    return mActiveTextures;
}

void ResourceTable::MakeResourcesResident(id<MTLRenderCommandEncoder> encoder,
                                          bool includeTextures) const {
    if (mResidentResourcesDirty || mLastUsageGeneration != GetUsageGeneration()) {
        RebuildResidentResources();
    }
    for (BufferBase* buffer : mActiveBuffers) {
        ToBackend(buffer)->TrackUsage();
    }
    const auto& readRes = includeTextures ? mResidentReadResources : mResidentReadBuffers;
    const auto& writeRes = includeTextures ? mResidentWritableResources : mResidentWritableBuffers;
    if (!readRes.empty()) {
        [encoder useResources:readRes.data()
                        count:readRes.size()
                        usage:MTLResourceUsageRead
                       stages:MTLRenderStageVertex | MTLRenderStageFragment];
    }
    if (!writeRes.empty()) {
        [encoder useResources:writeRes.data()
                        count:writeRes.size()
                        usage:MTLResourceUsageRead
                       stages:MTLRenderStageVertex];
        [encoder useResources:writeRes.data()
                        count:writeRes.size()
                        usage:MTLResourceUsageRead | MTLResourceUsageWrite
                       stages:MTLRenderStageFragment];
    }
}

void ResourceTable::MakeResourcesResident(id<MTLComputeCommandEncoder> encoder,
                                          bool includeTextures) const {
    if (mResidentResourcesDirty || mLastUsageGeneration != GetUsageGeneration()) {
        RebuildResidentResources();
    }
    for (BufferBase* buffer : mActiveBuffers) {
        ToBackend(buffer)->TrackUsage();
    }
    const auto& readRes = includeTextures ? mResidentReadResources : mResidentReadBuffers;
    const auto& writeRes = includeTextures ? mResidentWritableResources : mResidentWritableBuffers;
    if (!readRes.empty()) {
        [encoder useResources:readRes.data()
                        count:readRes.size()
                        usage:MTLResourceUsageRead];
    }
    if (!writeRes.empty()) {
        [encoder useResources:writeRes.data()
                        count:writeRes.size()
                        usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
}

}  // namespace dawn::native::metal
