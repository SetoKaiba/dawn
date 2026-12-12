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

#ifndef SRC_DAWN_NATIVE_METAL_RESOURCETABLEMTL_H_
#define SRC_DAWN_NATIVE_METAL_RESOURCETABLEMTL_H_

#import <Metal/Metal.h>

#include <atomic>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "src/dawn/common/NSRef.h"
#include "src/dawn/native/Error.h"
#include "src/dawn/native/IntegerTypes.h"
#include "src/dawn/native/ResourceTable.h"
#include "src/dawn/native/Texture.h"

namespace dawn::native::metal {

class CommandRecordingContext;
class Device;
class Texture;

class ResourceTable final : public ResourceTableBase {
  public:
    static ResultOrError<Ref<ResourceTable>> Create(Device* device,
                                                    const ResourceTableDescriptor* descriptor);

    MaybeError ApplyPendingUpdates(CommandRecordingContext* commandContext,
                                   const absl::flat_hash_set<TextureBase*>& writableTextures = {},
                                   const absl::flat_hash_set<BufferBase*>& writableBuffers = {},
                                   bool* outDidEmitSync = nullptr);
    MaybeError ApplyPendingUpdates(Device* device);
    void EncodeSync(CommandRecordingContext* commandContext);

    id<MTLBuffer> GetTableBuffer() const;
    id<MTLBuffer> GetMetadataBuffer() const;
    id<MTLBuffer> GetMetadataMTLBuffer() const;

    const std::vector<TextureBase*>& GetActiveTextures() const;
    const absl::flat_hash_set<TextureBase*>& GetHiddenTextures() const { return mHiddenTextures; }

    void MakeResourcesResident(id<MTLRenderCommandEncoder> encoder,
                               bool includeTextures = true,
                               bool staticSetAttached = false) const;
    void MakeResourcesResident(id<MTLComputeCommandEncoder> encoder,
                               bool includeTextures = true,
                               bool staticTexturesAlreadyResident = false) const;
    bool AttachStaticResidencySet(CommandRecordingContext* commandContext) const;
    bool CanSkipStaticTextureResidency() const { return mFastResidencyActive; }

    void SetLastUsageSerial(ExecutionSerial serial) { mLastUsageSerial = serial; }
    ExecutionSerial GetLastUsageSerial() const { return mLastUsageSerial; }

  protected:
    void DestroyImpl(DestroyReason reason) override;
    void SetLabelImpl() override;
    bool UseInterleavedMetadata() const override { return true; }

  private:
    ~ResourceTable() override;
    using ResourceTableBase::ResourceTableBase;
    MaybeError Initialize();

    ResultOrError<bool> TransitionResources(
        CommandRecordingContext* commandContext,
        const absl::flat_hash_set<raw_ptr<TextureBase>>& textures);
    bool TransitionBuffers(CommandRecordingContext* commandContext,
                           const absl::flat_hash_set<raw_ptr<BufferBase>>& buffers);
    MaybeError UpdateMetadataBuffer(CommandRecordingContext* commandContext,
                                    const std::vector<MetadataUpdate>& updates);
    MaybeError UpdateResourceBindings(const std::vector<ResourceDiff>& diffs);
    void RebuildSlotResidencyCache() const;
    void RebuildBaseResidentResources() const;
    void RebuildResidentResources() const;

    struct CachedTextureSlotEntry {
        TextureBase* texture = nullptr;
        std::vector<id<MTLResource>> sampledResources;
        std::vector<id<MTLResource>> storageResources;
        bool isDynamicCandidate = false;
    };
    struct CachedBufferSlotEntry {
        BufferBase* buffer = nullptr;
        id<MTLResource> resource = nil;
    };
    struct BaseTextureResidencyEntry {
        TextureBase* texture = nullptr;
        std::vector<id<MTLResource>> resources;
        bool isWritable = false;
    };
    struct BaseBufferResidencyEntry {
        BufferBase* buffer = nullptr;
        id<MTLResource> resource = nil;
        bool isWritable = false;
    };

    struct MetadataSnapshot {
        uint64_t hashLo = 0;
        uint64_t hashHi = 0;
        NSPRef<id<MTLBuffer>> buffer;
        ExecutionSerial lastUsedSerial = kBeginningOfGPUTime;
        uint64_t lruTick = 0;
    };

    NSPRef<id<MTLBuffer>> mTableBuffer;
    std::vector<uint32_t> mMetadataShadow;
    uint64_t mMetadataHashLo = 0;
    uint64_t mMetadataHashHi = 0;
    std::vector<MetadataSnapshot> mMetadataSnapshots;
    size_t mActiveMetadataSnapshot = SIZE_MAX;
    uint64_t mSnapshotLruTick = 0;

    absl::flat_hash_map<Ref<TextureViewBase>, uint32_t> mReferencedTextureViews;
    absl::flat_hash_map<Ref<BufferBase>, uint32_t> mReferencedBuffers;
    absl::flat_hash_set<TextureBase*> mHiddenTextures;
    absl::flat_hash_set<BufferBase*> mHiddenBuffers;
    std::vector<id<MTLResource>> mDefaultReadResidentResources;
    std::vector<id<MTLResource>> mDefaultWritableResidentResources;
    std::vector<id<MTLResource>> mDefaultReadResidentBuffers;
    std::vector<id<MTLResource>> mDefaultWritableResidentBuffers;

    // Pre-deduplicated slot caches rebuilt ONLY when slots change (UpdateResourceBindings),
    // eliminating per-pass hash-map/hash-set rebuilds over hundreds of static scene textures.
    mutable std::vector<CachedTextureSlotEntry> mCachedStaticTextureEntries;
    mutable absl::flat_hash_set<const TextureBase*> mCachedStaticTextureSet;
    mutable absl::flat_hash_map<const TextureBase*, std::vector<id<MTLResource>>>
        mCachedStaticTextureResources;
    mutable std::vector<CachedTextureSlotEntry> mCachedDynamicTextureEntries;
    mutable std::vector<CachedBufferSlotEntry> mCachedBufferEntries;
    mutable std::vector<TextureBase*> mStaticActiveTextures;
    mutable std::vector<id<MTLResource>> mStaticReadResourcesPlusDefaults;
    mutable NSPRef<id> mStaticResidencySet;
    mutable std::vector<id<MTLResource>> mDynamicReadResources;
    mutable bool mFastResidencyActive = false;
    mutable uint64_t mLastDynamicPromotionGeneration = 0;

    mutable std::vector<BaseTextureResidencyEntry> mBaseTextureEntries;
    mutable std::vector<BaseBufferResidencyEntry> mBaseBufferEntries;
    mutable std::vector<TextureBase*> mBaseActiveTextures;
    mutable std::vector<BufferBase*> mBaseActiveBuffers;
    mutable std::vector<id<MTLResource>> mBaseReadResidentResources;
    mutable std::vector<id<MTLResource>> mBaseWritableResidentResources;
    mutable std::vector<id<MTLResource>> mBaseReadResidentBuffers;
    mutable std::vector<id<MTLResource>> mBaseWritableResidentBuffers;
    mutable std::vector<TextureBase*> mActiveTextures;
    mutable std::vector<BufferBase*> mActiveBuffers;
    mutable std::vector<id<MTLResource>> mResidentReadResources;
    mutable std::vector<id<MTLResource>> mResidentWritableResources;
    mutable std::vector<id<MTLResource>> mResidentReadBuffers;
    mutable std::vector<id<MTLResource>> mResidentWritableBuffers;
    mutable uint64_t mLastUsageGeneration = 0;
    mutable bool mBaseResidentDirty = true;
    mutable bool mResidentResourcesDirty = true;

    NSPRef<id<MTLSharedEvent>> mSyncEvent;
    std::atomic<uint64_t> mSyncVal{0};
    ExecutionSerial mLastUsageSerial = kBeginningOfGPUTime;
};

}  // namespace dawn::native::metal

#endif  // SRC_DAWN_NATIVE_METAL_RESOURCETABLEMTL_H_
