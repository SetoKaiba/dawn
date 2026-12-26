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

#include "src/dawn/wire/client/Buffer.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "dawn/wire/WireCmd_autogen.h"
#include "partition_alloc/pointers/raw_ptr.h"
#include "src/dawn/common/StringViewUtils.h"
#include "src/dawn/wire/client/Client.h"
#include "src/dawn/wire/client/Device.h"
#include "src/dawn/wire/client/EventManager.h"
#include "src/utils/compiler.h"
#include "src/utils/numeric.h"

namespace dawn::wire::client {

using MemoryHandleUse = MemoryTransferService::MemoryHandleUse;

namespace {

// Returns either an error buffer or null, depending on mappedAtCreation.
[[nodiscard]] Buffer* ReturnOOMAtClient(Device* device, const BufferDescriptor* descriptor) {
    if (descriptor->mappedAtCreation) {
        return nullptr;
    }
    BufferDescriptor errorBufferDescriptor = *descriptor;
    DawnBufferDescriptorErrorInfoFromWireClient errorInfo = {};
    errorInfo.outOfMemory = true;
    errorBufferDescriptor.nextInChain = &errorInfo;
    return device->APICreateErrorBuffer(&errorBufferDescriptor);
}

MemoryHandleUse GetMemoryHandleUse(const BufferDescriptor* descriptor) {
    if (descriptor->usage & (wgpu::BufferUsage::MapRead | wgpu::BufferUsage::MapWrite)) {
        return MemoryHandleUse::MappedBuffer;
    }
    if (descriptor->mappedAtCreation) {
        return MemoryHandleUse::MappedAtCreationData;
    }
    return MemoryHandleUse::BulkData;
}

}  // anonymous namespace

class Buffer::MapAsyncEvent : public TrackedEvent {
  public:
    static constexpr EventType kType = EventType::MapAsync;

    MapAsyncEvent(const WGPUBufferMapCallbackInfo& callbackInfo, Ref<Buffer> buffer)
        : TrackedEvent(callbackInfo.mode),
          mCallback(callbackInfo.callback),
          mUserdata1(callbackInfo.userdata1),
          mUserdata2(callbackInfo.userdata2),
          mBuffer(buffer) {
        DAWN_ASSERT(mBuffer != nullptr);
    }

    EventType GetType() override { return kType; }

    WireResult ReadyHook(FutureID futureID,
                         wgpu::MapAsyncStatus status,
                         StringView message,
                         Span<const std::byte> readDataUpdateInfo = {}) {
        auto FailRequest = [this](const char* message) -> WireResult {
            mStatus = static_cast<wgpu::MapAsyncStatus>(0);
            mMessage = message;
            return WireResult::FatalError;
        };

        return mBuffer->mState.Use([&](auto state) {
            // If we got a failure status, we always override the last one. Note that this can lead
            // to some indeterministic results since the server and the user could race different
            // non-success results. That said, given that it's a non-success result, the race only
            // determines what the user sees as the error message and status.
            if (status != wgpu::MapAsyncStatus::Success) {
                mStatus = status;
                mMessage = message;
                return WireResult::Success;
            }

            // If the request was already aborted via the client side, we don't need to do anything,
            // so just return success.
            if (!state->PendingRequestIs(futureID)) {
                return WireResult::Success;
            }

            const auto& pending = *state->pendingMapRequest;
            if (!pending.type) {
                return FailRequest("Invalid map call without a specified mapping type.");
            }
            switch (*pending.type) {
                case MapRequestType::Read: {
                    // Update user map data with server returned data.
                    if (!state->memoryHandle->DeserializeDataUpdate(readDataUpdateInfo,
                                                                    pending.offset, pending.size)) {
                        return FailRequest("Failed to deserialize data returned from the server.");
                    }
                    break;
                }
                case MapRequestType::Write: {
                    break;
                }
            }
            state->mappedData = state->memoryHandle->GetData();
            state->mappedOffset = pending.offset;
            state->mappedSize = pending.size;

            return WireResult::Success;
        });
    }

  private:
    void CompleteImpl(FutureID futureID, EventCompletionType completionType) override {
        auto Callback = [&]() {
            if (mCallback) {
                mCallback(ToAPI(mStatus), ToOutputStringView(mMessage),
                          mUserdata1.ExtractAsDangling(), mUserdata2.ExtractAsDangling());
            }
        };

        return mBuffer->mState.Use([&](auto state) {
            if (completionType == EventCompletionType::Shutdown) {
                mStatus = wgpu::MapAsyncStatus::CallbackCancelled;
                mMessage = "A valid external Instance reference no longer exists.";
            }

            // The request has been cancelled before completion, return that result.
            if (!state->PendingRequestIs(futureID)) {
                DAWN_ASSERT(mStatus != wgpu::MapAsyncStatus::Success);
                return Callback();
            }

            // Device destruction/loss implicitly makes the map requests aborted.
            if (mBuffer->mDevice->IsDestroyed()) {
                mStatus = wgpu::MapAsyncStatus::Aborted;
                mMessage = "The Device was lost before mapping was resolved.";
            }

            if (mStatus == wgpu::MapAsyncStatus::Success) {
                DAWN_ASSERT(state->pendingMapRequest && state->pendingMapRequest->type);
                switch (*state->pendingMapRequest->type) {
                    case MapRequestType::Read:
                        state->mappedState = MapState::MappedForRead;
                        break;
                    case MapRequestType::Write:
                        state->mappedState = MapState::MappedForWrite;
                        if (mBuffer->mIsPersistentlyMapped) {
                            mBuffer->GetClient()->RegisterPersistentlyMappedBuffer(mBuffer.Get());
                            mBuffer->InitializeSnapshot();
                        }
                        break;
                }
            }
            state->pendingMapRequest = std::nullopt;
            return Callback();
        });
    }

    WGPUBufferMapCallback mCallback;
    raw_ptr<void> mUserdata1;
    raw_ptr<void> mUserdata2;

    // The response for the map async callback are implicitly protected by the mutex protecting the
    // map state in the Buffer.
    wgpu::MapAsyncStatus mStatus = wgpu::MapAsyncStatus::Success;
    std::string mMessage;

    // Strong reference to the buffer for synchronization purposes.
    Ref<Buffer> mBuffer;
};

// static
Buffer* Buffer::Create(Device* device, const BufferDescriptor* descriptor) {
    Client* wireClient = device->GetClient();

    bool fakeOOMAtWireClientMap = false;
    for (const auto* chain = descriptor->nextInChain; chain != nullptr;
         chain = chain->nextInChain) {
        switch (chain->sType) {
            case wgpu::SType::DawnFakeBufferOOMForTesting: {
                auto oomForTesting =
                    reinterpret_cast<const wgpu::DawnFakeBufferOOMForTesting*>(chain);
                fakeOOMAtWireClientMap = oomForTesting->fakeOOMAtWireClientMap;
            } break;
            default:
                break;
        }
    }

    // Handle client-side error cases.
    bool mappableForWrite =
        (descriptor->usage & wgpu::BufferUsage::MapWrite) != wgpu::BufferUsage::None ||
        descriptor->mappedAtCreation;
    bool mappable = mappableForWrite ||
                    (descriptor->usage & wgpu::BufferUsage::MapRead) != wgpu::BufferUsage::None;
    if (mappable &&
        (descriptor->size >= std::numeric_limits<size_t>::max() || fakeOOMAtWireClientMap)) {
        return ReturnOOMAtClient(device, descriptor);
    }

    // Create the MemoryHandle for mappable buffers.
    std::shared_ptr<MemoryTransferService::MemoryHandle> memoryHandle = nullptr;
    size_t memoryHandleCreateInfoLength = 0;
    if (mappable) {
        MemoryHandleUse memoryHandleUse = GetMemoryHandleUse(descriptor);
        memoryHandle = wireClient->GetMemoryTransferService()->CreateMemoryHandle(
            checked_cast<size_t>(descriptor->size), memoryHandleUse);
        if (memoryHandle == nullptr) {
            return ReturnOOMAtClient(device, descriptor);
        }
        memoryHandleCreateInfoLength = memoryHandle->GetSerializeCreateSize();

        // Prevent uninitialized memory from being visible via GetMappedRange().
        if (mappableForWrite && !memoryHandle->IsInitialized()) {
            std::ranges::fill(memoryHandle->GetData(), std::byte(0u));
        }
    }

    // Create the buffer and send the creation command.
    // This must happen after any potential error buffer creation as the server expects allocating
    // ids to be monotonically increasing
    Ref<Buffer> buffer = wireClient->Make<Buffer>(device->GetInstance(), device, descriptor);

    DeviceCreateBufferCmd cmd;
    cmd.deviceId = device->GetWireHandle(wireClient).id;
    cmd.descriptor = ToWireCmd(descriptor);
    cmd.result = buffer->GetWireHandle(wireClient);

    buffer->mState.Use([&](auto state) {
        state->memoryHandle = memoryHandle;

        if (descriptor->mappedAtCreation) {
            // If the buffer is mapped at creation, a memory handle is created and will be
            // destroyed on unmap if the buffer doesn't have Map* usage.
            // The buffer is mapped right now.
            state->mappedState = MapState::MappedAtCreation;
            state->mappedOffset = 0;
            state->mappedSize = checked_cast<size_t>(buffer->mSize);

            DAWN_ASSERT(state->memoryHandle != nullptr);
            state->mappedData = state->memoryHandle->GetData();
        }
    });

    const bool hasPersistentMap =
        device->APIHasFeature(wgpu::FeatureName::ChromiumExperimentalPersistentMap);
    const bool hasExtendedUsages =
        device->APIHasFeature(wgpu::FeatureName::BufferMapExtendedUsages) ||
        device->APIHasFeature(wgpu::FeatureName::BufferMapWriteExtendedUsages);
    const bool hasMappable =
        bool(descriptor->usage & (wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::MapRead));
    const bool hasNonMappable =
        bool(descriptor->usage & ~(wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::MapRead));
    const bool isPersistentlyMapped =
        hasPersistentMap && hasExtendedUsages && hasMappable && hasNonMappable;

    buffer->mIsPersistentlyMapped = isPersistentlyMapped;
    if (isPersistentlyMapped && descriptor->mappedAtCreation) {
        wireClient->RegisterPersistentlyMappedBuffer(buffer.Get());
        buffer->InitializeSnapshot();
    }

    wireClient->SerializeCommand(
        std::move(cmd),
        // Extensions to replace fields skipped by skip_serialize.
        CommandExtension<&DeviceCreateBufferCmd::memoryHandleCreateInfo>{
            memoryHandleCreateInfoLength, [&](Span<volatile std::byte> serializeBuffer) {
                if (memoryHandle != nullptr) {
                    // Serialize the MemoryHandle into the space after the command.
                    memoryHandle->SerializeCreate(std::span(serializeBuffer));
                }
            }});

    return ReturnToAPI2(std::move(buffer));
}

// static
Buffer* Buffer::CreateError(Device* device, const BufferDescriptor* descriptor) {
    if (descriptor->mappedAtCreation) {
        // This codepath isn't used (at the time of this writing). Just return nullptr
        // (pretend there was a mapping OOM), so we don't have to bother mapping the ErrorBuffer
        // (would have to return nullptr anyway if there was actually an OOM).
        device->HandleLogging(wgpu::LoggingType::Error,
                              "mappedAtCreation is not implemented for CreateErrorBuffer");
        return nullptr;
    }

    Client* client = device->GetClient();
    Ref<Buffer> buffer = client->Make<Buffer>(device->GetInstance(), device, descriptor);

    DeviceCreateErrorBufferCmd cmd;
    cmd.self = ToAPI(device);
    cmd.descriptor = ToWireCmd(descriptor);
    cmd.result = buffer->GetWireHandle(client);
    client->SerializeCommand(std::move(cmd));

    return ReturnToAPI2(std::move(buffer));
}

Buffer::Buffer(const ObjectBaseParams& params,
               Ref<Instance> instance,
               Device* device,
               const BufferDescriptor* descriptor)
    : RefCountedWithExternalCount<ObjectWithEventsBase>(params, std::move(instance)),
      mSize(descriptor->size),
      mUsage(descriptor->usage),
      mDestructMemoryHandleOnUnmap(
          descriptor->mappedAtCreation &&
          ((descriptor->usage & (wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::MapRead)) ==
           wgpu::BufferUsage::None)),
      mDevice(device) {}

void Buffer::DeleteThis() {
    if (mIsPersistentlyMapped) {
        GetClient()->UnregisterPersistentlyMappedBuffer(this);
    }
    mState.Use([&](auto state) { FreeMappedData(state); });
    ObjectWithEventsBase::DeleteThis();
}

void Buffer::WillDropLastExternalRef() {
    SetFutureStatus(wgpu::MapAsyncStatus::Aborted,
                    "Buffer was destroyed before mapping was resolved.");
}

ObjectType Buffer::GetObjectType() const {
    return ObjectType::Buffer;
}

void Buffer::SetFutureStatus(wgpu::MapAsyncStatus status, std::string_view message) {
    auto futureID = mState.Use([&](auto state) -> std::optional<FutureID> {
        if (!state->pendingMapRequest) {
            return std::nullopt;
        }

        FutureID result = state->pendingMapRequest->futureID;
        state->pendingMapRequest = std::nullopt;
        return result;
    });

    if (!futureID) {
        return;
    }
    auto wireStatus = GetEventManager().SetFutureReady<MapAsyncEvent>(*futureID, status, message);
    DAWN_CHECK(wireStatus == WireResult::Success);
}

Future Buffer::APIMapAsync(wgpu::MapMode mode,
                           size_t offset,
                           size_t size,
                           const WGPUBufferMapCallbackInfo& callbackInfo) {
    Client* client = GetClient();
    auto [futureIDInternal, tracked] =
        GetEventManager().TrackEvent(AcquireRef(new MapAsyncEvent(callbackInfo, this)));
    if (!tracked) {
        return {futureIDInternal};
    }

    bool success = mState.Use([&](auto state) {
        if (state->pendingMapRequest) {
            return false;
        }

        // Handle the defaulting of size required by WebGPU.
        if (size == WGPU_WHOLE_MAP_SIZE) {
            if (offset <= mSize) {
                size = checked_cast<size_t>(mSize - offset);
            } else {
                // Send any valid size to the server as the mapping will be rejected anyway.
                size = 0;
            }
        }

        // Set up the request structure that will hold information while this mapping is in flight.
        std::optional<MapRequestType> mapMode;
        if (mode & wgpu::MapMode::Read) {
            mapMode = MapRequestType::Read;
        } else if (mode & wgpu::MapMode::Write) {
            mapMode = MapRequestType::Write;
        }
        state->pendingMapRequest = {futureIDInternal, offset, size, mapMode};
        return true;
    });
    if (!success) {
        std::ignore = GetEventManager().SetFutureReady<MapAsyncEvent>(
            futureIDInternal, wgpu::MapAsyncStatus::Error,
            "Buffer already has an outstanding map pending.");
        return {futureIDInternal};
    }

    // Serialize the command to send to the server.
    BufferMapAsyncCmd cmd;
    cmd.bufferId = GetWireHandle(client).id;
    cmd.instanceId = GetInstance()->GetWireHandle(client).id;
    cmd.future = {futureIDInternal};
    cmd.mode = mode;
    cmd.offset = offset;
    cmd.size = size;

    client->SerializeCommand(std::move(cmd));
    return {futureIDInternal};
}

WireResult Client::DoBufferMapAsyncCallback(ObjectId instanceId,
                                            Future future,
                                            wgpu::MapAsyncStatus status,
                                            StringView message,
                                            Span<const std::byte> readDataUpdateInfo) {
    return SetFutureReady<Buffer::MapAsyncEvent>(instanceId, future.id, status, message,
                                                 readDataUpdateInfo);
}

void* Buffer::APIGetMappedRange(size_t offset, size_t size) {
    return mState.Use([&](auto state) -> void* {
        if (!state->IsMappedForWriting()) {
            if (state->IsMappedForReading()) {
                mDevice->HandleLogging(
                    wgpu::LoggingType::Error,
                    "GetMappedRange: Mapping is read-only. Use GetConstMappedRange instead.");
            }
            return nullptr;
        }
        Span<std::byte> range = state->GetMappedRange(offset, size);
        if (range.data() != nullptr && mIsPersistentlyMapped) {
            state->TrackWriteRange(offset, range.size());
        }
        return static_cast<void*>(range.data());
    });
}

const void* Buffer::APIGetConstMappedRange(size_t offset, size_t size) {
    return mState.Use([&](auto state) -> const void* {
        if (!(state->IsMappedForWriting() || state->IsMappedForReading())) {
            return nullptr;
        }
        return static_cast<const void*>(state->GetMappedRange(offset, size).data());
    });
}

wgpu::Status Buffer::APIWriteMappedRange(size_t offset, Span<const std::byte> data) {
    return mState.Use([&](auto state) {
        auto dst = state->GetMappedRange(offset, data.size());
        if (dst.data() == nullptr) {
            return wgpu::Status::Error;
        }
        if (mIsPersistentlyMapped && state->IsMappedForWriting()) {
            state->TrackWriteRange(offset, dst.size());
            state->AddForcedRange(offset, dst.size());
        }
        dst.CopyFrom(data);
        return wgpu::Status::Success;
    });
}

wgpu::Status Buffer::APIReadMappedRange(size_t offset, Span<std::byte> data) {
    return mState.Use([&](auto state) {
        auto src = state->GetMappedRange(offset, data.size());
        if (src.data() == nullptr) {
            return wgpu::Status::Error;
        }
        data.CopyFrom(src);
        return wgpu::Status::Success;
    });
}

void Buffer::APIUnmap() {
    Client* client = GetClient();

    if (mIsPersistentlyMapped) {
        // Flush only modified and forced subranges rather than overwriting the entire server buffer
        // with client staging memory (which would clobber untouched or GPU-written Storage ranges).
        FlushModifiedMappedData();
        client->UnregisterPersistentlyMappedBuffer(this);

        mState.Use([&](auto state) {
            if (state->IsMappedForWriting() && mDestructMemoryHandleOnUnmap) {
                state->mappedData = {};
                state->memoryHandle = nullptr;
            }
            state->mappedState = MapState::Unmapped;
            state->mappedOffset = 0;
            state->mappedSize = 0;
            state->writeRanges.clear();
            state->writeRanges.shrink_to_fit();
            state->forcedRanges.clear();
            state->forcedRanges.shrink_to_fit();
        });

        SetFutureStatus(wgpu::MapAsyncStatus::Aborted,
                        "Buffer was unmapped before mapping was resolved.");

        BufferUnmapCmd unmapCmd{};
        unmapCmd.self = ToAPI(this);
        client->SerializeCommand(std::move(unmapCmd));
        return;
    }

    // Invalidate the local pointer, and cancel all other in-flight requests that would
    // turn into errors anyway (you can't double map). This prevents race when the following
    // happens, where the application code would have unmapped a buffer but still receive a
    // callback:
    //   - Client -> Server: MapRequest1, Unmap, MapRequest2
    //   - Server -> Client: Result of MapRequest1
    //   - Unmap locally on the client
    //   - Server -> Client: Result of MapRequest2
    ObjectId bufferId = 0;
    size_t flushOffset = 0;
    size_t flushSize = 0;
    std::shared_ptr<MemoryTransferService::MemoryHandle> memoryHandle;

    mState.Use([&](auto state) {
        if (state->IsMappedForWriting()) {
            // Writes need to be flushed before Unmap is sent. Unmap calls all associated
            // in-flight callbacks which may read the updated data.
            DAWN_ASSERT(state->memoryHandle != nullptr);

            bufferId = GetWireHandle(client).id;
            flushOffset = state->mappedOffset;
            flushSize = state->mappedSize;

            memoryHandle = state->memoryHandle;

            // If mDestructMemoryHandleOnUnmap is true, that means the memory handle is merely
            // for mappedAtCreation usage. It is destroyed on unmap after flush to server
            // instead of at buffer destruction.
            if (mDestructMemoryHandleOnUnmap) {
                state->mappedData = {};
                state->memoryHandle = nullptr;
            }
        }

        // Free map access tokens and any tracked persistent-write subranges
        state->mappedState = MapState::Unmapped;
        state->mappedOffset = 0;
        state->mappedSize = 0;
        state->writeRanges.clear();
        state->writeRanges.shrink_to_fit();
        state->forcedRanges.clear();
        state->forcedRanges.shrink_to_fit();
    });

    if (memoryHandle) {
        constexpr size_t kMaxSyncChunkSize = 4 * 1024 * 1024;
        if (flushSize <= kMaxSyncChunkSize) {
            BufferUpdateMappedDataCmd cmd{};
            cmd.bufferId = bufferId;
            cmd.offset = flushOffset;
            cmd.size = flushSize;
            client->SerializeCommand(
                std::move(cmd),
                CommandExtension<&BufferUpdateMappedDataCmd::dataUpdateInfo>{
                    memoryHandle->GetSerializeDataUpdateSize(flushOffset, flushSize),
                    [&](Span<volatile std::byte> serializeBuffer) {
                        memoryHandle->SerializeDataUpdate(serializeBuffer, flushOffset, flushSize);
                    }});
        } else {
            size_t sent = 0;
            while (sent < flushSize) {
                const size_t chunkOffset = flushOffset + sent;
                const size_t chunkSize = std::min(kMaxSyncChunkSize, flushSize - sent);
                BufferUpdateMappedDataCmd cmd{};
                cmd.bufferId = bufferId;
                cmd.offset = chunkOffset;
                cmd.size = chunkSize;
                client->SerializeCommand(
                    std::move(cmd),
                    CommandExtension<&BufferUpdateMappedDataCmd::dataUpdateInfo>{
                        memoryHandle->GetSerializeDataUpdateSize(chunkOffset, chunkSize),
                        [&](Span<volatile std::byte> serializeBuffer) {
                            memoryHandle->SerializeDataUpdate(serializeBuffer, chunkOffset,
                                                              chunkSize);
                        }});
                sent += chunkSize;
            }
        }
    }

    SetFutureStatus(wgpu::MapAsyncStatus::Aborted,
                    "Buffer was unmapped before mapping was resolved.");

    BufferUnmapCmd unmapCmd{};
    unmapCmd.self = ToAPI(this);
    client->SerializeCommand(std::move(unmapCmd));
}

void Buffer::APIDestroy() {
    if (mIsPersistentlyMapped) {
        GetClient()->UnregisterPersistentlyMappedBuffer(this);
    }

    Client* client = GetClient();

    // Remove the current mapping and destroy MemoryHandle.
    mState.Use([&](auto state) { FreeMappedData(state); });
    SetFutureStatus(wgpu::MapAsyncStatus::Aborted,
                    "Buffer was destroyed before mapping was resolved.");

    BufferDestroyCmd cmd{};
    cmd.self = ToAPI(this);
    client->SerializeCommand(std::move(cmd));
}

wgpu::BufferUsage Buffer::APIGetUsage() const {
    return mUsage;
}

uint64_t Buffer::APIGetSize() const {
    return mSize;
}

wgpu::BufferMapState Buffer::APIGetMapState() const {
    return mState.Use([](auto state) {
        switch (state->mappedState) {
            case MapState::MappedForRead:
            case MapState::MappedForWrite:
            case MapState::MappedAtCreation:
                return wgpu::BufferMapState::Mapped;
            case MapState::Unmapped:
                if (state->pendingMapRequest) {
                    return wgpu::BufferMapState::Pending;
                } else {
                    return wgpu::BufferMapState::Unmapped;
                }
        }
        DAWN_UNREACHABLE();
    });
}

void Buffer::FreeMappedData(GuardedState& state) {
    state->mappedOffset = 0;
    state->mappedSize = 0;
    state->mappedData = {};
    state->memoryHandle = nullptr;
    state->mappedState = MapState::Unmapped;
    state->writeRanges.clear();
    state->writeRanges.shrink_to_fit();
    state->forcedRanges.clear();
    state->forcedRanges.shrink_to_fit();
}

bool Buffer::State::IsMappedForReading() const {
    return mappedState == MapState::MappedForRead;
}

bool Buffer::State::IsMappedForWriting() const {
    return mappedState == MapState::MappedForWrite || mappedState == MapState::MappedAtCreation;
}

Span<std::byte> Buffer::State::GetMappedRange(size_t offset, size_t size) const {
    auto CanGetMappedRange = [&]() {
        if (!IsMappedForReading() && !IsMappedForWriting()) {
            return false;
        }

        size_t bufferSize = mappedData.size();
        if (offset % 8 != 0 || offset < mappedOffset || offset > bufferSize) {
            return false;
        }

        size_t rangeSize = size == WGPU_WHOLE_MAP_SIZE ? bufferSize - offset : size;

        if (rangeSize % 4 != 0 || rangeSize > mappedSize) {
            return false;
        }

        size_t offsetInMappedRange = offset - mappedOffset;
        return offsetInMappedRange <= mappedSize - rangeSize;
    };

    if (CanGetMappedRange()) {
        if (size == WGPU_WHOLE_MAP_SIZE) {
            return mappedData.subspan(offset);
        } else {
            return mappedData.subspan(offset, size);
        }
    }
    return {};
}

void Buffer::State::TrackWriteRange(size_t reqOffset, size_t reqSize) {
    if (reqSize == 0 || mappedData.empty() || reqOffset >= mappedData.size()) {
        return;
    }
    const size_t mappedLimit = std::min(mappedOffset + mappedSize, mappedData.size());
    size_t reqEnd = reqOffset + reqSize;
    reqOffset = std::max(reqOffset & ~size_t(7), mappedOffset);
    reqEnd = std::min((reqEnd + 7) & ~size_t(7), mappedLimit);
    if (reqOffset >= reqEnd) {
        return;
    }

    auto it = std::lower_bound(
        writeRanges.begin(), writeRanges.end(), reqOffset,
        [](const WriteRange& r, size_t off) { return r.offset + r.size <= off; });
    if (it != writeRanges.end() && it->offset <= reqOffset && it->offset + it->size >= reqEnd) {
        return;
    }

    size_t cur = reqOffset;
    while (cur < reqEnd) {
        if (it == writeRanges.end() || it->offset > cur) {
            const size_t gapEnd = (it == writeRanges.end()) ? reqEnd : std::min(reqEnd, it->offset);
            const size_t gapSize = gapEnd - cur;
            WriteRange newRange;
            newRange.offset = cur;
            newRange.size = gapSize;
            const std::byte* src = mappedData.data() + cur;
            newRange.snapshot.assign(src, src + gapSize);
            it = writeRanges.insert(it, std::move(newRange));
            ++it;
            cur = gapEnd;
        } else {
            cur = it->offset + it->size;
            ++it;
        }
    }
}

void Buffer::State::AddForcedRange(size_t reqOffset, size_t reqSize) {
    if (reqSize == 0 || mappedData.empty() || reqOffset >= mappedData.size()) {
        return;
    }
    const size_t mappedLimit = std::min(mappedOffset + mappedSize, mappedData.size());
    size_t reqEnd = std::min(reqOffset + reqSize, mappedLimit);
    reqOffset = std::max(reqOffset, mappedOffset);
    if (reqOffset >= reqEnd) {
        return;
    }

    auto it = std::lower_bound(
        forcedRanges.begin(), forcedRanges.end(), reqOffset,
        [](const ForcedRange& r, size_t off) { return r.offset + r.size < off; });
    if (it == forcedRanges.end() || it->offset > reqEnd) {
        forcedRanges.insert(it, ForcedRange{reqOffset, reqEnd - reqOffset});
        return;
    }

    size_t mergedStart = std::min(reqOffset, it->offset);
    size_t mergedEnd = std::max(reqEnd, it->offset + it->size);
    auto last = it + 1;
    while (last != forcedRanges.end() && last->offset <= mergedEnd) {
        mergedEnd = std::max(mergedEnd, last->offset + last->size);
        ++last;
    }
    it->offset = mergedStart;
    it->size = mergedEnd - mergedStart;
    forcedRanges.erase(it + 1, last);
}

bool Buffer::State::PendingRequestIs(FutureID futureID) const {
    return pendingMapRequest && pendingMapRequest->futureID == futureID;
}

bool Buffer::IsPersistentlyMapped() const {
    return mIsPersistentlyMapped;
}

void Buffer::InitializeSnapshot() {
    mState.Use([&](auto state) {
        state->writeRanges.clear();
        state->forcedRanges.clear();
    });
}

void Buffer::FlushModifiedMappedData() {
    Client* client = GetClient();
    mState.Use([&](auto state) {
        if (!state->IsMappedForWriting() || state->memoryHandle == nullptr) {
            return;
        }

        Span<std::byte> mapped = state->mappedData;
        if (mapped.empty() || (state->writeRanges.empty() && state->forcedRanges.empty())) {
            return;
        }

        const size_t totalBytes = mapped.size();
        const size_t mappedStart = state->mappedOffset;
        const size_t mappedEnd = state->mappedOffset + state->mappedSize;
        if (mappedStart >= mappedEnd || mappedEnd > totalBytes) {
            return;
        }

        constexpr size_t kCoarseBlockSize = 256;
        constexpr size_t kMaxSyncChunkSize = 4 * 1024 * 1024;
        const ObjectId bufferId = GetWireHandle(client).id;
        auto memoryHandle = state->memoryHandle;

        if (!state->forcedRanges.empty()) {
            const uint8_t* mappedBytes = reinterpret_cast<const uint8_t*>(mapped.data());
            for (const ForcedRange& forced : state->forcedRanges) {
                if (forced.size == 0 || forced.offset < mappedStart ||
                    forced.offset + forced.size > mappedEnd) {
                    continue;
                }
                const size_t forcedEnd = forced.offset + forced.size;
                auto wit = std::lower_bound(
                    state->writeRanges.begin(), state->writeRanges.end(), forced.offset,
                    [](const WriteRange& r, size_t off) { return r.offset + r.size <= off; });
                for (; wit != state->writeRanges.end() && wit->offset < forcedEnd; ++wit) {
                    if (wit->snapshot.size() != wit->size) {
                        continue;
                    }
                    const size_t copyStart = std::max(forced.offset, wit->offset);
                    const size_t copyEnd = std::min(forcedEnd, wit->offset + wit->size);
                    if (copyStart < copyEnd) {
                        std::memcpy(reinterpret_cast<uint8_t*>(wit->snapshot.data()) +
                                        (copyStart - wit->offset),
                                    mappedBytes + copyStart, copyEnd - copyStart);
                    }
                }

                size_t sent = 0;
                while (sent < forced.size) {
                    const size_t syncOffset = forced.offset + sent;
                    const size_t chunkSize = std::min(kMaxSyncChunkSize, forced.size - sent);
                    BufferUpdateMappedDataCmd cmd{};
                    cmd.bufferId = bufferId;
                    cmd.offset = syncOffset;
                    cmd.size = chunkSize;
                    client->SerializeCommand(
                        std::move(cmd),
                        CommandExtension<&BufferUpdateMappedDataCmd::dataUpdateInfo>{
                            memoryHandle->GetSerializeDataUpdateSize(syncOffset, chunkSize),
                            [&](Span<volatile std::byte> serializeBuffer) {
                                memoryHandle->SerializeDataUpdate(serializeBuffer, syncOffset,
                                                                  chunkSize);
                            }});
                    sent += chunkSize;
                }
            }
            state->forcedRanges.clear();
        }

        for (WriteRange& range : state->writeRanges) {
            const size_t rangeStart = range.offset;
            const size_t len = range.size;
            if (len == 0 || rangeStart < mappedStart || rangeStart + len > mappedEnd ||
                range.snapshot.size() != len) {
                continue;
            }

            const uint8_t* cur = reinterpret_cast<const uint8_t*>(mapped.data()) + rangeStart;
            uint8_t* snap = reinterpret_cast<uint8_t*>(range.snapshot.data());

            auto emitDirtySpan = [&](size_t relStart, size_t relEnd) {
                size_t pos = relStart;
                while (pos < relEnd) {
                    const size_t chunkSize = std::min(kMaxSyncChunkSize, relEnd - pos);
                    std::memcpy(snap + pos, cur + pos, chunkSize);
                    const size_t syncOffset = rangeStart + pos;

                    BufferUpdateMappedDataCmd cmd{};
                    cmd.bufferId = bufferId;
                    cmd.offset = syncOffset;
                    cmd.size = chunkSize;
                    client->SerializeCommand(
                        std::move(cmd),
                        CommandExtension<&BufferUpdateMappedDataCmd::dataUpdateInfo>{
                            memoryHandle->GetSerializeDataUpdateSize(syncOffset, chunkSize),
                            [&](Span<volatile std::byte> serializeBuffer) {
                                memoryHandle->SerializeDataUpdate(serializeBuffer, syncOffset,
                                                                  chunkSize);
                            }});
                    pos += chunkSize;
                }
            };

            // Fast unrolled 64-bit / WASM SIMD128 equality check: avoids Emscripten musl
            // byte-by-byte std::memcmp overhead when scanning persistently mapped heaps.
            auto fastBlocksEqual = [](const uint8_t* a, const uint8_t* b, size_t n) -> bool {
                size_t i = 0;
#if defined(__wasm_simd128__)
                for (; i + 64 <= n; i += 64) {
                    v128_t x0 = wasm_v128_xor(wasm_v128_load(a + i), wasm_v128_load(b + i));
                    v128_t x1 = wasm_v128_xor(wasm_v128_load(a + i + 16), wasm_v128_load(b + i + 16));
                    v128_t x2 = wasm_v128_xor(wasm_v128_load(a + i + 32), wasm_v128_load(b + i + 32));
                    v128_t x3 = wasm_v128_xor(wasm_v128_load(a + i + 48), wasm_v128_load(b + i + 48));
                    v128_t any = wasm_v128_or(wasm_v128_or(x0, x1), wasm_v128_or(x2, x3));
                    if (wasm_v128_any_true(any)) {
                        return false;
                    }
                }
                for (; i + 16 <= n; i += 16) {
                    v128_t x = wasm_v128_xor(wasm_v128_load(a + i), wasm_v128_load(b + i));
                    if (wasm_v128_any_true(x)) {
                        return false;
                    }
                }
#else
                for (; i + 32 <= n; i += 32) {
                    uint64_t a0, b0, a1, b1, a2, b2, a3, b3;
                    std::memcpy(&a0, a + i, 8);
                    std::memcpy(&b0, b + i, 8);
                    std::memcpy(&a1, a + i + 8, 8);
                    std::memcpy(&b1, b + i + 8, 8);
                    std::memcpy(&a2, a + i + 16, 8);
                    std::memcpy(&b2, b + i + 16, 8);
                    std::memcpy(&a3, a + i + 24, 8);
                    std::memcpy(&b3, b + i + 24, 8);
                    if (((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) != 0) {
                        return false;
                    }
                }
#endif
                for (; i + 8 <= n; i += 8) {
                    uint64_t av, bv;
                    std::memcpy(&av, a + i, 8);
                    std::memcpy(&bv, b + i, 8);
                    if (av != bv) {
                        return false;
                    }
                }
                for (; i < n; ++i) {
                    if (a[i] != b[i]) {
                        return false;
                    }
                }
                return true;
            };

            bool inRun = false;
            size_t runStart = 0;
            size_t runEnd = 0;

            for (size_t blockOffset = 0; blockOffset < len; blockOffset += kCoarseBlockSize) {
                const size_t blockLen = std::min(kCoarseBlockSize, len - blockOffset);
                if (fastBlocksEqual(cur + blockOffset, snap + blockOffset, blockLen)) {
                    if (inRun) {
                        emitDirtySpan(runStart, runEnd);
                        inRun = false;
                    }
                    continue;
                }

                size_t blockFirstDiff = blockLen;
                size_t blockLastDiffEnd = 0;
                size_t w = 0;
                for (; w + 8 <= blockLen; w += 8) {
                    uint64_t a = 0;
                    uint64_t b = 0;
                    std::memcpy(&a, cur + blockOffset + w, 8);
                    std::memcpy(&b, snap + blockOffset + w, 8);
                    if (a != b) {
                        if (blockFirstDiff == blockLen) {
                            blockFirstDiff = w;
                        }
                        blockLastDiffEnd = w + 8;
                    }
                }
                if (w < blockLen) {
                    if (std::memcmp(cur + blockOffset + w, snap + blockOffset + w,
                                    blockLen - w) != 0) {
                        if (blockFirstDiff == blockLen) {
                            blockFirstDiff = w;
                        }
                        blockLastDiffEnd = blockLen;
                    }
                }

                if (blockFirstDiff < blockLen) {
                    if (!inRun) {
                        runStart = blockOffset + blockFirstDiff;
                        inRun = true;
                    }
                    runEnd = blockOffset + blockLastDiffEnd;
                }
            }

            if (inRun) {
                emitDirtySpan(runStart, runEnd);
            }
        }
    });
}

}  // namespace dawn::wire::client
