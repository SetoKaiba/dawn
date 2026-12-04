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

#include "src/tint/lang/core/type/storage_buffer.h"

#include "gmock/gmock.h"
#include "src/tint/api/common/resource_type.h"
#include "src/tint/lang/core/type/helper_test.h"
#include "src/tint/lang/core/type/manager.h"
#include "src/tint/lang/core/type/resource_type.h"

namespace tint::core::type {
namespace {

using StorageBufferTest = TestHelper;

TEST_F(StorageBufferTest, Creation) {
    Manager ty;
    auto* ro = ty.storage_buffer(core::Access::kRead);
    auto* rw = ty.storage_buffer(core::Access::kReadWrite);

    EXPECT_EQ(ro->Access(), core::Access::kRead);
    EXPECT_EQ(ro->FriendlyName(), "storage_buffer<read>");
    EXPECT_EQ(ro->IdentifierName(), "storage_buffer_read");
    EXPECT_TRUE(ro->IsHandle());

    EXPECT_EQ(rw->Access(), core::Access::kReadWrite);
    EXPECT_EQ(rw->FriendlyName(), "storage_buffer<read_write>");
    EXPECT_EQ(rw->IdentifierName(), "storage_buffer_read_write");
    EXPECT_TRUE(rw->IsHandle());
}

TEST_F(StorageBufferTest, HashAndEquals) {
    Manager ty;
    auto* ro1 = ty.storage_buffer(core::Access::kRead);
    auto* ro2 = ty.storage_buffer(core::Access::kRead);
    auto* rw1 = ty.storage_buffer(core::Access::kReadWrite);
    auto* rw2 = ty.storage_buffer(core::Access::kReadWrite);

    EXPECT_EQ(ro1, ro2);
    EXPECT_EQ(rw1, rw2);
    EXPECT_NE(ro1, rw1);
}

TEST_F(StorageBufferTest, Clone) {
    Manager ty;
    auto* ro = ty.storage_buffer(core::Access::kRead);
    auto* rw = ty.storage_buffer(core::Access::kReadWrite);

    core::type::Manager mgr;
    core::type::CloneContext ctx{{nullptr}, {nullptr, &mgr}};

    auto* c_ro = ro->Clone(ctx);
    auto* c_rw = rw->Clone(ctx);
    EXPECT_EQ(c_ro->Access(), core::Access::kRead);
    EXPECT_EQ(c_rw->Access(), core::Access::kReadWrite);
    EXPECT_NE(c_ro, c_rw);
}

TEST_F(StorageBufferTest, ResourceTypeAndConvertsFrom) {
    Manager ty;
    auto* ro = ty.storage_buffer(core::Access::kRead);
    auto* rw = ty.storage_buffer(core::Access::kReadWrite);

    EXPECT_EQ(TypeToResourceType(ro), ResourceType::kStorageBuffer_read);
    EXPECT_EQ(TypeToResourceType(rw), ResourceType::kStorageBuffer_read_write);
    EXPECT_EQ(DefaultResourceTypeFor(ro), ResourceType::kStorageBuffer_read);
    EXPECT_EQ(DefaultResourceTypeFor(rw), ResourceType::kStorageBuffer_read_write);
    EXPECT_EQ(ResourceTypeToType(ty, ResourceType::kStorageBuffer_read), ro);
    EXPECT_EQ(ResourceTypeToType(ty, ResourceType::kStorageBuffer_read_write), rw);

    EXPECT_TRUE(IsStorageBuffer(ResourceType::kStorageBuffer_read));
    EXPECT_TRUE(IsStorageBuffer(ResourceType::kStorageBuffer_read_write));
    EXPECT_FALSE(IsStorageBuffer(ResourceType::kEmpty));

    // storage_buffer<read> converts from both kStorageBuffer_read and kStorageBuffer_read_write.
    EXPECT_THAT(ConvertsFrom(ro), testing::ElementsAre(ResourceType::kStorageBuffer_read,
                                                       ResourceType::kStorageBuffer_read_write));
    // storage_buffer<read_write> matches only kStorageBuffer_read_write (no extra conversions).
    EXPECT_TRUE(ConvertsFrom(rw).empty());
}

}  // namespace
}  // namespace tint::core::type
