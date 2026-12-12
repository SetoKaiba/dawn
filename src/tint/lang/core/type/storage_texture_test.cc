// Copyright 2022 The Dawn & Tint Authors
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

#include "src/tint/lang/core/type/storage_texture.h"

#include "src/tint/lang/core/type/depth_texture.h"
#include "src/tint/lang/core/type/f32.h"
#include "src/tint/lang/core/type/helper_test.h"
#include "src/tint/lang/core/type/i32.h"
#include "src/tint/lang/core/type/manager.h"
#include "src/tint/lang/core/type/texture_dimension.h"
#include "src/tint/lang/core/type/u32.h"
#include "src/tint/lang/core/type/void.h"

namespace tint::core::type {
namespace {

using StorageTextureTest = TestHelper;

TEST_F(StorageTextureTest, Creation) {
    Manager ty;
    auto* a = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    auto* b = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    auto* c = ty.storage_texture(TextureDimension::k2d, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    auto* d = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kR32Float,
                                 core::Access::kReadWrite);
    auto* e = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kRead);

    EXPECT_TRUE(a->Type()->Is<F32>());
    EXPECT_EQ(a->Dim(), TextureDimension::kCube);

    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
    EXPECT_NE(a, d);
    EXPECT_NE(a, e);
}

TEST_F(StorageTextureTest, Hash) {
    Manager ty;
    auto* a = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    auto* b = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);

    EXPECT_EQ(a->unique_hash, b->unique_hash);
}

TEST_F(StorageTextureTest, Equals) {
    Manager ty;
    auto* a = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    auto* b = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    auto* c = ty.storage_texture(TextureDimension::k2d, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    auto* d = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kR32Float,
                                 core::Access::kReadWrite);
    auto* e = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kRead);

    EXPECT_TRUE(a->Equals(*b));
    EXPECT_FALSE(a->Equals(*c));
    EXPECT_FALSE(a->Equals(*d));
    EXPECT_FALSE(a->Equals(*e));
    EXPECT_FALSE(a->Equals(Void{}));
}

TEST_F(StorageTextureTest, Dim) {
    Manager ty;
    auto* s = ty.storage_texture(TextureDimension::k2dArray, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    EXPECT_EQ(s->Dim(), TextureDimension::k2dArray);
}

TEST_F(StorageTextureTest, Format) {
    Manager ty;
    auto* s = ty.storage_texture(TextureDimension::k2dArray, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    EXPECT_EQ(s->TexelFormat(), core::TexelFormat::kRgba32Float);
}

TEST_F(StorageTextureTest, FriendlyName) {
    Manager ty;
    auto* s = ty.storage_texture(TextureDimension::k2dArray, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    EXPECT_EQ(s->FriendlyName(), "texture_storage_2d_array<rgba32float, read_write>");
}

TEST_F(StorageTextureTest, IdentifierName) {
    Manager ty;
    auto* s = ty.storage_texture(TextureDimension::k2dArray, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);
    EXPECT_EQ(s->IdentifierName(), "texture_storage_2d_array_rgba32float_read_write");
}

TEST_F(StorageTextureTest, F32) {
    Manager ty;
    auto* s = ty.storage_texture(TextureDimension::k2dArray, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);

    ASSERT_TRUE(s->Is<Texture>());
    ASSERT_TRUE(s->Is<StorageTexture>());
    EXPECT_TRUE(s->As<StorageTexture>()->Type()->Is<F32>());
}

TEST_F(StorageTextureTest, U32) {
    Manager ty;
    auto* s = ty.storage_texture(TextureDimension::k2dArray, core::TexelFormat::kRg32Uint,
                                 core::Access::kReadWrite);

    ASSERT_TRUE(s->Is<Texture>());
    ASSERT_TRUE(s->Is<StorageTexture>());
    EXPECT_TRUE(s->As<StorageTexture>()->Type()->Is<U32>());
}

TEST_F(StorageTextureTest, I32) {
    Manager ty;
    auto* s = ty.storage_texture(TextureDimension::k2dArray, core::TexelFormat::kRgba32Sint,
                                 core::Access::kReadWrite);

    ASSERT_TRUE(s->Is<Texture>());
    ASSERT_TRUE(s->Is<StorageTexture>());
    EXPECT_TRUE(s->As<StorageTexture>()->Type()->Is<I32>());
}

TEST_F(StorageTextureTest, Clone) {
    Manager ty;
    auto* a = ty.storage_texture(TextureDimension::kCube, core::TexelFormat::kRgba32Float,
                                 core::Access::kReadWrite);

    core::type::Manager mgr;
    core::type::CloneContext ctx{{nullptr}, {nullptr, &mgr}};

    auto* mt = a->Clone(ctx);
    EXPECT_EQ(mt->Dim(), TextureDimension::kCube);
    EXPECT_EQ(mt->TexelFormat(), core::TexelFormat::kRgba32Float);
    EXPECT_TRUE(mt->Type()->Is<F32>());
}

TEST_F(StorageTextureTest, Formatless_Creation_Hash_Equals) {
    Manager ty;
    auto* f32_w1 = ty.storage_texture(TextureDimension::k2d, core::Access::kWrite, ty.f32());
    auto* f32_w2 = ty.storage_texture(TextureDimension::k2d, core::Access::kWrite, ty.f32());
    auto* i32_w = ty.storage_texture(TextureDimension::k2d, core::Access::kWrite, ty.i32());
    auto* u32_w = ty.storage_texture(TextureDimension::k2d, core::Access::kWrite, ty.u32());
    auto* f32_rw = ty.storage_texture(TextureDimension::k2d, core::Access::kReadWrite, ty.f32());
    auto* f32_3d = ty.storage_texture(TextureDimension::k3d, core::Access::kWrite, ty.f32());
    auto* fmt_f32_w =
        ty.storage_texture(TextureDimension::k2d, core::TexelFormat::kR32Float, core::Access::kWrite);

    EXPECT_EQ(f32_w1, f32_w2);
    EXPECT_EQ(f32_w1->unique_hash, f32_w2->unique_hash);
    EXPECT_TRUE(f32_w1->Equals(*f32_w2));

    EXPECT_NE(f32_w1, i32_w);
    EXPECT_NE(f32_w1, u32_w);
    EXPECT_NE(i32_w, u32_w);
    EXPECT_NE(f32_w1, f32_rw);
    EXPECT_NE(f32_w1, f32_3d);
    EXPECT_NE(f32_w1, fmt_f32_w);

    EXPECT_FALSE(f32_w1->Equals(*i32_w));
    EXPECT_FALSE(f32_w1->Equals(*u32_w));
    EXPECT_FALSE(i32_w->Equals(*u32_w));
    EXPECT_FALSE(f32_w1->Equals(*f32_rw));
    EXPECT_FALSE(f32_w1->Equals(*fmt_f32_w));

    EXPECT_EQ(f32_w1->TexelFormat(), core::TexelFormat::kUndefined);
    EXPECT_TRUE(f32_w1->Type()->Is<F32>());
    EXPECT_TRUE(i32_w->Type()->Is<I32>());
    EXPECT_TRUE(u32_w->Type()->Is<U32>());
}

TEST_F(StorageTextureTest, Formatless_FriendlyName_IdentifierName) {
    Manager ty;
    auto* f32_w = ty.storage_texture(TextureDimension::k2d, core::Access::kWrite, ty.f32());
    auto* i32_rw =
        ty.storage_texture(TextureDimension::k2dArray, core::Access::kReadWrite, ty.i32());
    auto* u32_3d = ty.storage_texture(TextureDimension::k3d, core::Access::kWrite, ty.u32());

    EXPECT_EQ(f32_w->FriendlyName(), "texture_storage_2d<f32, write>");
    EXPECT_EQ(f32_w->IdentifierName(), "texture_storage_2d_f32_write");
    EXPECT_EQ(i32_rw->FriendlyName(), "texture_storage_2d_array<i32, read_write>");
    EXPECT_EQ(i32_rw->IdentifierName(), "texture_storage_2d_array_i32_read_write");
    EXPECT_EQ(u32_3d->FriendlyName(), "texture_storage_3d<u32, write>");
    EXPECT_EQ(u32_3d->IdentifierName(), "texture_storage_3d_u32_write");
}

TEST_F(StorageTextureTest, Formatless_Clone) {
    Manager ty;
    auto* a = ty.storage_texture(TextureDimension::k2d, core::Access::kReadWrite, ty.u32());

    core::type::Manager mgr;
    core::type::CloneContext ctx{{nullptr}, {nullptr, &mgr}};

    auto* mt = a->Clone(ctx);
    EXPECT_EQ(mt->Dim(), TextureDimension::k2d);
    EXPECT_EQ(mt->TexelFormat(), core::TexelFormat::kUndefined);
    EXPECT_EQ(mt->Access(), core::Access::kReadWrite);
    EXPECT_TRUE(mt->Type()->Is<U32>());
}

}  // namespace
}  // namespace tint::core::type
