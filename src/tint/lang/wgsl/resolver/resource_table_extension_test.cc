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

#include "gmock/gmock.h"
#include "src/tint/lang/core/type/texture_dimension.h"
#include "src/tint/lang/wgsl/resolver/resolver.h"
#include "src/tint/lang/wgsl/resolver/resolver_helper_test.h"

using namespace tint::core::fluent_types;     // NOLINT
using namespace tint::core::number_suffixes;  // NOLINT

namespace tint::resolver {
namespace {

using ResolverResourceTableTest = ResolverTest;

TEST_F(ResolverResourceTableTest, HasResourceWithExtension) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto* call =
        Call(Ident("hasResource", ty.depth_texture(core::type::TextureDimension::k2d)), 1_u);
    Func("foo", Empty, ty.void_(),
         Vector{
             Assign(Phony(), call),
         });

    EXPECT_TRUE(r()->Resolve()) << r()->error();
}

TEST_F(ResolverResourceTableTest, HasResourceWithoutExtension) {
    auto* call =
        Call(Ident("hasResource", ty.depth_texture(core::type::TextureDimension::k2d)), 1_u);
    Func("foo", Empty, ty.void_(),
         Vector{
             Assign(Phony(), call),
         });

    EXPECT_FALSE(r()->Resolve());
    EXPECT_EQ(
        r()->error(),
        R"(error: cannot call built-in function 'hasResource' without extension 'chromium_experimental_resource_table')");
}

TEST_F(ResolverResourceTableTest, GetResourceWithExtension) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto* call =
        Call(Ident("getResource", ty.depth_texture(core::type::TextureDimension::k2d)), 1_u);
    Func("foo", Empty, ty.void_(),
         Vector{
             Assign(Phony(), call),
         });

    EXPECT_TRUE(r()->Resolve()) << r()->error();
}

TEST_F(ResolverResourceTableTest, GetResourceWithoutExtension) {
    auto* call =
        Call(Ident("getResource", ty.depth_texture(core::type::TextureDimension::k2d)), 1_u);
    Func("foo", Empty, ty.void_(),
         Vector{
             Assign(Phony(), call),
         });

    EXPECT_FALSE(r()->Resolve());
    EXPECT_EQ(
        r()->error(),
        R"(error: cannot call built-in function 'getResource' without extension 'chromium_experimental_resource_table')");
}

TEST_F(ResolverResourceTableTest, HasResource_FormatlessStorageTextures) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    Vector<const ast::Statement*, 24> stmts;
    const core::type::TextureDimension dims[] = {
        core::type::TextureDimension::k1d,
        core::type::TextureDimension::k2d,
        core::type::TextureDimension::k2dArray,
        core::type::TextureDimension::k3d,
    };
    const core::Access accesses[] = {core::Access::kWrite, core::Access::kReadWrite};
    for (auto dim : dims) {
        for (auto access : accesses) {
            stmts.Push(Assign(Phony(), Call(Ident("hasResource",
                                                  ty.storage_texture(dim, ty.f32(), access)),
                                            0_u)));
            stmts.Push(Assign(Phony(), Call(Ident("hasResource",
                                                  ty.storage_texture(dim, ty.i32(), access)),
                                            1_u)));
            stmts.Push(Assign(Phony(), Call(Ident("hasResource",
                                                  ty.storage_texture(dim, ty.u32(), access)),
                                            2_u)));
        }
    }
    Func("foo", Empty, ty.void_(), std::move(stmts), Vector{Stage(ast::PipelineStage::kCompute),
                                                            WorkgroupSize(1_i)});

    EXPECT_TRUE(r()->Resolve()) << r()->error();
}

TEST_F(ResolverResourceTableTest, GetResource_FormatlessStorageTexture_StoreLoadDimensions) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto make_st = [&](core::type::TextureDimension dim, ast::Type subtype, core::Access access) {
        return ty.storage_texture(dim, subtype, access);
    };

    Func("main", Empty, ty.void_(),
         Vector{
             CallStmt(Call("textureStore",
                           Call(Ident("getResource", make_st(core::type::TextureDimension::k2d,
                                                             ty.f32(), core::Access::kWrite)),
                                0_u),
                           Call<vec2<i32>>(0_i, 0_i), Call<vec4<f32>>(1_f))),
             CallStmt(Call("textureStore",
                           Call(Ident("getResource", make_st(core::type::TextureDimension::k2d,
                                                             ty.i32(), core::Access::kWrite)),
                                1_u),
                           Call<vec2<i32>>(0_i, 0_i), Call<vec4<i32>>(1_i))),
             CallStmt(Call("textureStore",
                           Call(Ident("getResource", make_st(core::type::TextureDimension::k2d,
                                                             ty.u32(), core::Access::kWrite)),
                                2_u),
                           Call<vec2<u32>>(0_u, 0_u), Call<vec4<u32>>(1_u))),
             Assign(Phony(),
                    Call("textureLoad",
                         Call(Ident("getResource", make_st(core::type::TextureDimension::k2d,
                                                           ty.f32(), core::Access::kReadWrite)),
                              3_u),
                         Call<vec2<i32>>(0_i, 0_i))),
             Assign(Phony(),
                    Call("textureLoad",
                         Call(Ident("getResource", make_st(core::type::TextureDimension::k2d,
                                                           ty.i32(), core::Access::kReadWrite)),
                              4_u),
                         Call<vec2<i32>>(0_i, 0_i))),
             Assign(Phony(),
                    Call("textureLoad",
                         Call(Ident("getResource", make_st(core::type::TextureDimension::k2d,
                                                           ty.u32(), core::Access::kReadWrite)),
                              5_u),
                         Call<vec2<u32>>(0_u, 0_u))),
             CallStmt(Call("textureStore",
                           Call(Ident("getResource", make_st(core::type::TextureDimension::k2d,
                                                             ty.f32(), core::Access::kReadWrite)),
                                3_u),
                           Call<vec2<i32>>(0_i, 0_i), Call<vec4<f32>>(2_f))),
             Assign(Phony(),
                    Call("textureDimensions",
                         Call(Ident("getResource", make_st(core::type::TextureDimension::k2d,
                                                           ty.f32(), core::Access::kWrite)),
                              0_u))),
             Assign(Phony(),
                    Call("textureNumLayers",
                         Call(Ident("getResource", make_st(core::type::TextureDimension::k2dArray,
                                                           ty.u32(), core::Access::kWrite)),
                              6_u))),
         },
         Vector{Stage(ast::PipelineStage::kCompute), WorkgroupSize(1_i)});

    EXPECT_TRUE(r()->Resolve()) << r()->error();
}

TEST_F(ResolverResourceTableTest, FormatlessStorageTexture_BindfulVar_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto st = ty.storage_texture(Source{{12, 34}}, core::type::TextureDimension::k2d, ty.f32(),
                                 core::Access::kWrite);
    GlobalVar(Source{{12, 34}}, "t", st, Group(0_a), Binding(0_a));

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("cannot be used as the type of a var"));
}

TEST_F(ResolverResourceTableTest, FormatlessStorageTexture_WithoutExtension_Fail) {
    auto st = ty.storage_texture(Source{{12, 34}}, core::type::TextureDimension::k2d, ty.f32(),
                                 core::Access::kWrite);
    auto* call = Call(Ident("hasResource", st), 0_u);
    Func("foo", Empty, ty.void_(), Vector{Assign(Phony(), call)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("cannot use type 'f32' as texel format"));
}

TEST_F(ResolverResourceTableTest, FormatlessStorageTexture_ReadAccess_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto st = ty.storage_texture(Source{{12, 34}}, core::type::TextureDimension::k2d, ty.f32(),
                                 core::Access::kRead);
    auto* call = Call(Ident("hasResource", st), 0_u);
    Func("foo", Empty, ty.void_(), Vector{Assign(Phony(), call)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_EQ(r()->error(),
              "12:34 error: format-less storage texture access mode must be 'write' or "
              "'read_write'");
}

TEST_F(ResolverResourceTableTest, FormatlessStorageTexture_InvalidSubtype_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto st = ty.storage_texture(Source{{12, 34}}, core::type::TextureDimension::k2d, ty.bool_(),
                                 core::Access::kWrite);
    auto* call = Call(Ident("hasResource", st), 0_u);
    Func("foo", Empty, ty.void_(), Vector{Assign(Phony(), call)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_EQ(r()->error(),
              "12:34 error: format-less storage texture type must be f32, i32 or u32");
}

TEST_F(ResolverResourceTableTest, FormatlessStorageTexture_TextureLoad_WriteOnly_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto st = ty.storage_texture(core::type::TextureDimension::k2d, ty.f32(), core::Access::kWrite);
    Func("main", Empty, ty.void_(),
         Vector{
             Assign(Phony(), Call(Source{{12, 34}}, "textureLoad",
                                  Call(Ident("getResource", st), 0_u), Call<vec2<i32>>(0_i, 0_i))),
         },
         Vector{Stage(ast::PipelineStage::kCompute), WorkgroupSize(1_i)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("no matching call to 'textureLoad"));
}

TEST_F(ResolverResourceTableTest, FormatlessStorageTexture_FunctionParam_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto st = ty.storage_texture(core::type::TextureDimension::k2d, ty.f32(), core::Access::kWrite);
    Func("foo", Vector{Param(Source{{12, 34}}, "t", st)}, ty.void_(), Empty);

    EXPECT_FALSE(r()->Resolve());
    EXPECT_EQ(r()->error(),
              "12:34 error: type of function parameter cannot be texture_storage_2d<f32, write>");
}

TEST_F(ResolverResourceTableTest, StorageBuffer_HasGetLetLoadStoreLengthAtomics) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto make_ro = [&] { return ty.storage_buffer(core::Access::kRead); };
    auto make_rw = [&] { return ty.storage_buffer(core::Access::kReadWrite); };

    Func(
        "main", Empty, ty.void_(),
        Vector{
            Assign(Phony(), Call(Ident("hasResource", make_ro()), 0_u)),
            Assign(Phony(), Call(Ident("hasResource", make_rw()), 1_u)),
            Decl(Let("ro", make_ro(), Call(Ident("getResource", make_ro()), 0_u))),
            Decl(Let("rw", make_rw(), Call(Ident("getResource", make_rw()), 1_u))),
            Assign(Phony(), Call("bufferLength", "ro")),
            Assign(Phony(), Call("bufferLength", "rw")),
            Assign(Phony(), Call("bufferLoad", "ro", 0_u)),
            Assign(Phony(), Call("bufferLoad2", "ro", 4_u)),
            Assign(Phony(), Call("bufferLoad4", "ro", 8_u)),
            Assign(Phony(), Call("bufferLoad", "rw", 0_u)),
            Assign(Phony(), Call("bufferLoad2", "rw", 4_u)),
            Assign(Phony(), Call("bufferLoad4", "rw", 8_u)),
            CallStmt(Call("bufferStore", "rw", 0_u, 1_u)),
            CallStmt(Call("bufferStore2", "rw", 4_u, Call<vec2<u32>>(1_u, 2_u))),
            CallStmt(Call("bufferStore4", "rw", 8_u, Call<vec4<u32>>(1_u, 2_u, 3_u, 4_u))),
            Assign(Phony(), Call("bufferAtomicLoad", "rw", 0_u)),
            CallStmt(Call("bufferAtomicStore", "rw", 0_u, 5_u)),
            Assign(Phony(), Call("bufferAtomicAdd", "rw", 0_u, 1_u)),
            Assign(Phony(), Call("bufferAtomicSub", "rw", 0_u, 1_u)),
            Assign(Phony(), Call("bufferAtomicMax", "rw", 0_u, 2_u)),
            Assign(Phony(), Call("bufferAtomicMin", "rw", 0_u, 2_u)),
            Assign(Phony(), Call("bufferAtomicAnd", "rw", 0_u, 3_u)),
            Assign(Phony(), Call("bufferAtomicOr", "rw", 0_u, 4_u)),
            Assign(Phony(), Call("bufferAtomicXor", "rw", 0_u, 5_u)),
            Assign(Phony(), Call("bufferAtomicExchange", "rw", 0_u, 6_u)),
            Decl(Let("old_val", ty.u32(),
                     Call("bufferAtomicCompareExchange", "rw", 0_u, 6_u, 7_u))),
            Assign(Phony(), "old_val"),
        },
        Vector{Stage(ast::PipelineStage::kCompute), WorkgroupSize(1_i)});

    EXPECT_TRUE(r()->Resolve()) << r()->error();
}

TEST_F(ResolverResourceTableTest, StorageBuffer_WithoutExtension_Fail) {
    auto sb = ty.storage_buffer(Source{{12, 34}}, core::Access::kRead);
    auto* call = Call(Ident("hasResource", sb), 0_u);
    Func("foo", Empty, ty.void_(), Vector{Assign(Phony(), call)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("chromium_experimental_resource_table"));
}

TEST_F(ResolverResourceTableTest, StorageBuffer_WriteOnlyAccess_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto sb = ty.storage_buffer(Source{{12, 34}}, core::Access::kWrite);
    auto* call = Call(Ident("hasResource", sb), 0_u);
    Func("foo", Empty, ty.void_(), Vector{Assign(Phony(), call)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("access mode must be 'read' or 'read_write'"));
}

TEST_F(ResolverResourceTableTest, StorageBuffer_BindfulVar_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto sb = ty.storage_buffer(Source{{12, 34}}, core::Access::kRead);
    GlobalVar(Source{{12, 34}}, "b", sb, Group(0_a), Binding(0_a));

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("cannot be used as the type of a var"));
}

TEST_F(ResolverResourceTableTest, StorageBuffer_FunctionParam_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto sb = ty.storage_buffer(core::Access::kRead);
    Func("foo", Vector{Param(Source{{12, 34}}, "b", sb)}, ty.void_(), Empty);

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(),
                testing::HasSubstr("type of function parameter cannot be storage_buffer<read>"));
}

TEST_F(ResolverResourceTableTest, StorageBuffer_StoreOnReadOnly_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto sb_ro = ty.storage_buffer(core::Access::kRead);
    Func("main", Empty, ty.void_(),
         Vector{
             Decl(Let("ro", Call(Ident("getResource", sb_ro), 0_u))),
             CallStmt(Call(Source{{12, 34}}, "bufferStore", "ro", 0_u, 1_u)),
         },
         Vector{Stage(ast::PipelineStage::kCompute), WorkgroupSize(1_i)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("no matching call to 'bufferStore"));
}

TEST_F(ResolverResourceTableTest, StorageBuffer_AtomicOnReadOnly_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto sb_ro = ty.storage_buffer(core::Access::kRead);
    Func("main", Empty, ty.void_(),
         Vector{
             Decl(Let("ro", Call(Ident("getResource", sb_ro), 0_u))),
             Assign(Phony(), Call(Source{{12, 34}}, "bufferAtomicAdd", "ro", 0_u, 1_u)),
         },
         Vector{Stage(ast::PipelineStage::kCompute), WorkgroupSize(1_i)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("no matching call to 'bufferAtomicAdd"));
}

TEST_F(ResolverResourceTableTest, StorageBuffer_StoreInVertexStage_Fail) {
    Enable(wgsl::Extension::kChromiumExperimentalResourceTable);

    auto sb_rw = ty.storage_buffer(core::Access::kReadWrite);
    Func("vs", Empty, ty.vec4<f32>(),
         Vector{
             Decl(Let("rw", Call(Ident("getResource", sb_rw), 0_u))),
             CallStmt(Call(Source{{12, 34}}, "bufferStore", "rw", 0_u, 1_u)),
             Return(Call<vec4<f32>>()),
         },
         Vector{Stage(ast::PipelineStage::kVertex)},
         Vector{Builtin(core::BuiltinValue::kPosition)});

    EXPECT_FALSE(r()->Resolve());
    EXPECT_THAT(r()->error(), testing::HasSubstr("cannot be used by vertex pipeline stage"));
}
}  // namespace
}  // namespace tint::resolver
