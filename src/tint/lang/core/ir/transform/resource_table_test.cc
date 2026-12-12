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

#include "src/tint/lang/core/ir/transform/resource_table.h"

#include "gmock/gmock.h"
#include "src/tint/lang/core/enums.h"
#include "src/tint/lang/core/ir/transform/helper_test.h"
#include "src/tint/lang/core/type/resource_table.h"
#include "src/tint/lang/core/type/resource_type.h"
#include "src/tint/lang/core/type/sampled_texture.h"  // IWYU pragma: export
#include "src/tint/lang/core/type/storage_buffer.h"   // IWYU pragma: export
#include "src/tint/lang/core/type/storage_texture.h"  // IWYU pragma: export

using namespace tint::core::fluent_types;     // NOLINT
using namespace tint::core::number_suffixes;  // NOLINT

namespace tint::core::ir::transform {
namespace {

class Helper : public ResourceTableHelper {
  public:
    Helper() = default;
    ~Helper() override = default;

    // Returns a map of types to the var which is used to access the memory of that type
    Hashmap<const core::type::Type*, core::ir::Var*, 4> GenerateVars(
        core::ir::Builder& b,
        const BindingPoint& bp,
        const std::vector<ResourceType>& types) const override {
        Hashmap<const core::type::Type*, core::ir::Var*, 4> res;

        for (auto& type : types) {
            auto* t = core::type::ResourceTypeToType(b.ir.Types(), type);

            if (res.Contains(t)) {
                continue;
            }

            auto* ty = b.ir.Types().Get<core::type::ResourceTable>(t);

            auto* v = b.Var(b.ir.Types().ptr(handle, ty));
            v->SetBindingPoint(bp.group, bp.binding);
            res.Add(t, v);
        }

        return res;
    }

    Helper(const Helper&) = delete;
    Helper(Helper&&) = delete;
    Helper& operator=(const Helper&) = delete;
    Helper& operator=(Helper&&) = delete;
};

using IR_ResourceTableTest = TransformTest;

TEST_F(IR_ResourceTableTest, NoResources) {
    auto format = core::TexelFormat::kRgba8Unorm;
    auto* texture_ty =
        ty.storage_texture(core::type::TextureDimension::k2d, format, core::Access::kWrite);

    auto* var = b.Var("texture", ty.ptr(handle, texture_ty));
    var->SetBindingPoint(3, 2);
    mod.root_block->Append(var);

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] { b.Return(func); });

    auto* src = R"(
$B1: {  # root
  %texture:ptr<handle, texture_storage_2d<rgba8unorm, write>, read> = var undef @binding_point(3, 2)
}

%foo = func():void {
  $B2: {
    ret
  }
}
)";

    auto* expect = src;

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order = {},
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, MissingConfig) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2dArray, ty.u32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        b.Let("t", b.CallExplicit(ty.bool_(), core::BuiltinFn::kHasResource,
                                  Vector<TemplateParameter, 1>{texture_ty}, 1_u));
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:bool = hasResource<texture_2d_array<u32>> 1u
    %t:bool = let %2
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    auto result = RunWithFailure(ResourceTable, std::nullopt, &helper);
    EXPECT_NE(result, Success);
    EXPECT_EQ(result.Failure().reason, "hasResource and getResource require a resource table");
}

TEST_F(IR_ResourceTableTest, HasResource) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2dArray, ty.u32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        b.Let("t", b.CallExplicit(ty.bool_(), core::BuiltinFn::kHasResource,
                                  Vector<TemplateParameter, 1>{texture_ty}, 1_u));
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:bool = hasResource<texture_2d_array<u32>> 1u
    %t:bool = let %2
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_1d<f32>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_2d_array<u32>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %7:u32 = load %tint_storage_metadata_length
    %8:bool = lt 1u, %7
    %9:bool = if %8 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %10:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %11:u32 = load %10
        %12:bool = eq %11, 15u
        exit_if %12  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %t:bool = let %9
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture1d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_u32,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, HasResource_Filterable) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        b.Let("t", b.CallExplicit(ty.bool_(), core::BuiltinFn::kHasResource,
                                  Vector<TemplateParameter, 1>{texture_ty}, 2_u));
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:bool = hasResource<texture_2d<f32>> 2u
    %t:bool = let %2
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_1d<f32>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_2d<f32>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %7:u32 = load %tint_storage_metadata_length
    %8:bool = lt 2u, %7
    %9:bool = if %8 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %10:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 2u
        %11:u32 = load %10
        %12:vec3<u32> = construct %11
        %13:vec3<bool> = eq %12, vec3<u32>(6u, 7u, 34u)
        %14:bool = any %13
        exit_if %14  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %t:bool = let %9
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture1d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2d_f32_filterable,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, HasResource_Unfilterable) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        b.Let("t", b.CallExplicit(ty.bool_(), core::BuiltinFn::kHasResource,
                                  Vector<TemplateParameter, 1>{texture_ty}, 2_u));
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:bool = hasResource<texture_2d<f32>> 2u
    %t:bool = let %2
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_1d<f32>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_2d<f32>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %7:u32 = load %tint_storage_metadata_length
    %8:bool = lt 2u, %7
    %9:bool = if %8 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %10:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 2u
        %11:u32 = load %10
        %12:vec3<u32> = construct %11
        %13:vec3<bool> = eq %12, vec3<u32>(6u, 7u, 34u)
        %14:bool = any %13
        exit_if %14  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %t:bool = let %9
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture1d_f32_unfilterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2d_f32_unfilterable,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_Texture) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2dArray, ty.u32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tex = b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{texture_ty}, 1_u);
        b.Call(ty.vec2<u32>(), core::BuiltinFn::kTextureDimensions, tex);
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:texture_2d_array<u32> = getResource<texture_2d_array<u32>> 1u
    %3:vec2<u32> = textureDimensions %2
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_1d<f32>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_2d_array<u32>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %7:u32 = load %tint_storage_metadata_length
    %8:bool = lt 1u, %7
    %9:bool = if %8 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %10:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %11:u32 = load %10
        %12:bool = eq %11, 15u
        exit_if %12  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %item_idx:u32 = if %9 [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        exit_if 1u  # if_2
      }
      $B6: {  # false
        %14:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %15:u32 = load %14
        %16:u32 = add 2u, %15
        exit_if %16  # if_2
      }
    }
    %17:ptr<handle, texture_2d_array<u32>, read> = access %3, %item_idx
    %18:texture_2d_array<u32> = load %17
    %19:vec2<u32> = textureDimensions %18
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture1d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_u32,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_ResourceTexture_ResourceSampler) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());
    auto* sampler_ty = ty.sampler();

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tex = b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{texture_ty}, 1_u);
        auto* sam = b.CallExplicit(sampler_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sampler_ty}, 2_u);

        b.Call(ty.vec4<f32>(), core::BuiltinFn::kTextureSample, tex, sam,
               b.Splat(ty.vec2<f32>(), 0_f));
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:texture_2d<f32> = getResource<texture_2d<f32>> 1u
    %3:sampler = getResource<sampler> 2u
    %4:vec4<f32> = textureSample %2, %3, vec2<f32>(0.0f)
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_2d<f32>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_2d_array<u32>>, read> = var undef @binding_point(0, 1)
  %4:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %8:u32 = load %tint_storage_metadata_length
    %9:bool = lt 1u, %8
    %has_resource:bool = if %9 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %11:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %12:u32 = load %11
        %13:vec3<u32> = construct %12
        %14:vec3<bool> = eq %13, vec3<u32>(6u, 7u, 34u)
        %15:bool = any %14
        exit_if %15  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %texture_kind:u32 = if %has_resource [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        %17:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %18:u32 = load %17
        exit_if %18  # if_2
      }
      $B6: {  # false
        exit_if 6u  # if_2
      }
    }
    %item_idx:u32 = if %has_resource [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        exit_if 1u  # if_3
      }
      $B8: {  # false
        %20:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %21:u32 = load %20
        %22:u32 = add 1u, %21
        exit_if %22  # if_3
      }
    }
    %23:ptr<handle, texture_2d<f32>, read> = access %1, %item_idx
    %24:texture_2d<f32> = load %23
    %tint_storage_metadata_length_1:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u  # %tint_storage_metadata_length_1: 'tint_storage_metadata_length'
    %26:u32 = load %tint_storage_metadata_length_1
    %27:bool = lt 2u, %26
    %has_resource_1:bool = if %27 [t: $B9, f: $B10] {  # if_4
      $B9: {  # true
        %29:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 2u
        %30:u32 = load %29
        %31:vec2<u32> = construct %30
        %32:vec2<bool> = eq %31, vec2<u32>(40u, 41u)
        %33:bool = any %32
        exit_if %33  # if_4
      }
      $B10: {  # false
        exit_if false  # if_4
      }
    }  # %has_resource_1: 'has_resource'
    %sampler_kind:u32 = if %has_resource_1 [t: $B11, f: $B12] {  # if_5
      $B11: {  # true
        %35:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 2u
        %36:u32 = load %35
        exit_if %36  # if_5
      }
      $B12: {  # false
        exit_if 41u  # if_5
      }
    }
    %item_idx_1:u32 = if %has_resource_1 [t: $B13, f: $B14] {  # if_6
      $B13: {  # true
        exit_if 2u  # if_6
      }
      $B14: {  # false
        %38:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %39:u32 = load %38
        %40:u32 = add 5u, %39
        exit_if %40  # if_6
      }
    }  # %item_idx_1: 'item_idx'
    %41:ptr<handle, sampler, read> = access %4, %item_idx_1
    %42:sampler = load %41
    %43:bool = eq %texture_kind, 6u
    %44:bool = eq %sampler_kind, 40u
    %texture_sampler_combo_valid:bool = if %44 [t: $B15, f: $B16] {  # if_7
      $B15: {  # true
        exit_if %43  # if_7
      }
      $B16: {  # false
        exit_if true  # if_7
      }
    }
    %46:vec4<f32> = if %texture_sampler_combo_valid [t: $B17, f: $B18] {  # if_8
      $B17: {  # true
        %47:vec4<f32> = textureSample %24, %42, vec2<f32>(0.0f)
        exit_if %47  # if_8
      }
      $B18: {  # false
        exit_if vec4<f32>(0.0f)  # if_8
      }
    }
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture2d_f32_unfilterable,
                    ResourceType::kTexture2d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_u32,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_ResourceTexture_VarSampler) {
    auto* sam_var = b.Var("sampler", ty.ptr(handle, ty.sampler()));
    sam_var->SetBindingPoint(3, 2);
    mod.root_block->Append(sam_var);

    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tex = b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{texture_ty}, 1_u);

        core::ir::Load* sam = b.Load(sam_var);
        b.Call(ty.vec4<f32>(), core::BuiltinFn::kTextureSample, tex, sam,
               b.Splat(ty.vec2<f32>(), 0_f));
        b.Return(func);
    });

    auto* src = R"(
$B1: {  # root
  %sampler:ptr<handle, sampler, read> = var undef @binding_point(3, 2)
}

%foo = func():void {
  $B2: {
    %3:texture_2d<f32> = getResource<texture_2d<f32>> 1u
    %4:sampler = load %sampler
    %5:vec4<f32> = textureSample %3, %4, vec2<f32>(0.0f)
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %sampler:ptr<handle, sampler, read> = var undef @binding_point(3, 2)
  %2:ptr<handle, resource_table<texture_2d<f32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %4:ptr<handle, resource_table<texture_2d_array<u32>>, read> = var undef @binding_point(0, 1)
  %5:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %8:sampler = load %sampler
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %10:u32 = load %tint_storage_metadata_length
    %11:bool = lt 1u, %10
    %has_resource:bool = if %11 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %13:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %14:u32 = load %13
        %15:vec3<u32> = construct %14
        %16:vec3<bool> = eq %15, vec3<u32>(6u, 7u, 34u)
        %17:bool = any %16
        exit_if %17  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %texture_kind:u32 = if %has_resource [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        %19:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %20:u32 = load %19
        exit_if %20  # if_2
      }
      $B6: {  # false
        exit_if 6u  # if_2
      }
    }
    %item_idx:u32 = if %has_resource [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        exit_if 1u  # if_3
      }
      $B8: {  # false
        %22:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %23:u32 = load %22
        %24:u32 = add 1u, %23
        exit_if %24  # if_3
      }
    }
    %25:ptr<handle, texture_2d<f32>, read> = access %2, %item_idx
    %26:texture_2d<f32> = load %25
    %27:bool = eq %texture_kind, 6u
    %28:vec4<f32> = if %27 [t: $B9, f: $B10] {  # if_4
      $B9: {  # true
        %29:vec4<f32> = textureSample %26, %8, vec2<f32>(0.0f)
        exit_if %29  # if_4
      }
      $B10: {  # false
        exit_if vec4<f32>(0.0f)  # if_4
      }
    }
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture2d_f32_unfilterable,
                    ResourceType::kTexture2d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_u32,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                },
            .binding_to_resource_type =
                {
                    {BindingPoint{3, 2}, ResourceType::kSampler_filtering},
                },
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_ResourceTexture_VarSamplerNonFiltering) {
    auto* sam_var = b.Var("sampler", ty.ptr(handle, ty.sampler()));
    sam_var->SetBindingPoint(3, 2);
    mod.root_block->Append(sam_var);

    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tex = b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{texture_ty}, 1_u);

        core::ir::Load* sam = b.Load(sam_var);
        b.Call(ty.vec4<f32>(), core::BuiltinFn::kTextureSample, tex, sam,
               b.Splat(ty.vec2<f32>(), 0_f));
        b.Return(func);
    });

    auto* src = R"(
$B1: {  # root
  %sampler:ptr<handle, sampler, read> = var undef @binding_point(3, 2)
}

%foo = func():void {
  $B2: {
    %3:texture_2d<f32> = getResource<texture_2d<f32>> 1u
    %4:sampler = load %sampler
    %5:vec4<f32> = textureSample %3, %4, vec2<f32>(0.0f)
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %sampler:ptr<handle, sampler, read> = var undef @binding_point(3, 2)
  %2:ptr<handle, resource_table<texture_2d<f32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %4:ptr<handle, resource_table<texture_2d_array<u32>>, read> = var undef @binding_point(0, 1)
  %5:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %8:sampler = load %sampler
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %10:u32 = load %tint_storage_metadata_length
    %11:bool = lt 1u, %10
    %has_resource:bool = if %11 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %13:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %14:u32 = load %13
        %15:vec3<u32> = construct %14
        %16:vec3<bool> = eq %15, vec3<u32>(6u, 7u, 34u)
        %17:bool = any %16
        exit_if %17  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %texture_kind:u32 = if %has_resource [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        %19:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %20:u32 = load %19
        exit_if %20  # if_2
      }
      $B6: {  # false
        exit_if 6u  # if_2
      }
    }
    %item_idx:u32 = if %has_resource [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        exit_if 1u  # if_3
      }
      $B8: {  # false
        %22:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %23:u32 = load %22
        %24:u32 = add 1u, %23
        exit_if %24  # if_3
      }
    }
    %25:ptr<handle, texture_2d<f32>, read> = access %2, %item_idx
    %26:texture_2d<f32> = load %25
    %27:vec4<f32> = textureSample %26, %8, vec2<f32>(0.0f)
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture2d_f32_unfilterable,
                    ResourceType::kTexture2d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_u32,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                },
            .binding_to_resource_type =
                {
                    {BindingPoint{3, 2}, ResourceType::kSampler_non_filtering},
                },
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_VarTexture_ResourceSampler) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());
    auto* tex_var = b.Var("texture", ty.ptr(handle, texture_ty));
    tex_var->SetBindingPoint(3, 2);
    mod.root_block->Append(tex_var);

    auto* sampler_ty = ty.sampler();

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* sam = b.CallExplicit(sampler_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sampler_ty}, 1_u);

        core::ir::Load* tex = b.Load(tex_var);
        b.Call(ty.vec4<f32>(), core::BuiltinFn::kTextureSample, tex, sam,
               b.Splat(ty.vec2<f32>(), 0_f));
        b.Return(func);
    });

    auto* src = R"(
$B1: {  # root
  %texture:ptr<handle, texture_2d<f32>, read> = var undef @binding_point(3, 2)
}

%foo = func():void {
  $B2: {
    %3:sampler = getResource<sampler> 1u
    %4:texture_2d<f32> = load %texture
    %5:vec4<f32> = textureSample %4, %3, vec2<f32>(0.0f)
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %texture:ptr<handle, texture_2d<f32>, read> = var undef @binding_point(3, 2)
  %2:ptr<handle, resource_table<texture_2d<f32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %4:ptr<handle, resource_table<texture_2d_array<u32>>, read> = var undef @binding_point(0, 1)
  %5:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %8:texture_2d<f32> = load %texture
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %10:u32 = load %tint_storage_metadata_length
    %11:bool = lt 1u, %10
    %has_resource:bool = if %11 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %13:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %14:u32 = load %13
        %15:vec2<u32> = construct %14
        %16:vec2<bool> = eq %15, vec2<u32>(40u, 41u)
        %17:bool = any %16
        exit_if %17  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %sampler_kind:u32 = if %has_resource [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        %19:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %20:u32 = load %19
        exit_if %20  # if_2
      }
      $B6: {  # false
        exit_if 41u  # if_2
      }
    }
    %item_idx:u32 = if %has_resource [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        exit_if 1u  # if_3
      }
      $B8: {  # false
        %22:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %23:u32 = load %22
        %24:u32 = add 5u, %23
        exit_if %24  # if_3
      }
    }
    %25:ptr<handle, sampler, read> = access %5, %item_idx
    %26:sampler = load %25
    %27:vec4<f32> = textureSample %8, %26, vec2<f32>(0.0f)
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture2d_f32_unfilterable,
                    ResourceType::kTexture2d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_u32,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                },
            .binding_to_resource_type =
                {
                    {BindingPoint{3, 2}, ResourceType::kTexture2d_f32_filterable},
                },
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_VarTexture_ResourceSampler_unfilterable_texture) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());
    auto* tex_var = b.Var("texture", ty.ptr(handle, texture_ty));
    tex_var->SetBindingPoint(3, 2);
    mod.root_block->Append(tex_var);

    auto* sampler_ty = ty.sampler();

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* sam = b.CallExplicit(sampler_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sampler_ty}, 1_u);

        core::ir::Load* tex = b.Load(tex_var);
        b.Call(ty.vec4<f32>(), core::BuiltinFn::kTextureSample, tex, sam,
               b.Splat(ty.vec2<f32>(), 0_f));
        b.Return(func);
    });

    auto* src = R"(
$B1: {  # root
  %texture:ptr<handle, texture_2d<f32>, read> = var undef @binding_point(3, 2)
}

%foo = func():void {
  $B2: {
    %3:sampler = getResource<sampler> 1u
    %4:texture_2d<f32> = load %texture
    %5:vec4<f32> = textureSample %4, %3, vec2<f32>(0.0f)
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %texture:ptr<handle, texture_2d<f32>, read> = var undef @binding_point(3, 2)
  %2:ptr<handle, resource_table<texture_2d<f32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %4:ptr<handle, resource_table<texture_2d_array<u32>>, read> = var undef @binding_point(0, 1)
  %5:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %8:texture_2d<f32> = load %texture
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %10:u32 = load %tint_storage_metadata_length
    %11:bool = lt 1u, %10
    %has_resource:bool = if %11 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %13:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %14:u32 = load %13
        %15:vec2<u32> = construct %14
        %16:vec2<bool> = eq %15, vec2<u32>(40u, 41u)
        %17:bool = any %16
        exit_if %17  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %sampler_kind:u32 = if %has_resource [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        %19:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %20:u32 = load %19
        exit_if %20  # if_2
      }
      $B6: {  # false
        exit_if 41u  # if_2
      }
    }
    %item_idx:u32 = if %has_resource [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        exit_if 1u  # if_3
      }
      $B8: {  # false
        %22:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %23:u32 = load %22
        %24:u32 = add 5u, %23
        exit_if %24  # if_3
      }
    }
    %25:ptr<handle, sampler, read> = access %5, %item_idx
    %26:sampler = load %25
    %27:bool = eq %sampler_kind, 40u
    %texture_sampler_combo_valid:bool = if %27 [t: $B9, f: $B10] {  # if_4
      $B9: {  # true
        exit_if false  # if_4
      }
      $B10: {  # false
        exit_if true  # if_4
      }
    }
    %29:vec4<f32> = if %texture_sampler_combo_valid [t: $B11, f: $B12] {  # if_5
      $B11: {  # true
        %30:vec4<f32> = textureSample %8, %26, vec2<f32>(0.0f)
        exit_if %30  # if_5
      }
      $B12: {  # false
        exit_if vec4<f32>(0.0f)  # if_5
      }
    }
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture2d_f32_unfilterable,
                    ResourceType::kTexture2d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_u32,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                },
            .binding_to_resource_type =
                {
                    {BindingPoint{3, 2}, ResourceType::kTexture2d_f32_unfilterable},
                },
        },
        &helper);
    EXPECT_EQ(expect, str());
}

// TODO(479179409): This case could be smarter. When reading from the resource_table we could track
// the scope we're in and decide we can reuse a previous load.
TEST_F(IR_ResourceTableTest, GetResource_MultiUse) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2dArray, ty.f32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tex = b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{texture_ty}, 1_u);
        b.Call(ty.vec2<u32>(), core::BuiltinFn::kTextureDimensions, tex);
        b.Call(ty.vec2<u32>(), core::BuiltinFn::kTextureDimensions, tex);
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:texture_2d_array<f32> = getResource<texture_2d_array<f32>> 1u
    %3:vec2<u32> = textureDimensions %2
    %4:vec2<u32> = textureDimensions %2
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_1d<f32>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_2d_array<f32>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %7:u32 = load %tint_storage_metadata_length
    %8:bool = lt 1u, %7
    %9:bool = if %8 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %10:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %11:u32 = load %10
        %12:vec3<u32> = construct %11
        %13:vec3<bool> = eq %12, vec3<u32>(11u, 12u, 35u)
        %14:bool = any %13
        exit_if %14  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %item_idx:u32 = if %9 [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        exit_if 1u  # if_2
      }
      $B6: {  # false
        %16:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %17:u32 = load %16
        %18:u32 = add 3u, %17
        exit_if %18  # if_2
      }
    }
    %19:ptr<handle, texture_2d_array<f32>, read> = access %3, %item_idx
    %20:texture_2d_array<f32> = load %19
    %tint_storage_metadata_length_1:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u  # %tint_storage_metadata_length_1: 'tint_storage_metadata_length'
    %22:u32 = load %tint_storage_metadata_length_1
    %23:bool = lt 1u, %22
    %24:bool = if %23 [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        %25:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %26:u32 = load %25
        %27:vec3<u32> = construct %26
        %28:vec3<bool> = eq %27, vec3<u32>(11u, 12u, 35u)
        %29:bool = any %28
        exit_if %29  # if_3
      }
      $B8: {  # false
        exit_if false  # if_3
      }
    }
    %item_idx_1:u32 = if %24 [t: $B9, f: $B10] {  # if_4
      $B9: {  # true
        exit_if 1u  # if_4
      }
      $B10: {  # false
        %31:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %32:u32 = load %31
        %33:u32 = add 3u, %32
        exit_if %33  # if_4
      }
    }  # %item_idx_1: 'item_idx'
    %34:ptr<handle, texture_2d_array<f32>, read> = access %3, %item_idx_1
    %35:texture_2d_array<f32> = load %34
    %36:vec2<u32> = textureDimensions %20
    %37:vec2<u32> = textureDimensions %35
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture1d_f32_unfilterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_f32_unfilterable,
                    ResourceType::kTexture2dArray_f32_filterable,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_MultiUse_DifferentScope) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2dArray, ty.u32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tex = b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{texture_ty}, 1_u);
        auto* if_ = b.If(true);
        b.Append(if_->True(), [&] {
            b.Call(ty.vec2<u32>(), core::BuiltinFn::kTextureDimensions, tex);
            b.ExitIf(if_);
        });
        b.Append(if_->False(), [&] {
            b.Call(ty.vec2<u32>(), core::BuiltinFn::kTextureDimensions, tex);
            b.ExitIf(if_);
        });

        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:texture_2d_array<u32> = getResource<texture_2d_array<u32>> 1u
    if true [t: $B2, f: $B3] {  # if_1
      $B2: {  # true
        %3:vec2<u32> = textureDimensions %2
        exit_if  # if_1
      }
      $B3: {  # false
        %4:vec2<u32> = textureDimensions %2
        exit_if  # if_1
      }
    }
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_1d<f32>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_2d_array<u32>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %7:u32 = load %tint_storage_metadata_length
    %8:bool = lt 1u, %7
    %9:bool = if %8 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %10:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %11:u32 = load %10
        %12:bool = eq %11, 15u
        exit_if %12  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %item_idx:u32 = if %9 [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        exit_if 1u  # if_2
      }
      $B6: {  # false
        %14:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %15:u32 = load %14
        %16:u32 = add 2u, %15
        exit_if %16  # if_2
      }
    }
    %17:ptr<handle, texture_2d_array<u32>, read> = access %3, %item_idx
    %18:texture_2d_array<u32> = load %17
    %tint_storage_metadata_length_1:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u  # %tint_storage_metadata_length_1: 'tint_storage_metadata_length'
    %20:u32 = load %tint_storage_metadata_length_1
    %21:bool = lt 1u, %20
    %22:bool = if %21 [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        %23:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %24:u32 = load %23
        %25:bool = eq %24, 15u
        exit_if %25  # if_3
      }
      $B8: {  # false
        exit_if false  # if_3
      }
    }
    %item_idx_1:u32 = if %22 [t: $B9, f: $B10] {  # if_4
      $B9: {  # true
        exit_if 1u  # if_4
      }
      $B10: {  # false
        %27:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %28:u32 = load %27
        %29:u32 = add 2u, %28
        exit_if %29  # if_4
      }
    }  # %item_idx_1: 'item_idx'
    %30:ptr<handle, texture_2d_array<u32>, read> = access %3, %item_idx_1
    %31:texture_2d_array<u32> = load %30
    if true [t: $B11, f: $B12] {  # if_5
      $B11: {  # true
        %32:vec2<u32> = textureDimensions %18
        exit_if  # if_5
      }
      $B12: {  # false
        %33:vec2<u32> = textureDimensions %31
        exit_if  # if_5
      }
    }
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture1d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2dArray_u32,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_Unused) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                       Vector<TemplateParameter, 1>{texture_ty}, 2_u);
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:texture_2d<f32> = getResource<texture_2d<f32>> 2u
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_1d<f32>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_3d<i32>>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<texture_2d<f32>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture1d_f32_filterable,
                    ResourceType::kTexture3d_i32,
                    ResourceType::kTexture2d_f32_unfilterable,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, HasResource_GetSamplerIndexFromMetadata) {
    auto* sampler_ty = ty.sampler();

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        b.Let("t", b.CallExplicit(ty.bool_(), core::BuiltinFn::kHasResource,
                                  Vector<TemplateParameter, 1>{sampler_ty}, 1_u));
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:bool = hasResource<sampler> 1u
    %t:bool = let %2
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %5:u32 = load %tint_storage_metadata_length
    %6:bool = lt 1u, %5
    %7:bool = if %6 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %8:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %9:u32 = load %8
        %10:u32 = and %9, 65535u
        %11:vec2<u32> = construct %10
        %12:vec2<bool> = eq %11, vec2<u32>(40u, 41u)
        %13:bool = any %12
        exit_if %13  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %t:bool = let %7
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kSampler_non_filtering,
                },
            .get_sampler_index_from_metadata = true,
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_GetSamplerIndexFromMetadata) {
    auto* texture_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());
    auto* tex_var = b.Var("texture", ty.ptr(handle, texture_ty));
    tex_var->SetBindingPoint(3, 2);

    mod.root_block->Append(tex_var);

    auto* sampler_ty = ty.sampler();

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        core::ir::Load* tex = b.Load(tex_var);
        auto* sam = b.CallExplicit(sampler_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sampler_ty}, 1_u);

        b.Call(ty.vec4<f32>(), core::BuiltinFn::kTextureSample, tex, sam,
               b.Splat(ty.vec2<f32>(), 0_f));

        b.Return(func);
    });

    auto* src = R"(
$B1: {  # root
  %texture:ptr<handle, texture_2d<f32>, read> = var undef @binding_point(3, 2)
}

%foo = func():void {
  $B2: {
    %3:texture_2d<f32> = load %texture
    %4:sampler = getResource<sampler> 1u
    %5:vec4<f32> = textureSample %3, %4, vec2<f32>(0.0f)
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %texture:ptr<handle, texture_2d<f32>, read> = var undef @binding_point(3, 2)
  %2:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %5:texture_2d<f32> = load %texture
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %7:u32 = load %tint_storage_metadata_length
    %8:bool = lt 1u, %7
    %has_resource:bool = if %8 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %10:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %11:u32 = load %10
        %12:u32 = and %11, 65535u
        %13:vec2<u32> = construct %12
        %14:vec2<bool> = eq %13, vec2<u32>(40u, 41u)
        %15:bool = any %14
        exit_if %15  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %sampler_kind:u32 = if %has_resource [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        %17:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %18:u32 = load %17
        exit_if %18  # if_2
      }
      $B6: {  # false
        exit_if 41u  # if_2
      }
    }
    %item_idx:u32 = if %has_resource [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        exit_if 1u  # if_3
      }
      $B8: {  # false
        %20:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %21:u32 = load %20
        %22:u32 = add 0u, %21
        exit_if %22  # if_3
      }
    }
    %23:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, %item_idx
    %24:u32 = load %23
    %25:u32 = shr %24, 16u
    %26:ptr<handle, sampler, read> = access %2, %25
    %27:sampler = load %26
    %28:vec4<f32> = textureSample %5, %27, vec2<f32>(0.0f)
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kSampler_non_filtering,
                },
            .get_sampler_index_from_metadata = true,
            .binding_to_resource_type =
                {
                    {BindingPoint{3, 2}, ResourceType::kTexture2d_f32_filterable},
                },
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_ResourceTexture_VarComparisonSampler) {
    auto* sam_var = b.Var("comparison_sampler", ty.ptr(handle, ty.comparison_sampler()));
    sam_var->SetBindingPoint(3, 2);
    mod.root_block->Append(sam_var);

    auto* texture_ty = ty.depth_texture(core::type::TextureDimension::k2d);

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tex = b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{texture_ty}, 1_u);

        core::ir::Load* sam = b.Load(sam_var);
        b.Call(ty.f32(), core::BuiltinFn::kTextureSampleCompare, tex, sam,
               b.Splat(ty.vec2<f32>(), 0_f), 0_f);
        b.Return(func);
    });

    auto* src = R"(
$B1: {  # root
  %comparison_sampler:ptr<handle, sampler_comparison, read> = var undef @binding_point(3, 2)
}

%foo = func():void {
  $B2: {
    %3:texture_depth_2d = getResource<texture_depth_2d> 1u
    %4:sampler_comparison = load %comparison_sampler
    %5:f32 = textureSampleCompare %3, %4, vec2<f32>(0.0f), 0.0f
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %comparison_sampler:ptr<handle, sampler_comparison, read> = var undef @binding_point(3, 2)
  %2:ptr<handle, resource_table<texture_depth_2d>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %4:ptr<handle, resource_table<sampler_comparison>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %7:sampler_comparison = load %comparison_sampler
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %9:u32 = load %tint_storage_metadata_length
    %10:bool = lt 1u, %9
    %has_resource:bool = if %10 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %12:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %13:u32 = load %12
        %14:bool = eq %13, 34u
        exit_if %14  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %item_idx:u32 = if %has_resource [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        exit_if 1u  # if_2
      }
      $B6: {  # false
        %16:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %17:u32 = load %16
        %18:u32 = add 0u, %17
        exit_if %18  # if_2
      }
    }
    %19:ptr<handle, texture_depth_2d, read> = access %2, %item_idx
    %20:texture_depth_2d = load %19
    %21:f32 = textureSampleCompare %20, %7, vec2<f32>(0.0f), 0.0f
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTextureDepth2d,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                    ResourceType::kSampler_comparison,
                },
            .binding_to_resource_type =
                {
                    {BindingPoint{3, 2}, ResourceType::kSampler_comparison},
                },
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_ResourceTexture_ResourcerComparisonSampler) {
    auto* texture_ty = ty.depth_texture(core::type::TextureDimension::k2d);
    auto* sampler_ty = ty.comparison_sampler();

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tex = b.CallExplicit(texture_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{texture_ty}, 1_u);
        auto* sam = b.CallExplicit(sampler_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sampler_ty}, 2_u);

        b.Call(ty.f32(), core::BuiltinFn::kTextureSampleCompare, tex, sam,
               b.Splat(ty.vec2<f32>(), 0_f), 0_f);
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:texture_depth_2d = getResource<texture_depth_2d> 1u
    %3:sampler_comparison = getResource<sampler_comparison> 2u
    %4:f32 = textureSampleCompare %2, %3, vec2<f32>(0.0f), 0.0f
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_depth_2d>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<sampler>, read> = var undef @binding_point(0, 1)
  %3:ptr<handle, resource_table<sampler_comparison>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %7:u32 = load %tint_storage_metadata_length
    %8:bool = lt 1u, %7
    %has_resource:bool = if %8 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %10:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %11:u32 = load %10
        %12:bool = eq %11, 34u
        exit_if %12  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %item_idx:u32 = if %has_resource [t: $B5, f: $B6] {  # if_2
      $B5: {  # true
        exit_if 1u  # if_2
      }
      $B6: {  # false
        %14:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %15:u32 = load %14
        %16:u32 = add 0u, %15
        exit_if %16  # if_2
      }
    }
    %17:ptr<handle, texture_depth_2d, read> = access %1, %item_idx
    %18:texture_depth_2d = load %17
    %tint_storage_metadata_length_1:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u  # %tint_storage_metadata_length_1: 'tint_storage_metadata_length'
    %20:u32 = load %tint_storage_metadata_length_1
    %21:bool = lt 2u, %20
    %has_resource_1:bool = if %21 [t: $B7, f: $B8] {  # if_3
      $B7: {  # true
        %23:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 2u
        %24:u32 = load %23
        %25:bool = eq %24, 42u
        exit_if %25  # if_3
      }
      $B8: {  # false
        exit_if false  # if_3
      }
    }  # %has_resource_1: 'has_resource'
    %item_idx_1:u32 = if %has_resource_1 [t: $B9, f: $B10] {  # if_4
      $B9: {  # true
        exit_if 2u  # if_4
      }
      $B10: {  # false
        %27:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
        %28:u32 = load %27
        %29:u32 = add 3u, %28
        exit_if %29  # if_4
      }
    }  # %item_idx_1: 'item_idx'
    %30:ptr<handle, sampler_comparison, read> = access %3, %item_idx_1
    %31:sampler_comparison = load %30
    %32:f32 = textureSampleCompare %18, %31, vec2<f32>(0.0f), 0.0f
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTextureDepth2d,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                    ResourceType::kSampler_comparison,
                },
            .binding_to_resource_type =
                {
                    {BindingPoint{3, 2}, ResourceType::kSampler_comparison},
                },
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, HasResource_StorageTexture_Write) {
    auto* texture_ty =
        ty.storage_texture(core::type::TextureDimension::k2d, core::Access::kWrite, ty.f32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        b.Let("t", b.CallExplicit(ty.bool_(), core::BuiltinFn::kHasResource,
                                  Vector<TemplateParameter, 1>{texture_ty}, 2_u));
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:bool = hasResource<texture_storage_2d<f32, write>> 2u
    %t:bool = let %2
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_storage_2d<f32, write>>, read> = var undef @binding_point(0, 1)
  %2:ptr<handle, resource_table<texture_storage_2d<f32, read_write>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %6:u32 = load %tint_storage_metadata_length
    %7:bool = lt 2u, %6
    %8:bool = if %7 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %9:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 2u
        %10:u32 = load %9
        %11:vec2<u32> = construct %10
        %12:vec2<bool> = eq %11, vec2<u32>(46u, 58u)
        %13:bool = any %12
        exit_if %13  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %t:bool = let %8
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTextureStorage2d_f32_write,
                    ResourceType::kTextureStorage2d_f32_read_write,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, HasResource_StorageTexture_ReadWrite) {
    auto* texture_ty =
        ty.storage_texture(core::type::TextureDimension::k2d, core::Access::kReadWrite, ty.u32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        b.Let("t", b.CallExplicit(ty.bool_(), core::BuiltinFn::kHasResource,
                                  Vector<TemplateParameter, 1>{texture_ty}, 1_u));
        b.Return(func);
    });

    auto* src = R"(
%foo = func():void {
  $B1: {
    %2:bool = hasResource<texture_storage_2d<u32, read_write>> 1u
    %t:bool = let %2
    ret
  }
}
)";

    auto* expect = R"(
tint_resource_table_metadata_struct = struct @align(4) {
  array_length:u32 @offset(0)
  bindings:array<u32> @offset(4)
}

$B1: {  # root
  %1:ptr<handle, resource_table<texture_storage_2d<u32, read_write>>, read> = var undef @binding_point(0, 1)
  %tint_resource_table_metadata:ptr<storage, tint_resource_table_metadata_struct, read> = var undef @binding_point(1, 2)
}

%foo = func():void {
  $B2: {
    %tint_storage_metadata_length:ptr<storage, u32, read> = access %tint_resource_table_metadata, 0u
    %5:u32 = load %tint_storage_metadata_length
    %6:bool = lt 1u, %5
    %7:bool = if %6 [t: $B3, f: $B4] {  # if_1
      $B3: {  # true
        %8:ptr<storage, u32, read> = access %tint_resource_table_metadata, 1u, 1u
        %9:u32 = load %8
        %10:bool = eq %9, 60u
        exit_if %10  # if_1
      }
      $B4: {  # false
        exit_if false  # if_1
      }
    }
    %t:bool = let %7
    ret
  }
}
)";

    EXPECT_EQ(src, str());

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTextureStorage2d_u32_read_write,
                },
            .binding_to_resource_type = {},
        },
        &helper);
    EXPECT_EQ(expect, str());
}

TEST_F(IR_ResourceTableTest, GetResource_StorageTexture_StoreAndLoad) {
    auto* tex_w_ty =
        ty.storage_texture(core::type::TextureDimension::k2d, core::Access::kWrite, ty.f32());
    auto* tex_rw_ty =
        ty.storage_texture(core::type::TextureDimension::k2d, core::Access::kReadWrite, ty.i32());

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* tw = b.CallExplicit(tex_w_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{tex_w_ty}, 0_u);
        b.Call(ty.void_(), core::BuiltinFn::kTextureStore, tw, b.Zero<vec2<i32>>(),
               b.Splat<vec4<f32>>(1_f));
        auto* trw = b.CallExplicit(tex_rw_ty, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{tex_rw_ty}, 1_u);
        auto* loaded =
            b.Call(ty.vec4i(), core::BuiltinFn::kTextureLoad, trw, b.Zero<vec2<i32>>());
        b.Call(ty.void_(), core::BuiltinFn::kTextureStore, trw, b.Zero<vec2<i32>>(), loaded);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTextureStorage2d_f32_write,
                    ResourceType::kTextureStorage2d_f32_read_write,
                    ResourceType::kTextureStorage2d_i32_read_write,
                },
            .binding_to_resource_type = {},
        },
        &helper);

    EXPECT_THAT(str(), testing::HasSubstr("vec2<u32>(46u, 58u)"));
    EXPECT_THAT(str(), testing::HasSubstr(", 59u"));
    EXPECT_THAT(str(), testing::HasSubstr("textureStore"));
    EXPECT_THAT(str(), testing::HasSubstr("textureLoad"));
}

TEST_F(IR_ResourceTableTest, GetResource_StorageBuffer_Read_HoistedAndConvertsFrom) {
    auto* sb_ro = ty.storage_buffer(core::Access::kRead);

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* buf = b.CallExplicit(sb_ro, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sb_ro}, 3_u);
        auto* len = b.Call(ty.u32(), core::BuiltinFn::kBufferLength, buf);
        auto* a = b.Call(ty.u32(), core::BuiltinFn::kBufferLoad, buf, 0_u);
        auto* b4 = b.Call(ty.vec4u(), core::BuiltinFn::kBufferLoad4, buf, 16_u);
        b.Let("out_len", len);
        b.Let("out_a", a);
        b.Let("out_b4", b4);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kStorageBuffer_read,
                    ResourceType::kStorageBuffer_read_write,
                },
            .binding_to_resource_type = {},
        },
        &helper);

    std::string result = str();
    // ConvertsFrom: storage_buffer<read> accepts both 67u (read) and 68u (read_write).
    EXPECT_THAT(result, testing::HasSubstr("vec2<u32>(67u, 68u)"));
    // Hoisted ONCE per getResource handle: only one item_idx and one buffer_byte_len!
    size_t first_item_idx = result.find("%item_idx:u32");
    ASSERT_NE(first_item_idx, std::string::npos) << result;
    EXPECT_EQ(result.find("%item_idx:u32", first_item_idx + 1), std::string::npos) << result;
    size_t first_byte_len = result.find("%buffer_byte_len:u32");
    ASSERT_NE(first_byte_len, std::string::npos) << result;
    EXPECT_EQ(result.find("%buffer_byte_len:u32", first_byte_len + 1), std::string::npos) << result;
    // Overflow-safe bounds checks for width 4 and width 16.
    EXPECT_THAT(result, testing::HasSubstr("gte %buffer_byte_len, 4u"));
    EXPECT_THAT(result, testing::HasSubstr("sub %buffer_byte_len, 4u"));
    EXPECT_THAT(result, testing::HasSubstr("gte %buffer_byte_len, 16u"));
    EXPECT_THAT(result, testing::HasSubstr("sub %buffer_byte_len, 16u"));
    EXPECT_THAT(result, testing::HasSubstr("bufferLoad "));
    EXPECT_THAT(result, testing::HasSubstr("bufferLoad4 "));
}

TEST_F(IR_ResourceTableTest, GetResource_StorageBuffer_ReadWrite_StoreAndAtomics) {
    auto* sb_rw = ty.storage_buffer(core::Access::kReadWrite);

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* buf = b.CallExplicit(sb_rw, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sb_rw}, 2_u);
        b.Call(ty.void_(), core::BuiltinFn::kBufferStore2, buf, 4_u, b.Splat<vec2<u32>>(7_u));
        auto* old_add = b.Call(ty.u32(), core::BuiltinFn::kBufferAtomicAdd, buf, 0_u, 1_u);
        auto* old_cas =
            b.Call(ty.u32(), core::BuiltinFn::kBufferAtomicCompareExchange, buf, 0_u, old_add, 9_u);
        b.Let("old_cas", old_cas);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kStorageBuffer_read,
                    ResourceType::kStorageBuffer_read_write,
                },
            .binding_to_resource_type = {},
        },
        &helper);

    std::string result = str();
    // Exact match: storage_buffer<read_write> matches ONLY 68u.
    EXPECT_THAT(result, testing::HasSubstr(", 68u"));
    EXPECT_THAT(result, testing::Not(testing::HasSubstr("vec2<u32>(67u, 68u)")));
    EXPECT_THAT(result, testing::HasSubstr("bufferStore2 "));
    EXPECT_THAT(result, testing::HasSubstr("bufferAtomicAdd "));
    EXPECT_THAT(result, testing::HasSubstr("bufferAtomicCompareExchange "));
}

TEST_F(IR_ResourceTableTest, BranchlessFastPath_StorageBufferLoadsAreBranchlessAndHoisted) {
    auto* sb_ro = ty.storage_buffer(core::Access::kRead);

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* buf = b.CallExplicit(sb_ro, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sb_ro}, 1_u);
        auto* v1 = b.Call(ty.u32(), core::BuiltinFn::kBufferLoad, buf, 0_u);
        auto* v2 = b.Call(ty.vec2u(), core::BuiltinFn::kBufferLoad2, buf, 4_u);
        auto* v4 = b.Call(ty.vec4u(), core::BuiltinFn::kBufferLoad4, buf, 16_u);
        b.Let("v1", v1);
        b.Let("v2", v2);
        b.Let("v4", v4);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kStorageBuffer_read,
                    ResourceType::kStorageBuffer_read_write,
                },
            .binding_to_resource_type = {},
            .branchless_fast_path = true,
        },
        &helper);

    std::string result = str();
    EXPECT_THAT(result, testing::Not(testing::HasSubstr("if ")));
    EXPECT_THAT(result, testing::HasSubstr("select "));
    EXPECT_THAT(result, testing::HasSubstr("bufferLoad "));
    EXPECT_THAT(result, testing::HasSubstr("bufferLoad2 "));
    EXPECT_THAT(result, testing::HasSubstr("bufferLoad4 "));
}

TEST_F(IR_ResourceTableTest, BranchlessFastPath_SampledSameBlockCSE) {
    auto* tex_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());
    auto* samp_ty = ty.sampler();

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* t1 = b.CallExplicit(tex_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{tex_ty}, 1_u);
        auto* s1 = b.CallExplicit(samp_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{samp_ty}, 2_u);
        auto* a = b.Call(ty.vec4f(), core::BuiltinFn::kTextureSampleLevel, t1, s1,
                         b.Splat<vec2<f32>>(0.25_f), 0.0_f);
        auto* t2 = b.CallExplicit(tex_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{tex_ty}, 1_u);
        auto* s2 = b.CallExplicit(samp_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{samp_ty}, 2_u);
        auto* c = b.Call(ty.vec4f(), core::BuiltinFn::kTextureSampleLevel, t2, s2,
                         b.Splat<vec2<f32>>(0.75_f), 0.0_f);
        b.Let("a", a);
        b.Let("c", c);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture2d_f32_unfilterable,
                    ResourceType::kTexture2d_f32_filterable,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                },
            .binding_to_resource_type = {},
            .branchless_fast_path = true,
        },
        &helper);

    std::string result = str();
    // Same-block CSE: only ONE metadata load for texture slot 1 and ONE for sampler slot 2
    // (instead of 4 without CSE).
    size_t count = 0;
    size_t pos = 0;
    const std::string needle = "= access %tint_resource_table_metadata, 1u,";
    while ((pos = result.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    EXPECT_EQ(count, 2u);
    EXPECT_THAT(result, testing::HasSubstr("texture_sampler_combo_valid:bool = or "));
}

TEST_F(IR_ResourceTableTest, BranchlessFastPath_StorageBufferCSEAndHoistedApiLen) {
    auto* sb_ro = ty.storage_buffer(core::Access::kRead);

    auto* func = b.Function("foo", ty.void_());
    b.Append(func->Block(), [&] {
        auto* b1 = b.CallExplicit(sb_ro, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{sb_ro}, 1_u);
        auto* v1 = b.Call(ty.u32(), core::BuiltinFn::kBufferLoad, b1, 0_u);
        auto* b2 = b.CallExplicit(sb_ro, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{sb_ro}, 1_u);
        auto* v2 = b.Call(ty.vec4u(), core::BuiltinFn::kBufferLoad4, b2, 16_u);
        b.Let("v1", v1);
        b.Let("v2", v2);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kStorageBuffer_read,
                    ResourceType::kStorageBuffer_read_write,
                },
            .binding_to_resource_type = {},
            .branchless_fast_path = true,
        },
        &helper);

    std::string result = str();
    // Only ONE api_len load (access %tint_resource_table_metadata, 0u) and ONE slot lookup.
    size_t api_len_loads = 0;
    size_t pos = 0;
    const std::string len_needle = "= access %tint_resource_table_metadata, 0u";
    while ((pos = result.find(len_needle, pos)) != std::string::npos) {
        ++api_len_loads;
        pos += len_needle.size();
    }
    EXPECT_EQ(api_len_loads, 1u);
    EXPECT_THAT(result, testing::HasSubstr("bufferLoad "));
    EXPECT_THAT(result, testing::HasSubstr("bufferLoad4 "));
}

TEST_F(IR_ResourceTableTest, BranchlessFastPath_CanonicalAddSamplerCSE) {
    auto* tex_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());
    auto* samp_ty = ty.sampler();

    auto* samp_idx = b.FunctionParam("samp_idx", ty.u32());
    auto* func = b.Function("foo", ty.void_());
    func->SetParams({samp_idx});
    b.Append(func->Block(), [&] {
        auto* t1 = b.CallExplicit(tex_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{tex_ty}, 1_u);
        auto* s_slot1 = b.Add(samp_idx, 32768_u);
        auto* s1 = b.CallExplicit(samp_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{samp_ty}, s_slot1);
        auto* a = b.Call(ty.vec4f(), core::BuiltinFn::kTextureSampleLevel, t1, s1,
                         b.Splat<vec2<f32>>(0.25_f), 0.0_f);
        auto* t2 = b.CallExplicit(tex_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{tex_ty}, 2_u);
        auto* s_slot2 = b.Add(32768_u, samp_idx);
        auto* s2 = b.CallExplicit(samp_ty, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{samp_ty}, s_slot2);
        auto* c = b.Call(ty.vec4f(), core::BuiltinFn::kTextureSampleLevel, t2, s2,
                         b.Splat<vec2<f32>>(0.75_f), 0.0_f);
        b.Let("a", a);
        b.Let("c", c);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture2d_f32_unfilterable,
                    ResourceType::kTexture2d_f32_filterable,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                },
            .binding_to_resource_type = {},
            .branchless_fast_path = true,
        },
        &helper);

    std::string result = str();
    // 1 deduplicated canonical Add(samp_idx, 32768u) sampler + 2 textures = 3 metadata loads.
    size_t count = 0;
    size_t pos = 0;
    const std::string needle = "= access %tint_resource_table_metadata, 1u,";
    while ((pos = result.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    EXPECT_EQ(count, 3u) << result;
}

TEST_F(IR_ResourceTableTest, BranchlessFastPath_CanonicalShiftAddStorageBufferCSE) {
    auto* sb_ro = ty.storage_buffer(core::Access::kRead);

    auto* raw_ptr = b.FunctionParam("raw_ptr", ty.u32());
    auto* func = b.Function("foo", ty.void_());
    func->SetParams({raw_ptr});
    b.Append(func->Block(), [&] {
        auto* sh1 = b.ShiftRight(raw_ptr, 27_u);
        auto* slot1 = b.Add(65280_u, sh1);
        auto* b1 = b.CallExplicit(sb_ro, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{sb_ro}, slot1);
        auto* v1 = b.Call(ty.u32(), core::BuiltinFn::kBufferLoad, b1, 0_u);
        auto* sh2 = b.ShiftRight(raw_ptr, 27_u);
        auto* slot2 = b.Add(sh2, 65280_u);
        auto* b2 = b.CallExplicit(sb_ro, core::BuiltinFn::kGetResource,
                                  Vector<TemplateParameter, 1>{sb_ro}, slot2);
        auto* v2 = b.Call(ty.vec4u(), core::BuiltinFn::kBufferLoad4, b2, 16_u);
        b.Let("v1", v1);
        b.Let("v2", v2);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kStorageBuffer_read,
                    ResourceType::kStorageBuffer_read_write,
                },
            .binding_to_resource_type = {},
            .branchless_fast_path = true,
        },
        &helper);

    std::string result = str();
    // Canonical (raw_ptr >> 27u) + 65280u CSE: only ONE byte_len load.
    size_t byte_len_loads = 0;
    size_t pos = 0;
    const std::string needle = "%buffer_byte_len:u32";
    while ((pos = result.find(needle, pos)) != std::string::npos) {
        ++byte_len_loads;
        pos += needle.size();
    }
    EXPECT_EQ(byte_len_loads, 1u) << result;
}

TEST_F(IR_ResourceTableTest, BranchlessFastPath_InterleavedMetadataSingleLoad) {
    auto* sb_ro = ty.storage_buffer(core::Access::kRead);

    auto* slot = b.FunctionParam("slot", ty.u32());
    auto* func = b.Function("foo", ty.void_());
    func->SetParams({slot});
    b.Append(func->Block(), [&] {
        auto* buf = b.CallExplicit(sb_ro, core::BuiltinFn::kGetResource,
                                   Vector<TemplateParameter, 1>{sb_ro}, slot);
        auto* v1 = b.Call(ty.u32(), core::BuiltinFn::kBufferLoad, buf, 0_u);
        auto* len = b.Call(ty.u32(), core::BuiltinFn::kBufferLength, buf);
        b.Let("v1", v1);
        b.Let("len", len);
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kStorageBuffer_read,
                    ResourceType::kStorageBuffer_read_write,
                },
            .binding_to_resource_type = {},
            .branchless_fast_path = true,
            .interleaved_metadata = true,
        },
        &helper);

    std::string result = str();
    EXPECT_NE(result.find("bindings:array<vec2<u32>>"), std::string::npos) << result;
    EXPECT_NE(result.find("select 64u,"), std::string::npos) << result;
    // Exactly ONE metadata bindings access (combined vec2<u32> load for type_id + byte_len).
    size_t count = 0;
    size_t pos = 0;
    const std::string needle = "= access %tint_resource_table_metadata, 1u,";
    while ((pos = result.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    EXPECT_EQ(count, 1u) << result;
}

TEST_F(IR_ResourceTableTest, BranchlessFastPath_DominatingSamplerPreResolvedAcrossBranches) {
    auto* tex_ty = ty.sampled_texture(core::type::TextureDimension::k2d, ty.f32());
    auto* samp_ty = ty.sampler();

    auto* cond1 = b.FunctionParam("c1", ty.bool_());
    auto* cond2 = b.FunctionParam("c2", ty.bool_());
    auto* t0_idx = b.FunctionParam("t0", ty.u32());
    auto* t1_idx = b.FunctionParam("t1", ty.u32());
    auto* s_idx = b.FunctionParam("s", ty.u32());
    auto* func = b.Function("foo", ty.void_());
    func->SetParams({cond1, cond2, t0_idx, t1_idx, s_idx});
    b.Append(func->Block(), [&] {
        auto* samp = b.CallExplicit(samp_ty, core::BuiltinFn::kGetResource,
                                    Vector<TemplateParameter, 1>{samp_ty}, s_idx);
        auto* if1 = b.If(cond1);
        b.Append(if1->True(), [&] {
            auto* t0 = b.CallExplicit(tex_ty, core::BuiltinFn::kGetResource,
                                      Vector<TemplateParameter, 1>{tex_ty}, t0_idx);
            auto* r0 = b.Call(ty.vec4f(), core::BuiltinFn::kTextureSampleLevel, t0, samp,
                              b.Splat<vec2<f32>>(0.5_f), 0.0_f);
            b.Let("r0", r0);
            b.ExitIf(if1);
        });
        auto* if2 = b.If(cond2);
        b.Append(if2->True(), [&] {
            auto* t1 = b.CallExplicit(tex_ty, core::BuiltinFn::kGetResource,
                                      Vector<TemplateParameter, 1>{tex_ty}, t1_idx);
            auto* r1 = b.Call(ty.vec4f(), core::BuiltinFn::kTextureSampleLevel, t1, samp,
                              b.Splat<vec2<f32>>(0.5_f), 0.0_f);
            b.Let("r1", r1);
            b.ExitIf(if2);
        });
        b.Return(func);
    });

    Helper helper;
    Run(ResourceTable,
        ResourceTableConfig{
            .resource_table_binding = {0, 1},
            .storage_buffer_binding = {1, 2},
            .default_binding_type_order =
                {
                    ResourceType::kTexture2d_f32_unfilterable,
                    ResourceType::kTexture2d_f32_filterable,
                    ResourceType::kSampler_filtering,
                    ResourceType::kSampler_non_filtering,
                },
            .binding_to_resource_type = {},
            .branchless_fast_path = true,
            .interleaved_metadata = true,
        },
        &helper);

    std::string result = str();
    // 1 pre-resolved dominating sampler + 2 textures across sibling if-blocks = 3 metadata loads.
    size_t count = 0;
    size_t pos = 0;
    const std::string needle = "= access %tint_resource_table_metadata, 1u,";
    while ((pos = result.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    EXPECT_EQ(count, 3u) << result;
}

}  // namespace
}  // namespace tint::core::ir::transform
