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

#include "src/tint/lang/core/ir/transform/resource_table.h"

#include <algorithm>
#include <unordered_map>
#include <utility>

#include "src/tint/lang/core/ir/binary.h"
#include "src/tint/lang/core/ir/builder.h"
#include "src/tint/lang/core/ir/let.h"
#include "src/tint/lang/core/ir/swizzle.h"
#include "src/tint/lang/core/ir/validator/validate.h"
#include "src/tint/lang/core/ir/var.h"
#include "src/tint/lang/core/type/manager.h"
#include "src/tint/lang/core/type/resource_type.h"
#include "src/tint/lang/core/type/sampled_texture.h"
#include "src/tint/lang/core/type/sampler.h"
#include "src/tint/lang/core/type/storage_buffer.h"
#include "src/tint/utils/containers/hashset.h"

namespace tint::core::ir::transform {
namespace {

using namespace tint::core::fluent_types;     // NOLINT
using namespace tint::core::number_suffixes;  // NOLINT

/// Th resource_table transform handles the removal of the `getResource` and `hasResource` calls and
/// replaces them with accesses into backend specific arrays. The backend specific parts are handled
/// by the `ResourceTableHelper` which is attached to the transform.
///
/// There are a number of cases this transform handles, and it makes assumptions based on the
/// information provided to it from the API. There is a bi-directional relationship in the
/// validation for the combined texture/sampler calls with the API.
///
/// We have to handle several cases in here:
///
/// 1. `hasResource` -- this is just changed to a validation check that the type in the WGSL
///    template (e.g. `hasResource<texture_2d<f32>>(n)`) matches the ResourceType that Dawn has
///    stored into the metadata table for the slot `n`.
///
/// 2. `getResource` with no usages -- this just gets removed, we don't use the value returned so we
///    don't actually need to do anything.
///
/// 3. `getResource<texture_*>` used without an associated sampler -- In this case we just need to
///    check that the type in `getResource<texture_*>` matches the type in slot `n` of the metadata
///    table. If the ResourceType does not match then we will use the default resource provided by
///    Dawn for the `texture_*` type.
///
/// 4. `getResource<texture_*>` used with a `getResource<sampler>` -- In this case we need to
///    validate that the `getResource<texture_*>(t)` is correct against metadata slot `t`, and the
///    `getResource<sampler>(s)` is correct against the metadata slot `s`. Additionally we need to
///    validate if the `sampler` is `filtering` then the `texture` is a `filterable` texture. If
///    the texture/sampler pair are incompatible (an unfilterable texture paired with a filtering
///    sampler) then we will return a `0` value result.
///
///    ```
///    if (sampler.kind == Filtering && IsUnFilterable(texture.kind)) {
///      value = vec4(0)
///    } else {
///      value = textureSample(t, s)
///    }
///    ```
///
///    Note, this means there is no substitution of default texture or sampler.
///
/// 5. `getResource<texture_*>` used with a bindful sampler -- In this case we need to check that
///    the type in `getResource<texture_*>(t)` matches the type in the slot `t` of the metadata
///    table. The API will provide information to Tint on the ResourceKind of the sampler, which is
///    known at pipeline creation time. We will then validate that the texture/sampler pair are
///    compatible (same as #4). If the are not compatible we will return a 0 value.
///
///    Note, this means there is no substitution of default texture or sampler.
///
/// 6. `getResource<sampler>` used with a bindful texture -- In this case we will validate that the
///    ResourceType of the element at slot `n` is a sampler. We then get the `ResourceType` for the
///    bindful texture as reported by the API side. At this point we do the same validation as #5.

struct State {
    /// The configuration.
    const std::optional<ResourceTableConfig>& config;

    /// The IR module.
    core::ir::Module& ir;

    /// The helper
    ResourceTableHelper* helper;

    /// The IR builder.
    core::ir::Builder b{ir};

    /// The type manager.
    core::type::Manager& ty{ir.Types()};

    /// The storage buffer used to hold API metadata
    core::ir::Var* storage_buffer = nullptr;

    /// Map from a tint Type to the `var` which holds the resource table of that type
    Hashmap<const core::type::Type*, core::ir::Var*, 4> var_for_type{};

    /// Maps resource_index value to the default offset for that type
    std::unordered_map<ResourceType, uint32_t> resource_type_to_default_idx{};

    /// Information about an item that we need to get from the resource table.
    struct Info {
        const core::type::Type* binding_type;
        core::ir::Value* slot_idx;
        size_t operand_idx;
    };
    /// A list of instructions which need to be replaced with the, possibly, two indices which are
    /// using a resource_table element.
    struct CallArgs {
        std::optional<Info> texture;
        std::optional<Info> sampler;
    };
    Hashmap<ir::CoreBuiltinCall*, CallArgs, 8> sampled_call_replacements{};

    struct BlockResourceKey {
        const core::type::Type* binding_type;
        core::ir::Value* base;
        uint32_t shift;
        uint32_t add_offset;
        uint32_t swizzle_idx;
        bool operator==(const BlockResourceKey&) const = default;
        tint::HashCode HashCode() const {
            return Hash(binding_type, base, shift, add_offset, swizzle_idx);
        }
    };

    BlockResourceKey MakeResourceKey(const core::type::Type* binding_type, ir::Value* idx) const {
        auto peel_lets = [](ir::Value* v) -> ir::Value* {
            while (v != nullptr) {
                auto* res = v->As<ir::InstructionResult>();
                if (res == nullptr) {
                    break;
                }
                auto* let = res->Instruction()->As<ir::Let>();
                if (let == nullptr) {
                    break;
                }
                v = let->Value();
            }
            return v;
        };
        auto get_u32_const = [](ir::Value* v, uint32_t& out) -> bool {
            if (auto* c = v->As<ir::Constant>()) {
                if (c->Type()->Is<core::type::U32>()) {
                    out = c->Value()->ValueAs<uint32_t>();
                    return true;
                }
            }
            return false;
        };

        ir::Value* base = peel_lets(idx);
        uint32_t shift = 0u;
        uint32_t add_offset = 0u;
        uint32_t swizzle_idx = 0xFFFFFFFFu;
        if (auto* res = base->As<ir::InstructionResult>()) {
            if (auto* bin = res->Instruction()->As<ir::Binary>()) {
                if (bin->Op() == core::BinaryOp::kAdd) {
                    uint32_t c = 0u;
                    if (get_u32_const(bin->RHS(), c)) {
                        add_offset = c;
                        base = peel_lets(bin->LHS());
                    } else if (get_u32_const(bin->LHS(), c)) {
                        add_offset = c;
                        base = peel_lets(bin->RHS());
                    }
                }
            }
        }
        if (auto* res = base->As<ir::InstructionResult>()) {
            if (auto* bin = res->Instruction()->As<ir::Binary>()) {
                if (bin->Op() == core::BinaryOp::kShiftRight) {
                    uint32_t c = 0u;
                    if (get_u32_const(bin->RHS(), c) && c < 32u) {
                        shift = c;
                        base = peel_lets(bin->LHS());
                    }
                }
            }
        }
        if (auto* res = base->As<ir::InstructionResult>()) {
            if (auto* sw = res->Instruction()->As<ir::Swizzle>()) {
                if (sw->Indices().Length() == 1u) {
                    swizzle_idx = sw->Indices()[0];
                    base = peel_lets(sw->Object());
                }
            }
        }
        return BlockResourceKey{binding_type, base, shift, add_offset, swizzle_idx};
    }

    struct CachedResourceLookup {
        ir::InstructionResult* resource = nullptr;
        ir::Value* resource_kind = nullptr;
    };
    Hashmap<BlockResourceKey, CachedResourceLookup, 16> current_block_resource_cache{};

    struct CachedStorageBufferLookup {
        ir::InstructionResult* buf_handle = nullptr;
        ir::Value* byte_len = nullptr;
        ir::Value* limit_4 = nullptr;
        ir::Value* limit_8 = nullptr;
        ir::Value* limit_16 = nullptr;
        ir::Instruction* insert_after = nullptr;
    };
    Hashmap<BlockResourceKey, CachedStorageBufferLookup, 16> current_block_sb_cache{};

    core::ir::Function* current_func = nullptr;
    Hashmap<core::ir::Function*, ir::Value*, 8> func_api_len_cache{};
    Hashmap<core::ir::Function*, ir::Value*, 8> func_total_slots_cache{};

    core::ir::Function* ContainingFunction(core::ir::Instruction* inst) {
        core::ir::Block* blk = inst ? inst->Block() : nullptr;
        while (blk != nullptr) {
            core::ir::ControlInstruction* parent = blk->Parent();
            if (parent == nullptr) {
                for (auto& fn : ir.functions) {
                    if (fn->Block() == blk) {
                        return fn;
                    }
                }
                return nullptr;
            }
            blk = parent->Block();
        }
        return nullptr;
    }

    ir::Value* GetOrHoistApiLen(core::ir::Function* fn) {
        if (fn != nullptr) {
            if (auto cached = func_api_len_cache.Get(fn)) {
                return *cached;
            }
            ir::Value* api_len = nullptr;
            if (fn->Block()->Front() != nullptr) {
                b.InsertBefore(fn->Block()->Front(), [&] {
                    auto* len_access = b.Access(ty.ptr<storage, u32, read>(), storage_buffer, 0_u);
                    api_len = b.Load(len_access)->Result();
                });
            } else {
                b.Append(fn->Block(), [&] {
                    auto* len_access = b.Access(ty.ptr<storage, u32, read>(), storage_buffer, 0_u);
                    api_len = b.Load(len_access)->Result();
                });
            }
            func_api_len_cache.Add(fn, api_len);
            return api_len;
        }
        auto* len_access = b.Access(ty.ptr<storage, u32, read>(), storage_buffer, 0_u);
        return b.Load(len_access)->Result();
    }

    ir::Value* GetOrHoistTotalSlots(core::ir::Function* fn, ir::Value* api_len) {
        if (fn != nullptr) {
            if (auto cached = func_total_slots_cache.Get(fn)) {
                return *cached;
            }
            ir::Value* total_slots = nullptr;
            auto* api_len_inst = api_len->As<ir::InstructionResult>()->Instruction();
            b.InsertAfter(api_len_inst, [&] {
                total_slots = b.Add(api_len, b.Constant(u32(config->default_binding_type_order.size())));
            });
            func_total_slots_cache.Add(fn, total_slots);
            return total_slots;
        }
        return b.Add(api_len, b.Constant(u32(config->default_binding_type_order.size())));
    }

    struct BranchlessLookupResult {
        ir::Value* has_result = nullptr;
        ir::Value* item_idx = nullptr;
        ir::Value* resource_kind = nullptr;
        ir::Value* api_len = nullptr;
        ir::Value* byte_len = nullptr;
    };

    bool UseBranchlessFastPath() const { return config->branchless_fast_path; }
    bool UseInterleavedMetadata() const { return config->interleaved_metadata; }
    bool DisableRobustness() const { return config->disable_robustness; }

    BranchlessLookupResult EmitBranchlessLookup(const core::type::Type* binding_type,
                                                ir::Value* idx,
                                                bool want_item_idx,
                                                bool want_kind,
                                                core::ir::Function* fn_hint = nullptr,
                                                bool want_byte_len = false) {
        core::ir::Function* fn = fn_hint != nullptr ? fn_hint : current_func;
        ir::Value* api_len = GetOrHoistApiLen(fn);
        auto* in_range = b.LessThan(idx, api_len);
        auto* safe_idx = b.Call(ty.u32(), core::BuiltinFn::kSelect, 0_u, idx, in_range);

        ir::Value* meta_val = nullptr;
        ir::Value* raw_byte_len = nullptr;
        if (want_byte_len && UseInterleavedMetadata()) {
            auto* meta_access =
                b.Access(ty.ptr<storage, vec2<u32>, read>(), storage_buffer, 1_u, safe_idx);
            auto* meta_vec = b.Load(meta_access)->Result();
            meta_val = b.Swizzle(ty.u32(), meta_vec, {0u});
            raw_byte_len = b.Swizzle(ty.u32(), meta_vec, {1u});
        } else {
            meta_val = GetTypeId(safe_idx);
        }

        ir::Value* type_id = nullptr;
        if (config->get_sampler_index_from_metadata && IsSampler(binding_type)) {
            type_id = b.And(meta_val, u32(0xFFFF));
        } else {
            type_id = meta_val;
        }

        ir::Value* eq = nullptr;
        std::vector<ResourceType> conv = core::type::ConvertsFrom(binding_type);
        if (conv.size() == 2 &&
            (static_cast<uint32_t>(conv[0]) + 1u == static_cast<uint32_t>(conv[1]) ||
             static_cast<uint32_t>(conv[1]) + 1u == static_cast<uint32_t>(conv[0]))) {
            uint32_t lo =
                std::min(static_cast<uint32_t>(conv[0]), static_cast<uint32_t>(conv[1]));
            auto* diff = b.Subtract(type_id, b.Constant(u32(lo)));
            eq = b.LessThanEqual(diff, 1_u);
        } else if (!conv.empty()) {
            auto* conv_ty = ty.vec(ty.u32(), static_cast<uint32_t>(conv.size()));
            auto* lhs = b.Construct(conv_ty, type_id);
            Vector<Value*, 4> vals;
            for (auto& r : conv) {
                vals.Push(b.Value(u32(r)));
            }
            auto* rhs = b.Construct(conv_ty, vals);
            auto* cmp = b.Equal(lhs, rhs);
            eq = b.Call(ty.bool_(), core::BuiltinFn::kAny, cmp);
        } else {
            ResourceType resource_ty = core::type::TypeToResourceType(binding_type);
            eq = b.Equal(type_id, u32(resource_ty));
        }

        auto* has = b.And(in_range, eq);
        ir::Value* item_idx = nullptr;
        ir::Value* kind = nullptr;
        ir::Value* byte_len = nullptr;
        if (want_item_idx || want_kind) {
            ResourceType default_res_ty = core::type::DefaultResourceTypeFor(binding_type);
            if (want_item_idx) {
                auto idx_iter = resource_type_to_default_idx.find(default_res_ty);
                TINT_IR_ASSERT(ir, idx_iter != resource_type_to_default_idx.end());
                auto* default_idx = b.Add(u32(idx_iter->second), api_len);
                item_idx = b.Call(ty.u32(), core::BuiltinFn::kSelect, default_idx, idx, has);
                ir.SetName(item_idx, "item_idx");
            }
            if (want_kind) {
                kind = b.Call(ty.u32(), core::BuiltinFn::kSelect, b.Constant(u32(default_res_ty)),
                              type_id, has);
            }
        }
        if (raw_byte_len != nullptr) {
            // Default storage buffers created by Dawn's ResourceTableDefaultResources are always
            // 64 bytes, so invalid/out-of-bounds slots resolve byte_len without a second load.
            byte_len = b.Call(ty.u32(), core::BuiltinFn::kSelect, 64_u, raw_byte_len, has);
            ir.SetName(byte_len, "buffer_byte_len");
        }
        return BranchlessLookupResult{
            .has_result = has,
            .item_idx = item_idx,
            .resource_kind = kind,
            .api_len = api_len,
            .byte_len = byte_len,
        };
    }

    /// Process the module.
    Result<SuccessType> Process() {
        // Find calls to hasResource() and getResource().
        Vector<core::ir::CoreBuiltinCall*, 8> has_resource_calls;
        Vector<core::ir::CoreBuiltinCall*, 8> get_resource_calls;
        for (auto* inst : ir.Instructions()) {
            auto* call = inst->As<core::ir::CoreBuiltinCall>();
            if (call == nullptr) {
                continue;
            }
            if (call->Func() == core::BuiltinFn::kHasResource) {
                has_resource_calls.Push(call);
            } else if (call->Func() == core::BuiltinFn::kGetResource) {
                get_resource_calls.Push(call);
            }
        }
        if (has_resource_calls.IsEmpty() && get_resource_calls.IsEmpty()) {
            return Success;
        }
        if (!config.has_value()) {
            return Failure{"hasResource and getResource require a resource table"};
        }

        InjectRootBlockEntries();
        CalculateDefaultBindingIndices();

        ReplaceHasResourceCalls(has_resource_calls);
        ReplaceGetResourceCalls(get_resource_calls);

        return Success;
    }

    std::pair<const core::type::Type*, ir::Value*> GetResourceTableCallInfo(
        core::ir::CoreBuiltinCall* call) {
        TINT_IR_ASSERT(
            ir, std::holds_alternative<const core::type::Type*>(call->ExplicitTemplateParams()[0]));
        const core::type::Type* binding_ty =
            std::get<const core::type::Type*>(call->ExplicitTemplateParams()[0]);
        ir::Value* idx = b.InsertConvertIfNeeded(ty.u32(), call->Args()[0]);
        return {binding_ty, idx};
    }

    void ReplaceHasResourceCalls(const Vector<core::ir::CoreBuiltinCall*, 8>& calls) {
        for (auto* call : calls) {
            core::ir::Function* fn = UseBranchlessFastPath() ? ContainingFunction(call) : nullptr;
            b.InsertBefore(call, [&] {
                auto [binding_type, idx] = GetResourceTableCallInfo(call);
                if (UseBranchlessFastPath()) {
                    auto lookup = EmitBranchlessLookup(binding_type, idx, /*want_item_idx=*/false,
                                                       /*want_kind=*/false, fn);
                    call->Result()->ReplaceAllUsesWith(lookup.has_result);
                } else {
                    GenHasResource(call->DetachResult(), binding_type, idx);
                }
            });
            call->Destroy();
        }
    }

    void ReplaceGetResourceCalls(const Vector<core::ir::CoreBuiltinCall*, 8>& calls) {
        Hashset<core::ir::CoreBuiltinCall*, 16> branchless_sb_calls;
        Hashmap<core::ir::CoreBuiltinCall*, Info, 8> branchless_sampler_calls;
        for (auto* call : calls) {
            if (UseBranchlessFastPath()) {
                const core::type::Type* binding_ty =
                    std::get<const core::type::Type*>(call->ExplicitTemplateParams()[0]);
                if (binding_ty->Is<core::type::StorageBuffer>()) {
                    branchless_sb_calls.Add(call);
                    continue;
                }
            }
            core::ir::Function* fn = UseBranchlessFastPath() ? ContainingFunction(call) : nullptr;
            b.InsertBefore(call, [&] {
                auto [binding_type, idx] = GetResourceTableCallInfo(call);
                if (binding_type->Is<core::type::StorageBuffer>()) {
                    ReplaceStorageBufferGetResource(call, binding_type, idx);
                    return;
                }
                if (UseBranchlessFastPath()) {
                    if (binding_type->Is<core::type::Sampler>() &&
                        call->Result()->NumUsages() >= 2u) {
                        branchless_sampler_calls.Add(call, Info{
                                                               .binding_type = binding_type,
                                                               .slot_idx = idx,
                                                               .operand_idx = 0,
                                                           });
                    }
                    ir::InstructionResult* shared_non_sampled_res = nullptr;
                    for (auto& usage : call->Result()->UsagesSorted()) {
                        auto* use_call = usage.instruction->As<ir::CoreBuiltinCall>();
                        TINT_IR_ASSERT(ir, use_call);
                        switch (use_call->Func()) {
                            case core::BuiltinFn::kTextureStore:
                            case core::BuiltinFn::kTextureLoad:
                            case core::BuiltinFn::kTextureDimensions:
                            case core::BuiltinFn::kTextureNumLayers:
                            case core::BuiltinFn::kTextureNumLevels:
                            case core::BuiltinFn::kTextureNumSamples: {
                                if (shared_non_sampled_res == nullptr) {
                                    auto lookup = EmitBranchlessLookup(
                                        binding_type, idx, /*want_item_idx=*/true,
                                        /*want_kind=*/false, fn);
                                    shared_non_sampled_res =
                                        GenGetResource(lookup.item_idx, binding_type)->Result();
                                }
                                use_call->SetOperand(usage.operand_index, shared_non_sampled_res);
                                break;
                            }
                            default:
                                ReplaceGetResourceCallUsage(usage, binding_type, idx);
                                break;
                        }
                    }
                    return;
                }
                for (auto& usage : call->Result()->UsagesSorted()) {
                    ReplaceGetResourceCallUsage(usage, binding_type, idx);
                }
            });
        }

        // In branchless_fast_path, walk blocks in forward dominating order so storage_buffer
        // lookups, multi-use dominating sampler lookups, and sampled texture/sampler calls all
        // benefit from dominating-scope CSE and function-level api_len hoisting.
        if (UseBranchlessFastPath() && (!sampled_call_replacements.IsEmpty() ||
                                        !branchless_sb_calls.IsEmpty() ||
                                        !branchless_sampler_calls.IsEmpty())) {
            auto walk_block = [&](auto&& self, core::ir::Block* blk) -> void {
                Vector<core::ir::Instruction*, 16> insts;
                for (auto* inst : *blk) {
                    insts.Push(inst);
                }
                for (auto* inst : insts) {
                    if (auto* call = inst->As<ir::CoreBuiltinCall>()) {
                        if (branchless_sb_calls.Contains(call)) {
                            b.InsertBefore(call, [&] {
                                auto [binding_type, idx] = GetResourceTableCallInfo(call);
                                ReplaceStorageBufferGetResource(call, binding_type, idx);
                            });
                        } else if (auto sampler_info = branchless_sampler_calls.Get(call)) {
                            const bool want_kind =
                                !DisableRobustness() &&
                                sampler_info->binding_type->As<core::type::Sampler>()->Kind() !=
                                    core::type::SamplerKind::kComparisonSampler;
                            BlockResourceKey key =
                                MakeResourceKey(sampler_info->binding_type, sampler_info->slot_idx);
                            auto existing = current_block_resource_cache.Get(key);
                            if (!existing || existing->resource == nullptr ||
                                (want_kind && existing->resource_kind == nullptr)) {
                                b.InsertBefore(call, [&] {
                                    auto lookup = EmitBranchlessLookup(
                                        sampler_info->binding_type, sampler_info->slot_idx,
                                        /*want_item_idx=*/true, /*want_kind=*/want_kind);
                                    if (lookup.resource_kind != nullptr) {
                                        ir.SetName(lookup.resource_kind, "sampler_kind");
                                    }
                                    ir::InstructionResult* res =
                                        GenGetResource(lookup.item_idx, sampler_info->binding_type)
                                            ->Result();
                                    current_block_resource_cache.Replace(
                                        key, CachedResourceLookup{
                                                 .resource = res,
                                                 .resource_kind = lookup.resource_kind,
                                             });
                                });
                            }
                        } else if (auto entry = sampled_call_replacements.Get(call)) {
                            GenSampledGetResource(call, *entry);
                        }
                    } else if (auto* ctrl = inst->As<ir::ControlInstruction>()) {
                        ctrl->ForeachBlock([&](core::ir::Block* child) {
                            auto saved_res = current_block_resource_cache;
                            auto saved_sb = current_block_sb_cache;
                            self(self, child);
                            current_block_resource_cache = std::move(saved_res);
                            current_block_sb_cache = std::move(saved_sb);
                        });
                    }
                }
            };
            for (auto& fn : ir.functions) {
                current_func = fn;
                current_block_resource_cache.Clear();
                current_block_sb_cache.Clear();
                walk_block(walk_block, fn->Block());
            }
            current_func = nullptr;
            current_block_resource_cache.Clear();
            current_block_sb_cache.Clear();
        } else {
            for (auto& entry : sampled_call_replacements) {
                GenSampledGetResource(entry.key, entry.value);
            }
        }

        // Destroy all known getResource calls, they should have been replaced above
        for (auto* call : calls) {
            TINT_IR_ASSERT(ir, call->Result()->UsagesUnsorted().IsEmpty());
            call->Destroy();
        }
    }

    // Hoists metadata validation, item_idx, byte_len, and resource load ONCE at the getResource
    // call site for `storage_buffer<A>`, then rewrites each bufferLoad/Store/Length/Atomic usage
    // in place using the hoisted handle and byte length with overflow-safe bounds checking.
    void ReplaceStorageBufferGetResource(core::ir::CoreBuiltinCall* call,
                                         const core::type::Type* binding_type,
                                         ir::Value* idx) {
        Vector<ir::CoreBuiltinCall*, 8> usages;
        Vector<ir::Let*, 4> lets;
        auto collect = [&](auto&& self, ir::Value* val) -> void {
            for (auto& usage : val->UsagesSorted()) {
                if (auto* let = usage.instruction->As<ir::Let>()) {
                    lets.Push(let);
                    self(self, let->Result());
                } else {
                    auto* use_call = usage.instruction->As<ir::CoreBuiltinCall>();
                    TINT_IR_ASSERT(ir, use_call);
                    usages.Push(use_call);
                }
            }
        };
        collect(collect, call->Result());

        if (usages.IsEmpty()) {
            for (size_t i = lets.Length(); i > 0; --i) {
                lets[i - 1]->Destroy();
            }
            return;
        }

        bool needs_handle = false;
        bool needs_byte_len = !DisableRobustness();
        for (auto* use_call : usages) {
            if (use_call->Func() == core::BuiltinFn::kBufferLength) {
                needs_byte_len = true;
            } else {
                needs_handle = true;
            }
        }

        // Emit validation and item_idx resolution ONCE at the getResource call site, or reuse a
        // dominating cached storage_buffer lookup in branchless_fast_path.
        ir::Value* byte_len = nullptr;
        ir::InstructionResult* buf_handle = nullptr;
        ir::Value* hoisted_limit_4 = nullptr;
        ir::Value* hoisted_limit_8 = nullptr;
        ir::Value* hoisted_limit_16 = nullptr;
        ir::Instruction* limit_insert_after = nullptr;
        BlockResourceKey sb_key = MakeResourceKey(binding_type, idx);
        bool reused_sb = false;

        if (UseBranchlessFastPath()) {
            if (auto cached = current_block_sb_cache.Get(sb_key)) {
                if ((!needs_byte_len || cached->byte_len != nullptr) &&
                    (!needs_handle || cached->buf_handle != nullptr)) {
                    byte_len = cached->byte_len;
                    buf_handle = cached->buf_handle;
                    hoisted_limit_4 = cached->limit_4;
                    hoisted_limit_8 = cached->limit_8;
                    hoisted_limit_16 = cached->limit_16;
                    limit_insert_after = cached->insert_after;
                    reused_sb = true;
                }
            }
        }

        if (!reused_sb) {
            ir::Value* item_idx = nullptr;
            ir::Value* api_len = nullptr;
            if (UseBranchlessFastPath()) {
                auto lookup = EmitBranchlessLookup(
                    binding_type, idx, /*want_item_idx=*/true, /*want_kind=*/false,
                    /*fn_hint=*/nullptr,
                    /*want_byte_len=*/needs_byte_len && UseInterleavedMetadata());
                item_idx = lookup.item_idx;
                api_len = lookup.api_len;
                if (lookup.byte_len != nullptr) {
                    byte_len = lookup.byte_len;
                    limit_insert_after = byte_len->As<ir::InstructionResult>()->Instruction();
                }
            } else {
                auto* has_result = b.InstructionResult(ty.bool_());
                GenHasResource(has_result, binding_type, idx);

                auto* get_check = b.If(has_result);
                auto* item_idx_res = b.InstructionResult(ty.u32());
                get_check->SetResult(item_idx_res);
                ir.SetName(get_check, "item_idx");

                b.Append(get_check->True(), [&] { b.ExitIf(get_check, idx); });
                b.Append(get_check->False(), [&] {
                    ir::Value* r = GetDefaultIndexForResourceType(
                        core::type::DefaultResourceTypeFor(binding_type));
                    b.ExitIf(get_check, r);
                });
                item_idx = item_idx_res;

                auto* api_len_access = b.Access(ty.ptr<storage, u32, read>(), storage_buffer, 0_u);
                api_len = b.Load(api_len_access)->Result();
            }

            if (needs_byte_len && byte_len == nullptr) {
                ir::Instruction* byte_len_inst = nullptr;
                if (UseInterleavedMetadata()) {
                    auto* meta_ptr =
                        b.Access(ty.ptr<storage, vec2<u32>, read>(), storage_buffer, 1_u, item_idx);
                    byte_len_inst = b.LoadVectorElement(meta_ptr, 1_u);
                } else {
                    // Load byte_len from metadata.bindings[(metadata.array_length + kDefaultCount) + item_idx].
                    ir::Value* total_slots =
                        UseBranchlessFastPath()
                            ? GetOrHoistTotalSlots(current_func, api_len)
                            : b.Add(api_len,
                                    b.Constant(u32(config->default_binding_type_order.size())));
                    auto* byte_len_idx = b.Add(total_slots, item_idx);
                    auto* byte_len_access =
                        b.Access(ty.ptr<storage, u32, read>(), storage_buffer, 1_u, byte_len_idx);
                    byte_len_inst = b.Load(byte_len_access);
                }
                byte_len = byte_len_inst->Result();
                ir.SetName(byte_len, "buffer_byte_len");
                limit_insert_after = byte_len_inst;
            }

            if (needs_handle) {
                auto* handle_inst = GenGetResource(item_idx, binding_type);
                buf_handle = handle_inst->Result();
                limit_insert_after = handle_inst;
            }
        }

        // For branchless_fast_path, hoist per-width exclusive byte-offset limits ONCE at the
        // dominating lookup site: limit_w = select(0u, byte_len - (w - 1u), byte_len >= w), so
        // every bounds test is a single unsigned compare (byte_offset < limit_w).
        auto get_hoisted_limit = [&](uint32_t width) -> ir::Value* {
            ir::Value** slot = (width == 4u)
                                   ? &hoisted_limit_4
                                   : ((width == 8u) ? &hoisted_limit_8 : &hoisted_limit_16);
            if (*slot != nullptr) {
                return *slot;
            }
            auto emit_lim = [&] {
                auto* ge_w = b.GreaterThanEqual(byte_len, b.Constant(u32(width)));
                auto* lim_raw = b.Subtract(byte_len, b.Constant(u32(width - 1u)));
                *slot = b.Call(ty.u32(), core::BuiltinFn::kSelect, 0_u, lim_raw, ge_w);
            };
            if (limit_insert_after != nullptr) {
                b.InsertAfter(limit_insert_after, emit_lim);
            } else {
                b.InsertBefore(call, emit_lim);
            }
            return *slot;
        };

        for (auto* use_call : usages) {
            if (use_call->Func() == core::BuiltinFn::kBufferLength) {
                use_call->Result()->ReplaceAllUsesWith(byte_len);
                use_call->Destroy();
                continue;
            }

            uint32_t width = 4u;
            bool is_void = false;
            bool is_pure_load = false;
            switch (use_call->Func()) {
                case core::BuiltinFn::kBufferLoad:
                    width = 4u;
                    is_pure_load = true;
                    break;
                case core::BuiltinFn::kBufferLoad2:
                    width = 8u;
                    is_pure_load = true;
                    break;
                case core::BuiltinFn::kBufferLoad4:
                    width = 16u;
                    is_pure_load = true;
                    break;
                case core::BuiltinFn::kBufferStore:
                    width = 4u;
                    is_void = true;
                    break;
                case core::BuiltinFn::kBufferStore2:
                    width = 8u;
                    is_void = true;
                    break;
                case core::BuiltinFn::kBufferStore4:
                    width = 16u;
                    is_void = true;
                    break;
                case core::BuiltinFn::kBufferAtomicStore:
                    width = 4u;
                    is_void = true;
                    break;
                case core::BuiltinFn::kBufferAtomicLoad:
                case core::BuiltinFn::kBufferAtomicAdd:
                case core::BuiltinFn::kBufferAtomicSub:
                case core::BuiltinFn::kBufferAtomicMax:
                case core::BuiltinFn::kBufferAtomicMin:
                case core::BuiltinFn::kBufferAtomicAnd:
                case core::BuiltinFn::kBufferAtomicOr:
                case core::BuiltinFn::kBufferAtomicXor:
                case core::BuiltinFn::kBufferAtomicExchange:
                case core::BuiltinFn::kBufferAtomicCompareExchange:
                    width = 4u;
                    break;
                default:
                    TINT_IR_UNREACHABLE(ir)
                        << "unknown storage_buffer builtin function: " << use_call->Func();
            }

            if (DisableRobustness()) {
                if (is_pure_load && !use_call->Result()->IsUsed()) {
                    use_call->Destroy();
                    continue;
                }
                use_call->SetArg(0, buf_handle);
                continue;
            }

            if (UseBranchlessFastPath()) {
                if (is_pure_load && !use_call->Result()->IsUsed()) {
                    use_call->Destroy();
                    continue;
                }
                ir::Value* limit_val = get_hoisted_limit(width);
                if (is_pure_load) {
                    b.InsertBefore(use_call, [&] {
                        ir::Value* byte_offset = use_call->Args()[1];
                        auto* in_bounds = b.LessThan(byte_offset, limit_val);
                        auto* safe_off =
                            b.Call(ty.u32(), core::BuiltinFn::kSelect, 0_u, byte_offset, in_bounds);
                        const core::type::Type* result_ty = use_call->Result()->Type();
                        auto* raw_val = b.Call(result_ty, use_call->Func(), buf_handle, safe_off);
                        auto* res_val = b.Call(result_ty, core::BuiltinFn::kSelect,
                                               b.Zero(result_ty), raw_val, in_bounds);
                        use_call->Result()->ReplaceAllUsesWith(res_val);
                    });
                    use_call->Destroy();
                    continue;
                }
                b.InsertBefore(use_call, [&] {
                    ir::Value* byte_offset = use_call->Args()[1];
                    auto* in_bounds = b.LessThan(byte_offset, limit_val);
                    auto* check = b.If(in_bounds);
                    if (is_void || !use_call->Result()->IsUsed()) {
                        b.Append(check->True(), [&] {
                            Vector<ir::Value*, 4> new_args;
                            new_args.Push(buf_handle);
                            for (size_t i = 1; i < use_call->Args().size(); ++i) {
                                new_args.Push(use_call->Args()[i]);
                            }
                            b.Call(use_call->Result()->Type(), use_call->Func(),
                                   std::move(new_args));
                            b.ExitIf(check);
                        });
                    } else {
                        const core::type::Type* result_ty = use_call->Result()->Type();
                        check->SetResult(use_call->DetachResult());
                        b.Append(check->True(), [&] {
                            Vector<ir::Value*, 4> new_args;
                            new_args.Push(buf_handle);
                            for (size_t i = 1; i < use_call->Args().size(); ++i) {
                                new_args.Push(use_call->Args()[i]);
                            }
                            auto* new_call =
                                b.Call(result_ty, use_call->Func(), std::move(new_args));
                            b.ExitIf(check, new_call);
                        });
                        b.Append(check->False(), [&] { b.ExitIf(check, b.Zero(result_ty)); });
                    }
                });
                use_call->Destroy();
                continue;
            }

            b.InsertBefore(use_call, [&] {
                ir::Value* byte_offset = use_call->Args()[1];
                auto* ok_len = b.GreaterThanEqual(byte_len, b.Constant(u32(width)));
                auto* max_off = b.Subtract(byte_len, b.Constant(u32(width)));
                auto* ok_off = b.LessThanEqual(byte_offset, max_off);
                auto* in_bounds = b.And(ok_len, ok_off);

                auto* check = b.If(in_bounds);
                if (is_void || !use_call->Result()->IsUsed()) {
                    b.Append(check->True(), [&] {
                        Vector<ir::Value*, 4> new_args;
                        new_args.Push(buf_handle);
                        for (size_t i = 1; i < use_call->Args().size(); ++i) {
                            new_args.Push(use_call->Args()[i]);
                        }
                        b.Call(use_call->Result()->Type(), use_call->Func(), std::move(new_args));
                        b.ExitIf(check);
                    });
                } else {
                    const core::type::Type* result_ty = use_call->Result()->Type();
                    check->SetResult(use_call->DetachResult());
                    b.Append(check->True(), [&] {
                        Vector<ir::Value*, 4> new_args;
                        new_args.Push(buf_handle);
                        for (size_t i = 1; i < use_call->Args().size(); ++i) {
                            new_args.Push(use_call->Args()[i]);
                        }
                        auto* new_call = b.Call(result_ty, use_call->Func(), std::move(new_args));
                        b.ExitIf(check, new_call);
                    });
                    b.Append(check->False(), [&] { b.ExitIf(check, b.Zero(result_ty)); });
                }
            });
            use_call->Destroy();
        }

        if (UseBranchlessFastPath() && (byte_len != nullptr || buf_handle != nullptr) &&
            (!reused_sb || hoisted_limit_4 != nullptr || hoisted_limit_8 != nullptr ||
             hoisted_limit_16 != nullptr)) {
            CachedStorageBufferLookup merged{
                .buf_handle = buf_handle,
                .byte_len = byte_len,
                .limit_4 = hoisted_limit_4,
                .limit_8 = hoisted_limit_8,
                .limit_16 = hoisted_limit_16,
                .insert_after = limit_insert_after,
            };
            if (auto existing = current_block_sb_cache.Get(sb_key)) {
                if (merged.buf_handle == nullptr) {
                    merged.buf_handle = existing->buf_handle;
                }
                if (merged.byte_len == nullptr) {
                    merged.byte_len = existing->byte_len;
                }
                if (merged.limit_4 == nullptr) {
                    merged.limit_4 = existing->limit_4;
                }
                if (merged.limit_8 == nullptr) {
                    merged.limit_8 = existing->limit_8;
                }
                if (merged.limit_16 == nullptr) {
                    merged.limit_16 = existing->limit_16;
                }
                if (merged.insert_after == nullptr) {
                    merged.insert_after = existing->insert_after;
                }
            }
            current_block_sb_cache.Replace(sb_key, merged);
        }

        for (size_t i = lets.Length(); i > 0; --i) {
            TINT_IR_ASSERT(ir, lets[i - 1]->Result()->UsagesUnsorted().IsEmpty());
            lets[i - 1]->Destroy();
        }
    }

    void ReplaceGetResourceCallUsage(const Usage& usage,
                                     const core::type::Type* binding_type,
                                     ir::Value* idx) {
        auto* call = usage.instruction->As<ir::CoreBuiltinCall>();
        TINT_IR_ASSERT(ir, call);

        switch (call->Func()) {
            case core::BuiltinFn::kTextureStore:
            case core::BuiltinFn::kTextureLoad:
            case core::BuiltinFn::kTextureDimensions:
            case core::BuiltinFn::kTextureNumLayers:
            case core::BuiltinFn::kTextureNumLevels:
            case core::BuiltinFn::kTextureNumSamples: {
                // Each of these usages just require the texture so they can be replaced
                // immediately, there is no extra validation which needs to happen.

                auto* has_result = b.InstructionResult(ty.bool_());
                GenHasResource(has_result, binding_type, idx);

                ir::InstructionResult* res =
                    GenValidateAndGetFromResourceTable(has_result, binding_type, idx);
                call->SetOperand(usage.operand_index, res);
                break;
            }
            case core::BuiltinFn::kTextureGather:
            case core::BuiltinFn::kTextureGatherCompare:
            case core::BuiltinFn::kTextureSample:
            case core::BuiltinFn::kTextureSampleBias:
            case core::BuiltinFn::kTextureSampleCompare:
            case core::BuiltinFn::kTextureSampleCompareLevel:
            case core::BuiltinFn::kTextureSampleGrad:
            case core::BuiltinFn::kTextureSampleLevel:
            case core::BuiltinFn::kTextureSampleBaseClampToEdge: {
                // These calls are all combined with a sampler, this means we can't do the checks at
                // this point as the sampler may also be a getResource call. So, store the usage
                // away and continue.
                Info call_info{
                    .binding_type = binding_type,
                    .slot_idx = idx,
                    .operand_idx = usage.operand_index,
                };

                auto& info = sampled_call_replacements.GetOrAddZeroEntry(call);
                if (binding_type->Is<core::type::Texture>()) {
                    info.value.texture = call_info;
                } else {
                    info.value.sampler = call_info;
                }
                break;
            }
            default: {
                TINT_IR_UNREACHABLE(ir) << "unknown builtin function: " << call->Func();
            }
        }
    }

    // Get the type id from the metadata buffer
    core::ir::InstructionResult* GetTypeId(core::ir::Value* idx) {
        if (UseInterleavedMetadata()) {
            auto* meta_ptr = b.Access(ty.ptr<storage, vec2<u32>, read>(), storage_buffer, 1_u, idx);
            return b.LoadVectorElement(meta_ptr, 0_u)->Result();
        }
        auto* metadata_access = b.Access(ty.ptr<storage, u32, read>(), storage_buffer, 1_u, idx);
        return b.Load(metadata_access)->Result();
    }

    bool IsSampler(const core::type::Type* binding_type) const {
        auto res_type = core::type::TypeToResourceType(binding_type);
        return tint::IsSampler(res_type);
    }

    // Note, assumes it's called inside a builder append block.
    void GenHasResource(core::ir::InstructionResult* result,
                        const core::type::Type* binding_type,
                        core::ir::Value* idx) {
        // Get the table's API size, which is stored at index 0 in the metadata buffer
        auto* length = b.Access(ty.ptr<storage, u32, read>(), storage_buffer, 0_u);
        ir.SetName(length, "tint_storage_metadata_length");

        auto* len_check = b.LessThan(idx, b.Load(length));
        auto* has_check = b.If(len_check);
        has_check->SetResult(result);

        b.Append(has_check->False(), [&] { b.ExitIf(has_check, b.Constant(false)); });
        b.Append(has_check->True(), [&] {
            auto* metadata_val = GetTypeId(idx);

            ir::Value* type_id = nullptr;
            if (config->get_sampler_index_from_metadata && IsSampler(binding_type)) {
                // Type id is in lower 16 bits
                type_id = b.And(metadata_val, u32(0xFFFF));
            } else {
                type_id = metadata_val;
            }

            core::ir::Value* eq = nullptr;
            std::vector<ResourceType> conv = core::type::ConvertsFrom(binding_type);
            if (!conv.empty()) {
                auto* conv_ty = ty.vec(ty.u32(), static_cast<uint32_t>(conv.size()));
                auto* lhs = b.Construct(conv_ty, type_id);

                Vector<Value*, 4> vals;
                for (auto& r : conv) {
                    vals.Push(b.Value(u32(r)));
                }

                auto* rhs = b.Construct(conv_ty, vals);
                auto* cmp = b.Equal(lhs, rhs);
                eq = b.Call(ty.bool_(), core::BuiltinFn::kAny, cmp);
            } else {
                ResourceType resource_ty = core::type::TypeToResourceType(binding_type);
                eq = b.Equal(type_id, u32(resource_ty));
            }
            b.ExitIf(has_check, eq);
        });
    }

    // Note, assumes it's called inside a builder append block.
    ir::InstructionResult* GenValidateAndGetFromResourceTable(core::ir::Value* has_result,
                                                              const core::type::Type* binding_type,
                                                              core::ir::Value* idx) {
        auto* get_check = b.If(has_result);
        auto* res = b.InstructionResult(ty.u32());
        get_check->SetResult(res);
        ir.SetName(get_check, "item_idx");

        // Table lookup succeeded, use the input index
        b.Append(get_check->True(), [&] { b.ExitIf(get_check, idx); });

        // Table lookup failed, so get default resource located at the end of the table,
        // at API size + resource type index.
        //
        // For textures which can be filterable, the default will be the filterable variant.
        // Otherwise it will be unfilterable.
        b.Append(get_check->False(), [&] {
            ir::Value* r =
                GetDefaultIndexForResourceType(core::type::DefaultResourceTypeFor(binding_type));
            b.ExitIf(get_check, r);
        });

        return GenGetResource(res, binding_type)->Result();
    }

    // We have a bind-ful texture/sampler, get the ResourceKind the API reported
    ir::Value* GetBindfulKind(ir::CoreBuiltinCall* call, size_t idx) {
        auto* operand_inst_result = call->Operands()[idx]->As<core::ir::InstructionResult>();
        TINT_IR_ASSERT(ir, operand_inst_result);

        core::ir::Var* var = RootVarFor(operand_inst_result);
        TINT_IR_ASSERT(ir, var);

        auto iter = config->binding_to_resource_type.find(var->BindingPoint().value());
        TINT_IR_ASSERT(ir, iter != config->binding_to_resource_type.end());

        return b.Constant(u32(iter->second));
    }

    // Returns the root Var for `value` by walking up the chain of instructions, or nullptr if none
    // is found.
    Var* RootVarFor(Value* value) {
        Var* result = nullptr;
        while (value) {
            TINT_IR_ASSERT(ir, value->Alive());

            auto* res = value->As<core::ir::InstructionResult>();
            TINT_IR_ASSERT(ir, res);

            // value was emitted by an instruction
            ir::Instruction* inst = res->Instruction();
            value = tint::Switch(
                inst,
                [&](Load* l) {
                    auto* from = l->From()->As<core::ir::InstructionResult>();
                    TINT_IR_ASSERT(ir, from);

                    result = from->Instruction()->As<core::ir::Var>();  // Final var to return
                    TINT_IR_ASSERT(ir, result);

                    return nullptr;  // Returns from switch.
                },
                [&](Var* var) {
                    result = var;    // Final var to return
                    return nullptr;  // Returns from switch.
                },
                TINT_ICE_ON_NO_MATCH);
        }
        return result;
    }

    // We have a bind-less texture/sampler, we need to verify the ResourceKind matches what we need
    // and substitute in a default if needed.
    ir::Value* GetBindlessKind(ir::CoreBuiltinCall* call,
                               const Info& info,
                               bool is_sampler_comparison_call,
                               std::string_view name) {
        if (UseBranchlessFastPath()) {
            const bool want_kind = !is_sampler_comparison_call;
            BlockResourceKey key = MakeResourceKey(info.binding_type, info.slot_idx);
            if (auto cached = current_block_resource_cache.Get(key)) {
                if (cached->resource != nullptr && (!want_kind || cached->resource_kind != nullptr)) {
                    call->SetOperand(info.operand_idx, cached->resource);
                    return want_kind ? cached->resource_kind : nullptr;
                }
            }
            ir::Value* resource_kind = nullptr;
            b.InsertBefore(call, [&] {
                auto lookup =
                    EmitBranchlessLookup(info.binding_type, info.slot_idx, /*want_item_idx=*/true,
                                         /*want_kind=*/want_kind);
                resource_kind = lookup.resource_kind;
                if (resource_kind != nullptr) {
                    ir.SetName(resource_kind, name);
                }
                ir::InstructionResult* res =
                    GenGetResource(lookup.item_idx, info.binding_type)->Result();
                call->SetOperand(info.operand_idx, res);
                current_block_resource_cache.Replace(
                    key, CachedResourceLookup{.resource = res, .resource_kind = resource_kind});
            });
            return resource_kind;
        }

        ir::InstructionResult* resource_kind = nullptr;
        b.InsertBefore(call, [&] {
            // Determine if the slot kind matches the type in WGSL
            auto* has_result = b.InstructionResult(ty.bool_());
            ir.SetName(has_result, "has_resource");
            GenHasResource(has_result, info.binding_type, info.slot_idx);

            // If this isn't a comparison sampler then we need to get the default resource type. If
            // this is a comparison sampler, then we'll skip the texture/sampler combination checks
            // and we just need to know the resource table slot is valid.
            if (!is_sampler_comparison_call) {
                // Get the ResourceKind for the resource
                core::ir::If* if_ = b.If(has_result);
                resource_kind = b.InstructionResult(ty.u32());
                ir.SetName(resource_kind, "resource_kind");
                if_->SetResult(resource_kind);

                b.Append(if_->True(), [&] {  //
                    b.ExitIf(if_, GetTypeId(info.slot_idx));
                });
                b.Append(if_->False(), [&] {
                    ResourceType res_type = core::type::DefaultResourceTypeFor(info.binding_type);
                    b.ExitIf(if_, u32(res_type));
                });
                ir.SetName(resource_kind, name);
            }

            // Get the resource from the table and update the argument
            ir::InstructionResult* res =
                GenValidateAndGetFromResourceTable(has_result, info.binding_type, info.slot_idx);

            call->SetOperand(info.operand_idx, res);
        });
        return resource_kind;
    }

    ir::Value* GetKind(ir::CoreBuiltinCall* call,
                       const std::optional<Info>& opt,
                       bool is_sampler_comparison_call,
                       size_t idx,
                       std::string_view name) {
        core::ir::Value* kind = nullptr;
        if (opt.has_value()) {
            kind = GetBindlessKind(call, opt.value(), is_sampler_comparison_call, name);
        } else if (!is_sampler_comparison_call) {
            kind = GetBindfulKind(call, idx);
        }
        return kind;
    }

    // Returns a `true` constant if the texture is filterable
    ir::Value* ConstructTextureFilterableCheck(const core::type::Type* tex_ty,
                                               ir::Value* texture_kind) {
        const auto* samp_ty = tex_ty->As<core::type::SampledTexture>();
        // Only sampled texture types can be filterable
        if (!samp_ty) {
            return b.Constant(false);
        }
        // Only floating point sampled textures can be filterable
        if (samp_ty->Type()->IsAnyOf<core::type::I32, core::type::U32>()) {
            return b.Constant(false);
        }

        // The default resource type for all f32 sampled textures is `filterable`
        ResourceType res_type = core::type::DefaultResourceTypeFor(tex_ty);
        if (texture_kind->Is<ir::Constant>()) {
            auto val = texture_kind->As<ir::Constant>()->Value()->ValueAs<uint32_t>();
            return b.Constant(val == static_cast<uint32_t>(res_type));
        }
        return b.Equal(texture_kind, u32(res_type));
    }

    // Generates the code to access the item at `idx` from the resource table. Does not do any
    // validation of the types, just gets the resource. For samplers, will handle the
    // `get_sampler_index_from_metadata` flag.
    ir::Instruction* GenGetResource(ir::Value* idx, const core::type::Type* binding_type) {
        if (config->get_sampler_index_from_metadata && IsSampler(binding_type)) {
            // Get the sampler index from the metadata entry (high 16 bits)
            // TODO(crbug.com/503755700): Optimize to avoid loading twice from
            // storage_buffer[idx].
            auto* metadata_val = GetTypeId(idx);
            idx = b.ShiftRight(metadata_val, u32(16));
        }

        auto var = var_for_type.Get(binding_type);
        TINT_IR_ASSERT(ir, var);

        return helper->LoadResource(b, *var, idx, binding_type);
    }

    ir::Value* GetDefaultIndexForResourceType(ResourceType resource_type) {
        auto idx_iter = resource_type_to_default_idx.find(resource_type);
        TINT_IR_ASSERT(ir, idx_iter != resource_type_to_default_idx.end());

        // Get the table's API size, which is stored at index 0 in the metadata buffer
        auto* len_access = b.Access(ty.ptr<storage, u32, read>(), storage_buffer, 0_u);
        ir::Value* num_elements = b.Load(len_access)->Result();

        return b.Add(u32(idx_iter->second), num_elements);
    }

    void GenSampledGetResource(ir::CoreBuiltinCall* call, const CallArgs& args) {
        // we can get the texture, or the sampler, or both.
        TINT_IR_ASSERT(ir, args.texture.has_value() || args.sampler.has_value());

        bool is_sampler_comparison_call =
            call->Func() == core::BuiltinFn::kTextureSampleCompare ||
            call->Func() == core::BuiltinFn::kTextureSampleCompareLevel ||
            call->Func() == core::BuiltinFn::kTextureGatherCompare;
        const bool skip_combo_check = is_sampler_comparison_call || DisableRobustness();

        // Pre-calculate the operand indices. We know we have at least one of these, so if the
        // needed optional isn't set we can always use the other optional to calculate the index.
        size_t texture_operand_idx =
            args.texture.has_value() ? args.texture->operand_idx : args.sampler->operand_idx - 1;
        size_t sampler_operand_idx =
            args.sampler.has_value() ? args.sampler->operand_idx : args.texture->operand_idx + 1;

        core::ir::Value* texture_kind = GetKind(call, args.texture, skip_combo_check,
                                                texture_operand_idx, "texture_kind");
        core::ir::Value* sampler_kind = GetKind(call, args.sampler, skip_combo_check,
                                                sampler_operand_idx, "sampler_kind");

        // Only need to validate the texture/sampler if we aren't skipping combo checks.
        if (skip_combo_check) {
            return;
        }

        // If we know the sampler type at compile time, we can skip all the if checks below if
        // we know it isn't filtering.
        if (sampler_kind->Is<core::ir::Constant>() &&
            sampler_kind->As<core::ir::Constant>()->Value()->ValueAs<uint32_t>() ==
                static_cast<uint32_t>(ResourceType::kSampler_non_filtering)) {
            return;
        }

        ir::Value* tex = call->Args()[texture_operand_idx];

        // Validate that the sampler/texture pair work together
        b.InsertBefore(call, [&] {
            core::ir::Value* samp_res = nullptr;
            if (!sampler_kind->Is<core::ir::Constant>()) {
                // The sampler is bind-less so we need to lookup the kind

                ir::Value* tex_res = ConstructTextureFilterableCheck(tex->Type(), texture_kind);
                // If the texture filterable check returns constant true we can just return true as
                // both branches of the if will be the same
                if (tex_res->Is<ir::Constant>() &&
                    tex_res->As<ir::Constant>()->Value()->ValueAs<bool>() == true) {
                    samp_res = tex_res;
                } else if (UseBranchlessFastPath()) {
                    auto* not_filtering =
                        b.NotEqual(sampler_kind, u32(ResourceType::kSampler_filtering));
                    samp_res = b.Or(not_filtering, tex_res);
                    ir.SetName(samp_res, "texture_sampler_combo_valid");
                } else {
                    auto* sampler_compare =
                        b.Equal(sampler_kind, u32(ResourceType::kSampler_filtering));

                    // Returns `true` if  the texture/sampler combination is valid.
                    core::ir::If* samp_if = b.If(sampler_compare);
                    samp_res = b.InstructionResult(ty.bool_());
                    ir.SetName(samp_res, "texture_sampler_combo_valid");
                    samp_if->SetResult(samp_res->As<ir::InstructionResult>());

                    // If the sampler is filtering
                    b.Append(samp_if->True(), [&] { b.ExitIf(samp_if, tex_res); });

                    // Sampler != filtering, so texture_sampler_combo_valid is true
                    b.Append(samp_if->False(), [&] { b.ExitIf(samp_if, true); });
                }
            } else {
                // Sampler is bind-ful which means the sampler is `filtering` due to the early
                // return above.

                samp_res = ConstructTextureFilterableCheck(tex->Type(), texture_kind);
            }

            const core::type::Type* result_ty = call->Result()->Type();

            // If the samp_res is statically known we can just pick the right branch
            if (auto* res = samp_res->As<ir::Constant>()) {
                if (res->Value()->ValueAs<bool>() == false) {
                    call->Result()->ReplaceAllUsesWith(b.Zero(result_ty));
                    call->Destroy();
                }
                // In the case where it's true, we just leave the call alone
            } else {
                // Branch over if we can use the sampler or not, the `if` returns the result of the
                // `call` we're attempting to make
                core::ir::If* check = b.If(samp_res);
                check->SetResult(call->DetachResult());

                // Sampler and texture matched, just call
                b.Append(check->True(), [&] {
                    core::ir::Call* c = b.Call(result_ty, call->Func())->AsInstruction<Call>();
                    for (ir::Value* arg : call->Args()) {
                        c->AppendArg(arg);
                    }
                    b.ExitIf(check, c);
                });

                // Sampler and texture mismatch, return the 0 value
                b.Append(check->False(), [&] { b.ExitIf(check, b.Zero(result_ty)); });
                call->Destroy();
            }
        });
    }

    void InjectRootBlockEntries() {
        b.Append(ir.root_block, [&] {
            // Any needed vars to hold the resource table bindings (e.g. in SPIR-V this turns in a
            // var per type.)
            var_for_type = helper->GenerateVars(b, config->resource_table_binding,
                                                config->default_binding_type_order);

            // Create the metadata table for resource type information
            const core::type::Type* bindings_ty =
                UseInterleavedMetadata() ? static_cast<const core::type::Type*>(ty.array<vec2<u32>>())
                                         : static_cast<const core::type::Type*>(ty.array<u32>());
            auto* str = ty.Struct(ir.symbols.New("tint_resource_table_metadata_struct"),
                                  Vector<core::type::Manager::StructMemberDesc, 2>{
                                      {ir.symbols.New("array_length"), ty.u32()},
                                      {ir.symbols.New("bindings"), bindings_ty},
                                  });
            auto* sb_ty = ty.ptr(storage, str, read);

            storage_buffer = b.Var("tint_resource_table_metadata", sb_ty);
            storage_buffer->SetBindingPoint(config->storage_buffer_binding.group,
                                            config->storage_buffer_binding.binding);
        });
        TINT_IR_ASSERT(ir, storage_buffer != nullptr);
    }

    void CalculateDefaultBindingIndices() {
        for (size_t i = 0; i < config->default_binding_type_order.size(); ++i) {
            auto res_ty = static_cast<ResourceType>(config->default_binding_type_order[i]);
            resource_type_to_default_idx.insert({res_ty, static_cast<uint32_t>(i)});
        }
    }
};

}  // namespace

ResourceTableHelper::~ResourceTableHelper() = default;

Result<SuccessType> ResourceTable(core::ir::Module& ir,
                                  const std::optional<ResourceTableConfig>& config,
                                  ResourceTableHelper* helper) {
    AssertValid(ir, "before core.ResourceTable");

    return State{config, ir, helper}.Process();
}

Instruction* ResourceTableHelper::LoadResource(core::ir::Builder& b,
                                               core::ir::Instruction* from,
                                               core::ir::Value* idx,
                                               const core::type::Type* ty) const {
    auto* access = b.Access(b.ir.Types().ptr(handle, ty, read), from->Result(), idx);
    return b.Load(access);
}

}  // namespace tint::core::ir::transform
