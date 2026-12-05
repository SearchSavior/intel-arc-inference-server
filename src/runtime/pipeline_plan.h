#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/memory_plan.h"

// pipeline parallel decode across two B70s: the split and the per-device
// memory plan, as device-free arithmetic - the planner half, beside
// runtime/memory_plan.h and over the same size functions (runtime/buffer_sizes.h), so
// tests/runtime/pipeline_plan_test.cc runs on any host.
//
// **The split comes from the descriptor.** Layers [0, s) run on device 0 with the
// embedding; layers [s, layers) on device 1 with the final norm, lm_head and the argmax.
// Which layers are GDN and which FA, and every byte, are ModelDesc's - so Qwen3.8 (64
// layers) and Ornith (40) split without code changes.
//
// **`--pipeline-split auto` balances BYTES, not layers** (and vLLM's
// PP = 2 lesson on these cards: an even layer split leaves the lm_head card heavier, and
// the smaller remainder sets the KV both cards can hold). The bytes are everything the
// device will hold at the session's max_len: its weights, the RoPE table, its layers' KV
// and GDN state, the decode scratch, the hand-off buffers.
namespace runtime {

// --- the hand-off -------------------------------------------------

// Device 0's list ends with a device-to-device copy of the residual into device 1's landing
// buffer and a barrier signalling a cross-device event; device 1's list starts by waiting on
// it and copying the landing buffer into its own scratch. (The peer-write hand-off, pp_send /
// pp_recv, measured no faster - 0.9963x, 2026-11-13 - and was removed.)

// --- the stages --------------------------------------------------------------------------

inline constexpr uint32_t kPpDevices = 2;   // two devices are built and gated

// The layers one device runs, and where its GDN / FA layers sit in the model's per-kind
// order (the index the persistent state is sliced by: GDN 0..gdn_layers-1, FA
// 0..fa_layers-1). A stage's state holds exactly its own layers, kind-major as the
// single-card buffers are, so stage 0's slices followed by stage 1's ARE the single-card
// layout - which is what makes save_state / save_kv identical across --parallel 1 and 2.
struct PpStage {
  uint32_t first = 0, last = 0;      // layers [first, last)
  uint32_t gdn_first = 0, gdn = 0;   // its GDN layers: [gdn_first, gdn_first + gdn)
  uint32_t fa_first = 0, fa = 0;     // its FA layers:  [fa_first, fa_first + fa)
  uint32_t layers() const { return last - first; }
  bool has_embed() const { return first == 0; }
  bool has_head(const model::ModelDesc& d) const { return last == d.layers; }
};
PpStage pp_stage(const model::ModelDesc& d, uint32_t first, uint32_t last);
// Throws std::invalid_argument unless 1 <= split <= layers - 1 and each device holds at least
// one GDN and one FA layer (its state is one allocation of each kind, sliced per layer).
void require_split(const model::ModelDesc& d, uint32_t split);
std::array<PpStage, kPpDevices> pp_stages(const model::ModelDesc& d, uint32_t split);

// The launches of a stage's decode list (the hand-off's copies are none): stage 0 is
// embed_gather, its layers, and layer s's prep_res_fold (the cut: the fold needs no weight, so device 0 runs it and hands off the
// folded residual and its sums - 10.9 KB on Qwen3.8 instead of 90 KB of split-K partials);
// stage 1 is its layers less that fold, and the 5 head launches. The two add up to
// runtime::decode_launches(d) (capture.cc asserts it at every stage capture).
size_t pp_stage_launches(const model::ModelDesc& d, const PpStage& st);

// --- the bytes ---------------------------------------------------------------------------

// The loaded weights' device bytes by where they go.
struct PpWeights {
  std::vector<size_t> layer;   // per layer: its linears, small blocks, MoE blocks
  size_t embed = 0;            // device 0: embed_tokens
  size_t head = 0;             // the last device: lm_head and the final norm
  // the MTP head's weights (its linears, norms, FA block, a MoE head's experts) on
  // the last device.
  // Not in total() or stage(): pp_plan adds them (and the replicated embedding) under
  // PpExtras::mtp, so every plan without them is unchanged.
  size_t mtp = 0;
  size_t total() const;
  // A stage's share: its layers, and the embedding / head when it holds them.
  size_t stage(const model::ModelDesc& d, const PpStage& st) const;
};
// From the descriptor, in the device forms loader::load allocates (int4 layout 0: GPTQ
// words + f16 scales; layout 1: 136-word tiles with inline scales; bf16 a||b padded to
// 128 columns; the small blocks of loader/small_layout.h; a MoE layer's blocks of
// loader/moe_layout.h; lm_head in `lm_head`'s form). Qwen3.8 with its bf16 head sums to
// the measured load, 18,082,777,088 B. The CLI plans from the LOADED model's allocations
// instead (runtime::pp_weights(const loader::LoadedModel&), pipeline_place.h) - exact for
// whatever the checkpoint shipped.
PpWeights pp_weights(const model::ModelDesc& d, model::WeightKind lm_head);

// The hand-off buffers (runtime::PipelineLink). One landing allocation on device 1 that only
// device 0 writes: the residual rows (kM x hidden bf16), then on their own page the norm
// sums (norm_sumsq's size).
inline constexpr size_t kPpPage = 4096;
inline constexpr size_t kPpLandingAlign = 65536;
struct PpLandingLayout {
  size_t resid_bytes = 0;   // kM rows x hidden bf16 - the allocation; a step moves M rows
  size_t sumsq_bytes = 0;   // DecodeScratch::norm_sumsq's size
  size_t sumsq_off = 0;     // page-aligned, after the rows
  size_t total = 0;
};
PpLandingLayout pp_landing_layout(const model::ModelDesc& d);
// the same layout from the two regions' sizes alone - the form a model without a
// ModelDesc (Kolibri-1, its own engine) builds its hand-off with. The ModelDesc form above is
// this one at (kM rows x hidden bf16, norm_sumsq's size), byte for byte.
PpLandingLayout pp_landing_layout(size_t resid_bytes, size_t sumsq_bytes);
// Device d's hand-off bytes: device 0 none, device 1 the landing.
size_t pp_link_bytes(const model::ModelDesc& d, uint32_t device);

// One device's plan, in memory_line()'s five components: model = its weights + the RoPE
// table (both devices hold one: every FA layer's attn_prep reads it); kv = its FA layers'
// K and V; decode_state = control + its GDN state + conv ring + the decode scratch (each
// device has the whole DecodeScratch: the lists are per device and scratch is per list) +
// the hand-off buffers. No MTP.
//
// with a prefill path (`pf.prefill`): each device also holds a whole
// PrefillScratch (eager, and the l0 backend's slab) in prefill_scratch, its own Int8State
// on l0-int8 (the scratch for the model's widest h8 K, and the column scales of ITS layers'
// linears only) in int8, and the prefill hand-off (runtime/pipeline_prefill_plan.h:
// pp_prefill_link_bytes - device 1's two landing slots) in decode_state, as `prefill_link`.
// The block-end shadows a prefix cache's hook needs are not planned (b70-serve's pipeline does not plan them).
// `pp_no_prefill()` (the default everywhere) is decode-only plan, unchanged.
inline PrefillPath pp_no_prefill() {
  PrefillPath p;
  p.prefill = false;
  return p;
}
//
// (`PpExtras`, b70-serve --parallel pp and MTP across the split; the overloads below take
// it, the ones without are PpExtras{} and unchanged):
//   mtp   the MTP head on the last device: its weights (PpWeights::mtp) and
//         a REPLICA of the embedding (as the pipeline-parallel placement anticipated:
//         the drafts and the head's KV fill gather embed rows of ids produced on device 1) in
//         `model`; MtpBuffers (its control, the verify slots of ITS GDN layers, the head's KV
//         layer, hh / dh, the draft logits) in decode_state. On device 0 only the verify slots of its own GDN layers
//         (pp_gdn_spec_bytes) in decode_state. With a prefill path, device 1 also holds the
//         head's prefill hidden rows and two head Control blocks (decode_state) and, on
//         l0-int8, the L0 slab step_mtp_kv's bf16 linears walk (prefill_scratch).
//   hook  a block hook on the prefill (b70-serve's prefix cache): each device's two
//         block-end shadows of its GDN state and conv ring (and device 1's two of the head's
//         hidden row with mtp), in prefill_scratch where PipelineEngine::memory_use counts them.
//   drafter  (`--spec dflash --parallel pp`; not with mtp - one proposer) a DFlash drafter on the last
//         device beside lm_head: its weights and buffers (DrafterPlan, in `drafter`) and the embedding
//         replica (in `model`) the draft list gathers; on EACH device the verify slots of its own GDN layers
//         for TapVerifyDims::kSlots (pp_gdn_spec_bytes(d, gdn, 8), decode_state); with a prefill path, the
//         last device's two tap stagings (one per chunk in flight, prefill_scratch).
struct PpExtras {
  bool mtp = false;
  bool hook = false;
  DrafterPlan drafter;             // on() = a DFlash drafter on the last device
};
struct PpDevicePlan : MemoryComponents {
  PpStage stage;
  size_t weights = 0, rope = 0, link = 0, prefill_link = 0;
  // terms, each already inside one of the five components (0 without them).
  size_t embed_replica = 0, mtp_weights = 0;     // in model
  size_t mtp_buffers = 0, mtp_prefill = 0;       // in decode_state
  size_t shadows = 0;                            // in prefill_scratch
  // terms (a drafter): its verify slots (decode_state), its prefill tap stagings (prefill_scratch);
  // its weights and buffers are MemoryComponents::drafter, the replica embed_replica.
  size_t drafter_slots = 0, drafter_taps = 0;
};
struct PpPlan {
  uint32_t max_len = 0, split = 0;
  KvCache kv_cache = KvCache::Bf16;
  PrefillPath prefill = pp_no_prefill();
  PpExtras extras;
  std::array<PpDevicePlan, kPpDevices> dev{};
  size_t max_total() const;
};
PpPlan pp_plan(const model::ModelDesc& d, uint32_t split, uint32_t max_len, const PpWeights& w,
               KvCache kv = default_kv_cache(), const PrefillPath& pf = pp_no_prefill(), const PpExtras& x = {});

// one device's MTP verify slots - gdn_step_slots' `state_spec` for the device's
// `stage_gdn` GDN layers. The binary bakes one slot's stride as the WHOLE model's
// (SPEC_SLOT_STRIDE = gdn_layers x one layer's state), and the stage binds its own slice g at
// `base + g x layer` like every stage buffer, so slots 1 and 2 span the model's stride and
// slot 3 only the stage's: (kSlots - 2) x gdn_state + stage_gdn x layer. No new binary; the
// gaps cost (kSlots - 2) x (gdn_layers - stage_gdn) layers' state (Qwen3.8 at the even
// split: 0.151 GB a card - a stage-stride variant would save it, a measured decision).
// `slots` = the verify lists' slot count (MtpDims::kSlots = 4 for MTP, TapVerifyDims::kSlots = 8 for a
// drafter - the gdn_step_slots_M<M>_N<slots> binaries): (slots - 2) whole slots + the stage's share of the last.
size_t pp_gdn_spec_bytes(const model::ModelDesc& d, uint32_t stage_gdn, uint32_t slots = MtpDims::kSlots);
// a stage's own allocation beside its PersistentBuffers / DecodeScratch / MtpBuffers (PipelineEngine::Stage):
// device 0's MTP verify slots or either device's drafter slots, pp_gdn_spec_bytes; and PipelineLink's landing on
// device 1 (pp_landing_layout's total), which device 0's step writes and device 1's reads.
struct StageSizes {
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::GdnSpec}]] size_t gdn_spec = 0;
};
struct LinkSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("read only in the step device 0 filled it")]]
  size_t landing = 0;
};
static_assert(gs::sizes_problem<StageSizes, EngineSnap>().empty(), gs::sizes_problem<StageSizes, EngineSnap>());
static_assert(gs::sizes_problem<LinkSizes, EngineSnap>().empty(), gs::sizes_problem<LinkSizes, EngineSnap>());
// The head's prefill state on the last device: the hidden rows step_mtp_kv
// writes (mtp_prefill_hidden_bytes) and its two Control blocks (one per chunk in flight).
size_t pp_mtp_prefill_bytes(const model::ModelDesc& d, uint32_t chunk_cap);
// The launches of a stage's MTP verify list at any M: the stage's decode list (the rows are
// in the variants, not the count) and, on the last device, the head's 10-launch KV fill -
// the two add up to runtime::verify_launches(d) (capture.cc asserts it at every capture).
size_t pp_stage_verify_launches(const model::ModelDesc& d, const PpStage& st);

// KV snapshot over two devices in the ONE-CARD host order (Engine's
// kv_runs): per tensor (K, then V) every main layer's rows - device 0's FA layers, then
// device 1's, which is the model's FA order - then the MTP head's layer when `head` is set
// (its KvLayout on the last device), then at int8 every layer's scales the same way. Each
// run is one contiguous device range: `device`, the allocation (`tensor` 0 = K / 1 = V,
// `head` = MtpBuffers' kv_k / kv_v rather than the stage's), its byte offset and length. So
// a snapshot moves between --parallel 1 and --parallel pp byte for byte, MTP included.
struct PpKvRun {
  uint32_t device = 0, tensor = 0;
  bool head = false;
  size_t offset = 0, bytes = 0;
};
std::vector<PpKvRun> pp_kv_runs(const std::array<KvLayout, kPpDevices>& stage, const KvLayout* head,
                                uint32_t begin, uint32_t end);

// The descriptor-free core of the balance: `layer_bytes[l]` is everything layer l puts on
// its device (weights + its state at the session's length), `dev0_fixed` / `dev1_fixed`
// what each device holds whatever the split (the embedding, the head, the scratch). The
// split in [1, n - 1] whose heavier side is smallest, ties to the more even, then the
// smaller s. pp_auto_split adds the Qwen-family constraint (a GDN and an FA layer per
// device).
struct PpBalance {
  uint32_t split = 0;
  size_t dev0 = 0, dev1 = 0;
};
PpBalance pp_balance(const std::vector<size_t>& layer_bytes, size_t dev0_fixed, size_t dev1_fixed);

// `--pipeline-split auto` at an explicit max_len: the split whose heavier device holds the
// fewest bytes; ties go to the smaller difference between the two, then to the smaller s.
uint32_t pp_auto_split(const model::ModelDesc& d, const PpWeights& w, uint32_t max_len,
                       KvCache kv = default_kv_cache(), const PrefillPath& pf = pp_no_prefill(),
                       const PpExtras& x = {});

// `--max-len auto` under a split: the largest multiple of kMaxLenQuantum up to `cap` whose
// plan + `reserve` fits EACH device (the min over the devices); 0 when not even
// min(kMinAutoMaxLen, cap) fits. Throws std::invalid_argument when cap < one quantum.
uint32_t pp_max_len_that_fits(const model::ModelDesc& d, uint32_t split, const PpWeights& w,
                              const std::array<size_t, kPpDevices>& device_bytes,
                              size_t reserve, uint32_t cap, KvCache kv = default_kv_cache(),
                              const PrefillPath& pf = pp_no_prefill(), const PpExtras& x = {});

// The prefill chunk cap at an explicit max_len and split: 4096 rows (PrefillScratchDims::kCMax) when both devices'
// plans hold its scratch, else 2048 (kCDefault); `pf.chunk_cap` is not read. --max-len auto plans its context at 4096
// instead (b70-serve's pp). Only Qwen3.8 takes it: a MoE model's pp keeps 2048 (Ornith's pp is not timed at 4096).
uint32_t pp_chunk_cap_that_fits(const model::ModelDesc& d, uint32_t split, uint32_t max_len, const PpWeights& w,
                                const std::array<size_t, kPpDevices>& device_bytes, size_t reserve, KvCache kv,
                                const PrefillPath& pf, const PpExtras& x = {});

// Both auto: the split whose min-over-devices max_len is the largest, ties broken as
// pp_auto_split breaks them at that length. {0, 0} when no split fits min(4096, cap).
struct PpChoice {
  uint32_t split = 0, max_len = 0;
};
PpChoice pp_auto_split_and_len(const model::ModelDesc& d, const PpWeights& w,
                               const std::array<size_t, kPpDevices>& device_bytes,
                               size_t reserve, uint32_t cap, KvCache kv = default_kv_cache(),
                               const PrefillPath& pf = pp_no_prefill(), const PpExtras& x = {});

// "pipeline plan at max_len N, split s (layers [0, s) | [s, L)):" and one memory_line()-style
// line per device ("device 0: model ... total ... of ...; + reserve").
std::string pp_describe(const PpPlan& p, const std::array<size_t, kPpDevices>& device_bytes,
                        size_t reserve);

}  // namespace runtime
