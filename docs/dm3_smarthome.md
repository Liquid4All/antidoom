# DM3 smarthome audio antidoom

The DM3 operations adapt PR #3 through the DC3 audio implementation at
`0a9aa7c1686d2e739a8d35de009cefcbcaec06b8`. Registered operations pin full commits;
the branch head also contains native delivery checks that are independent of the mining recipe.

| Contract | English | Japanese |
| --- | --- | --- |
| Approved HF base | `fea532ff-22ca-475d-a307-8fa58a47f2e7`, step 9000 | `93fb70e5-c8ad-44aa-b318-dd348da12b44`, step 13000 |
| Project | `denso-a2a-smarthome-en-toyota` | `denso-a2a-smarthome-jp-toyota` |
| Text/audio cadence | 6:12, first text run 6 | 6:9, first text run 6 |
| Playback policy | Generate the two constant lead frames, retain them in history, crop 3840 samples once from 24 kHz playback | No lead frames or playback crop |
| USER TTS | Qualified Zonos2, frozen 106-voice USER bank, retry-retain policy | Qualified OmniVoice, frozen 1270-voice USER bank, single pass |
| Tool frame | Plain JSON in a ChatML tool turn | Plain JSON in a ChatML tool turn |

The approved English HF template contains inherited tool-response wrappers that are absent from
its actual SFT token rows. Run `dm3-antidoom-prepare-english-base` first. It removes only those
template markers, updates the tokenizer's template, and verifies every other asset and weight
hash. Its registered derivative is `8abab6c6-433c-4db8-8d00-4bc9287dcbfb`. The English demo's
step-6000 checkpoint is a different model and is not a substitute. Japanese retains its own
tokenizer and template.

## Data and training

1. `dm3-antidoom-split-english` and `dm3-antidoom-split-japanese` build one joint bilingual
   ancestry/profile graph from current English main, English top-up and Japanese merged corpora.
   Both operations see all three sources, but emit only their language's train/selection/test rows.
   Audit shared IDs and connected source families across both outputs.
2. The companion `assistant-data-gen` branch `codex/dm3-bilingual-antidoom-pools` supplies six
   smarthome pool presets: 50,000 training, 300 selection and 300 final-test conversations per
   language. Five prompt shapes and incoming events are retained. Generate selection and test
   first; training excludes both held-out request pools. Audit conversation, source and request
   overlap before synthesis.
3. `dm3-antidoom-voice-plan` preserves complete system/event context separately from USER-only
   native TTS manifests. `dm3-antidoom-audio-assemble` requires exact ordered text and clip coverage.
   The English quarantine variant accepts only the native engine's proven three-attempt zero-output
   ledger and quarantines the whole conversation. It does not reject nonempty clips on ASR score.
4. `dm3-antidoom-conditions` assigns two of clean/aug/slow/phone/reverb per training conversation.
   Held-out conversations receive all eight conditions, adding hard/babble/far. REST uses the three
   complementary training conditions; choose complete conversations with
   `dm3-antidoom-select-rest-budget` when a top-up is needed.
5. Mine with `dm3-antidoom-rollout-2nodes` at text temperature 0.1, three workers per GPU and 4096
   steps per pass. Audio sampling is temperature 0.8/top-k 4, eight tool rounds, protocol v3.
   `dm3-antidoom-collect-pairs` combines complete, nonoverlapping phases with matching model,
   protocol and sampling identities; `dm3-antidoom-collect-one-phase` accepts the first phase
   when no top-up is needed. Both exclude and record preferences whose context reaches eight
   tool results in any single turn, including earlier turns. Aim for roughly 5000 raw preferences;
   inspect the retained distribution after balancing.
6. `dm3-antidoom-ftpo` trains only the language backbone: BF16, LR 1.2e-5, LoRA r512/alpha128,
   effective global batch 16, one epoch, cap 12,000 examples, save every five optimizer steps,
   no chosen-win early stopping. Observe finite updates and one successful periodic export in
   the first full eight-GPU run before launching the other language.

Training disables `model.conformer.sync_max_audio_length` so frozen audio prefills allocate
caches locally. Independent FTPO ranks can issue different numbers of prefills; a hidden encoder
collective would conflict with gradient synchronization. Before full training, run
`dm3-antidoom-qualify-independent-encoder` on each model and its collected preferences. Its
eight-rank check requires exact global/local-cache embedding equality, no hidden prefill
collectives, an intentional overlength skip, an uneven final batch, finite BF16 exports and
final/last-step equality. Derived boundary fixtures are implementation checks only.

Qualification checks exact replay, actual template token prefixes, finite gradients, unchanged
frozen audio/state/assets, exact independently materialized BF16 tensors and strict reload logits.
Live adapter versus rounded BF16 drift is reported separately. Periodic export must not mutate
the live training model.

## Evaluation and native artifacts

Use text temperature zero for selection and final-test loop replays. Preserve complete coverage,
inference failures, detected loops, tool/speech budgets, empty speech, lengths, condition, prompt
shape, request-family and incoming-event cohorts. Synthetic tool replies are canned; this benchmark
does not establish tool semantics or full native numerical parity. Its PyTorch RNG differs from
the native runtime's seed-zero sampler. HF v3 permits a ninth decision after eight tool results,
while the native demo stops immediately after result eight. Keep boundary outcomes visible and
exclude preferences beyond that boundary at collection.

Select periodic checkpoints with the selection pool and the existing pinned 1850-case r130
regression evaluations, using local Gemma simulator/judge models. Fix candidate IDs before running
fresh matched base/candidate final-test arms. Loop targets and a 0.03/5 main-score change trigger
investigation; they are not automatic release decisions.

Convert F16 and Q8 controls directly from HF with `ggml-quantizer` commit
`3554bb04329fe5ca6cadfd6e308a711df7a3643a`. Convert all four audio components; quantizing only
the backbone of an existing GGUF bundle is a different control. Explicitly stamp vocoder cadence
and, for English, `interleave_policy=str:fixed-6-12@1+const-lead@1;k=2`. Verify the actual GGUF
fields, template and release-130 catalog hash against the qualified demo.

`dm3-antidoom-native-build` consumes a checksummed source bundle of demo commit
`ffc643fe83e7d2cc35c49bec1ee39f2152fd2b4c` with llama.cpp
`cfd980c5354a873318984e8694b3e695da197742`. The isolated HIP build uses GCC13 for C++23.
`dm3-antidoom-native-smoke` retains playback WAVs from the production Model decoder on five frozen
selection shapes. Its harness is limited to the first USER turn and four canned tool rounds;
it does not test the full demo, incoming events, resident multi-turn history or an independent
frame-exact crop oracle. `dm3-antidoom-native-speech-score` adds offline Granite ASR diagnostics
against emitted spoken text, without trimming the playback WAV or adding a quality gate.

Keep active and pending allocations across mining, training, evaluation, canaries and native checks
at or below 32 GPUs on deadline QoS. Record every stage in its language's Psyduck session and leave
unrelated chats' allocations untouched.
