# Audio antidoom: cutting repetition loops in an LFM2.5-Audio model

An LFM2.5-Audio voice model can fall into a repetition loop on an open request (a song, a story, "one more") and keep speaking the same lines for up to ~100 s. Audio antidoom trains that out with FTPO (final-token preference optimization): the model answers spoken loop-prone requests, each reply that loops gives one pair (the token that starts the repeat as `rejected`, its top-logprob alternatives as `chosen`), and a LoRA trained on the pairs is merged back into the model.

| model | loop rate on its bench, before → after | regression eval, before → after |
| --- | --- | --- |
| Japanese smart home (`sm-jp-0928b` step 9000) | 5.76% → 0.10% | 4.732 → 4.722 |
| English car (dc3 step 4000) | 5.73% → 0.60% | 4.728 → 4.754 |
| English smart home (dm3 step 12000) | 2.06% → 0.15% | 4.727 → 4.735 |

Mining and FTPO start from the model's HF checkpoint and its domain prompt pool. Deployment loop
measurements also require the shipped GGUF runtime and assets.

## DC3 BF16 workflow

The DC3 workflow uses the registered operations in `dittopilot/data_operation.toml` and
`dittopilot/model_operation.toml`. It starts from the selected English step7000 and Japanese
step8000 HF checkpoints and delivers merged BF16 HF checkpoints. Its loop measurements use HF
rollouts; they do not measure a packaged Orin deployment. The GGUF steps below belong to the
deployment workflow.

Before FTPO, `dc3-antidoom-prepare-native-template` copies the approved weights and attaches the
verified language-specific native template from `dittopilot/templates/` to both HF template fields.
English supplies missing spoken-history markers; Japanese expects caller-supplied markers and has
a distinct BOS rule. Keep the supplied system text and leave the Japanese tools/catalog branch
inactive. Preparation verifies every other asset byte-for-byte and records its hashes. Mining's
explicit ChatState framing bypasses the stale source HF template, so weights-identical preparation
does not require re-mining.

1. Split the native text corpora by connected source/profile families before generating synthetic
   pools. Link Japanese translations to their English anchors. Generate separate training,
   selection and final-test pools, then audit source IDs and request text for overlap.
2. Create USER-only manifests with `dc3-antidoom-voice-plan`. English uses the qualified Zonos2
   speaker table and lossless engine-bounded text chunks; assembly joins raw PCM in order.
   Japanese uses the qualified OmniVoice USER references and native long-input splitting.
   System prompts and incoming vehicle events remain text.
3. Reconcile exact IDs, text and audio coverage. The English native quarantine operation accepts
   only a documented unavailable clip after three deterministic zero-code readings. It preserves
   the original evidence and quarantines the entire conversation. Valid scored short fillers remain
   in the pool. AudioProtocol v3 resamples to16kHz and right-pads nonempty input to two mel hops
   (320 samples), matching the native frontend; mining and FTPO replay share this preparation.
4. Use `dc3-antidoom-conditions` in `train` mode for two deterministic conditions per conversation,
   `rest` for the complementary three, and `heldout` for all eight. Eight CPU workers preserve the
   serial implementation's exact WAV bytes and ordered metadata. Keep selection/test audio frozen.
5. Run `dc3-antidoom-rollout` or its two-node variant at text temperature0.1 for mining. Three
   independent workers share each GPU. Use temperature0 for held-out comparisons. The checkpoint
   supplies the cadence: English6/12 with two normally generated lead frames retained in history;
   Japanese6/9 without lead frames. Both use plain JSON tool-role results. The HF surrogate permits
   eight tool-result rounds and a ninth decision; native DC3 stops immediately after result eight.
   Audio sampling is0.8/top-k4; only codebook0 can sample audio EOS.
6. If complementary mining is needed, `dc3-antidoom-collect-pairs` combines the two completed phases.
   It requires matching weights, protocol, config and sampling, training-only rows, disjoint
   preference keys, and a matching committed generation for every pair. It excludes preferences
   whose context reaches eight tool-result passes in any single turn, including earlier turns,
   and records every excluded key plus raw/retained counts. Inspect actual repeated text and
   rejected/chosen tokens before training. Size any REST top-up from the completed first-pass yield;
   `dc3-antidoom-select-rest-budget` retains complete three-condition conversations across all strata.
7. Run `dc3-antidoom-ftpo` with frequent `save_every` checkpoints. This operation disables the
   frozen Conformer encoder's `sync_max_audio_length` before any prefill: ranks process different
   numbers of contexts, so encoder cache collectives would conflict with gradient collectives.
   Qualify each language with `dc3-antidoom-qualify-independent-encoder` before full training. It
   checks exact embeddings across cache capacities, absence of hidden prefill collectives, and a
   real eight-rank update with an overlength skip and uneven final batch. This setting does not
   affect mining workers, which have no distributed process group.
   The trainer disables the chosen-win early stop and trains the configured epoch budget. Intermediate saves merge LoRA
   into a separate CPU state without mutating the active adapter. Periodic and final saves use the
   same FP32-delta/BF16-rounding calculation. Compare the final tensors with the last periodic save.
   All saves retain the prepared processor assets and interleave policy; the encoder and audio
   heads remain frozen. BF16 describes the main model; native external codec assets retain F32.
8. Select checkpoints on the frozen selection pool. Compare loops, failures, tool/speech budget
   exhaustion, missing speech and framing-stripped empty speech; a silent model is not a successful
   loop fix. Count every case reaching result eight as a native-budget failure even if the HF
   surrogate continues successfully. Report those counts separately from HF loop rates. Exclude the
   union of either arm's boundary keys from the paired below-boundary comparison. Run the selected model
   through its existing language-specific DC3 main eval and
   investigate regressions. Keep final-test quality results unread until the candidates are fixed,
   then run fresh base and selected-candidate arms with identical code, protocol and worker layout
   on the frozen final-test inputs. Full-rollout bitwise determinism is not established.

Every operation runs through `dittopilot` inside an `lcctl` job with model/dataset lineage. Derive
resources with validation, retain the exact pinned commands, and count actual allocations across
all simultaneous stages against the experiment GPU budget. Main evals use their proven resource
envelope and inference environment rather than an untested declaration default.

## Inputs

| input | what it is |
| --- | --- |
| HF checkpoint | the LFM2.5-Audio checkpoint the shipped GGUF was converted from; mining and training run on it |
| shipped GGUF dir | the deployed main / `mmproj-*` / `vocoder-*` / `tokenizer-*` GGUFs (a local dir, or an HF repo for `bench.sh`'s `REPO`) |
| domain corpus | the model's training conversations, in its language; the prompt pool is built from it |

## Setup (AMD MI325X)

- `mine.sh`, `train.sh` and `bench.sh` use one8-GPU node; the registered DC3 rollout also supports two nodes. Submit through `lcctl job new --submit`. Mining and training run inside `vllm/vllm-openai-rocm:v0.33.0-rocm72` (`IMAGE`) with this checkout installed `--no-deps` and `liquid-audio==1.3.0` (`LIQUID_AUDIO`, a pip spec or a local path).
- The container bind-mounts `MOUNT` (default `/home/shared_tw`) and this checkout at their original paths. Keep the checkpoints and work directories under `MOUNT`.
- `LLAMA_CPP`: a [Liquid4All/llama.cpp](https://github.com/Liquid4All/llama.cpp) checkout (commit `4399f48` was used) built with HIP into `build-rocm/`, giving `llama-liquid-audio-server` and `llama-quantize`; `convert_hf_to_gguf.py` and `gguf-py` come from the same checkout.
- `CAUSAL_CONV1D_WHEEL`: build once with `WHEEL_DIR=<dir> scripts/audio/build_causal_conv1d.sh`; the training image has no ROCm build of it.

## Steps

### 1. Build the prompt pools

[assistant-data-gen](https://github.com/Liquid4All/assistant-data-gen)'s `loop_prompt_pool` postprocess pass (Liquid4All/assistant-data-gen#757) writes loop-prone requests (song, story, game, dialog, explain) in the corpus users' voices and sets each in a corpus conversation (five shapes: base, long profile, long utterance, long conversation, all long; a `callee` share of each opens on a callee event taken from the corpus). A new domain needs two presets, copied from `domains/denso_a2a_jp_toyota/{car,smarthome}/presets/postprocess/`:

- `loop_prompt_pool__en_eval`: the held-out pool, ~600 rows, from row groups the training pool never reads. Run it first.
- `loop_prompt_pool__en`: the training pool, ~50,000 rows. It drops requests that repeat a held-out line and rows whose user the held-out pool uses.

Output: each run's `accepted/` parquets (`conversation_id`, `family`, `shape`, `system`, `callee`, `user_turns`, and the TTS input). `callee` lists the system messages the platform sends before the first user turn; they are not voiced, and mining, training and the bench put them after the system prompt and let the model answer each before the first user turn. A pool without the column runs as one with none.

### 2. Voice the user turns

Run the TTS data operation on each pool: `audio_etl_denso_en_vocalize` (English) or `laij_jp_audio_tts_translated_vocalize` (Japanese). Only user turns are voiced; the model speaks its own replies during mining. Output: parquets with `text_chat` and `audio_chat`. `build_bench.py` maps each voiced row back to its pool row by `conversation_id`, or, for the English operation, which drops that column, by the `Conversation <id>.` the English pool writes into the system turn. It fails when more than 1% of rows do not map.

### 3. Baseline loop bench (go / no-go)

```bash
LLAMA_CPP=... BENCH=<work>/bench MODEL=<work>/models/base REPO=<shipped GGUF HF repo> TAG=base \
  VOICED=<voiced held-out pool> POOL=<held-out pool accepted/> scripts/audio/bench.sh
```

Every held-out conversation is replayed under all 8 sound conditions (`clean`, `aug`, `hard`, `reverb`, `babble`, `slow`, `phone`, `far`; see `augment.py`) through 8 `llama-liquid-audio-server`s, each pass as the voice runtime runs it: a text decision pass, tool calls answered `[{"status": "ok"}]`, then the speech pass. A conversation stops at its first looping reply. The last line prints the loop rate over (conversation, condition) rows. Below ~1%, there is little to train out: stop and report.

### 4. Mine pairs

One job per part, `PARTS` jobs in parallel:

```bash
VOICED=<voiced training pool> POOL=<training pool accepted/> WORK=<work>/pool \
  scripts/audio/mine.sh <HF checkpoint> <part> <PARTS> 3 0.1
```

- The first job maps the voiced rows to the pool and splits the audio into parts; the others wait for it.
- Each job gives each conversation 2 of 5 sound conditions (`clean`, `aug`, `slow`, `phone`, `reverb`) and mines them with 3 processes per GPU at temperature 0.1. `hard`, `babble` and `far` stay out of training so the bench also measures unseen conditions.
- `REST=1` runs the same part on the other 3 conditions: a second pass when the first yields too few pairs.
- Output: `<WORK>/mined-t0.1[-rest]/part<k>/ftpo_pairs-*.jsonl`. Aim for at least 5,000 pairs (Japanese: 257,383 rollouts → 8,264 pairs). Read a sample before training: `rejected_decoded` should be the first token of a repeat, in the `repetition.snippet` of a reply that really loops.

The text/audio interleave (6/9 for the Japanese model, 6/12 for the English ones) is read from the checkpoint; there is nothing to set.

### 5. Train

```bash
MODEL=<HF checkpoint> PAIRS="<WORK>/mined-t0.1*/part*/ftpo_pairs-*.jsonl" OUT=<work>/ftpo \
  CAUSAL_CONV1D_WHEEL=<wheel> scripts/audio/train.sh
```

`antidoom.audio_ftpo_train` rebuilds each pair's context as it was mined (user audio, earlier passes, the interleaved prefix) and applies FTPO to the text logits at the rejected position. LoRA adapts only the language backbone; the audio encoder and heads stay frozen. Output: `OUT/adapter`, `OUT/merged` (full HF checkpoint), `OUT/train_log.jsonl`, `OUT/train_summary.json`.

The recipe (`configs/audio_amd.yaml`, `train`):

| setting | value |
| --- | --- |
| learning rate | 1.2e-5, linear, warmup 10% |
| LoRA | r 512, alpha 128, no dropout, on `q_proj k_proj v_proj out_proj in_proj w1 w2 w3` |
| batch | 2 pairs × 8 accumulation steps, spread over 8 GPUs (accumulation steps must divide by the GPU count) |
| data | at most 12,000 pairs, 1 epoch; rejected 0.3 / chosen 0.5 regularisation |
| loss | `lambda_mse` 0.4, `lambda_mse_target` 0.05, `tau_mse_target` 0.5, `clip_epsilon_logits` 2.0 |
| early stop | when `chosen_win` (share of chosen tokens whose logit beats the rejected one) reaches 0.35 |

Check `train_summary.json`: `early_stopped` true and few `empty_steps`.

### 6. Convert to GGUF

```bash
LLAMA_CPP=... HF=<work>/ftpo/merged SHIPPED=<work>/models/base OUT=<work>/models/ftpo scripts/audio/to_gguf.sh
```

The main GGUF is converted from `merged` and stamped with the shipped main GGUF's metadata the converter does not write: `funcforge.*`, `general.languages` and `tokenizer.chat_template` (a shipped GGUF may carry a revised template its HF checkpoint lacks). The `compare` line after it should list no key-value differences; most tensors differ, as they should. mmproj, vocoder and tokenizer are the shipped files, symlinked. `MAIN` names the shipped main file (default `LFM2.5-Audio-1.5B-F16.gguf`); `Q8=1` adds a Q8_0 main.

### 7. Bench the result

Step 3 again on the same `BENCH`, with `MODEL=<work>/models/ftpo TAG=ftpo` (no `REPO`). The bench and its augmented audio are reused, so the two runs see the same inputs. The loop rate should fall well below the baseline on every condition, including the three not trained on.

### 8. Regression eval

Run the domain's regular eval (the same eval set and judge that scored the shipped model) on the base and the merged checkpoint. The score should hold within noise (the table above: ±0.03 on a 5-point scale). Also listen to a sample of spoken replies from the step-7 bench (`SAVE_AUDIO_DIR=<dir>` keeps them).

## Files

| file | role |
| --- | --- |
| `src/antidoom/audio_mine.py` | rollouts and pair mining (one GPU per process) |
| `src/antidoom/audio_ftpo_train.py` | FTPO LoRA training and merge (torchrun) |
| `configs/audio_amd.yaml` | mining sampling and detector, and the training recipe |
| `scripts/audio/mine.sh`, `train.sh`, `to_gguf.sh`, `bench.sh` | steps 4, 5, 6 and 3/7 |
| `scripts/audio/build_bench.py` | voiced rows → `bench_text.jsonl` + `user_audio/` |
| `scripts/audio/augment.py`, `gtm_user_audio.py` | sound conditions; `gtm_user_audio.py` is a copy of audio-etl's user-audio augmentation |
| `scripts/audio/replay_srv.py`, `loopscore.py` | bench replay against the server and its loop detector |
| `scripts/audio/gguf_main.py` | GGUF metadata `stamp` and `compare` |
