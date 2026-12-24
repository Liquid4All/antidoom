# Audio antidoom: cutting repetition loops in an LFM2.5-Audio model

An LFM2.5-Audio voice model can fall into a repetition loop on an open request (a song, a story, "one more") and keep speaking the same lines for up to ~100 s. Audio antidoom trains that out with FTPO (final-token preference optimization): the model answers spoken loop-prone requests, each reply that loops gives one pair (the token that starts the repeat as `rejected`, its top-logprob alternatives as `chosen`), and a LoRA trained on the pairs is merged back into the model.

| model | loop rate on its bench, before → after | regression eval, before → after |
| --- | --- | --- |
| Japanese smart home (`sm-jp-0928b` step 9000) | 5.76% → 0.10% | 4.732 → 4.722 |
| English car (dc3 step 4000) | 5.73% → 0.60% | 4.728 → 4.754 |
| English smart home (dm3 step 12000) | 2.06% → 0.15% | 4.727 → 4.735 |

These runs mined and benched with four tool rounds per turn, and mined with wrapped tool results and greedy audio. The protocol below differs, so compare a new model only with its own baseline.

Nothing in the recipe is specific to a domain or a language. A new model needs only its own prompt pool, its checkpoint and its shipped GGUF.

## Inputs

| input | what it is |
| --- | --- |
| HF checkpoint | the LFM2.5-Audio checkpoint the shipped GGUF was converted from; mining and training run on it |
| shipped GGUF dir | the deployed main / `mmproj-*` / `vocoder-*` / `tokenizer-*` GGUFs (a local dir, or an HF repo for `bench.sh`'s `REPO`) |
| domain corpus | the model's training conversations, in its language; the prompt pool is built from it |

## Rollout protocol

Mining, training and the bench run a conversation by one set of rules, `AudioProtocol` (`src/antidoom/audio_protocol.py`). The config's `audio_protocol` section sets it, every pair is saved with it, and the trainer rebuilds a pair's context from it. The assistant-data-gen loop eval states the same version, tool format and tool rounds in its presets.

| setting | value | meaning |
| --- | --- | --- |
| `version` | 4 | the rules themselves; rises when they change |
| `tool_format` | `plain` | a tool result is sent as its JSON; `wrapped` puts it between `<\|tool_response_start\|>` and `<\|tool_response_end\|>`. Use the format the checkpoint was trained on; for the bench, `TOOL_FORMAT` |
| `max_tool_rounds` | 8 | a turn ends right after this many tool results, and the conversation with it |
| `audio_temperature`, `audio_top_k` | 0.8, 4 | how audio frames are sampled, as `llama-liquid-audio-server` samples them |

User audio is resampled to 16 kHz, and a clip shorter than 320 samples (20 ms) is padded to that, so short fillers are kept. Only the text is explored: mining samples it at temperature 0.1, while the deployed engine decodes it greedily.

## Setup (AMD MI325X)

- Every script runs on one 8-GPU node; submit it with `lcctl job submit`. Mining and training run inside `vllm/vllm-openai-rocm:v0.33.0-rocm72` (`IMAGE`) with this checkout installed `--no-deps` and `liquid-audio==1.3.0` (`LIQUID_AUDIO`, a pip spec or a local path).
- The container bind-mounts `MOUNT` (default `/home/shared_tw`) at the same path: this checkout, the checkpoints and every work dir must be under it.
- `LLAMA_CPP`: a [Liquid4All/llama.cpp](https://github.com/Liquid4All/llama.cpp) checkout (commit `4399f48` was used) built with HIP into `build-rocm/`, giving `llama-liquid-audio-server`; `convert_hf_to_gguf.py` and `gguf-py` come from the same checkout.
- `CAUSAL_CONV1D_WHEEL`: build once with `WHEEL_DIR=<dir> scripts/audio/build_causal_conv1d.sh`; the training image has no ROCm build of it.

## Steps

### 1. Build the prompt pools

[assistant-data-gen](https://github.com/Liquid4All/assistant-data-gen)'s `loop_prompt_pool` postprocess pass (Liquid4All/assistant-data-gen#757) writes loop-prone requests (song, story, game, dialog, explain) in the corpus users' voices and sets each in a corpus conversation (five shapes: base, long profile, long utterance, long conversation, all long; a `callee` share of each opens on a callee event taken from the corpus). A new domain needs three presets, copied from `domains/denso_a2a_jp_toyota/{car,smarthome}/presets/postprocess/`:

- `loop_prompt_pool__en_eval`: the selection pool, ~600 rows, from row groups the training pool never reads. Checkpoints are compared on it. Run it first.
- `loop_prompt_pool__en_test`: the final-test pool, from other row groups again. Only the chosen checkpoint is run on it, once.
- `loop_prompt_pool__en`: the training pool, ~50,000 rows. It drops requests that repeat a held-out line and rows whose user a held-out pool uses.

Output: each run's `accepted/` parquets (`conversation_id`, `family`, `shape`, `system`, `callee`, `user_turns`, and the TTS input). `callee` lists the system messages the platform sends before the first user turn; they are not voiced, and mining, training and the bench put them after the system prompt and let the model answer each before the first user turn. A pool without the column runs as one with none.

### 2. Voice the user turns

Run the TTS data operation on each pool: `audio_etl_denso_en_vocalize` (English) or `laij_jp_audio_tts_translated_vocalize` (Japanese). Only user turns are voiced; the model speaks its own replies during mining. Output: parquets with `text_chat` and `audio_chat`. `build_bench.py` maps each voiced row back to its pool row by `conversation_id`, or, for the English operation, which drops that column, by the `Conversation <id>.` the English pool writes into the system turn. Every pool row must come back once, with exactly its user turns, in order, and audio for each. A conversation that does not is left out whole and listed in `quarantine.jsonl`; the held-out bench allows none, and mining at most `MAX_QUARANTINED` (1%) of the pool. An unknown or repeated id always fails.

### 3. Baseline loop bench (go / no-go)

```bash
LLAMA_CPP=... BENCH=<work>/bench MODEL=<work>/models/base REPO=<shipped GGUF HF repo> TAG=base \
  VOICED=<voiced selection pool> POOL=<selection pool accepted/> scripts/audio/bench.sh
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
- A job fails when any of its mining processes does or when a conversation failed. Submit it again: it keeps what finished and runs the rest.
- Output: `<WORK>/mined-t0.1[-rest]/part<k>/`, with `ftpo_pairs-*.jsonl`, `generations-*.jsonl` and `identity-*.json` per process. Aim for at least 5,000 pairs (Japanese: 257,383 rollouts → 8,264 pairs). Read a sample before training: `rejected_decoded` should be the first token of a repeat, in the `repetition.snippet` of a reply that really loops.

The text/audio interleave (6/9 for the Japanese model, 6/12 for the English ones) is read from the checkpoint; there is nothing to set.

### 5. Train

```bash
MODEL=<HF checkpoint> MINED="<WORK>/mined-t0.1*/part*" OUT=<work>/ftpo \
  CAUSAL_CONV1D_WHEEL=<wheel> scripts/audio/train.sh
```

`antidoom.collect_audio_pairs` first writes `OUT/pairs` from the `MINED` directories. It stops on a missing shard, an unfinished or failed conversation, a pair no finished generation confirms, a held-out run (`audio_mine --split heldout`), or directories mined with different weights, config, protocol or temperature. Check that its `runs` lists every part.

`antidoom.audio_ftpo_train` rebuilds each pair's context as it was mined (user audio, earlier passes, the interleaved prefix) and applies FTPO to the text logits at the rejected position. LoRA adapts only the language backbone; the audio encoder and heads stay frozen. Output: `OUT/steps/step_<n>` (a full merged checkpoint every `SAVE_EVERY` steps, default 10), `OUT/adapter` and `OUT/merged` (the last step), `OUT/train_log.jsonl`, `OUT/train_summary.json`.

The recipe (`configs/audio_amd.yaml`, `train`):

| setting | value |
| --- | --- |
| learning rate | 1.2e-5, linear, warmup 10% |
| LoRA | r 512, alpha 128, no dropout, on `q_proj k_proj v_proj out_proj in_proj w1 w2 w3` |
| batch | 2 pairs × 8 accumulation steps, spread over 8 GPUs (accumulation steps must divide by the GPU count) |
| data | at most 12,000 pairs, 1 epoch; rejected 0.3 / chosen 0.5 regularisation |
| loss | `lambda_mse` 0.4, `lambda_mse_target` 0.05, `tau_mse_target` 0.5, `clip_epsilon_logits` 2.0 |
| early stop | when `chosen_win` (share of chosen tokens whose logit beats the rejected one) reaches 0.35; `EXTRA="--no-early-stopping --max-steps <n>"` trains past it |

Check `train_summary.json` for few `empty_steps`.

`chosen_win` shows how far training has moved, not which checkpoint is best: the best one can come before or after the threshold, and a later one can loop less because it no longer does what was asked (an offer to tell the story instead of the story). Choose in this order:

1. Convert the snapshots around the threshold (step 6) and bench each on the selection pool (step 7).
2. Run the domain eval on those with a low loop rate (step 8), and read their replies to story, song and dialog requests: each must give what was asked for.
3. Fix the chosen step, then bench it once on the final-test pool. Do not choose again on that result.

### 6. Convert to GGUF

```bash
LLAMA_CPP=... HF=<work>/ftpo/steps/step_<n> SHIPPED=<work>/models/base OUT=<work>/models/ftpo \
  LANGUAGES=<ja | en> scripts/audio/to_gguf.sh
```

The main GGUF is converted from `HF` and stamped with the shipped main GGUF's metadata the converter does not write: `funcforge.*` and `tokenizer.chat_template` (a shipped GGUF may carry a revised template its HF checkpoint lacks). `general.languages` is `LANGUAGES`, what the model is delivered for, since the shipped file may list more. The `compare` line after it should list no other key-value difference; most tensors differ, as they should. mmproj, vocoder and tokenizer are the shipped files, symlinked. `MAIN` names the shipped main file (default `LFM2.5-Audio-1.5B-F16.gguf`).

`Q8=1` adds a Q8_0 main, converted straight from the checkpoint, which must be BF16 or FP32 (the trainer writes BF16). It never goes through an FP16 file: that would round the weights once more, and the Denso delivery forbids it.

Each main file is then checked with its companions: tensor precision, languages, chat template, one mmproj, vocoder and tokenizer, and the vocoder's text/audio interleave against the checkpoint's. A Q8 bundle with a companion stored at FP16 fails; name others with `COMPANIONS`. `bundle-<precision>.json` records the files' digests and precisions. The check cannot tell which checkpoint a companion file was converted from: compare its digest with the delivered one.

### 7. Bench the result

Step 3 again on the same `BENCH`, with `MODEL=<work>/models/ftpo TAG=ftpo` (no `REPO`). The bench and its augmented audio are reused, so the two runs see the same inputs. The loop rate should fall well below the baseline on every condition, including the three not trained on.

### 8. Regression eval

Run the domain's regular eval (the same eval set and judge that scored the shipped model) on the base and the merged checkpoint. The score should hold within noise (the table above: ±0.03 on a 5-point scale). Also listen to a sample of spoken replies from the step-7 bench (`SAVE_AUDIO_DIR=<dir>` keeps them).

## Files

| file | role |
| --- | --- |
| `src/antidoom/audio_protocol.py` | the rollout protocol, user audio preparation and run identity |
| `src/antidoom/audio_mine.py` | rollouts and pair mining (one GPU per process) |
| `src/antidoom/collect_audio_pairs.py` | finished mining runs → the trainer's input |
| `src/antidoom/audio_ftpo_train.py` | FTPO LoRA training, snapshots and merge (torchrun) |
| `configs/audio_amd.yaml` | mining sampling and detector, and the training recipe |
| `scripts/audio/mine.sh`, `train.sh`, `to_gguf.sh`, `bench.sh` | steps 4, 5, 6 and 3/7 |
| `scripts/audio/build_bench.py` | voiced rows → `bench_text.jsonl` + `user_audio/` |
| `scripts/audio/augment.py`, `gtm_user_audio.py` | sound conditions; `gtm_user_audio.py` is a copy of audio-etl's user-audio augmentation |
| `scripts/audio/replay_srv.py`, `loopscore.py` | bench replay against the server and its loop detector |
| `scripts/audio/gguf_main.py` | GGUF metadata `stamp` and `compare`, and the bundle check |
