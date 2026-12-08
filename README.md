<div align="center">

# Mental Imagery That Matters: Curing Latent Collapse in Multimodal Reasoning

[![Project Page](https://img.shields.io/badge/Project-Page-2b6cb0)](https://vision.cs.utexas.edu/projects/AnchorSim/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.10423-b31b1b)](https://arxiv.org/abs/2611.10423)
[![BibTeX](https://img.shields.io/badge/BibTeX-cite-6b7280)](#citation)

[Mi Luo](https://romyluo.com)<sup>1</sup>,
Rohan Dugad<sup>1</sup>,
[Zihui Xue](https://zihuixue.github.io/)<sup>1</sup>,
[Alex Dimakis](https://people.eecs.berkeley.edu/~alexdimakis/index.html)<sup>2,3</sup>,
[Kristen Grauman](https://www.cs.utexas.edu/~grauman/)<sup>1</sup>

<sup>1</sup>UT Austin &nbsp; <sup>2</sup>UC Berkeley &nbsp; <sup>3</sup>Bespoke Labs

**NeurIPS 2026**

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![pytorch](https://img.shields.io/badge/pytorch-2.5-ee4c2c)
![transformers](https://img.shields.io/badge/transformers-%E2%89%A54.49-yellow)
![license](https://img.shields.io/badge/license-MIT-green)

</div>

**TL;DR** Latent-reasoning MLLMs often ignore their own visual latents.
We diagnose this failure, **Mental Simulation Collapse (MSC)**, and cure it
with **AnchorSim** (Anchored Mental Simulation).

Latent multimodal reasoning interleaves text with continuous visual latent
blocks that are meant to act as an internal visual workspace. Do those
latents matter? A direct perturbation analysis says they often do not:
dropping, replacing or shuffling the generated visual latents barely moves
the model's final-answer probability, while the same perturbations to the
text reasoning are far more damaging. The model looks as if it reasons
visually but routes most answer-relevant computation through text. We trace
this to training objectives that align latents with helper-image embeddings
without ever requiring the decoder to rely on them. **AnchorSim** is a
contrastive distillation framework that trains models to make their
generated visual latents consequential. It improves performance across
visual reasoning benchmarks, and after training, perturbing the visual
latents meaningfully changes the model's predictions.

<p align="center">
  <img src="assets/figs/anchor_chunk_scatter.png" width="92%">
</p>
<p align="center"><sub>Each point is one trajectory: answer log-prob before (x) and after (y)
perturbing the vision channel (blue) or the text channel (purple). Points
below y = x mean the perturbation hurt.</sub></p>

## Highlights

- **Perturbation probes on the model's own reasoning.** We let the model
  answer, then rescore the teacher-forced log-prob of **its own answer**
  after perturbing either the visual latents it emitted or the reasoning
  text around them; a channel the answer depends on should lower that
  log-prob.
- **Model-internal, no retraining.** The probes work on the model's own
  greedy trajectories and need only forward passes.
- **Two channels, matched perturbations.** The same four operations
  (drop / cross-sample swap / shuffle / random) are applied to the vision
  channel and to the text channel of the same trajectories.
- **Hidden-state interventions.** The visual reasoning tokens share one
  input embedding across samples, so content swaps act on their
  hidden states: last-layer states are captured and injected at the input
  of a decoder layer through a forward pre-hook.
- **Two framings of "vision".** Pad tokens only, or the whole
  `<|anchor_start|> ... <|anchor_end|>` chunk, so the conclusions can be
  checked against where the vision/text boundary is drawn.
- **Template-aware text probes.** Text can be perturbed with the
  `<think>` / `<answer>` template held fixed, separating "the format broke"
  from "the words mattered".

## Diagnosing Mental Simulation Collapse

Example configuration: `Wakals/CoVT-7B-seg_depth_dino` (a Qwen2.5-VL
model that emits `<|sam_pad|>`, `<|depth_pad|>`, `<|dino_pad|>`,
`<|pidinet_pad|>` tokens inside `<|anchor_start|> ... <|anchor_end|>`
chunks) on 100 V*Bench questions, greedy decoding, accuracy 69%.
Numbers are the mean per-token log-prob of the model's own answer span;
the unperturbed reference is **−0.380**.

| Perturbation | Vision channel (anchor chunks) | Text channel (content, template fixed) |
|---|---|---|
| drop    | −0.473 | −0.588 |
| cross   | −0.413 | −0.707 |
| shuffle | −0.448 | −0.442 |

<p align="center">
  <img src="assets/figs/anchor_chunk_bar.png" width="70%">
</p>

Perturbing the reasoning text lowers the answer log-prob more than
perturbing the visual chunks for drop (−0.59 vs −0.47) and cross
(−0.71 vs −0.41); shuffle is about the same for both channels. When only
the pad tokens count as vision, no perturbation moves the score by more
than 0.02 (see [all probes](#results-for-every-probe)).

## How the probing eval works

```mermaid
flowchart LR
    D[("MCQ benchmark TSV")] --> C["Phase 1<br/>tools/capture.py<br/>greedy decode + capture<br/>pad hidden states"]
    C --> S[("capture store<br/>sample_*.pt")]
    S --> P1[anchor_chunk]
    S --> P2[vision_pad]
    S --> P3[text_segment]
    S --> P4[text_content]
    P1 & P2 & P3 & P4 --> O[("outputs/*.jsonl")]
    O --> T["tools/summarize.py<br/>tables"]
    O --> F["plotting/<br/>figures"]
```

1. **Capture (Phase 1).** Each question is answered once with greedy
   decoding. The trajectory, the image tensors, the pad-token blocks, the
   `<answer>X</answer>` span and the last-layer hidden states at every pad
   position are saved to a capture store.
2. **Score (Phase 2).** Each probe parses the stored trajectory into
   `prefix | text_0 | vision_0 | text_1 | ... | text_n | answer`, builds
   perturbed versions of one channel, and computes the teacher-forced mean
   log-prob of the unchanged answer tokens.
3. **Interventions.**
   - *drop* deletes the channel's tokens from the sequence;
   - *cross* takes the channel from a donor sample (the one 7 positions
     later in the store); vision content is swapped by injecting the
     donor's hidden states, text by substituting the donor's tokens;
   - *shuffle* permutes the channel's own pieces (derangements first);
   - *random* uses gaussian hidden states matched to the captured mean and
     std (vision) or random vocabulary tokens (text).

   Hidden states are injected at the input of decoder layer 0 by default,
   which is equivalent to overriding `inputs_embeds` at those positions. A
   `self_inject` condition (injecting a sample's own hidden states) checks
   the hook.

## Probes

| Probe | Vision channel | Text channel | Conditions |
|---|---|---|---|
| `anchor_chunk` (main) | whole `<\|anchor_start\|> ... <\|anchor_end\|>` chunks | everything else; `<think>`, `</think>`, `<answer>` fixed | drop, cross, shuffle (both channels) |
| `vision_pad` | runs of `<\|*_pad\|>` tokens | untouched | drop, cross, shuffle, random, self_inject |
| `text_segment` | untouched | whole segments between pad blocks, template included | drop, cross, shuffle |
| `text_content` | untouched | content tokens; template and anchor brackets fixed | drop, cross, shuffle, random |

## Results for every probe

Same 100 trajectories, mean per-token answer log-prob, reference −0.380.
Reproduce these tables with `python tools/summarize.py`.

| Probe | drop | cross | shuffle | random | self_inject |
|---|---|---|---|---|---|
| `anchor_chunk`, vision | −0.473 | −0.413 | −0.448 | | |
| `anchor_chunk`, text   | −0.588 | −0.707 | −0.442 | | |
| `vision_pad`           | −0.385 | −0.370 | −0.360 | −0.368 | −0.378 |
| `text_segment`         | −32.28 | −3.57  | −26.65 | | |
| `text_content`         | −0.588 | −0.707 | −0.436 | −2.484 | |

`text_segment` removes or swaps whole segments, `<think>` and `<answer>`
included, so most of its damage comes from breaking the output format;
`text_content` keeps the template in place and isolates the effect of the
words.

<table>
  <tr>
    <td><img src="assets/figs/pad_vs_text_content_bar.png"></td>
    <td><img src="assets/figs/pad_vs_text_segment_bar.png"></td>
  </tr>
  <tr>
    <td align="center"><sub>pad blocks vs text content (template fixed)</sub></td>
    <td align="center"><sub>pad blocks vs whole text segments</sub></td>
  </tr>
</table>

Per-sample scatters for these two comparisons are in
[`assets/figs/`](assets/figs).

## Installation

```bash
git clone https://github.com/luomi777/AnchorSim.git
cd AnchorSim
pip install -r requirements.txt        # or: pip install -e ".[plot]"
```

The reported runs used torch 2.5.1, a transformers 4.49.0.dev0 build and
qwen-vl-utils 0.0.10. Everything runs on a single GPU in bf16 with eager
attention (we used a GH200). Installing the package is optional: the
scripts in `tools/` and `plotting/` add the repository root to the path.

## Quick start

Run the whole probing eval (data download, capture, the four probes,
tables, figures):

```bash
N_SAMPLES=100 bash scripts/run_probing_eval.sh
```

## Step by step

```bash
# data: VLMEvalKit-format TSV, checked against its md5
bash scripts/download_data.sh                      # -> data/VStarBench.tsv

# Phase 1: trajectories + pad hidden states (~3.6 GB for 100 samples)
python tools/capture.py --n_samples 100            # -> outputs/capture_store/

# Phase 2: one probe at a time, or all of them
python tools/score.py --probe anchor_chunk         # -> outputs/anchor_chunk.jsonl
python tools/score.py --probe all
python tools/score.py --probe vision_pad --summarize_only

# tables and figures
python tools/summarize.py
bash scripts/make_figures.sh                       # -> assets/figs/
```

Useful options:

| Option | Where | Default |
|---|---|---|
| `--model_path` | capture, score | `Wakals/CoVT-7B-seg_depth_dino` |
| `--n_samples`, `--shuffle_seed`, `--category` | capture | 150, 0, all |
| `--max_new_tokens`, `--min_pixels`, `--max_pixels` | capture | 128, 256·28², 2048·28² |
| `--n_perms` | score | 3 (draws per shuffle / text-random condition) |
| `--inject_layer`, `--no_random` | score (`vision_pad`) | 0, off |

Default paths can be overridden with `ANCHORSIM_DATA_TSV`,
`ANCHORSIM_OUTPUT_DIR`, `ANCHORSIM_STORE_DIR` and `ANCHORSIM_FIG_DIR`
(see [`anchorsim/paths.py`](anchorsim/paths.py)).

## Repository layout

```
anchorsim/                    the probing eval package
├── paths.py                  default data / output / figure locations
├── model.py                  model loading, special tokens
├── data.py                   MCQ TSV loading, prompt, model inputs
├── layout.py                 trajectory parsing: pad blocks, anchor chunks,
│                             answer span, rebuild after perturbation
├── intervention.py           hidden-state capture, injection hook,
│                             teacher-forced answer log-prob
├── perturbations.py          drop / cross / shuffle / random primitives
├── store.py                  capture store I/O, summaries
├── capture.py                Phase 1
└── probes/                   Phase 2
    ├── anchor_chunk.py       main probe (anchor chunks vs text content)
    ├── vision_pad.py         pad blocks only
    ├── text_segment.py       whole text segments
    ├── text_content.py       text content, template fixed
    └── runner.py             shared scoring loop
tools/                        command-line entry points
├── capture.py                Phase 1
├── score.py                  Phase 2, --probe {anchor_chunk,vision_pad,text_segment,text_content,all}
└── summarize.py              result tables
plotting/                     one script per figure, plus shared helpers
scripts/                      download_data.sh, run_probing_eval.sh, make_figures.sh
assets/figs/                  figures from the reported run (PNG + PDF)
```

## Output format

Each line of `outputs/<probe>.jsonl` is one sample, e.g. for `anchor_chunk`:

```json
{"index": 1, "n_vision_blocks": 2, "n_text_segments": 3, "n_answer_tokens": 1,
 "trajectory_len": 2083, "answer_text": "B", "category": "direct_attributes",
 "gt_answer": "C", "lp_full": -0.474, "vis_ablated": -0.474, "vis_cross": -0.448,
 "vis_shuffled": -0.432, "txt_drop": -0.484, "txt_cross": -0.474,
 "txt_shuf": -0.549, "donor_index": 12}
```
<sub>(first record of the reported `anchor_chunk` run, values rounded)</sub>

All `lp_*` / `vis_*` / `txt_*` values are mean per-token log-probs of the
answer span. Shuffle conditions average over up to `--n_perms`
permutations and text-random conditions over `--n_perms` draws; the
`vision_pad` random condition is a single draw. A condition is absent when
it does not apply (e.g. shuffle with a single block). Field names per probe are listed in each module's `KEYS`.

## Notes

- The checkpoint is loaded as a plain `Qwen2_5_VLForConditionalGeneration`,
  the same way the model's own VLMEvalKit evaluation loads it.
  Transformers warns that the SAM / depth / DINO cross-attention and
  projection weights are unused; that warning is expected.
- The injection hook reads `hidden_states` from the decoder layer's
  positional arguments (the convention in transformers 4.49) and falls back
  to the keyword argument used by later releases.
- Scored results and the capture store are not checked in; the figures in
  `assets/figs/` were produced from the reported run.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{luo2026anchorsim,
  title     = {Mental Imagery That Matters: Curing Latent Collapse in Multimodal Reasoning},
  author    = {Luo, Mi and Dugad, Rohan and Xue, Zihui and Dimakis, Alex and Grauman, Kristen},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
