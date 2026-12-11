# BepiPred3_Custom

An optimized build of **BepiPred-3.0** (DTU Health Tech) as used by
[EpiBuilder](https://github.com/labioinfoufsc/EpiBuilder), packaged with Docker.

Same predictions as the original — **same command-line interface**, plus four
new optional flags. On the *Borrelia burgdorferi* reference proteome
(1273 proteins, 374,142 residues) the optimized version ran **2.19x faster**,
used **3.7x less RAM** and **stopped writing 39 GB to disk**, with numerical
deviation on the order of 10⁻⁶ and **zero** changes in epitope classification.

> ⚠️ This version **has not been measured on a GPU**. See [GPU status](#gpu-status).

---

## Contents

- [What changed](#what-changed)
- [Compatibility](#compatibility)
- [Building the Docker image](#building-the-docker-image)
- [Usage](#usage)
- [Parameters](#parameters)
- [Measured results](#measured-results)
- [GPU status](#gpu-status)
- [Reproducing the benchmark](#reproducing-the-benchmark)
- [Known limitations](#known-limitations)
- [Code provenance](#code-provenance)
- [License and citation](#license-and-citation)

---

## What changed

### 1. The ESM-2 encoder never reached the GPU — the central bug

In the original, the `esm2_t33_650M_UR50D` model was loaded and put into
`eval()`, but **never received `.to(device)`**, and `batch_tokens` stayed on the
CPU. The 650 M-parameter transformer always ran on the CPU, **even with
`--gpus all`**. The only thing that went to the GPU was the FFNN classifier,
which is the trivial part of the cost.

```python
# before
model.eval()                                    # and nothing else

# now
model = model.to(device=self.device, dtype=self.dtype)
self.encoder_device = self.device
self.encoder_dtype  = self.dtype
```

### 2. Token-budget batching instead of a fixed sequence count

The original grouped 10 sequences per batch, in FASTA order. Since attention is
O(L²) in the **padded** length, mixing one 1800 aa protein with nine 150 aa ones
makes the whole batch cost as much as ten 1800 aa sequences.

Sequences are now sorted by length and grouped under a token ceiling. Measured
padding waste dropped from **2.30x to 1.10x**.

### 3. Embeddings no longer go to disk

The original wrote one `.pt` file per protein into `/esm_encodings` and read it
back immediately. Worse, it saved a tensor **view**:

```python
esm_representation = token_representations[i, 1 : tokens_len - 1]  # a view
torch.save(esm_representation, enc_path)   # serializes the ENTIRE storage
```

`torch.save` writes the full underlying storage, not the slice. Each file
therefore carried the whole padded batch tensor. The result: **39.42 GB** written
where the actual embeddings would occupy 1.92 GB — a 20x amplification, and the
cause of the 22 GB RAM peak (page cache). Embeddings are now consumed in memory
and discarded; nothing is written unless you ask for `-keep_encodings`.

This matters at scale: for a proteome like *Leishmania* (8045 proteins, 5.1 M aa)
the old path would write on the order of **500 GB** — into `/esm_encodings`,
which is the container's write layer, not a mounted volume.

### 4. The 5 ensemble models are loaded once

The five folds were deserialized from disk **inside the per-sequence loop**:
1273 proteins × 5 models = 6365 `torch.load` calls. They are now loaded once.

### 5. Two-phase execution plan with OOM fallback

Sequences above a VRAM-derived length threshold are set aside and run on the CPU
after the GPU finishes the rest; the encoder moves to the CPU **exactly once**.
If a batch exceeds VRAM, it is retried one sequence at a time, and any sequence
that still does not fit is deferred to the CPU phase. The goal is to never abort
with an OOM on a small card.

### 6. Mixed precision and TF32

`-precision auto` uses bf16 where the card supports it, otherwise fp16. **The
BepiPred classifier always runs in fp32** — only the encoder changes precision.
TF32 is enabled for matmul and cuDNN.

### 7. CSV writing and top-N selection

CSV generation is now streamed, with one `.cpu().numpy()` per protein instead of
per-residue CUDA indexing. Top-20% candidate selection became `argsort` + `set`
in place of an O(L²) list lookup.

### 8. FASTA reading

`seq += line` in a loop (O(L²) from reallocation) became list accumulation plus
`"".join`. Amino-acid validation became a set operation.

---

## Compatibility

**No existing parameter changed its name, its `dest` or its default.** Every
command line that worked before still works, and the command EpiBuilder already
emits today runs unchanged — no Java-side modification required.

Two observable behavior changes, for the record:

| | before | now |
|---|---|---|
| `-batch_size` | grouped N sequences per batch | **accepted but inert** — batching is governed by `-token_budget`. Kept so existing callers don't break |
| `-esm_dir` | always populated with `.pt` files | accepted and honored, but only written with `-keep_encodings` |

Nothing in EpiBuilder reads those `.pt` files back — they were written and never
consumed externally.

---

## Building the Docker image

```bash
git clone https://github.com/biosteamifsc/BepiPred3_Custom.git
cd BepiPred3_Custom
docker build -t bepipred3-custom:latest .
```

The image starts from `nvidia/cuda:12.3.2-runtime-ubuntu22.04`, installs
`torch==2.2.2` and `fair-esm==1.0.3`, and downloads the ESM-2 weights
(`esm2_t33_650M_UR50D`, ~2.5 GB) into `/models` at build time — the container
needs no network at runtime. Expect ~2.6 GB of downloads and a build of several
minutes.

**To use it inside EpiBuilder:** the Java side hardcodes the image name
`bioinfoufsc/bepipred3` (see `BepiPred3Docker.java`). Retag it:

```bash
docker tag bepipred3-custom:latest bioinfoufsc/bepipred3:latest
```

---

## Usage

```bash
docker run --rm \
  -v "$PWD":/data \
  bepipred3-custom:latest \
  python3 -u /bepipred3_custom.py -i /data/example.fasta -o /data/results
```

With a GPU:

```bash
docker run --rm --gpus all \
  -v "$PWD":/data \
  bepipred3-custom:latest \
  python3 -u /bepipred3_custom.py -i /data/example.fasta -o /data/results
```

`ENTRYPOINT` is intentionally empty, so the command must be explicit — this is
how EpiBuilder invokes it.

The output is `raw_output.csv` in `-o`: one row per residue, with the ensemble
score, the rolling average, and the top-N% candidate marking.

---

## Parameters

### Original (unchanged)

| flag | default | description |
|---|---|---|
| `-i` | required | input FASTA |
| `-o` | required | output directory |
| `-add_seq_len` | false | use the model that includes sequence length |
| `-esm_dir` | `./esm_encodings` | embedding destination (only with `-keep_encodings`) |
| `-top` | 0.2 | fraction of residues marked as candidates |
| `-rolling_window_size` | 9 | rolling-average window over the scores |
| `-batch_size` | 10 | **inert**; kept for compatibility |

### New

| flag | default | description |
|---|---|---|
| `-token_budget N` | VRAM-derived | maximum residues per ESM-2 batch |
| `-precision {auto,fp32,fp16,bf16}` | `auto` | encoder precision (GPU only). The classifier is always fp32 |
| `-cpu` | off | force CPU even when a GPU is visible |
| `-keep_encodings` | off | also write the embeddings to `-esm_dir` |

The `-token_budget` default is chosen from total VRAM:

| VRAM | token_budget | max length on GPU |
|---|---|---|
| < 4 GB | 1024 | 768 |
| 4–10 GB | 4096 | 2048 |
| 10–24 GB | 8192 | 4096 |
| ≥ 24 GB | 16384 | 8192 |

If free VRAM cannot hold the weights, execution falls back entirely to the CPU.

---

## Measured results

*Borrelia burgdorferi* reference proteome (UniProt UP000001807), 1273 proteins /
374,142 aa. **Both runs on CPU in fp32**, same host (16 cores), identical
containers, with only the two `.py` files swapped via bind mount.

| metric | original | optimized | gain |
|---|---|---|---|
| wall time | 5645 s (1 h 34) | **2572 s (43 min)** | **2.19x** |
| CPU time | 54,723 s | 29,007 s | 1.89x |
| average cores | 9.7 | 11.3 | better parallelism |
| peak RAM | **22.23 GB** | **5.96 GB** | 3.7x less |
| peak `/esm_encodings` | **39.42 GB** | **0** | eliminated |
| residues in output | 374,141 | 374,141 | identical |

### Numerical equivalence — all 374,142 residues

```
score         max|Δ| = 3.65e-06   mean|Δ| = 3.79e-08   r = 1.00000000
linear score  max|Δ| = 1.81e-06   mean|Δ| = 1.98e-08   r = 1.00000000

residues changing class at threshold 0.1512:   0  (0.0000%)
per-protein Jaccard of the top 20%:  mean 1.0000   min 1.0000   1273/1273 identical
```

The deviation sits at floating-point noise level (summation order within
batches), no residue changes classification, and the top-20% selection is
identical across every protein.

The gain held at three scales: **2.30x** (100 proteins), **2.31x** (300) and
**2.19x** (1273).

Raw data in [`benchmark/results/`](benchmark/results/).

---

## GPU status

**There is no GPU measurement at all.** The 2.19x above is **entirely
algorithmic, on CPU**.

What was observed during development, on an NVIDIA MX570 (2 GB, 30 W cap): the
encoder in fp16 on the GPU was roughly **3x** faster than on the CPU,
reproducibly. That number comes from a small laptop card with most long
sequences falling back to the CPU phase for lack of VRAM — it is not indicative
of what a datacenter card would do.

The GPU case of the full benchmark did not run: the host's CUDA driver entered an
invalid state (`CUDA unknown error`), and the script recorded that rather than
producing a bad number.

As a consequence, **the two-phase plan and the OOM fallback described in item 5
have not been validated on GPU hardware.** That is the only part of these changes
without end-to-end validation. Anyone running on a GPU should treat them as
untested.

---

## Reproducing the benchmark

```bash
docker build -t bepipred3-custom:latest .
./benchmark/scripts/run_full_proteome.sh
```

The script runs both cases in sequence on the same base container, swapping only
the two `.py` files via bind mount — so the image, the weights and the library
versions are bit-for-bit identical across runs. The new version comes from the
repository root, the old one from `benchmark/scripts/old/`. The script:

- samples memory and CPU every 5 s by reading the **host cgroup**, at zero cost
  to the container;
- measures `/esm_encodings` with `docker exec du` only every 60 s, so the old run
  is not unfairly penalized;
- tests the GPU before attempting the optional GPU case;
- runs the numerical comparison at the end.

Environment variables: `BP3_IMAGE`, `BP3_FASTA`, `BP3_BENCH_OUT`.

Per-case output: `raw_output.csv`, `run.log`, `metrics.txt`, `stats.tsv`
(time series), `container_id`.

The FASTA used is in [`benchmark/input/`](benchmark/input/). It holds 1273 of the
proteome's 1291 proteins: 18 were excluded for containing non-standard amino
acids (17 with `X`, 1 with `B`) — the list and the reason are in
`excluded_sequences.txt`. The exclusion was necessary because
`check_accepted_AAs` calls `sys.exit`, so **neither** version can process the raw
UniProt file.

The full `raw_output.csv` files (24 MB each) are not in the repository; run the
script to regenerate them.

> Note: the benchmark scripts, their comments and the generated `metrics.txt`
> files are in Portuguese.

---

## Known limitations

Things identified and **not** fixed here, either because they live outside this
repository or because they could not be validated:

1. **Non-standard amino acids abort the run.** `check_accepted_AAs` calls
   `sys.exit` on seeing an `X` or `B`. Any real UniProt proteome contains some.
   This is the original's behavior, preserved here — but it means the pipeline
   fails on legitimate input unless something upstream filters it.

2. **One container per batch, on EpiBuilder's Java side.** `Bepipred3.java`
   splits the FASTA into batches of `-s` and starts **one container per batch**.
   Measured fixed overhead is ~14 s per invocation (9.9 s just to load the ESM-2
   weights). With `-s 5` on this proteome that is 255 containers, ~1 h of pure
   startup on top of the 43 min of useful work. None of this lives in this
   repository.

3. **`--use-gpu` defaults to `false`** in EpiBuilder, and `epitope.nf` never
   passes the flag. So even with the GPU bug fixed, the pipeline keeps going to
   the CPU until that changes.

4. **The GPU path is untested** — see [GPU status](#gpu-status).

---

## Code provenance

```
bepipred3.zip  (DTU Health Tech, BepiPred-3.0)
      │          original bundle: bp3/, BP3Models/ (5 folds × 2 architectures)
      ▼
EpiBuilder HEAD  — adds the batch_size parameter
      │          (this is the benchmark's "old" baseline,
      │           in benchmark/scripts/old/)
      ▼
this repository  — the 8 changes described above
                 (bepipred3.py, bepipred3_custom.py at the root)
```

The `Dockerfile` unpacks the zip and then **overwrites** `/bp3/bepipred3.py` with
the version from this repository's root; the copy inside the zip goes unused. The
ensemble weights (`BP3Models/`) come from the zip untouched.

---

## License and citation

The BepiPred-3.0 code and weights belong to DTU Health Tech and are for
**academic and research use**. For commercial use, contact DTU Health Tech. See
[`LICENSE`](LICENSE).

Please cite the original work:

> Clifford JN, Høie MH, Deleuran S, Peters B, Nielsen M, Marcatili P.
> **BepiPred-3.0: Improved B-cell epitope prediction using protein language
> models.** *Protein Sci.* 2022 Dec;31(12):e4497. doi: 10.1002/pro.4497.
> PMID: 36366745; PMCID: PMC9679979.

Original service:
<https://services.healthtech.dtu.dk/services/BepiPred-3.0/>
