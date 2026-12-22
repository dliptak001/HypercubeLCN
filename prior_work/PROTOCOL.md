# Prior-work comparison: protocol

This file says what will be run and how the results will be read. It
is written before any run. The results go in two documents, the
experimental log and the final report (see "How the results will be
read").

Everything here is Python. Nothing in this directory changes the C++
library or the `hypercube-lcn` package.

---

## The question

The LCN uses the same wiring as Butterfly matrices
([Dao et al., ICML 2019](https://arxiv.org/abs/1903.05895)) and
Kaleidoscope matrices
([Dao et al., ICLR 2020](https://arxiv.org/abs/2012.14966)). Does it
give better results than a network built from those matrices, when
both have the same number of weights?

The LCN may lose. Every result goes in the experimental log either
way.

---

## The two networks

Only two networks are compared: the published Butterfly network and
the published LCN. No in-between network is built.

| | Butterfly network | LCN |
|---|-------------------|-----|
| What one stage reads | Itself and one partner, across one bit | All dim neighbors, not itself |
| tanh | After each whole matrix (dim stages) | After each layer |
| Earlier stages | Not read | The last few fields are read (lookback) |
| Code | The authors' compiled multiply, layout and starting weights | `hypercube-lcn` 1.4.0 from PyPI |

In both, the last step has no tanh.

### The LCN is the published package

No LCN code is written in this directory. The LCN is `hypercube-lcn`
1.4.0 as installed from PyPI: its network, its forward and backward
passes, its loss and its Adam step. `lcn_package.py` only hands it the
examples, in the same order and batches the Butterfly network gets.

On the Raman task the LCN's score is the one `lcn_raman` prints.

### The Butterfly network in detail

The multiply is the authors' own compiled routine, built unmodified
from [their repository](https://github.com/HazyResearch/butterfly)
(Apache-2.0) at commit `7217b5d93bc78e1229fed3761bcc70d943f604b7`, CPU
only. The weight layout and the starting weights are theirs too. It is
trained by PyTorch's Adam with the LCN's settings.

Their repository also holds a pure-PyTorch version of the same
multiply, `butterfly_multiply_torch`. That routine is copied here
unchanged as a reference. `checks.py` requires the compiled routine
and the copied one to give the same outputs and the same gradients.

To build it: clone their repository at that commit, open a Visual
Studio x64 build prompt, set `FORCE_CPU=1`, and run
`pip install --no-build-isolation .` with this directory's Python
environment. It needs `ninja` on the PATH.

---

## Task 1: Raman baseline extraction

Exactly the job `lcn_raman` does, on the same data: 10,000 training
spectra, 2,000 validation spectra, a 2048-bin spectrum in and its
baseline out. Each spectrum is scaled to [−1, 1] by its own minimum
and maximum, and laid on the cube in Gray-code order.

### The LCN on this task is fixed

The LCN is the one `lcn_raman` trains, and it is not changed in any
way:

| Setting | Value |
|---------|-------|
| dim | 11 (N = 2048) |
| Layers (`z_max`) | 6 |
| Lookback (`gather_span`) | 4 |
| Seed | 4 |
| Weights | 540,672 |
| Learning rate | 0.005, falling on a cosine curve to 5 % of that |
| Batch, epochs | 24, 350 |
| Optimizer | Adam |
| Threads | 8 |

### The Butterfly network on this task

Twelve Butterfly matrices, each 2048 wide, with tanh after every
matrix but the last. That is 12 × 45,056 = 540,672 weights, the LCN's
count. It is trained on the same data with the same batch size and
learning-rate curve, for 250 epochs. The LCN trained for 250 as well
until 2026-12-22 and now trains for 350 (see the change log).

A single Butterfly matrix is run as well: 45,056 weights, with no tanh
and no bias, the same network as on the transforms. It is tried with
both of the authors' starting-weight schemes and with the spectrum in
natural order and in Gray-code order. Each of those four gets the
three learning rates and the edge rule.

### What only the Butterfly network gets

The LCN runs once, with its fixed settings. The Butterfly network gets
more chances:

- **Learning rate.** It is run at 0.0015, 0.005 and 0.015, and its
  best is kept. If the best is the lowest or highest rate tried, the
  next rate in that direction (a factor of about 3) is run too, until
  the best is not at an edge. The rates available run from 0.00005 to
  0.15.
- **Extras.** Four sets: none; bias; bias and residual connections;
  bias, residual connections and layer normalization. With h a
  matrix's input and B the matrix, the four are `tanh(B h)`,
  `tanh(B h + b)`, `h + tanh(B h + b)` and
  `h + tanh(B LayerNorm(h) + b)`. The last matrix is the same with
  the tanh left out. Bias and normalization add weights on top of the
  540,672; those are counted and reported.
- **Starting weights and input order.** Each set of extras is run with
  both of the authors' starting-weight schemes, random normal and
  random orthogonal, and with the spectrum in natural order and in
  Gray-code order. That makes 16 versions of the network.
- **Three more versions,** made from the best of those 16: six pairs
  in place of twelve matrices; ReLU in place of tanh; and both. A pair
  is a Butterfly matrix times a transposed-order one, the building
  block of a Kaleidoscope matrix, with tanh after each pair but the
  last. Six pairs hold the same 540,672 weights as twelve matrices.
- **Seeds.** A seed sets the starting weights and the order of the
  training examples. Everything above is run with seed 1, and seed 1
  makes every choice: the single matrix's four versions, the 16
  versions and the three more, each with its learning-rate search.
  Seeds 2 and 3 are then run only for the networks that are reported,
  at the settings seed 1 chose.

Three Butterfly networks are reported, each with three seeds: the best
single matrix, the best of all 19 versions of the 12-matrix network,
and the best of its four versions that have no extras.

### Scoring

`lcn_raman` scores the validation spectra after every epoch and keeps
the best epoch. The Butterfly network is scored the same way, and two
numbers are reported for each run:

- **Best epoch**: validation RMSE in counts at the best of the run's
  epochs. This is the number `lcn_raman` prints.
- **Last epoch**: validation RMSE after the final epoch. No picking is
  involved in this one.

The Butterfly network's learning rate and options are chosen by its
best-epoch score.

---

## Task 2: two transforms a Butterfly matrix is built for

Two linear transforms on 1024 values (dim 10), in natural order:

- **Walsh-Hadamard transform.** One Butterfly matrix can hold it
  exactly.
- **Discrete cosine transform** (type II). One of the transforms
  recovered in the Butterfly paper.

The input is a vector of normal random numbers and the target is its
transform. Both transforms are scaled so the target is the same size
as the input, which makes 1.0 the RMSE of predicting all zeros. There
are 10,000 training vectors and 2,000 validation vectors, from one
fixed data seed. Every run trains for 100 epochs. Batch, optimizer,
learning-rate curve and scoring are as in Task 1.

### The LCN for this task

In these transforms every output depends on every input. An LCN layer
passes a value one bit further across the cube, so the LCN needs at
least dim layers before the furthest output can see an input. The
input is 1024 values, so every LCN here is dim 10. It is run with two
layer counts (`z_max`), both with the Raman LCN's lookback:

| Setting | LCN, dim 10, z_max 10 | LCN, dim 10, z_max 8 |
|---------|-----------------------|----------------------|
| dim (input size) | 10 (N = 1024) | 10 (N = 1024) |
| Layers (`z_max`) | 10, equal to dim | 8, the Raman LCN's depth when these were run |
| Lookback (`gather_span`) | 4 | 4 |
| Weights | 409,600 | 327,680 |

The rule for any task other than Raman: lookback 4 always, and
`z_max` equal to dim when dim is 10 or less. That rule gives the LCN
with dim 10, z_max 10. The one with dim 10, z_max 8 is run beside it
so both layer counts can be seen.

With z_max 8 an output cannot see the 11 inputs that are 9 or 10 bits
away from it, out of 1024, so that LCN cannot reproduce either
transform exactly. `checks.py` confirms both reaches on the package:
with z_max 10 one input moves all 1024 outputs, with z_max 8 it moves
1013.

### The Butterfly network for this task

The form the prior work uses for this job: a product of Butterfly
matrices with no tanh anywhere. It is run at two sizes:

| Size | Weights |
|------|---------|
| 20 Butterfly matrices | 409,600, the count of the LCN with dim 10, z_max 10 |
| 1 Butterfly matrix | 20,480 |

No Butterfly size is run at the 327,680 weights of the LCN with dim
10, z_max 8.

One matrix is all it needs to hold the Hadamard transform, which is
why that size is run too. It is tried with both of the authors'
starting-weight schemes, random normal and random orthogonal, and the
better is kept.

### Learning rate and seeds

Nothing was tuned for this task before, so here both networks get the
same treatment: the three learning rates and the edge rule with
seed 1, then seeds 2 and 3 at the best rate.

That is 26 runs per transform before any edge-rule extras: 8 for each
Butterfly size (two starting-weight schemes at three rates, then two
more seeds) and 5 for each LCN depth. 52 in all.

The transforms are run first, then Raman.

---

## Checks before any result counts

1. **The Butterfly multiply.** The copied routine must give the same
   output as multiplying the stages out as ordinary matrices. With
   every 2 × 2 block set to the Hadamard block it must give the
   Hadamard matrix. The authors' compiled routine, which the runs
   use, must agree with the copied one in outputs and gradients.
2. **The LCN.** The installed package must be `hypercube-lcn` 1.4.0
   from PyPI, with the weight counts and the reach this file states
   for both depths, and its loss
   must be half the sum of squared errors, as the Butterfly network's
   is.
3. **The Raman data path.** The weights `lcn_raman` saves are loaded
   into the package and scored in Python on the validation spectra.
   The score must match the one `lcn_raman` printed. That shows the
   Python scaling, placement and scoring are the example's.
   `check_raman.py` does this.

---

## Rules

1. This file is committed before the first run. A change made after
   that is listed under "Changes after the first run", with the date
   and the reason.
2. Every run writes its settings and scores to `results/`. All of
   those files are committed, including runs that diverged.
3. Both networks get the same data, the same loss, the same optimizer
   settings, the same number of epochs and the same batch size.
4. A run that produces a value that is not a number is recorded as
   diverged and cannot be chosen.
5. Speed is not part of the question, and no run time counts for or
   against either network. One timing is recorded, in the change log
   under 2026-12-22.

---

## How the results will be read

**Raman.** The LCN has one score. The Butterfly network has three, one
per seed, for the best version seed 1 found. All three are listed, and
so are the three scores of the network with no extras and of the
single matrix.

- The LCN **beats** the Butterfly network if its score is better than
  the Butterfly network's best seed.
- The LCN **loses** if its score is worse than the Butterfly network's
  worst seed.
- Anything else is **no clear difference**.

**Transforms.** Each network has three scores. One beats the other
only if its worst seed is better than the other's best seed. Anything
else is no clear difference. Both LCNs (dim 10, z_max 10 and dim 10,
z_max 8) are listed with all their scores.

The results are written up in two documents:

- The **experimental log** has one table per task with every score,
  and a list of every run. Where this file says a score is listed or
  reported, it means there.
- The **final report** gives only the metrics that matter most, and
  points to the log for the rest.

---

## What this does not test

- Which of the LCN's differences from a Butterfly network accounts
  for a difference in score: tanh after every stage, every bit read
  in one stage, the lookback, or no read of a position's own value.
  Only the two whole networks are compared.
- Dimension Mixer's Butterfly MLP
  ([Sapkota and Bhattarai, arXiv 2311.18735](https://arxiv.org/abs/2311.18735)),
  a nonlinear network on the same wiring. It is the planned next
  comparison, to be run and released after the results here.
- Monarch matrices. Only Butterfly and Kaleidoscope forms are run.
- A Butterfly network wider than 2048.
- The Raman LCN at any other size or setting, or with other seeds.
- Speed, beyond the one timing in the change log, or anything on a
  GPU.
- Any data other than the Raman set and the two transforms.
- The audit's other points: baselines such as a 1D convolutional
  network, and a cube with its edges replaced by random ones.

---

## Changes after the first run

- **2026-12-20, before any run had finished.** The transform LCN's
  lookback changed from 3 (the library default) to 4, the project's
  rule for every LCN. That raised its weight count from 307,200 to
  409,600, so the larger Butterfly size changed from 15 matrices to 20
  to match. The Butterfly runs that had started were stopped and
  restarted; none had written a result.
- **2026-12-20, before any LCN run.** A second LCN depth was added
  for the transforms: dim 10, z_max 8 (327,680 weights), run beside
  the one with dim 10, z_max 10 so both can be seen. The Butterfly
  network's seed 1 scores were known when this was decided; no LCN
  score was.
- **2026-12-20, before any Butterfly run on the Raman task.** A single
  Butterfly matrix (45,056 weights) was added on the Raman task, to be
  run ahead of the 16-matrix network. The LCN's Raman score was known,
  as it was when this file was first written.
- **2026-12-21, the Raman task restarted.** The `lcn_raman` example
  changed: 6 layers in place of 8, 250 epochs in place of 100, and 8
  threads in place of 4. That is 540,672 weights in place of 720,896.
  The LCN on this task is whatever `lcn_raman` trains, so the task
  follows it: the weight-matched Butterfly network is now 12 matrices,
  not 16, and every Butterfly run trains for 250 epochs. The Raman
  results from 2026-12-20 were withdrawn and their files removed from
  `results/`: the LCN's run (validation 1.640775) and the 16
  single-matrix Butterfly runs at 100 epochs (best 4.531). They remain
  in the repository's history at commit `08cfc53`. Known when this was
  decided: those scores, and the new LCN's validation score of
  1.607302. The transform task is not affected: its runs were made at
  100 epochs, and its text now says so in place of "as in Task 1".
- **2026-12-21, before any Raman run under the new settings but the
  LCN's.** Three things the Raman plan had left open were settled.
  (1) The 12-matrix network is run with both starting-weight schemes
  on every set of extras, where the plan had named none. (2) The
  "two blocks per matrix" option is six pairs, so that it holds the
  LCN's 540,672 weights and not twice that. (3) Seeds 2 and 3 are
  run for three reported networks, where the plan had named one: the
  best single matrix, the best 12-matrix version, and the best
  12-matrix version with no extras. The extras were also written out
  as formulas. Known when this was decided: the LCN's score, and the
  withdrawn scores listed in the entry above. For about an hour this
  file said, at commit `4eb33d9`, that every run would be repeated in
  full with each seed. That was a misreading and was taken out before
  any seed 2 run; seed 1's runs are the same either way.
- **2026-12-21, seed 1 stopped part way.** The seed 1 pass was stopped
  after 20 of its runs: all 12 single-matrix runs and 8 of the
  12-matrix runs with no extras. Run eight at a time, a 12-matrix run
  took about 4.4 hours, and the rest of the plan would have taken
  about 27 more. Known when this was decided: the best single matrix
  scored 4.068; the 12-matrix network with no extras scored 4.746 to
  4.857 in the six runs that trained and diverged in the other two;
  the LCN scored 1.607302. The runs that had not finished were
  dropped: one single-matrix run the edge rule had added (random
  start, Gray order, learning rate 0.05), the no-extras runs still
  owed, and every run with extras. In their place one batch of eight
  12-matrix runs with residual connections is run, to see whether
  they change what the no-extras runs showed. Six of the eight use
  the orthogonal start and natural order, which the no-extras network
  finished at all three learning rates: bias and residual connections
  at 0.0015, 0.005 and 0.015, and the same with layer normalization.
  The other two use the orthogonal start and Gray order at 0.005, one
  for each of those two sets of extras. No learning rate is added by
  the edge rule in this batch. What is run after it is not settled,
  and the sections above still describe the plan as it stood before
  this entry.
- **2026-12-21, after that batch.** The best of the eight was bias
  and residual connections, orthogonal start, natural order, learning
  rate 0.005: validation 1.5550 at the best epoch, with 565,248
  weights. That is below the LCN's 1.607302. That version is now run
  with seeds 2 and 3 at the same settings, to see whether the score
  holds. Known when this was decided: all eight scores of the batch
  (1.5550 to 2.6712) and the scores listed in the entry above.
- **2026-12-21, how the two Raman numbers are made.** Each side is
  run with five seeds. Its two worst runs, the two with the highest
  validation RMSE at the best epoch, are dropped, and the other three
  are averaged. That average is the side's number, and all five
  scores are reported beside it. The LCN's five runs are the
  `lcn_raman` example with its weight seed and its shuffle seed both
  set to 1, 2, 3, 4 and 5, on 4 threads where the example uses 8.
  Nothing else in the example is changed, and its source is put back
  afterwards. A run's result depends on the thread count, so the
  example's own run (its published weight seed, 8 threads, validation
  1.607302) is not one of the five. The Butterfly network's five runs
  are the version of the entry above with seeds 1 to 5; seeds 4 and 5
  are run on 2026-12-22. Its settings were chosen on seed 1. Known
  when this was decided: the scores in the entries above. No LCN
  survey score and no Butterfly seed 2 or 3 score was known.
- **2026-12-21, the Butterfly network stops at three seeds.** Seeds
  4 and 5 are not run. This was decided with every score known: the
  LCN's five (1.607070, 1.597106, 1.594746, 1.596653 and 1.604564 for
  seeds 1 to 5; best three averaged, 1.596168) and the Butterfly
  network's three (1.555012, 1.548938 and 1.567055 for seeds 1 to 3).
  Each of the three is below each of the LCN's five. The Butterfly
  network's number is the average of its three runs, 1.557002. Two
  more seeds could only have lowered a best-three-of-five average or
  left it at that value, so the three-run average is not better for
  the Butterfly network than the number the entry above called for.
  The LCN's number stays the best three of its five.
- **2026-12-22, the LCN trains for 350 epochs.** The `lcn_raman`
  example changed: 350 epochs in place of 250, and weight seed 4 in
  place of 934791766227647176. Nothing else changed; it runs on 8
  threads and its shuffle seed is 1. The LCN on this task is whatever
  `lcn_raman` trains, so its settings above follow. Three runs were
  made at 350 epochs, with weight seeds 2, 3 and 4: validation
  1.568752, 1.570194 and 1.569043, average 1.569330, with 540,672
  weights. That average is now the LCN's number. The Butterfly
  network's number is unchanged: 1.557002, the average of three runs
  of 250 epochs, with 565,248 weights. The two sides no longer train
  for the same number of epochs, which this file required until now.
  No Butterfly run of 350 epochs exists, so what it would score there
  is not known. This was decided with every score known: the ones
  above, and the LCN's 250-epoch scores of the entries before, which
  stay in `results/raman/` and are reported beside the new ones. In
  all three 350-epoch runs the best epoch was the last. The printout
  of the example's 250-epoch run is kept as
  `lcn_raman_250epochs_output.txt`.
- **2026-12-22, one timing on one thread each.** Until now this file
  allowed no run times. `lcn_raman` was run once more with its thread
  count set to 1 and nothing else changed: 350 epochs in 7 min 56 s,
  1.36 s per epoch (`lcn_raman_1thread_output.txt`). The Butterfly
  network's seed 2 and 3 runs, on one thread each, took 1 h 50 min
  for 250 epochs, 26.4 s per epoch. One thread is also the faster
  setting for the Butterfly network: on eight, three timed epochs
  averaged 34.2 s. The two times were not taken under equal
  conditions. The two Butterfly runs shared the machine with each
  other and, for part of the time, with other work, and only the LCN
  was pinned to a fast core. They also time two programs, not only
  two networks: the LCN is this repository's C++, and the Butterfly
  network is PyTorch calling its authors' compiled code. The scores
  do not change: this run's validation score is 1.569058, against
  1.569043 on eight threads.
- **2026-12-22, two documents.** This file had said one README would
  hold every score and every run. There are now two documents: the
  experimental log, which holds all of that, and a final report with
  the important metrics only. This was decided with every score known.

---

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| LCN | Locally Connected Network: the network this repository is about. |
| `lcn_raman` | The C++ example program that trains the dim-11 Raman LCN. Its settings are the LCN's settings on the Raman task. |
| dim, N | Hypercube dimension and number of positions, N = 2<sup>dim</sup>: 11 and 2048 for Raman, 10 and 1024 for the transforms. |
| position, vertex | One of the N numbered slots a network works on. The LCN calls it a vertex. |
| neighbor, partner | A position whose number differs in one bit. A position has dim neighbors; a Butterfly stage pairs it with one of them, its partner. |
| stage | One step in which every position computes a new value. In a Butterfly matrix a stage mixes pairs across one bit. |
| Butterfly matrix | One N × N matrix written as a product of dim stages. `2 × N × dim` weights: 45,056 at dim 11, 20,480 at dim 10. |
| block | One Butterfly matrix used as a factor of a larger product. |
| Butterfly network | The network built from Butterfly matrices: with tanh between matrices on the Raman task, with none on the transforms. |
| Kaleidoscope matrix | A product of Butterfly matrices and transposed Butterfly matrices. |
| Dimension Mixer, Butterfly MLP | A 2023 paper and its network: small nonlinear blocks laid out in the Butterfly pattern. Not tested here. |
| lookback | How many of the most recent fields an LCN layer reads. |
| `z_max` | The number of layers in an LCN. It does not set the input size; dim does. On the transforms the LCN is run at z_max 10 and z_max 8, both at dim 10 with lookback 4. |
| extras | What is added to the 12-matrix Butterfly network on the Raman task: a bias, residual connections, layer normalization. |
| version | One way of building and feeding the Butterfly network on the Raman task: a set of extras, a starting-weight scheme and an input order. |
| pair | A Butterfly matrix times a transposed-order one, used as one unit. |
| edge rule | If the best learning rate is the lowest or highest tried, the next one in that direction is run too. |
| seed | The number that sets a run's starting weights and the order of its training examples. |
| best epoch, last epoch | The two scores of a run: validation RMSE at the best of its epochs, and after its final epoch. |
| RMSE | Root-mean-square error. In counts for Raman. |
| experimental log | The document that holds every score and every run. |
| final report | The short document that holds only the important metrics. |
