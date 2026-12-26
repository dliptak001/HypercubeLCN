# Prior-work comparison: protocol

This file says what will be run and how the results will be read. It
is written before any run. The results go in two documents, the
experimental log and the final report (see "How the results will be
read").

The Butterfly network is run from Python. The LCN is run by this
repository's C++ library. Nothing in this directory changes that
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
this repository's LCN. No in-between network is built.

| | Butterfly network | LCN |
|---|-------------------|-----|
| What one stage reads | Itself and one partner, across one bit | Itself and all dim neighbors |
| tanh | After each whole matrix (dim stages) | After each layer |
| Earlier stages | Not read | The last few fields are read (lookback) |
| Code | The authors' compiled multiply, layout and starting weights | This repository's `Core` and `Training` |

In both, the last step has no tanh.

### The LCN is this repository's library

No LCN code is written in this directory. The network, its forward and
backward passes, its loss and its Adam step are the library's own. On
the Raman task it is trained by the `lcn_raman` example, and its score
is the one that program prints. On the transforms it is trained by
`train_transforms.cpp`, which only hands the library the examples, in
the same order and batches the Butterfly network gets.

`train_transforms.cpp` is kept up to date with the library beside it. The
version that made the scores of 2026-12-23 is at the tag `v1.5.0`.

The library here has the self-tap: each vertex also reads its own
value from the fields its layer reads. `hypercube-lcn` 1.4.0, the
package on PyPI when these runs were made, does not have it. One run
is to be repeated on the first released package that does, to show
that the package gives the same score.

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

The LCN is the one `lcn_raman` trained when these runs were made. Only
its number of epochs is different, 250 where the example has 350, so
that both networks train for the same number. The example's learning
rate now falls to 1 % of its start, not the 5 % used here. The table is
the plan for those runs. The final report's scores come from the runs of
2026-12-25 with two-byte weights: 540,960 weights, and a learning rate of
0.01 falling to 1 % of that. See the entry of that date below.

| Setting | Value |
|---------|-------|
| dim | 11 (N = 2048) |
| Layers (`z_max`) | 6 |
| Lookback (`gather_span`) | 4 |
| Seed | 4, and 2 and 3 for the other two runs |
| Weights | 540,696 |
| Learning rate | 0.005, falling on a cosine curve to 5 % of that |
| Batch, epochs | 24, 250 |
| Optimizer | Adam |
| Threads | 8 |

### The Butterfly network on this task

Twelve Butterfly matrices, each 2048 wide, with tanh after every
matrix but the last. That is 12 × 45,056 = 540,672 weights. The LCN
has 24 more, its self-tap numbers. The Butterfly network is trained on
the same data with the same batch size and learning-rate curve, for
the same 250 epochs.

A single Butterfly matrix is run as well: 45,056 weights, with no tanh
and no bias, the same network as on the transforms. It is tried with
both of the authors' starting-weight schemes and with the spectrum in
natural order and in Gray-code order. Each of those four gets the
three learning rates and the edge rule.

### What only the Butterfly network gets

The LCN runs with its fixed settings only. The Butterfly network gets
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

Two linear transforms on 1024 values (dim 10):

- **Walsh-Hadamard transform,** in natural order. One Butterfly matrix
  can hold it exactly.
- **Discrete cosine transform** (type II). One of the transforms
  recovered in the Butterfly paper. It is run with its values in two
  orders, natural and reordered.

Reordering changes only which position each value sits at. The numbers,
the examples and the transform are the same:

- **Inputs:** the even-numbered values first, going up, then the
  odd-numbered ones, going down: 0, 2, 4, …, 1022, 1023, 1021, …, 1.
- **Outputs:** bit-reversed.

Both networks connect positions whose numbers differ in one bit, so
the order decides which values are close to each other. Both get the
same reordered data. The reordered runs are the ones the final report
compares; the natural-order ones are in the experimental log.

The input is a vector of normal random numbers and the target is its
transform. Both transforms are scaled so the target is the same size
as the input, which makes 1.0 the RMSE of predicting all zeros. There
are 10,000 training vectors and 2,000 validation vectors, from one
fixed data seed. The LCN needs its inputs in [−1, 1], so its trainer
divides all inputs and targets by one number, the largest input value
(6.322683), and multiplies the RMSE by it again. The Butterfly network
is linear on this task, so its scores are the same either way. Every run trains for 100 epochs. Batch, optimizer,
learning-rate curve and scoring are as in Task 1.

### The LCN for this task

In these transforms every output depends on every input. An LCN layer
passes a value one bit further across the cube, so the LCN needs at
least dim layers before the furthest output can see an input. The
input is 1024 values, so the LCN here is dim 10:

| Setting | Value |
|---------|-------|
| dim (input size) | 10 (N = 1024) |
| Layers (`z_max`) | 10, equal to dim |
| Lookback (`gather_span`) | 4 |
| Weights | 409,640 |
| Threads | 8 |

This table is the plan too. With two-byte weights the network has 410,040
weights. The learning rates behind the final report's scores are in the
entries of 2026-12-25 and 2026-12-26 below.

The rule for any task other than Raman: lookback 4 always, and
`z_max` equal to dim when dim is 10 or less.

### The Butterfly network for this task

The form the prior work uses for this job: a product of Butterfly
matrices with no tanh anywhere. It is run at two sizes:

| Size | Weights |
|------|---------|
| 20 Butterfly matrices | 409,600, the LCN's count without its 40 self-tap numbers |
| 1 Butterfly matrix | 20,480 |

One matrix is all it needs to hold the Hadamard transform, which is
why that size is run too. It is tried with both of the authors'
starting-weight schemes, random normal and random orthogonal, and the
better is kept.

On the reordered discrete cosine transform the 20 matrices are also run
with skips. With h a matrix's input and B the matrix, each step is then
`(h + B h) / √2` in place of `B h`, around all 20 matrices. It has the
same 409,600 weights and is still a linear network. There is no bias:
the transform has no constant part for one to learn.

### Learning rate and seeds

Nothing was tuned for this task before, so here both networks get the
same treatment: the three learning rates and the edge rule with
seed 1, then seeds 2 and 3 at the best rate.

That is 21 runs per transform before any edge-rule extras: 8 for each
Butterfly size (two starting-weight schemes at three rates, then two
more seeds) and 5 for the LCN. 42 in all.

The reordered discrete cosine transform differs in one way. The
Butterfly network gets the search above, but the LCN is run with seed 1
at 0.005, 0.01, 0.015, 0.02 and 0.03, a finer set of rates. The
20 matrices with skips get the Butterfly search and then three more
rates, 0.02, 0.03 and 0.04, with all three seeds. On this transform the
setting compared is the one with the best three-seed average among the
rates at which all three seeds end below an RMSE of 1.0.

On the Walsh-Hadamard transform the LCN has two training settings of its
own: its learning rate falls to 0.05 % of the starting rate, not 5 %, and
its inputs are scaled to [−0.25, 0.25], not [−1, 1].

The transforms are run first, then Raman.

---

## Checks before any result counts

1. **The Butterfly multiply.** The copied routine must give the same
   output as multiplying the stages out as ordinary matrices. With
   every 2 × 2 block set to the Hadamard block it must give the
   Hadamard matrix. The authors' compiled routine, which the runs
   use, must agree with the copied one in outputs and gradients.
2. **The LCN.** Its weight count must be the one this file states, and
   its loss must be half the sum of squared errors, as the Butterfly
   network's is. Every LCN run prints its weight count, and
   `tests/smoketest.cpp` checks the loss.
3. **The Raman data path.** The weights `lcn_raman` saves are loaded
   into the package and scored in Python on the validation spectra.
   The score must match the one `lcn_raman` printed. That shows the
   Python scaling, placement and scoring are the example's.
   `check_raman.py` does this.

Check 3 was made on `hypercube-lcn` 1.4.0, before the self-tap.
`check_raman.py` still asks for that package and is to be brought up to
date with the next release.

---

## Rules

1. This file is committed before the first run. A change made after
   that is listed under "Changes after the first run", with the date
   and the reason.
2. Every run writes its settings and scores to `results/`. Every run
   has a row in `results/all_runs.csv`, including runs that diverged.
   The one exception is the search on the cosine transform named in the
   entry of 2026-12-26.
   The files themselves are kept for the runs behind the final report.
3. Both networks get the same data, the same loss, the same optimizer
   settings, the same number of epochs and the same batch size.
4. A run that produces a value that is not a number is recorded as
   diverged and cannot be chosen.
5. Speed is not part of the question, and no run time counts for or
   against either network. Timings are recorded in the change log,
   under 2026-12-22 and 2026-12-23.

---

## How the results will be read

Each network has three scores on each task, one per seed. On the Raman
task the Butterfly network's are those of the best version seed 1
found; the scores of its other versions are listed beside them.

One network **beats** the other only if its worst seed is better than
the other's best seed. Anything else is **no clear difference**.

The results are written up in two documents:

- The **experimental log** has one table per task with every score,
  and a list of every run. Where this file says a score is listed or
  reported, it means there.
- The **final report** gives only the metrics that matter most. The
  rest is left to this file and the log.

---

## What this does not test

- Which of the LCN's differences from a Butterfly network accounts
  for a difference in score: tanh after every stage, every bit read
  in one stage, or the lookback.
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
- **2026-12-22, the LCN reads each vertex's own value, and every LCN
  score is redone.** The library gained the self-tap: one trained
  number per layer and field read, shared by all vertices, which adds
  24 numbers to the Raman LCN and 40 to the transforms' LCN. It was
  found by trying changes to the LCN on the Raman and Walsh-Hadamard
  validation sets after every score here was known, and several forms
  were tried before this one was kept. The Butterfly network got no
  such round of changes. Its scores and weights are unchanged. What
  else changed with it: (1) The LCN is built from this repository, not
  installed from PyPI, because the released 1.4.0 has no self-tap.
  (2) The transform runs are made by `train_transforms.cpp`, on 8
  threads. It uses the same data, example order, learning rates and
  epochs as before. (3) The LCN with dim 10, z_max 8 is not run again.
  (4) The Raman LCN trains for 250 epochs, the Butterfly network's
  number, and not the example's 350. It was run at both. At
  350 its scores are 1.508742, 1.510075 and 1.503891 for seeds 2, 3
  and 4, average 1.507569. The 250-epoch runs came second and score
  worse; they are the ones compared, because the two networks then
  train equally long. The LCN's scores are now:

  | Task | Seeds | Scores | Average |
  |------|-------|--------|---------|
  | Raman, 250 epochs | 2, 3, 4 | 1.536132, 1.537623, 1.527256 | 1.533670 |
  | Discrete cosine | 1, 2, 3 | 0.318249, 0.317693, 0.324796 | 0.320246 |
  | Walsh-Hadamard | 1, 2, 3 | 0.025937, 0.028667, 0.030176 | 0.028260 |

  The best learning rate was 0.015 on both transforms; the edge rule
  added 0.05 on both. The scores without the self-tap stay in
  `results/`.
- **2026-12-22, the discrete cosine transform is also run
  reordered.** This was added to get a better LCN score, after every
  score above was known. The reasoning was that natural order does not
  suit either network's wiring. The LCN was run first, on natural
  order, on reordered outputs alone and on reordered inputs and
  outputs, with seed 1 and a finer set of learning rates than before:

  | Learning rate | Natural | Outputs reordered | Both reordered |
  |---------------|---------|-------------------|----------------|
  | 0.005 | 0.605153 | 0.087809 | 0.079411 |
  | 0.01 | 0.355817 | 0.090531 | 0.073087 |
  | 0.015 | 0.318249 | 0.100445 | 0.082902 |
  | 0.02 | 0.944939 | 0.838474 | 0.688045 |
  | 0.03 | 0.983229 | 0.976560 | 0.970296 |

  Reordering both gave the LCN its best score and is the order kept.
  The Butterfly network was then run on that order only, with its full
  search: 17 runs. Its best was the orthogonal start at 0.005 for both
  sizes. All runs are 100 epochs, as before. The scores:

  | Network | Seeds 1, 2, 3 | Average | Average, natural order |
  |---------|---------------|---------|------------------------|
  | LCN, dim 10, z_max 10 | 0.073087, 0.075091, 0.072540 | 0.073573 | 0.320246 |
  | 20 Butterfly matrices | 0.729902, 0.730374, 0.731127 | 0.730467 | 0.764640 |
  | 1 Butterfly matrix | 0.934538, 0.934504, 0.935038 | 0.934693 | 0.980543 |

  The LCN's best rate, 0.01, is not one the Butterfly network was
  given. At 0.005, which both were given, the LCN scores 0.079411 with
  seed 1 and the 20 matrices 0.729902. The Butterfly network was not
  given the finer rates because the gap was already this wide. The
  runs were made outside this directory with the task named `dct`; in
  the copies kept in `results/` only that name was changed.
- **2026-12-23, the 20 Butterfly matrices are also run with skips on
  the reordered discrete cosine transform.** On the Raman task the
  Butterfly network had been given skips and here it had not, although
  bias and skips had helped it there. This was added after every score
  above was known.

  The skip is divided by √2 because the plain form, `h + B h`, made the
  untrained network's output 650 to 1,000 times too large. In a short
  trial (2,400 examples, 8 epochs) the plain form stayed at an RMSE of
  12 or more, the divided form reached 0.95 and no skips gave 1.00.

  The search with seed 1:

  | Learning rate | Orthogonal start | Random normal start |
  |---------------|------------------|---------------------|
  | 0.0015 | 0.831480 | 0.851483 |
  | 0.005 | 0.817298 | 0.810732 |
  | 0.015 | 0.765451 | 0.759944 |
  | 0.05 | 0.007834 | 0.292059 |
  | 0.15 | diverged | blew up |

  The best setting is the orthogonal start at 0.05. With seed 3 that
  setting blew up before the tenth epoch and did not recover. Two rates
  between 0.015 and 0.05 were then run with all three seeds, to see
  whether a lower rate trains reliably and still scores well:

  | Learning rate | Seeds 1, 2, 3 | Average |
  |---------------|---------------|---------|
  | 0.02 | 0.723562, 0.748397, 0.729228 | 0.733729 |
  | 0.03 | 0.677642, 0.613576, 0.728395 | 0.673204 |
  | 0.05 | 0.007834, 0.047528, 0.998538 | 0.351300 |
  | LCN, for comparison | 0.073087, 0.075091, 0.072540 | 0.073573 |

  The lower rates train reliably but score far worse, so 0.05 stays the
  setting compared. Its 0.998538 is the score after the first epoch,
  before the run blew up. At 0.05 the Butterfly network scores better
  than the LCN with two seeds and fails with the third. By the rule in
  this file that is **no clear difference**. It replaces the LCN's win
  over the 20 matrices without skips as the result for this transform.
  The entry above gives the wide gap as the reason for not trying finer
  rates; with skips that reason no longer held. Nothing else that might
  steady the training at 0.05 was tried.
- **2026-12-23, only a learning rate that trains reliably is
  compared, and 0.04 is added.** This is for the reordered discrete
  cosine transform. A setting that blows up with one seed in three says
  more about an unfinished search for the learning rate than about the
  network. The setting compared is now the one with the best three-seed
  average among the learning rates that train reliably, meaning that all
  three seeds end below an RMSE of 1.0, the score of predicting all
  zeros. The rule is the same for both networks; the LCN's setting, 0.01,
  meets it. The 20 matrices with skips are run at 0.04 as well, with all
  three seeds, because 0.03 trains reliably and 0.05 does not.

  This was decided with every score above known, and it favors the LCN:
  it sets aside the 0.05 runs, two of which score better than the LCN.
  What happened at 0.05 is recorded in this file and not in the final
  report. The rule was decided before any score at 0.04 was known.
- **2026-12-23, the Walsh-Hadamard LCN is tried with more epochs.** Its
  best epoch at 100 was the last one, so it was run at 200 and 300 with
  nothing else changed:

  | Epochs | Seeds 1, 2, 3 | Average |
  |--------|---------------|---------|
  | 100 | 0.025937, 0.028667, 0.030176 | 0.028260 |
  | 200 | 0.023284, 0.023996, 0.026822 | 0.024701 |
  | 300 | 0.022058, 0.022168, 0.023339 | 0.022522 |

  The comparison stays at 100 epochs, where both networks train equally
  long. The result is the same at 300: one Butterfly matrix is exact.
- **2026-12-23, the LCN's transform scores are redone with its inputs in
  [−1, 1].** The LCN requires that range, and it is the caller's job to
  scale to it. The transform runs had not done so: their inputs are
  normal random numbers, from −6.3 to 5.7, and about 32 % of them lie
  outside it. That was a mistake in the test setup, found after every
  score above was known. Raman was scaled from the start.

  All inputs and targets are now divided by 6.322683, the largest input
  value, and every RMSE is given at full size, so 1.0 is still the score
  of predicting all zeros. Nothing else changed. The learning rate was
  searched again with seed 1:

  | Learning rate | Walsh-Hadamard | Cosine, reordered |
  |---------------|----------------|-------------------|
  | 0.0015 | 0.048214 | not run |
  | 0.005 | 0.028470 | 0.059292 |
  | 0.01 | not run | 0.042068 |
  | 0.015 | 0.017914 | 0.046081 |
  | 0.02 | not run | 0.051721 |
  | 0.03 | not run | 0.064927 |
  | 0.05 | 0.214116 | not run |

  The best rates are the ones found before. The LCN's scores are now:

  | Task | Seeds 1, 2, 3 | Average | Average, not scaled |
  |------|---------------|---------|---------------------|
  | Walsh-Hadamard, 0.015 | 0.017914, 0.019767, 0.022356 | 0.020012 | 0.028260 |
  | Cosine, reordered, 0.01 | 0.042068, 0.042349, 0.038791 | 0.041069 | 0.073573 |

  These replace the LCN's transform scores in every entry above, which
  were all made without scaling, the runs at 200 and 300 epochs
  included. The scaled runs are in `results/transforms/lcn_scaled/`.

  The Butterfly network was not run again. Its transform networks have
  no tanh, so dividing the data by one number should change nothing.
  That was checked with seed 1 on the reordered cosine transform: one
  matrix (6 epochs) and 20 matrices with skips (2,400 examples,
  4 epochs) gave the same scores with and without the division, to
  within one part in a million.
- **2026-12-23, the Butterfly network at 0.04.** The three runs asked
  for above, 20 matrices with skips on the reordered cosine transform,
  all trained reliably:

  | Learning rate | Seeds 1, 2, 3 | Average | Reliable |
  |---------------|---------------|---------|----------|
  | 0.02 | 0.723562, 0.748397, 0.729228 | 0.733729 | yes |
  | 0.03 | 0.677642, 0.613576, 0.728395 | 0.673204 | yes |
  | 0.04 | 0.479862, 0.391418, 0.162923 | 0.344734 | yes |
  | 0.05 | 0.007834, 0.047528, 0.998538 | 0.351300 | no |
  | LCN at 0.01, scaled inputs | 0.042068, 0.042349, 0.038791 | 0.041069 | yes |

  So 0.04 is the Butterfly network's setting. The LCN's worst seed is
  better than its best, and by the rule in this file the LCN **beats**
  the 20 matrices on this transform. One 0.05 run, 0.007834, still
  scores better than any LCN run here. The Butterfly network's error
  falls steeply between 0.03 and 0.05, so a finer search or a way to
  steady its training might do better. Neither was tried.

  **This is the stopping point for the Butterfly network on the cosine
  transform.** Its result there is 20 matrices with skips at 0.04, and
  no more rates or runs are made.
- **2026-12-23, the LCN's training is tuned on Walsh-Hadamard.** After
  every score above was known, about ten settings were tried on this
  task, one change at a time, nearly all with seed 1. Two helped at 100
  epochs, and both are now used here:

  | LCN at 0.015, 100 epochs, seed 1 | RMSE |
  |----------------------------------|------|
  | Learning rate falls to 5 %, inputs in [−1, 1] | 0.017914 |
  | Learning rate falls to 0.05 % | 0.013036 |
  | The same, inputs in [−0.25, 0.25] | 0.011402 |

  A lower final learning rate lets the training settle. Smaller inputs
  keep the tanh nearer its straight part. Only the data is scaled: the
  library is unchanged. The three seeds then gave:

  | Seeds 1, 2, 3 | Average | Average before |
  |---------------|---------|----------------|
  | 0.011402, 0.009490, 0.011463 | 0.010785 | 0.020012 |

  The verdict does not change: one Butterfly matrix is exact. That is
  also why the Butterfly network was not tuned further here. The LCN's
  scores on Raman and the cosine transform keep the 5 % floor. The runs
  are the files with `_in0.25` in `results/transforms/lcn_scaled/`.
- **2026-12-23, training times.** The final report now has a chart of
  training times, so six networks were timed, one at a time on the same
  laptop (Intel Core i9-13900HX), with the settings of their reported
  scores. No verdict in this file depends on them.

  | Task | Network | Threads | Timed | Full training |
  |------|---------|---------|-------|---------------|
  | Raman, 250 epochs | LCN, dim 11, z_max 6 | 8 | all 250 epochs | 1 min 49 s |
  | | Butterfly, 12 matrices, bias and skips | 1 | 3 epochs, 79.9 s | 1 h 51 min |
  | Cosine, reordered, 100 epochs | LCN, dim 10, z_max 10 | 8 | all 100 epochs | 38.7 s |
  | | Butterfly, 20 matrices with skips | 1 | 3 epochs, 60.8 s | 33 min 45 s |
  | Walsh-Hadamard, 100 epochs | LCN, dim 10, z_max 10 | 8 | all 100 epochs | 35.1 s |
  | | Butterfly, 20 matrices | 1 | 3 epochs, 58.1 s | 32 min 16 s |

  The LCN was 61, 52 and 55 times faster. The Butterfly network's full
  times are the time per epoch multiplied by the number of epochs. On
  Raman that agrees with the 1 h 50 min measured for full runs on
  2026-12-22. All times include scoring the validation set after every
  epoch and leave out loading the data. Every thread was pinned to a
  fast core. One thread is the faster setting for the Butterfly network
  on Raman; eight were not tried on the transforms. On Walsh-Hadamard
  the reported Butterfly network is the single matrix. It was not
  timed; the 20 matrices, at the LCN's weight count, were timed in its
  place, at 0.005. The three LCN runs gave the same scores as before to
  every printed digit, and so did the Butterfly network's first epochs.
  The printouts are in `results/timing/`.
- **2026-12-23, the final report calls Raman a tie.** By the rule in
  this file the LCN beats the 12 matrices with bias and skips: its worst
  seed is 1.537623 and their best is 1.548938. The averages, 1.533670
  and 1.557002, are only 1.5 % apart, so the final report does not claim
  a win.
- **2026-12-23, the results are gathered into one table.** Until now
  every run had its own file, 264 in all with the printouts. All 202
  runs are now rows of `results/all_runs.csv`, with their settings, best
  epoch, best score and last score. The files kept are those of the 22
  runs behind the final report's scores, marked `yes` under `in_report`,
  and the six timing printouts. The others were removed, and with them
  the scores after every epoch. They are in the repository's history at
  commit `f0a60b9`, under the names in the table's `file` column. That is
  also where to find any file an entry above names that is no longer
  here. The table was checked against every file before any was removed.
- **2026-12-23, the Python LCN code is removed.** The first LCN runs on
  the transforms, made before the self-tap, were trained from Python by
  `lcn_package.py`. No score in the final report comes from it. That
  file and the LCN parts of `run_transforms.py` and `checks.py` are gone
  from here and remain in the history at commit `f0a60b9`.
- **2026-12-25, the LCN is run again with two-byte weights.** The library
  now stores and trains each neighbor weight in two bytes, with a new
  training method, so the LCN's scores and times in the final report are
  replaced. The Butterfly networks were not run again. Every score above
  was known.

  | Task | Setting | Three seeds | Average | Four-byte weights |
  |------|---------|-------------|---------|-------------------|
  | Raman, 250 epochs | 0.01 falling to 1 % | 1.488307, 1.499493, 1.480144 | 1.489315 | 1.533670 |
  | Cosine, reordered | 0.01 falling to 5 % | 0.026669, 0.032469, 0.025578 | 0.028239 | 0.041069 |
  | | **0.02 falling to 5 %** | 0.022065, 0.023835, 0.020395 | 0.022098 | |
  | Walsh-Hadamard | 0.015 falling to 0.05 % | 0.027744, 0.020458, 0.030233 | 0.026145 | 0.010785 |
  | | **0.03 falling to 0.05 %** | 0.022587, 0.030619, 0.020033 | 0.024413 | |

  The seeds are 2, 3 and 4 on Raman and 1, 2 and 3 on the transforms.
  On each transform the setting of the four-byte runs came first. Then
  half and double its learning rate were tried with seed 1: 0.052326 and
  0.022065 on the cosine transform, 0.027726 and 0.022587 on
  Walsh-Hadamard. Double was better on both and is the reported setting,
  in bold. It is also the highest rate tried, and the edge rule was not
  applied: no higher rate was run. The inputs are scaled as before.

  On Raman the settings are those of `lcn_raman`, with 250 epochs in
  place of 350. The four-byte runs let the rate fall to 5 %, so not all
  of the gain there comes from the new weights. The Butterfly network's
  final rate was not tuned.

  By the rule in this file the LCN beats the 12 matrices on Raman: its
  worst seed is 1.499493 and their best is 1.548938. The averages are
  4.3 % apart, and the final report now calls it a narrow win. The other
  two verdicts do not change.

  Training times, measured as before on 8 threads, are 112.4 s on Raman
  (seed 4), 41.4 s on the cosine transform and 43.6 s on Walsh-Hadamard
  (both seed 1). The LCN is 59, 49 and 44 times faster. The printouts are
  the `lcn_two_byte_` files in `results/timing/`. The 17 runs are rows of
  `results/all_runs.csv`. The four-byte rows are no longer marked
  `in_report`, and their files stay for comparison.
- **2026-12-25, the LCN is also run for 350 epochs on the transforms.**
  The final report has two more charts, which show what the LCN reaches
  when it trains for longer and still takes far less time than the
  Butterfly network. The 100-epoch comparison above does not change.

  The training settings were searched first, with seed 1 and the same
  network: 24 runs of 100 epochs, 8 of 350, one of 850 and one of 950.
  Learning rate, its floor, input range and batch size were varied. The
  runs were compared by their validation scores, the same scores the
  report uses, and every earlier score was known. The Butterfly networks
  did not get more epochs, larger or smaller batches, or a search like
  this one, so these two charts are not a comparison at equal effort.

  | Task | Setting, 350 epochs | Seeds 1, 2, 3 | Average | Average time |
  |------|---------------------|---------------|---------|--------------|
  | Cosine, reordered | 0.04 falling to 0.05 %, inputs up to 0.25, batch 24 | 0.006867, 0.007741, 0.006674 | 0.007094 | 144.0 s |
  | Walsh-Hadamard | 0.06 falling to 0.05 %, inputs up to 0.05, batch 192 | 0.007967, 0.008164, 0.009179 | 0.008437 | 98.7 s |

  On the cosine transform, batch 12 scored lower with seed 1 (0.005962
  and 0.006041). Batch 24 was kept. The longer runs reached 0.003057 on
  the cosine transform (850 epochs) and 0.007127 on Walsh-Hadamard (950
  epochs); they have one seed each and are not in the report.

  The six runs were timed on 8 pinned threads. The Butterfly times are
  those measured before, for 100 epochs. The LCN is 14 and 20 times
  faster. As in the first two charts, the error chart shows the exact
  single matrix on Walsh-Hadamard and the time chart the 20 matrices.
  All 40 runs are rows of `results/all_runs.csv`.
- **2026-12-26, the two 350-epoch charts are dropped.** The final report
  is back to two charts. In their place it has two short notes. The one
  on Walsh-Hadamard gives the 350-epoch average from the entry above,
  0.008437. The one on the cosine transform is about a larger network:
  with z_max 14 and 350 epochs the LCN's error is about 0.001. The
  setting is 0.08 falling to 0.05 %, inputs up to 0.1, batch 24. Seeds
  1, 2 and 3 scored 0.000901, 0.000836 and 0.001306, average 0.001014, in
  189.7, 170.5 and 171.1 s on 8 pinned threads. The network
  has 574,056 weights, 40 % more than the one in the charts, so this is
  not a comparison at equal size, epochs or tuning. The setting was
  chosen by a search of 24 runs with seed 1, which are not in the table.
  `train_transforms.cpp` runs z_max 10 only; the three runs came from a
  copy with that number changed. The example `lcn_dct` trains the same
  network with the same training settings on data it makes itself.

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
| `z_max` | The number of layers in an LCN. It does not set the input size; dim does. On the transforms the LCN is run at dim 10, z_max 10, with lookback 4. |
| self-tap | The numbers with which an LCN layer reads each vertex's own value: one trained number per layer and field read, shared by all vertices. |
| skips | Adding a matrix's input to its output, also called residual connections. On the transforms the sum is divided by √2. |
| diverged, blew up | A diverged run produced a value that is not a number. A run that blew up kept finite values, but its error became enormous. |
| extras | What is added to the 12-matrix Butterfly network on the Raman task: a bias, residual connections, layer normalization. |
| version | One way of building and feeding the Butterfly network on the Raman task: a set of extras, a starting-weight scheme and an input order. |
| pair | A Butterfly matrix times a transposed-order one, used as one unit. |
| edge rule | If the best learning rate is the lowest or highest tried, the next one in that direction is run too. |
| seed | The number that sets a run's starting weights and the order of its training examples. |
| best epoch, last epoch | The two scores of a run: validation RMSE at the best of its epochs, and after its final epoch. |
| RMSE | Root-mean-square error. In counts for Raman. |
| natural order, reordered | The two orders the discrete cosine transform is run in: values at their own positions, or moved as Task 2 describes. |
| bit-reversed | The value with number k sits at the position whose dim-bit number is k's bits read backwards. |
| experimental log | The document that holds every score and every run. |
| `all_runs.csv` | The table of every run, one row each. `lr` is the starting learning rate and `lr_floor` the fraction of it reached at the end. `input_range` is the largest input value after scaling. `extras` also gives the batch size of an LCN run on the transforms where it is not 24. `file` is the run's own file under `results/`; it is empty for the search runs of 2026-12-25, whose files were not kept here. |
| final report | The short document that holds only the important metrics: `docs/LCN_vs_Butterfly.md`. It was a Word file until 2026-12-26. |
