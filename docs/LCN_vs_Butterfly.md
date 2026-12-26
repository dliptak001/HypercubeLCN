# HypercubeAI::HypercubeLCN vs. Butterfly Networks

David Charles Liptak

## Introduction

HypercubeLCN is a neural network wired as a hypercube. Each value it
works on has a numbered position, and each position is connected only to
the positions whose numbers differ from its own in one binary digit. We
call the network the LCN, short for locally connected network.

The wiring is not new. It is the pattern behind the fast Fourier
transform, and in 2019 [Tri Dao and
colleagues](https://arxiv.org/abs/1903.05895) used it to build trainable
matrices, which they called Butterfly matrices [1]. Anyone who knows
that work can fairly ask what sets the LCN apart.

To find out, we ran the two side by side on three tasks. The first is a
practical problem: finding the background under a Raman spectrum. The
other two are mathematical transforms, the kind of job Butterfly
matrices were designed for.

The short answer is that each has its place. The LCN won narrowly on the
Raman spectra and came out well ahead on one of the transforms, and the
Butterfly solved the other exactly.

## Method

**The networks.** Both networks send values along the same connections,
but they use them differently. A Butterfly matrix works in steps. At
each step a position is combined with just one partner, and a full set
of steps covers all of its connections. In the LCN, every layer reads
all of a position’s connections at once. It also looks back at the
results of earlier layers, and it applies a nonlinear function after
every layer but the last. On Raman, the Butterfly built from several
matrices also applied one after every matrix but the last. For the
Butterfly we used the authors’ own published code [1, 2] to do the
matrix multiplication.

**The tasks.** For Raman, the network is given a spectrum of 2,048
values and must return its baseline, the slowly varying background
beneath the peaks. For the discrete cosine and Walsh-Hadamard
transforms, it is given 1,024 random numbers and must return their
transform. The cosine transform is a 1,024-point DCT-II, taken over all
the values at once. Each task has 10,000 examples to learn from and
2,000 separate ones for scoring. For the cosine transform we also
rearranged the order of the values to suit the hypercube wiring.

**A fair match.** A single Butterfly matrix is small, so for Raman and
the cosine transform we also chained enough of them together to give the
Butterfly about as many trainable weights as the LCN. For Walsh-Hadamard
a single matrix is already a perfect fit, so that is the one in the
first chart. Both networks trained on the same examples for the same
number of epochs: 250 on Raman and 100 on each transform. On Raman the
LCN ran at its usual settings, with its training shortened to match the
Butterfly’s, while the Butterfly was tried in several versions and we
kept the best. On the transforms, both were tried at several learning
rates, and we used the best one. On Walsh-Hadamard we also fine-tuned
the LCN’s training. The Butterfly needed no more tuning there, because
it was already exact.

**Keeping score.** Training starts from random weights, so results vary
from run to run. We ran each network three times, except the single
Butterfly matrix on Raman, which was run once. We call it a win only
when one network’s worst run beats the other’s best.

## Results

The first chart shows the error of each network on the scoring examples.
Bars are the average of three runs, except the single Butterfly matrix
on Raman, which is one run.

![Bar chart of error, lower is better. Raman baseline: LCN 1.489 counts, Butterfly with 12 matrices 1.557, Butterfly with 1 matrix 4.068. Discrete cosine transform: LCN 0.022, Butterfly with 20 matrices 0.345, Butterfly with 1 matrix 0.935. Walsh-Hadamard transform: Butterfly with 1 matrix exact, LCN 0.024.](lcn_vs_butterfly_error.png)

**Raman baseline: a narrow win for the LCN.** The LCN’s average error
was 4.3% lower than that of the 12-matrix Butterfly, and its worst run
beat the Butterfly’s best. Only the LCN’s final learning rate was tuned
here. Both are very good: their error is about a third the size of the
random noise in the spectra.

**Discrete cosine transform: a clear win for the LCN.** The LCN was far
more accurate. Its average error was 0.022, against 0.345 for the
Butterfly at its best setting. There is room to go further: with four
more layers and 350 epochs instead of 100, three more LCN runs averaged
an error of about 0.001, and two of them ended below that. They took
about 3 minutes each. The Butterfly was not given extra weights or
training, because it is so slow to run: at its present size, 350 epochs
would take about 2 hours.

**Walsh-Hadamard transform: a clear win for the Butterfly.** One
Butterfly matrix can represent this transform perfectly, and in all
three runs it learned the exact answer, to within rounding error. The
LCN came close, with an average error of 0.024, but it needed 20 times
as many weights. Here too it can go further: with 350 epochs and more
tuning, the same LCN brought its average error down to 0.008, in under 2
minutes a run. The Butterfly is still exact.

**Training time: the LCN was 44 to 59 times faster.** The second chart
shows how long each network took to train. The times compare the two
programs as we ran them: the HypercubeLCN code, and a network built on
the Butterfly authors’ code.

![Bar chart of training time, shorter is better. Raman baseline, 250 epochs: LCN 1 minute 52 seconds, Butterfly with 12 matrices 1 hour 51 minutes. Discrete cosine transform, 100 epochs: LCN 41 seconds, Butterfly with 20 matrices 34 minutes. Walsh-Hadamard transform, 100 epochs: LCN 44 seconds, Butterfly with 20 matrices 32 minutes.](lcn_vs_butterfly_time.png)

## Conclusion

What sets the LCN apart is not its wiring, which it shares with the
Butterfly, but what it does with it. A Butterfly matrix combines
positions in pairs, one connection at a time. Every layer of the LCN
reads all of a position’s connections at once and looks back at the
layers before it.

Our three tasks show where each approach belongs. The Walsh-Hadamard
transform is made of exactly the steps a Butterfly matrix takes, and
there the Butterfly could not be beaten: it was small, and it was exact.
On the cosine transform one matrix was not enough, and even a long chain
of them fell well short of the LCN. On the Raman spectra, the practical
problem of the three, the LCN won narrowly.

So the choice comes down to the problem. When one Butterfly matrix fits
it exactly, use the Butterfly. Otherwise, the LCN is the one to try
first. At similar sizes it was at least as accurate as the Butterfly,
and it trained in a small fraction of the time the Butterfly took.

## References

[1] Tri Dao, Albert Gu, Matthew Eichhorn, Atri Rudra and Christopher Ré.
“Learning Fast Algorithms for Linear Transforms Using Butterfly
Factorizations.” *Proceedings of the 36th International Conference on
Machine Learning*, PMLR 97, pages 1517–1527, 2019.
[arXiv:1903.05895](https://arxiv.org/abs/1903.05895)

[2] Tri Dao, Nimit S. Sohoni, Albert Gu, Matthew Eichhorn, Amit Blonder,
Megan Leszczynski, Atri Rudra and Christopher Ré. “Kaleidoscope: An
Efficient, Learnable Representation For All Structured Linear Maps.”
*International Conference on Learning Representations*, 2020.
[arXiv:2012.14966](https://arxiv.org/abs/2012.14966)

## Definitions

| Term | Meaning |
|------|---------|
| LCN | Locally connected network: the hypercube network this report is about. |
| Butterfly matrix | A large matrix built from a series of simple steps, each of which combines positions in pairs. |
| dim | The size of the hypercube. A network of dim 11 has 2<sup>11</sup> = 2,048 positions, and one of dim 10 has 1,024. |
| z_max | The number of layers in the LCN. |
| Bias | A trained constant added at each position after a Butterfly matrix. |
| Skips | Connections that add a matrix’s input to its output, which makes long chains of matrices easier to train. |
| Baseline | The slowly varying background beneath the peaks of a Raman spectrum. |
| Counts | The unit of intensity in a Raman spectrum. |
| Epoch | One pass through all the training examples. |
| Error | Root-mean-square error: the typical size of the difference between the network’s answer and the correct one. |
| Discrete cosine transform | A transform that describes a list of numbers as a sum of cosine waves. DCT-II is its most common form. |
| Walsh-Hadamard transform | A similar transform that uses square waves in place of cosines. |
