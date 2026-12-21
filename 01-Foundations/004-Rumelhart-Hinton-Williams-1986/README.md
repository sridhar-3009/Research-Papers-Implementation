# 004. Rumelhart, Hinton & Williams (1986): backpropagation

**Paper:** *Learning Representations by Back-Propagating Errors*, Nature 323, 533–536. [doi link](https://doi.org/10.1038/323533a0)
**My code:** [Backpropagation.ipynb](Backpropagation.ipynb)

> **In one sentence:** measure how wrong the output is, send that error backwards through the network to see how much each weight is to blame, and change every weight a little.

## Why this paper matters

The story so far: networks can compute anything, but by hand (001). They can learn, but only the last layer (002). Without good features, many things are impossible (003). So we need to **learn the features**, and this paper shows how. Almost every neural network today is trained this way.

## The problem with hidden units

For an output unit we know the right answer. For a hidden unit nobody tells us what it should do. Backprop asks a better question: *if this hidden unit were a bit more active, would the final error go up or down?* That is a derivative, and the chain rule gives it to us.

```mermaid
flowchart LR
    X["input"] -->|"1. forward"| H["hidden"] -->|"1. forward"| O["output"] --> E["2. error"]
    E -. "3. blame" .-> O
    O -. "3. blame" .-> H
    H -. "4. change the weights" .-> X
```

## The math

**Forward.** Each unit adds its inputs and squeezes the result between 0 and 1:

$$x_j = \sum_i y_i\,w_{ji} \qquad\qquad y_j = \frac{1}{1+e^{-x_j}}$$

**Error.** $E = \frac12\sum (y-d)^2$, where $d$ is the right answer.

**Backward.** The slope of the sigmoid is $y(1-y)$. I write $\delta$ for the blame of a unit:

$$\delta_{out} = (y-d)\,y(1-y) \qquad\qquad \delta_{hidden} = \Big(\sum_{next}\delta_{next}\,w\Big)\,y(1-y)$$

The sum is there because a hidden unit influences **all** units above it, so it collects blame from all of them.

**Update.** Every weight connects an input $y_i$ to a unit with blame $\delta_j$:

$$\frac{\partial E}{\partial w_{ji}} = \delta_j\,y_i \qquad\qquad \Delta w(t) = -\varepsilon\frac{\partial E}{\partial w} + \alpha\,\Delta w(t-1)$$

The last part is **momentum**: keep some of the previous step, like a ball rolling downhill.

### Example by hand

The smallest network: one input, one hidden unit, one output, no bias. Input = 1, target = 1, both weights = 0.5, ε = 1, no momentum.

| Step | Calculation | Result |
|---|---|---|
| hidden | σ(0.5 · 1) | h = 0.622 |
| output | σ(0.5 · 0.622) | o = 0.577 |
| error | ½(0.577 − 1)² | E = 0.0894 |
| blame of the output | (0.577 − 1) · 0.577 · 0.423 | δₒ = −0.1032 |
| blame of the hidden unit | −0.1032 · 0.5 · 0.622 · 0.378 | δₕ = −0.0121 |
| new w₂ | 0.5 + 0.1032 · 0.622 | 0.5642 |
| new w₁ | 0.5 + 0.0121 · 1 | 0.5121 |
| new output | | o = 0.587, E = 0.0852 |

The error went down. Also look at the blame: the hidden unit got about 8 times less than the output. Remember this for later.

## Experiment 1: is it symmetric?

6 bits go in. Does the pattern read the same backwards? One single bit tells you nothing, so hidden units are needed. The network has only 2 of them.

![Learning curves](../../images/004-symmetry.png)

For a long time nothing seems to happen, then it suddenly works. 4 of my 10 starts never got out of the flat part.

The best part is what the hidden units learned:

![Weights](../../images/004-weights.png)

- Mirror positions have **opposite** weights (−6.4 and +6.4). In a symmetric pattern they cancel to 0.
- The sizes are 3.2, 6.4, 12.8, which is **1 : 2 : 4**. Like binary numbers, they can never cancel by accident.

The paper shows the same solution. Nobody programmed it.

## Experiment 2: family trees

Two families, one English and one Italian, with the same structure. The question is like "Colin, aunt?" and the answer is "Margaret and Jennifer". Every person has to be described by only 6 numbers.

![Family codes](../../images/004-family.png)

The input never says who is English. But one unit follows nationality with a correlation of 0.93, and another follows the generation (0.71). These numbers are for one network (the best of my 10). The network found these properties because they help to answer. This is a **learned representation**, the same idea as today's word embeddings.

## Why deep networks were still hard

The slope $y(1-y)$ is never bigger than 0.25. So at every layer the blame gets smaller:

![Vanishing gradient](../../images/004-vanishing.png)

With 8 layers and small weights, the first layer gets a gradient about 176,000 times smaller than the last one. This is the **vanishing gradient**, and papers 006, 007 and 012 fight against it.

## What I found

| In the paper | My result |
|---|---|
| Backprop gives the right gradients | yes, difference to the slow method < 10⁻¹¹ |
| Symmetry is solved with 2 hidden units | yes, in 6 of 10 starts |
| Weights 1 : 2 : 4 with opposite signs | yes, 1 : 2.0 : 3.98 |
| Family trees: the 4 unseen questions are all correct | **not really**: 14 of 40 over 10 runs (best run 3 of 4) |
| Family tree training settings | **did not work for me**: 0% learned with small weights ±0.3 and decay 0.2%. I used ±1.0, ε = 0.05 and less decay, and got 88 to 97% of the training questions |

The paper reports one run with only 4 test questions, so I think luck plays a role there. 14 of 40 is still far above guessing.

## Limits

- It can get stuck (4 of 10 times in my symmetry test).
- The authors say it is probably **not** how a brain learns.

## Questions to check yourself

1. Why is the hidden blame a **sum**?
2. Redo the example with target 0. In which direction does w₂ move?
3. What happens if all weights start with exactly the same value?
4. Why would the weights 1 : 2 : 3 fail for symmetry? (Hint: 1 + 2 − 3.)
