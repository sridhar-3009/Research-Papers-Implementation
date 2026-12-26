# 007. Glorot & Bengio (2010): Xavier initialization

**Paper:** *Understanding the difficulty of training deep feedforward neural networks*, AISTATS 2010. [pdf](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf)
**My code:** [Xavier_Initialization.ipynb](Xavier_Initialization.ipynb)

> **In one sentence:** in a deep network the signal shrinks a little in every layer until nothing is left, and if we choose the starting weights correctly, it stays the same size.

## The question

Around 2010 deep networks only worked with a complicated "pre-training". Normal training from random weights gave bad results. Why? The authors did not guess. They **looked** at the activations and gradients of every layer. I like this approach.

## The problem in one picture

These are the outputs of 5 tanh layers **before any training**:

![Activations](../../images/007-activations.png)

With the old starting rule (orange) the outputs shrink to 0. In layer 5 almost every image looks the same.

## The math

### Going up

A unit computes $s = \sum_i w_i x_i$ with $n_{in}$ inputs. Weights and inputs are random with mean 0. Then variances multiply inside a product and add up in a sum:

$$Var(s) = n_{in}\cdot Var(W)\cdot Var(x)$$

So each layer multiplies the variance by $n_{in} Var(W)$. With $L$ layers it is this number to the power of $L$. If it is below 1, the signal vanishes. If it is above 1, it explodes.

**The old rule** was $W \sim U[-\frac1{\sqrt n}, \frac1{\sqrt n}]$. A uniform distribution on $[-a,a]$ has variance $a^2/3$, so

$$n\cdot Var(W) = n\cdot\frac{1}{3n} = \frac13$$

**Every layer throws away two thirds of the variance.** After 5 layers only $(1/3)^5 = 0.4\%$ is left.

### Going down

The gradient has the same problem in the other direction, but with the number of outputs: $n_{out}\cdot Var(W)$.

### The fix

We want $n_{in}Var(W) = 1$ **and** $n_{out}Var(W) = 1$. Both together are only possible if the layers have the same size, so the paper takes the middle:

$$Var(W) = \frac{2}{n_{in}+n_{out}} \quad\Rightarrow\quad W \sim U\left[-\frac{\sqrt6}{\sqrt{n_{in}+n_{out}}},\ \frac{\sqrt6}{\sqrt{n_{in}+n_{out}}}\right]$$

**Example:** from 500 to 500 units, the limit is $\sqrt6/\sqrt{1000} = 0.077$. The old rule gives $1/\sqrt{500} = 0.045$.

It looks like a small difference, but it happens again in every layer:

![Signal and gradient](../../images/007-gradients.png)

The dotted line is the theory (× √(1/3) per layer), and my measurement is right next to it.

## Which activation function?

![Functions](../../images/007-functions.png)

| | slope in the middle | centered? | becomes flat |
|---|---|---|---|
| sigmoid | 0.25 | no | fast |
| tanh | 1 | yes | fast |
| softsign x/(1+\|x\|) | 1 | yes | slowly |

Sigmoid has a special problem. At the start, the lower layers give useless features, so the output layer tries to switch them off by pushing the top layer to 0. For tanh, 0 is the middle, no problem. For sigmoid, 0 is the flat end, and the gradient dies there.

## Training

![Training](../../images/007-training.png)

Full lines are Xavier, dashed lines are the old rule.

| 5 hidden layers | training loss after 12 epochs | test accuracy |
|---|---|---|
| sigmoid | 2.302 (= guessing) | 9.0% |
| tanh, old | 0.005 | 97.4% |
| **tanh, Xavier** | **0.002** | **98.3%** |
| softsign, old | 0.033 | 97.0% |
| softsign, Xavier | 0.004 | 98.3% |

## What I found

| Claim | My result |
|---|---|
| The old rule shrinks the signal by √(1/3) per layer | yes: 0.36 → 0.04 in 5 layers |
| Xavier keeps the size | almost: 0.31 → 0.23 |
| Average singular value of the Jacobian is 0.5 (old) and 0.8 (Xavier) | yes: 0.49 and 0.80 |
| Weight gradients are equal in all layers anyway | yes, surprising but true |
| Xavier trains faster | yes |
| Sigmoid is bad in deep networks | yes, it learned nothing |
| The top sigmoid layer falls to 0 | only partly: from 0.50 to 0.37 in my short training |

My digits are much easier than the paper's datasets, so the differences in accuracy are small.

## What came later

For ReLU half of the outputs are 0, so half of the variance is lost. He et al. (2015) use $Var(W) = 2/n_{in}$. Batch normalization (paper 012) keeps the size right **during** training, not only at the start.

## Questions to check yourself

1. Each layer multiplies the variance by 1.5. What happens after 20 layers?
2. Why does the backward direction use $n_{out}$ and not $n_{in}$?
3. Compute the Xavier limit for a layer from 64 to 100 units.
