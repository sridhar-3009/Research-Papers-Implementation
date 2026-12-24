# 005. Du et al. (2022): 70 years of perceptrons in one survey

**Paper:** Ke-Lin Du, Chi-Sing Leung, Wai Ho Mow, M. N. S. Swamy, *Perceptron: Learning, Generalization, Model Selection, Fault Tolerance, and Role in the Deep Learning Era*, Mathematics 10, 4730. [doi link](https://doi.org/10.3390/math10244730) (open access)
**My code:** [Perceptron_Survey.ipynb](Perceptron_Survey.ipynb)

> **In one sentence:** stacking neurons makes them powerful, and the hard part is training them fast, without overfitting, and in a robust way.

## Why I read this one

It is a survey, so there is no single new method. It collects ideas from hundreds of papers. I used it to repeat papers 001 to 004 and to prepare for the deep learning papers. I chose one small experiment per topic.

```mermaid
flowchart TD
    P["Perceptron"] --> L["Learning<br/>GD, momentum, RProp, LM"]
    P --> G["Generalization<br/>weight decay"]
    P --> M["Model selection<br/>pruning"]
    P --> F["Fault tolerance<br/>broken units"]
```

## 1. One layer: two rules that look the same

| | Perceptron (1958) | LMS / Adaline (1960) |
|---|---|---|
| update | $w \leftarrow w + \eta\,(d - \text{step}(w\cdot x))\,x$ | $w \leftarrow w + \eta\,(d - w\cdot x)\,x$ |
| error used | right or wrong | how far away |
| if a line can separate the data | finds one, guaranteed | finds the least squares line |
| if not | **never stops moving** | becomes calm |

**Example of one perceptron step:** $w = (0, 0, -1)$, input $(1, 1, 1)$ (the last 1 is the bias), target 1, η = 1. The sum is −1, so the output is 0, which is wrong. New $w = (0,0,-1) + (1,1,1) = (1,1,0)$. Now the sum is 2. Correct.

My two clouds overlap, so no line is perfect:

![One layer](../../images/005-onelayer.png)

## 2. Faster training

All of them go downhill on the same error, but they choose the step in different ways.

- **Gradient descent:** step = −η · slope.
- **Momentum:** also keep 90% of the last step. If the slope stays the same, the step grows up to 1/(1 − 0.9) = 10 times.
- **RProp:** use only the **sign** of the slope. Each weight has its own step size, ×1.2 if the sign stays the same, ×0.5 if it flips (we jumped over the minimum).
- **Levenberg-Marquardt (LM):** also use the curvature. Solve $(J^TJ + \lambda I)\,\Delta = -J^T r$.

**Why curvature helps, with one weight:** $E = 3(w-2)^2$, start at $w=0$. The slope is −12 and the curvature is 6. Step = 12/6 = 2, and we land exactly on the minimum. Gradient descent with η = 0.1 only moves 1.2.

![Optimizers](../../images/005-optimizers.png)

| XOR, 10 starts | GD | Momentum | RProp | LM |
|---|---|---|---|---|
| median epochs | 1750 | 217 | 50 | **5** |

One LM epoch is more expensive though. With $P$ weights it solves a $P \times P$ system. That is fine for 50 weights and impossible for a billion, so deep learning uses methods like Adam (paper 011).

## 3. Overfitting

15 noisy points, 61 weights:

![Overfitting](../../images/005-overfit.png)

Without a rule against it, the network goes through every point, also through the noise. **Weight decay** adds a price for big weights:

$$E' = E + \lambda\sum w^2$$

Big weights make sharp curves, small weights make smooth ones. The training error goes **up** (0.000 → 0.103) but the error against the true curve goes **down** (0.288 → 0.014).

## 4. The paper's own experiment: Iris

150 flowers, 3 species, a 4-4-3 network.

![Iris](../../images/005-iris.png)

| | my training MSE | paper | my test accuracy | paper |
|---|---|---|---|---|
| RProp | 0.028 | 0.025 | 98.3% | 96.0% |
| LM | 0.002 | 0.007 | 99.3% | 100% |

The order is the same as in the paper: LM reaches the lowest error. I would not read much into the test accuracy, since the test set has 30 flowers and one mistake is 3.3%. I used 10 runs and 2 of the paper's 8 methods (plus GD and momentum); the paper used 50 runs.

## 5. How big should the network be?

Train a big network, then remove the smallest weights:

![Pruning](../../images/005-prune.png)

About 40% of the weights can go and almost nothing happens. If I remove random weights, it breaks quickly. (Optimal Brain Damage, described in the survey, also looks at the curvature to choose better.)

## 6. Fault tolerance

What if a hidden unit breaks? If random units are switched off **during training**, the network learns to share the work:

![Faults](../../images/005-fault.png)

With 3 of 12 units dead: 93% against 69%. This is almost the same idea as **dropout** (paper 009).

## What I found

- Better training methods can save a factor of hundreds in epochs.
- Low training error can be a bad sign. Always test on new data.
- Networks usually have more weights than they need.

## Questions to check yourself

1. Why does the perceptron rule never stop when the classes overlap?
2. RProp ignores how big the gradient is. Why can this help in deep networks? (Look at the vanishing gradient in paper 004.)
3. Why does weight decay make the curve smoother?
