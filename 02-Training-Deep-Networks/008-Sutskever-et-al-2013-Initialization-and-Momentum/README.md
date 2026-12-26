# 008. Sutskever, Martens, Dahl & Hinton (2013): momentum

**Paper:** *On the importance of initialization and momentum in deep learning*, ICML 2013. [pdf](https://proceedings.mlr.press/v28/sutskever13.pdf)
**My code:** [Momentum.ipynb](Momentum.ipynb)

> **In one sentence:** deep networks don't need complicated optimizers, simple SGD is enough if the starting weights are good and the momentum is strong.

## The idea

Think of a ball rolling in a long narrow valley. Plain gradient descent has no memory: in every step it looks at the slope and moves a little. A ball has speed. If it keeps rolling in the same direction, it gets faster. If the walls push it left and right, these pushes cancel.

## Two kinds of momentum

| | rule |
|---|---|
| Classical (CM) | $v \leftarrow \mu v - \varepsilon\nabla f(\theta)$, then $\theta \leftarrow \theta + v$ |
| Nesterov (NAG) | $v \leftarrow \mu v - \varepsilon\nabla f(\theta + \mu v)$, then $\theta \leftarrow \theta + v$ |

The only difference is **where** the gradient is measured. Nesterov first looks where the speed will carry it and measures there. If that place is too far up the wall, it brakes one step earlier.

![Paths](../../images/008-paths.png)

Same learning rate, 60 steps. Classical momentum crosses the valley 22 times, Nesterov only once.

## The math

### How fast can the ball get?

If the gradient $g$ stays the same, the speed grows until $v = \mu v - \varepsilon g$, so

$$v = -\frac{\varepsilon g}{1-\mu}$$

**Example:** μ = 0.9 gives 10 times bigger steps, μ = 0.99 gives 100 times.

### How much do we save?

In paper 006 the problem was the condition number κ (how narrow the valley is). Plain gradient descent needs about κ steps, momentum only about **√κ**:

![Steps](../../images/008-steps.png)

| κ | gradient descent | momentum |
|---|---|---|
| 100 | 231 steps | 44 steps |
| 10,000 | 23,026 steps | 564 steps |

### Why is Nesterov calmer?

In a direction with curvature λ the gradient is λθ. Put this into the Nesterov rule:

$$v \leftarrow \mu v - \varepsilon\lambda(\theta+\mu v) = \underbrace{\mu(1-\varepsilon\lambda)}_{\text{smaller momentum}} v - \varepsilon\lambda\theta$$

So it is classical momentum with **less momentum in steep directions** and full momentum in flat ones. Exactly what we want.

**But be careful:** if ελ > 1, this number is negative. I tried ε = 0.015, λ = 100, μ = 0.95. Classical momentum arrives (0.08), Nesterov explodes (10¹²). So the learning rate must stay below 1/λ. I did not see this warning in the paper.

## Increase the momentum slowly

At the start the gradient changes direction all the time, and a fast ball would run the wrong way. So the paper starts with μ = 0.5 and lets it grow: 0.5, 0.75, 0.83, 0.875, … up to a limit like 0.99.

## A deep autoencoder

The network must copy an image through a bottleneck of only 8 numbers (64-60-30-**8**-30-60-64):

![Training](../../images/008-autoencoder.png)

| | squared error |
|---|---|
| no momentum | 1.12 |
| CM 0.9 / NAG 0.9 | 0.63 / 0.66 |
| CM 0.99 | 0.71 |
| **NAG 0.99** | **0.51** |

![Pictures](../../images/008-pictures.png)

## The starting weights matter too

![Scale](../../images/008-scale.png)

The same training, I only multiplied the starting weights. With ×0.1 the network learns nothing, even with the best momentum. **You need both.**

The paper's "sparse initialization" is simple: every unit gets exactly 15 random incoming weights, all others are 0. So the sum has the same size, no matter how wide the layer is.

## Recurrent networks

A recurrent network multiplies its memory by the same matrix at every step. If the largest eigenvalue ρ is 0.8, after 80 steps there is $0.8^{80} \approx 10^{-8}$ left. The paper recommends ρ = 1.1:

![Memory](../../images/008-memory.png)

## What I found

| Claim | My result |
|---|---|
| Momentum needs about √κ steps | yes |
| Momentum helps deep autoencoders a lot | yes, half of the error |
| NAG is better than CM for high momentum | yes for 0.99, no difference for 0.9 |
| The size of the starting weights is critical | yes |
| ρ slightly above 1 keeps the memory | yes |

My autoencoder is tiny and each result is **one** random start, the paper trained big networks for 750,000 updates. I also did not repeat the recurrent network tasks (like adding two numbers over 80 steps), I only looked at the memory.

## Questions to check yourself

1. With μ = 0.95, how much bigger can the steps become?
2. What is the one difference between CM and NAG?
3. Why is strong momentum a problem in the first steps?
