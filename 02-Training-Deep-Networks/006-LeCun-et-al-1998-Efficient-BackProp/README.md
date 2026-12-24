# 006. LeCun, Bottou, Orr & Müller (1998): how to make backprop work

**Paper:** *Efficient BackProp*, in *Neural Networks: Tricks of the Trade*, Springer. [pdf](http://yann.lecun.com/exdb/publis/pdf/lecun-98b.pdf)
**My code:** [Efficient_BackProp.ipynb](Efficient_BackProp.ipynb)

> **In one sentence:** backprop is correct but picky, and with a few simple tricks (normalized inputs, good starting weights, the right learning rate) it becomes fast and reliable.

## Why I read this one

In paper 004 my family tree network learned **nothing** until I changed the starting weights. I fixed it by trying things. This paper explains what I was actually doing.

## The main idea: curvature

Imagine the error as a landscape and the weights as a position in it. Near a minimum it looks like a bowl. With one weight the bowl is

$$E = \tfrac12 h\,w^2$$

where $h$ is the **curvature**, so how steep the bowl is. The slope is $hw$, and one step of gradient descent gives

$$w_{new} = w - \eta\,h\,w = (1-\eta h)\,w$$

So every step multiplies the distance to the goal by $(1 - \eta h)$.

**Example** with $h = 4$, starting at distance 1:

| η | factor 1 − ηh | distances | what happens |
|---|---|---|---|
| 0.05 | 0.8 | 1, 0.8, 0.64, … | slow |
| 0.25 | 0 | 1, 0 | one step! |
| 0.45 | −0.8 | 1, −0.8, 0.64, … | bounces, but arrives |
| 0.52 | −1.08 | 1, −1.08, 1.17, … | explodes |

![Learning rates](../../images/006-rates.png)

The rule: **the learning rate must be smaller than 2/h.**

## Trick 1: normalize the inputs

With many weights, every direction has its own curvature, but there is only one learning rate. The steepest direction decides how big it can be. The flat directions then have to crawl. The important number is

$$\text{condition number} = \frac{h_{max}}{h_{min}}$$

For a linear neuron the curvature matrix is $H = \langle xx^T\rangle$. It depends **only on the data**. So if the data is badly scaled, training is slow, and we can fix it before we even start.

![Raw and normalized inputs](../../images/006-normalize.png)

For each input: subtract the mean, divide by the standard deviation. That's all.

There is another nice argument for the mean. The gradient of a weight is (error) × (input). If all inputs are positive, all weights of a neuron must go up together or down together. To move one up and one down, it must zig-zag.

## Trick 2: update often

Real data repeats itself. If 1000 examples are really 50 examples copied 20 times, then batch training computes the same thing 20 times and makes one step. Stochastic training (SGD) makes 1000 small steps.

![SGD vs batch](../../images/006-sgd.png)

## Trick 3: starting weights

A unit adds $m$ inputs with variance 1, using weights with variance $\sigma^2$. Variances add up, so the sum has variance $m\sigma^2$. We want 1:

$$m\sigma^2 = 1 \quad\Rightarrow\quad \sigma = \frac{1}{\sqrt m}$$

**Example:** 400 inputs → σ = 1/20 = 0.05.

![Starting weights](../../images/006-init.png)

## Trick 4: a centered activation function

Trick 1 should be true for **every** layer, not only the first one. The sigmoid gives numbers between 0 and 1, which are never centered. Tanh is centered at 0. The paper uses $1.7159\tanh(\frac23x)$, where the numbers are chosen so that $f(1) = 1$.

Also: use targets like ±1 that the output can really reach. If the target is at the very end of the curve, the weights grow forever.

## All together

Digits (8×8 pixels), 3 hidden layers of 50 units, best of 5 learning rates for each row:

![All tricks](../../images/006-tricks.png)

## What I found

| Claim | My result |
|---|---|
| Above 2/h training explodes | yes |
| Normalized inputs make it faster | yes: solved in 1 step, the raw data was still not there after 60 |
| SGD is faster on repeated data | yes: after 1 epoch 0.011 against 0.885 |
| The tricks help on a real task | yes: 12% → 97% |
| Each trick helps alone | **no**: the $1/\sqrt m$ weights did nothing while I still used the sigmoid (68% → 66%) |

I think the last one is because the $1/\sqrt m$ rule assumes centered inputs, and sigmoid outputs are not centered. With tanh it fits.

I did not build the paper's second-order method (stochastic diagonal Levenberg-Marquardt).

## Questions to check yourself

1. The curvature is 10. What is the biggest safe learning rate, and what is the best one?
2. Why does shifting all inputs by +3 make training slower?
3. A unit has 100 inputs. How big should its starting weights be?
