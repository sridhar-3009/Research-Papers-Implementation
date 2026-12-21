# 003. Minsky & Papert (1969): what a perceptron can never do

**Book:** *Perceptrons: An Introduction to Computational Geometry*, MIT Press. I only worked with the **Introduction** (chapter 0), plus the well-known parity result. [MIT Press page](https://mitpress.mit.edu/9780262631112/perceptrons/)
**My code:** [Minsky_Papert.ipynb](Minsky_Papert.ipynb)

> **In one sentence:** a perceptron adds up small pieces of evidence, and some simple questions can never be answered that way, no matter how you train it.

## Why this book matters

After Rosenblatt, people expected a lot from perceptrons. Minsky and Papert did something different: instead of building another machine, they **proved** what it can and cannot do. The book is often blamed for the first "AI winter".

## One unit is one straight line

A unit says YES when $w_1x_1 + w_2x_2 > \theta$. The border between YES and NO is a straight line. (With more inputs: a flat plane.)

![Lines](../../images/003-lines.png)

For AND and OR a line exists. For XOR it does not. The proof is short. Suppose the weights exist:

| Point | Must be | So |
|---|---|---|
| (0,0) | NO | $\theta \ge 0$ |
| (1,0) | YES | $w_1 > \theta$ |
| (0,1) | YES | $w_2 > \theta$ |
| (1,1) | NO | $w_1 + w_2 \le \theta$ |

Adding the two YES lines gives $w_1+w_2 > 2\theta \ge \theta$. This contradicts the last line, so the weights don't exist.

**Impossible is stronger than "it did not learn".** In the notebook I use a linear program, which either finds weights or shows there are none. So I am not blaming a bad training run.

## Better features help

Add one more feature, $x_1x_2$ ("both are on"). Then

$$\text{XOR} = 1 \iff x_1 + x_2 - 2x_1x_2 > 0.5$$

Check: (0,0) gives 0, (1,0) and (0,1) give 1, (1,1) gives 1 + 1 − 2 = 0. ✔

![XOR in 3D](../../images/003-xor3d.png)

So the real question is **how complicated the features must be**. The number of points a feature looks at is called its **order**. XOR needs order 2.

## Parity needs to see everything

Parity asks: is the number of black points odd? I gave the perceptron every possible feature that looks at up to $k$ points:

![Parity](../../images/003-parity.png)

It only works when $k = n$, so when a feature looks at the **whole** input. For a picture with a million pixels this is hopeless.

## Convex is easy, connected is hard

**Is the shape convex?** Take three points on a line. If the outer two are black and the middle one is white, the shape has a dent. Small tests with 3 points are enough:

![Convex](../../images/003-convex.png)

**Is the shape connected (one piece)?** For us this feels equally easy. But small tests can't do it:

![Ladder](../../images/003-ladder.png)

1. On the left there are two pieces, so some test must say "not connected". It only sees the orange points.
2. I add a bar where the test is not looking. Now it is one piece.
3. The test sees the same thing as before, so it still says "not connected". Wrong!

However many points the test looks at, I can make the picture bigger and find a free place. The book calls connectedness a **global** property.

This picture is about tests that must all agree. The book later proves a similar limit for weighted votes too.

## What I found

| Claim | My result |
|---|---|
| XOR is impossible for one unit | yes, the linear program finds no solution |
| XOR works with order 2 | yes |
| Parity of n points needs order n | yes for n = 2 to 6 (the book proves it for all n) |
| Convexity can be checked with 3 points | yes on my shapes (I only test exact midpoints) |
| Connectedness cannot be checked locally | yes, the ladder fools the test |

## What the book does *not* say

It is often told as "they proved neural networks are useless". They proved limits for perceptrons with **one layer of fixed, limited features**. A network with hidden layers can do XOR, we already did it in paper 001. The problem in 1969 was that nobody had a good way to **train** hidden layers. That is paper 004.

## Questions to check yourself

1. Why can't one line separate XOR? Say it without formulas.
2. Why is "more training" not a solution for parity with small features?
3. In the ladder picture, what if the test could look at every point?
