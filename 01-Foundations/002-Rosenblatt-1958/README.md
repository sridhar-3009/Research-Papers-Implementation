# 002. Rosenblatt (1958): the perceptron, a network that learns

**Paper:** *The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain*, Psychological Review 65(6), 386–408. [doi link](https://doi.org/10.1037/h0042519)
**My code:** [Rosenblatt_Perceptron.ipynb](Rosenblatt_Perceptron.ipynb)

> **In one sentence:** connect a network at random, then let experience decide how much each unit's vote counts, and it learns to recognize patterns.

## Why this paper matters

In paper 001 a human chose every weight. Rosenblatt said real brains cannot be wired that perfectly. He asked: can a **randomly** wired network still learn? The answer is yes, and this was one of the first machines that learned from examples.

## The idea

Memory is not a picture stored somewhere. Memory is **changed connections**.

```mermaid
flowchart LR
    R["Retina<br/>points are on or off"] -- "random, never changes" --> A["A-units<br/>random feature detectors"]
    A -- "values V, LEARNED" --> O["Responses<br/>the strongest wins"]
```

![The machine](../../images/002-machine.png)

1. The picture falls on the retina.
2. Each A-unit looks at a few random points. Blue points vote for, orange points vote against. It fires if (blue on) − (orange on) ≥ θ.
3. Only a few A-units fire. They are the "fingerprint" of the picture.

## The math

### How often does an A-unit fire?

Say a unit has $x$ excitatory and $y$ inhibitory points, and a fraction $R$ of the retina is lit. Each point is lit with probability $R$, like flipping a coin. So the number of lit points follows the binomial distribution, and

$$P_a = \sum_{e-i \ge \theta} P(e \text{ excitatory lit}) \cdot P(i \text{ inhibitory lit})$$

**Example:** $x=y=5$, $\theta=3$, $R=\frac12$. There is a nice trick: count the inhibitory points that are **dark** instead. Then "e − i ≥ 3" becomes "at least 8 heads in 10 coin flips":

$$P_a = \frac{\binom{10}{8}+\binom{10}{9}+\binom{10}{10}}{2^{10}} = \frac{45+10+1}{1024} = 0.0547$$

So about 5% of the units fire. My simulation agrees with the formula:

![Formula vs simulation](../../images/002-firing.png)

### How does it learn?

I use the paper's **γ rule**. When the machine should give response $r$, look at the A-units that belong to $r$:

- active units: $V \leftarrow V + 1$
- silent units: $V \leftarrow V - \dfrac{n_{on}}{n_{off}}$

**Example:** 10 units, 2 active. The 2 active ones get +1 each (total +2). The 8 silent ones lose 2/8 = 0.25 each (total −2). The sum stays the same, so a response that is trained more often does not win just because of that.

To answer, the machine averages the values of the active units for each response, and the bigger average wins.

## Memorizing is not the same as learning

![Learning curves](../../images/002-learning.png)

- **Left, random patterns:** it memorizes a few, then they start to disturb each other. On new patterns it is at 50%, which is guessing. There is no rule to learn.
- **Right, two real classes:** the two curves meet. The machine has learned the class, not the single examples.

Why does this work? Two examples of the same class share many active A-units, so when one is learned, the other one profits too.

## The memory is spread out

I destroyed A-units after training:

![Damage](../../images/002-damage.png)

With half of the units gone, accuracy only drops from 98.7% to 94.9%. No single unit holds a memory.

## Where it fails

Square or circle? Easy if the shape never moves, almost guessing if it can move by 1 pixel:

![Shapes](../../images/002-shapes.png)

A moved shape lights other points, so other A-units fire, and the old experience does not help. CNNs (paper 013) solve this.

## What I found

| Claim in the paper | My result |
|---|---|
| Formula (1) for the firing probability | matches the simulation |
| Recall of random patterns drops towards chance | yes: 1.00 → 0.76 after 1000 patterns |
| No generalization without classes | yes: about 0.50 |
| With classes, recall and generalization meet | yes: both 0.99 after 1000 patterns |
| Damage causes a small general loss | yes |

I did not redo the paper's equations 5 to 11, because they are not readable in the scan I have. I measured those curves by simulation instead.

## Limits

- Only the last layer learns. The features are random and never get better (fixed in paper 004).
- It cannot handle relations such as "left of". Rosenblatt says this himself, and paper 003 goes much further.

## Questions to check yourself

1. Compute $P_a$ for $x=y=5$, $\theta=5$, $R=\frac12$. (Answer: 1/1024.)
2. Why does recall get worse when more random patterns are learned?
3. Why is it good that only about 5% of the A-units fire?
