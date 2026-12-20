# 001. McCulloch & Pitts (1943): the first artificial neuron

**Paper:** *A Logical Calculus of the Ideas Immanent in Nervous Activity*, Bulletin of Mathematical Biophysics 5, 115–133. [doi link](https://doi.org/10.1007/BF02478259)
**My code:** [McCulloch_Pitts.ipynb](McCulloch_Pitts.ipynb)

> **In one sentence:** a neuron is either on or off, and a statement is either true or false, so a network of neurons can do logic.

## Why this paper matters

A neuroscientist (Warren McCulloch) and a very young logician (Walter Pitts) wanted to know how a brain, made of simple cells, can think. Their answer was the first mathematical model of a neural network. Every later network, even ChatGPT, still uses the same basic step: **add up the inputs, then decide.**

## The idea

A real neuron receives small pulses from other neurons. If enough of them arrive at the same time, it fires. It never fires "a bit": it is all or nothing. So its output is a 0 or a 1, just like false and true.

The model has five rules:

| Rule | Meaning |
|---|---|
| All or nothing | the output is 0 or 1 |
| Threshold θ | it needs at least θ votes to fire |
| Delay | a signal needs one step ("tick") to pass |
| Inhibition is a veto | one active inhibitory input blocks the neuron completely |
| Fixed wiring | nothing is learned |

## The math

$$y(t) = 1 \;\text{ if }\; \sum_i w_i\,x_i(t-1) \ge \theta \text{ and no inhibitory input is on, otherwise } 0$$

- $x_i$ is input $i$ (0 or 1)
- $w_i$ is how many synapses it makes, so how many **votes** it has
- $\theta$ is the number of votes needed

**Example.** Take θ = 2, and inputs A and B with one synapse each.

| A | B | votes | output |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 0 | 1 | 0 (not enough) |
| 1 | 1 | 2 | **1** |

This is an AND gate. If I give each input **two** synapses, one input is already enough, and the same neuron becomes OR.

![Three gates](../../images/001-gates.png)

**This is the key point of the whole field:** the weights decide what the neuron computes.

## XOR needs two layers

XOR means "exactly one of them is on". One neuron cannot do it (I tried all small weights in the notebook, and paper 003 proves it). With two layers it works:

```mermaid
flowchart LR
    A((A)) --> U["A and not B"]
    B((B)) -. veto .-> U
    B --> W["B and not A"]
    A -. veto .-> W
    U --> O["OR"]
    W --> O
    O --> Y((XOR))
```

## What these networks cannot do

If all inputs are 0, there are no votes. Since θ is at least 1, nobody fires. So **every function that should say 1 for silent inputs is impossible**, for example NOT.

With 2 inputs there are 16 possible functions. I built everything that can be built, and got exactly 8:

![Possible functions](../../images/001-functions.png)

The fix is one extra input that is always on. Today we call it the **bias**.

## The heat and cold illusion

If something cold touches you for a moment, it can feel hot. If it stays, it feels cold. The paper explains this with a small network that compares "cold now" with "cold a moment ago":

![Illusion](../../images/001-illusion.png)

On the left there was no heat at all, but "FEEL HEAT" fires. What we feel depends on the wiring and the timing, not only on the world.

## Loops give memory

If a neuron feeds itself, one pulse keeps it on until something stops it. That is one bit of memory.

![Memory](../../images/001-memory.png)

The paper also says that with loops plus a tape (external memory), such a net can compute what a Turing machine can.

## What I found

| Claim in the paper | My result |
|---|---|
| The gates of Figure 1 work with θ = 2 | yes, all truth tables match |
| Only functions with f(0,0) = 0 are possible | yes, 8 of 16 |
| Brief cold feels hot | yes, heat fires at tick 3 |
| A loop can store information | yes |

## Limits

- Every weight is chosen by hand. **Nothing is learned.** This is what paper 002 changes.
- Real neurons are messier: they get tired, and they use firing *rates*. The authors know this and call the model an idealization.

## Questions to check yourself

1. Which weights and θ give "at least 2 of 3 inputs are on"?
2. Why is NOT impossible without an always-on input?
3. How many ticks does the XOR network need for its answer, and why?
