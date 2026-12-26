# Learning AI by rebuilding its papers

I am working through 103 AI research papers in order, from the first artificial neuron (1943) to today's language models. For each paper I wrote the main idea in code from scratch and explained it in my own words.

Every paper folder has two files:

- **README.md**: the idea, the math with small examples, graphs, and what I found
- **one notebook (.ipynb)**: the code, already executed, so you can see all results without running it

## How to read this

Start at the top. Each paper mostly needs only the ones before it, so the order is also a course. If you are new, stages 1, 2 and 3 are the base for everything else. After that you can jump to the topic you like.

My experiments are small on purpose, because they have to run on a normal laptop. So I check the **ideas** of the papers, not their big numbers. Every README has a table "What I found". When something did not match the paper, it says so, and numbers from the paper are marked as such.

Several toy tasks were too easy or too hard at first, so I changed their settings after a first try. Most comparisons are only 1 to 4 runs. So read my numbers as pictures of how an idea works, not as proof.

## The papers

I add one or two papers every day. Done so far: 8 of 103.

### Stage 1: Foundations

What is a neural network, and how does it learn?

| # | Paper | Main idea |
|---|---|---|
| [001](01-Foundations/001-McCulloch-Pitts-1943) | McCulloch & Pitts (1943) | the first artificial neuron |
| [002](01-Foundations/002-Rosenblatt-1958) | Rosenblatt (1958) | the perceptron, a network that learns |
| [003](01-Foundations/003-Minsky-Papert-1969) | Minsky & Papert (1969) | what a perceptron can never do |
| [004](01-Foundations/004-Rumelhart-Hinton-Williams-1986) | Rumelhart, Hinton & Williams (1986) | backpropagation |
| [005](01-Foundations/005-Du-et-al-2022) | Du et al. (2022) | 70 years of perceptrons in one survey |

### Stage 2: Training deep networks

The tricks that make backpropagation work in practice.

| # | Paper | Main idea |
|---|---|---|
| [006](02-Training-Deep-Networks/006-LeCun-et-al-1998-Efficient-BackProp) | LeCun, Bottou, Orr & Müller (1998) | how to make backprop work |
| [007](02-Training-Deep-Networks/007-Glorot-Bengio-2010-Difficulty-Training-Deep-FF) | Glorot & Bengio (2010) | Xavier initialization |
| [008](02-Training-Deep-Networks/008-Sutskever-et-al-2013-Initialization-and-Momentum) | Sutskever, Martens, Dahl & Hinton (2013) | momentum |

## Run it yourself

```bash
pip install numpy scipy matplotlib scikit-learn torch jupyter
jupyter notebook
```

Then open any notebook and choose "Run all". The PDFs of the papers are not in this repository. [SOURCES.txt](SOURCES.txt) lists where I downloaded them.
