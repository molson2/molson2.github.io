---
layout: post
title: "Programming with Priors"
date: 2026-12-01
description: "Thoughts on amortized Bayes and tabular foundation models."
---

For the last few posts I've been training small transformers on synthetic problems where the right answer is known, then checking what they actually learned. The recurring lesson is that a network can get close to the right answer while computing it the "wrong way". In the [mixture model post](https://molson2.github.io/2026/11/06/mixture-model.html), the Bayes-optimal belief depended on how many observations were in the context, and a one-layer transformer without positional information had no way to count them. It worked from the running mean instead, and its loss still came very close to the Bayes-optimal rule.

Tabular foundation models like TabPFN are trained entirely on synthetic datasets drawn from a hand-designed prior, and they predict well on real data. As the mixture model showed, though, working well doesn't tell you what procedure they actually learned. This post collects some thoughts on what a network learns from a prior, and my bet for what tabular models are doing with theirs.

## Amortized Bayesian inference

Amortized Bayesian inference is trivially the right thing. Suppose we generate training data by first drawing a task $w \sim p(w)$, then a context dataset $D$ and a query pair $(x, y)$ from that task. We train a network $q_\theta(y \mid x, D)$ by minimizing the expected log loss,

$$
\min_\theta \; \mathbb{E}_{w,\,D,\,(x,y)}\big[-\log q_\theta(y \mid x, D)\big].
$$

The best possible network is the posterior predictive,

$$
p(y \mid x, D) = \int p(y \mid x, w)\, p(w \mid D)\, dw.
$$

With squared error instead of log loss you get the posterior predictive mean. The catch is that the integral is often expensive. Even for simple models you're integrating over parameters, and for anything flexible it usually means MCMC or some variational approximation. Amortizing it means paying that cost once during pretraining, then getting inference with a forward pass (Müller et al., 2022).

Sometimes it even gets there the way you'd expect. A well-known example is bigram induction: when you train a small transformer on random Markov chains, it builds bigram counts in context, which is roughly the Bayes rule (see my [induction heads post](https://molson2.github.io/2026/07/30/induction-heads.html)). Constructive proofs show you can wire the weights by hand to do much more, like gradient descent on a linear model. The expressivity is there; whether training finds it is a different question.

## Data is the programming language

Every time I tried to cook up a "could a network learn to do X?" experiment, I ended up in the same place. Say you want a network that does regression. First you need training data that rewards doing regression, and the natural answer is lots of regression problems. Then you realize that to generate regression problems you need to draw coefficients from some distribution. Then you realize you've specified a prior. Say $w \sim N(0, \tau^2 I)$ and $y = x^\top w + \sigma\epsilon$. Then the posterior predictive mean at a query point is

$$
\hat y_q = x_q^\top\big(X^\top X + \lambda I\big)^{-1} X^\top y, \qquad \lambda = \sigma^2/\tau^2.
$$

Apply amortized Bayes, and voila: train on squared error and the network you get is an approximation to ridge regression, with the penalty set by the prior.
The same thing happens for anything else you might want. Want shrinkage? Simulate problems where parameters are concentrated near zero. Want feature selection? Simulate problems where most features don't matter. Every time, the design decision is really a choice of prior, and each of these primitives is its own piece of that prior. I'll come back to that.

So in some sense data is the programming language and the trained network is the program. With RASP (Weiss et al., 2021) you write a transformer program by hand and Tracr (Lindner et al., 2023) compiles it into weights. Here you write a prior and SGD is the compiler. Except you never see the program it produces, only how it behaves.

That's a very different way of thinking about statistics. Pretraining learns a machine that does $D \mapsto \hat f_D$. Normally the procedure is fixed and the parameters are the unknowns; here the procedure is the unknown. Classically you'd derive an estimator and prove things about it. Here the work moves to deciding what data would teach a good estimator. It also gets somewhat circular. The "right" pretraining data for a downstream problem is basically a prior for that problem, and if we knew that, we'd have most of the answer already.
## Many ways to be nearly right

The induction heads result is the tidy case, where the mechanism is the one you'd write down. Often it isn't, and part of why is that the loss barely distinguishes between many nearly equivalent algorithms. If two procedures land within the noise floor of each other, training has very little reason to prefer one, so something other than the loss ends up choosing. My suspicion is that a lot of what we call implicit bias is the network finding whichever approximation is cheapest to reach.

There's no shortage of things doing the choosing. The training distribution is one: Raventós et al. (2023) showed that when there are too many training tasks to memorize, the network stops doing Bayes over that finite set and acts as if the prior were continuous, which generalizes to tasks it never saw. The architecture is another: the mixture post's model couldn't count, so it hedged over every context length consistent with its running mean. The optimizer has its own preferences too: in the [learning dynamics post](https://molson2.github.io/2026/09/23/learning-dynamics.html), even plain least squares makes it explicit that the optimizer matters, and a linear network effectively creates its own preconditioner. **Matching the posterior predictive doesn't mean you learned the mechanism.**

## Tabular models

Lately I've been thinking more about tabular models. They seem to work well, but beyond "amortized inference" I haven't seen a convincing mechanistic account of what they're actually doing. Here are a few stories for what one might do with its pretraining prior:

1. **Literal amortized Bayes.** It computes the posterior predictive under the full kitchen-sink prior. Matching that answer is at least possible: I've trained a small TabPFN-style model on the Bayesian tree-ensemble prior behind BART, and its predictions come close to BART's MCMC posterior.
2. **Selection.** It memorizes a set of regimes and does something like Bayes over them: "hey, this data is wiggly, and I recall being trained on some wavy data."
3. **A factorized prior.** It learns the prior as roughly independent pieces, like feature relevance, smoothness, noise level, etc., infers each from context, and combines them.

My bet is mostly the third, probably mixed with some of the second, the way Raventós et al. found networks sitting between memorizing tasks and generalizing past them. These models are small relative to how many regimes a kitchen-sink prior produces. Storing the joint is expensive, storing the pieces is cheap, and the pieces generalize to combinations the model never saw. Those pieces are basically the primitives of classical ML that work well for prediction in general: feature selection, similarity, shrinkage, ensembling, etc. Heck, maybe prior factorization is just what a good learning algorithm does. Empirical Bayes and hierarchical models are arguably statisticians doing it by hand.

Having studied trees and deep networks back in the day, I'm also pretty convinced everything is a kernel method if you squint. That's true almost by construction, so the content is in how nearness gets assigned. k-NN and RBF kernels fix it up front. Neural features learn it once and freeze it. Trees make it adaptive to the response, which is a big part of why forests work (Lin and Jeon, 2006). In-context learners go one step further: **the nearness rule itself is a function of $D$**, chosen at inference time by a learned procedure. If the prior is factorized, I'd expect the kernel to be too, e.g. per-feature relevance times a bandwidth that depends on the noise level.

## What I'd like to know

If data is the programming language, a tabular prior is a big program written in pieces. My bet is that the network learns it in pieces too, and here I think we have some legs to stand on, because that's checkable. The rows of the Jacobian are the effective weights (see the [Jacobian post](https://molson2.github.io/2026/08/19/icl-regression.html)), so you can watch how nearness changes as you change the context: add an irrelevant feature, change the noise, change the design of X. One Jacobian only describes one dataset, so the procedure lives in how it changes. You can also train on a prior where two factors are correlated, say smooth functions always come with low noise, then test on the held-out combination. Literal Bayes would trust the correlation, selection would snap to the nearest regime, and a factorized learner would handle it gracefully.

I'd also like to know what role X plays. These models fit $P(X, Y)$, not just $P(Y \mid X)$, so the context Xs carry information about which regime you're in, which helps when the design is typical and hurts when it isn't. My guess is that X is one more factor, and an important one to tease out.

I haven't had much success probing any of this myself yet, even on explicit priors where we know exactly what the model should learn. On the other hand, the BART experiments have me pretty convinced these models can learn amortized inference well. Figuring out which of these stories holds is what I'll be working on next.

*Müller, Samuel, Noah Hollmann, Sebastian Pineda Arango, Josif Grabocka, and Frank Hutter. "Transformers Can Do Bayesian Inference." ICLR, 2022.*

*Raventós, Allan, Mansheej Paul, Feng Chen, and Surya Ganguli. "Pretraining Task Diversity and the Emergence of Non-Bayesian In-Context Learning for Regression." NeurIPS, 2023.*

*Lin, Yi, and Yongho Jeon. "Random Forests and Adaptive Nearest Neighbors." JASA, 2006.*

*Weiss, Gail, Yoav Goldberg, and Eran Yahav. "Thinking Like Transformers." ICML, 2021.*

*Lindner, David, János Kramár, Sebastian Farquhar, Matthew Rahtz, Thomas McGrath, and Vladimir Mikulik. "Tracr: Compiled Transformers as a Laboratory for Interpretability." NeurIPS, 2023.*
