# Next-Token Prediction from Scratch

*What a language model really is, built from nothing but counting, and the measurement that tells you how good it is.*

Every large language model, from GPT-2 to the models you chat with today, is trained to do one thing: given some text, predict what comes next. Everything else (answering questions, writing code, following instructions) is built on top of that single skill. So if you want to understand LLMs from first principles, the place to start is next-token prediction itself, stripped of neural networks, GPUs and attention.

In this post we'll build a language model with nothing but counting. It will be bad at writing Shakespeare, but it will be a genuine language model: it assigns a probability to every possible continuation, it can be trained and evaluated with exactly the same quantities used for GPT-scale models, and its failures will show precisely why neural networks were needed. This is the first post in a series where we build an LLM up one idea at a time, and every post comes with a companion repository you can run on a laptop.

## What you'll learn

- What a language model is, stated precisely as a probability distribution over sequences
- How the chain rule turns that into next-token prediction, and why generation works one token at a time
- How to train an n-gram model by counting, and why counting is the maximum-likelihood answer
- How cross-entropy and perplexity measure a language model, and what the numbers mean
- Why bigger n-gram models get worse, and what that tells us about the need for neural networks

## A language model is a probability distribution

Pick a vocabulary: the set of symbols your model works with. Modern LLMs use subword tokens; to keep things transparent we'll use single characters. A **language model** assigns a probability to every possible sequence of those symbols:

$$P(x_1, x_2, \ldots, x_T)$$

A good model gives high probability to text that looks like the language it was trained on ("To be, or not to be") and low probability to junk ("bt oo,e r ont").

Written that way it looks hopeless. There are astronomically many sequences, so we can't store a probability for each one. The trick is that any joint distribution can be factorised with the **chain rule of probability**:

$$P(x_1, \ldots, x_T) = P(x_1)\, P(x_2 \mid x_1)\, P(x_3 \mid x_1, x_2) \cdots P(x_T \mid x_1, \ldots, x_{T-1}) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$$

This is an identity, not an approximation. It says that modelling whole sequences is *exactly the same problem* as predicting each next symbol given everything before it. That's why "next-token prediction" and "language modelling" mean the same thing.

The factorisation also tells you how to generate text. Draw $x_1$ from $P(x_1)$, then $x_2$ from $P(x_2 \mid x_1)$, and so on, feeding each choice back in as context for the next. This is **autoregressive generation**, and it's why an LLM produces its answer one token at a time. I traced that loop through a real inference server in [What Happens When You Send a Prompt to an LLM?](https://theconfidenceinterval.com/what-happens-when-you-send-a-prompt-to-an-llm).

## The Markov assumption and n-gram models

The chain rule still leaves us with conditional distributions over ever-longer histories. The oldest way to make this tractable is to cut the history short. An **order-$n$ model** (an n-gram model) assumes each symbol depends only on the $n - 1$ symbols immediately before it:

$$P(x_t \mid x_1, \ldots, x_{t-1}) \approx P(x_t \mid x_{t-n+1}, \ldots, x_{t-1})$$

This is a **Markov assumption**. With $n = 1$ (a unigram model) every character is drawn independently from the overall character frequencies. With $n = 2$ (a bigram model) each character depends on the previous one. With $n = 5$ the model sees the last four characters: enough to finish most words, but not enough to remember who is speaking three lines later.

The assumption is obviously false for real language, but it makes the model finite: we need one next-character distribution per possible context, and there are at most $V^{\,n-1}$ contexts for a vocabulary of size $V$.

At the very start of a text there aren't $n - 1$ previous characters. The usual fix, and the one the companion code uses, is to pad the beginning with a special "beginning of sequence" marker that can appear in contexts but is never predicted.

## Training is counting

How should we estimate $P(c \mid h)$, the probability of character $c$ after context $h$? The obvious answer is to count. Look at every place the context $h$ occurs in the training text and see what came next:

$$\hat P(c \mid h) = \frac{\text{count}(h, c)}{\text{count}(h)}$$

The obvious answer is also the principled one: these frequencies are the **maximum-likelihood estimate**. Here's why. For one context $h$, write $n_c = \text{count}(h, c)$, $N = \sum_c n_c$ and $p_c = P(c \mid h)$. The log-likelihood of the training data contributed by this context is

$$\ell(p) = \sum_{c} n_c \log p_c \quad \text{subject to} \quad \sum_c p_c = 1$$

Add a Lagrange multiplier $\lambda$ for the constraint and set the derivative with respect to each $p_c$ to zero:

$$\frac{n_c}{p_c} - \lambda = 0 \quad\Longrightarrow\quad p_c = \frac{n_c}{\lambda}$$

Summing over $c$ gives $\lambda = N$, so $p_c = n_c / N$. Counting *is* maximum likelihood. Keep this in mind for the next post: when we replace the count table with a neural network, we'll train it by maximising exactly the same likelihood, and for a bigram model it will converge to exactly these counts.

Here's the training step from the companion repo. It walks through the text once and tallies, for each context, how often each character follows it:

```python
def fit(self, ids: list[int]) -> NGramModel:
    """Count how often each character follows each context."""
    self.counts = defaultdict(Counter)
    for context, nxt in self.contexts(ids):
        self.counts[context][nxt] += 1
    self.totals = {h: sum(c.values()) for h, c in self.counts.items()}
    return self
```

## Zero counts and smoothing

Maximum likelihood has a fatal flaw for language. Any character that never followed a context in training gets probability exactly zero. Then the probability of any new text containing that combination is zero too, because it's a product of the per-character probabilities, and a single zero wipes out the whole product. Language is full of rare combinations, so a held-out text is almost guaranteed to contain one.

The simplest fix is **add-$k$ smoothing**. Pretend every character was seen $k$ extra times after every context:

$$P_k(c \mid h) = \frac{\text{count}(h, c) + k}{\text{count}(h) + kV}$$

With $k = 1$ this is Laplace's "add-one" rule; with a small $k$ such as 0.01 it nudges unseen characters off zero without flattening everything else. Two properties are worth noticing:

- **It's still a proper distribution.** The numerators add up to $\text{count}(h) + kV$, so the probabilities sum to 1 for every context.
- **For a context never seen at all, it becomes uniform.** Both counts are zero, so every character gets $k / kV = 1/V$. The model has nothing to go on and admits it. This will matter a lot when we generate text.

The smoothed probability is one short method in the code:

```python
def prob(self, context: tuple[int, ...], nxt: int) -> float:
    """P(nxt | context) with add-k smoothing."""
    seen = self.counts.get(context)
    count = seen[nxt] if seen else 0
    total = self.totals.get(context, 0)
    denom = total + self.k * self.vocab_size
    if denom == 0:
        # k = 0 and a context never seen in training: the MLE is undefined.
        return 0.0
    return (count + self.k) / denom
```

There's a Bayesian reading too: add-$k$ is the posterior mean of a categorical distribution under a symmetric Dirichlet($k$) prior. That's a story for another day, but it's a nice sign that the hack has a principled justification.

## Measuring a language model: cross-entropy and perplexity

How do we tell a good language model from a bad one? We use the same criterion we trained with: how much probability does the model give to real text it hasn't seen? By the chain rule, the probability of a held-out sequence is a product of next-character probabilities. Products of thousands of numbers below one underflow quickly, so we work with the **average negative log-likelihood per character**, also called the **cross-entropy**:

$$H = -\frac{1}{T} \sum_{t=1}^{T} \log P(x_t \mid x_{<t})$$

Lower is better. If you measure it in base 2 it's in **bits per character**: the number of bits an ideal compressor driven by this model would need for each character. Language modelling and compression are the same problem in disguise.

The headline number people quote is **perplexity**, the exponential of the cross-entropy:

$$\text{PPL} = e^{H} = \left(\prod_{t=1}^{T} P(x_t \mid x_{<t})\right)^{-1/T}$$

Perplexity has a lovely interpretation: it's the **effective number of equally likely choices** the model is torn between at each step. A model that spreads its probability uniformly over $V$ characters has perplexity exactly $V$. A model that's always certain and always right has perplexity 1. When someone reports that a model has a perplexity of 7 on some text, they mean it's as uncertain as if it were choosing uniformly among about 7 characters each time.

Two consequences are worth stating plainly:

- **One zero probability makes perplexity infinite.** That's the unsmoothed maximum-likelihood problem, now in numbers.
- **Perplexity only compares models with the same vocabulary on the same text.** A character model and a word model are predicting different things, so their perplexities aren't comparable. Bits per character, or bits per byte, is the fairer common currency.

In code, cross-entropy is a loop over the same (context, next character) pairs used for training:

```python
def nll(self, ids: list[int]) -> float:
    """Average negative log-likelihood per character, in nats (the cross-entropy)."""
    total = 0.0
    for context, nxt in self.contexts(ids):
        p = self.prob(context, nxt)
        if p == 0.0:
            return math.inf
        total -= math.log(p)
    return total / len(ids)

def perplexity(self, ids: list[int]) -> float:
    """exp(cross-entropy): the effective number of equally likely choices per character."""
    return math.exp(self.nll(ids))
```

## Sampling, and temperature

To generate text, start from a prompt, look up the distribution for the current context, draw a character, append it, and repeat. A **temperature** $T$ reshapes each distribution before drawing:

$$p_i^{(T)} = \frac{p_i^{1/T}}{\sum_j p_j^{1/T}}$$

$T < 1$ sharpens the distribution towards the most likely characters, $T > 1$ flattens it towards uniform, and $T \to 0$ becomes greedy decoding, always taking the top character. Because $\log p_i$ plays the role of a logit, this is exactly the "divide the logits by $T$" temperature you'll meet in every LLM API.

## Worked example: character n-grams on Tiny Shakespeare

Let's put all of this together on a real corpus and ask a concrete question: **how much context should a counting model use?**

The data is Tiny Shakespeare, about 1.1 million characters of Shakespeare's plays (public domain) in the plain-text form Andrej Karpathy popularised for character-level models. It has 65 distinct characters: letters, punctuation, spaces and newlines. The companion repo downloads it once and checks its SHA-256 hash so everyone works with identical data.

I split the text **contiguously** into 80% training, 10% validation and 10% test. Shuffling characters, or even lines, would put the same speeches into every split and make the held-out numbers meaningless. For each order from 1 to 7 the script:

1. counts n-grams on the training split,
2. picks the smoothing constant $k$ from {0.001, 0.01, 0.1, 0.5, 1} that gives the lowest **validation** perplexity,
3. scores that one chosen model once on the **test** split.

Tuning $k$ on validation and reporting test keeps the final number honest: the test text plays no part in any choice.

```bash
git clone https://github.com/alanflood/llms-from-first-principles-part-1
cd llms-from-first-principles-part-1
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python scripts/evaluate.py
```

The output, on my laptop CPU:

```text
1,115,394 characters, vocabulary of 65; train 892,315 / val 111,539 / test 111,540
uniform baseline perplexity: 65

order  contexts train PPL val PPL k=0  best k  val PPL test PPL bits/char  secs
-------------------------------------------------------------------------------
    1         1     27.37       27.31   0.001    27.31    28.44     4.830   0.9
    2        66     11.59         inf     0.5    12.12    12.24     3.614   1.0
    3     1,362      6.72         inf     0.1     7.56     8.70     3.120   1.1
    4    10,902      4.64         inf     0.1     5.68     7.11     2.831   1.2
    5    46,228      3.44         inf    0.01     5.69     7.49     2.904   1.4
    6   125,234      2.84         inf    0.01     7.26     9.53     3.252   1.8
    7   245,350      2.43         inf    0.01    10.51    13.58     3.763   2.3
```

### Reading the table

**Context helps, at first.** Guessing uniformly gives a perplexity of 65. Knowing only character frequencies (order 1) gets to 28.4, because spaces and vowels are far more common than "Z" or "&". One character of context (order 2) more than halves that to 12.2, and three characters (order 4) reach 7.11 on the test set, or 2.83 bits per character. The model is choosing among about seven characters at a time instead of 65.

**Unsmoothed models are useless on new text.** The "val PPL k=0" column is the pure maximum-likelihood model. From order 2 onwards it's infinite: somewhere in the 111,539 validation characters there's a pair of characters that never occurred together in training, and one zero probability is enough. Order 1 survives only because all 65 characters appear in the training split.

**Then more context makes things worse.** Look at the training and validation columns side by side. Training perplexity falls all the way down: by order 7 the model has memorised its training text so well that it's choosing among about 2.4 characters. Validation perplexity bottoms out at order 4 or 5 and then climbs, reaching 13.58 on test at order 7, worse than order 3. This is overfitting, and the "contexts" column shows the cause. An order-7 model has 245,350 distinct contexts but only 892,315 training characters, so most contexts have been seen just a handful of times. On new text the model keeps meeting six-character contexts it has never seen, where smoothing can only shrug and predict uniformly.

**The chosen $k$ shrinks as the order grows.** Low-order contexts are seen thousands of times and can absorb a lot of smoothing. High-order contexts are seen rarely, and with large $k$ the pretend counts would swamp the real ones.

The test perplexities are a little higher than the validation ones at every order. That's not a bug: the test split is the last tenth of the file, and its plays simply differ a little from the middle tenth. It's a useful reminder that a single held-out number carries sampling noise.

### Generating text

Now let's let the models write. Same prompt, same random seed (1234), 200 characters each:

```bash
python scripts/generate.py --order 2 --k 0.5 --length 200
python scripts/generate.py --order 4 --k 0.1 --length 200
python scripts/generate.py --order 7 --k 0.01 --length 200
python scripts/generate.py --order 4 --k 0.1 --length 200 --temperature 0.5
```

The bigram model knows which letters tend to follow which, and nothing more:

```text
ROMEO:
mes f d wangrsirn,
WAngh y m
Andes y w lolownd l cisamyinder; to me invak, LI th co, athalon I: how fim?
Tharalt, bler wigl m I'sothor ayo wit nd Ph che tout JO:
Wayomancacket she thew se tingh ce st'
```

The order-4 model starts much better, with real words, a speaker name in capitals and a play-script layout. Then it falls apart:

```text
ROMEO:
You galLxEParison examplay o' this you knows.

KINGBROKE:
To straise, yDADJ$I?oc'Bf.x.mTGCtL&!RrJow&GbG;TkfDbHFvFwAXLn.wi;g,X,!Mfield,
As 'tis no?
'$CUaFptivQ$.-Vu;zsH?TH ,Zcx
icT-qgXy'iSFsnPcc
BBBjwE
```

The order-7 model collapses even sooner:

```text
ROMEO:
Why, alljEParrediB;r$fea$yPV
DqOiu3z;w'RoFrypQLS'BViQGwjRQjqGins UaFQVz
ADJ$I?oc'Bf.x.mTGCtL&!RrJow&GbG;TkfDbHFvFwAXLn.wi;g,X,!MfieZsV,3xm
wdu3ZT;&e!CUaFptiv$$.-Vu;zsH?TH ,Zcx
icT-qgXy'iSFsnPcc
BBBjwE
```

What happened is the smoothing rule from earlier playing out live. Sooner or later the sampler draws a mildly unusual character, and the resulting context was never seen in training. In the order-4 sample that happens straight after "gal": the model draws a capital "L", and the three-character context "alL" appears nowhere in the training text. For an unseen context, add-$k$ smoothing predicts all 65 characters uniformly, so the next character is pure noise. That makes the following context unseen too, and the model never finds its way back to anything it recognises. The higher the order, the more contexts are unseen and the faster this happens. (The two noisy tails share some characters because they use the same seed: once both models are drawing uniformly, the random numbers pick the same characters.)

Lowering the temperature to 0.5 keeps the order-4 model on well-trodden paths. It rarely picks an unusual character, so it rarely strands itself in an unseen context:

```text
ROMEO:
Why, and like the do somes of ther you have, let is ment the straith swall be the set the will ther is cons ther when are the be some bell the prest me of that been.

CORIOLAND:
May to there that his
```

It's fluent-looking nonsense, but it's recognisably Shakespeare-shaped nonsense, produced by a few hundred lines of counting code.

### What this tells us

The worked example exposes the central weakness of counting. **An n-gram model treats every context as a completely separate thing.** Seeing "the king" thousands of times tells it nothing about "the queen", because those are different keys in a table. To use more context it needs exponentially more contexts, and it has no way to share what it learned between similar ones.

Classical language modelling fought this with cleverer smoothing. Backoff and interpolation schemes such as Kneser–Ney fall back to shorter contexts when longer ones are unseen, and they made n-gram models competitive for decades. The deeper fix was to stop treating contexts as table keys at all: represent characters and words as vectors, so that similar contexts produce similar predictions, and learn the mapping with a neural network. That's the next step in this series.

## Common pitfalls

- **Evaluating with unsmoothed probabilities.** A single unseen combination in held-out text gives probability zero and infinite perplexity. Always smooth, or use a model that can't produce exact zeros.
- **Comparing perplexities across vocabularies.** Character-level and word-level perplexities measure different things. Compare models on the same text with the same tokenisation, or use bits per character or per byte.
- **Shuffling before splitting sequential data.** Random splits leak near-identical text into the validation and test sets and make every model look better than it is. Split contiguously.
- **Tuning on the test set.** Choosing the order or $k$ by test perplexity quietly overfits the test set. Tune on validation and look at test once.
- **Reading low training perplexity as success.** The order-7 model has the best training perplexity and one of the worst test perplexities. Training numbers measure memorisation.
- **Forgetting that one bad sample derails everything.** Autoregressive generation feeds every choice back in. A model that's fine on average can still spiral once it reaches a context it doesn't know, which is why sampling settings matter so much.

## Summary

A language model is a probability distribution over sequences, and the chain rule turns it exactly into next-token prediction, which is also why generation happens one token at a time. An n-gram model makes that tractable by assuming only the last $n - 1$ symbols matter. Training it is counting, and counting is the maximum-likelihood estimate. Add-$k$ smoothing stops unseen combinations getting zero probability, and for unseen contexts it falls back to a uniform guess. Cross-entropy (in nats or bits per character) and its exponential, perplexity, measure how well a model predicts text it hasn't seen. On Tiny Shakespeare, perplexity falls from 65 to about 7 with three characters of context, then rises again as longer contexts become too rare to count reliably. The model can't share what it learns between similar contexts, and that is the problem neural language models solve.

Next in the series: *From Counts to a Neural Network*, where we replace the count table with a trainable model, show that a neural bigram model learns exactly the counts, and then give it embeddings and a longer context.