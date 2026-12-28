# Tiny GPT

A small scale PyTorch LLM project! Originally started as a tutorial project from Andrej Karpathy's _Let's Build ChatGPT!_ video, and has since then undergone some extensive development from me.

Most of the training was done on Kaggle 2x T4 GPUs, which is offered at the free tier.

Sample outputs shown here are all generated with temperature set to `1.0`.

## Architecture & internals

Uses a decoder-only Transformer architecture with multiheaded attention.

Loss is calculated by taking the average cross-entropy loss of each token, calculated through softmax.

## Glossary

**Batch size:** How many token sequences go in a single batch of training data.

**Block size:** How many tokens a single sequence contains. Aka context window.

**Embedding size:** How many dimensions a token vector contains.

**Attention:** is all I need, apparently. Nah but ts is straight up some black magic shi

**Attention block:** a single layer of multiple attention heads. Attention heads should all run in parallel. Attention blocks, on the other hand, run in series (i.e. the output from one attention block gets fed into the next).

**LayerNorm:** Normalize feature values to stabilize training.

**Dropout:** Randomly switches some neurons off during training to prevent overfitting (i.e. rote memorization).

**Temperature:** How "adventurous" the inference will be; i.e. how likely the model will stray from the most probable tokens. High temp = more adventure.

## Datasets used

- TinyShakespeare (1.1 MB)
- Entire Harry Potter Series (5.4 MB)
- KJV Bible (4.1 MB)

## Journal

### Version 1:

Operates on character-level tokenization along with AdamW optimizer. Has around 10.8 million parameters.

**1.3: Further optimizations.** (WIP) Simultaneous attention head passes and RoPE.

**1.2: Various optimizations.** Added various optimization techniques to help speed up the training process. Hyperparameters were not changed.

- Swapped out my manual implementation of dot product attention with PyTorch's built-in optimized version
- Made the model perform matrix math (specifically forward passes and gradient calculation) with `float16` data types, instead of `float32`.
    - These operations were very compute-heavy, so halving the data size allowed the GPU to have significant performance boosts.
- Replaced my constant learning rate with a lr scheduler to help smooth out learning
    - Specifically, I used linear warmup cosine decay
- I also implemented top-k sampling for generation to prevent the model from being extra adventurous.

<br>

- Learning rate range: 1e-4 to 1e-3
- TinyShakespeare: 10,000 iterations
- Harry Potter: 10,000 iterations in 53 mins on T4 GPU.
    - Train loss `0.87`, val loss `1.05`.
    - No apparent difference in generation from v1.1, aside from training speed.
- Bible: 10,000 iterations

<details>
<summary> <b> Sample Output - Shakespeare</b> </summary>

```

```

</details>

<br>

**1.1: Expanded hyperparameters.** Increased batch size to 64, block size 256, embed 384, and 6 blocks of 6 heads each. This adds up to around 10.8m parameters. Learning rate is set to a constant `0.001`.

- TinyShakespeare: 5000 iterations in 47 mins on T4 GPU.
    - Train loss `1.07`, val loss `1.47`.
- Harry Potter: 10,000 iterations in 88 mins in T4 GPU.
    - Train loss `0.88`, val loss `1.05`.

<details>
<summary> <b> Sample Output - Shakespeare</b> </summary>

```
But with my soul, as youself spunn you,
And some member show. To prepar of his fire
Shall for All stood in the hour, no more.

ANGELO:
What's made but yet live on these?

ISABELLA:
No, my lord: a mother. My lord, how chasewhats to the train
vengeance that young forth in honour that it
Your subjects that is there in Rome?

Shepherd:
Will, indeed.

ISABELLA:
A gomen!

ANGELO:
I pung to beg, an't weed apprehen, I had not man
But what nakes in this, I cannot bring
You high the farther mulines go unt
```

Much more comprehensible than ver. 1.0 (in a grammatical sense), but still reads like nonsense.

</details>

<details>
<summary> <b>Sample Output - Harry Potter</b> </summary>

```
Harry was highly furious, not finding it there was nothing to do who hadn’t appeared to have some army, and he heard something else could not bear into his fingers. The Ministry seemed to have noticed him, and he had been so badly to his belief.

“Hello,” said Harry, “we’ve been waiting for a word — ”

“Yeah...”

“Giving your bit of the egg inside me the train?” Hermione said as they cleared the trees.

“Hermione, how many days are the snakes,” said Ron, looking at her. “That’s all right, Patronus — ”

They mounted and began to shoot away.

“I — believed it, and how — ”

“But as I took a lot of mugs you in question,” said Hermione.

“You don’t want to talk to Potter if you don’t know where you’re to be.”

“You are not going to do it, Harry?” said Ron, fighting the paper of the witch in her lead and hanging Harry off to Gryffindor Tower. “You will not tell us to go to the hospital wing — ”

“You mean a name,” said Hermione sharply, shrugging blood.
```

</details>

<br>

**1.0: The finished copy at the end of Karpathy's tutorial.** This includes the transformer architecture, feedforward, layernorm, residual connections, and dropouts.

- Batch size 32, Block size 8, embed 32, 3 blocks of 4 attention heads each. Totals to around 23k parameters.
- Trained on TinyShakespeare: 5000 iterations in 2 mins on home CPU.
    - Train loss `2.07`, val loss `2.14`.

<details>
<summary> <b>Sample output</b> </summary>

```
I'lannot the not unt thring solf I that is ban thould by shis not rin; by hone,-or so wenradl witom dewill by you blods.

BELALWANET:
For cuowend
I seathine comfen:
Them gor's make im.

HUEUS:
Hout thus Seave is gled this seathave, Jhill in my nett let is so rephnet of a in by the seve sins,
Aa to thind henjweblifs bawns of
A cacie womh sir wolk's sa-- I chaum you have, reffrus on
Bugh my by dure
```

</details>
