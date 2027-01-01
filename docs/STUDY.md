# Build a language model from scratch • TinyLM lab manual

## 1. What question are we testing?

Can a decoder-only Transformer learn to predict unseen text from examples? How much does increasing model capacity help at the same token budget? How much extra quality does more training buy? A base model continues a document. A chat assistant additionally learns response formats and desired behavior, often with supervised examples and preference training. A good continuation can still be false.

Our first 105K experiment exercised the machinery. TinyLM-10M used a short pilot, then expanded to WikiText-103 while preserving the tokenizer and held-out splits. TinyLM-30M starts with new random weights on the expanded corpus. The 124M lab follows Karpathy's GPT-2 recipe on different data. It is a separate reproduction experiment.

## 2. Trace a real sentence

A corpus is a collection of texts. A tokenizer maps text to integers. Byte pair encoding (BPE) learns frequent neighboring pairs to merge into pieces. Our vocabulary has 4,096 entries, numbered 0–4095. An ID is a lookup address. A larger ID does not mean a more important word. In this tokenizer Ġ marks an encoded leading space.

    The Moon is bright
    T | he | ĠM | oon | Ġis | Ġbr | ight
    53  259  323  1608  376   1982  482

Shift the sequence by one place to create labels for free. This is self-supervised learning.

    input  x  = [53, 259, 323, 1608, 376, 1982]
    target y  = [259,323,1608, 376,1982, 482]

At position 3 (zero-based), the visible text is “The Moon”. The correct next ID is 376. The model predicts a distribution over all 4,096 choices. During training it sees the real prefix at every position (teacher forcing). During generation it consumes its own predictions, so errors can accumulate.

Run this inside the tinylm10m directory and change the sentence.

    .venv-mlx/bin/python -c "from tokenizers import Tokenizer; t=Tokenizer.from_file('data-extended/tokenizer.json'); a=t.encode('The Moon is bright'); print(a.tokens,a.ids,a.ids[:-1],a.ids[1:])"

The files train.bin, valid.bin and test.bin store little-endian unsigned 16-bit IDs, two bytes each. A memory map lets the operating system load just the pages needed. The train split supplies gradients. Validation guides choices. Reserve test for a final check. Repeated tuning on test contaminates the estimate.

## 3. Read train30.py in execution order

A tensor is an array with named roles for its axes. B=4 independent sequences, T=256 positions, D=512 features per position, H=8 heads, d=D/H=64 features per head, L=9 blocks, V=4096 choices.

| Code operation | Output shape | Meaning |
|---|---|---|
| make_batch | two [4,256] arrays | four random 257-token windows shifted into inputs and labels |
| token[ids] + position | [4,256,512] | learned token vectors plus learned absolute positions |
| n1 then qkv | [4,256,1536] | normalize then make three projections |
| split and transpose | three [4,8,256,64] | separate attention heads |
| conceptual attention weights | [4,8,256,256] | one distribution over allowed keys per query |
| merge and proj | [4,256,512] | combine head outputs |
| n2 and up | [4,256,2048] | expand each position independently |
| GELU then down | [4,256,512] | nonlinear feature transformation and contraction |
| final norm and tied output | [4,256,4096] | raw next-token scores called logits |

A scalar is one number, a vector is a list, a matrix is a rectangular array. A dot product multiplies matching coordinates and adds them. Matrix multiplication computes many such dot products. A learned linear projection maps each D-vector to output features using a weight matrix. Our linear layers omit biases. An embedding is a trainable row of a matrix. The output reuses the token matrix transposed, known as weight tying.

### Attention by hand

A query Q describes what a position seeks. Each key K provides features to match. Each value V supplies the information to mix. These names describe roles of learned projections. One head computes softmax(Q Kᵀ / √d + mask) V. Here V in the equation means values. Dividing by √64 = 8 controls score magnitude. The causal mask gives future entries negative infinity before softmax, so they get zero weight. All earlier positions and the current one remain available. Changing future inputs must leave earlier logits unchanged. Find the causality check in the script.

Example with scaled scores [0, ln 3, masked] gives exponentials [1,3,0], probabilities [0.25,0.75,0]. Scalar values [2,6,100] produce 5. Multiple heads let different mixtures coexist. Doubling context quadruples the conceptual attention score count at fixed batch and heads. A fused kernel can avoid storing the whole matrix.

RMSNorm rescales each vector by its root mean square with a small epsilon for stability, then applies learned gains. A residual connection adds the old representation to the new contribution, providing a direct gradient path. The MLP (multilayer perceptron) transforms each position separately. GELU is a smooth nonlinear activation. Two linear maps without a nonlinearity could collapse to one linear map. Stacking blocks repeats communication and feature transformation.

### Count every parameter

Parameter means one learned scalar. The vocabulary and position tables contribute (4096 + 256) × 512 = 2,228,224. Q,K,V and attention output cost 4D² per block. The two MLP matrices cost 8D². Two RMSNorm gains add 2D. The final norm adds D.

    N = (V+T)D + L(12D²+2D) + D
      = 2,228,224 + 9 × 3,146,752 + 512
      = 30,549,504

Substitute D=320 and L=7 to recover 9,999,040. Head count alone does not change these dense matrix sizes at fixed D. A 320-wide checkpoint cannot directly populate 512-wide matrices.

## 4. How learning changes numbers

Softmax turns scores z into probabilities p_i = exp(z_i)/sum_j exp(z_j). Subtracting the maximum score first improves numerical stability. Cross-entropy for a correct token y is −ln p_y in nats. At p_y=0.25 loss is 1.3863. At 0.5 it is 0.6931. The batch loss averages over all 1,024 labels. Uniform guessing gives ln(4096) ≈ 8.318.

The gradient is the derivative with respect to each parameter. For a single position, the loss equals log(sum exp z) − z_y. Differentiate to get p_i − 1[i=y]. With probabilities [0.2,0.5,0.3] and the third class correct, gradients are [0.2,0.5,−0.7]. Gradient descent subtracts a small multiple of these derivatives, encouraging the correct logit to rise. Backpropagation applies the chain rule through every preceding operation. MLX value_and_grad computes loss and derivatives together. mx.eval forces lazy computations to run.

AdamW maintains moving averages of gradients and squared gradients, using beta values 0.9 and 0.95 here. Bias correction compensates for starting at zero. An epsilon prevents division by zero. Weight decay separately shrinks weights. Global gradient clipping scales the combined gradient norm down to 1 if larger. A learning rate controls update size. Our new run warms up over 1,000 updates to 0.0003 then decays on a cosine curve toward 0.00003. These are experimental settings. Watch for nonfinite values, unstable loss, or validation loss rising while train loss keeps falling (possible overfitting).

Training stores FP32 parameters and uses BF16 for many operations. BF16 has 1 sign, 8 exponent and 7 fraction bits. FP32 has 1, 8 and 23. BF16 keeps broad range with less precision. Gradients, optimizer state and temporary activations need additional memory. Quantization such as INT8 maps values to lower precision with scales and requires separate quality testing. We have not quantized this run.

## 5. Measurement and the experiment

One optimizer step processes 4 × 256 = 1,024 targets. At 585,938 steps we reach 600,000,512 positions. This equals about 3.90 times the 153,819,191-token corpus size. Sampling overlapping random windows with replacement does not guarantee even one complete pass. An epoch conventionally means a full pass. This run targets roughly 20 positions per parameter as a starting budget, without claiming it is optimal.

Perplexity = exp(mean loss). It equals the reciprocal geometric mean of probabilities assigned to correct tokens. Top-1 accuracy measures how often the highest-scoring ID is correct. Loss can fall with unchanged accuracy as probability shifts toward the correct ID without changing the winner. Validation here samples 16 × 1,024 positions using seed 88. It is a repeatable subset. Small differences deserve caution.

At 6.144M positions validation loss was 4.5440, perplexity 94.06 and accuracy 22.62%. At 25.6M they were 3.8571, 47.33 and 31.99%. The Moon sample still invented “sandalogen”. Check fluency, repetition, relevance and factual accuracy separately. Temperature 0.8 divides logits before softmax, sharpening the distribution. Top-k 40 restricts sampling to 40 candidates. A seed initializes a pseudorandom generator. Use several seeds for a stronger comparison.

Compare both models at steps 25k, 50k and 100k with identical prompts and validation windows. At 195k compare validation at 199.68M positions and label final 10M results separately. The 10M pilot saw a smaller corpus first and a different schedule. This limits causal claims about parameter count. For a controlled follow-up retrain 10M on the same full corpus and schedule. Report wall time as well as loss. Compare 30M at 600M to its own earlier checkpoints.

## 6. Mac lab

Run ./next30.sh from this folder in a separate native Terminal. Leave the 10M process running. The launcher prevents idle sleep, checks hashes and GPU access, waits for successful 10M completion, then runs a disposable 100-update benchmark. The 600M job starts fresh afterward. Use tail -f run-30m/console.log to watch. Use Ctrl-C in the training terminal to request a graceful save. Re-run the launcher after it exits to resume from latest.json. A hard crash can lose up to 20,000 updates between periodic saves. A stale .queue30.lock requires checking that no launcher remains before removing the empty lock directory. Keep checkpoints, metadata, optimizer and random state together.

Measure elapsed seconds for a known step interval. Rate = change in tokens / elapsed seconds. Remaining seconds = remaining tokens / rate. Include evaluation and saves for a realistic ETA. The short benchmark reports compute time only. If measured throughput is 6,000 tokens/s, 600M takes 27.8 compute hours. This is a hypothetical example.

## 7. Reproduce GPT-2 Small

Read https://github.com/karpathy/build-nanogpt/tree/6104ab1b53920f6e2159749676073ff7d815c1fa alongside https://www.youtube.com/watch?v=l8pRSuU81PU . The target has 12 blocks, width 768, 12 heads and 1,024 positions. It uses LayerNorm (centering plus scaling and bias), linear biases, GPT-2 BPE with 50,257 IDs and a padded table of 50,304 rows. The adapter excludes padding IDs from generation. FineWeb-Edu differs from original WebText. A reproduction should compare results on common inputs, not promise identical weights. Cross-tokenizer losses cannot be compared directly. On identical text use total negative log probability divided by ln(2) and UTF-8 byte count to get bits per byte, with consistent document boundaries.

On a Linux node with git, Python, CUDA-enabled PyTorch and BF16-capable GPUs, copy gpu124/ and run these stages individually. Plan persistent storage for raw data, caches, around 20 GB of token shards and multiple model files. Verify disk space and rental charges first.

    cd gpu124
    ./node.sh setup
    ./node.sh data
    GPUS=1 MICRO=4 ./node.sh bench

Setup pins upstream code and records dependencies. Data downloads FineWeb-Edu sample-10BT and tokenizes it. Benchmark runs 30 updates with no evaluation. Check loss, memory, throughput and shard availability. If memory is exhausted reduce MICRO to 2 or 1. Estimate full compute hours as 9,999,745,024 divided by sustained aggregate tokens/s and 3,600. Multiply hours by node price per hour, then add setup, evaluation and storage. Only after reviewing cost run GPUS=1 MICRO=4 ./node.sh train. Stop the rental when finished and verify copied artifacts first.

Data parallelism gives each GPU a model copy and different examples. DDP synchronizes gradients. Gradient accumulation adds microbatch gradients before an update. At one GPU and microbatch 4 the global 524,288-token update takes 128 microsteps. At eight GPUs it takes 16. The full run has 19,073 updates. HellaSwag measures multiple-choice continuation selection, using length-normalized losses here. Verify its download and run a full evaluation smoke test before committing to a long rental. The upstream training checkpoints are weights and metadata only. They lack full optimizer recovery. Avoid interruptible rentals until resume is implemented. The wrapper adds final weights after the last update. CUDA execution remains unverified.

## 8. Closed-book exam

1. Encode a sentence, shift it and explain which labels are visible.
2. Derive the attention tensor shapes for B=2,T=128,D=512,H=8.
3. Why is the attention scale 1/8? What if masking is removed?
4. Derive the parameter total and the cost of untying the output.
5. Derive the softmax cross-entropy gradient. What happens if p_y approaches zero?
6. Calculate perplexity for loss ln(20). Can top-1 still be wrong?
7. How many updates reach at least 100M targets at batch 4, context 256?
8. Why can a lower validation loss coexist with fabricated facts?
9. Explain why four corpus equivalents differ from four shuffled epochs.
10. Compute accumulation for two GPUs, microbatch 8 and context 1024.
11. What must you save for a faithful resume?
12. Design an experiment isolating the effect of model width.

### Answer key

1. Use section 2. Future IDs must be hidden from each prediction.
2. Each Q/K/V is [2,8,128,64], scores [2,8,128,128], merged [2,128,512].
3. Scale by inverse square root of head width to control variance. Without masking future tokens leak labels.
4. 30,549,504. Untying adds 4,096 × 512 = 2,097,152 weights without bias.
5. Probability minus one-hot label. Loss diverges as correct probability vanishes, while the correct logit derivative approaches −1.
6. 20. Yes, perplexity concerns probabilities, not just their ranking.
7. Ceiling of 100,000,000 / 1,024 = 97,657 updates.
8. Common local patterns reward the predictor even when a particular statement is false.
9. Independent random windows may overlap or skip sections.
10. 524,288 / (2 × 8 × 1,024) = 32.
11. Weights, optimizer moments and step, schedule, RNG states, data position or sampler, tokenizer, data versions and configuration.
12. Hold depth, data, tokenizer, training positions, evaluation and optimization protocol fixed. Choose compatible head dimensions, document changes, repeat seeds, and report both quality and compute.
