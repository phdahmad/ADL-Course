/* =========================================================
   Quiz Bank — Advanced Deep Learning (AI4203)
   8-12 varied questions per unit, with explanations
   Question types: multiple choice (single answer)
   ========================================================= */

const QUIZ_BANK = {

  // ==================== UNIT 1 ====================
  1: [
    {
      q: "Which of the following best describes the role of a non-linear activation function in a deep network?",
      choices: [
        "It is needed only at the output layer for classification.",
        "It allows the network to represent functions that cannot be expressed by a single linear transformation.",
        "It removes the need for backpropagation.",
        "It guarantees the loss is convex."
      ],
      correct: 1,
      explanation: "Without non-linearities, any stack of linear layers collapses into a single linear transformation, and the network can represent only linear functions of its input."
    },
    {
      q: "Backpropagation is essentially an algorithmic application of which mathematical principle?",
      choices: [
        "The fundamental theorem of calculus.",
        "The chain rule of differentiation.",
        "The mean value theorem.",
        "L'Hopital's rule."
      ],
      correct: 1,
      explanation: "Backpropagation propagates gradients backward through the computation graph by repeatedly applying the chain rule, multiplying local Jacobians."
    },
    {
      q: "Which of the following is NOT a structural limitation of vanilla recurrent neural networks (RNNs)?",
      choices: [
        "Sequential processing prevents parallelization across time steps.",
        "They struggle to capture long-range dependencies due to vanishing/exploding gradients.",
        "They cannot represent any temporal pattern, even in principle.",
        "They are difficult to scale to very large parameter counts efficiently."
      ],
      correct: 2,
      explanation: "RNNs are universal approximators of sequence functions in principle. Their issues are practical: sequential bottlenecks, gradient instability, and scaling difficulty."
    },
    {
      q: "In the update rule $\\theta_{t+1} = \\theta_t - \\eta \\nabla_\\theta \\mathcal{L}$, what does $\\eta$ represent?",
      choices: [
        "The number of parameters.",
        "The batch size.",
        "The learning rate.",
        "The momentum coefficient."
      ],
      correct: 2,
      explanation: "The hyperparameter $\\eta$ is the learning rate, which controls the size of each gradient-descent step."
    },
    {
      q: "Which architectural feature is most directly responsible for the parallelizability of Transformers compared to RNNs?",
      choices: [
        "Their use of GELU instead of ReLU.",
        "The attention mechanism, which processes all positions simultaneously rather than sequentially.",
        "Their larger embedding dimension.",
        "The presence of layer normalization."
      ],
      correct: 1,
      explanation: "Attention computes interactions between all token pairs in parallel via matrix multiplication. RNNs require sequential time-step computation, blocking parallelism."
    },
    {
      q: "Which statement about CNNs is most accurate?",
      choices: [
        "CNNs are universally superior to Transformers on all vision tasks.",
        "CNNs encode strong locality and translation-equivariance priors via shared convolutional kernels.",
        "CNNs cannot be combined with attention mechanisms.",
        "CNNs require labeled data to be trained."
      ],
      correct: 1,
      explanation: "CNNs bake in locality and translation equivariance through shared local kernels. This is helpful when data is limited, but Transformers can outperform CNNs at scale."
    },
    {
      q: "What is the primary purpose of dropout during training?",
      choices: [
        "To speed up matrix multiplications on GPU.",
        "To prevent overfitting by randomly disabling units, which discourages co-adaptation.",
        "To increase the learning rate adaptively.",
        "To replace the loss function."
      ],
      correct: 1,
      explanation: "Dropout zeros out a random subset of activations at training time, preventing the network from relying too heavily on any single unit and improving generalization."
    },
    {
      q: "In the line `loss.backward()` of a PyTorch training loop, what happens?",
      choices: [
        "Parameters are updated.",
        "Gradients are computed and stored in `.grad` attributes of parameters via autograd.",
        "The loss is recomputed.",
        "The model weights are saved to disk."
      ],
      correct: 1,
      explanation: "`loss.backward()` traverses the autograd graph and accumulates gradients into each parameter's `.grad` attribute. The parameters themselves are updated only when `optimizer.step()` is called."
    },
    {
      q: "Which of the following is an example of a self-supervised learning objective?",
      choices: [
        "Predicting house prices from a labeled dataset.",
        "Predicting masked tokens in a sentence using the surrounding context.",
        "Manually annotating images with bounding boxes.",
        "Computing the validation accuracy."
      ],
      correct: 1,
      explanation: "Self-supervised learning derives its supervision signal from the data itself — for example, masking tokens and predicting them — without external labels."
    },
    {
      q: "Why is the scaling-up of model parameters and training data alone often not enough to achieve top performance?",
      choices: [
        "Larger models always overfit.",
        "Architecture, optimization choices, and high-quality data still matter substantially alongside scale.",
        "Scaling laws have been empirically refuted.",
        "There is no benefit to having more than 1B parameters."
      ],
      correct: 1,
      explanation: "Scaling laws describe a smooth average trend, but architecture (e.g. Transformers vs RNNs), optimizer (AdamW vs SGD), and data quality remain critical levers."
    }
  ],

  // ==================== UNIT 2 ====================
  2: [
    {
      q: "In scaled dot-product attention, what is the purpose of dividing by $\\sqrt{d_k}$?",
      choices: [
        "It is required for the output to have unit norm.",
        "It prevents the softmax inputs from growing too large in magnitude as $d_k$ increases, avoiding saturation.",
        "It reduces the number of parameters.",
        "It is purely cosmetic and has no effect on training."
      ],
      correct: 1,
      explanation: "When $d_k$ is large, dot products of independent random vectors grow as $\\sqrt{d_k}$. Without scaling, softmax saturates into near one-hot distributions, killing gradients."
    },
    {
      q: "In self-attention, where do the queries, keys, and values come from?",
      choices: [
        "They are fixed random vectors.",
        "They are linear projections of the same input sequence.",
        "Queries come from the encoder, keys and values from a different sequence.",
        "They come from the previous layer's gradients."
      ],
      correct: 1,
      explanation: "Self-attention uses three linear projections of the same input sequence to produce $Q$, $K$, and $V$. The 'self' refers to all three coming from the same source."
    },
    {
      q: "Which masking pattern characterizes the self-attention used in a GPT-style decoder?",
      choices: [
        "Bidirectional (no masking).",
        "Causal (each position attends only to itself and earlier positions).",
        "Random masking of 15% of tokens.",
        "Block-diagonal."
      ],
      correct: 1,
      explanation: "GPT-style models use causal (lower-triangular) masking so that the prediction at position $t$ depends only on positions $1$ through $t$, enabling auto-regressive generation."
    },
    {
      q: "What is the main benefit of multi-head attention over single-head attention?",
      choices: [
        "It is faster to compute.",
        "It allows the model to attend to information from different representation subspaces in parallel.",
        "It removes the need for positional encodings.",
        "It eliminates overfitting entirely."
      ],
      correct: 1,
      explanation: "Each head has its own projections and can specialize on different relationships (syntactic, semantic, positional). Concatenation then recombines these complementary views."
    },
    {
      q: "If a sequence has length $n$ and the model dimension is $d$, what is the asymptotic compute cost of standard self-attention?",
      choices: [
        "$O(n)$.",
        "$O(n \\log n)$.",
        "$O(n^2 d)$.",
        "$O(n d^2)$."
      ],
      correct: 2,
      explanation: "The dominant cost is the $QK^\\top$ matrix multiplication, which is $O(n^2 d)$. This quadratic scaling in $n$ motivates efficient-attention research."
    },
    {
      q: "In cross-attention used in encoder-decoder Transformers, where do the keys and values typically come from?",
      choices: [
        "From the decoder's previous layer.",
        "From the encoder's output.",
        "From a static lookup table.",
        "From random initialization."
      ],
      correct: 1,
      explanation: "In cross-attention the queries come from the decoder, while the keys and values come from the encoder's output. This lets the decoder condition on the source sequence."
    },
    {
      q: "Why is softmax applied along the keys dimension and not, say, the values dimension?",
      choices: [
        "Because keys are larger than values.",
        "Because we need the attention weights to form a probability distribution over which positions to retrieve.",
        "Because softmax cannot be applied to the values dimension.",
        "It does not matter — both choices are equivalent."
      ],
      correct: 1,
      explanation: "Softmax over keys produces a normalized probability distribution: how much weight each key (position) receives. Applying it to values would mix dimensions arbitrarily."
    },
    {
      q: "Which of the following is TRUE about the operation 'attention is permutation-equivariant'?",
      choices: [
        "Attention output is always the same regardless of the input permutation.",
        "If the input tokens are permuted, the output tokens are permuted in the same way — attention has no notion of order on its own.",
        "Attention requires inputs to be sorted alphabetically.",
        "Attention only works on permutation-invariant data."
      ],
      correct: 1,
      explanation: "Self-attention is permutation-equivariant: shuffling inputs shuffles outputs identically. Positional encodings are explicitly added to give the model a sense of order."
    },
    {
      q: "In the attention formula, what is the shape of the matrix $QK^\\top$ when $Q$ is $n \\times d_k$ and $K$ is $n \\times d_k$?",
      choices: [
        "$d_k \\times d_k$.",
        "$n \\times n$.",
        "$n \\times d_k$.",
        "$1 \\times n$."
      ],
      correct: 1,
      explanation: "$QK^\\top$ has shape $n \\times n$. Each entry $(i, j)$ is the dot product between the query at position $i$ and the key at position $j$, giving a similarity score."
    },
    {
      q: "Setting masked entries to $-\\infty$ before the softmax has what effect on those entries' attention weights?",
      choices: [
        "Their weights become exactly 1.",
        "Their weights become exactly 0.",
        "Their weights become equal across positions.",
        "Their weights become NaN."
      ],
      correct: 1,
      explanation: "$\\exp(-\\infty) = 0$, so masked entries contribute zero to the softmax denominator and zero weight in the output. This is the standard way to implement attention masking."
    },
    {
      q: "Which of the following is a valid interpretation of attention weights?",
      choices: [
        "They tell us exactly what the model will predict.",
        "They are purely random and meaningless.",
        "They indicate where the model is currently 'looking' at the input — useful but not always a faithful explanation of the prediction.",
        "They are the same as the loss values."
      ],
      correct: 2,
      explanation: "Attention weights are interpretable as soft pointers into the input. They are useful for inspection but not always a faithful explanation of model decisions — the literature has debated this extensively."
    }
  ],

  // ==================== UNIT 3 ====================
  3: [
    {
      q: "Why are positional encodings necessary in Transformers?",
      choices: [
        "To make the network deeper.",
        "Because self-attention is permutation-equivariant and has no inherent notion of token order.",
        "To reduce overfitting.",
        "To speed up training."
      ],
      correct: 1,
      explanation: "Self-attention treats the input as a set. Positional encodings inject information about token order, without which the model cannot tell '$A B$' from '$B A$'."
    },
    {
      q: "Which two sub-layers make up a standard Transformer encoder block?",
      choices: [
        "Convolution and pooling.",
        "Multi-head self-attention and a position-wise feed-forward network.",
        "RNN cell and dropout.",
        "Embedding and softmax."
      ],
      correct: 1,
      explanation: "Each Transformer encoder block contains multi-head self-attention followed by a position-wise feed-forward network (FFN), each wrapped with residual + layer-norm."
    },
    {
      q: "What is the primary purpose of residual (skip) connections in Transformers?",
      choices: [
        "To reduce the number of parameters.",
        "To allow gradients to flow more easily through deep networks and stabilize training.",
        "To replace activation functions.",
        "To eliminate the need for normalization."
      ],
      correct: 1,
      explanation: "Residual connections give gradients an unobstructed path backward through the network, mitigating vanishing-gradient issues and making very deep models trainable."
    },
    {
      q: "Modern large language models predominantly use which normalization scheme?",
      choices: [
        "Batch normalization.",
        "Pre-norm layer normalization (applied before the sub-layer).",
        "Group normalization.",
        "No normalization at all."
      ],
      correct: 1,
      explanation: "Pre-norm — layer-norm before each sub-layer rather than after — is more stable at depth and is the dominant choice in modern LLMs (Llama, GPT, etc.)."
    },
    {
      q: "An encoder-only Transformer like BERT is best suited for which family of tasks?",
      choices: [
        "Open-ended text generation.",
        "Understanding tasks like classification, NER, and producing contextual embeddings.",
        "Image generation.",
        "Reinforcement learning."
      ],
      correct: 1,
      explanation: "Encoder-only Transformers see the full bidirectional context but cannot generate text auto-regressively. They excel at understanding tasks where you need a rich representation of the input."
    },
    {
      q: "Which of the following is a key property of sinusoidal positional encoding?",
      choices: [
        "It must be re-learned during fine-tuning.",
        "It is a fixed deterministic function of position, allowing extrapolation to longer sequences than seen at training time.",
        "It requires the model to use FP16 precision.",
        "It only works for sequences of length less than 100."
      ],
      correct: 1,
      explanation: "Sinusoidal encodings are deterministic functions of position. They have no learnable parameters and can in principle generalize beyond the maximum length seen during training."
    },
    {
      q: "What does the position-wise feed-forward network in a Transformer block do?",
      choices: [
        "Mixes information across positions in the sequence.",
        "Applies the same MLP independently to each token's representation.",
        "Performs convolution across positions.",
        "Computes the attention weights."
      ],
      correct: 1,
      explanation: "The FFN is applied independently to each position. It introduces additional non-linearity per token, while attention is the mechanism that mixes information across positions."
    },
    {
      q: "Which Transformer variant is most natural for sequence-to-sequence tasks like machine translation?",
      choices: [
        "Encoder-only.",
        "Decoder-only.",
        "Encoder-decoder with cross-attention from decoder to encoder.",
        "None of the above."
      ],
      correct: 2,
      explanation: "Encoder-decoder Transformers (the original architecture, T5, BART) read the source sequence with the encoder and generate the target with a decoder that cross-attends to encoder outputs."
    },
    {
      q: "Rotary Position Embedding (RoPE) differs from sinusoidal encoding in that:",
      choices: [
        "It is a learnable embedding lookup.",
        "It applies position information multiplicatively to queries and keys via rotations in the embedding space, not additively to inputs.",
        "It is applied only at the output layer.",
        "It cannot be used in Transformers."
      ],
      correct: 1,
      explanation: "RoPE rotates the query and key vectors in the complex plane by an angle proportional to their position. The dot product then implicitly encodes relative position, with strong empirical results in LLMs like Llama."
    },
    {
      q: "If a Transformer has $L=24$ layers, $d_{\\text{model}}=1024$, $d_{\\text{ff}}=4096$, and 16 heads, which sub-component contributes the largest parameter count per layer (assuming the standard architecture)?",
      choices: [
        "The attention $Q$, $K$, $V$, $O$ projections.",
        "The position-wise feed-forward network.",
        "The layer normalization parameters.",
        "The positional encodings."
      ],
      correct: 1,
      explanation: "The FFN has two matrices of size $d \\times d_{ff}$ and $d_{ff} \\times d$ — about $8d^2$ parameters when $d_{ff} = 4d$. Attention has roughly $4d^2$. The FFN typically dominates per-layer parameter count."
    },
    {
      q: "In a Transformer block, gradient clipping during training mainly helps to:",
      choices: [
        "Prevent occasional large gradients from destabilizing the optimizer.",
        "Eliminate the need for residual connections.",
        "Increase the learning rate automatically.",
        "Reduce the embedding dimension."
      ],
      correct: 0,
      explanation: "Gradient clipping caps the global gradient norm (commonly at 1.0). This stops occasional huge updates — common with attention-based models — from blowing up training."
    }
  ],

  // ==================== UNIT 4 ====================
  4: [
    {
      q: "BERT's main pre-training objective is:",
      choices: [
        "Predicting the next token auto-regressively.",
        "Masked language modeling: predicting tokens that have been replaced with [MASK].",
        "Image-text contrastive learning.",
        "Reinforcement learning from human feedback."
      ],
      correct: 1,
      explanation: "BERT randomly masks ~15% of input tokens and trains the model to predict the originals using both left and right context — a bidirectional pre-training signal."
    },
    {
      q: "GPT models are pre-trained with which objective?",
      choices: [
        "Masked language modeling.",
        "Next-token prediction (auto-regressive language modeling).",
        "Span corruption.",
        "Contrastive learning."
      ],
      correct: 1,
      explanation: "GPT minimizes negative log-likelihood of the next token given all previous tokens, $\\sum_t -\\log p(x_t \\mid x_{<t})$. This single objective scales remarkably well."
    },
    {
      q: "Why is BERT not a strong choice for open-ended text generation?",
      choices: [
        "It is too small.",
        "Its bidirectional encoder-only architecture and masked-LM objective are not designed for left-to-right auto-regressive generation.",
        "It cannot be loaded in PyTorch.",
        "It only works in English."
      ],
      correct: 1,
      explanation: "BERT sees both left and right context and is trained to fill in masks, not to extend a sequence. Decoder-only or encoder-decoder models are the right tool for generation."
    },
    {
      q: "T5 reframes every NLP task as:",
      choices: [
        "A vision task.",
        "A text-to-text problem with a single architecture and objective.",
        "A reinforcement learning problem.",
        "A regression problem."
      ],
      correct: 1,
      explanation: "T5's central idea is that classification, translation, summarization, and QA can all be expressed as 'string in → string out', enabling one model and one loss across tasks."
    },
    {
      q: "In-context learning refers to:",
      choices: [
        "Updating the model's weights using gradient descent during inference.",
        "Conditioning a large language model with task examples in the prompt, with no weight updates.",
        "Training only the embedding layer.",
        "Reinforcement learning from human feedback."
      ],
      correct: 1,
      explanation: "Sufficiently large LLMs can learn a task from examples placed in the input context, without any gradient updates — a behaviour first systematically documented by GPT-3."
    },
    {
      q: "Modern instruction-tuned chatbots typically train in three stages: pre-training, supervised instruction fine-tuning, and a third stage which is:",
      choices: [
        "Random pruning.",
        "Preference optimization (e.g. RLHF, DPO) to align with human preferences.",
        "Quantization.",
        "Data augmentation."
      ],
      correct: 1,
      explanation: "After supervised fine-tuning, methods like RLHF or DPO use human preference data to further shape the model's behavior toward helpful, honest, and harmless responses."
    },
    {
      q: "Which is a typical use case for fine-tuning BERT?",
      choices: [
        "Generating long stories from a prompt.",
        "Sentiment classification by adding a small linear classifier on top of the [CLS] token.",
        "Real-time speech synthesis.",
        "Image generation."
      ],
      correct: 1,
      explanation: "BERT's standard fine-tuning recipe uses the [CLS] token's representation as a sentence embedding and trains a small classification head on top of it."
    },
    {
      q: "Which statement about subword tokenization (BPE, WordPiece, SentencePiece) is correct?",
      choices: [
        "It is purely character-level and has no merges.",
        "It strikes a balance between vocabulary size and ability to handle rare or unseen words by splitting them into subword units.",
        "It only works for English.",
        "It produces a fixed vocabulary of exactly 1024 tokens."
      ],
      correct: 1,
      explanation: "Subword tokenizers learn frequent subword units. Common words remain whole tokens; rare words are decomposed into smaller pieces, giving an open-vocabulary system with a fixed token table."
    },
    {
      q: "RoBERTa improved on BERT primarily by:",
      choices: [
        "Using a smaller model.",
        "Removing the Next-Sentence-Prediction objective, training longer with more data, and tuning hyperparameters more carefully.",
        "Using a different attention mechanism.",
        "Adding image inputs."
      ],
      correct: 1,
      explanation: "RoBERTa kept BERT's architecture but improved training: more data, longer training, dynamic masking, larger batches, and dropping NSP — yielding substantial gains."
    },
    {
      q: "Why does scaling decoder-only language models give rise to so-called 'emergent' capabilities?",
      choices: [
        "Because they secretly use a different architecture at large scale.",
        "Because some abilities (multi-step reasoning, code generation, in-context learning) appear smoothly or sometimes sharply only beyond a certain scale of parameters and data.",
        "Because the loss becomes negative.",
        "Because they switch to RNNs internally."
      ],
      correct: 1,
      explanation: "Many capabilities improve with scale; some emerge at thresholds where the model first becomes competent at the task. Whether 'emergence' is sharp or smooth is debated, but the trend is well documented."
    },
    {
      q: "Which library is the de-facto standard for accessing pre-trained Transformer models in Python?",
      choices: [
        "matplotlib.",
        "Hugging Face Transformers.",
        "OpenCV.",
        "BeautifulSoup."
      ],
      correct: 1,
      explanation: "The Hugging Face `transformers` library provides a unified interface to thousands of pre-trained models with consistent tokenizers, configs, and pipelines."
    }
  ],

  // ==================== UNIT 5 ====================
  5: [
    {
      q: "How does a Vision Transformer (ViT) tokenize an image?",
      choices: [
        "It treats every pixel as a separate token.",
        "It splits the image into non-overlapping patches, flattens each, and projects them linearly into patch embeddings.",
        "It applies a CNN backbone first and tokenizes the feature map.",
        "It uses character-level tokenization."
      ],
      correct: 1,
      explanation: "ViT divides the image into a grid of fixed-size patches (e.g. 16×16), flattens each patch, and applies a learnable linear projection to obtain patch embeddings."
    },
    {
      q: "Compared with CNNs, ViTs typically require:",
      choices: [
        "Less data to reach the same accuracy.",
        "More data, because they have weaker built-in spatial inductive biases.",
        "Exactly the same amount of data.",
        "No training data at all."
      ],
      correct: 1,
      explanation: "ViTs lack CNNs' locality and translation-equivariance priors. They make up for this with flexibility, but need substantial data (often via large pre-training) to outperform CNNs."
    },
    {
      q: "What role does the [CLS] token play in ViT classification?",
      choices: [
        "It is a fixed random vector.",
        "Its final-layer embedding serves as the global image representation fed into the classification head.",
        "It is the average of all patch embeddings.",
        "It is removed before the final layer."
      ],
      correct: 1,
      explanation: "ViT prepends a learnable [CLS] token; it attends to all patches, and its final-layer output is used as the aggregated image representation for classification."
    },
    {
      q: "Whisper is best described as:",
      choices: [
        "A pure encoder model trained on text.",
        "An encoder-decoder Transformer trained on hundreds of thousands of hours of weakly supervised multilingual audio for transcription, translation, and language identification.",
        "A diffusion model for audio synthesis.",
        "A reinforcement-learning agent."
      ],
      correct: 1,
      explanation: "Whisper consumes log-mel spectrograms in the encoder and produces text via an auto-regressive decoder, with special tokens conditioning on language and task."
    },
    {
      q: "Wav2Vec 2.0's main contribution is:",
      choices: [
        "A new GPU kernel.",
        "A self-supervised pre-training objective for raw waveforms that produces strong speech representations with limited labeled data.",
        "An image classification network.",
        "A new database of spoken languages."
      ],
      correct: 1,
      explanation: "Wav2Vec 2.0 learns from raw audio via masked prediction in a quantized latent space, dramatically reducing the labeled data needed for downstream ASR fine-tuning."
    },
    {
      q: "What is the primary idea behind CLIP?",
      choices: [
        "To generate images directly from text using diffusion.",
        "To jointly train an image encoder and a text encoder so matched image-caption pairs are close in a shared embedding space.",
        "To compress neural networks via pruning.",
        "To replace BERT for NLP."
      ],
      correct: 1,
      explanation: "CLIP uses contrastive learning on image-text pairs. The resulting joint embedding space enables zero-shot classification by comparing image embeddings with text embeddings of class names."
    },
    {
      q: "For a $224 \\times 224$ input image with $16 \\times 16$ patches, how many tokens (excluding [CLS]) does a ViT produce?",
      choices: [
        "14.",
        "196.",
        "256.",
        "1024."
      ],
      correct: 1,
      explanation: "$(224 / 16)^2 = 14^2 = 196$ patches. With one extra [CLS] token, the total sequence length fed to the Transformer is 197."
    },
    {
      q: "Which family of architectures combines CNN-like locality with Transformer-style attention via shifted local windows?",
      choices: [
        "Swin Transformer.",
        "VAE.",
        "Wav2Vec.",
        "GPT-2."
      ],
      correct: 0,
      explanation: "Swin Transformer applies self-attention within local windows that shift between layers, recovering hierarchy and locality while remaining attention-based."
    },
    {
      q: "Which of the following is NOT typically a benefit of pre-training a vision model on large image-text data?",
      choices: [
        "Better zero-shot transfer to new tasks.",
        "Stronger downstream fine-tuning performance with limited labels.",
        "Guaranteed elimination of dataset bias.",
        "More general visual representations."
      ],
      correct: 2,
      explanation: "Pre-training does not eliminate bias — it can in fact propagate biases from the pre-training corpus. The other options are well-documented benefits."
    },
    {
      q: "Multimodal foundation models (e.g. GPT-4V, Gemini, LLaVA) typically:",
      choices: [
        "Use entirely separate models for each modality with no shared parameters.",
        "Tokenize image (or audio) inputs and feed them, alongside text tokens, into a unified Transformer backbone.",
        "Operate exclusively on raw audio.",
        "Are trained without any text data."
      ],
      correct: 1,
      explanation: "Modern multimodal models project images (and other modalities) into the same token space as text and process the combined sequence with a single Transformer backbone."
    }
  ],

  // ==================== UNIT 6 ====================
  6: [
    {
      q: "The Evidence Lower Bound (ELBO) for a VAE consists of which two terms?",
      choices: [
        "A reconstruction term and a KL divergence between the encoder distribution and the prior.",
        "A discriminator loss and a generator loss.",
        "A cross-entropy term and a hinge loss.",
        "A momentum term and a regularization term."
      ],
      correct: 0,
      explanation: "ELBO = reconstruction expectation $\\mathbb{E}_{q}[\\log p(x|z)]$ minus the KL divergence $D_{KL}(q(z|x) \\| p(z))$. The first encourages reconstruction; the second regularizes the latent space."
    },
    {
      q: "What is the reparameterization trick used for in VAEs?",
      choices: [
        "To eliminate the need for an encoder.",
        "To enable backpropagation through stochastic sampling by separating randomness from learnable parameters.",
        "To speed up matrix multiplications.",
        "To replace the loss function."
      ],
      correct: 1,
      explanation: "Sampling $z \\sim \\mathcal{N}(\\mu, \\sigma^2)$ is non-differentiable. Writing $z = \\mu + \\sigma \\odot \\epsilon$ with $\\epsilon \\sim \\mathcal{N}(0, I)$ moves randomness into $\\epsilon$, making the path differentiable."
    },
    {
      q: "What is the standard prior $p(\\mathbf{z})$ in a vanilla VAE?",
      choices: [
        "A standard normal $\\mathcal{N}(\\mathbf{0}, I)$.",
        "A uniform distribution over $[-1, 1]$.",
        "A Bernoulli distribution.",
        "A learned mixture of 100 Gaussians."
      ],
      correct: 0,
      explanation: "The most common choice is a unit Gaussian, against which the encoder's posterior is regularized via KL divergence. Variants exist but $\\mathcal{N}(0, I)$ is the textbook default."
    },
    {
      q: "In a GAN, the discriminator's role is to:",
      choices: [
        "Generate new samples.",
        "Distinguish real samples from generated ones, providing the gradient signal that trains the generator.",
        "Compress the input.",
        "Replace the loss function."
      ],
      correct: 1,
      explanation: "The discriminator is a classifier trained on real-vs-fake. Its scores backpropagate into the generator, pushing $G(z)$ toward samples that are harder to distinguish from real data."
    },
    {
      q: "Which is a well-known practical difficulty of GAN training?",
      choices: [
        "They cannot be trained on GPUs.",
        "Mode collapse — the generator producing only a small subset of the data distribution.",
        "Their loss is always exactly zero.",
        "They require labeled data."
      ],
      correct: 1,
      explanation: "Mode collapse, training instability, and oscillating equilibria are common GAN failure modes. WGAN, gradient penalties, and architectural choices like StyleGAN partially address them."
    },
    {
      q: "Which generative family provides exact log-likelihoods of data?",
      choices: [
        "GANs.",
        "Autoregressive models.",
        "Vanilla GANs cannot, but VAEs can compute exact log-likelihood.",
        "Energy-based models with intractable normalization."
      ],
      correct: 1,
      explanation: "Autoregressive models factorize $p(\\mathbf{x}) = \\prod_t p(x_t \\mid x_{<t})$ and compute exact log-likelihoods. VAEs only have a lower bound, and GANs have no explicit likelihood."
    },
    {
      q: "In a denoising diffusion model, the network is typically trained to predict:",
      choices: [
        "The next token.",
        "The noise that was added at a randomly sampled timestep.",
        "The pixel-wise mean of the dataset.",
        "The discriminator's output."
      ],
      correct: 1,
      explanation: "The most common parameterization (DDPM) trains the network $\\epsilon_\\theta(x_t, t)$ to predict the noise added at timestep $t$. The training objective reduces to a simple denoising MSE."
    },
    {
      q: "Which is TRUE about the relationship between VAEs and autoencoders?",
      choices: [
        "They are identical.",
        "A VAE adds a probabilistic interpretation and a KL regularizer that shapes a smooth latent space, unlike a deterministic autoencoder.",
        "VAEs do not use a decoder.",
        "Autoencoders always outperform VAEs in generation quality."
      ],
      correct: 1,
      explanation: "A standard autoencoder maps input to a single latent code. A VAE outputs a distribution and regularizes it toward a prior, making the latent space well-structured and sample-friendly."
    },
    {
      q: "Wasserstein GANs (WGANs) replace the original GAN loss with:",
      choices: [
        "An exact maximum-likelihood objective.",
        "An approximation of the Earth-Mover (Wasserstein) distance, which provides smoother gradients and more stable training.",
        "Cross-entropy with label smoothing.",
        "A diffusion objective."
      ],
      correct: 1,
      explanation: "The original GAN minimizes a Jensen-Shannon-like divergence, which can vanish when distributions don't overlap. The Wasserstein distance gives meaningful gradients even then."
    },
    {
      q: "When choosing between GANs, VAEs, autoregressive models, and diffusion models, which factor is LEAST relevant?",
      choices: [
        "Sample quality required.",
        "Need for exact likelihood evaluation.",
        "Inference (sampling) speed requirements.",
        "Whether the model is implemented in PyTorch or TensorFlow."
      ],
      correct: 3,
      explanation: "The deep-learning framework is implementation detail. The other three — quality, likelihood, sampling speed — are central trade-offs distinguishing the four families."
    }
  ],

  // ==================== UNIT 7 ====================
  7: [
    {
      q: "Adam combines the ideas of which two earlier optimizer concepts?",
      choices: [
        "Momentum (first-moment estimate) and adaptive per-parameter learning rates (second-moment estimate, à la RMSProp).",
        "Newton's method and conjugate gradients.",
        "L-BFGS and SGD.",
        "Genetic algorithms and simulated annealing."
      ],
      correct: 0,
      explanation: "Adam keeps an exponentially-weighted moving average of gradients (momentum-like) and of squared gradients (RMSProp-like), then divides one by the square root of the other."
    },
    {
      q: "AdamW differs from Adam mainly in that:",
      choices: [
        "It uses a different activation function.",
        "It applies weight decay directly to parameters, decoupled from the gradient-based update — fixing how L2 regularization interacts with adaptive scaling.",
        "It removes the momentum term.",
        "It is only used for vision models."
      ],
      correct: 1,
      explanation: "Adam treats L2 regularization by adding to the gradient, which gets rescaled by $1/\\sqrt{\\hat{v}}$. AdamW applies weight decay separately, restoring its intended effect."
    },
    {
      q: "Linear warm-up at the start of training is used to:",
      choices: [
        "Increase the batch size automatically.",
        "Stabilize the early phase of training, when Adam's running statistics are unreliable, by starting with a small learning rate and ramping up.",
        "Save memory.",
        "Replace dropout."
      ],
      correct: 1,
      explanation: "Without warm-up, the first few steps with high LR can wreck training because Adam's variance estimates are noisy. A short linear ramp consistently improves Transformer training stability."
    },
    {
      q: "Cosine learning-rate decay anneals $\\eta$ from a peak to a minimum following:",
      choices: [
        "A linear function.",
        "A piecewise constant step function.",
        "A cosine curve, smoothly tapering to a small final value.",
        "A square-root function."
      ],
      correct: 2,
      explanation: "Cosine schedules decay smoothly via $\\eta_t = \\eta_{\\min} + \\tfrac{1}{2}(\\eta_{\\max} - \\eta_{\\min})(1 + \\cos(\\pi t/T))$. They are widely used and tend to outperform step decay on Transformers."
    },
    {
      q: "Gradient clipping with maximum norm 1.0 means:",
      choices: [
        "Setting all negative gradients to zero.",
        "Rescaling the entire gradient vector if its $\\ell_2$ norm exceeds 1.0, preventing rare huge updates from destabilizing training.",
        "Increasing the learning rate.",
        "Applying dropout to the gradients."
      ],
      correct: 1,
      explanation: "Norm-based gradient clipping rescales the full gradient when $\\|g\\|_2 > c$, leaving direction unchanged. It is standard in LLM training and most Transformer recipes."
    },
    {
      q: "Label smoothing replaces one-hot targets with which kind of distribution?",
      choices: [
        "A uniform distribution.",
        "A softened distribution, putting most of the mass on the true class but a small share on the others — discouraging over-confident predictions.",
        "A Gaussian centered on the true class index.",
        "A Bernoulli distribution."
      ],
      correct: 1,
      explanation: "Standard label smoothing puts $1 - \\alpha$ mass on the true class and spreads $\\alpha$ uniformly over the rest. It improves calibration and often boosts accuracy."
    },
    {
      q: "Mixed-precision training (FP16/BF16) typically:",
      choices: [
        "Doubles the parameter count.",
        "Reduces memory and speeds up training on modern accelerators, often with no loss in final accuracy when properly configured.",
        "Eliminates the need for normalization.",
        "Removes gradients entirely."
      ],
      correct: 1,
      explanation: "FP16/BF16 use 16 bits per number instead of 32, halving memory for activations and accelerating matrix multiplies on tensor cores. Loss scaling (FP16) or BF16's wider exponent range preserves stability."
    },
    {
      q: "Which is NOT a standard form of regularization in deep learning?",
      choices: [
        "Dropout.",
        "Weight decay.",
        "Data augmentation.",
        "Increasing the learning rate to infinity."
      ],
      correct: 3,
      explanation: "An infinite learning rate would destabilize training entirely. The other three are textbook regularizers."
    },
    {
      q: "Why is weight decay often combined with cosine LR schedules in modern Transformer training?",
      choices: [
        "Because it makes models faster on CPU.",
        "Because together they yield strong empirical generalization, with the schedule controlling step magnitude and weight decay limiting effective capacity.",
        "Because they replace the loss function.",
        "Because it is required by PyTorch."
      ],
      correct: 1,
      explanation: "Empirically, cosine + AdamW + warm-up + weight decay 0.01-0.1 is a very strong default recipe. The combination is now standard across LLM and ViT training."
    },
    {
      q: "If training diverges (loss becomes NaN) shortly after warm-up ends, which intervention is LEAST likely to help?",
      choices: [
        "Lowering the peak learning rate.",
        "Applying gradient clipping.",
        "Increasing the batch size or warm-up steps.",
        "Removing layer normalization entirely."
      ],
      correct: 3,
      explanation: "Layer norm is critical to Transformer stability. Removing it tends to make training worse. The other three are standard remedies for divergence."
    }
  ],

  // ==================== UNIT 8 ====================
  8: [
    {
      q: "Empirical scaling laws suggest that the test loss decreases roughly as a power law in:",
      choices: [
        "Only the model size, regardless of data.",
        "Model size, data size, and compute, roughly independently when not bottlenecked.",
        "Only the learning rate.",
        "Only the random seed."
      ],
      correct: 1,
      explanation: "Kaplan et al. (2020) and Hoffmann et al. (2022) describe smooth power-law trends in $N$ (parameters), $D$ (tokens), and $C$ (compute), with one becoming the bottleneck if the others outstrip it."
    },
    {
      q: "Chinchilla's main empirical finding (Hoffmann et al., 2022) is that:",
      choices: [
        "Larger models always win.",
        "For a fixed compute budget, model size and training tokens should be scaled in tandem; many earlier models were under-trained relative to their size.",
        "Training data is irrelevant.",
        "Only architecture matters."
      ],
      correct: 1,
      explanation: "Chinchilla argued for scaling tokens roughly proportionally to parameters, finding that previous large models (Gopher, GPT-3) were under-trained — a smaller model with more tokens beats a larger model with fewer."
    },
    {
      q: "Data parallelism splits which dimension across devices?",
      choices: [
        "The model's layers.",
        "The mini-batch — each device processes a different shard of the batch with a full copy of the model.",
        "The vocabulary.",
        "The sequence length."
      ],
      correct: 1,
      explanation: "In data parallelism, each device holds the same model and processes a different mini-batch shard, then averages gradients via all-reduce. It is the simplest form of parallelism."
    },
    {
      q: "Tensor (model) parallelism is used when:",
      choices: [
        "The dataset is too small for one device.",
        "Individual layers are too large to fit on a single device, so weight matrices are partitioned across devices.",
        "Training is too fast.",
        "There are too many GPUs."
      ],
      correct: 1,
      explanation: "Tensor parallelism shards a single layer's weight matrices across multiple devices (e.g. column-parallel and row-parallel splits in Megatron-LM), enabling models too big for one device."
    },
    {
      q: "Pipeline parallelism shards which dimension across devices?",
      choices: [
        "The mini-batch.",
        "The layer stack — each device holds a contiguous subset of layers, and micro-batches flow through them sequentially.",
        "The attention heads.",
        "The vocabulary."
      ],
      correct: 1,
      explanation: "Pipeline parallelism assigns groups of consecutive layers to different devices. Micro-batches then 'flow' through the pipeline, ideally keeping all devices busy with clever scheduling."
    },
    {
      q: "ZeRO (or PyTorch's FSDP) optimizes memory by:",
      choices: [
        "Doubling the precision.",
        "Sharding optimizer states, gradients, and parameters across data-parallel ranks rather than replicating them on each device.",
        "Removing gradients.",
        "Replacing AdamW with SGD."
      ],
      correct: 1,
      explanation: "ZeRO/FSDP partitions the optimizer states (and progressively gradients, parameters) across data-parallel ranks, recovering most of data parallelism's simplicity while supporting much larger models."
    },
    {
      q: "Mixture-of-Experts (MoE) replaces the FFN sub-layer of a Transformer block with:",
      choices: [
        "A larger single FFN.",
        "A bank of expert sub-networks plus a router that activates only a small subset of experts per token.",
        "A convolutional layer.",
        "An RNN."
      ],
      correct: 1,
      explanation: "MoE allocates many experts but routes each token to only a few (typically 1 or 2). This decouples total parameter count from compute per token, enabling sparse scaling."
    },
    {
      q: "FlashAttention's main trick is:",
      choices: [
        "Replacing softmax with a polynomial approximation.",
        "Reorganizing the exact attention computation to be IO-aware on GPU memory hierarchies, dramatically reducing wall-clock time and memory.",
        "Removing the value matrix.",
        "Quantizing weights to 4 bits."
      ],
      correct: 1,
      explanation: "FlashAttention computes the same exact attention output but tiles the computation to fit GPU SRAM, avoiding the materialization of the full $n \\times n$ attention matrix in slow HBM."
    },
    {
      q: "Linear-attention variants (Performer, Linformer) reduce attention complexity to:",
      choices: [
        "$O(\\log n)$.",
        "$O(n)$ in sequence length, by approximating or restructuring the softmax kernel.",
        "$O(n^3)$.",
        "$O(1)$."
      ],
      correct: 1,
      explanation: "Linear attention rewrites or approximates softmax-attention so the computation can be associatively reordered into $O(n)$ work in sequence length — useful for very long inputs."
    },
    {
      q: "State-space models like Mamba/S4 are notable because they:",
      choices: [
        "Use no learnable parameters.",
        "Provide an alternative to attention with sub-quadratic complexity in sequence length, while remaining competitive on long-sequence benchmarks.",
        "Outperform CNNs on small images only.",
        "Cannot be trained on GPU."
      ],
      correct: 1,
      explanation: "Mamba and related selective state-space models scale linearly (or near-linearly) with sequence length and have shown competitive results, especially on long sequences where attention is expensive."
    },
    {
      q: "Which of the following is currently a major frontier in deep learning research?",
      choices: [
        "Larger ImageNet classifiers.",
        "Long-context, multimodal, and reasoning-capable foundation models, often deployed as agents that use tools.",
        "Returning to feed-forward MLPs only.",
        "Eliminating GPUs entirely."
      ],
      correct: 1,
      explanation: "Active 2024-2026 research areas include million-token contexts, tightly multimodal models, reasoning-specialized models, and agentic systems that plan and use tools over long horizons."
    }
  ],

  // ==================== UNIT 9 ====================
  9: [
    {
      q: "Why does explainability matter in deployed deep learning systems?",
      choices: [
        "It is a marketing requirement only.",
        "Because trust, debugging, regulatory compliance, and safety in high-stakes domains all benefit from understanding why a model made a decision.",
        "Because it always improves accuracy.",
        "Because it is required by every operating system."
      ],
      correct: 1,
      explanation: "Interpretability supports human trust, regulatory frameworks (e.g. EU AI Act), debugging, and safe deployment in domains like medicine and justice where opaque decisions are unacceptable."
    },
    {
      q: "Integrated Gradients is a method that:",
      choices: [
        "Trains a separate explanation network from scratch.",
        "Attributes a model's prediction to its input features by integrating gradients along a path from a baseline to the input.",
        "Modifies the model's weights.",
        "Replaces backpropagation."
      ],
      correct: 1,
      explanation: "Integrated Gradients integrates the gradient of the output with respect to the input along a straight path from a baseline (e.g. a black image) to the actual input, satisfying useful axioms."
    },
    {
      q: "What distinguishes 'mechanistic interpretability' from other explainability approaches?",
      choices: [
        "It only works on linear models.",
        "It seeks to reverse-engineer what individual neurons, attention heads, or circuits inside the network actually compute.",
        "It uses only attention weights.",
        "It is a synonym for SHAP."
      ],
      correct: 1,
      explanation: "Mechanistic interpretability aims to understand the algorithms a network has learned at the level of internal components — circuits, neurons, features — rather than treating the model as a black box."
    },
    {
      q: "An explanation can be plausible (appealing to humans) without being faithful to the model. This means:",
      choices: [
        "Plausible explanations are always correct.",
        "We must evaluate whether explanations actually reflect the model's computation, not just whether they sound reasonable.",
        "Faithfulness is irrelevant.",
        "We should never produce explanations."
      ],
      correct: 1,
      explanation: "An explanation that humans find satisfying may be entirely fabricated. Faithfulness — the explanation accurately reflecting the model's actual decision process — must be tested separately."
    },
    {
      q: "Which is an example of representation bias in a deep learning system?",
      choices: [
        "The model uses too many parameters.",
        "Some demographic groups are underrepresented in the training data, leading to poorer performance on those groups.",
        "The learning rate is too high.",
        "The model is too slow at inference."
      ],
      correct: 1,
      explanation: "Representation bias arises when training data does not adequately reflect the populations the model will serve, producing systematically worse performance for under-represented groups."
    },
    {
      q: "Multiple definitions of fairness (demographic parity, equalized odds, calibration, …) often:",
      choices: [
        "Are all equivalent in practice.",
        "Can be mutually incompatible — satisfying one can preclude another, so the choice is context-dependent and ethical, not purely technical.",
        "Have been proven to coincide mathematically.",
        "Are irrelevant to deep learning."
      ],
      correct: 1,
      explanation: "Classical impossibility results (e.g. Chouldechova, Kleinberg) show that natural fairness criteria can be jointly unsatisfiable. The right definition depends on the social and ethical context of deployment."
    },
    {
      q: "Memorization in large language models refers to:",
      choices: [
        "Saving model weights to disk.",
        "The phenomenon that LLMs can reproduce verbatim or near-verbatim sequences from their training data, including personal information.",
        "Increasing the parameter count.",
        "Caching attention weights."
      ],
      correct: 1,
      explanation: "Memorization is a documented privacy concern: large models can leak training-data substrings, including personally identifiable information. Mitigation is an active research area."
    },
    {
      q: "Adversarial examples are:",
      choices: [
        "Random training samples.",
        "Carefully crafted, often imperceptibly perturbed inputs that cause confident misclassification.",
        "A type of regularization.",
        "Examples drawn from a different distribution by accident."
      ],
      correct: 1,
      explanation: "Adversarial examples are inputs perturbed in directions of high gradient that flip predictions while remaining nearly indistinguishable to humans, exposing brittleness in deep models."
    },
    {
      q: "A Model Card is:",
      choices: [
        "A hardware specification sheet for a GPU.",
        "A short document describing a model's intended use, training data, evaluation results across subgroups, and known limitations.",
        "A type of input embedding.",
        "A regularization method."
      ],
      correct: 1,
      explanation: "Introduced by Mitchell et al. (2018), Model Cards are standardized documentation for ML models, supporting transparency and informed downstream use."
    },
    {
      q: "Which is a recognized regulatory or governance framework for AI systems?",
      choices: [
        "The EU AI Act.",
        "The NIST AI Risk Management Framework.",
        "ISO/IEC 42001 AI Management System standard.",
        "All of the above."
      ],
      correct: 3,
      explanation: "All three are real, current frameworks. The EU AI Act is binding regulation; NIST AI RMF and ISO 42001 provide voluntary risk-management and governance guidance."
    },
    {
      q: "Which is the most defensible professional stance for a practitioner deploying advanced deep learning?",
      choices: [
        "Optimize accuracy and ignore other considerations.",
        "Document data, evaluate across populations, test for adversarial and prompt-injection robustness, monitor in production, and recognize when not to deploy.",
        "Deploy quickly and patch problems later.",
        "Avoid all use of deep learning forever."
      ],
      correct: 1,
      explanation: "Responsible deployment is a sustained engineering and ethical practice: documentation, fairness evaluation, robustness testing, monitoring, and a willingness to halt deployment when warranted."
    }
  ]
};

window.QUIZ_BANK = QUIZ_BANK;
