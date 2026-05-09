/* =========================================================
   Course Content — Advanced Deep Learning (AI4203)
   All 9 units with detailed academic content in English
   ========================================================= */

const COURSE_CONTENT = [
  // ==================== UNIT 1 ====================
  {
    id: 1,
    title: "Foundations & Advanced Architectures",
    shortDesc: "A rigorous review of deep learning foundations and a roadmap to modern advanced architectures.",
    hours: 3,
    objectives: [
      "Recall the building blocks of deep neural networks (layers, activations, loss functions, backpropagation).",
      "Identify the limitations of classical CNNs and RNNs that motivated newer architectures.",
      "Position Transformers, generative models, and self-supervised learning within the modern DL landscape."
    ],
    sections: [
      {
        title: "From Perceptrons to Deep Networks",
        body: `
<p>Deep learning is built on a deceptively simple idea: <strong>compose differentiable functions and let gradient descent shape them</strong>. A feed-forward network maps an input $\\mathbf{x} \\in \\mathbb{R}^d$ through successive transformations:</p>

<p>$$\\mathbf{h}^{(l)} = \\sigma\\left( \\mathbf{W}^{(l)} \\mathbf{h}^{(l-1)} + \\mathbf{b}^{(l)} \\right)$$</p>

<p>where $\\sigma$ is a non-linear activation (ReLU, GELU, tanh), $\\mathbf{W}^{(l)}$ are learnable weights, and $\\mathbf{h}^{(0)} = \\mathbf{x}$. The depth and width of the network determine its expressive capacity, while the choice of activation, normalization, and regularization control how reliably it generalizes.</p>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">Key intuition</div>
    <p>Each layer learns a <em>useful representation</em> of the input. Early layers capture local patterns; deeper layers compose these into abstract, task-relevant features. Modern advanced architectures (Transformers, diffusion models, foundation models) are essentially clever choices about <em>how</em> these representations are mixed.</p>
  </div>
</div>
        `
      },
      {
        title: "Backpropagation and the Optimization Loop",
        body: `
<p>Training a neural network means minimizing a scalar loss $\\mathcal{L}(\\theta)$ over parameters $\\theta$. The workhorse is <strong>stochastic gradient descent (SGD)</strong> with mini-batches:</p>

<p>$$\\theta_{t+1} = \\theta_t - \\eta \\, \\nabla_\\theta \\mathcal{L}_{\\text{batch}}(\\theta_t)$$</p>

<p>The gradient is computed via <strong>backpropagation</strong> — repeated application of the chain rule along the computation graph. In modern frameworks (PyTorch, JAX, TensorFlow) this is automated by <em>autograd</em>, which records every operation in a forward pass and replays it backward to accumulate gradients.</p>

<pre><code class="language-python">import torch
import torch.nn as nn

# A minimal MLP block
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.GELU(),
    nn.Dropout(0.1),
    nn.Linear(256, 10)
)

# Forward, loss, backward, update
x = torch.randn(64, 784)
y = torch.randint(0, 10, (64,))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

logits = model(x)              # forward
loss = loss_fn(logits, y)      # scalar loss
loss.backward()                # autograd: chain rule
opt.step()                     # parameter update
opt.zero_grad()                # clear gradients
</code></pre>
        `
      },
      {
        title: "Why Classical Architectures Reached Their Limits",
        body: `
<p>Convolutional Neural Networks (CNNs) dominated computer vision through the 2010s by exploiting <strong>locality</strong> and <strong>translation equivariance</strong>. Recurrent Neural Networks (RNNs, LSTMs, GRUs) processed sequences by maintaining a hidden state. Both, however, had structural bottlenecks:</p>

<ul>
  <li><strong>CNNs</strong> have a limited <em>receptive field</em>: capturing long-range dependencies requires very deep networks or dilated convolutions.</li>
  <li><strong>RNNs</strong> process tokens <em>sequentially</em>, which prevents parallelization and causes vanishing-gradient problems on long sequences.</li>
  <li>Both architectures struggle to scale efficiently to billions of parameters and trillions of training tokens.</li>
</ul>

<p>The <strong>Transformer</strong> (Vaswani et al., 2017) replaced recurrence and convolution with <em>attention</em>, enabling massive parallelism and global context — the foundation of modern large language models, vision transformers, and multimodal systems. The remaining units of this course follow that thread.</p>
        `
      },
      {
        title: "Roadmap of Advanced Architectures Covered",
        body: `
<p>This course progresses through the families of architectures that define the current state of deep learning:</p>

<ol>
  <li><strong>Attention mechanisms</strong> — the operation at the heart of Transformers.</li>
  <li><strong>Transformer architecture</strong> — encoder-decoder, decoder-only, encoder-only variants.</li>
  <li><strong>Transformers in NLP</strong> — BERT, GPT, T5 and the pre-train/fine-tune paradigm.</li>
  <li><strong>Transformers beyond text</strong> — ViT for vision, Whisper/Wav2Vec for speech.</li>
  <li><strong>Generative models</strong> — VAEs, GANs, autoregressive models, diffusion.</li>
  <li><strong>Optimization</strong> — AdamW, schedules, regularization at scale.</li>
  <li><strong>Scaling</strong> — distributed training, mixture-of-experts, emerging trends.</li>
  <li><strong>Responsible AI</strong> — explainability, ethics, future directions.</li>
</ol>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Deep Learning (review article in Nature)", author: "LeCun, Bengio & Hinton, 2015", url: "https://www.nature.com/articles/nature14539" },
      { type: "blog", title: "The Annotated Transformer", author: "Harvard NLP Group", url: "https://nlp.seas.harvard.edu/annotated-transformer/" },
      { type: "video", title: "Neural Networks — Full Visual Series", author: "3Blue1Brown", url: "https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi" },
      { type: "docs", title: "PyTorch Official Tutorials", author: "PyTorch Foundation", url: "https://pytorch.org/tutorials/" },
      { type: "docs", title: "Deep Learning textbook (free online)", author: "Goodfellow, Bengio & Courville", url: "https://www.deeplearningbook.org/" }
    ]
  },

  // ==================== UNIT 2 ====================
  {
    id: 2,
    title: "Attention Mechanisms",
    shortDesc: "Self-attention, multi-head attention, and the geometry of weighted information retrieval.",
    hours: 6,
    objectives: [
      "Define attention as a weighted retrieval over keys and values, given a query.",
      "Derive scaled dot-product self-attention and explain the role of the $\\sqrt{d_k}$ factor.",
      "Distinguish self-attention, cross-attention, and masked attention by their masking patterns.",
      "Explain why multi-head attention enables the model to attend to several relations simultaneously."
    ],
    sections: [
      {
        title: "Attention as Information Retrieval",
        body: `
<p>The cleanest way to think about attention is as a <strong>soft, differentiable lookup</strong>. Given a query $\\mathbf{q}$ and a database of (key, value) pairs $\\{(\\mathbf{k}_i, \\mathbf{v}_i)\\}$, attention returns a weighted average of the values, where the weights measure how well each key matches the query:</p>

<p>$$\\text{Attention}(\\mathbf{q}, K, V) = \\sum_i \\underbrace{\\frac{\\exp(\\text{score}(\\mathbf{q}, \\mathbf{k}_i))}{\\sum_j \\exp(\\text{score}(\\mathbf{q}, \\mathbf{k}_j))}}_{\\text{softmax weight } \\alpha_i} \\, \\mathbf{v}_i$$</p>

<p>The most common scoring function is the <em>scaled dot product</em>: $\\text{score}(\\mathbf{q}, \\mathbf{k}) = \\mathbf{q}^\\top \\mathbf{k} / \\sqrt{d_k}$. The scaling factor prevents the softmax from saturating when $d_k$ is large.</p>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">Why softmax?</div>
    <p>Softmax converts arbitrary scores into a probability distribution over the keys. This makes attention <em>differentiable</em> (so gradients can flow), <em>sparse-ish</em> (the softmax sharpens differences), and <em>interpretable</em> (we can visualize where the model is looking).</p>
  </div>
</div>
        `
      },
      {
        title: "Scaled Dot-Product Self-Attention",
        body: `
<p>In <strong>self-attention</strong>, the queries, keys, and values all come from the <em>same</em> input sequence. Given an input $X \\in \\mathbb{R}^{n \\times d}$ (n tokens, each a d-dimensional vector), we project it into three matrices:</p>

<p>$$Q = X W^Q, \\quad K = X W^K, \\quad V = X W^V$$</p>

<p>and compute the entire attention output in a single matrix operation:</p>

<p>$$\\text{Attention}(Q, K, V) = \\text{softmax}\\!\\left( \\frac{Q K^\\top}{\\sqrt{d_k}} \\right) V$$</p>

<p>Every output token is now a learned weighted combination of <em>every</em> input token — this is the global context that recurrent networks lacked.</p>

<pre><code class="language-python">import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    # Q, K, V: (batch, heads, seq_len, d_k)
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = F.softmax(scores, dim=-1)   # attention weights
    output = torch.matmul(weights, V)     # weighted values
    return output, weights
</code></pre>
        `
      },
      {
        title: "Self-Attention vs Cross-Attention vs Masked Attention",
        body: `
<p>The same operation supports three variants depending on where Q, K, V come from and how the softmax is masked:</p>

<ul>
  <li><strong>Self-attention</strong>: $Q$, $K$, $V$ all come from the same sequence. Used in the encoder.</li>
  <li><strong>Cross-attention</strong>: $Q$ comes from one sequence (e.g. the decoder), $K$ and $V$ from another (e.g. the encoder output). Used in encoder-decoder Transformers for translation.</li>
  <li><strong>Masked (causal) self-attention</strong>: a triangular mask prevents each position from attending to <em>future</em> positions. This is what makes GPT-style decoders auto-regressive.</li>
</ul>

<p>The mask is usually applied <em>before</em> the softmax by setting forbidden entries to $-\\infty$, which makes their probabilities zero after exponentiation.</p>
        `
      },
      {
        title: "Multi-Head Attention",
        body: `
<p>A single attention head produces a single weighted view of the input. <strong>Multi-head attention</strong> runs $h$ heads in parallel, each with its own projection matrices, then concatenates their outputs:</p>

<p>$$\\text{MultiHead}(Q, K, V) = \\text{Concat}(\\text{head}_1, \\dots, \\text{head}_h) W^O$$</p>

<p>where $\\text{head}_i = \\text{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$. Each head can specialize: some learn syntactic relations (e.g. subject-verb), others semantic relations (e.g. coreference), others purely positional patterns. Concatenation and the final projection $W^O$ let the model recombine these views.</p>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">Computational note</div>
    <p>Self-attention is $O(n^2 d)$ in the sequence length $n$. For long sequences this becomes the dominant cost, motivating <em>efficient attention</em> variants (sparse, linear, FlashAttention) covered in Unit 8.</p>
  </div>
</div>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Attention Is All You Need", author: "Vaswani et al., 2017 — arXiv:1706.03762", url: "https://arxiv.org/abs/1706.03762" },
      { type: "blog", title: "The Illustrated Transformer", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-transformer/" },
      { type: "video", title: "Attention in transformers, visually explained", author: "3Blue1Brown", url: "https://www.youtube.com/watch?v=eMlx5fFNoYc" },
      { type: "video", title: "Stanford CS25: Transformers United", author: "Stanford University", url: "https://web.stanford.edu/class/cs25/" },
      { type: "blog", title: "The Annotated Transformer (PyTorch implementation)", author: "Harvard NLP", url: "https://nlp.seas.harvard.edu/annotated-transformer/" }
    ]
  },

  // ==================== UNIT 3 ====================
  {
    id: 3,
    title: "Transformer Architecture",
    shortDesc: "The architecture that quietly took over AI. We'll build it up piece by piece — no scary math until you actually need it.",
    hours: 6,
    story: "In 2017, eight researchers at Google published a paper with the unusual title \"Attention Is All You Need.\" They proposed a new architecture called the Transformer. Today, almost every AI you've heard of — ChatGPT, Google Translate, GitHub Copilot, image generators like DALL·E — runs on it. This unit is the story of how it works.",
    objectives: [
      "Explain what a Transformer is in plain language, without any equations.",
      "Identify each component (embedding, positional encoding, attention, FFN, residual, layer norm) and what it does.",
      "Trace how a sentence flows through a Transformer from input to output.",
      "Understand why this architecture replaced everything that came before it.",
      "Recognize Transformer-based products you use every day."
    ],
    sections: [
      {
        title: "What is a Transformer, really?",
        body: `
<p>Before we dive into diagrams and equations, let's answer the simplest question: <strong>what is a Transformer?</strong></p>

<div class="definition">
  <p>A <strong>Transformer</strong> is a type of neural network designed to process <strong>sequences</strong> — like sentences, paragraphs, or even sequences of image patches — by letting every element of the sequence "look at" every other element to figure out what's important.</p>
</div>

<div class="analogy">
  <span class="analogy-label">An everyday analogy</span>
  <p>Imagine you're reading a long sentence in a foreign language and you reach the word <em>"it"</em>. To understand what "it" refers to, your eyes naturally jump back to find the noun it points to. You don't read word-by-word in isolation — you constantly look at <em>relationships</em> between words, sometimes far apart in the sentence.</p>
  <p>That's exactly what a Transformer does. It reads a sentence and, for every word, it figures out which other words matter most to understand it.</p>
</div>

<p>That's the whole idea. Everything else in this unit — attention heads, positional encoding, layer normalization — is just <strong>engineering</strong> to make this idea work efficiently and at scale.</p>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "Why was it invented? The problem before Transformers",
        body: `
<p>To appreciate the Transformer, you need to understand what people were stuck with before it.</p>

<p>Before 2017, the dominant architecture for sequences was the <strong>Recurrent Neural Network (RNN)</strong> — and its more famous cousin, the <strong>LSTM</strong>. RNNs read a sequence <em>one word at a time</em>, like reading aloud:</p>

<p style="text-align:center; font-family:'JetBrains Mono', monospace; font-size:1.1rem; color:var(--ink-mute); margin: 1.5rem 0;">
"The" → "cat" → "sat" → "on" → "the" → "mat"
</p>

<p>After each word, the RNN updates its internal "memory" and uses it to process the next word. It sounds reasonable. But it had three serious problems:</p>

<div class="before-after">
  <div class="ba-col before">
    <span class="ba-label">Before: RNN/LSTM (2014–2017)</span>
    <h4>Problems</h4>
    <ul>
      <li><strong>Slow.</strong> Words must be processed one at a time, in order. You can't use a powerful GPU efficiently.</li>
      <li><strong>Forgetful.</strong> By the time the model reaches word #100, it has mostly forgotten word #1. Long-range dependencies are lost.</li>
      <li><strong>Hard to train deep.</strong> Gradients vanish or explode through long sequences.</li>
    </ul>
  </div>
  <div class="ba-col after">
    <span class="ba-label">After: Transformer (2017+)</span>
    <h4>Solutions</h4>
    <ul>
      <li><strong>Fast.</strong> All words are processed in parallel. GPUs love this.</li>
      <li><strong>Long memory.</strong> Every word can directly "look at" every other word, no matter how far apart.</li>
      <li><strong>Scales beautifully.</strong> You can stack 100+ layers and train on trillions of words.</li>
    </ul>
  </div>
</div>

<div class="aha">
  <div class="aha-label">The big idea</div>
  <h4>Get rid of recurrence entirely.</h4>
  <p>Instead of reading word-by-word and maintaining memory, the Transformer says: <strong>let every word see every other word, all at once.</strong> Use attention to figure out which connections matter. That's it.</p>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "The components: a tour of the Transformer block",
        body: `
<p>A Transformer is built from <strong>identical blocks stacked on top of each other</strong>, like floors in a building. Most modern Transformers have between 12 and 96 of these blocks. Each block contains the same set of components — let's meet them one by one.</p>

<div class="diagram">
  <svg viewBox="0 0 600 480" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <defs>
      <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
        <path d="M0,0 L0,6 L9,3 z" fill="#75706a"/>
      </marker>
    </defs>

    <!-- Input -->
    <rect x="200" y="430" width="200" height="40" rx="4" fill="#f1ede4" stroke="#d9d3c4"/>
    <text x="300" y="455" text-anchor="middle" font-size="14" fill="#1a1814">Input embeddings + positions</text>

    <!-- Arrow to Layer Norm 1 -->
    <line x1="300" y1="430" x2="300" y2="410" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow)"/>

    <!-- Block container -->
    <rect x="60" y="60" width="480" height="350" rx="8" fill="none" stroke="#b8362c" stroke-width="2" stroke-dasharray="6,4"/>
    <text x="80" y="50" font-size="13" fill="#b8362c" font-weight="600" letter-spacing="0.05em">ONE TRANSFORMER BLOCK</text>

    <!-- Layer Norm 1 -->
    <rect x="200" y="370" width="200" height="35" rx="4" fill="#fff" stroke="#75706a"/>
    <text x="300" y="392" text-anchor="middle" font-size="13" fill="#1a1814">Layer Normalization</text>
    <line x1="300" y1="370" x2="300" y2="350" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow)"/>

    <!-- Multi-head attention -->
    <rect x="160" y="290" width="280" height="60" rx="4" fill="#fff" stroke="#b8362c" stroke-width="2"/>
    <text x="300" y="315" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="600">Multi-Head Self-Attention</text>
    <text x="300" y="335" text-anchor="middle" font-size="11" fill="#75706a">"each word looks at every other word"</text>

    <!-- Residual 1 -->
    <line x1="540" y1="450" x2="540" y2="270" stroke="#2d6b6b" stroke-width="1.5" stroke-dasharray="4,3"/>
    <line x1="540" y1="270" x2="320" y2="270" stroke="#2d6b6b" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arrow)"/>
    <text x="555" y="360" font-size="11" fill="#2d6b6b" font-style="italic">residual</text>

    <!-- Add 1 -->
    <circle cx="300" cy="270" r="14" fill="#fff" stroke="#1a1814"/>
    <text x="300" y="275" text-anchor="middle" font-size="14" fill="#1a1814" font-weight="700">+</text>
    <line x1="300" y1="290" x2="300" y2="284" stroke="#75706a" stroke-width="1.5"/>
    <line x1="300" y1="256" x2="300" y2="240" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow)"/>

    <!-- Layer Norm 2 -->
    <rect x="200" y="200" width="200" height="35" rx="4" fill="#fff" stroke="#75706a"/>
    <text x="300" y="222" text-anchor="middle" font-size="13" fill="#1a1814">Layer Normalization</text>
    <line x1="300" y1="200" x2="300" y2="180" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow)"/>

    <!-- FFN -->
    <rect x="160" y="120" width="280" height="60" rx="4" fill="#fff" stroke="#a07f30" stroke-width="2"/>
    <text x="300" y="145" text-anchor="middle" font-size="14" fill="#a07f30" font-weight="600">Feed-Forward Network</text>
    <text x="300" y="165" text-anchor="middle" font-size="11" fill="#75706a">"each word thinks on its own"</text>

    <!-- Residual 2 -->
    <line x1="540" y1="270" x2="540" y2="100" stroke="#2d6b6b" stroke-width="1.5" stroke-dasharray="4,3"/>
    <line x1="540" y1="100" x2="320" y2="100" stroke="#2d6b6b" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arrow)"/>

    <!-- Add 2 -->
    <circle cx="300" cy="100" r="14" fill="#fff" stroke="#1a1814"/>
    <text x="300" y="105" text-anchor="middle" font-size="14" fill="#1a1814" font-weight="700">+</text>
    <line x1="300" y1="120" x2="300" y2="114" stroke="#75706a" stroke-width="1.5"/>
    <line x1="300" y1="86" x2="300" y2="65" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow)"/>

    <!-- Output -->
    <text x="300" y="35" text-anchor="middle" font-size="13" fill="#1a1814" font-weight="600">→ next block (or output)</text>
  </svg>
  <div class="diagram-caption">A single Transformer block. Modern LLMs stack dozens of these on top of each other.</div>
</div>

<p>Now let's meet each component:</p>

<h3>1️⃣ Token Embeddings</h3>
<p>Computers don't understand words — they understand numbers. <strong>Token embeddings</strong> convert each word (or part of a word) into a vector of numbers, typically 512 or 1024 long. Words with similar meanings end up with similar vectors.</p>

<div class="analogy">
  <span class="analogy-label">Think of it as</span>
  <p>A giant lookup table where "cat" → [0.2, -0.5, 0.8, ...], "dog" → [0.3, -0.4, 0.7, ...], and "car" → [-0.6, 0.9, 0.1, ...]. The model learns these numbers during training.</p>
</div>

<h3>2️⃣ Positional Encoding</h3>
<p>Here's a quirk: attention treats input as a <em>set</em>, not a <em>sequence</em>. If you shuffle the words "the cat sat on the mat" into "mat the on cat sat the", attention sees no difference!</p>

<p>To fix this, we add a <strong>positional encoding</strong> — basically a unique "position fingerprint" — to each word's embedding. Now position #1 looks different from position #2, even if it's the same word.</p>

<h3>3️⃣ Multi-Head Self-Attention <span style="color:var(--accent);">(the star of the show)</span></h3>
<p>This is the core innovation we covered in Unit 2. Every word builds three vectors: a <strong>Query</strong> (what am I looking for?), <strong>Keys</strong> (what do I have to offer?), and <strong>Values</strong> (here's my actual content). Attention scores measure how well queries match keys, and the output is a weighted mix of values.</p>

<p>"<strong>Multi-head</strong>" means we do this several times in parallel (typically 8–32 heads), each with its own perspective. One head might focus on grammar, another on meaning, another on long-range relationships.</p>

<h3>4️⃣ Feed-Forward Network (FFN)</h3>
<p>After attention has mixed information across positions, the <strong>FFN</strong> processes each position <em>independently</em>. It's a simple two-layer neural network: expand the dimension, apply a non-linear activation (usually GELU), then shrink back down.</p>

<div class="analogy">
  <span class="analogy-label">Think of attention vs FFN as</span>
  <p><strong>Attention</strong> is like a group meeting — every word talks to every other word. <strong>FFN</strong> is like quiet reflection afterwards — each word thinks about what it just heard, on its own.</p>
</div>

<h3>5️⃣ Residual Connections (the "skip connection")</h3>
<p>Notice in the diagram those teal dashed lines that "skip around" the components? Those are <strong>residual connections</strong>. Instead of just outputting <code>Attention(x)</code>, the block outputs <code>x + Attention(x)</code>.</p>

<p><strong>Why?</strong> Two reasons:</p>
<ul>
  <li>It gives gradients an easy path during training (no vanishing gradients).</li>
  <li>It lets each block learn a small <em>refinement</em> rather than re-deriving everything from scratch.</li>
</ul>

<h3>6️⃣ Layer Normalization</h3>
<p>The numbers flowing through the network can drift to extreme values, which makes training unstable. <strong>Layer normalization</strong> rescales each token's vector so its values stay in a healthy range. It's like a "thermostat" that keeps the activations at a stable temperature.</p>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">That's it — six ingredients</div>
    <p>Token embeddings, positional encoding, multi-head attention, feed-forward network, residual connections, and layer normalization. Combine them in the pattern shown above, stack the whole block 12–96 times, and you have ChatGPT, BERT, Llama, and almost every other modern AI.</p>
  </div>
</div>

<p class="reading-time">10 min read</p>
        `
      },

      {
        title: "How they all work together: a step-by-step walkthrough",
        body: `
<p>Let's trace what happens when you give a Transformer the sentence: <strong>"The cat sat on the mat"</strong>.</p>

<ol class="steps">
  <li>
    <strong>Tokenization</strong>
    <p>The sentence is broken into pieces called tokens. For our example: <code>["The", "cat", "sat", "on", "the", "mat"]</code> — 6 tokens. (For longer or rarer words, tokenizers split them into subword pieces.)</p>
  </li>
  <li>
    <strong>Embedding lookup</strong>
    <p>Each token is converted to a vector by looking it up in the embedding table. Now we have 6 vectors, each with (say) 512 numbers.</p>
  </li>
  <li>
    <strong>Add positional encoding</strong>
    <p>We add a unique position vector to each embedding. Now token #1's vector is different from a hypothetical token #5's vector, even if they were the same word.</p>
  </li>
  <li>
    <strong>Block 1: Multi-head attention</strong>
    <p>For each token, we compute Query, Key, Value. Every token attends to every token. The result: each output vector is a mix of the original 6, weighted by relevance. The word "it" might end up mostly looking at "cat".</p>
  </li>
  <li>
    <strong>Block 1: Add residual + Layer Norm</strong>
    <p>We add the input back (residual) and normalize. This stabilizes training.</p>
  </li>
  <li>
    <strong>Block 1: Feed-Forward Network</strong>
    <p>Each token's vector is passed through a small MLP — independent of other tokens — to refine its representation.</p>
  </li>
  <li>
    <strong>Block 1: Another residual + Layer Norm</strong>
    <p>Same as before. Now the output of block 1 is ready.</p>
  </li>
  <li>
    <strong>Repeat for blocks 2 through N</strong>
    <p>The same six steps happen again and again. Each block builds richer, more abstract representations: lower blocks capture grammar; higher blocks capture meaning and reasoning.</p>
  </li>
  <li>
    <strong>Output head</strong>
    <p>Depending on the task: for classification, we add a small linear layer on top of one token's final vector. For generation, we predict the next token by computing probabilities over the entire vocabulary.</p>
  </li>
</ol>

<div class="checkpoint">
  <span class="checkpoint-label">Check your understanding</span>
  <p>If a Transformer has 12 blocks, how many times does the input pass through "Multi-Head Attention + FFN"?</p>
  <details>
    <summary>Show answer</summary>
    <p><strong>12 times.</strong> Each block has one attention layer and one FFN. Stacking 12 blocks means the data passes through 12 attention layers and 12 FFN layers — alternating, with residuals and layer norm between them.</p>
  </details>
</div>

<p class="reading-time">6 min read</p>
        `
      },

      {
        title: "Encoder, Decoder, or both? Three flavors of Transformer",
        body: `
<p>The original 2017 Transformer was designed for <strong>translation</strong> (e.g. English → German). It had two halves: an encoder that reads the source sentence, and a decoder that writes the target sentence. But researchers soon realized you can use these halves separately — and three families emerged:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">📖</span>
      <strong>Encoder-only</strong>
      <p><strong>Reads and understands.</strong> Used for classification, search, and embedding. Famous example: BERT.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">✍️</span>
      <strong>Decoder-only</strong>
      <p><strong>Writes text.</strong> Generates one token at a time. Famous examples: GPT-4, Claude, Llama.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🔄</span>
      <strong>Encoder-Decoder</strong>
      <p><strong>Reads then writes.</strong> Best for translation, summarization. Examples: T5, original Transformer.</p>
    </div>
  </div>
</div>

<p>The architectures look slightly different:</p>

<ul>
  <li><strong>Encoder-only</strong> uses regular self-attention — every token sees every other token, in both directions.</li>
  <li><strong>Decoder-only</strong> uses <em>masked</em> (causal) self-attention — each token only sees the tokens <em>before</em> it. This is how it generates text one word at a time.</li>
  <li><strong>Encoder-decoder</strong> uses both, plus an extra "cross-attention" layer where the decoder looks at the encoder's output.</li>
</ul>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">Why "masked" attention?</div>
    <p>If you're training a model to predict the next word, it would be cheating to let it see future words! Masking forces the model to predict each word using only the words that came before — exactly what we want for text generation.</p>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "The math (now that you understand the picture)",
        body: `
<p>Now that the architecture makes intuitive sense, the equations should feel like notation, not magic. Here are the key ones:</p>

<h3>The attention operation</h3>
<p>Given queries $Q$, keys $K$, and values $V$:</p>

<p>$$\\text{Attention}(Q, K, V) = \\text{softmax}\\!\\left( \\frac{QK^\\top}{\\sqrt{d_k}} \\right) V$$</p>

<p>The $QK^\\top$ computes how well each query matches each key. Dividing by $\\sqrt{d_k}$ keeps the numbers from blowing up. Softmax converts scores to probabilities. Multiplying by $V$ gives the weighted output.</p>

<h3>The Feed-Forward Network</h3>
<p>For each token's vector $\\mathbf{x}$:</p>

<p>$$\\text{FFN}(\\mathbf{x}) = W_2 \\, \\text{GELU}(W_1 \\mathbf{x} + \\mathbf{b}_1) + \\mathbf{b}_2$$</p>

<p>It's just a 2-layer MLP. The intermediate dimension is usually 4× larger than the model dimension (e.g., 512 → 2048 → 512).</p>

<h3>The residual + layer-norm pattern</h3>
<p>Modern Transformers use the "pre-norm" style:</p>

<p>$$\\mathbf{x} \\leftarrow \\mathbf{x} + \\text{Attention}(\\text{LayerNorm}(\\mathbf{x}))$$</p>
<p>$$\\mathbf{x} \\leftarrow \\mathbf{x} + \\text{FFN}(\\text{LayerNorm}(\\mathbf{x}))$$</p>

<p>You normalize <em>before</em> the operation, not after. This is more stable when stacking many blocks.</p>

<h3>Sinusoidal positional encoding (the original recipe)</h3>
<p>$$PE_{(p, 2i)} = \\sin\\!\\left( \\frac{p}{10000^{2i/d}} \\right), \\quad PE_{(p, 2i+1)} = \\cos\\!\\left( \\frac{p}{10000^{2i/d}} \\right)$$</p>

<p>For each position $p$ and each dimension $i$, compute a sine or cosine value at a particular frequency. Different frequencies create unique "fingerprints" that the model learns to interpret.</p>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">Modern alternatives</div>
    <p>Modern LLMs (Llama, GPT-NeoX) often use <strong>RoPE</strong> (Rotary Position Embedding), which rotates query and key vectors instead of adding a position vector. It generalizes better to long sequences.</p>
  </div>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "Building a Transformer block in PyTorch",
        body: `
<p>Here's the entire Transformer block we just walked through, in about 25 lines of code. Read it slowly — every line maps to something we discussed.</p>

<pre><code class="language-python">import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    """
    A single Transformer block: attention + FFN, with residuals and layer norm.
    Modern 'pre-norm' style: normalize before each sub-layer.
    """
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        # Multi-head attention: 8 heads, each looking at the input differently
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        # Feed-forward network: expand → activate → shrink back
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),     # 512 → 2048
            nn.GELU(),                    # non-linear activation
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),     # 2048 → 512
        )

        # Two layer norms (one before attention, one before FFN)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        # Sub-layer 1: Attention with residual connection
        h = self.ln1(x)                                # normalize first
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.dropout(attn_out)                 # ADD residual

        # Sub-layer 2: FFN with residual connection
        h = self.ln2(x)                                # normalize first
        x = x + self.dropout(self.ffn(h))              # ADD residual

        return x


# Use it: stack 6 blocks to make a tiny Transformer
model = nn.Sequential(*[TransformerBlock() for _ in range(6)])

# Pretend input: batch of 2 sentences, each 10 tokens long, d_model = 512
x = torch.randn(2, 10, 512)
output = model(x)   # same shape: (2, 10, 512)
print(output.shape)  # torch.Size([2, 10, 512])
</code></pre>

<p>That's it. Stack a dozen of these blocks, prepend a token-embedding + positional-encoding layer, append a task-specific head, and you have the foundation of a real LLM.</p>

<div class="checkpoint">
  <span class="checkpoint-label">Check your understanding</span>
  <p>In the code above, <code>self.attn(h, h, h, ...)</code> passes the same tensor <code>h</code> three times. Why?</p>
  <details>
    <summary>Show answer</summary>
    <p>Because this is <strong>self-attention</strong>: the queries, keys, and values all come from the same input sequence. If we were doing cross-attention (in an encoder-decoder model), we'd pass the encoder's output for the keys and values, and the decoder's input for the queries.</p>
  </details>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "🚀 Pushing the boundary: what changed because of Transformers",
        body: `
<p>The Transformer didn't just improve a few benchmarks — it caused a paradigm shift in AI. Here's what became possible after 2017:</p>

<div class="applications">
  <h4>Real products you use, all powered by Transformers</h4>
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">💬</span>
      <strong>ChatGPT, Claude, Gemini</strong>
      <p>Conversational AI that can write essays, code, and answer complex questions. All decoder-only Transformers.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌍</span>
      <strong>Google Translate</strong>
      <p>Migrated to Transformer-based models around 2017–2020, giving a huge jump in translation quality.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">👨‍💻</span>
      <strong>GitHub Copilot, Cursor</strong>
      <p>AI code assistants that complete your code in real time. Decoder Transformers fine-tuned on code.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎨</span>
      <strong>DALL·E, Midjourney, Stable Diffusion</strong>
      <p>Image generators. The text-to-image part uses Transformers; some also use Transformers in the image-generation core.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎤</span>
      <strong>Whisper, Siri, Alexa</strong>
      <p>Speech recognition and assistants. Whisper (OpenAI) is a Transformer trained on 680,000 hours of audio.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🔍</span>
      <strong>Google Search</strong>
      <p>Uses BERT (an encoder Transformer) to better understand the meaning of your queries since 2019.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🧬</span>
      <strong>AlphaFold (protein folding)</strong>
      <p>DeepMind's revolutionary protein structure prediction model — yes, also a Transformer.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📷</span>
      <strong>Vision Transformers (ViT)</strong>
      <p>Image classification, medical imaging, self-driving — all applying Transformers to vision (Unit 5).</p>
    </div>
  </div>
</div>

<h3>Why did Transformers win so completely?</h3>
<ul>
  <li><strong>They scale.</strong> Doubling parameters and data reliably improves performance — a property called "scaling laws". RNNs hit a ceiling.</li>
  <li><strong>They're parallel.</strong> Modern GPUs and TPUs are built for parallel matrix multiplication. Transformers are essentially nothing but matrix multiplications.</li>
  <li><strong>They're general-purpose.</strong> The exact same architecture handles text, images, audio, video, code, proteins — anything you can turn into a sequence of tokens.</li>
  <li><strong>They support transfer learning.</strong> Pre-train once on huge data, fine-tune for any task. This is now the default workflow in AI.</li>
</ul>

<div class="aha">
  <div class="aha-label">The takeaway</div>
  <h4>One architecture to (almost) rule them all.</h4>
  <p>Before the Transformer, every problem in AI had its own specialized architecture: CNNs for images, RNNs for text, separate models for speech, etc. After 2017, the Transformer gradually replaced or absorbed most of them.</p>
  <p><strong>If you understand the Transformer, you understand the architectural backbone of modern AI.</strong></p>
</div>

<p class="reading-time">5 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Attention Is All You Need (the original paper)", author: "Vaswani et al., 2017 — arXiv:1706.03762", url: "https://arxiv.org/abs/1706.03762" },
      { type: "blog", title: "The Illustrated Transformer (must-read visual guide)", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-transformer/" },
      { type: "video", title: "Let's build GPT: from scratch, in code, spelled out", author: "Andrej Karpathy (YouTube, free)", url: "https://www.youtube.com/watch?v=kCc8FmEb1nY" },
      { type: "video", title: "But what is a GPT? Visual intro to Transformers", author: "3Blue1Brown", url: "https://www.youtube.com/watch?v=wjZofJX0v4M" },
      { type: "blog", title: "The Annotated Transformer (paper with PyTorch code line-by-line)", author: "Harvard NLP Group", url: "https://nlp.seas.harvard.edu/annotated-transformer/" },
      { type: "paper", title: "RoFormer: Rotary Position Embedding (modern positional encoding)", author: "Su et al., 2021 — arXiv:2104.09864", url: "https://arxiv.org/abs/2104.09864" }
    ]
  },

  // ==================== UNIT 4 ====================
  {
    id: 4,
    title: "Transformers in NLP: BERT, GPT, T5",
    shortDesc: "How encoder-only, decoder-only, and encoder-decoder Transformers reshaped natural language processing.",
    hours: 6,
    objectives: [
      "Explain the masked-language-model and next-sentence-prediction objectives of BERT.",
      "Describe the auto-regressive language-modeling objective behind the GPT series.",
      "Compare the pre-train-then-fine-tune paradigm with prompting and in-context learning.",
      "Implement a simple text classification pipeline using a pre-trained Transformer."
    ],
    sections: [
      {
        title: "The Pre-Train / Fine-Tune Paradigm",
        body: `
<p>The Transformer's most consequential cultural impact in NLP came from a simple recipe popularized by BERT (2018) and GPT (2018):</p>

<ol>
  <li><strong>Pre-train</strong> a large Transformer on enormous unlabeled text using a self-supervised objective.</li>
  <li><strong>Fine-tune</strong> on a small labeled dataset for the target task — or, with very large models, simply <em>prompt</em> the model with a few examples.</li>
</ol>

<p>This decouples expensive representation learning from cheap task adaptation, and it is now the default workflow for almost every NLP system in production.</p>
        `
      },
      {
        title: "BERT: Encoder-Only, Bidirectional",
        body: `
<p><strong>BERT (Bidirectional Encoder Representations from Transformers)</strong> uses only the Transformer encoder. Its key training objective is the <strong>Masked Language Model (MLM)</strong>: 15% of input tokens are randomly replaced with <code>[MASK]</code>, and the model must predict the originals from <em>both</em> left and right context.</p>

<p>$$\\mathcal{L}_{\\text{MLM}} = -\\sum_{i \\in \\mathcal{M}} \\log p(x_i \\mid \\mathbf{x}_{\\setminus \\mathcal{M}})$$</p>

<p>where $\\mathcal{M}$ is the set of masked positions. A second objective, Next Sentence Prediction (NSP), was later shown to be largely redundant and was dropped by RoBERTa.</p>

<p>BERT excels at <em>understanding</em> tasks: classification, named-entity recognition, question answering, sentence-pair similarity. It produces rich contextual embeddings but is not designed to generate text.</p>

<pre><code class="language-python">from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=3
)

inputs = tokenizer("This course is genuinely excellent.",
                   return_tensors="pt", padding=True, truncation=True)
with torch.no_grad():
    logits = model(**inputs).logits
predicted_class = logits.argmax(dim=-1).item()
</code></pre>
        `
      },
      {
        title: "GPT: Decoder-Only, Auto-Regressive",
        body: `
<p>The <strong>GPT (Generative Pre-trained Transformer)</strong> family uses only the Transformer decoder with masked self-attention. Its objective is plain <strong>next-token prediction</strong>:</p>

<p>$$\\mathcal{L}_{\\text{LM}} = -\\sum_{t=1}^{T} \\log p(x_t \\mid x_{<t})$$</p>

<p>This single objective, when scaled to billions of parameters and trillions of tokens, gave rise to <em>emergent</em> abilities: in-context learning, chain-of-thought reasoning, and competitive performance across tasks the model was never explicitly trained on.</p>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">From fine-tuning to prompting</div>
    <p>BERT-era NLP <em>added a head</em> for each task. GPT-3 and beyond showed that for sufficiently large models, you can <em>describe</em> the task in the prompt and get useful outputs without any gradient updates — a capability called <strong>in-context learning</strong>.</p>
  </div>
</div>
        `
      },
      {
        title: "T5 and the Encoder-Decoder Renaissance",
        body: `
<p><strong>T5 (Text-to-Text Transfer Transformer)</strong> reframed every NLP task as <em>text-to-text</em>: the input is a string ("translate English to German: ...") and the output is a string. With this unification, a single model architecture and a single loss handle classification, translation, summarization, and question answering.</p>

<p>Its pre-training objective is <strong>span corruption</strong>: contiguous spans of tokens are replaced with sentinel markers, and the encoder-decoder must reconstruct them. T5 demonstrated that encoder-decoder Transformers remain competitive even in the era of giant decoder-only models, especially for conditional generation tasks.</p>
        `
      },
      {
        title: "Modern Practice: Prompting, Instruction Tuning, RLHF",
        body: `
<p>Today's large language models combine three training stages:</p>

<ol>
  <li><strong>Pre-training</strong> on web-scale text via next-token prediction.</li>
  <li><strong>Instruction fine-tuning</strong> on curated (instruction, response) pairs to teach helpful behavior.</li>
  <li><strong>Preference optimization</strong> — RLHF, DPO, or related methods — to align outputs with human preferences.</li>
</ol>

<p>The result is a system that can be steered by natural-language prompts rather than retrained for each task. The remaining frontier — reasoning, factual reliability, tool use — is the active edge of current research.</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", author: "Devlin et al., 2018 — arXiv:1810.04805", url: "https://arxiv.org/abs/1810.04805" },
      { type: "paper", title: "Language Models are Few-Shot Learners (GPT-3)", author: "Brown et al., 2020 — arXiv:2005.14165", url: "https://arxiv.org/abs/2005.14165" },
      { type: "paper", title: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)", author: "Raffel et al., 2019 — arXiv:1910.10683", url: "https://arxiv.org/abs/1910.10683" },
      { type: "blog", title: "The Illustrated BERT, ELMo, and co.", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-bert/" },
      { type: "blog", title: "The Illustrated GPT-2", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-gpt2/" },
      { type: "docs", title: "Hugging Face Transformers documentation", author: "Hugging Face", url: "https://huggingface.co/docs/transformers/index" }
    ]
  },

  // ==================== UNIT 5 ====================
  {
    id: 5,
    title: "Transformers in Vision and Speech",
    shortDesc: "Vision Transformers (ViT), Whisper, and how attention generalizes beyond text.",
    hours: 6,
    objectives: [
      "Describe how Vision Transformers tokenize images into patches.",
      "Compare ViTs and CNNs on inductive bias, data efficiency, and scalability.",
      "Explain how Transformers underpin modern speech recognition systems like Whisper.",
      "Recognize the role of large-scale weak supervision in cross-modal Transformers."
    ],
    sections: [
      {
        title: "From Pixels to Tokens: Vision Transformers (ViT)",
        body: `
<p>The Vision Transformer (ViT) was a deliberate provocation: <em>can we apply a pure Transformer to images, with as few image-specific inductive biases as possible?</em> The answer turned out to be yes — provided you have enough data.</p>

<p>The recipe is strikingly simple:</p>

<ol>
  <li>Split an image $\\mathbf{x} \\in \\mathbb{R}^{H \\times W \\times C}$ into a grid of non-overlapping patches (e.g. $16\\times 16$).</li>
  <li>Flatten each patch and project it linearly into a $d$-dimensional <em>patch embedding</em>.</li>
  <li>Prepend a learnable <code>[CLS]</code> token, add learned positional embeddings, and feed the sequence into a standard Transformer encoder.</li>
  <li>Use the final <code>[CLS]</code> embedding as the global image representation.</li>
</ol>

<p>The number of "tokens" is $N = HW/P^2$. For a $224\\times 224$ image with $16\\times 16$ patches, $N = 196$ — comparable to a short paragraph of text.</p>
        `
      },
      {
        title: "ViT vs CNN: A Trade in Inductive Biases",
        body: `
<p>CNNs encode three powerful priors: locality, weight sharing (translation equivariance), and hierarchy. ViTs deliberately remove most of these. The consequences are predictable:</p>

<ul>
  <li>On <strong>small datasets</strong> (ImageNet-1k), CNNs win or tie — their priors save data.</li>
  <li>On <strong>massive datasets</strong> (JFT-300M, LAION-5B), ViTs surpass CNNs — they have more flexibility to learn task-relevant biases from data.</li>
  <li>ViTs <strong>scale more cleanly</strong> with parameters and data, in the same way that Transformers do for text.</li>
</ul>

<p>Hybrid architectures (Swin Transformer, ConvNeXt) try to recover the best of both worlds by reintroducing local windows or hierarchical structure.</p>

<pre><code class="language-python">import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image

processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224")

img = Image.open("cat.jpg")
inputs = processor(images=img, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
predicted_label = model.config.id2label[logits.argmax(-1).item()]
</code></pre>
        `
      },
      {
        title: "Speech Recognition with Transformers",
        body: `
<p>Automatic Speech Recognition (ASR) traditionally used hybrid HMM-DNN systems, then sequence-to-sequence RNNs with attention. Today the field is dominated by Transformer-based models:</p>

<ul>
  <li><strong>Wav2Vec 2.0</strong>: a self-supervised pre-training method for speech, learning contextual representations of raw audio.</li>
  <li><strong>Whisper</strong>: an encoder-decoder Transformer trained on 680,000 hours of weakly supervised multilingual audio. The encoder consumes log-mel spectrograms; the decoder generates text auto-regressively, conditioned on special tokens that select language and task (transcribe vs translate).</li>
</ul>

<p>The same architecture handles many languages, robust transcription, translation, and timestamp prediction — once again because <em>scale and unified objectives</em> beat task-specific engineering.</p>
        `
      },
      {
        title: "Beyond Single-Modality: CLIP and Multimodal Models",
        body: `
<p>Models like <strong>CLIP</strong> jointly train an image encoder and a text encoder so that matched image-caption pairs are close in a shared embedding space. This enables <em>zero-shot classification</em>: instead of training a classifier on labeled images, we encode candidate class names ("a photo of a cat") and pick the one closest to the image embedding.</p>

<p>Multimodal Transformers (Flamingo, LLaVA, Gemini, GPT-4V) extend this by feeding visual and textual tokens into a single Transformer backbone, enabling visual question answering, captioning, document understanding, and embodied reasoning. The architectural lesson is consistent: <em>tokenize anything, feed it to a Transformer, scale up</em>.</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)", author: "Dosovitskiy et al., 2020 — arXiv:2010.11929", url: "https://arxiv.org/abs/2010.11929" },
      { type: "paper", title: "Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)", author: "Radford et al., 2022 — arXiv:2212.04356", url: "https://arxiv.org/abs/2212.04356" },
      { type: "paper", title: "Wav2Vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", author: "Baevski et al., 2020 — arXiv:2006.11477", url: "https://arxiv.org/abs/2006.11477" },
      { type: "paper", title: "Learning Transferable Visual Models From Natural Language Supervision (CLIP)", author: "Radford et al., 2021 — arXiv:2103.00020", url: "https://arxiv.org/abs/2103.00020" },
      { type: "blog", title: "The Illustrated CLIP", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-stable-diffusion/" },
      { type: "video", title: "Vision Transformer (ViT) explained", author: "Yannic Kilcher", url: "https://www.youtube.com/watch?v=TrdevFK_am4" }
    ]
  },

  // ==================== UNIT 6 ====================
  {
    id: 6,
    title: "Advanced Generative Models",
    shortDesc: "VAEs, GANs, autoregressive generation, and a brief look at diffusion.",
    hours: 9,
    objectives: [
      "Derive the variational lower bound (ELBO) and the role of the reparameterization trick in VAEs.",
      "Explain the minimax objective of GANs and why training is difficult.",
      "Distinguish autoregressive, latent-variable, adversarial, and score-based generative models.",
      "Identify which generative family is appropriate for which task."
    ],
    sections: [
      {
        title: "What Is a Generative Model?",
        body: `
<p>A generative model learns a distribution $p_\\theta(\\mathbf{x})$ over data so that we can <strong>sample new examples</strong> resembling the training set. The four major families differ in how they parameterize and optimize this distribution:</p>

<ul>
  <li><strong>Autoregressive models</strong>: factorize $p(\\mathbf{x}) = \\prod_i p(x_i \\mid x_{<i})$ — exact likelihood, slow sampling.</li>
  <li><strong>Variational Autoencoders (VAEs)</strong>: introduce a latent variable $\\mathbf{z}$ and optimize a lower bound on the likelihood.</li>
  <li><strong>Generative Adversarial Networks (GANs)</strong>: a generator and a discriminator play an adversarial game — sharp samples, no explicit likelihood.</li>
  <li><strong>Diffusion / score-based models</strong>: learn to invert a gradual noising process — high quality, very strong empirically.</li>
</ul>
        `
      },
      {
        title: "Variational Autoencoders (VAEs)",
        body: `
<p>A VAE assumes data is generated from a latent variable $\\mathbf{z}$ via $p_\\theta(\\mathbf{x} \\mid \\mathbf{z})$, with a prior $p(\\mathbf{z}) = \\mathcal{N}(\\mathbf{0}, I)$. Computing the marginal $p_\\theta(\\mathbf{x}) = \\int p_\\theta(\\mathbf{x} \\mid \\mathbf{z}) p(\\mathbf{z}) \\, d\\mathbf{z}$ exactly is intractable, so we maximize the <strong>Evidence Lower Bound (ELBO)</strong>:</p>

<p>$$\\log p_\\theta(\\mathbf{x}) \\geq \\mathbb{E}_{q_\\phi(\\mathbf{z}\\mid\\mathbf{x})}\\!\\left[ \\log p_\\theta(\\mathbf{x}\\mid\\mathbf{z}) \\right] - D_{KL}\\!\\left( q_\\phi(\\mathbf{z}\\mid\\mathbf{x}) \\,\\|\\, p(\\mathbf{z}) \\right)$$</p>

<p>The encoder $q_\\phi(\\mathbf{z}\\mid\\mathbf{x})$ outputs a Gaussian $\\mathcal{N}(\\boldsymbol{\\mu}_\\phi(\\mathbf{x}), \\boldsymbol{\\sigma}_\\phi(\\mathbf{x})^2)$; the decoder $p_\\theta(\\mathbf{x}\\mid\\mathbf{z})$ reconstructs the input. The <strong>reparameterization trick</strong>:</p>

<p>$$\\mathbf{z} = \\boldsymbol{\\mu}_\\phi(\\mathbf{x}) + \\boldsymbol{\\sigma}_\\phi(\\mathbf{x}) \\odot \\boldsymbol{\\epsilon}, \\quad \\boldsymbol{\\epsilon} \\sim \\mathcal{N}(\\mathbf{0}, I)$$</p>

<p>moves the stochasticity into a noise variable, making the whole pipeline differentiable end-to-end.</p>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">What the two terms mean</div>
    <p>The first term is a <em>reconstruction loss</em>: did the decoder recover the input? The second term is a <em>regularizer</em>: how far did the encoded distribution drift from the prior? Together they shape a smooth, structured latent space we can sample from.</p>
  </div>
</div>
        `
      },
      {
        title: "Generative Adversarial Networks (GANs)",
        body: `
<p>A GAN pits two networks against each other:</p>

<ul>
  <li>The <strong>generator</strong> $G(\\mathbf{z})$ maps noise $\\mathbf{z} \\sim p_z$ to data-like samples.</li>
  <li>The <strong>discriminator</strong> $D(\\mathbf{x})$ tries to distinguish real samples from generated ones.</li>
</ul>

<p>They optimize the minimax objective:</p>

<p>$$\\min_G \\max_D \\, \\mathbb{E}_{\\mathbf{x}\\sim p_{\\text{data}}}\\!\\left[\\log D(\\mathbf{x})\\right] + \\mathbb{E}_{\\mathbf{z}\\sim p_z}\\!\\left[\\log(1 - D(G(\\mathbf{z})))\\right]$$</p>

<p>At equilibrium, $G$ matches the data distribution and $D$ outputs $\\tfrac{1}{2}$ everywhere. In practice GANs are <em>notoriously hard to train</em>: mode collapse, vanishing gradients, and instability are common. Major refinements include:</p>

<ul>
  <li><strong>DCGAN</strong>: convolutional architectures with batch norm and specific design rules.</li>
  <li><strong>Wasserstein GAN (WGAN)</strong>: replaces JS divergence with Earth-Mover distance, stabilizing training.</li>
  <li><strong>StyleGAN</strong>: introduces a mapping network and adaptive instance normalization, producing photorealistic faces.</li>
</ul>
        `
      },
      {
        title: "Autoregressive Generative Models",
        body: `
<p>Autoregressive models, including PixelRNN, PixelCNN, WaveNet, and modern LLMs, factorize the joint distribution over data dimensions sequentially:</p>

<p>$$p(\\mathbf{x}) = \\prod_{i=1}^{n} p(x_i \\mid x_1, \\dots, x_{i-1})$$</p>

<p>They give exact log-likelihoods, train stably by maximum likelihood, and produce sharp samples — but generation is intrinsically sequential, which makes high-resolution image or long-audio synthesis slow. They remain the workhorse for text generation precisely because text already has a natural ordering.</p>
        `
      },
      {
        title: "A Note on Diffusion Models",
        body: `
<p>Although the official syllabus emphasizes VAEs, GANs, and autoregressive models, the <strong>diffusion model</strong> family now dominates state-of-the-art image, audio, and video synthesis (Stable Diffusion, DALL·E 3, Sora). They are worth a brief mention.</p>

<p>The forward process gradually adds Gaussian noise to data over $T$ steps. The reverse process is a learned denoiser that, starting from pure noise, iteratively removes noise to recover a sample. The training objective reduces to predicting noise at random timesteps — remarkably simple and remarkably effective.</p>

<p>Conceptually they unify ideas from VAEs (latent variables), score matching, and stochastic differential equations. They tend to outperform GANs in fidelity and diversity, at the cost of slower sampling.</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Auto-Encoding Variational Bayes (VAE)", author: "Kingma & Welling, 2013 — arXiv:1312.6114", url: "https://arxiv.org/abs/1312.6114" },
      { type: "paper", title: "Generative Adversarial Networks", author: "Goodfellow et al., 2014 — arXiv:1406.2661", url: "https://arxiv.org/abs/1406.2661" },
      { type: "paper", title: "Denoising Diffusion Probabilistic Models", author: "Ho et al., 2020 — arXiv:2006.11239", url: "https://arxiv.org/abs/2006.11239" },
      { type: "paper", title: "A Style-Based Generator Architecture for GANs (StyleGAN)", author: "Karras et al., 2018 — arXiv:1812.04948", url: "https://arxiv.org/abs/1812.04948" },
      { type: "blog", title: "What are Diffusion Models?", author: "Lilian Weng (OpenAI)", url: "https://lilianweng.github.io/posts/2021-07-11-diffusion-models/" },
      { type: "video", title: "Variational Autoencoders Explained", author: "Arxiv Insights", url: "https://www.youtube.com/watch?v=9zKuYvjFFS8" }
    ]
  },

  // ==================== UNIT 7 ====================
  {
    id: 7,
    title: "Optimization Techniques",
    shortDesc: "AdamW, learning rate schedules, regularization, and the practical art of training deep models.",
    hours: 3,
    objectives: [
      "Explain why Adam-family optimizers dominate deep learning training in practice.",
      "Distinguish Adam from AdamW and explain the role of decoupled weight decay.",
      "Apply standard learning-rate schedules: step, cosine, warm-up.",
      "Describe regularization tools: dropout, label smoothing, gradient clipping, mixed-precision training."
    ],
    sections: [
      {
        title: "Why Vanilla SGD Is Often Not Enough",
        body: `
<p>Plain SGD is theoretically beautiful and sometimes empirically excellent, but on Transformers and other deep architectures it tends to be slow and sensitive to hyperparameters. The dominant family in modern practice is <strong>Adam</strong> and its descendants. Adam maintains running estimates of the first and second moments of the gradient:</p>

<p>$$m_t = \\beta_1 m_{t-1} + (1 - \\beta_1) g_t, \\quad v_t = \\beta_2 v_{t-1} + (1 - \\beta_2) g_t^2$$</p>

<p>$$\\hat{m}_t = \\frac{m_t}{1 - \\beta_1^t}, \\quad \\hat{v}_t = \\frac{v_t}{1 - \\beta_2^t}$$</p>

<p>$$\\theta_{t+1} = \\theta_t - \\eta \\, \\frac{\\hat{m}_t}{\\sqrt{\\hat{v}_t} + \\epsilon}$$</p>

<p>Effectively, each parameter gets its own adaptive learning rate. The bias-correction terms compensate for the zero initialization of $m_0$ and $v_0$.</p>
        `
      },
      {
        title: "AdamW: The Decoupled Weight-Decay Fix",
        body: `
<p>L2 regularization and weight decay are equivalent for plain SGD, but <em>not</em> for Adam — because Adam scales the gradient by $1/\\sqrt{\\hat{v}_t}$, the L2 penalty also gets rescaled in undesirable ways. <strong>AdamW</strong> fixes this by applying weight decay directly to the parameters, separately from the gradient update:</p>

<p>$$\\theta_{t+1} = \\theta_t - \\eta \\left( \\frac{\\hat{m}_t}{\\sqrt{\\hat{v}_t} + \\epsilon} + \\lambda \\theta_t \\right)$$</p>

<p>This single change consistently improves generalization, especially on Transformers. AdamW is now the default optimizer for nearly every large model.</p>
        `
      },
      {
        title: "Learning-Rate Schedules",
        body: `
<p>The learning rate is the single most important hyperparameter. Modern training rarely uses a constant LR; the standard recipe combines a <strong>warm-up</strong> with a <strong>decay</strong>:</p>

<ul>
  <li><strong>Linear warm-up</strong>: ramp from 0 to the peak LR over the first few thousand steps. This stabilizes Adam's noisy second-moment estimates early in training.</li>
  <li><strong>Cosine decay</strong>: smoothly anneal from the peak to a small final LR following $\\eta_t = \\eta_{\\min} + \\tfrac{1}{2}(\\eta_{\\max} - \\eta_{\\min})(1 + \\cos(\\pi t / T))$.</li>
  <li><strong>Step decay</strong>: divide the LR by 10 at fixed milestones (older but still effective for many CNNs).</li>
  <li><strong>Inverse square-root</strong>: $\\eta_t \\propto 1/\\sqrt{t}$ — the original Transformer schedule.</li>
</ul>

<pre><code class="language-python">from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import math

opt = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01,
            betas=(0.9, 0.95))

def lr_lambda(step, warmup=2000, total=100_000):
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = LambdaLR(opt, lr_lambda)
</code></pre>
        `
      },
      {
        title: "Regularization at Scale",
        body: `
<p>Modern training uses a combination of complementary regularizers, each addressing a different failure mode:</p>

<ul>
  <li><strong>Dropout</strong> (and its sibling drop-path / stochastic depth) — randomly zero activations or whole blocks during training.</li>
  <li><strong>Weight decay</strong> — pull parameters toward zero, shrinking unused capacity.</li>
  <li><strong>Label smoothing</strong> — replace one-hot targets with a softened distribution; prevents over-confident predictions.</li>
  <li><strong>Gradient clipping</strong> — cap the norm of the gradient (typically at 1.0) to prevent occasional huge updates from destabilizing training.</li>
  <li><strong>Data augmentation</strong> (RandAugment, MixUp, CutMix in vision; back-translation in NLP) — synthesize new training examples.</li>
  <li><strong>Early stopping</strong> — halt training when validation loss plateaus.</li>
</ul>
        `
      },
      {
        title: "Mixed Precision and Numerical Stability",
        body: `
<p>Training in half precision (FP16 or BF16) roughly halves memory consumption and speeds up matrix multiplies on modern GPUs/TPUs. The pitfall is that FP16 has a much smaller dynamic range than FP32, causing gradients to underflow.</p>

<p><strong>Automatic Mixed Precision (AMP)</strong> handles this by keeping master weights in FP32, computing the forward/backward pass in FP16 or BF16, and applying <em>loss scaling</em> to push small gradients into FP16's representable range. BF16 (used in TPUs and modern NVIDIA GPUs) has the same exponent range as FP32 and rarely needs loss scaling.</p>

<div class="callout warning">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">A practical checklist</div>
    <p>For a new training run: AdamW (β = 0.9, 0.95), warm-up + cosine LR, gradient clipping at 1.0, weight decay 0.01–0.1, BF16 mixed precision, dropout 0.0–0.1 (lower for larger models). These defaults work surprisingly often.</p>
  </div>
</div>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Adam: A Method for Stochastic Optimization", author: "Kingma & Ba, 2014 — arXiv:1412.6980", url: "https://arxiv.org/abs/1412.6980" },
      { type: "paper", title: "Decoupled Weight Decay Regularization (AdamW)", author: "Loshchilov & Hutter, 2017 — arXiv:1711.05101", url: "https://arxiv.org/abs/1711.05101" },
      { type: "paper", title: "SGDR: Stochastic Gradient Descent with Warm Restarts", author: "Loshchilov & Hutter, 2016 — arXiv:1608.03983", url: "https://arxiv.org/abs/1608.03983" },
      { type: "blog", title: "An overview of gradient descent optimization algorithms", author: "Sebastian Ruder", url: "https://www.ruder.io/optimizing-gradient-descent/" },
      { type: "docs", title: "PyTorch Automatic Mixed Precision", author: "PyTorch Foundation", url: "https://pytorch.org/docs/stable/amp.html" }
    ]
  },

  // ==================== UNIT 8 ====================
  {
    id: 8,
    title: "Scalability and Emerging Trends",
    shortDesc: "Distributed training, efficient attention, mixture-of-experts, and what is shaping the next generation.",
    hours: 6,
    objectives: [
      "Distinguish data parallelism, model parallelism, pipeline parallelism, and tensor parallelism.",
      "Describe Mixture-of-Experts (MoE) and why it is attractive for scaling.",
      "Recognize efficient-attention variants (sparse, linear, FlashAttention).",
      "Identify current research frontiers: long context, multimodality, agents, reasoning."
    ],
    sections: [
      {
        title: "Why Scale Is the Story",
        body: `
<p>Empirical scaling laws (Kaplan et al., 2020; Hoffmann et al., 2022) show a remarkably smooth relationship between loss and three quantities: model size $N$, data size $D$, and compute $C$. Roughly:</p>

<p>$$\\mathcal{L}(N, D) \\approx \\mathcal{L}_\\infty + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}$$</p>

<p>This means modest investments in scale — given enough data — yield predictable improvements. The Chinchilla scaling law refined this with a now-canonical recommendation: for a fixed compute budget, model size and training tokens should be scaled <em>together</em>, not just model size.</p>

<p>The engineering challenge: training a 70B parameter model on trillions of tokens is impossible on a single accelerator. We need <strong>parallelism</strong>.</p>
        `
      },
      {
        title: "Four Flavors of Distributed Training",
        body: `
<p>Modern training systems combine several forms of parallelism simultaneously:</p>

<ul>
  <li><strong>Data parallelism</strong> — each device holds a full copy of the model and processes a different mini-batch. Gradients are averaged across devices (all-reduce). Simple, but limited by per-device memory.</li>
  <li><strong>Model / tensor parallelism</strong> — split individual layers (e.g. the FFN's weight matrices) across devices. Communication-heavy but enables models too large for any single device. Megatron-LM is the canonical reference.</li>
  <li><strong>Pipeline parallelism</strong> — split the layer stack across devices, with micro-batches flowing through the pipeline. Reduces idle "bubbles" via clever scheduling (GPipe, 1F1B).</li>
  <li><strong>ZeRO / FSDP</strong> — shard optimizer states, gradients, and parameters across data-parallel ranks. Recovers most of data parallelism's simplicity while allowing far larger models.</li>
</ul>

<p>State-of-the-art systems (e.g. PaLM, Llama, GPT-4) use all four in combination — sometimes called <em>3D parallelism</em> or <em>4D parallelism</em>.</p>
        `
      },
      {
        title: "Mixture-of-Experts: Sparse Scaling",
        body: `
<p>A standard Transformer activates every parameter for every token. <strong>Mixture-of-Experts (MoE)</strong> replaces the FFN sub-layer with a bank of $E$ "expert" networks plus a learned <em>router</em> that selects a small number (typically 1 or 2) of experts per token:</p>

<p>$$\\text{MoE}(\\mathbf{x}) = \\sum_{i \\in \\text{TopK}(\\text{router}(\\mathbf{x}))} g_i(\\mathbf{x}) \\cdot E_i(\\mathbf{x})$$</p>

<p>This decouples <em>parameter count</em> from <em>compute per token</em>: a 1T-parameter MoE may use only ~50B parameters per forward pass. Models like Switch Transformer, Mixtral, and DeepSeek-MoE have shown strong empirical results, though they pose challenges in load balancing, communication, and inference systems.</p>
        `
      },
      {
        title: "Efficient Attention",
        body: `
<p>Standard self-attention is $O(n^2)$ in sequence length. For long-context applications (entire books, long videos, full codebases) we need better. Major approaches:</p>

<ul>
  <li><strong>Sparse attention</strong> (Longformer, BigBird) — restrict each token to attend to a structured subset of others.</li>
  <li><strong>Linear attention</strong> (Performer, Linformer) — replace softmax with a kernel that admits associative reordering, reducing complexity to $O(n)$.</li>
  <li><strong>FlashAttention</strong> — keep the full $O(n^2)$ math but reorganize the computation to be IO-aware on GPU SRAM, dramatically reducing wall-clock time and memory.</li>
  <li><strong>State-space models</strong> (Mamba, S4) — an alternative architecture with $O(n)$ or $O(n \\log n)$ complexity that is competitive with Transformers on long sequences.</li>
</ul>
        `
      },
      {
        title: "What's Next: Frontiers in 2024-2026",
        body: `
<p>Several research threads are reshaping the field at the time of writing:</p>

<ul>
  <li><strong>Long context</strong>: million-token windows are becoming common, enabling new applications in document analysis, agentic workflows, and few-shot learning at unprecedented scale.</li>
  <li><strong>Reasoning models</strong>: training models to "think before they answer" via chain-of-thought reinforcement learning (OpenAI o1, DeepSeek-R1, Anthropic's extended thinking).</li>
  <li><strong>Multimodal foundation models</strong>: a single model handling text, images, audio, video, and tool use natively, rather than via bolted-on adapters.</li>
  <li><strong>Agents</strong>: models that plan, use tools, and operate in real environments (browsers, codebases, robots) over long horizons.</li>
  <li><strong>Open-weight ecosystems</strong>: high-quality open models (Llama, Mistral, DeepSeek, Qwen) are democratizing access while pushing methodological transparency.</li>
</ul>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Scaling Laws for Neural Language Models", author: "Kaplan et al., 2020 — arXiv:2001.08361", url: "https://arxiv.org/abs/2001.08361" },
      { type: "paper", title: "Training Compute-Optimal Large Language Models (Chinchilla)", author: "Hoffmann et al., 2022 — arXiv:2203.15556", url: "https://arxiv.org/abs/2203.15556" },
      { type: "paper", title: "Switch Transformers: Scaling to Trillion Parameter Models", author: "Fedus et al., 2021 — arXiv:2101.03961", url: "https://arxiv.org/abs/2101.03961" },
      { type: "paper", title: "FlashAttention: Fast and Memory-Efficient Exact Attention", author: "Dao et al., 2022 — arXiv:2205.14135", url: "https://arxiv.org/abs/2205.14135" },
      { type: "paper", title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces", author: "Gu & Dao, 2023 — arXiv:2312.00752", url: "https://arxiv.org/abs/2312.00752" },
      { type: "blog", title: "How to Train Really Large Models on Many GPUs", author: "Lilian Weng", url: "https://lilianweng.github.io/posts/2021-09-25-train-large/" }
    ]
  },

  // ==================== UNIT 9 ====================
  {
    id: 9,
    title: "Explainability, Ethics & Future Directions",
    shortDesc: "Interpretability methods, fairness considerations, and the responsibility of building advanced AI.",
    hours: 3,
    objectives: [
      "Distinguish post-hoc interpretability methods from intrinsically interpretable models.",
      "Identify common sources of bias in deep learning systems and mitigation strategies.",
      "Recognize key ethical and regulatory frameworks (EU AI Act, NIST AI RMF, model cards).",
      "Articulate the practitioner's professional responsibilities when deploying advanced AI."
    ],
    sections: [
      {
        title: "Why Explainability Matters",
        body: `
<p>Deep models, especially Transformers with billions of parameters, are functionally <em>black boxes</em>. We can compute their outputs but not, in general, point to a simple rule that explains them. This matters for several reasons:</p>

<ul>
  <li><strong>Trust</strong> — users and stakeholders need to understand <em>why</em> a system made a decision before relying on it.</li>
  <li><strong>Debugging</strong> — when models fail, interpretability tools help diagnose the cause.</li>
  <li><strong>Compliance</strong> — regulations like the EU AI Act and the GDPR's "right to explanation" require interpretability for high-risk systems.</li>
  <li><strong>Safety</strong> — for systems whose decisions affect human welfare (medicine, hiring, criminal justice), opacity is itself a risk.</li>
</ul>
        `
      },
      {
        title: "Methods for Explaining Deep Models",
        body: `
<p>Explainability tools fall into several broad categories:</p>

<ul>
  <li><strong>Attribution methods</strong> — assign importance scores to input features. Examples: <em>Integrated Gradients</em>, <em>SHAP</em>, <em>LIME</em>, <em>Grad-CAM</em>.</li>
  <li><strong>Probing</strong> — train small classifiers on intermediate representations to test what information they encode (syntactic structure, factual knowledge, …).</li>
  <li><strong>Mechanistic interpretability</strong> — reverse-engineer what individual neurons, attention heads, or circuits compute. Anthropic's <em>circuits</em> work and <em>sparse autoencoders</em> are prominent examples.</li>
  <li><strong>Counterfactual explanations</strong> — find the minimal change to an input that flips the model's prediction.</li>
  <li><strong>Self-explanations</strong> — large language models can verbalize their reasoning, though the explanation is not always faithful.</li>
</ul>

<div class="callout warning">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">Faithfulness vs plausibility</div>
    <p>An explanation is <em>plausible</em> if it makes sense to a human and <em>faithful</em> if it actually reflects the model's computation. The two come apart: a plausible explanation can be entirely fabricated. Always evaluate faithfulness, not just plausibility.</p>
  </div>
</div>
        `
      },
      {
        title: "Bias and Fairness",
        body: `
<p>Models inherit biases from their training data, their objective, and the choices of their designers. Common manifestations include:</p>

<ul>
  <li><strong>Representation bias</strong> — under-representation of certain groups leads to worse performance for them.</li>
  <li><strong>Historical bias</strong> — past discrimination encoded in labels (e.g. hiring data) is reproduced by the model.</li>
  <li><strong>Measurement bias</strong> — proxies that correlate with protected attributes (e.g. zip code as a proxy for race).</li>
  <li><strong>Aggregation bias</strong> — a single model fails to capture meaningful subgroup differences.</li>
</ul>

<p>Mitigation requires intervention at multiple stages: balanced data collection, fairness-aware training objectives (demographic parity, equalized odds), post-hoc calibration, and continuous monitoring after deployment. There is no universal definition of "fair" — different criteria can be mutually incompatible, and the right choice is context-dependent and ethical, not purely technical.</p>
        `
      },
      {
        title: "Privacy, Security, and Misuse",
        body: `
<p>Beyond bias, advanced models raise additional concerns:</p>

<ul>
  <li><strong>Memorization</strong> — large models can memorize and regurgitate training data, including personal information.</li>
  <li><strong>Adversarial examples</strong> — imperceptible input perturbations cause confident misclassification.</li>
  <li><strong>Prompt injection</strong> — attackers manipulate LLMs through crafted inputs in retrieved documents or tool outputs.</li>
  <li><strong>Dual use and misuse</strong> — generative models can produce disinformation, non-consensual imagery, or assist in harmful activities.</li>
  <li><strong>Environmental cost</strong> — training large models has a meaningful carbon footprint that should be measured and reported.</li>
</ul>
        `
      },
      {
        title: "Frameworks and Professional Responsibilities",
        body: `
<p>Several frameworks formalize what it means to develop AI responsibly:</p>

<ul>
  <li>The <strong>EU AI Act</strong> (in force from 2024-2026) categorizes AI systems by risk and imposes obligations on high-risk deployments.</li>
  <li>The <strong>NIST AI Risk Management Framework</strong> provides a voluntary, structured approach to managing AI risks across the lifecycle.</li>
  <li><strong>Model Cards</strong> and <strong>Datasheets for Datasets</strong> document a model's intended use, performance across subgroups, training data, and limitations.</li>
  <li>Many institutions, including Saudi Arabia's <strong>SDAIA</strong>, have published national AI ethics principles.</li>
</ul>

<p>As a practicing engineer, your responsibilities are concrete:</p>

<ul>
  <li>Document data sources, model assumptions, and known limitations.</li>
  <li>Evaluate performance across the populations your system will serve.</li>
  <li>Test for adversarial robustness and prompt-injection resilience before deployment.</li>
  <li>Deploy monitoring so that real-world performance can be observed and degradations caught.</li>
  <li>Know when <em>not</em> to deploy: some problems should not be tackled with deep learning at all.</li>
</ul>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">A closing thought</div>
    <p>The architectures in this course will continue to evolve faster than any textbook can keep up. What endures is a way of thinking: clear problem formulation, careful evaluation, healthy skepticism toward results that are too good to be true, and a sense of responsibility for systems that increasingly affect real people.</p>
  </div>
</div>
        `
      }
    ],
    resources: [
      { type: "paper", title: "A Unified Approach to Interpreting Model Predictions (SHAP)", author: "Lundberg & Lee, 2017 — arXiv:1705.07874", url: "https://arxiv.org/abs/1705.07874" },
      { type: "paper", title: "Axiomatic Attribution for Deep Networks (Integrated Gradients)", author: "Sundararajan et al., 2017 — arXiv:1703.01365", url: "https://arxiv.org/abs/1703.01365" },
      { type: "paper", title: "Model Cards for Model Reporting", author: "Mitchell et al., 2018 — arXiv:1810.03993", url: "https://arxiv.org/abs/1810.03993" },
      { type: "paper", title: "Toy Models of Superposition", author: "Anthropic, 2022", url: "https://transformer-circuits.pub/2022/toy_model/index.html" },
      { type: "docs", title: "NIST AI Risk Management Framework", author: "U.S. National Institute of Standards and Technology", url: "https://www.nist.gov/itl/ai-risk-management-framework" },
      { type: "docs", title: "EU Artificial Intelligence Act — Official Text", author: "European Commission", url: "https://artificialintelligenceact.eu/" },
      { type: "blog", title: "Distill — Building Blocks of Interpretability", author: "Olah et al., Distill", url: "https://distill.pub/2018/building-blocks/" }
    ]
  }
];

// Expose globally for app.js
window.COURSE_CONTENT = COURSE_CONTENT;
