/* =========================================================
   Course Content — Advanced Deep Learning (AI4203)
   v3 — Simplified for undergraduate students
   ========================================================= */

const COURSE_CONTENT = [

  // ==================== UNIT 1 ====================
  {
    id: 1,
    title: "Foundations & Advanced Architectures",
    shortDesc: "A friendly refresher of how neural networks work, and a map of where this course is taking you.",
    hours: 3,
    story: "Before we explore Transformers, generative models, and the technology behind ChatGPT, let's make sure we're all on the same page about how neural networks actually work. This unit is a refresher — quick, visual, and aimed at building the right intuitions for everything that follows.",
    objectives: [
      "Explain in plain language what a neural network is and how it learns.",
      "Recognize the limits of older architectures (CNNs, RNNs) and why we needed new ideas.",
      "Get a bird's-eye view of where this course is going."
    ],
    sections: [
      {
        title: "What is a neural network, really?",
        body: `
<p>Let's start at the very beginning.</p>

<div class="definition">
  <p>A <strong>neural network</strong> is a stack of mathematical functions that takes in some data (a picture, a sentence, a sound) and produces an output (a label, a translation, a prediction). It's called "neural" because it was loosely inspired by neurons in the brain — but really, it's just <strong>chained matrix multiplications</strong>.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Think of it like a kitchen production line</span>
  <p>You feed in raw ingredients (data). Each station (a "layer") does one job — chops, mixes, seasons. Each station's output goes to the next. Eventually, a finished dish (the prediction) comes out the other end.</p>
  <p>Training the network is like fine-tuning each station's settings — temperatures, times, ratios — until the dishes consistently come out delicious.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Or like editing a photo through filters</span>
  <p>Imagine an Instagram-like app where each filter slightly transforms an image. After 20 filters, the original photo might be almost unrecognizable — turned into a sketch, a painting, or a mood board. Each layer of a neural network is a filter that transforms the data into a more useful form for the final task.</p>
</div>

<h3>The basic building block</h3>

<p>Every neural network is built from <strong>layers</strong>. The simplest layer does two things:</p>

<ol class="steps">
  <li><strong>Multiply by weights, add a bias</strong><p>Take the input numbers, multiply them by some learned numbers (called weights), and add a small adjustment (the bias). This is just linear math.</p></li>
  <li><strong>Apply a non-linearity</strong><p>Pass the result through a simple twist — like ReLU (which keeps positive values, zeros out negatives) or GELU. Without this twist, stacking layers would be pointless.</p></li>
</ol>

<p>That's it. Stack a bunch of these layers, and you've got a neural network. The "deep" in "deep learning" just means: lots of layers.</p>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "How does it learn?",
        body: `
<p>This is the part that feels like magic but isn't.</p>

<div class="analogy">
  <span class="analogy-label">Imagine you're teaching a kid to throw darts</span>
  <p>The kid throws → misses by 30 cm to the right → you say "too far right" → kid adjusts → throws again → misses by 10 cm → adjusts again → eventually hits the bullseye.</p>
  <p>That's exactly how neural networks learn. They make a guess, see how wrong they were, adjust slightly in the right direction, and repeat — millions of times.</p>
</div>

<h3>The 4 steps of training</h3>

<ol class="steps">
  <li><strong>Forward pass</strong><p>Send data through the network and get a prediction.</p></li>
  <li><strong>Compute the loss</strong><p>Measure how wrong the prediction was, using a loss function. Bigger error = bigger loss.</p></li>
  <li><strong>Backward pass (backpropagation)</strong><p>Trace backward through the network: which weights contributed most to the error? This step is the chain rule from calculus, but you don't need to compute it by hand — PyTorch does it for you.</p></li>
  <li><strong>Update the weights</strong><p>Nudge each weight slightly in the direction that <em>reduces</em> the loss. The size of the nudge is the <strong>learning rate</strong>. Repeat for the next batch of data.</p></li>
</ol>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">The whole training loop in 6 lines of PyTorch</div>
    <p>Read this once and you'll see how simple it is in practice:</p>
  </div>
</div>

<pre><code class="language-python">import torch.nn as nn

model = nn.Sequential(nn.Linear(784, 256), nn.GELU(), nn.Linear(256, 10))
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

# Training loop (one batch shown)
prediction = model(x)              # 1. forward pass
loss = loss_fn(prediction, y)      # 2. compute loss
loss.backward()                    # 3. backward pass (autograd!)
opt.step()                         # 4. update weights
opt.zero_grad()                    # reset for next batch
</code></pre>

<p>That's neural network training. Everything else in this course is variations on this theme.</p>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "The old champions: CNNs and RNNs (and where they got stuck)",
        body: `
<p>Before Transformers, two architectures dominated AI for a decade:</p>

<div class="diagram">
  <svg viewBox="0 0 700 300" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <text x="350" y="25" text-anchor="middle" font-size="14" fill="#75706a" font-weight="600" letter-spacing="0.05em">THE OLD CHAMPIONS (2012-2017)</text>

    <!-- CNN side -->
    <g>
      <rect x="40" y="55" width="290" height="220" rx="8" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
      <text x="185" y="85" text-anchor="middle" font-size="32">🖼️</text>
      <text x="185" y="115" text-anchor="middle" font-size="16" fill="#2d6b6b" font-weight="700">CNN — Vision</text>
      <line x1="60" y1="130" x2="310" y2="130" stroke="#d9d3c4"/>
      <text x="185" y="155" text-anchor="middle" font-size="13" fill="#1a1814">Looks at small image patches</text>
      <text x="185" y="173" text-anchor="middle" font-size="13" fill="#1a1814">("convolutions")</text>
      <text x="185" y="200" text-anchor="middle" font-size="12" fill="#75706a">Used for: photos, medical imaging,</text>
      <text x="185" y="216" text-anchor="middle" font-size="12" fill="#75706a">face detection, self-driving</text>
      <text x="185" y="248" text-anchor="middle" font-size="12" fill="#bd5147" font-style="italic">⚠ Hard to capture long-range patterns</text>
      <text x="185" y="265" text-anchor="middle" font-size="12" fill="#bd5147" font-style="italic">⚠ Locked into image-shaped data</text>
    </g>

    <!-- RNN side -->
    <g>
      <rect x="370" y="55" width="290" height="220" rx="8" fill="#fff" stroke="#a07f30" stroke-width="2"/>
      <text x="515" y="85" text-anchor="middle" font-size="32">📜</text>
      <text x="515" y="115" text-anchor="middle" font-size="16" fill="#a07f30" font-weight="700">RNN/LSTM — Sequences</text>
      <line x1="390" y1="130" x2="640" y2="130" stroke="#d9d3c4"/>
      <text x="515" y="155" text-anchor="middle" font-size="13" fill="#1a1814">Reads one word at a time,</text>
      <text x="515" y="173" text-anchor="middle" font-size="13" fill="#1a1814">keeps a "memory"</text>
      <text x="515" y="200" text-anchor="middle" font-size="12" fill="#75706a">Used for: translation, speech,</text>
      <text x="515" y="216" text-anchor="middle" font-size="12" fill="#75706a">chatbots, time series</text>
      <text x="515" y="248" text-anchor="middle" font-size="12" fill="#bd5147" font-style="italic">⚠ Slow (sequential) — can't use GPU well</text>
      <text x="515" y="265" text-anchor="middle" font-size="12" fill="#bd5147" font-style="italic">⚠ Forgets long-distance information</text>
    </g>
  </svg>
  <div class="diagram-caption">CNNs ruled vision; RNNs/LSTMs ruled sequences. Both had hard ceilings.</div>
</div>

<h3>🖼️ CNNs (Convolutional Neural Networks)</h3>

<div class="analogy">
  <span class="analogy-label">Like looking at a photo through a small window</span>
  <p>A CNN slides a small "window" (called a kernel or filter) across an image, looking at one little patch at a time. The first layer sees edges and textures. Deeper layers combine those into eyes, ears, faces, scenes. CNNs are amazing at images — but they really only know how to look at <em>local</em> neighborhoods.</p>
</div>

<p><strong>The problem:</strong> CNNs only see what's nearby. To understand connections far apart in an image (or to handle anything that isn't grid-shaped), they have to be made very deep — and even then, they struggle.</p>

<h3>📜 RNNs (Recurrent Neural Networks)</h3>

<div class="analogy">
  <span class="analogy-label">Like reading a book with goldfish memory</span>
  <p>RNNs read a sequence one element at a time, updating a small "memory" along the way. By word #5, the memory has compressed everything from words #1-#4. By word #50, that compressed memory has been overwritten so many times that word #1 is mostly forgotten.</p>
</div>

<p><strong>The problem:</strong> RNNs forget. And because they read sequentially (word #2 must wait for word #1 to finish), they can't take advantage of the parallel power of modern GPUs.</p>

<div class="aha">
  <div class="aha-label">Why this matters</div>
  <h4>Both architectures hit a wall around 2016-2017.</h4>
  <p>People kept making them bigger and bigger, but performance plateaued. CNNs couldn't scale to gigantic models. RNNs were too slow. Researchers were ready for something completely new.</p>
  <p>That something arrived in June 2017: the <strong>Transformer</strong>. Stay tuned for Unit 2 and 3.</p>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "The roadmap: where this course will take you",
        body: `
<p>You're about to embark on a journey through the most exciting decade in AI history. Here's the route:</p>

<div class="diagram">
  <svg viewBox="0 0 700 480" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <defs>
      <marker id="rmArr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#75706a"/>
      </marker>
    </defs>
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">9 UNITS, 1 JOURNEY</text>

    <!-- Unit boxes -->
    <g>
      <rect x="20" y="60" width="200" height="60" rx="6" fill="#fff" stroke="#75706a" stroke-width="2"/>
      <text x="120" y="85" text-anchor="middle" font-size="13" fill="#1a1814" font-weight="600">U1: Foundations</text>
      <text x="120" y="105" text-anchor="middle" font-size="11" fill="#75706a">(you are here)</text>

      <rect x="250" y="60" width="200" height="60" rx="6" fill="#fff" stroke="#b8362c" stroke-width="2"/>
      <text x="350" y="85" text-anchor="middle" font-size="13" fill="#b8362c" font-weight="600">U2: Attention</text>
      <text x="350" y="105" text-anchor="middle" font-size="11" fill="#75706a">the magic ingredient</text>

      <rect x="480" y="60" width="200" height="60" rx="6" fill="#fff" stroke="#b8362c" stroke-width="2"/>
      <text x="580" y="85" text-anchor="middle" font-size="13" fill="#b8362c" font-weight="600">U3: Transformer</text>
      <text x="580" y="105" text-anchor="middle" font-size="11" fill="#75706a">the architecture</text>

      <rect x="20" y="150" width="200" height="60" rx="6" fill="#fff" stroke="#a07f30" stroke-width="2"/>
      <text x="120" y="175" text-anchor="middle" font-size="13" fill="#a07f30" font-weight="600">U4: NLP (BERT, GPT)</text>
      <text x="120" y="195" text-anchor="middle" font-size="11" fill="#75706a">language tasks</text>

      <rect x="250" y="150" width="200" height="60" rx="6" fill="#fff" stroke="#a07f30" stroke-width="2"/>
      <text x="350" y="175" text-anchor="middle" font-size="13" fill="#a07f30" font-weight="600">U5: Vision &amp; Speech</text>
      <text x="350" y="195" text-anchor="middle" font-size="11" fill="#75706a">images, audio</text>

      <rect x="480" y="150" width="200" height="60" rx="6" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
      <text x="580" y="175" text-anchor="middle" font-size="13" fill="#2d6b6b" font-weight="600">U6: Generative</text>
      <text x="580" y="195" text-anchor="middle" font-size="11" fill="#75706a">VAE, GAN, Diffusion</text>

      <rect x="20" y="240" width="200" height="60" rx="6" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
      <text x="120" y="265" text-anchor="middle" font-size="13" fill="#2d6b6b" font-weight="600">U7: Optimization</text>
      <text x="120" y="285" text-anchor="middle" font-size="11" fill="#75706a">how we train</text>

      <rect x="250" y="240" width="200" height="60" rx="6" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
      <text x="350" y="265" text-anchor="middle" font-size="13" fill="#2d6b6b" font-weight="600">U8: Scaling</text>
      <text x="350" y="285" text-anchor="middle" font-size="11" fill="#75706a">going huge</text>

      <rect x="480" y="240" width="200" height="60" rx="6" fill="#fff" stroke="#75706a" stroke-width="2"/>
      <text x="580" y="265" text-anchor="middle" font-size="13" fill="#1a1814" font-weight="600">U9: Ethics &amp; Future</text>
      <text x="580" y="285" text-anchor="middle" font-size="11" fill="#75706a">responsibility</text>
    </g>

    <!-- Arrows -->
    <line x1="220" y1="90" x2="248" y2="90" stroke="#75706a" stroke-width="2" marker-end="url(#rmArr)"/>
    <line x1="450" y1="90" x2="478" y2="90" stroke="#75706a" stroke-width="2" marker-end="url(#rmArr)"/>
    <line x1="580" y1="120" x2="580" y2="148" stroke="#75706a" stroke-width="2" marker-end="url(#rmArr)"/>
    <line x1="478" y1="180" x2="450" y2="180" stroke="#75706a" stroke-width="2" marker-end="url(#rmArr)"/>
    <line x1="248" y1="180" x2="220" y2="180" stroke="#75706a" stroke-width="2" marker-end="url(#rmArr)"/>
    <line x1="120" y1="210" x2="120" y2="238" stroke="#75706a" stroke-width="2" marker-end="url(#rmArr)"/>
    <line x1="220" y1="270" x2="248" y2="270" stroke="#75706a" stroke-width="2" marker-end="url(#rmArr)"/>
    <line x1="450" y1="270" x2="478" y2="270" stroke="#75706a" stroke-width="2" marker-end="url(#rmArr)"/>

    <!-- End reward -->
    <rect x="180" y="370" width="340" height="70" rx="8" fill="#f0d6d3" stroke="#b8362c" stroke-width="2"/>
    <text x="350" y="400" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="700">🎓 You'll understand modern AI</text>
    <text x="350" y="422" text-anchor="middle" font-size="12" fill="#1a1814">From ChatGPT internals to scaling laws</text>
  </svg>
  <div class="diagram-caption">Your 9-unit journey through the modern AI stack.</div>
</div>

<h3>What you'll be able to do by the end</h3>

<ul>
  <li>📖 <strong>Read research papers.</strong> arXiv won't be intimidating anymore.</li>
  <li>🛠️ <strong>Build with Transformers.</strong> Use Hugging Face, fine-tune models for new tasks.</li>
  <li>💡 <strong>Understand the news.</strong> When a new model drops, you'll know what's actually new about it.</li>
  <li>⚖️ <strong>Make informed choices.</strong> CNN or Transformer? VAE or GAN? You'll know when each makes sense.</li>
  <li>🌍 <strong>Think responsibly.</strong> About bias, environmental cost, deployment, and the broader impact.</li>
</ul>

<p>Let's get started. Next up: <strong>Unit 2 — Attention</strong>, the single most important idea in modern AI.</p>

<p class="reading-time">3 min read</p>
        `
      }
    ],
    resources: [
      { type: "video", title: "Neural Networks — Full Visual Series (start here!)", author: "3Blue1Brown — most beautiful intro on the internet", url: "https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi" },
      { type: "blog", title: "A Recipe for Training Neural Networks", author: "Andrej Karpathy", url: "https://karpathy.github.io/2019/04/25/recipe/" },
      { type: "paper", title: "Deep Learning (Nature review article)", author: "LeCun, Bengio & Hinton, 2015", url: "https://www.nature.com/articles/nature14539" },
      { type: "docs", title: "PyTorch Official Tutorials", author: "PyTorch Foundation", url: "https://pytorch.org/tutorials/" },
      { type: "docs", title: "Deep Learning Book (free online)", author: "Goodfellow, Bengio & Courville", url: "https://www.deeplearningbook.org/" }
    ]
  },

  // ==================== UNIT 2 ====================
  {
    id: 2,
    title: "Attention Mechanisms",
    shortDesc: "The single idea that changed AI. We'll demystify attention with everyday analogies before touching the math.",
    hours: 6,
    story: "If the Transformer is the engine of modern AI, attention is the fuel. It's a remarkably simple idea — let every part of the input look at every other part — but it solved problems that had stumped researchers for years. In this unit, we'll build up the intuition until attention feels obvious.",
    objectives: [
      "Explain attention to a friend using a real-life analogy.",
      "Identify what queries, keys, and values are — without panicking.",
      "Understand the difference between self-attention, cross-attention, and masked attention.",
      "See why 'multi-head' attention is more powerful than 'single-head'."
    ],
    sections: [
      {
        title: "What problem does attention solve?",
        body: `
<p>Imagine reading this sentence:</p>

<p style="text-align:center; font-style:italic; font-family:'Fraunces', serif; font-size:1.2rem; color:var(--ink); margin: 1.5rem 0;">
"The trophy didn't fit in the suitcase because <strong>it</strong> was too big."
</p>

<p>What does <em>"it"</em> refer to? The trophy or the suitcase?</p>

<p>You instantly know it's the trophy. But how? Your brain quickly looked at the words around "it", weighed which ones make sense, and concluded "trophy". You didn't read the sentence by holding all words equally in mind — you <strong>focused</strong> on the relevant ones.</p>

<div class="definition">
  <p><strong>Attention</strong> is a way for a neural network to do exactly that: when processing one piece of information, decide which <em>other</em> pieces of information are most relevant — and focus on those.</p>
</div>

<h3>Three more analogies to nail down the intuition</h3>

<div class="analogy">
  <span class="analogy-label">Analogy 1 — A search engine in your head</span>
  <p>You type "best phone 2026" into Google. Google compares your query to billions of web pages and returns the most relevant ones, ranked by how well they match. Attention works the same way: each word sends out a "query" and gets back a weighted mix of the most relevant other words.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Analogy 2 — Looking around in a noisy room</span>
  <p>You're at a wedding with 200 guests. Everyone's talking. But when your name is mentioned across the room, your ears perk up — your brain has tuned out everyone else and zeroed in on the relevant audio. That's attention: filtering signal from noise based on what matters to you.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Analogy 3 — Highlighting key sentences in a textbook</span>
  <p>When studying for an exam, you don't memorize every sentence equally. You highlight the key ones, mark important formulas, dog-ear pages with definitions. Different sentences get different weights based on relevance. Attention does the same thing automatically, for every word in every sentence.</p>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "Queries, Keys, and Values — the search engine inside",
        body: `
<p>Attention works through three pieces called <strong>Query, Key, and Value</strong>. These names come from databases and information retrieval, but the idea is super simple.</p>

<div class="diagram">
  <svg viewBox="0 0 700 360" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <defs>
      <marker id="qkvArr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#75706a"/>
      </marker>
    </defs>
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">ATTENTION = LIBRARY SEARCH</text>

    <!-- Query -->
    <rect x="40" y="70" width="180" height="80" rx="8" fill="#fff" stroke="#b8362c" stroke-width="2"/>
    <text x="130" y="100" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="700">QUERY (Q)</text>
    <text x="130" y="120" text-anchor="middle" font-size="12" fill="#1a1814">"What am I</text>
    <text x="130" y="135" text-anchor="middle" font-size="12" fill="#1a1814">looking for?"</text>

    <!-- Keys -->
    <rect x="260" y="70" width="180" height="80" rx="8" fill="#fff" stroke="#a07f30" stroke-width="2"/>
    <text x="350" y="100" text-anchor="middle" font-size="14" fill="#a07f30" font-weight="700">KEYS (K)</text>
    <text x="350" y="120" text-anchor="middle" font-size="12" fill="#1a1814">"Here are the labels</text>
    <text x="350" y="135" text-anchor="middle" font-size="12" fill="#1a1814">on each book"</text>

    <!-- Values -->
    <rect x="480" y="70" width="180" height="80" rx="8" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
    <text x="570" y="100" text-anchor="middle" font-size="14" fill="#2d6b6b" font-weight="700">VALUES (V)</text>
    <text x="570" y="120" text-anchor="middle" font-size="12" fill="#1a1814">"Here's the actual</text>
    <text x="570" y="135" text-anchor="middle" font-size="12" fill="#1a1814">content of each book"</text>

    <!-- Step 1: Q meets K -->
    <line x1="130" y1="150" x2="200" y2="200" stroke="#75706a" stroke-width="2" marker-end="url(#qkvArr)"/>
    <line x1="350" y1="150" x2="280" y2="200" stroke="#75706a" stroke-width="2" marker-end="url(#qkvArr)"/>

    <rect x="180" y="200" width="220" height="50" rx="6" fill="#f1ede4" stroke="#75706a"/>
    <text x="290" y="222" text-anchor="middle" font-size="13" fill="#1a1814" font-weight="600">Step 1: Compare Q with each K</text>
    <text x="290" y="240" text-anchor="middle" font-size="11" fill="#75706a">→ scores: which book matches?</text>

    <!-- Step 2: softmax -->
    <line x1="290" y1="250" x2="290" y2="278" stroke="#75706a" stroke-width="2" marker-end="url(#qkvArr)"/>
    <rect x="180" y="280" width="220" height="40" rx="6" fill="#f1ede4" stroke="#75706a"/>
    <text x="290" y="305" text-anchor="middle" font-size="12" fill="#1a1814">Step 2: Convert scores → percentages (softmax)</text>

    <!-- Step 3: weighted V -->
    <line x1="400" y1="300" x2="478" y2="220" stroke="#75706a" stroke-width="2" stroke-dasharray="5,3"/>
    <line x1="478" y1="220" x2="510" y2="160" stroke="#75706a" stroke-width="2" stroke-dasharray="5,3"/>

    <rect x="430" y="200" width="240" height="50" rx="6" fill="#f0d6d3" stroke="#b8362c"/>
    <text x="550" y="222" text-anchor="middle" font-size="13" fill="#b8362c" font-weight="600">Step 3: Weighted mix of V</text>
    <text x="550" y="240" text-anchor="middle" font-size="11" fill="#75706a">→ the answer!</text>
  </svg>
  <div class="diagram-caption">Attention is just: send a query, score against keys, take a weighted mix of values.</div>
</div>

<div class="analogy">
  <span class="analogy-label">The library analogy</span>
  <p>Imagine you walk into a library and ask the librarian: <em>"I need a book about cooking pasta."</em></p>
  <ul>
    <li>Your <strong>query (Q)</strong> = "cooking pasta"</li>
    <li>Each book's <strong>key (K)</strong> = its title/category label</li>
    <li>Each book's <strong>value (V)</strong> = the actual content of the book</li>
  </ul>
  <p>The librarian looks at your query, compares it with each book's key (label), and gives you a weighted recommendation: 70% from "Italian Cooking", 20% from "Mediterranean Diet", 10% from "Chef's Notes". You get a smart blend of the most relevant content — not just one book.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Or: a sentence as a group of friends</span>
  <p>Each word in a sentence is like a friend at a coffee shop. When you ask "what's the situation here?", each friend has:</p>
  <ul>
    <li>A <strong>query</strong>: what they want to know more about</li>
    <li>A <strong>key</strong>: what kind of info they offer (e.g. "I know about politics")</li>
    <li>A <strong>value</strong>: their actual opinion or info</li>
  </ul>
  <p>Each friend asks the others, listens most to the ones who offer relevant info, and updates their understanding accordingly. That's self-attention.</p>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "Self-attention vs cross-attention vs masked attention",
        body: `
<p>The same Q-K-V machinery works in three different "modes". The only thing that changes is <em>where Q, K, V come from</em>, and <em>which connections are allowed</em>.</p>

<div class="diagram">
  <svg viewBox="0 0 700 380" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">3 KINDS OF ATTENTION</text>

    <!-- Self-attention -->
    <g>
      <text x="115" y="60" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="700">Self-attention</text>
      <text x="115" y="76" text-anchor="middle" font-size="11" fill="#75706a" font-style="italic">Q,K,V from same source</text>

      <rect x="40" y="100" width="150" height="50" rx="6" fill="#f0d6d3" stroke="#b8362c"/>
      <text x="115" y="125" text-anchor="middle" font-size="11" fill="#1a1814">"The cat sat..."</text>

      <line x1="55" y1="160" x2="55" y2="220" stroke="#b8362c" stroke-width="1.5"/>
      <line x1="55" y1="220" x2="175" y2="220" stroke="#b8362c" stroke-width="1.5"/>
      <line x1="175" y1="220" x2="175" y2="160" stroke="#b8362c" stroke-width="1.5"/>
      <text x="115" y="250" text-anchor="middle" font-size="11" fill="#75706a">Q, K, V all from</text>
      <text x="115" y="265" text-anchor="middle" font-size="11" fill="#75706a">"the cat sat..."</text>

      <text x="115" y="295" text-anchor="middle" font-size="11" fill="#1a1814" font-weight="600">Used in:</text>
      <text x="115" y="312" text-anchor="middle" font-size="11" fill="#75706a">BERT encoder, all blocks</text>
    </g>

    <!-- Masked attention -->
    <g>
      <text x="350" y="60" text-anchor="middle" font-size="14" fill="#a07f30" font-weight="700">Masked self-attention</text>
      <text x="350" y="76" text-anchor="middle" font-size="11" fill="#75706a" font-style="italic">No peeking at the future</text>

      <rect x="265" y="100" width="170" height="50" rx="6" fill="#fff" stroke="#a07f30"/>
      <text x="280" y="125" font-size="11" fill="#1a1814">▮ ▮ ▮ ▒ ▒ ▒</text>
      <text x="350" y="142" text-anchor="middle" font-size="10" fill="#75706a">visible | hidden</text>

      <line x1="280" y1="160" x2="280" y2="220" stroke="#a07f30" stroke-width="1.5"/>
      <line x1="280" y1="220" x2="420" y2="220" stroke="#a07f30" stroke-width="1.5"/>

      <text x="350" y="250" text-anchor="middle" font-size="11" fill="#75706a">Each word can only see</text>
      <text x="350" y="265" text-anchor="middle" font-size="11" fill="#75706a">words that came BEFORE it</text>

      <text x="350" y="295" text-anchor="middle" font-size="11" fill="#1a1814" font-weight="600">Used in:</text>
      <text x="350" y="312" text-anchor="middle" font-size="11" fill="#75706a">GPT, ChatGPT (generation)</text>
    </g>

    <!-- Cross-attention -->
    <g>
      <text x="585" y="60" text-anchor="middle" font-size="14" fill="#2d6b6b" font-weight="700">Cross-attention</text>
      <text x="585" y="76" text-anchor="middle" font-size="11" fill="#75706a" font-style="italic">Q from one, K,V from another</text>

      <rect x="510" y="100" width="70" height="50" rx="6" fill="#fff" stroke="#2d6b6b"/>
      <text x="545" y="125" text-anchor="middle" font-size="10" fill="#1a1814">English</text>
      <text x="545" y="140" text-anchor="middle" font-size="10" fill="#75706a">(Q)</text>

      <rect x="600" y="100" width="70" height="50" rx="6" fill="#fff" stroke="#2d6b6b"/>
      <text x="635" y="125" text-anchor="middle" font-size="10" fill="#1a1814">Spanish</text>
      <text x="635" y="140" text-anchor="middle" font-size="10" fill="#75706a">(K, V)</text>

      <line x1="545" y1="160" x2="545" y2="200" stroke="#2d6b6b" stroke-width="1.5"/>
      <line x1="545" y1="200" x2="635" y2="200" stroke="#2d6b6b" stroke-width="1.5"/>
      <line x1="635" y1="200" x2="635" y2="160" stroke="#2d6b6b" stroke-width="1.5"/>

      <text x="585" y="240" text-anchor="middle" font-size="11" fill="#75706a">English asks Spanish</text>
      <text x="585" y="255" text-anchor="middle" font-size="11" fill="#75706a">"what does this mean?"</text>

      <text x="585" y="295" text-anchor="middle" font-size="11" fill="#1a1814" font-weight="600">Used in:</text>
      <text x="585" y="312" text-anchor="middle" font-size="11" fill="#75706a">Translation, T5, decoder</text>
    </g>
  </svg>
  <div class="diagram-caption">Three modes of attention. Same math, different connections.</div>
</div>

<h3>🔴 Self-attention — "everyone in the room"</h3>

<p>Q, K, and V all come from the <em>same</em> sequence. Every word looks at every word, including itself. This is what BERT uses, and it's what every encoder block uses.</p>

<h3>🟡 Masked self-attention — "no peeking at the future"</h3>

<div class="analogy">
  <span class="analogy-label">Like a magic show with a blindfold</span>
  <p>If you're training a model to predict the next word, you can't let it peek at the future words — that would be cheating! Masked attention puts a "blindfold" so each word can only attend to words that came <em>before</em> it. This is what GPT, Claude, and Llama use during generation.</p>
</div>

<h3>🟢 Cross-attention — "asking another sequence for help"</h3>

<p>Q comes from one sequence (e.g., the words you're trying to translate <em>to</em>), and K, V come from another (e.g., the original sentence you're translating <em>from</em>). This is how encoder-decoder models like T5 work for translation.</p>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "Multi-head attention — multiple perspectives at once",
        body: `
<p>Single-head attention has one drawback: it can only learn <em>one kind</em> of relationship at a time. Real language has many kinds of relationships happening simultaneously.</p>

<div class="analogy">
  <span class="analogy-label">Reading a sentence with one eye vs. four eyes</span>
  <p>Imagine you have to understand a complex paragraph with only <em>one</em> kind of focus — say, only grammar. You'd miss the meaning, the tone, the references. But if you could look at it from 4 angles simultaneously — grammar, meaning, style, references — you'd understand it much better.</p>
  <p>That's multi-head attention: instead of running attention once, run it 8 or 16 times in parallel, each time with different learned "perspectives". Then combine the results.</p>
</div>

<h3>What each head might learn</h3>

<p>Researchers have found that different heads in trained Transformers tend to specialize:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">📐</span>
      <strong>Grammar head</strong>
      <p>Connects subjects to verbs, modifiers to the words they modify.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🔗</span>
      <strong>Coreference head</strong>
      <p>Links pronouns ("it", "they") back to the nouns they refer to.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📍</span>
      <strong>Position head</strong>
      <p>Pays attention to the previous word, or the word two spots before.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">💡</span>
      <strong>Topic head</strong>
      <p>Connects words about the same theme — even far apart.</p>
    </div>
  </div>
</div>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">No one tells the heads what to specialize in</div>
    <p>The model figures it out on its own during training. Researchers later <em>discovered</em> these specializations by inspecting the attention patterns. This is part of what makes Transformers feel a bit magical: useful structure emerges from learning, not from hand-coded rules.</p>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "OK, now the math (with a friendly translation)",
        body: `
<p>Here's the famous attention equation. Don't panic — we'll translate every symbol:</p>

<p>$$\\text{Attention}(Q, K, V) = \\text{softmax}\\!\\left( \\frac{QK^\\top}{\\sqrt{d_k}} \\right) V$$</p>

<h3>Reading it left to right</h3>

<ul>
  <li><strong>$QK^\\top$</strong>: How well does each query match each key? (a similarity score for every Q-K pair)</li>
  <li><strong>÷ $\\sqrt{d_k}$</strong>: A small scaling adjustment to prevent the numbers from getting too extreme.</li>
  <li><strong>softmax(...)</strong>: Convert raw scores into clean probabilities that sum to 1 (so they're easy to interpret as "weights").</li>
  <li><strong>... × V</strong>: Use those probabilities to take a weighted average of the values. This is the final output.</li>
</ul>

<div class="analogy">
  <span class="analogy-label">In one sentence</span>
  <p>"For each query, score how well it matches each key, turn scores into percentages, then take a percentage-weighted mix of the values."</p>
</div>

<h3>And in code</h3>

<pre><code class="language-python">import torch
import torch.nn.functional as F

def attention(Q, K, V, mask=None):
    # Q, K, V have shape (batch, seq_len, dim)
    d_k = Q.size(-1)

    # Step 1: similarity scores
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)

    # Optional masking (for masked attention)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Step 2: convert to weights via softmax
    weights = F.softmax(scores, dim=-1)

    # Step 3: weighted sum of values
    output = torch.matmul(weights, V)

    return output, weights
</code></pre>

<p>That's the entire attention mechanism in 8 lines. The thing that changed AI forever is, mathematically, surprisingly compact.</p>

<div class="checkpoint">
  <span class="checkpoint-label">Check your understanding</span>
  <p>If a sentence has 10 words and we're computing attention, how many Q-K similarity scores do we compute in total?</p>
  <details>
    <summary>Show answer</summary>
    <p><strong>100 scores</strong> (10 × 10). Each of the 10 queries is compared with each of the 10 keys. This is why standard attention is "$O(n^2)$" — quadratic in the sequence length. For very long sequences, this becomes the dominant cost.</p>
  </details>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "🚀 Why attention was a big deal",
        body: `
<p>Attention wasn't just an incremental improvement — it changed what was possible in AI. Here's why:</p>

<div class="before-after">
  <div class="ba-col before">
    <span class="ba-label">Before attention (RNN era)</span>
    <h4>Limitations</h4>
    <ul>
      <li>🐌 Slow — sequential processing, GPU-unfriendly</li>
      <li>🤯 Forgetful — long-range dependencies lost</li>
      <li>📉 Hard to scale to very large models</li>
      <li>🔧 Each task needed custom architecture</li>
    </ul>
  </div>
  <div class="ba-col after">
    <span class="ba-label">After attention (Transformer era)</span>
    <h4>Capabilities</h4>
    <ul>
      <li>⚡ Fast — fully parallel, GPU-loving</li>
      <li>🧠 Long memory — every token sees every token</li>
      <li>📈 Scales to trillions of parameters smoothly</li>
      <li>🎯 One architecture for everything (text, vision, audio)</li>
    </ul>
  </div>
</div>

<h3>What attention unlocked</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">💬</span>
      <strong>Modern chatbots</strong>
      <p>ChatGPT, Claude, Gemini — all built on attention.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌐</span>
      <strong>Better translation</strong>
      <p>Google Translate's quality leap came from attention-based models.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📚</span>
      <strong>Long-context understanding</strong>
      <p>Models that can read entire books and answer questions about them.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎨</span>
      <strong>Cross-modal AI</strong>
      <p>Models like CLIP that connect text and images use attention to bridge modalities.</p>
    </div>
  </div>
</div>

<div class="aha">
  <div class="aha-label">The big takeaway</div>
  <h4>Attention is the heart of modern AI.</h4>
  <p>Once researchers had attention, they had a single, scalable, parallel-friendly mechanism that could handle <em>any</em> kind of sequence. The Transformer (Unit 3) is essentially "attention, packaged up nicely with some helper components". Everything afterwards — BERT, GPT, ViT, Whisper — is variations on this theme.</p>
  <p>You're now ready for Unit 3, where we'll see how attention is wrapped into the full Transformer architecture. ☕</p>
</div>

<p class="reading-time">4 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Attention Is All You Need (the original paper)", author: "Vaswani et al., 2017 — arXiv:1706.03762", url: "https://arxiv.org/abs/1706.03762" },
      { type: "video", title: "Attention in transformers, visually explained (highly recommended)", author: "3Blue1Brown", url: "https://www.youtube.com/watch?v=eMlx5fFNoYc" },
      { type: "blog", title: "The Illustrated Transformer", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-transformer/" },
      { type: "video", title: "Stanford CS25: Transformers United (free lecture series)", author: "Stanford University", url: "https://web.stanford.edu/class/cs25/" },
      { type: "blog", title: "The Annotated Transformer", author: "Harvard NLP Group", url: "https://nlp.seas.harvard.edu/annotated-transformer/" }
    ]
  },

  // ==================== UNIT 3 ====================
  {
    id: 3,
    title: "Transformer Architecture",
    shortDesc: "The architecture behind ChatGPT, Google Translate, and most modern AI. Don't worry — we'll start from zero.",
    hours: 6,
    story: "Picture this: it's 2017. AI can translate sentences, but badly. It can recognize images, but slowly. Then eight researchers at Google publish a 15-page paper. Within five years, that paper will power ChatGPT, change Google Search, win Nobel-adjacent prizes for protein folding, and turn AI into a household word. The paper introduced the Transformer. This is its story — and yours, if you stick around.",
    objectives: [
      "Explain a Transformer to your non-technical friend in two sentences.",
      "Recognize the six 'Lego pieces' that make up a Transformer.",
      "Trace what happens when you type a sentence into ChatGPT.",
      "Tell the difference between BERT-style and GPT-style Transformers.",
      "Spot Transformers everywhere in the apps you use daily."
    ],
    sections: [
      {
        title: "Wait, what's a Transformer?",
        body: `
<p>Let's start with the simplest possible answer.</p>

<div class="definition">
  <p>A <strong>Transformer</strong> is a kind of AI model that's really, really good at understanding sequences — like sentences, conversations, even code. It's the engine inside ChatGPT, Claude, Google Translate, and basically every AI you've heard of recently.</p>
</div>

<p>That's it. That's the definition. The rest of this unit just unpacks it.</p>

<h3>Three ways to think about what a Transformer does</h3>

<div class="analogy">
  <span class="analogy-label">Analogy 1 — A reader with super-attention</span>
  <p>Imagine someone reading a long book. As they read each word, they instantly remember <em>every other word</em> they've seen, and figure out which ones matter for understanding the current word. That's a Transformer. It reads, but it never forgets, and it's always making connections.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Analogy 2 — A roomful of people</span>
  <p>Imagine 10 people in a room. Each one has something to say. Instead of taking turns one by one, they all turn to each other simultaneously and figure out: "who should I listen to most carefully?" Some pay attention to person #2, some to person #7. Everyone listens, weighs, and updates their understanding — all at once. That's how a Transformer processes words.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Analogy 3 — Group chat with smart highlighting</span>
  <p>Open WhatsApp. You're in a group of 50 people. Someone replies "yeah, that one" — and you instantly need to know <em>which message</em> they're replying to. Your brain scrolls back, finds the right message, and connects them. A Transformer does this for every word in a sentence, instantly, in parallel.</p>
</div>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">The one-sentence summary</div>
    <p>A Transformer is a neural network that figures out which parts of an input matter to which other parts — and uses that to understand or generate text, images, or code.</p>
  </div>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "Why did anyone need a new architecture?",
        body: `
<p>Quick story time.</p>

<p>Before 2017, when AI tried to understand a sentence like <em>"The cat that the dog chased ran away"</em>, it read the words one at a time, left to right, and tried to remember everything as it went.</p>

<div class="diagram">
  <svg viewBox="0 0 700 220" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <defs>
      <marker id="arrow1" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#75706a"/>
      </marker>
    </defs>
    <text x="350" y="25" text-anchor="middle" font-size="14" fill="#75706a" font-weight="600" letter-spacing="0.05em">RNN: ONE WORD AT A TIME (slow, forgets)</text>

    <!-- Brain icon and words flowing -->
    <g>
      <rect x="40" y="60" width="80" height="50" rx="6" fill="#fff" stroke="#75706a"/>
      <text x="80" y="92" text-anchor="middle" font-size="14" fill="#1a1814">"The"</text>

      <rect x="140" y="60" width="80" height="50" rx="6" fill="#fff" stroke="#75706a"/>
      <text x="180" y="92" text-anchor="middle" font-size="14" fill="#1a1814">"cat"</text>

      <rect x="240" y="60" width="80" height="50" rx="6" fill="#fff" stroke="#75706a"/>
      <text x="280" y="92" text-anchor="middle" font-size="14" fill="#1a1814">"that"</text>

      <rect x="340" y="60" width="80" height="50" rx="6" fill="#fff" stroke="#75706a"/>
      <text x="380" y="92" text-anchor="middle" font-size="14" fill="#1a1814">"the"</text>

      <rect x="440" y="60" width="80" height="50" rx="6" fill="#fff" stroke="#75706a"/>
      <text x="480" y="92" text-anchor="middle" font-size="14" fill="#1a1814">"dog"</text>

      <rect x="540" y="60" width="80" height="50" rx="6" fill="#f1ede4" stroke="#75706a" stroke-dasharray="4,3"/>
      <text x="580" y="92" text-anchor="middle" font-size="14" fill="#75706a">"..."</text>

      <line x1="120" y1="85" x2="138" y2="85" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow1)"/>
      <line x1="220" y1="85" x2="238" y2="85" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow1)"/>
      <line x1="320" y1="85" x2="338" y2="85" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow1)"/>
      <line x1="420" y1="85" x2="438" y2="85" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow1)"/>
      <line x1="520" y1="85" x2="538" y2="85" stroke="#75706a" stroke-width="1.5" marker-end="url(#arrow1)"/>
    </g>

    <!-- Memory bar -->
    <rect x="40" y="140" width="580" height="30" rx="4" fill="#f1ede4" stroke="#d9d3c4"/>
    <text x="50" y="160" font-size="12" fill="#75706a">Memory:</text>
    <text x="105" y="160" font-size="12" fill="#1a1814">"The"</text>
    <text x="155" y="160" font-size="12" fill="#1a1814">"...cat"</text>
    <text x="220" y="160" font-size="12" fill="#1a1814">"...that"</text>
    <text x="295" y="160" font-size="12" fill="#75706a">(getting fuzzy)</text>
    <text x="430" y="160" font-size="12" fill="#bd5147" font-style="italic">(forgot "The")</text>

    <text x="350" y="200" text-anchor="middle" font-size="13" fill="#75706a" font-style="italic">By word #20, the model has forgotten the start of the sentence</text>
  </svg>
  <div class="diagram-caption">How RNNs (the old way) read sequences — one word at a time, with a single memory that fades.</div>
</div>

<p>This was a problem for two big reasons:</p>

<div class="before-after">
  <div class="ba-col before">
    <span class="ba-label">😩 Problem 1: Too slow</span>
    <h4>Can't use modern hardware</h4>
    <p>GPUs are amazing at doing many things in parallel. But if you have to wait for word #1 to finish before starting word #2, the GPU sits idle most of the time. Like having a Ferrari but only driving in first gear.</p>
  </div>
  <div class="ba-col before">
    <span class="ba-label">🤯 Problem 2: Forgetful</span>
    <h4>Long sentences = lost context</h4>
    <p>By the time the model reaches word #50, it has mostly forgotten word #1. So in <em>"The cat... ran away"</em>, the model can't link "ran away" back to "the cat" anymore.</p>
  </div>
</div>

<div class="aha">
  <div class="aha-label">The aha moment</div>
  <h4>What if we don't read in order at all?</h4>
  <p>The Transformer asked a strange question: <strong>what if every word could see every other word, all at the same time?</strong></p>
  <p>No more reading left-to-right. No more single memory bar that gets fuzzy. Every word looks at every word, in parallel. The GPU loves this. And nothing gets forgotten.</p>
</div>

<div class="diagram">
  <svg viewBox="0 0 700 280" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <text x="350" y="25" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="600" letter-spacing="0.05em">TRANSFORMER: ALL WORDS LOOK AT ALL WORDS, AT ONCE</text>

    <!-- Words at top -->
    <g>
      <rect x="80" y="60" width="70" height="40" rx="6" fill="#fff" stroke="#b8362c"/>
      <text x="115" y="85" text-anchor="middle" font-size="13" fill="#1a1814">"The"</text>

      <rect x="180" y="60" width="70" height="40" rx="6" fill="#fff" stroke="#b8362c"/>
      <text x="215" y="85" text-anchor="middle" font-size="13" fill="#1a1814">"cat"</text>

      <rect x="280" y="60" width="70" height="40" rx="6" fill="#fff" stroke="#b8362c"/>
      <text x="315" y="85" text-anchor="middle" font-size="13" fill="#1a1814">"sat"</text>

      <rect x="380" y="60" width="70" height="40" rx="6" fill="#fff" stroke="#b8362c"/>
      <text x="415" y="85" text-anchor="middle" font-size="13" fill="#1a1814">"on"</text>

      <rect x="480" y="60" width="70" height="40" rx="6" fill="#fff" stroke="#b8362c"/>
      <text x="515" y="85" text-anchor="middle" font-size="13" fill="#1a1814">"the"</text>

      <rect x="580" y="60" width="70" height="40" rx="6" fill="#fff" stroke="#b8362c"/>
      <text x="615" y="85" text-anchor="middle" font-size="13" fill="#1a1814">"mat"</text>
    </g>

    <!-- Connection lines (lots of them, suggesting "every-to-every") -->
    <g stroke="#b8362c" stroke-opacity="0.25" stroke-width="1" fill="none">
      <line x1="115" y1="100" x2="215" y2="200"/>
      <line x1="115" y1="100" x2="315" y2="200"/>
      <line x1="115" y1="100" x2="415" y2="200"/>
      <line x1="115" y1="100" x2="515" y2="200"/>
      <line x1="115" y1="100" x2="615" y2="200"/>
      <line x1="215" y1="100" x2="115" y2="200"/>
      <line x1="215" y1="100" x2="315" y2="200"/>
      <line x1="215" y1="100" x2="415" y2="200"/>
      <line x1="215" y1="100" x2="515" y2="200"/>
      <line x1="215" y1="100" x2="615" y2="200"/>
      <line x1="315" y1="100" x2="115" y2="200"/>
      <line x1="315" y1="100" x2="215" y2="200"/>
      <line x1="315" y1="100" x2="415" y2="200"/>
      <line x1="315" y1="100" x2="515" y2="200"/>
      <line x1="315" y1="100" x2="615" y2="200"/>
      <line x1="415" y1="100" x2="115" y2="200"/>
      <line x1="415" y1="100" x2="215" y2="200"/>
      <line x1="415" y1="100" x2="315" y2="200"/>
      <line x1="415" y1="100" x2="515" y2="200"/>
      <line x1="415" y1="100" x2="615" y2="200"/>
      <line x1="515" y1="100" x2="115" y2="200"/>
      <line x1="515" y1="100" x2="215" y2="200"/>
      <line x1="515" y1="100" x2="315" y2="200"/>
      <line x1="515" y1="100" x2="415" y2="200"/>
      <line x1="515" y1="100" x2="615" y2="200"/>
      <line x1="615" y1="100" x2="115" y2="200"/>
      <line x1="615" y1="100" x2="215" y2="200"/>
      <line x1="615" y1="100" x2="315" y2="200"/>
      <line x1="615" y1="100" x2="415" y2="200"/>
      <line x1="615" y1="100" x2="515" y2="200"/>
    </g>

    <!-- Words at bottom (output) -->
    <g>
      <rect x="80" y="200" width="70" height="40" rx="6" fill="#f0d6d3" stroke="#b8362c"/>
      <text x="115" y="225" text-anchor="middle" font-size="13" fill="#1a1814">"The"</text>

      <rect x="180" y="200" width="70" height="40" rx="6" fill="#f0d6d3" stroke="#b8362c"/>
      <text x="215" y="225" text-anchor="middle" font-size="13" fill="#1a1814">"cat"</text>

      <rect x="280" y="200" width="70" height="40" rx="6" fill="#f0d6d3" stroke="#b8362c"/>
      <text x="315" y="225" text-anchor="middle" font-size="13" fill="#1a1814">"sat"</text>

      <rect x="380" y="200" width="70" height="40" rx="6" fill="#f0d6d3" stroke="#b8362c"/>
      <text x="415" y="225" text-anchor="middle" font-size="13" fill="#1a1814">"on"</text>

      <rect x="480" y="200" width="70" height="40" rx="6" fill="#f0d6d3" stroke="#b8362c"/>
      <text x="515" y="225" text-anchor="middle" font-size="13" fill="#1a1814">"the"</text>

      <rect x="580" y="200" width="70" height="40" rx="6" fill="#f0d6d3" stroke="#b8362c"/>
      <text x="615" y="225" text-anchor="middle" font-size="13" fill="#1a1814">"mat"</text>
    </g>

    <text x="350" y="270" text-anchor="middle" font-size="13" fill="#75706a" font-style="italic">Every word looks at every word. Nothing is forgotten. All in parallel.</text>
  </svg>
  <div class="diagram-caption">How Transformers process sequences — every word "sees" every other word, simultaneously.</div>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "The 6 Lego pieces of a Transformer",
        body: `
<p>A Transformer is built from 6 simple "Lego pieces". Once you know what each one does, you've basically understood the architecture. Let's meet them.</p>

<div class="diagram">
  <svg viewBox="0 0 700 540" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <defs>
      <marker id="arr2" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#75706a"/>
      </marker>
    </defs>

    <!-- Title -->
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" letter-spacing="0.05em">DATA FLOWS UPWARDS ↑</text>

    <!-- Step 1: Input words -->
    <rect x="200" y="490" width="300" height="40" rx="6" fill="#f1ede4" stroke="#75706a"/>
    <text x="350" y="515" text-anchor="middle" font-size="14" fill="#1a1814">Your sentence: "The cat sat..."</text>
    <line x1="350" y1="490" x2="350" y2="468" stroke="#75706a" stroke-width="2" marker-end="url(#arr2)"/>

    <!-- Step 2: Token Embeddings -->
    <rect x="160" y="420" width="380" height="45" rx="6" fill="#fff" stroke="#b8362c" stroke-width="2"/>
    <text x="350" y="440" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="600">1️⃣ Token Embeddings</text>
    <text x="350" y="458" text-anchor="middle" font-size="11" fill="#75706a">Convert words into number vectors</text>
    <line x1="350" y1="420" x2="350" y2="402" stroke="#75706a" stroke-width="2" marker-end="url(#arr2)"/>

    <!-- Step 3: Positional Encoding -->
    <rect x="160" y="354" width="380" height="45" rx="6" fill="#fff" stroke="#b8362c" stroke-width="2"/>
    <text x="350" y="374" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="600">2️⃣ Positional Encoding</text>
    <text x="350" y="392" text-anchor="middle" font-size="11" fill="#75706a">Tell the model the order of words</text>
    <line x1="350" y1="354" x2="350" y2="336" stroke="#75706a" stroke-width="2" marker-end="url(#arr2)"/>

    <!-- The Transformer Block (dashed box around 3,4,5,6) -->
    <rect x="80" y="100" width="540" height="232" rx="10" fill="none" stroke="#b8362c" stroke-width="2" stroke-dasharray="6,4"/>
    <text x="100" y="92" font-size="12" fill="#b8362c" font-weight="600" letter-spacing="0.05em">↻ ONE TRANSFORMER BLOCK (repeat this 12-96 times)</text>

    <!-- Step 4: Multi-Head Attention -->
    <rect x="160" y="265" width="380" height="60" rx="6" fill="#fff" stroke="#b8362c" stroke-width="2"/>
    <text x="350" y="288" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="600">3️⃣ Multi-Head Attention</text>
    <text x="350" y="306" text-anchor="middle" font-size="11" fill="#75706a">Every word looks at every other word</text>
    <text x="350" y="320" text-anchor="middle" font-size="11" fill="#75706a">("the group meeting")</text>
    <line x1="350" y1="265" x2="350" y2="248" stroke="#75706a" stroke-width="2" marker-end="url(#arr2)"/>

    <!-- Step 5: Add + Norm 1 -->
    <rect x="200" y="210" width="300" height="35" rx="4" fill="#f1ede4" stroke="#a07f30"/>
    <text x="350" y="232" text-anchor="middle" font-size="12" fill="#1a1814">5️⃣ Add (residual) + 6️⃣ Layer Norm</text>
    <line x1="350" y1="210" x2="350" y2="192" stroke="#75706a" stroke-width="2" marker-end="url(#arr2)"/>

    <!-- Step 6: FFN -->
    <rect x="160" y="125" width="380" height="60" rx="6" fill="#fff" stroke="#a07f30" stroke-width="2"/>
    <text x="350" y="148" text-anchor="middle" font-size="14" fill="#a07f30" font-weight="600">4️⃣ Feed-Forward Network</text>
    <text x="350" y="166" text-anchor="middle" font-size="11" fill="#75706a">Each word "thinks alone" and refines itself</text>
    <text x="350" y="180" text-anchor="middle" font-size="11" fill="#75706a">("quiet reflection")</text>

    <!-- Output arrow -->
    <line x1="350" y1="100" x2="350" y2="80" stroke="#75706a" stroke-width="2" marker-end="url(#arr2)"/>
    <text x="350" y="65" text-anchor="middle" font-size="13" fill="#1a1814" font-weight="600">→ Output: ChatGPT's reply, BERT's classification, etc.</text>

    <!-- Side label for residual -->
    <line x1="80" y1="295" x2="50" y2="295" stroke="#2d6b6b" stroke-width="1.5" stroke-dasharray="3,3"/>
    <line x1="50" y1="295" x2="50" y2="227" stroke="#2d6b6b" stroke-width="1.5" stroke-dasharray="3,3"/>
    <line x1="50" y1="227" x2="80" y2="227" stroke="#2d6b6b" stroke-width="1.5" stroke-dasharray="3,3" marker-end="url(#arr2)"/>
    <text x="20" y="265" font-size="10" fill="#2d6b6b" font-style="italic" transform="rotate(-90 20 265)">skip connection</text>
  </svg>
  <div class="diagram-caption">The full picture: 6 Lego pieces, plus a "repeat this block many times" loop.</div>
</div>

<h3>1️⃣ Token Embeddings — turning words into numbers</h3>

<p>Computers don't understand "cat" or "dog" — they understand numbers. So the first step is converting each word into a list of numbers (called a <strong>vector</strong>).</p>

<div class="analogy">
  <span class="analogy-label">It's like a giant dictionary</span>
  <p>Imagine a dictionary with 50,000 words. Next to each word, instead of a definition, there's a list of 512 numbers. <em>"cat"</em> → <code>[0.2, -0.5, 0.8, ..., 0.1]</code>. <em>"dog"</em> → <code>[0.3, -0.4, 0.7, ..., 0.2]</code>. Notice "cat" and "dog" have similar numbers — that's because they have similar meanings. The model learns these numbers by training.</p>
</div>

<h3>2️⃣ Positional Encoding — telling the model the order</h3>

<p>Here's a weird thing about Transformers: by default, they don't know which word came first.</p>

<div class="analogy">
  <span class="analogy-label">Like getting a sentence with shuffled words</span>
  <p>Imagine someone hands you a bag with the words "cat", "the", "mat", "on", "sat", "the". Without knowing the order, you can't tell if it's "the cat sat on the mat" or "the mat sat on the cat". Big difference!</p>
</div>

<p>So we add a tiny number to each word that says "I'm word #1", "I'm word #2", etc. That's positional encoding. Simple as that.</p>

<h3>3️⃣ Multi-Head Attention — the magic ingredient</h3>

<p>This is the most important piece. We covered it in detail in Unit 2, but here's the short version:</p>

<div class="analogy">
  <span class="analogy-label">Imagine the words are people in a room</span>
  <p>Each word raises its hand and asks: <em>"who here is most relevant to me?"</em> The other words answer with how relevant they are. Then each word builds a new version of itself based on a weighted mix of the most relevant words.</p>
  <p>The word "it" might find that "cat" raises its hand highest — so "it" understands itself partly as "cat".</p>
</div>

<div class="analogy">
  <span class="analogy-label">"Multi-head" means doing this several times in parallel</span>
  <p>Why? Because there are different kinds of relationships. One "head" might focus on grammar (which word is the subject?). Another on meaning (which words are about the same thing?). Another on long-distance links. By having 8 or 16 different heads, the model captures many kinds of relationships at once.</p>
</div>

<h3>4️⃣ Feed-Forward Network — quiet reflection</h3>

<p>After attention has done its work (everyone talking to everyone), each word goes off to "think alone" for a moment. The Feed-Forward Network is just a small, plain neural network that processes each word's vector independently.</p>

<div class="analogy">
  <span class="analogy-label">Group meeting vs. solo work</span>
  <p>Attention is like a brainstorming meeting where everyone shares ideas. Feed-Forward is like going back to your desk to digest what you heard, write it up, and refine your thoughts. You need both: the meeting brings new info; the solo time turns it into something useful.</p>
</div>

<h3>5️⃣ Residual Connections — the "shortcut"</h3>

<p>Here's a clever trick: instead of just outputting <code>Attention(input)</code>, we output <code>input + Attention(input)</code>. We <em>add the original back in</em>.</p>

<div class="analogy">
  <span class="analogy-label">Like editing an essay vs. rewriting it</span>
  <p>If a friend reviews your essay, would you rather they:</p>
  <p>(a) Hand you a brand-new essay, throwing away yours, OR<br>(b) Hand you your essay back with their suggestions added on top?</p>
  <p>Option (b) is way better — you keep what was good and just adjust. Residual connections let each block <em>refine</em> the input rather than <em>replace</em> it. It also makes training waaay easier (gradients can flow nicely through the network).</p>
</div>

<h3>6️⃣ Layer Normalization — the thermostat</h3>

<p>The numbers flowing through a deep neural network can get crazy — sometimes huge, sometimes tiny. This makes training unstable, like trying to drive a car where the gas pedal randomly behaves differently every minute.</p>

<div class="analogy">
  <span class="analogy-label">Like a thermostat in a room</span>
  <p>Layer Normalization keeps the numbers in a healthy range, no matter what. If they drift too high, it scales them down. Too low, it scales them up. The result: training stays smooth.</p>
</div>

<div class="aha">
  <div class="aha-label">That's the whole architecture</div>
  <h4>Six Lego pieces, stacked many times.</h4>
  <p>Embedding → positional encoding → (attention + FFN + residuals + norm) × N times → output.</p>
  <p>That's it. That's ChatGPT. That's BERT. That's Llama. The differences between them are mostly: <strong>how big</strong> they are (more layers, more numbers per word), <strong>what data</strong> they were trained on, and <strong>which kind of attention</strong> (we'll see the variants in a moment).</p>
</div>

<p class="reading-time">10 min read</p>
        `
      },

      {
        title: "What happens when you type a sentence into ChatGPT?",
        body: `
<p>Let's trace it. You type:</p>

<p style="text-align:center; font-family:'JetBrains Mono', monospace; font-size:1.1rem; background:var(--bg-soft); padding:1rem; border-radius:6px; margin: 1.5rem 0; color:var(--ink);">
"What is the capital of Japan?"
</p>

<p>Here's what happens, step by step:</p>

<ol class="steps">
  <li>
    <strong>The sentence is split into tokens</strong>
    <p>ChatGPT breaks it into pieces: <code>["What", " is", " the", " capital", " of", " Japan", "?"]</code>. These are "tokens" — sometimes whole words, sometimes word parts. The exact split depends on the tokenizer.</p>
  </li>
  <li>
    <strong>Each token becomes a vector of numbers</strong>
    <p>Using the embedding lookup table. Now we have 7 vectors, each with thousands of numbers.</p>
  </li>
  <li>
    <strong>Position info is added</strong>
    <p>Token #1 ("What") gets a "position 1" stamp. Token #2 (" is") gets a "position 2" stamp. And so on.</p>
  </li>
  <li>
    <strong>Block 1: Multi-head attention</strong>
    <p>Every token looks at every other token. " Japan" might attend strongly to " capital" — they're related. "?" might attend to "What" — they together form the question structure.</p>
  </li>
  <li>
    <strong>Block 1: FFN + residuals + layer norm</strong>
    <p>Each token's vector gets refined.</p>
  </li>
  <li>
    <strong>Repeat for blocks 2 through 96</strong>
    <p>(GPT-4 has roughly 96 layers.) Lower blocks figure out grammar. Middle blocks figure out meaning. Upper blocks figure out things like "this is a question about a country's capital".</p>
  </li>
  <li>
    <strong>The model predicts the next token</strong>
    <p>After all those blocks, the model takes the final vector and uses it to predict the most likely next token. The answer? Probably " Tokyo".</p>
  </li>
  <li>
    <strong>It generates one token at a time</strong>
    <p>" Tokyo" gets added to the sentence. Then the whole thing runs again to predict the <em>next</em> token. " is". Then " the". Then " capital". And so on, until the model says "I'm done".</p>
  </li>
</ol>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">Wait, ChatGPT generates one word at a time?</div>
    <p>Yep! It's not writing the whole answer at once. It's predicting word #1, then re-running the whole thing to predict word #2, then word #3, etc. It feels fast because GPUs are <em>really</em> fast, but it's still sequential at the output. (Modern tricks like KV-caching speed this up dramatically.)</p>
  </div>
</div>

<div class="checkpoint">
  <span class="checkpoint-label">Check your understanding</span>
  <p>If GPT-4 has 96 Transformer blocks, how many layers of attention does each token pass through?</p>
  <details>
    <summary>Show answer</summary>
    <p><strong>96 layers of attention.</strong> Each block has one attention layer (and one FFN). So a token passes through 96 attention operations and 96 FFN operations. That's a lot of refinement!</p>
  </details>
</div>

<p class="reading-time">7 min read</p>
        `
      },

      {
        title: "Three flavors: BERT, GPT, and the original",
        body: `
<p>The original 2017 Transformer was actually <em>two</em> Transformers stacked side by side: one to read the source language, one to write the target language. But people quickly realized you can use just one half — and you get different super-powers depending on which half:</p>

<div class="diagram">
  <svg viewBox="0 0 760 280" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <text x="380" y="25" text-anchor="middle" font-size="14" fill="#75706a" font-weight="600" letter-spacing="0.05em">3 FLAVORS OF TRANSFORMERS</text>

    <!-- BERT -->
    <g>
      <rect x="40" y="60" width="220" height="180" rx="8" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
      <text x="150" y="88" text-anchor="middle" font-size="32">📖</text>
      <text x="150" y="115" text-anchor="middle" font-size="16" fill="#2d6b6b" font-weight="700">Encoder-only</text>
      <text x="150" y="135" text-anchor="middle" font-size="13" fill="#1a1814">"The Reader"</text>

      <line x1="60" y1="148" x2="240" y2="148" stroke="#d9d3c4"/>

      <text x="150" y="170" text-anchor="middle" font-size="12" fill="#75706a">Reads &amp; understands</text>
      <text x="150" y="190" text-anchor="middle" font-size="12" fill="#75706a">Sees both directions</text>
      <text x="150" y="215" text-anchor="middle" font-size="13" fill="#2d6b6b" font-weight="600">Example: BERT</text>
      <text x="150" y="232" text-anchor="middle" font-size="11" fill="#75706a">(behind Google Search)</text>
    </g>

    <!-- GPT -->
    <g>
      <rect x="280" y="60" width="220" height="180" rx="8" fill="#fff" stroke="#b8362c" stroke-width="2"/>
      <text x="390" y="88" text-anchor="middle" font-size="32">✍️</text>
      <text x="390" y="115" text-anchor="middle" font-size="16" fill="#b8362c" font-weight="700">Decoder-only</text>
      <text x="390" y="135" text-anchor="middle" font-size="13" fill="#1a1814">"The Writer"</text>

      <line x1="300" y1="148" x2="480" y2="148" stroke="#d9d3c4"/>

      <text x="390" y="170" text-anchor="middle" font-size="12" fill="#75706a">Writes one word at a time</text>
      <text x="390" y="190" text-anchor="middle" font-size="12" fill="#75706a">Only sees what came before</text>
      <text x="390" y="215" text-anchor="middle" font-size="13" fill="#b8362c" font-weight="600">Examples: GPT, Claude</text>
      <text x="390" y="232" text-anchor="middle" font-size="11" fill="#75706a">(ChatGPT, Llama, etc.)</text>
    </g>

    <!-- Encoder-Decoder -->
    <g>
      <rect x="520" y="60" width="220" height="180" rx="8" fill="#fff" stroke="#a07f30" stroke-width="2"/>
      <text x="630" y="88" text-anchor="middle" font-size="32">🔄</text>
      <text x="630" y="115" text-anchor="middle" font-size="16" fill="#a07f30" font-weight="700">Encoder + Decoder</text>
      <text x="630" y="135" text-anchor="middle" font-size="13" fill="#1a1814">"Read then write"</text>

      <line x1="540" y1="148" x2="720" y2="148" stroke="#d9d3c4"/>

      <text x="630" y="170" text-anchor="middle" font-size="12" fill="#75706a">Translates, summarizes</text>
      <text x="630" y="190" text-anchor="middle" font-size="12" fill="#75706a">Best of both halves</text>
      <text x="630" y="215" text-anchor="middle" font-size="13" fill="#a07f30" font-weight="600">Examples: T5, original</text>
      <text x="630" y="232" text-anchor="middle" font-size="11" fill="#75706a">(Google Translate)</text>
    </g>
  </svg>
  <div class="diagram-caption">The three families of Transformers, each with a different super-power.</div>
</div>

<h3>📖 BERT (Encoder-only) — "The Reader"</h3>

<div class="analogy">
  <span class="analogy-label">Like a really attentive student</span>
  <p>BERT reads the entire sentence at once, looking at every word from both sides. It can answer "what's the sentiment of this review?" or "is this email spam?" — but it can't <em>write</em> a new email. It's a reader, not a writer.</p>
</div>

<p>Google Search uses BERT (since 2019) to better understand what your search query <em>means</em> — not just match keywords.</p>

<h3>✍️ GPT (Decoder-only) — "The Writer"</h3>

<div class="analogy">
  <span class="analogy-label">Like an autocomplete that doesn't stop</span>
  <p>GPT learns one job: <strong>given some text, predict the next word</strong>. That's it. But when you scale this up to billions of parameters and train it on the whole internet, it turns into something magical — it can write essays, code, jokes, code reviews, and even pretend to be a pirate.</p>
</div>

<p>The trick: GPT only looks at words <em>before</em> the current position (this is called "causal" or "masked" attention). It can't peek at the future. That's exactly what you want when you're <em>generating</em> text — because in real generation, the future doesn't exist yet.</p>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">Fun fact about ChatGPT</div>
    <p>Despite all its abilities, ChatGPT was trained on essentially one task: <em>predict the next word</em>. Everything else — answering questions, writing code, being polite — comes from training it on enormous amounts of human text and then fine-tuning it with human feedback.</p>
  </div>
</div>

<h3>🔄 Encoder-Decoder — "Read then write"</h3>

<p>This is the original 2017 design. The encoder reads (e.g., a sentence in English). The decoder writes (e.g., the same sentence in Arabic). They communicate through a special "cross-attention" layer that lets the writer look at the reader's output.</p>

<p>It's still the best choice for tasks where you read one thing and produce a related but different thing — like translation or summarization.</p>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "OK, now the math (you've earned it)",
        body: `
<p>Now that you understand the picture, the equations should feel like shorthand notation, not scary symbols.</p>

<h3>Attention in one line</h3>
<p>$$\\text{Attention}(Q, K, V) = \\text{softmax}\\!\\left( \\frac{QK^\\top}{\\sqrt{d_k}} \\right) V$$</p>

<p>Translation:</p>
<ul>
  <li><strong>$Q K^\\top$</strong>: how well does each query match each key? (a similarity score)</li>
  <li><strong>÷ $\\sqrt{d_k}$</strong>: keep the numbers from blowing up</li>
  <li><strong>softmax(...)</strong>: turn scores into probabilities (summing to 1)</li>
  <li><strong>... × V</strong>: weighted average of values, using those probabilities</li>
</ul>

<h3>Feed-Forward Network</h3>
<p>$$\\text{FFN}(\\mathbf{x}) = W_2 \\, \\text{GELU}(W_1 \\mathbf{x} + \\mathbf{b}_1) + \\mathbf{b}_2$$</p>

<p>That's literally just a 2-layer neural network. Layer 1 expands the dimension (e.g., 512 → 2048). GELU is the non-linear activation. Layer 2 shrinks back (2048 → 512).</p>

<h3>The block update with residuals</h3>
<p>$$\\mathbf{x} \\leftarrow \\mathbf{x} + \\text{Attention}(\\text{LayerNorm}(\\mathbf{x}))$$</p>
<p>$$\\mathbf{x} \\leftarrow \\mathbf{x} + \\text{FFN}(\\text{LayerNorm}(\\mathbf{x}))$$</p>

<p>Read this as: "Take x, normalize it, run attention, add the result back to the original x." Then do the same with FFN.</p>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">If you remember just one equation</div>
    <p>It's the attention formula. Everything else is plumbing. The attention formula is the heart that makes Transformers work.</p>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "Building one in 25 lines of PyTorch",
        body: `
<p>Here's an entire Transformer block in code. Read the comments line by line — every comment maps to something we discussed:</p>

<pre><code class="language-python">import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    """One Transformer block: attention + FFN + residuals + layer norm."""

    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        # Piece 3: Multi-head attention (8 heads = 8 perspectives)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        # Piece 4: Feed-Forward Network (expand → activate → shrink)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),     # 512 → 2048
            nn.GELU(),                    # non-linear activation
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),     # 2048 → 512
        )

        # Piece 6: Layer Normalization (× 2 — one for each sub-layer)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        # Sub-layer 1: Attention with residual
        h = self.ln1(x)                                # normalize
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.dropout(attn_out)                 # Piece 5: ADD residual

        # Sub-layer 2: FFN with residual
        h = self.ln2(x)                                # normalize
        x = x + self.dropout(self.ffn(h))              # Piece 5: ADD residual

        return x


# Stack 6 blocks to make a small Transformer
model = nn.Sequential(*[TransformerBlock() for _ in range(6)])

# Pretend input: 2 sentences, 10 tokens each, 512 numbers per token
x = torch.randn(2, 10, 512)
output = model(x)         # same shape: (2, 10, 512)
print(output.shape)        # torch.Size([2, 10, 512])
</code></pre>

<p>Add Pieces 1 (embeddings) and 2 (positional encoding) at the start, plus a task-specific head at the end, and you've got the skeleton of a real LLM.</p>

<div class="checkpoint">
  <span class="checkpoint-label">Check your understanding</span>
  <p>Why does <code>self.attn(h, h, h, ...)</code> pass <code>h</code> three times?</p>
  <details>
    <summary>Show answer</summary>
    <p>The three arguments are <strong>queries, keys, and values</strong>. In <em>self</em>-attention, all three come from the same input. So we pass the same tensor three times.</p>
    <p>(In <em>cross</em>-attention — used in encoder-decoder Transformers — we'd pass different tensors: queries from the decoder, keys and values from the encoder.)</p>
  </details>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "🚀 So what? The Transformer revolution",
        body: `
<p>Why does any of this matter? Because the Transformer didn't just improve some benchmarks — it triggered the biggest wave of AI progress since deep learning itself.</p>

<h3>Apps you've used today, all powered by Transformers:</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">💬</span>
      <strong>ChatGPT, Claude, Gemini</strong>
      <p>The chatbots everyone's talking about. Decoder-only Transformers, scaled up massively.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌍</span>
      <strong>Google Translate</strong>
      <p>Switched to Transformer-based models around 2018, giving a huge quality jump.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🔍</span>
      <strong>Google Search</strong>
      <p>BERT (an encoder Transformer) helps Google understand what your queries actually <em>mean</em>.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">👨‍💻</span>
      <strong>GitHub Copilot, Cursor</strong>
      <p>AI pair programmers. Transformers fine-tuned on code that complete your code in real time.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎨</span>
      <strong>DALL·E, Midjourney</strong>
      <p>Text-to-image generators. The text understanding is a Transformer; some also use Transformers for the image part.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎤</span>
      <strong>Voice assistants &amp; Whisper</strong>
      <p>Modern speech recognition is built on Transformers. Whisper handles 99 languages, including Arabic.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🧬</span>
      <strong>AlphaFold</strong>
      <p>DeepMind's revolutionary protein structure predictor. Solved a 50-year-old biology problem. Yes — also a Transformer.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📚</span>
      <strong>Grammarly, DeepL, smart email</strong>
      <p>Writing assistants, translation, smart-reply features — all running Transformers under the hood.</p>
    </div>
  </div>
</div>

<h3>Why did Transformers win so completely?</h3>

<p>Three reasons:</p>

<ol class="steps">
  <li>
    <strong>They scale beautifully</strong>
    <p>Make the Transformer 10× bigger and train it on 10× more data → it gets predictably better. This isn't true for most architectures. With Transformers, "more = better" actually works. This was the secret sauce that led from GPT-1 (2018, 117M parameters) to GPT-4 (2023, 1+ trillion parameters). Same architecture. Just bigger.</p>
  </li>
  <li>
    <strong>They love parallel hardware</strong>
    <p>The whole architecture is just matrix multiplications. Modern GPUs and TPUs are built for nothing else. Transformers literally run 10-100× faster than RNNs on the same hardware.</p>
  </li>
  <li>
    <strong>They work on anything</strong>
    <p>Text? Sure. Images? Yes (just chop them into patches and treat them like words — Vision Transformers). Audio? Yep (chop into time slices). Code? Of course. Proteins? Even that. The Transformer doesn't care about the data type — as long as you can turn it into a sequence of vectors, it'll work.</p>
  </li>
</ol>

<div class="aha">
  <div class="aha-label">The big picture</div>
  <h4>One architecture is quietly eating the world.</h4>
  <p>Before 2017, every AI problem had its own custom architecture. Image classification used CNNs. Speech used HMMs and LSTMs. Translation used encoder-decoder RNNs. Each had its own quirks, its own community, its own techniques.</p>
  <p>After 2017, the Transformer slowly absorbed them all. Today, if you're starting a new AI project — text, vision, audio, anything — your default starting point is some flavor of Transformer.</p>
  <p><strong>You now understand the architectural backbone of modern AI.</strong> Everything else in this course builds on what's in this unit. Take a moment. You earned it. ☕</p>
</div>

<p class="reading-time">6 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Attention Is All You Need (the original paper that started it all)", author: "Vaswani et al., 2017 — arXiv:1706.03762", url: "https://arxiv.org/abs/1706.03762" },
      { type: "blog", title: "The Illustrated Transformer (must-read! Beautiful visuals)", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-transformer/" },
      { type: "video", title: "But what is a GPT? Visual intro to Transformers", author: "3Blue1Brown (the best visual explanation, period)", url: "https://www.youtube.com/watch?v=wjZofJX0v4M" },
      { type: "video", title: "Let's build GPT: from scratch, in code, spelled out", author: "Andrej Karpathy (build a Transformer line-by-line)", url: "https://www.youtube.com/watch?v=kCc8FmEb1nY" },
      { type: "blog", title: "The Annotated Transformer (paper with PyTorch code, line-by-line)", author: "Harvard NLP Group", url: "https://nlp.seas.harvard.edu/annotated-transformer/" },
      { type: "video", title: "Attention in transformers, visually explained", author: "3Blue1Brown", url: "https://www.youtube.com/watch?v=eMlx5fFNoYc" }
    ]
  },
  // ==================== UNIT 4 ====================
  {
    id: 4,
    title: "Transformers in NLP: BERT, GPT, T5",
    shortDesc: "How three Transformer variants reshaped language AI — from Google Search to ChatGPT.",
    hours: 6,
    story: "After 2017, the Transformer architecture was sitting there like a gold mine waiting to be exploited. Within two years, three major companies released three breakthrough models — BERT (Google, 2018), GPT (OpenAI, 2018), and T5 (Google, 2019) — and the world of NLP was never the same. This unit tells you how each one works, and why each one matters.",
    objectives: [
      "Tell the difference between BERT-style and GPT-style models without confusion.",
      "Understand 'pre-training' and 'fine-tuning' — and why they changed AI economics.",
      "Explain in-context learning and why GPT-3 surprised everyone.",
      "Use a pre-trained model to solve a real task in 10 lines of Python."
    ],
    sections: [
      {
        title: "The pre-train / fine-tune trick",
        body: `
<p>Before 2018, building an AI model for a task (say, sentiment analysis) meant: collect labeled data, train a model from scratch, hope it works. This was expensive and required tons of data per task.</p>

<p>Then someone had a better idea.</p>

<div class="definition">
  <p><strong>Pre-train + fine-tune</strong>: Train one giant model on huge unlabeled data (the internet) using a self-supervised task. Then, for each new task, just add a small head on top and fine-tune with a tiny labeled dataset.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Like teaching a generalist before a specialist</span>
  <p>Imagine training a doctor. You don't go straight to "cardiology in 2 weeks". First, the student spends 6 years learning general medicine — anatomy, biology, pharmacology. Then they specialize in 1-2 more years.</p>
  <p>Pre-training is the 6 years of general education (on the entire internet). Fine-tuning is the brief specialization for a specific task. The result: way better, way cheaper than training from scratch every time.</p>
</div>

<div class="diagram">
  <svg viewBox="0 0 700 320" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <defs>
      <marker id="ptArr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#75706a"/>
      </marker>
    </defs>
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">THE PRE-TRAIN + FINE-TUNE WORKFLOW</text>

    <!-- Stage 1: Pre-training -->
    <rect x="40" y="60" width="280" height="220" rx="10" fill="#fff" stroke="#b8362c" stroke-width="2"/>
    <text x="180" y="90" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="700">1️⃣ PRE-TRAIN</text>
    <text x="180" y="108" text-anchor="middle" font-size="11" fill="#75706a">(once, expensive)</text>

    <text x="180" y="140" text-anchor="middle" font-size="32">🌍</text>
    <text x="180" y="170" text-anchor="middle" font-size="12" fill="#1a1814">Train on ALL the internet</text>
    <text x="180" y="190" text-anchor="middle" font-size="12" fill="#1a1814">(~trillions of words)</text>

    <line x1="60" y1="210" x2="300" y2="210" stroke="#d9d3c4"/>

    <text x="180" y="232" text-anchor="middle" font-size="12" fill="#75706a">Costs millions of $</text>
    <text x="180" y="248" text-anchor="middle" font-size="12" fill="#75706a">Takes weeks on big clusters</text>
    <text x="180" y="264" text-anchor="middle" font-size="11" fill="#bd5147" font-style="italic">Done by Google, OpenAI, Meta...</text>

    <!-- Arrow -->
    <line x1="320" y1="170" x2="380" y2="170" stroke="#75706a" stroke-width="2" marker-end="url(#ptArr)"/>

    <!-- Stage 2: Fine-tuning -->
    <rect x="380" y="60" width="280" height="220" rx="10" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
    <text x="520" y="90" text-anchor="middle" font-size="14" fill="#2d6b6b" font-weight="700">2️⃣ FINE-TUNE</text>
    <text x="520" y="108" text-anchor="middle" font-size="11" fill="#75706a">(many times, cheap)</text>

    <text x="520" y="140" text-anchor="middle" font-size="32">🎯</text>
    <text x="520" y="170" text-anchor="middle" font-size="12" fill="#1a1814">Adapt to your specific task</text>
    <text x="520" y="190" text-anchor="middle" font-size="12" fill="#1a1814">(~thousands of examples)</text>

    <line x1="400" y1="210" x2="640" y2="210" stroke="#d9d3c4"/>

    <text x="520" y="232" text-anchor="middle" font-size="12" fill="#75706a">Costs ~$10-100</text>
    <text x="520" y="248" text-anchor="middle" font-size="12" fill="#75706a">Takes minutes-hours</text>
    <text x="520" y="264" text-anchor="middle" font-size="11" fill="#2d8659" font-style="italic">Done by anyone (you!)</text>

    <text x="350" y="305" text-anchor="middle" font-size="12" fill="#1a1814" font-style="italic">A 6-year medical degree → A 2-week specialization</text>
  </svg>
  <div class="diagram-caption">Pre-train once, fine-tune many times. The economic revolution behind modern NLP.</div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "BERT — the encoder that reads everything",
        body: `
<p><strong>BERT</strong> stands for <em>Bidirectional Encoder Representations from Transformers</em>. Released by Google in October 2018, it instantly broke records on 11 different NLP benchmarks.</p>

<div class="definition">
  <p>BERT is an <strong>encoder-only Transformer</strong> trained to fill in the blanks. You give it a sentence with some words masked out, and it tries to predict what those words were.</p>
</div>

<div class="analogy">
  <span class="analogy-label">It's a giant fill-in-the-blank exam</span>
  <p>"The cat sat on the [MASK]" → BERT predicts "mat", "couch", "floor".</p>
  <p>"I [MASK] coffee in the morning" → BERT predicts "drink", "love", "make".</p>
  <p>By doing this on the entire internet, BERT learns a deep understanding of how words relate to context — without any labeled data.</p>
</div>

<h3>The clever training trick</h3>

<p>BERT's training task is called <strong>Masked Language Modeling (MLM)</strong>:</p>

<ol class="steps">
  <li><strong>Take a sentence from the internet</strong><p>e.g., "I went to the bakery to buy some fresh bread."</p></li>
  <li><strong>Randomly mask ~15% of the words</strong><p>e.g., "I went to the [MASK] to buy some fresh [MASK]."</p></li>
  <li><strong>Train BERT to predict the originals</strong><p>It must use both left context ("I went to the") and right context ("to buy some fresh") to figure out the masked words.</p></li>
</ol>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">Why "bidirectional" is a big deal</div>
    <p>Before BERT, models read text left-to-right (or right-to-left). BERT looks <em>both ways at once</em>, which gives it richer context. That's why it's amazing at understanding tasks — but it can't generate text the way GPT can.</p>
  </div>
</div>

<h3>What's BERT good for?</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">🔍</span>
      <strong>Search engines</strong>
      <p>Google Search uses BERT (since 2019) to better understand what your queries mean.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📊</span>
      <strong>Sentiment analysis</strong>
      <p>Is this review positive or negative? Is this tweet angry?</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🏷️</span>
      <strong>Named entity recognition</strong>
      <p>Find names, dates, places, organizations in text.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">❓</span>
      <strong>Question answering</strong>
      <p>Given a passage and a question, find the answer span in the passage.</p>
    </div>
  </div>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "GPT — the decoder that writes",
        body: `
<p>While Google was building BERT, a smaller startup called <strong>OpenAI</strong> took a different bet: train a model just to predict the next word. Over and over and over.</p>

<div class="definition">
  <p>GPT is a <strong>decoder-only Transformer</strong> trained on one simple task: <em>given some text, predict the next word</em>. That's it. The trick: scale this up massively.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Imagine the world's most thorough autocomplete</span>
  <p>You know how your phone suggests the next word as you type? That's basically what GPT does — but trained on the entire internet, with billions of parameters. At a small scale, this gives you autocomplete. At a huge scale, you get something that can write essays, code, jokes, and have conversations.</p>
</div>

<h3>The training is shockingly simple</h3>

<p>GPT's objective is just:</p>

<p style="text-align:center; padding: 1rem; background: var(--bg-soft); border-radius: 6px; font-style: italic; color: var(--ink); margin: 1.5rem 0;">
"Given the text so far, predict what comes next."
</p>

<p>Train this on billions of pages of text. Use masked attention so the model can only see what came before (no peeking). Let it run for weeks on thousands of GPUs.</p>

<h3>The GPT timeline — and the surprises</h3>

<ol class="steps">
  <li>
    <strong>GPT-1 (2018) — 117 million parameters</strong>
    <p>Decent at fine-tuned tasks. Not particularly impressive on its own.</p>
  </li>
  <li>
    <strong>GPT-2 (2019) — 1.5 billion parameters</strong>
    <p>Could write coherent essays. OpenAI initially refused to release the full model, fearing misuse.</p>
  </li>
  <li>
    <strong>GPT-3 (2020) — 175 billion parameters</strong>
    <p>The shocker. It could solve tasks <em>without fine-tuning</em>. Just describe the task in the prompt and give a few examples — it'd do it. This is called <strong>in-context learning</strong>.</p>
  </li>
  <li>
    <strong>ChatGPT (2022) — based on GPT-3.5</strong>
    <p>Wrapped GPT in a chat interface, fine-tuned with human feedback. Became the fastest-growing consumer app in history.</p>
  </li>
  <li>
    <strong>GPT-4, GPT-4o, GPT-5... (2023+) </strong>
    <p>Multimodal (text + image + audio), reasoning capabilities, agent behaviors. The arc continues.</p>
  </li>
</ol>

<div class="aha">
  <div class="aha-label">The most surprising discovery</div>
  <h4>Big enough = surprisingly capable.</h4>
  <p>No one expected that just predicting the next word, at huge scale, would lead to a model that can do math, code, translate, write poetry, and reason about hypothetical scenarios. These abilities <em>emerged</em> from scale alone.</p>
  <p>This is the surprising lesson of GPT: simple training objective + massive data + massive scale = something that feels intelligent.</p>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "T5 — text-in, text-out, for everything",
        body: `
<p>Google released <strong>T5</strong> ("Text-to-Text Transfer Transformer") in 2019 with a beautifully simple idea.</p>

<div class="definition">
  <p>T5 reframes <em>every</em> NLP task as: input is a string, output is a string. One architecture, one loss function, every task.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Like a Swiss army knife with one blade</span>
  <p>Instead of having different tools for translation, summarization, classification, and Q&A, T5 says: just put a "task prefix" in the input, and let one model handle everything.</p>
  <ul>
    <li><code>"translate English to Arabic: Hello"</code> → <code>"مرحبا"</code></li>
    <li><code>"summarize: [long article...]"</code> → <code>"[summary]"</code></li>
    <li><code>"classify sentiment: I love this!"</code> → <code>"positive"</code></li>
    <li><code>"answer: What's the capital of Egypt? Context: ..."</code> → <code>"Cairo"</code></li>
  </ul>
</div>

<p>T5 is an <strong>encoder-decoder</strong> model: encoder reads the input, decoder generates the output. It's particularly strong at tasks that involve transforming one piece of text into another (translation, summarization, paraphrasing).</p>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "Three families, three super-powers",
        body: `
<p>Let's lock in the differences between the three families:</p>

<div class="diagram">
  <svg viewBox="0 0 760 280" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <text x="380" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">THE 3 FAMILIES OF NLP TRANSFORMERS</text>

    <!-- BERT -->
    <g>
      <rect x="40" y="55" width="220" height="200" rx="8" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
      <text x="150" y="85" text-anchor="middle" font-size="32">🔍</text>
      <text x="150" y="115" text-anchor="middle" font-size="16" fill="#2d6b6b" font-weight="700">BERT</text>
      <text x="150" y="133" text-anchor="middle" font-size="12" fill="#75706a">Encoder-only · Bidirectional</text>
      <line x1="60" y1="148" x2="240" y2="148" stroke="#d9d3c4"/>
      <text x="150" y="168" text-anchor="middle" font-size="12" fill="#1a1814" font-weight="600">"The Reader"</text>
      <text x="150" y="190" text-anchor="middle" font-size="11" fill="#75706a">Reads &amp; understands</text>
      <text x="150" y="206" text-anchor="middle" font-size="11" fill="#75706a">Cannot generate text</text>
      <text x="150" y="232" text-anchor="middle" font-size="11" fill="#2d6b6b" font-style="italic">→ Search, classification</text>
    </g>

    <!-- GPT -->
    <g>
      <rect x="280" y="55" width="220" height="200" rx="8" fill="#fff" stroke="#b8362c" stroke-width="2"/>
      <text x="390" y="85" text-anchor="middle" font-size="32">✍️</text>
      <text x="390" y="115" text-anchor="middle" font-size="16" fill="#b8362c" font-weight="700">GPT</text>
      <text x="390" y="133" text-anchor="middle" font-size="12" fill="#75706a">Decoder-only · Autoregressive</text>
      <line x1="300" y1="148" x2="480" y2="148" stroke="#d9d3c4"/>
      <text x="390" y="168" text-anchor="middle" font-size="12" fill="#1a1814" font-weight="600">"The Writer"</text>
      <text x="390" y="190" text-anchor="middle" font-size="11" fill="#75706a">Generates text fluently</text>
      <text x="390" y="206" text-anchor="middle" font-size="11" fill="#75706a">In-context learning</text>
      <text x="390" y="232" text-anchor="middle" font-size="11" fill="#b8362c" font-style="italic">→ ChatGPT, Claude, Llama</text>
    </g>

    <!-- T5 -->
    <g>
      <rect x="520" y="55" width="220" height="200" rx="8" fill="#fff" stroke="#a07f30" stroke-width="2"/>
      <text x="630" y="85" text-anchor="middle" font-size="32">🔄</text>
      <text x="630" y="115" text-anchor="middle" font-size="16" fill="#a07f30" font-weight="700">T5</text>
      <text x="630" y="133" text-anchor="middle" font-size="12" fill="#75706a">Encoder + Decoder</text>
      <line x1="540" y1="148" x2="720" y2="148" stroke="#d9d3c4"/>
      <text x="630" y="168" text-anchor="middle" font-size="12" fill="#1a1814" font-weight="600">"Read then write"</text>
      <text x="630" y="190" text-anchor="middle" font-size="11" fill="#75706a">Text in, text out</text>
      <text x="630" y="206" text-anchor="middle" font-size="11" fill="#75706a">Unified format</text>
      <text x="630" y="232" text-anchor="middle" font-size="11" fill="#a07f30" font-style="italic">→ Translation, summary</text>
    </g>
  </svg>
  <div class="diagram-caption">Three flavors, three strengths. Pick the right one for your task.</div>
</div>

<div class="checkpoint">
  <span class="checkpoint-label">Check your understanding</span>
  <p>You want to build an app that detects whether tweets are about happy or sad events. Which family fits best — BERT, GPT, or T5?</p>
  <details>
    <summary>Show answer</summary>
    <p><strong>BERT</strong> is the natural choice. The task is <em>classification</em> (understanding, not generation). BERT's bidirectional encoder is built for this. You'd fine-tune BERT with a classification head on top of the [CLS] token.</p>
    <p>(GPT could also work via in-context learning if it's big enough, and T5 could handle it via the "classify: ..." prefix. But BERT is the most efficient choice.)</p>
  </details>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "Use a real model in 10 lines of Python",
        body: `
<p>Here's how easy it is to use a pre-trained Transformer today, thanks to the <strong>Hugging Face Transformers</strong> library:</p>

<pre><code class="language-python">from transformers import pipeline

# Sentiment analysis with BERT (downloads model on first run)
sentiment = pipeline("sentiment-analysis")
print(sentiment("This deep learning course is amazing!"))
# [{'label': 'POSITIVE', 'score': 0.9998}]

# Text generation with GPT
generator = pipeline("text-generation", model="gpt2")
print(generator("In the year 2050,", max_length=30)[0]['generated_text'])

# Translation with a multilingual model
translator = pipeline("translation_en_to_fr")
print(translator("Deep learning is fun")[0]['translation_text'])
# "L'apprentissage profond est amusant"

# Question answering
qa = pipeline("question-answering")
print(qa(question="Who created the Transformer?",
         context="The Transformer was introduced by Vaswani et al. in 2017."))
# {'answer': 'Vaswani et al.', 'score': 0.94, ...}
</code></pre>

<p>That's it. Each of these calls downloads a state-of-the-art pre-trained model and uses it. No training required. This is the magic of pre-train + fine-tune at scale.</p>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">Try it yourself</div>
    <p>Open Google Colab (free), install transformers (<code>pip install transformers</code>), and paste the code above. Within 30 seconds you're using BERT and GPT in your own notebook.</p>
  </div>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "🚀 The big picture: what NLP looks like today",
        body: `
<p>Thanks to BERT, GPT, T5, and their descendants, NLP went from "very hard" to "anyone with internet can do it" in about 5 years.</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">💬</span>
      <strong>Conversational AI</strong>
      <p>ChatGPT, Claude, Gemini, Copilot — all built on decoder-only Transformers, scaled up massively.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌐</span>
      <strong>Translation</strong>
      <p>Google Translate, DeepL, Microsoft Translator — encoder-decoder Transformers handle 100+ languages.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📝</span>
      <strong>Writing tools</strong>
      <p>Grammarly, Notion AI, Jasper — fine-tuned Transformers for grammar, style, summarization.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🔎</span>
      <strong>Search</strong>
      <p>Google Search uses BERT; Bing uses Transformers too; semantic search powered by embeddings.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🤖</span>
      <strong>Agents</strong>
      <p>Models that plan, use tools, browse the web, write and run code. Built on top of LLMs.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🧑‍💻</span>
      <strong>Coding assistants</strong>
      <p>GitHub Copilot, Cursor, Cody — Transformers fine-tuned on code repositories.</p>
    </div>
  </div>
</div>

<div class="aha">
  <div class="aha-label">The shift you should appreciate</div>
  <h4>Pre-trained models are the new default starting point.</h4>
  <p>In the old days, every NLP project started with: collect data, design architecture, train from scratch, hope for the best. Today, every NLP project starts with: pick a pre-trained model from Hugging Face, fine-tune (or just prompt!) for your task.</p>
  <p>This shift democratized AI. A solo developer with a laptop can now do things that required a team of PhDs in 2015.</p>
</div>

<p class="reading-time">3 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "BERT: Pre-training of Deep Bidirectional Transformers", author: "Devlin et al., 2018 — arXiv:1810.04805", url: "https://arxiv.org/abs/1810.04805" },
      { type: "paper", title: "Language Models are Few-Shot Learners (GPT-3)", author: "Brown et al., 2020 — arXiv:2005.14165", url: "https://arxiv.org/abs/2005.14165" },
      { type: "paper", title: "Exploring the Limits of Transfer Learning with T5", author: "Raffel et al., 2019 — arXiv:1910.10683", url: "https://arxiv.org/abs/1910.10683" },
      { type: "blog", title: "The Illustrated BERT, ELMo, and co.", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-bert/" },
      { type: "blog", title: "The Illustrated GPT-2", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-gpt2/" },
      { type: "docs", title: "Hugging Face — Transformers Course (free)", author: "Hugging Face", url: "https://huggingface.co/learn/nlp-course" }
    ]
  },

  // ==================== UNIT 5 ====================
  {
    id: 5,
    title: "Transformers in Vision and Speech",
    shortDesc: "Transformers don't just work on text — they conquered images and audio too. Here's how.",
    hours: 6,
    story: "For decades, vision was CNN territory and speech was RNN/LSTM territory. Then a Google team in 2020 asked: what if we just chop images into patches and feed them to a Transformer like words in a sentence? It worked. Stunningly. The same trick was repeated for audio. This is the unit where you see why the Transformer is called a 'general-purpose' architecture.",
    objectives: [
      "Understand how Vision Transformers (ViT) treat images as sequences.",
      "Compare ViTs to CNNs — when each one wins.",
      "Learn how Whisper does multilingual speech recognition.",
      "See how CLIP connects vision and language with one shared embedding space."
    ],
    sections: [
      {
        title: "Wait, can a Transformer really see?",
        body: `
<p>The Transformer was designed for text. So how do you give it an image?</p>

<div class="definition">
  <p>A <strong>Vision Transformer (ViT)</strong> chops an image into small square patches, treats each patch like a word, and feeds the sequence into a regular Transformer. That's the whole trick.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Like reading a comic book panel by panel</span>
  <p>A comic book is a story made of panels. You don't read the whole page at once — you go panel by panel, and each panel makes sense in the context of the others. ViT does the same thing: turn a 224×224 image into 196 small panels (16×16 each), and let attention figure out which panels relate to which.</p>
</div>

<div class="diagram">
  <svg viewBox="0 0 700 320" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <defs>
      <marker id="vitArr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#75706a"/>
      </marker>
    </defs>
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">VISION TRANSFORMER (ViT) — IMAGE AS A SEQUENCE</text>

    <!-- Original image -->
    <g>
      <text x="80" y="60" text-anchor="middle" font-size="11" fill="#75706a" font-weight="600">1. Image</text>
      <rect x="35" y="70" width="90" height="90" rx="4" fill="#f1ede4" stroke="#75706a"/>
      <text x="80" y="125" text-anchor="middle" font-size="40">🐱</text>
    </g>

    <line x1="130" y1="115" x2="160" y2="115" stroke="#75706a" stroke-width="2" marker-end="url(#vitArr)"/>

    <!-- Split into patches -->
    <g>
      <text x="240" y="60" text-anchor="middle" font-size="11" fill="#75706a" font-weight="600">2. Split into patches</text>
      <g transform="translate(170, 70)">
        <rect x="0" y="0" width="30" height="30" fill="#f0d6d3" stroke="#b8362c" stroke-width="1"/>
        <rect x="30" y="0" width="30" height="30" fill="#f1ede4" stroke="#b8362c" stroke-width="1"/>
        <rect x="60" y="0" width="30" height="30" fill="#f0d6d3" stroke="#b8362c" stroke-width="1"/>
        <rect x="90" y="0" width="30" height="30" fill="#f1ede4" stroke="#b8362c" stroke-width="1"/>

        <rect x="0" y="30" width="30" height="30" fill="#f1ede4" stroke="#b8362c" stroke-width="1"/>
        <rect x="30" y="30" width="30" height="30" fill="#f0d6d3" stroke="#b8362c" stroke-width="1"/>
        <rect x="60" y="30" width="30" height="30" fill="#f0d6d3" stroke="#b8362c" stroke-width="1"/>
        <rect x="90" y="30" width="30" height="30" fill="#f1ede4" stroke="#b8362c" stroke-width="1"/>

        <rect x="0" y="60" width="30" height="30" fill="#f0d6d3" stroke="#b8362c" stroke-width="1"/>
        <rect x="30" y="60" width="30" height="30" fill="#f0d6d3" stroke="#b8362c" stroke-width="1"/>
        <rect x="60" y="60" width="30" height="30" fill="#f1ede4" stroke="#b8362c" stroke-width="1"/>
        <rect x="90" y="60" width="30" height="30" fill="#f0d6d3" stroke="#b8362c" stroke-width="1"/>
      </g>
    </g>

    <line x1="305" y1="115" x2="335" y2="115" stroke="#75706a" stroke-width="2" marker-end="url(#vitArr)"/>

    <!-- Flatten + embed -->
    <g>
      <text x="430" y="60" text-anchor="middle" font-size="11" fill="#75706a" font-weight="600">3. Flatten → embeddings</text>
      <rect x="345" y="80" width="170" height="20" rx="3" fill="#fff" stroke="#b8362c" stroke-width="1"/>
      <text x="430" y="95" text-anchor="middle" font-size="10" fill="#1a1814">[0.2, -0.5, ..., 0.8]</text>

      <rect x="345" y="105" width="170" height="20" rx="3" fill="#fff" stroke="#b8362c" stroke-width="1"/>
      <text x="430" y="120" text-anchor="middle" font-size="10" fill="#1a1814">[0.1, 0.3, ..., -0.4]</text>

      <rect x="345" y="130" width="170" height="20" rx="3" fill="#fff" stroke="#b8362c" stroke-width="1"/>
      <text x="430" y="145" text-anchor="middle" font-size="10" fill="#1a1814">[-0.3, 0.6, ..., 0.2]</text>

      <text x="430" y="170" text-anchor="middle" font-size="10" fill="#75706a" font-style="italic">(196 vectors total)</text>
    </g>

    <line x1="525" y1="115" x2="555" y2="115" stroke="#75706a" stroke-width="2" marker-end="url(#vitArr)"/>

    <!-- Transformer -->
    <g>
      <text x="625" y="60" text-anchor="middle" font-size="11" fill="#75706a" font-weight="600">4. Transformer</text>
      <rect x="565" y="75" width="120" height="80" rx="6" fill="#fff" stroke="#b8362c" stroke-width="2"/>
      <text x="625" y="100" text-anchor="middle" font-size="11" fill="#b8362c" font-weight="700">Standard</text>
      <text x="625" y="115" text-anchor="middle" font-size="11" fill="#b8362c" font-weight="700">Transformer</text>
      <text x="625" y="135" text-anchor="middle" font-size="10" fill="#75706a">(same as for text!)</text>
    </g>

    <line x1="625" y1="160" x2="625" y2="200" stroke="#75706a" stroke-width="2" marker-end="url(#vitArr)"/>

    <!-- Output -->
    <rect x="555" y="205" width="140" height="40" rx="6" fill="#f0d6d3" stroke="#b8362c" stroke-width="2"/>
    <text x="625" y="230" text-anchor="middle" font-size="13" fill="#b8362c" font-weight="700">"cat" 🎯</text>

    <!-- Bottom note -->
    <text x="350" y="295" text-anchor="middle" font-size="13" fill="#1a1814" font-style="italic">Treat each patch like a word. Same architecture. New domain.</text>
  </svg>
  <div class="diagram-caption">ViT in 4 steps: chop image → flatten patches → embed → run through Transformer.</div>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "ViT vs CNN — when does each one win?",
        body: `
<p>Adding ViTs to the toolkit didn't kill CNNs — they each have their place.</p>

<div class="before-after">
  <div class="ba-col before">
    <span class="ba-label">CNNs</span>
    <h4>Strengths</h4>
    <ul>
      <li>✅ Strong on small datasets (built-in priors help)</li>
      <li>✅ Naturally good at locality and translation invariance</li>
      <li>✅ Mature, fast, well-tooled</li>
      <li>✅ Good for edge devices</li>
    </ul>
    <p style="margin-top:0.8rem; font-size:0.85rem;"><strong>Use when:</strong> limited data, small device, simple image task</p>
  </div>
  <div class="ba-col after">
    <span class="ba-label">ViTs</span>
    <h4>Strengths</h4>
    <ul>
      <li>✅ Scales beautifully with more data and compute</li>
      <li>✅ Captures global relationships easily</li>
      <li>✅ Same architecture as text → easy multimodal</li>
      <li>✅ State-of-the-art at large scale</li>
    </ul>
    <p style="margin-top:0.8rem; font-size:0.85rem;"><strong>Use when:</strong> lots of data, big infrastructure, top performance required</p>
  </div>
</div>

<div class="analogy">
  <span class="analogy-label">CNN vs ViT — like a student vs a professor</span>
  <p>A CNN is like a fast learner with good study habits — they pick things up quickly with limited material, because they have strong base assumptions about how images work (edges, textures, locality).</p>
  <p>A ViT is like a brilliant generalist who needs more time and material — give them enough data, and they'll outperform the specialist. With less data, they struggle.</p>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "Whisper — Transformers that hear",
        body: `
<p>Speech recognition was an entirely different field with its own techniques (HMMs, then RNNs, then specialized neural nets) — until OpenAI released <strong>Whisper</strong> in 2022.</p>

<div class="definition">
  <p><strong>Whisper</strong> is an encoder-decoder Transformer trained on 680,000 hours of audio in 99 languages. It can transcribe speech, translate it, and even detect the language being spoken — all with one model.</p>
</div>

<div class="analogy">
  <span class="analogy-label">It's like a polyglot transcriber</span>
  <p>Imagine a person who has heard 78 years of audio in 99 languages and can transcribe anything you play them — Arabic news, Japanese podcasts, scientific lectures, songs, conference talks. Whisper is essentially that person, in a 1.5 GB file.</p>
</div>

<h3>How does it process audio?</h3>

<ol class="steps">
  <li>
    <strong>Convert audio to a spectrogram</strong>
    <p>The raw audio waveform is converted to a "log-mel spectrogram" — a 2D image showing how loud each frequency is at each moment in time.</p>
  </li>
  <li>
    <strong>Treat the spectrogram like a sequence</strong>
    <p>Slice the spectrogram along the time axis. Each slice becomes a "token" — just like words for a text Transformer.</p>
  </li>
  <li>
    <strong>The encoder reads the audio</strong>
    <p>Standard Transformer encoder, processing the spectrogram tokens.</p>
  </li>
  <li>
    <strong>The decoder writes the text</strong>
    <p>Generates the transcript one word at a time, conditioned on the encoder's representation. Special tokens at the start tell it: "transcribe in Arabic" or "translate to English".</p>
  </li>
</ol>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">Try Whisper yourself</div>
    <p>Whisper is open-source. You can run it on your laptop in 3 lines of Python:</p>
  </div>
</div>

<pre><code class="language-python">import whisper

model = whisper.load_model("base")
result = model.transcribe("audio.mp3")
print(result["text"])
</code></pre>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "CLIP — when vision meets language",
        body: `
<p>OpenAI's <strong>CLIP</strong> (2021) is one of the most influential models you've probably never heard of by name. But you've used its descendants: it's the foundation of DALL·E, Stable Diffusion, and almost every text-to-image model.</p>

<div class="definition">
  <p><strong>CLIP</strong> trains an image encoder and a text encoder side-by-side. They're trained so that matching image-caption pairs end up in similar spots in a shared "embedding space".</p>
</div>

<div class="analogy">
  <span class="analogy-label">Like teaching two friends a shared map of the world</span>
  <p>Imagine you're teaching two interpreters — one for images, one for text. You show them millions of examples: this picture of a beach matches this caption "sunny beach"; this picture matches "a cat napping". After training, both interpreters point to the same coordinates on a shared map when they see related concepts.</p>
  <p>The result: a unified "meaning space" where pictures and words live together.</p>
</div>

<h3>The cool thing: zero-shot classification</h3>

<p>Once trained, CLIP can classify images into <em>any</em> categories — without retraining! Just describe what you're looking for in text:</p>

<pre><code class="language-python">import clip
import torch

model, preprocess = clip.load("ViT-B/32")

# Try ANY categories — no fine-tuning needed!
labels = ["a cat", "a dog", "a sailboat", "a chocolate cake"]
text_features = model.encode_text(clip.tokenize(labels))

image = preprocess(my_image).unsqueeze(0)
image_features = model.encode_image(image)

# Find which label is closest in CLIP's shared space
similarities = (image_features @ text_features.T).softmax(dim=-1)
print(labels[similarities.argmax()])
</code></pre>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "🚀 The big picture: one architecture, all modalities",
        body: `
<p>Step back and look at what we've covered:</p>

<div class="applications">
  <h4>The same Transformer architecture, applied everywhere</h4>
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">📝</span>
      <strong>Text</strong>
      <p>BERT, GPT, T5 — the original domain.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🖼️</span>
      <strong>Images</strong>
      <p>ViT, Swin Transformer, DINO — chop into patches and apply attention.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎤</span>
      <strong>Audio / speech</strong>
      <p>Whisper, Wav2Vec 2.0 — convert to spectrograms, treat as sequences.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎬</span>
      <strong>Video</strong>
      <p>Video Transformers, like image patches but with a time dimension.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🧬</span>
      <strong>Biology</strong>
      <p>AlphaFold (protein structures), ESM (protein sequences) — all Transformers.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎮</span>
      <strong>Reinforcement learning</strong>
      <p>Decision Transformer reframes RL as sequence modeling.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🤝</span>
      <strong>Multimodal</strong>
      <p>CLIP, GPT-4V, Gemini — combine text + images + audio in one model.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📊</span>
      <strong>Time series</strong>
      <p>Forecasting weather, stocks, sensor data — Transformers work here too.</p>
    </div>
  </div>
</div>

<div class="aha">
  <div class="aha-label">The pattern is unmistakable</div>
  <h4>If you can turn it into a sequence of vectors, a Transformer can learn it.</h4>
  <p>This is why the field is increasingly converging on Transformers as a "universal architecture". It's not that Transformers are perfect — they have weaknesses (quadratic attention cost, data hunger). It's that they're <em>good enough at almost everything</em>, with one consistent toolkit.</p>
  <p>That convergence is changing how AI research is done: ideas now transfer easily between domains. A trick discovered for text can often be applied to vision, and vice versa.</p>
</div>

<p class="reading-time">3 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "An Image is Worth 16x16 Words (ViT)", author: "Dosovitskiy et al., 2020 — arXiv:2010.11929", url: "https://arxiv.org/abs/2010.11929" },
      { type: "paper", title: "Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)", author: "Radford et al., 2022 — arXiv:2212.04356", url: "https://arxiv.org/abs/2212.04356" },
      { type: "paper", title: "Learning Transferable Visual Models From Language Supervision (CLIP)", author: "Radford et al., 2021 — arXiv:2103.00020", url: "https://arxiv.org/abs/2103.00020" },
      { type: "paper", title: "Wav2Vec 2.0: Self-Supervised Speech Representations", author: "Baevski et al., 2020 — arXiv:2006.11477", url: "https://arxiv.org/abs/2006.11477" },
      { type: "video", title: "Vision Transformer (ViT) explained", author: "Yannic Kilcher", url: "https://www.youtube.com/watch?v=TrdevFK_am4" },
      { type: "blog", title: "The Illustrated Stable Diffusion", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-stable-diffusion/" }
    ]
  },

  // ==================== UNIT 6 ====================
  {
    id: 6,
    title: "Advanced Generative Models",
    shortDesc: "How AI learns to create — images, music, text, even proteins. VAEs, GANs, autoregressive models, and the diffusion revolution.",
    hours: 9,
    story: "Up until now, we've focused on AI that classifies, translates, or understands. But what about AI that creates? Generative models are the family that powers DALL·E, Midjourney, Stable Diffusion, AI music, and most things that make headlines. This unit is your tour of the main techniques — and why diffusion models suddenly took over in 2022.",
    objectives: [
      "Understand what 'generative' means and why it's different from classification.",
      "Tell apart the four main families: VAE, GAN, Autoregressive, Diffusion.",
      "Pick the right model for the job (image, text, audio, etc.).",
      "Get a feel for how diffusion went from obscure to dominant in 2 years."
    ],
    sections: [
      {
        title: "What is a 'generative' model?",
        body: `
<p>So far we've mostly seen AI that takes an input and gives a label or another sequence: "is this spam?", "translate this", "what's the next word?". A generative model does something different.</p>

<div class="definition">
  <p>A <strong>generative model</strong> learns the underlying structure of data so well that it can <em>create new examples</em> that look real. Show it a million cat photos, and it can generate brand-new cat photos that never existed.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Like an art student studying Picasso</span>
  <p>If you study Picasso's paintings deeply enough — the color choices, the angles, the moods — you can eventually paint <em>new</em> works "in the style of Picasso", even though Picasso never made them. Generative models do this with images, music, text, code, and more.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Or like learning the rules of a language</span>
  <p>You don't memorize every English sentence ever spoken. You learn the rules — grammar, vocabulary, common patterns — and that lets you generate infinite new valid sentences. Generative models learn the "rules" of their data the same way.</p>
</div>

<h3>Real things you've used that are generative AI</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">🎨</span>
      <strong>DALL·E, Midjourney</strong>
      <p>Generate images from text prompts.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">💬</span>
      <strong>ChatGPT, Claude</strong>
      <p>Generate text. (Yes — these are generative too!)</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎵</span>
      <strong>Suno, Udio</strong>
      <p>Generate music from text descriptions.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎤</span>
      <strong>ElevenLabs</strong>
      <p>Generate human-like speech in any voice.</p>
    </div>
  </div>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "The 4 main families of generative models",
        body: `
<p>There are 4 big approaches to generative modeling, each with different trade-offs:</p>

<div class="diagram">
  <svg viewBox="0 0 700 360" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">THE 4 FAMILIES OF GENERATIVE MODELS</text>

    <!-- VAE -->
    <g>
      <rect x="40" y="60" width="290" height="130" rx="8" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
      <text x="185" y="90" text-anchor="middle" font-size="14" fill="#2d6b6b" font-weight="700">📦 VAE — Variational Autoencoder</text>
      <text x="185" y="115" text-anchor="middle" font-size="11" fill="#75706a">Compresses data into a smooth code,</text>
      <text x="185" y="130" text-anchor="middle" font-size="11" fill="#75706a">then reconstructs from random codes</text>
      <text x="185" y="158" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">+ Stable training</text>
      <text x="185" y="174" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">– Slightly blurry samples</text>
    </g>

    <!-- GAN -->
    <g>
      <rect x="370" y="60" width="290" height="130" rx="8" fill="#fff" stroke="#b8362c" stroke-width="2"/>
      <text x="515" y="90" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="700">⚔️ GAN — Generative Adversarial</text>
      <text x="515" y="115" text-anchor="middle" font-size="11" fill="#75706a">Two networks compete:</text>
      <text x="515" y="130" text-anchor="middle" font-size="11" fill="#75706a">a forger vs. a detective</text>
      <text x="515" y="158" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">+ Sharp, realistic samples</text>
      <text x="515" y="174" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">– Hard to train (unstable)</text>
    </g>

    <!-- Autoregressive -->
    <g>
      <rect x="40" y="210" width="290" height="130" rx="8" fill="#fff" stroke="#a07f30" stroke-width="2"/>
      <text x="185" y="240" text-anchor="middle" font-size="14" fill="#a07f30" font-weight="700">📜 Autoregressive (e.g., GPT)</text>
      <text x="185" y="265" text-anchor="middle" font-size="11" fill="#75706a">Generates one piece at a time,</text>
      <text x="185" y="280" text-anchor="middle" font-size="11" fill="#75706a">conditioned on previous pieces</text>
      <text x="185" y="308" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">+ Best for text/code</text>
      <text x="185" y="324" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">– Slow generation (sequential)</text>
    </g>

    <!-- Diffusion -->
    <g>
      <rect x="370" y="210" width="290" height="130" rx="8" fill="#fff" stroke="#4a8c7a" stroke-width="3"/>
      <text x="515" y="240" text-anchor="middle" font-size="14" fill="#2d6b6b" font-weight="700">🌊 Diffusion (the new champion)</text>
      <text x="515" y="265" text-anchor="middle" font-size="11" fill="#75706a">Start with noise, gradually denoise</text>
      <text x="515" y="280" text-anchor="middle" font-size="11" fill="#75706a">until a clean image emerges</text>
      <text x="515" y="308" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">+ Best images today (DALL·E, SD)</text>
      <text x="515" y="324" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">– Many denoising steps = slow-ish</text>
    </g>
  </svg>
  <div class="diagram-caption">Four ways to build a generative model. Each one is the right tool for different jobs.</div>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "VAE — compress and reconstruct",
        body: `
<p>The Variational Autoencoder (VAE) is a beautiful idea: <strong>force the model to compress, then reconstruct, and use the compressed space to generate new things.</strong></p>

<div class="analogy">
  <span class="analogy-label">Like learning to draw faces from a few sliders</span>
  <p>Imagine someone gave you 6 sliders: "smile", "age", "hair length", "glasses", "facial hair", "head tilt". With those 6 numbers alone, you should be able to draw any face. The VAE learns these "magic sliders" automatically. Once trained, you can pick random slider values and get a brand-new face.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Or like ZIP files for meaning</span>
  <p>A VAE is like a smart ZIP file: it learns to compress (encoder), and decompress (decoder), in a way that captures the <em>essence</em> of the data. The compressed version is small (e.g., 64 numbers for a face). And — crucially — if you change those 64 numbers slightly, you get a slightly different but still realistic face.</p>
</div>

<h3>The architecture</h3>

<ol class="steps">
  <li><strong>Encoder:</strong> takes input (e.g., an image) and compresses it into a small "latent code" — a list of numbers describing the essential features.</li>
  <li><strong>Decoder:</strong> takes the latent code and tries to reconstruct the original.</li>
  <li><strong>The trick:</strong> the encoder is forced to keep the latent space "smooth" — small changes in code = small changes in output. This means we can sample new codes randomly and decode them to get new realistic outputs.</li>
</ol>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">VAEs today</div>
    <p>VAEs are rarely used alone for generation anymore (they make slightly blurry samples). But they live on as the "compression" step inside modern diffusion models like Stable Diffusion — first compress images with a VAE, then run the diffusion in the smaller latent space.</p>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "GAN — the forger and the detective",
        body: `
<p>Generative Adversarial Networks (GANs) take a wonderfully creative approach: <strong>train two networks against each other.</strong></p>

<div class="analogy">
  <span class="analogy-label">A forger vs. an art detective</span>
  <p>Imagine two students locked in a friendly competition:</p>
  <ul>
    <li><strong>The forger</strong> (Generator): tries to create fake paintings that look like real Picassos.</li>
    <li><strong>The detective</strong> (Discriminator): tries to tell apart real Picassos from forgeries.</li>
  </ul>
  <p>They train together, getting better at their respective jobs. The forger learns from feedback ("this looked too cartoonish"). The detective learns to spot subtle giveaways. After enough rounds, the forger becomes so good that even the detective can't tell — that's when you have an excellent generator.</p>
</div>

<h3>What GANs are great at</h3>

<p>GANs ruled the image generation world from 2014 to about 2021. They produce remarkably sharp, realistic images. Famous examples:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">👤</span>
      <strong>StyleGAN</strong>
      <p>The "this person does not exist" website. Photorealistic faces of fictional people.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎨</span>
      <strong>CycleGAN</strong>
      <p>Turns horses into zebras, paintings into photos, summer photos into winter ones.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📸</span>
      <strong>Image super-resolution</strong>
      <p>Take a low-res photo and produce a sharp high-res version.</p>
    </div>
  </div>
</div>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">The downside of GANs</div>
    <p>Training is notoriously unstable. Sometimes the generator finds one good "fake" and just produces variations of it (called <em>mode collapse</em>). Sometimes the detective gets too strong and the generator can't catch up. GANs have an "art" to training them — and that's part of why they got dethroned by diffusion.</p>
  </div>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "Autoregressive — predict, predict, predict",
        body: `
<p>You already know this family — it's how GPT works! Autoregressive models generate <strong>one piece at a time</strong>, each piece conditioned on what came before.</p>

<div class="analogy">
  <span class="analogy-label">Like writing a story word by word</span>
  <p>You don't write a story by deciding all the words at once. You think of word #1 ("Once"), then word #2 ("upon"), then word #3 ("a")... each new word depends on what you've written so far. Autoregressive models work exactly the same way.</p>
</div>

<p>This approach works incredibly well for text (because text is naturally sequential) and increasingly well for code, music, and even images (PixelCNN, ImageGPT).</p>

<h3>The trade-off</h3>

<div class="before-after">
  <div class="ba-col after">
    <span class="ba-label">✅ Pros</span>
    <ul>
      <li>Great quality for text and code</li>
      <li>Stable training (just predict the next thing)</li>
      <li>Computes exact probabilities — useful</li>
      <li>The basis of all modern LLMs</li>
    </ul>
  </div>
  <div class="ba-col before">
    <span class="ba-label">❌ Cons</span>
    <ul>
      <li>Generation is sequential = slow for long outputs</li>
      <li>Less natural for things without an obvious order (like images)</li>
      <li>Each error compounds — bad word #5 affects all subsequent words</li>
    </ul>
  </div>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "Diffusion — sculpting from noise",
        body: `
<p>Diffusion models are the most interesting story in generative AI right now. They were a research curiosity in 2015, became dominant in image generation by 2022, and now power most of the famous text-to-image and text-to-video systems.</p>

<div class="definition">
  <p>A <strong>diffusion model</strong> learns to gradually <em>de-noise</em> a noisy image. To generate, you start with pure random noise, and repeatedly call the model to remove a bit of noise — until a clean image emerges.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Like a sculptor revealing a statue from marble</span>
  <p>Michelangelo famously said he didn't carve the statue — the statue was already in the marble, and he just removed everything that wasn't the statue.</p>
  <p>Diffusion works the same way. The "marble" is pure noise. The model has learned, through training, what doesn't belong. Step by step, it chips away at the noise until the clean image is revealed.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Or like a Polaroid developing in reverse</span>
  <p>Imagine a Polaroid photo developing in front of you, but instead of going from blurry to sharp, it starts at pure static and slowly reveals a coherent image — face, eyes, smile. That's what diffusion's reverse process looks like, just rendered as a slideshow.</p>
</div>

<div class="diagram">
  <svg viewBox="0 0 700 240" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <defs>
      <marker id="diffArr" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">
        <path d="M0,0 L0,6 L9,3 z" fill="#75706a"/>
      </marker>
      <pattern id="noise" x="0" y="0" width="4" height="4" patternUnits="userSpaceOnUse">
        <rect width="4" height="4" fill="#999"/>
        <rect width="2" height="2" fill="#ccc"/>
        <rect x="2" y="2" width="2" height="2" fill="#666"/>
      </pattern>
    </defs>
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">DIFFUSION: NOISE → IMAGE</text>

    <!-- Step images -->
    <g>
      <rect x="40" y="80" width="100" height="100" rx="4" fill="url(#noise)" opacity="0.95"/>
      <text x="90" y="200" text-anchor="middle" font-size="11" fill="#75706a">Pure noise</text>
      <text x="90" y="215" text-anchor="middle" font-size="10" fill="#75706a">(step 1000)</text>
    </g>

    <line x1="145" y1="130" x2="170" y2="130" stroke="#75706a" stroke-width="2" marker-end="url(#diffArr)"/>

    <g>
      <rect x="175" y="80" width="100" height="100" rx="4" fill="url(#noise)" opacity="0.65"/>
      <text x="225" y="130" text-anchor="middle" font-size="40" opacity="0.3">🐱</text>
      <text x="225" y="200" text-anchor="middle" font-size="11" fill="#75706a">Mostly noise</text>
      <text x="225" y="215" text-anchor="middle" font-size="10" fill="#75706a">(step 700)</text>
    </g>

    <line x1="280" y1="130" x2="305" y2="130" stroke="#75706a" stroke-width="2" marker-end="url(#diffArr)"/>

    <g>
      <rect x="310" y="80" width="100" height="100" rx="4" fill="url(#noise)" opacity="0.35"/>
      <text x="360" y="130" text-anchor="middle" font-size="50" opacity="0.7">🐱</text>
      <text x="360" y="200" text-anchor="middle" font-size="11" fill="#75706a">Emerging</text>
      <text x="360" y="215" text-anchor="middle" font-size="10" fill="#75706a">(step 400)</text>
    </g>

    <line x1="415" y1="130" x2="440" y2="130" stroke="#75706a" stroke-width="2" marker-end="url(#diffArr)"/>

    <g>
      <rect x="445" y="80" width="100" height="100" rx="4" fill="url(#noise)" opacity="0.15"/>
      <text x="495" y="135" text-anchor="middle" font-size="55" opacity="0.9">🐱</text>
      <text x="495" y="200" text-anchor="middle" font-size="11" fill="#75706a">Almost there</text>
      <text x="495" y="215" text-anchor="middle" font-size="10" fill="#75706a">(step 100)</text>
    </g>

    <line x1="550" y1="130" x2="575" y2="130" stroke="#75706a" stroke-width="2" marker-end="url(#diffArr)"/>

    <g>
      <rect x="580" y="80" width="100" height="100" rx="4" fill="#fff" stroke="#b8362c" stroke-width="2"/>
      <text x="630" y="135" text-anchor="middle" font-size="55">🐱</text>
      <text x="630" y="200" text-anchor="middle" font-size="11" fill="#b8362c" font-weight="600">Clean image!</text>
      <text x="630" y="215" text-anchor="middle" font-size="10" fill="#75706a">(step 0)</text>
    </g>
  </svg>
  <div class="diagram-caption">Diffusion sculpts an image out of noise by removing a tiny bit of noise at each step.</div>
</div>

<h3>How does training work?</h3>

<p>Counterintuitively: train the model on the <em>opposite</em> direction.</p>

<ol class="steps">
  <li><strong>Take a real image</strong>, gradually add noise to it over many steps until it's pure static.</li>
  <li><strong>Train the model</strong> to predict the noise that was added at each step.</li>
  <li><strong>To generate:</strong> start from random noise, and at each step, ask the model "what noise should I remove?" — and remove it. Repeat until clean.</li>
</ol>

<h3>Real models you've heard of</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">🎨</span>
      <strong>Stable Diffusion</strong>
      <p>Open-source. Runs on consumer GPUs. Powers tons of creative tools.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌅</span>
      <strong>DALL·E 3</strong>
      <p>OpenAI's image generator. Integrated into ChatGPT.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">✨</span>
      <strong>Midjourney</strong>
      <p>Famous for its artistic, beautifully composed outputs.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎬</span>
      <strong>Sora, Veo</strong>
      <p>Video generation — diffusion extended to time.</p>
    </div>
  </div>
</div>

<p class="reading-time">7 min read</p>
        `
      },

      {
        title: "🚀 Choosing the right tool",
        body: `
<p>If you're starting a generative AI project, here's a rough guide for which family to pick:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">📝</span>
      <strong>Generating text or code?</strong>
      <p><strong>→ Autoregressive</strong> (like GPT). Sequential generation matches the natural structure of text.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎨</span>
      <strong>Generating images?</strong>
      <p><strong>→ Diffusion</strong>. Best quality today. Open-source options (Stable Diffusion) are accessible.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎤</span>
      <strong>Generating audio/music?</strong>
      <p><strong>→ Diffusion or autoregressive</strong>. Both work; diffusion-based audio models are catching up fast.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📦</span>
      <strong>Need a smooth latent space?</strong>
      <p><strong>→ VAE</strong>. Useful for interpolation, control, and as a compression step inside diffusion models.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">⚡</span>
      <strong>Need fast generation?</strong>
      <p><strong>→ GAN</strong>. One forward pass = one sample. (Or distilled diffusion models, which are catching up.)</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🧬</span>
      <strong>Generating molecules / proteins?</strong>
      <p><strong>→ Diffusion or autoregressive</strong>. AlphaFold uses ideas from both.</p>
    </div>
  </div>
</div>

<div class="aha">
  <div class="aha-label">The big picture</div>
  <h4>Generative AI is the most visible face of modern AI.</h4>
  <p>The math is dense, but the conceptual landscape is simple: 4 main families, each with strengths and weaknesses. Knowing which to pick is half the battle. The other half is good data and patient training.</p>
  <p>And here's a fun fact: many state-of-the-art systems combine multiple families. Stable Diffusion uses a VAE inside a diffusion model. Some image-to-text systems combine GANs with autoregressive components. The boundaries are blurry, and that's exciting.</p>
</div>

<p class="reading-time">4 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Auto-Encoding Variational Bayes (the VAE paper)", author: "Kingma & Welling, 2013 — arXiv:1312.6114", url: "https://arxiv.org/abs/1312.6114" },
      { type: "paper", title: "Generative Adversarial Networks (the original GAN paper)", author: "Goodfellow et al., 2014 — arXiv:1406.2661", url: "https://arxiv.org/abs/1406.2661" },
      { type: "paper", title: "Denoising Diffusion Probabilistic Models", author: "Ho et al., 2020 — arXiv:2006.11239", url: "https://arxiv.org/abs/2006.11239" },
      { type: "blog", title: "What are Diffusion Models? (excellent intro)", author: "Lilian Weng (OpenAI)", url: "https://lilianweng.github.io/posts/2021-07-11-diffusion-models/" },
      { type: "blog", title: "The Illustrated Stable Diffusion", author: "Jay Alammar", url: "https://jalammar.github.io/illustrated-stable-diffusion/" },
      { type: "video", title: "Variational Autoencoders Explained", author: "Arxiv Insights", url: "https://www.youtube.com/watch?v=9zKuYvjFFS8" }
    ]
  },

  // ==================== UNIT 7 ====================
  {
    id: 7,
    title: "Optimization Techniques",
    shortDesc: "How do we actually train these monster models? AdamW, learning rates, regularization, and the practical recipes that make modern AI work.",
    hours: 3,
    story: "If you take the most advanced architecture and train it badly, you get a mess. If you take a simple architecture and train it well, you can get state-of-the-art results. This unit is the unglamorous but absolutely essential topic of: how to actually make training work — without your loss exploding, your model overfitting, or your GPU melting.",
    objectives: [
      "Know why Adam and AdamW are the default optimizers.",
      "Pick a sensible learning rate and schedule.",
      "Apply regularization the right way — dropout, weight decay, gradient clipping.",
      "Use mixed-precision training to fit bigger models on smaller GPUs."
    ],
    sections: [
      {
        title: "Optimizers — the gas pedal of training",
        body: `
<p>Training a neural network is just: compute gradients, then nudge weights in the right direction. The <strong>optimizer</strong> is what decides how to do that nudging.</p>

<div class="analogy">
  <span class="analogy-label">Like driving down a foggy mountain</span>
  <p>You can't see the bottom (the optimal weights). All you have is the slope under your feet (the gradient). You take a step in the steepest downhill direction. Repeat.</p>
  <p>But here's the catch: the "terrain" is wildly bumpy. Some directions are steep, some are flat. A naive walker (vanilla SGD) goes step by step, equal-sized steps. A smarter walker (Adam) takes <em>different size steps in different directions</em>, based on what they've seen so far. That's the magic of Adam.</p>
</div>

<h3>Adam — the default for almost everything</h3>

<div class="definition">
  <p><strong>Adam</strong> (Adaptive Moment Estimation) is an optimizer that automatically adjusts the step size for each parameter, based on the recent history of its gradients.</p>
</div>

<p>Two key tricks:</p>

<ul>
  <li><strong>Momentum:</strong> remember past gradients. If you've been moving downhill in this direction, keep going.</li>
  <li><strong>Adaptive scaling:</strong> if a parameter's gradients have been wildly varying, take small steps for it. If gradients have been stable, take bigger steps.</li>
</ul>

<h3>AdamW — the small fix that's now the standard</h3>

<p>Standard Adam has a subtle bug when combined with weight decay (a form of regularization). <strong>AdamW</strong> fixes it. Today, AdamW is the default for nearly all Transformer training.</p>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">In practice</div>
    <p>Just use AdamW. With learning rate around 1e-4 to 3e-4, betas (0.9, 0.95) for Transformers, and weight decay 0.01-0.1. These defaults work shockingly well.</p>
  </div>
</div>

<pre><code class="language-python">from torch.optim import AdamW

opt = AdamW(model.parameters(),
            lr=3e-4,           # learning rate
            betas=(0.9, 0.95), # momentum coefficients
            weight_decay=0.1)  # L2-style regularization
</code></pre>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "Learning rate — the most important hyperparameter",
        body: `
<p>If you change one number in your training setup, make it the learning rate.</p>

<div class="analogy">
  <span class="analogy-label">Goldilocks and the three learning rates</span>
  <p>Too small (e.g., 1e-7): training crawls. You'll be sitting there for days, watching loss barely move.</p>
  <p>Too large (e.g., 1.0): training explodes. Loss shoots to infinity. Your weights become NaN. Sad.</p>
  <p>Just right (e.g., 3e-4 for AdamW + Transformers): the sweet spot. Loss drops steadily.</p>
</div>

<h3>Schedules — vary the learning rate over time</h3>

<p>A constant learning rate is rarely optimal. Modern training uses <strong>schedules</strong>:</p>

<div class="diagram">
  <svg viewBox="0 0 700 280" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">LEARNING RATE OVER TRAINING</text>

    <!-- Axes -->
    <line x1="80" y1="220" x2="640" y2="220" stroke="#75706a" stroke-width="1.5"/>
    <line x1="80" y1="60" x2="80" y2="220" stroke="#75706a" stroke-width="1.5"/>
    <text x="640" y="240" text-anchor="middle" font-size="11" fill="#75706a">training step →</text>
    <text x="60" y="65" text-anchor="middle" font-size="11" fill="#75706a">LR</text>

    <!-- Warmup phase -->
    <line x1="80" y1="200" x2="180" y2="80" stroke="#b8362c" stroke-width="3"/>
    <text x="130" y="270" text-anchor="middle" font-size="11" fill="#b8362c" font-weight="600">1. Warmup</text>
    <text x="130" y="285" text-anchor="middle" font-size="10" fill="#75706a">(slow start)</text>

    <!-- Peak hold (briefly) and Cosine decay -->
    <path d="M 180,80 Q 350,80 400,140 Q 500,200 620,205" stroke="#b8362c" stroke-width="3" fill="none"/>
    <text x="400" y="270" text-anchor="middle" font-size="11" fill="#b8362c" font-weight="600">2. Cosine decay</text>
    <text x="400" y="285" text-anchor="middle" font-size="10" fill="#75706a">(smooth taper)</text>

    <!-- Markers -->
    <circle cx="180" cy="80" r="4" fill="#b8362c"/>
    <text x="180" y="65" text-anchor="middle" font-size="10" fill="#b8362c" font-weight="600">peak LR</text>

    <line x1="180" y1="220" x2="180" y2="225" stroke="#75706a"/>
    <text x="180" y="240" text-anchor="middle" font-size="9" fill="#75706a">~2k steps</text>
  </svg>
  <div class="diagram-caption">The standard recipe: linear warmup → cosine decay.</div>
</div>

<h3>The standard recipe</h3>

<ol class="steps">
  <li><strong>Linear warmup</strong> for the first ~2,000 steps. Start at 0 LR, ramp linearly up to the peak. Why? Adam's adaptive scaling needs a bit of history before it's useful — start carefully.</li>
  <li><strong>Cosine decay</strong> from the peak down to a small minimum. This smooth taper helps the model "settle" into a good solution near the end of training.</li>
</ol>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "Regularization — keeping the model honest",
        body: `
<p>If you train a powerful model on too little data, it will <strong>overfit</strong>: memorize the training set without learning to generalize. Regularization is what prevents this.</p>

<div class="analogy">
  <span class="analogy-label">Like a student studying for an exam</span>
  <p>If you only memorize the practice questions, you'll bomb the real exam (overfitting). If you instead understand the principles behind those questions, you'll do well on questions you've never seen (generalizing).</p>
  <p>Regularization techniques force the model to learn principles, not just memorize.</p>
</div>

<h3>Three regularizers you'll use constantly</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">🎲</span>
      <strong>Dropout</strong>
      <p>Randomly turn off some neurons during training. Forces the model not to rely on any single neuron. Set to 0.0–0.2 for big models.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">⚖️</span>
      <strong>Weight decay</strong>
      <p>Pull weights toward zero a tiny bit each step. Prevents weights from getting huge and overfitting. Set to ~0.01–0.1.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">✂️</span>
      <strong>Gradient clipping</strong>
      <p>If a gradient gets too big (e.g., norm > 1.0), clip it. Prevents one bad batch from ruining your model.</p>
    </div>
  </div>
</div>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">A clever trick: label smoothing</div>
    <p>Instead of telling the model "the answer is 100% category A", tell it "95% category A, 5% spread over the rest". Sounds weird, but it makes the model less overconfident and tends to generalize better.</p>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "Mixed precision — fitting more on the GPU",
        body: `
<p>Modern GPUs work fastest in <strong>16-bit floating point</strong> (FP16) or <strong>BFloat16</strong> (BF16) instead of 32-bit (FP32). And those formats use <em>half</em> the memory.</p>

<div class="analogy">
  <span class="analogy-label">Like writing in shorthand vs. full sentences</span>
  <p>FP32 is like writing every word out fully — precise, but slow and space-consuming. FP16/BF16 is like shorthand — slightly less precise, but you can fit twice as much in your notebook and write twice as fast.</p>
</div>

<h3>Why "mixed"?</h3>

<p>Some operations are too sensitive for low precision (the loss computation, gradient updates), so we keep those in FP32. The bulk of computation (matrix multiplies, activations) goes in FP16/BF16. PyTorch handles this automatically:</p>

<pre><code class="language-python">from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for x, y in dataloader:
    with autocast(dtype=torch.bfloat16):  # mixed precision
        prediction = model(x)
        loss = loss_fn(prediction, y)

    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad()
</code></pre>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">In practice</div>
    <p>BF16 (BFloat16) is preferred over FP16 on modern hardware (NVIDIA A100, H100, TPUs). It has the same range as FP32 with less precision, which avoids the "loss scaling" gymnastics needed for FP16. Always use BF16 if your hardware supports it.</p>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "🚀 The full recipe (copy this)",
        body: `
<p>Here's a battle-tested training recipe that works for almost any Transformer-based model:</p>

<pre><code class="language-python">import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import autocast, GradScaler
import math

# 1. Optimizer: AdamW with the modern Transformer betas
opt = AdamW(model.parameters(),
            lr=3e-4,
            betas=(0.9, 0.95),
            weight_decay=0.1)

# 2. Schedule: linear warmup + cosine decay
def lr_lambda(step, warmup=2000, total=100_000):
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))

scheduler = LambdaLR(opt, lr_lambda)

# 3. Mixed precision (BF16 if available)
scaler = GradScaler()

# 4. Training loop
for step, (x, y) in enumerate(dataloader):
    with autocast(dtype=torch.bfloat16):
        loss = loss_fn(model(x), y)

    scaler.scale(loss).backward()

    # 5. Gradient clipping for stability
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    scaler.step(opt)
    scaler.update()
    scheduler.step()
    opt.zero_grad()
</code></pre>

<div class="aha">
  <div class="aha-label">The takeaway</div>
  <h4>Good training matters more than fancy architecture.</h4>
  <p>You can get amazing results with a simple model + great training setup. You'll get awful results with a fancy model + poor training. Master the recipe in this unit, and you've levelled up more than from any architectural innovation.</p>
  <p>Specifically: AdamW + warmup + cosine LR + BF16 + gradient clipping is the modern default. It works for text, images, audio, and almost everything else.</p>
</div>

<p class="reading-time">3 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Adam: A Method for Stochastic Optimization", author: "Kingma & Ba, 2014 — arXiv:1412.6980", url: "https://arxiv.org/abs/1412.6980" },
      { type: "paper", title: "Decoupled Weight Decay Regularization (AdamW)", author: "Loshchilov & Hutter, 2017 — arXiv:1711.05101", url: "https://arxiv.org/abs/1711.05101" },
      { type: "blog", title: "An overview of gradient descent algorithms", author: "Sebastian Ruder", url: "https://www.ruder.io/optimizing-gradient-descent/" },
      { type: "blog", title: "A Recipe for Training Neural Networks", author: "Andrej Karpathy", url: "https://karpathy.github.io/2019/04/25/recipe/" },
      { type: "docs", title: "PyTorch Automatic Mixed Precision Tutorial", author: "PyTorch Foundation", url: "https://pytorch.org/docs/stable/amp.html" }
    ]
  },

  // ==================== UNIT 8 ====================
  {
    id: 8,
    title: "Scalability and Emerging Trends",
    shortDesc: "How do you train a model with a trillion parameters? Distributed training, scaling laws, mixture-of-experts, and what's coming next.",
    hours: 6,
    story: "Around 2020, AI researchers stumbled onto something amazing: if you make models bigger and feed them more data, they predictably get better. Not just incrementally — they unlock entirely new capabilities. This 'scaling' insight changed everything. This unit is about how giant models are actually trained, and what's pushing the field forward right now.",
    objectives: [
      "Understand 'scaling laws' and why they shocked researchers.",
      "Recognize the 4 forms of distributed training (data, model, pipeline, ZeRO).",
      "Get the idea behind Mixture-of-Experts (MoE) and why it matters.",
      "See what's on the cutting edge in 2026: long context, agents, and reasoning models."
    ],
    sections: [
      {
        title: "The biggest surprise: scaling actually works",
        body: `
<p>For most of AI history, "make it bigger" was not a winning strategy. Bigger models tended to overfit. They were harder to train. They didn't help much.</p>

<p>Then, around 2020, OpenAI and others published something stunning.</p>

<div class="definition">
  <p><strong>Scaling laws</strong>: when you increase model size <em>and</em> training data <em>and</em> compute proportionally, model performance improves predictably — following a smooth power-law curve. No plateaus, no surprises.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Like a kid who keeps growing</span>
  <p>Most things have diminishing returns — the 100th hour studying a topic is less valuable than the 10th. Scaling laws say: with deep learning, you keep getting smooth improvements as you scale up. Double the model + data + compute, and the loss drops by a predictable amount. Forever (well, far further than anyone expected).</p>
</div>

<h3>The Chinchilla finding (2022)</h3>

<p>An important refinement: it's not just about making the model big. <strong>Model size and training data should grow together.</strong> A bigger model trained on too little data is wasted. A smaller model trained on more data is often better.</p>

<div class="callout intuition">
  <div class="callout-icon">i</div>
  <div class="callout-body">
    <div class="callout-title">Why this is huge</div>
    <p>Before scaling laws, AI progress was unpredictable. After them, you could plan: "if I want X performance, I need Y parameters and Z tokens of data". This turned AI research into something more like engineering — and let companies confidently spend billions on training runs.</p>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "How do you train a 100-billion parameter model?",
        body: `
<p>Quick math: Llama 3 has 70 billion parameters. At BF16 (2 bytes each), that's 140 GB just for the weights — before you even start training. Add gradients (140 GB), optimizer states (~280 GB for AdamW), and activations (hundreds of GB more), and you're looking at over a terabyte. No single GPU has that much memory.</p>

<p>So we have to <strong>spread the work across many GPUs</strong>. There are 4 ways to do that:</p>

<div class="diagram">
  <svg viewBox="0 0 700 360" xmlns="http://www.w3.org/2000/svg" style="font-family:'Outfit', sans-serif;">
    <text x="350" y="25" text-anchor="middle" font-size="13" fill="#75706a" font-weight="600" letter-spacing="0.05em">4 WAYS TO PARALLELIZE TRAINING</text>

    <!-- Data parallelism -->
    <g>
      <rect x="40" y="60" width="290" height="130" rx="8" fill="#fff" stroke="#2d6b6b" stroke-width="2"/>
      <text x="185" y="85" text-anchor="middle" font-size="14" fill="#2d6b6b" font-weight="700">📊 Data Parallel</text>
      <text x="185" y="110" text-anchor="middle" font-size="11" fill="#75706a">Each GPU has the FULL model.</text>
      <text x="185" y="125" text-anchor="middle" font-size="11" fill="#75706a">Each GPU processes different data.</text>
      <text x="185" y="155" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">Like 8 students reading 8 different chapters,</text>
      <text x="185" y="170" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">then comparing notes</text>
    </g>

    <!-- Tensor parallelism -->
    <g>
      <rect x="370" y="60" width="290" height="130" rx="8" fill="#fff" stroke="#b8362c" stroke-width="2"/>
      <text x="515" y="85" text-anchor="middle" font-size="14" fill="#b8362c" font-weight="700">🔀 Tensor Parallel</text>
      <text x="515" y="110" text-anchor="middle" font-size="11" fill="#75706a">Each LAYER's weights are split</text>
      <text x="515" y="125" text-anchor="middle" font-size="11" fill="#75706a">across multiple GPUs.</text>
      <text x="515" y="155" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">Like 4 chefs cooking ONE dish together,</text>
      <text x="515" y="170" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">each handling part of each step</text>
    </g>

    <!-- Pipeline parallelism -->
    <g>
      <rect x="40" y="210" width="290" height="130" rx="8" fill="#fff" stroke="#a07f30" stroke-width="2"/>
      <text x="185" y="235" text-anchor="middle" font-size="14" fill="#a07f30" font-weight="700">🚂 Pipeline Parallel</text>
      <text x="185" y="260" text-anchor="middle" font-size="11" fill="#75706a">Different GPUs hold different LAYERS.</text>
      <text x="185" y="275" text-anchor="middle" font-size="11" fill="#75706a">Data flows GPU → GPU sequentially.</text>
      <text x="185" y="305" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">Like an assembly line — each worker</text>
      <text x="185" y="320" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">does one stage of construction</text>
    </g>

    <!-- ZeRO/FSDP -->
    <g>
      <rect x="370" y="210" width="290" height="130" rx="8" fill="#fff" stroke="#75706a" stroke-width="2"/>
      <text x="515" y="235" text-anchor="middle" font-size="14" fill="#1a1814" font-weight="700">⚙️ ZeRO / FSDP</text>
      <text x="515" y="260" text-anchor="middle" font-size="11" fill="#75706a">Shard optimizer states + gradients</text>
      <text x="515" y="275" text-anchor="middle" font-size="11" fill="#75706a">+ params across data-parallel ranks.</text>
      <text x="515" y="305" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">Smart memory management:</text>
      <text x="515" y="320" text-anchor="middle" font-size="11" fill="#1a1814" font-style="italic">simple but huge effective scale</text>
    </g>
  </svg>
  <div class="diagram-caption">The four parallelism strategies. Big training runs combine ALL of them.</div>
</div>

<div class="callout note">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">In practice</div>
    <p>Training GPT-4-class models uses all four strategies simultaneously, sometimes called "4D parallelism". Frameworks like DeepSpeed, Megatron-LM, and PyTorch FSDP make this manageable — you don't have to write the parallelism code from scratch.</p>
  </div>
</div>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "Mixture-of-Experts — sparse scaling",
        body: `
<p>Standard Transformers activate <em>every</em> parameter for every input token. <strong>Mixture-of-Experts (MoE)</strong> takes a smarter approach.</p>

<div class="definition">
  <p>An <strong>MoE</strong> model has many "experts" (specialized sub-networks), but for each input token, a small "router" picks just 1-2 experts to activate. The other experts stay dormant for that token.</p>
</div>

<div class="analogy">
  <span class="analogy-label">Like a team of specialist doctors</span>
  <p>If you go to a hospital with chest pain, you don't see <em>every</em> doctor at once — that would be wasteful. A receptionist (the router) sends you to a cardiologist. If you have a broken arm, you see the orthopedic specialist instead.</p>
  <p>The hospital has <em>many</em> doctors total, but each patient sees only a few. MoE works the same way: a giant model where most parameters stay idle for each input.</p>
</div>

<h3>Why this is clever</h3>

<ul>
  <li><strong>Total parameters:</strong> can be enormous (e.g., 1 trillion).</li>
  <li><strong>Active parameters per token:</strong> stays manageable (e.g., 50 billion).</li>
  <li><strong>Result:</strong> the model has the capacity to know lots of things, without paying the full compute cost on every token.</li>
</ul>

<h3>Famous MoE models</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">⚡</span>
      <strong>Switch Transformer (2021)</strong>
      <p>Google's first major MoE — pioneered the techniques.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🧠</span>
      <strong>Mixtral 8x7B</strong>
      <p>Mistral's open MoE model — strong open-source option.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌟</span>
      <strong>DeepSeek-V2/V3</strong>
      <p>State-of-the-art open MoE models from China.</p>
    </div>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "Efficient attention — making attention faster",
        body: `
<p>Standard attention is $O(n^2)$ in sequence length — meaning a sequence of 10,000 tokens needs 100 million similarity scores. For long documents (whole books, full codebases), this becomes painful.</p>

<p>Researchers have found several clever workarounds:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">⚡</span>
      <strong>FlashAttention</strong>
      <p>Compute the SAME attention math, but reorganize the computation to use GPU memory smarter. Same result, way faster. The standard today.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌐</span>
      <strong>Sparse attention</strong>
      <p>Instead of every-to-every, only allow each token to attend to a structured subset (e.g., nearby tokens + a few global tokens).</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📏</span>
      <strong>Linear attention</strong>
      <p>Replace softmax with kernels that allow $O(n)$ scaling. Faster but slightly different math.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🔄</span>
      <strong>State-space models (Mamba)</strong>
      <p>An entirely different architecture that scales linearly, competitive on long sequences.</p>
    </div>
  </div>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "🚀 What's hot in 2026",
        body: `
<p>The field is moving fast. Here's what's defining the cutting edge right now:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">📚</span>
      <strong>Million-token context</strong>
      <p>Models that can read entire books, codebases, or video transcripts in one go. Gemini, Claude, and GPT now support 1M-2M token contexts.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🤔</span>
      <strong>Reasoning models</strong>
      <p>Models trained to "think before answering" via long chains of thought. OpenAI o1, DeepSeek-R1, Anthropic's extended thinking.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🤖</span>
      <strong>Agents</strong>
      <p>AI that doesn't just respond — it plans, uses tools, browses the web, writes code, takes actions. Major frontier in 2025-2026.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎬</span>
      <strong>Multimodal everything</strong>
      <p>One model that natively handles text, images, audio, video, and code. GPT-4o, Gemini 2, Claude Opus 4 — all multimodal.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌍</span>
      <strong>Open-weight ecosystem</strong>
      <p>Llama, Mistral, DeepSeek, Qwen — high-quality open models are democratizing access and pushing transparency.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">⚡</span>
      <strong>Inference efficiency</strong>
      <p>Quantization (int8, int4), KV-cache tricks, speculative decoding — making models cheaper to serve at scale.</p>
    </div>
  </div>
</div>

<div class="aha">
  <div class="aha-label">Where we are</div>
  <h4>The era of "more is more" — and beyond.</h4>
  <p>Through 2024, most progress came from scaling: bigger models, more data, more compute. That's still working — but the frontier is shifting toward smarter training (reasoning), agentic capabilities, and inference efficiency.</p>
  <p>If you're entering AI now, you're entering at the most exciting moment in its history. Every month brings new models that would have been impossible a year ago.</p>
</div>

<p class="reading-time">4 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "Scaling Laws for Neural Language Models", author: "Kaplan et al., 2020 — arXiv:2001.08361", url: "https://arxiv.org/abs/2001.08361" },
      { type: "paper", title: "Training Compute-Optimal LLMs (Chinchilla)", author: "Hoffmann et al., 2022 — arXiv:2203.15556", url: "https://arxiv.org/abs/2203.15556" },
      { type: "paper", title: "Switch Transformers: Scaling to Trillion Parameters", author: "Fedus et al., 2021 — arXiv:2101.03961", url: "https://arxiv.org/abs/2101.03961" },
      { type: "paper", title: "FlashAttention: Fast and Memory-Efficient Attention", author: "Dao et al., 2022 — arXiv:2205.14135", url: "https://arxiv.org/abs/2205.14135" },
      { type: "paper", title: "Mamba: Linear-Time Sequence Modeling", author: "Gu & Dao, 2023 — arXiv:2312.00752", url: "https://arxiv.org/abs/2312.00752" },
      { type: "blog", title: "How to Train Really Large Models on Many GPUs", author: "Lilian Weng (OpenAI)", url: "https://lilianweng.github.io/posts/2021-09-25-train-large/" }
    ]
  },

  // ==================== UNIT 9 ====================
  {
    id: 9,
    title: "Explainability, Ethics & Future Directions",
    shortDesc: "AI is shaping the world. Building it responsibly is part of being a good engineer — not an afterthought.",
    hours: 3,
    story: "We've spent 8 units learning what AI can do. This final unit is about what AI <em>should</em> do — and what we owe to the people affected by the systems we build. Topics here used to be optional add-ons. Today, they're core engineering responsibilities.",
    objectives: [
      "Understand why deep models are 'black boxes' and what we can do about it.",
      "Recognize common types of bias and how to mitigate them.",
      "Know the major regulatory frameworks (EU AI Act, NIST AI RMF, SDAIA).",
      "Articulate your professional responsibilities as an AI engineer."
    ],
    sections: [
      {
        title: "Why don't we know what AI is doing?",
        body: `
<p>You might think: a neural network is just math, right? We wrote the code. Surely we know what's happening inside.</p>

<p>Sort of. We know the <em>recipe</em>. We know the math. But understanding what a 100-billion-parameter model is actually <em>doing</em> — what it has learned, why it makes specific decisions — is genuinely hard.</p>

<div class="analogy">
  <span class="analogy-label">Like the difference between knowing recipes and knowing chefs</span>
  <p>Imagine you know exactly how to bake a cake. You can write down every step. But suppose I show you 100 cakes baked by 100 different chefs, and ask: <em>"why did chef #47 add a pinch more salt?"</em> The chef has <em>internalized</em> the recipe and made a hundred small intuitive choices. Even if you watched them, you couldn't easily explain each choice in words.</p>
  <p>Neural networks are similar. The weights have learned subtle "intuitions" through training — and reading those weights doesn't always tell you what those intuitions are.</p>
</div>

<h3>Why this matters</h3>

<ul>
  <li><strong>Trust.</strong> People won't (and shouldn't) rely on AI for important decisions if they can't get a justification.</li>
  <li><strong>Debugging.</strong> When the model fails, we need to understand why so we can fix it.</li>
  <li><strong>Compliance.</strong> Regulations like the EU AI Act and GDPR require explanations for high-stakes decisions.</li>
  <li><strong>Safety.</strong> If we don't understand a model, we can't reliably predict when it'll misbehave.</li>
</ul>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "Tools for opening the black box",
        body: `
<p>The field of <strong>interpretability</strong> has invented many techniques to peer into neural networks. Here are the main families:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">🎯</span>
      <strong>Attribution methods</strong>
      <p>Highlight which parts of the input mattered most. Tools: SHAP, Integrated Gradients, LIME, Grad-CAM (for images).</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🔬</span>
      <strong>Probing</strong>
      <p>Train tiny classifiers on intermediate layers to ask: "does this layer know about syntax? About facts?"</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🔧</span>
      <strong>Mechanistic interp.</strong>
      <p>Reverse-engineer what specific neurons or attention heads compute. Anthropic's "circuits" research.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">💭</span>
      <strong>Self-explanation</strong>
      <p>LLMs can verbalize their reasoning. Useful — but the explanation isn't always faithful to the actual computation.</p>
    </div>
  </div>
</div>

<div class="callout warning">
  <div class="callout-icon">!</div>
  <div class="callout-body">
    <div class="callout-title">Plausible ≠ Faithful</div>
    <p>An explanation is <em>plausible</em> if it sounds reasonable to a human, and <em>faithful</em> if it truly reflects what the model did. The two often differ! A model can produce a compelling explanation that has nothing to do with how it actually decided. Always evaluate faithfulness, not just plausibility.</p>
  </div>
</div>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "Bias — where it comes from, what to do",
        body: `
<p>Models inherit biases from their training data, training objectives, and deployment choices. This is not a hypothetical concern — there are real, documented cases of AI systems disadvantaging women, minorities, and other groups.</p>

<div class="analogy">
  <span class="analogy-label">A student inherits their teacher's blind spots</span>
  <p>If a student only ever reads textbooks written by one demographic, with one set of cultural assumptions, they'll absorb those assumptions. The same is true for neural networks. They learn from the data we give them — and that data has its own biases baked in.</p>
</div>

<h3>The main types of bias</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">👥</span>
      <strong>Representation bias</strong>
      <p>Some groups are underrepresented in the training data, so the model performs worse for them. (E.g., facial recognition trained mostly on light-skinned faces.)</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📜</span>
      <strong>Historical bias</strong>
      <p>The data captures past discrimination. (E.g., hiring data from a sexist past trains a sexist resume screener.)</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📊</span>
      <strong>Measurement bias</strong>
      <p>Proxies that correlate with protected attributes (zip code as a proxy for race, etc.).</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎯</span>
      <strong>Objective bias</strong>
      <p>The thing you're optimizing for might not match what's actually fair. ("Maximize clicks" can amplify polarizing content.)</p>
    </div>
  </div>
</div>

<h3>What to do about it</h3>

<ol class="steps">
  <li><strong>Audit your data.</strong> Who's represented? Who's missing? What demographics is the data over- or under-sampling?</li>
  <li><strong>Evaluate across subgroups.</strong> Don't just measure overall accuracy — measure accuracy for each demographic. Watch for disparities.</li>
  <li><strong>Consider deployment context.</strong> Is the model being applied to populations that look like your training data?</li>
  <li><strong>Iterate, monitor, document.</strong> Keep tracking fairness metrics in production. Things change.</li>
</ol>

<p class="reading-time">5 min read</p>
        `
      },

      {
        title: "Privacy, security, and other risks",
        body: `
<p>Beyond bias, modern AI raises a long list of concerns — many of which we're still figuring out how to handle:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">🔒</span>
      <strong>Memorization</strong>
      <p>LLMs can regurgitate training data, including personal info. Privacy concern.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎭</span>
      <strong>Deepfakes & misinfo</strong>
      <p>Generative AI can produce realistic fake images, video, audio. Potential for harm.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">⚔️</span>
      <strong>Adversarial inputs</strong>
      <p>Tiny, imperceptible perturbations can fool models. Real concern for security-critical AI.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">💉</span>
      <strong>Prompt injection</strong>
      <p>Attackers manipulate LLMs through cleverly crafted inputs in retrieved documents.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🌍</span>
      <strong>Environmental cost</strong>
      <p>Training large models consumes huge energy. Worth measuring and reporting.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">⚖️</span>
      <strong>Dual use</strong>
      <p>The same models that summarize news can write phishing emails. Not the model's fault, but a deployment concern.</p>
    </div>
  </div>
</div>

<p class="reading-time">3 min read</p>
        `
      },

      {
        title: "Frameworks and your responsibilities",
        body: `
<p>You don't have to figure all of this out alone. Several frameworks formalize what responsible AI looks like:</p>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">🇪🇺</span>
      <strong>EU AI Act</strong>
      <p>First major AI regulation (in force from 2024-2026). Categorizes systems by risk and imposes obligations on high-risk ones.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🇺🇸</span>
      <strong>NIST AI RMF</strong>
      <p>Voluntary US framework for managing AI risks across the lifecycle. Influential globally.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🇸🇦</span>
      <strong>SDAIA Ethics Principles</strong>
      <p>Saudi Arabia's national AI ethics framework. Specifies principles for fair, transparent, and accountable AI.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">📋</span>
      <strong>Model Cards</strong>
      <p>Standardized documentation for models — intended use, training data, evaluation across groups, limitations.</p>
    </div>
  </div>
</div>

<h3>Your professional responsibilities</h3>

<p>As you graduate and start working in AI, you'll inherit certain duties — not because anyone forces you, but because it's part of being a good engineer:</p>

<ol class="steps">
  <li><strong>Document everything.</strong> Data sources, training assumptions, known limitations. Future you will thank present you.</li>
  <li><strong>Evaluate fairly.</strong> Check performance across the populations your system will serve. Watch for disparities.</li>
  <li><strong>Test for robustness.</strong> Adversarial inputs, prompt injection, edge cases. Don't just test the happy path.</li>
  <li><strong>Monitor in production.</strong> Performance drifts over time. Catch it.</li>
  <li><strong>Know when not to deploy.</strong> Some problems shouldn't be solved with deep learning at all. Recognize that.</li>
</ol>

<p class="reading-time">4 min read</p>
        `
      },

      {
        title: "🚀 Where AI is going (and what stays constant)",
        body: `
<p>You've made it through 9 units. You now understand what's happening inside ChatGPT, BERT, Stable Diffusion, and almost every modern AI system. That's a lot.</p>

<p>One last thought to take with you:</p>

<div class="aha">
  <div class="aha-label">A closing thought</div>
  <h4>Architectures will keep changing. The way of thinking won't.</h4>
  <p>Five years from now, today's Transformer might be obsolete. Some new architecture will probably emerge — maybe state-space models, maybe something we can't imagine yet. The specific tools will change.</p>
  <p>What stays constant is the engineering mindset: clear problem framing, rigorous evaluation, healthy skepticism toward results that seem too good, and a sense of responsibility for systems that increasingly affect real lives.</p>
  <p>That mindset is what this course was really about. Architectures are the curriculum; thinking is the outcome.</p>
</div>

<h3>Where to go next</h3>

<div class="applications">
  <div class="app-grid">
    <div class="app-card">
      <span class="app-icon">📚</span>
      <strong>Read papers regularly</strong>
      <p>Subscribe to Hugging Face's daily papers, follow @arxiv on social media, read papers' abstracts daily.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🛠️</span>
      <strong>Build something</strong>
      <p>Fine-tune a model. Make a chatbot. Try a Kaggle competition. Theory clicks when you build.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">👥</span>
      <strong>Join the community</strong>
      <p>Hugging Face forums, AI Twitter/X, Discord servers, local meetups. The field is collaborative.</p>
    </div>
    <div class="app-card">
      <span class="app-icon">🎓</span>
      <strong>Specialize</strong>
      <p>NLP, vision, robotics, RL, alignment, hardware — pick something that excites you and dig deep.</p>
    </div>
  </div>
</div>

<p style="text-align:center; font-family: 'Fraunces', serif; font-style: italic; font-size: 1.2rem; margin: 2.5rem 0; color: var(--accent);">
  Welcome to the field. We're glad to have you. 🎓
</p>

<p class="reading-time">3 min read</p>
        `
      }
    ],
    resources: [
      { type: "paper", title: "A Unified Approach to Interpreting Model Predictions (SHAP)", author: "Lundberg & Lee, 2017 — arXiv:1705.07874", url: "https://arxiv.org/abs/1705.07874" },
      { type: "paper", title: "Axiomatic Attribution for Deep Networks (Integrated Gradients)", author: "Sundararajan et al., 2017 — arXiv:1703.01365", url: "https://arxiv.org/abs/1703.01365" },
      { type: "paper", title: "Model Cards for Model Reporting", author: "Mitchell et al., 2018 — arXiv:1810.03993", url: "https://arxiv.org/abs/1810.03993" },
      { type: "paper", title: "Toy Models of Superposition (Anthropic)", author: "Elhage et al., 2022", url: "https://transformer-circuits.pub/2022/toy_model/index.html" },
      { type: "docs", title: "NIST AI Risk Management Framework", author: "U.S. NIST", url: "https://www.nist.gov/itl/ai-risk-management-framework" },
      { type: "docs", title: "EU Artificial Intelligence Act — Official Text", author: "European Commission", url: "https://artificialintelligenceact.eu/" },
      { type: "blog", title: "Distill — Building Blocks of Interpretability", author: "Olah et al., Distill", url: "https://distill.pub/2018/building-blocks/" }
    ]
  }

];

// Expose globally for app.js
window.COURSE_CONTENT = COURSE_CONTENT;
