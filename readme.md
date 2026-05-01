## Speculative Decoding

- **Draft Generation**: A lightweight, less accurate "draft model" (or a simpler heuristic like gram matching) quickly predicts a short sequence of future tokens.
    
    [](data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw==)
    
- **Parallel Verification**: The main, high-quality "target model" checks all these predicted tokens simultaneously. This leverages the fact that GPUs are much faster at verifying a batch of data than generating it sequentially.
- **Correction**: If the target model agrees with the draft, the tokens are accepted instantly. If a token is incorrect, it and all following draft tokens are discarded, and the target model generates the correct next word.

How It Works:

1. **Drafting:** A tiny "Junior" model guesses a sequence: `[The, cat, sat, on, the]`.
2. **Parallel Verification (The Key):** The "Senior" model takes all 5 tokens at once. It performs a **Batch Forward Pass**. Mathematically, it calculates the probability of all 5 tokens in roughly the same time it would take to calculate one.
3. **The Rejection Check:**
    - The Senior model calculates what *it* would have said for each position.
    - If the Junior guessed "sat" but the Senior wanted "jumped," the Senior **rejects** "sat" and everything after it.
    - It accepts `[The, cat]` and adds its own correct token `jumped`.
4. **The Bonus Token:** Even if the Junior is 100% wrong, the Senior generates at least **one** correct token per cycle. If the Junior is 100% right, you just got **6 tokens** for the price of 1.

When you say the Senior model has to "generate" to compare, you are thinking **sequentially**.
• **Normal (Sequential) Mode:** The Senior model must load its 30GB of "brain" from memory **5 separate times** to produce 5 tokens.
    ◦ Load Weights $\rightarrow$ Compute Token 1.
    ◦ Load Weights $\rightarrow$ Compute Token 2.
    ◦ ...and so on.
    ◦ **Time cost:** 5 full "Memory Trips."
• **Speculative (Batch) Mode:** Because the Junior model has already "guessed" all 5 tokens, the Senior model can look at them all at once.
    ◦ It loads its 30GB of "brain" **exactly once**.
    ◦ It places all 5 tokens into a single mathematical **matrix (a Batch)**.
    ◦ It checks the logic for all 5 tokens in **one single calculation**.
    ◦ **Time cost:** 1 full "Memory Trip."

Because the words are already there, the Senior model can run the math for **all 5 positions simultaneously** in one single GPU cycle. It doesn't have to wait for Word 2 to be "done" to check Word 3, because the Junior model already gave it a "draft" Word 2 to use as input.

[](data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw==)

**Key Benefits**

- **Significant Speedup**: It typically accelerates text generation by **2x to 3x**. In structured tasks like coding, speedups can reach up to **6x**.
- **Identical Quality**: Because the large model has the final say on every token, the final output is statistically identical to what the large model would have produced on its own. It is a "lossless" acceleration.
- **Efficiency**: It reduces the number of expensive passes the large model must make, lowering latency for interactive applications like chatbots and code assistants.

**Common Variations**

- **Self-Speculative Decoding**: Uses a portion of the large model (e.g., its early layers) as the "drafter" instead of a separate smaller model.
- **Medusa/EAGLE**: Attaches specialized, lightweight "heads" to the existing model to predict multiple tokens at once.Instead of a second model, the Senior model has 4 "extra heads" (tiny 2-layer MLP networks) attached to its top layer. Each head predicts a different future token ($t+1, t+2$, etc.). **Benefit:** Zero extra VRAM for a second model.

In Medusa, we attach 4 different "Heads" to that **exact same** hidden state:

- **Head 1:** Trained only to predict the **+1** token (e.g., "cat").
- **Head 2:** Trained only to predict the **+2** token (e.g., "sat").
- **Head 3:** Trained only to predict the **+3** token (e.g., "on").
- **Head 4:** Trained only to predict the **+4** token (e.g., "the").

Because the heads are guessing independently, they can be wrong. Head 1 might guess "cat" while Head 2 guesses "is." These two don't make sense together ("The cat is...").

To solve this, Medusa doesn't just make **one** guess per head. It makes **multiple** (Top-K) guesses:

- **Head 1:** ["cat", "dog", "small"]
- **Head 2:** ["sat", "is", "ran"]

The system then builds a **"Tree of Possibilities"**—every combination of these guesses. It then uses **Tree Attention** to verify all these paths in a single parallel pass of the Senior model.

- **N-gram/Prompt Lookup**: A model-agnostic approach that looks for repetitive patterns in the current conversation to guess future tokens without using a second model.

- **Lookahead Decoding:** This uses no second model and no extra heads. It treats the model’s own **Hidden States** as a search space, looking for patterns it has already generated to "look ahead" and guess the next few words.
    - **Speculative Decoding** uses a **Brain** (Junior Model) to guess.
    - **Lookahead Decoding** uses a **Dictionary** (N-Gram Cache).
    
    This is where the math gets really clever. You are right to be confused: if an LLM normally needs Word 1 to know Word 2, how can **Lookahead Decoding** just "guess" a whole block of 5 words at once without a second model?
    
    The secret is that it doesn't try to be right immediately. It uses a mathematical technique called **Jacobi Iteration** (or Fixed-Point Iteration) to "converge" on the answer.
    
    In Lookahead Decoding, the model **doesn't wait** for Word 3 to be final. It uses the **unverified guess** of Word 3 as if it were a real fact.
    
    - Because the math happens in parallel, the model says: *"Assuming Word 3 is 'fox', then Word 4 is 'leaps'."*
    - Simultaneously, it's also checking: *"Is Word 3 actually 'fox'?"*
    
    If the answer to the second question is **YES**, then the answer to the first question is **INSTANTLY VALID.** You just generated two tokens in the time it usually takes to do one.
    
    | **User Question** | **Technical Reality** |
    | --- | --- |
    | **How does it start?** | It "learns" from your input prompt and the first few words you type. |
    | **What if it's wrong?** | You fall back to "Normal Speed." There is **zero time penalty** for being wrong. |
    | **Is it biased?** | **No.** It is "Exact." The Senior Model's math is the final, unchangeable judge. |
- **Multi-Token Prediction (MTP):** Some 2026 models (like **DeepSeek-V4** or **Gemma-4-MTP**) are trained from birth to predict 2 or 4 tokens at a time. Speculation is "baked into" the brain of the model itself.
https://developer.nvidia.com/blog/introducing-nemotron-3-super-an-open-hybrid-mamba-transformer-moe-for-agentic-reasoning/

**MTP** is a model born with extra eyes, while **Medusa** is a model that had extra eyes surgically attached later.

- **Medusa (The Accelerator):** Its only goal is **speed**. It is a framework you "slap onto" an existing model (like Llama 3) to make it generate text faster via speculative decoding. It doesn't usually make the model smarter; it just makes it "talk" quicker.
- **MTP (The Trainer):** Its primary goal is **intelligence**. By forcing the model to predict 4 tokens at once during training, the model is forced to understand the deep structure of language and logic. In 2026, models like **DeepSeek-V3/V4** use MTP to become better at coding and math. The speedup during inference is just a "bonus."

| **Feature** | **Medusa Architecture** | **MTP Architecture (DeepSeek-style)** |
| --- | --- | --- |
| **Heads** | **Independent.** Head 1, 2, and 3 all look at the same "past" and guess different distances ahead. | **Sequential.** Head 1 predicts $t+2$, and that "thought" is passed into Head 2 to predict $t+3$. |
| **Logic** | "Parallel Guessing." | "Recursive Planning." |
| **Verification** | Uses **Tree Attention** to check many paths. | Usually checks a **Single Path** (the most likely one). |

If the smaller model is too slow, it adds overhead; if it is too inaccurate, the larger model spends all its time fixing mistakes.

### How to choose Senior and Junior Model?

**Tokenizer Compatibility**

- **Identical Vocabulary**: The draft and target models **must share the exact same tokenizer**. If they don't, the tokens produced by the draft model won't be interpretable by the target model during the verification pass, making the technique impossible.

**Size Ratio and Parameter Count**

- **The 10x Rule**: Ideally, the draft model should have at least **10x to 100x fewer parameters** than the target model.
- **Drafting Speed**: A draft model that is only 2x smaller might not be fast enough to "pay for itself" in speed gains once you add the verification overhead.

**Domain-Specific Performance**

- **Task Matching**: If your target model is fine-tuned for a specific task (like coding or legal analysis), your draft model should also be specialized for that domain.

| **Feature** | **Speculative Decoding** | **Speculative Prefill** |
| --- | --- | --- |
| **Phase** | **Decoding** (Outputting words). | **Prefill** (Reading your prompt). |
| **Goal** | Higher **Tokens Per Second**. | Lower **Time to First Token (TTFT)**. |
| **Mechanism** | Guessing the **next** word. | Pruning the **input** words. |
| **Best For** | Long, chatty responses. | Massive, document-heavy prompts. |

## **Speculative Prefill**:

A recent trend uses very small draft models from different families to compress long prompts (e.g., shrinking 128k tokens to 16k). This can reduce the time-to-first-token (TTFT) by up to **18x**.

### How Speculative Prefill works

It follows a "Draft and Verify" logic, but for your input prompt instead of the output:

1. **The Draft:** A tiny model (like your **Gemma-4-E2B**) quickly reads your whole prompt.
2. **The Scoring:** Because the tiny model is fast, it calculates which tokens are "semantically heavy" based on its own internal attention scores.
3. **The Pruning:** It picks the top % (e.g., the most important 50% of tokens) and sends those to the **Senior Model** (the 31B or 70B model).
4. **The Parallel Processing:** The Senior model only does the heavy math on the "important" tokens. It treats the rest as "low-resolution" context.

## **Reasoning-Level Collaboration**:  Speculative thinking

In "Speculative Thinking," a small model from one family (like [**Qwen**](https://openreview.net/forum?id=4Ns18bSoHo)) might follow a specific structural pattern (e.g., using "wait" before reasoning) that helps a larger, smarter model from another family (like Phi-4) skip ahead to the next logical step.

Speculative Thinking focuses on guessing the next *thought*. It is the "Reasoning-Level" evolution of speculation.

Unlike token-level speculation, which checks every word, Speculative Thinking uses **Structural Delimiters** (checkpoints).

1. **Drafting:** Your tiny model (e.g., **Gemma-4-E2B**) starts writing the reasoning: *"First, we need to find the radius..."* 2. **The Trigger:** The Junior model hits a trigger token like **`wait`**, **`,`**, or a newline. This is a signal that says, *"I've finished one logic jump."*
2. **The Delegation:** The **Senior Model** only wakes up at these checkpoints. It looks at the *entire reasoning step* and asks: *"Is this logic sound?"*
3. **Acceptance:** If the Senior says "Yes," it doesn't just accept 5 tokens—it accepts the **entire 100-token paragraph of reasoning** in a single pass.

You aren't restricted to the same model family anymore! This allows you to pick the best "Reasoning" Junior model and the best "Writing" Senior model.

| **Step** | **Action** |
| --- | --- |
| **Detection** | The Senior model detects a logic mismatch at a "Decision Point" (e.g., after a `wait` or `\n\n` token). |
| **Truncation** | All subsequent "drafted" thoughts are purged from the KV Cache to prevent "Logic Poisoning." |
| **Injection** | The Senior model's own verified thought is pasted into the chat history. |
| **Resumption** | The Junior model is given the Senior's corrected thought and told: "Okay, I fixed your math. Now keep going from here." |

## **Heterogeneous Hardware stacks**:

 If you have a specific small model already optimized for a piece of hardware (like a [**mobile chip**](https://www.youtube.com/watch?v=CEBhBTbn1BI)), you might use it to draft for a massive cloud-based target model.

CPUs, GPUs, NPUs, and TPUs—all working on the same task simultaneously.

This is the physical hardware. Instead of one big chip, your system (or a server) has:

- **The CPU (The Manager):** Handles the logic, file systems, and the "Wait" triggers.
- **The GPU (The Heavy Lifter):** Does the massive matrix math for your **Senior Model**.
- **The NPU/TPU (The Speedster):** A tiny, ultra-low-power chip designed *only* for AI. In 2026, your laptop's NPU is perfect for running the **Junior Model** (E2B) because it doesn't steal any VRAM or power from the main GPU.

This is the "Glue" (like **NVLink 5.0** or **Ultra Ethernet**). It allows a Junior model on the NPU to talk to a Senior model on the GPU with almost zero latency. Without a fast stack interconnect, 

This is where tools like **SGLang**, **oneAPI**, or **vLLM** come in. They allow you to write one piece of JS/Python code that says *"Run the Draft on the NPU and the Verify on the GPU."* The software handles the "Hardware Heterogeneity" so you don't have to manually code for two different chips.

The ultimate version of this is **Speculative Disaggregation**. This is a 2026 trend where the "Junior" model lives in the cloud (on a cheap server) and the "Senior" model lives on your local 18GB machine. They act like one single brain connected by a high-speed fiber stack.

[Medium](data:image/png;base64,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)

###