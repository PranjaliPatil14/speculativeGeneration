import { getLlama } from "node-llama-cpp";

const llama = await getLlama();
const model = await llama.loadModel({ modelPath: "models/gemma-4-31b.gguf" });

async function runDisaggregatedSpeculativeRace(hugePrompt) {
    // --- PHASE 1: PREFILL (DISAGGREGATED) ---
    // This context has NO speculation (it's just reading)
    const prefillContext = await model.createContext({ 
        batchSize: 2048, 
        contextSize: 8192 
    });
    
    console.log("Reading huge prompt at max bandwidth...");
    await prefillContext.prefill(hugePrompt); // Process the "Read" pass
    
    // Save the brain state
    const state = await prefillContext.getState();
    await prefillContext.dispose(); // Free up memory for the decoder

    // --- PHASE 2: DECODE (WITH SELF-SPECULATION) ---
    // This context is optimized for output and uses "Lookahead" (Self-Spec)
    const decodeContext = await model.createContext({ 
        batchSize: 1, 
        contextSize: 8192,
        // SELF-SPECULATION SETTINGS (2026 API):
        // We use N-Gram Lookup which requires 0 extra VRAM
        speculativeType: "ngram-map", 
        maxDraftTokens: 8
    });

    await decodeContext.setState(state); // Inject the "Reading" into the "Talker"

    console.log("\nGenerating with Self-Speculation...");
    const session = new LlamaChatSession({ contextSequence: decodeContext.getSequence() });
    
    await session.prompt("Now, analyze the code from above.", {
        onToken: (token) => process.stdout.write(token)
    });
}