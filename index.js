import { getLlama, LlamaChatSession } from "node-llama-cpp";
import path from "path";

const llama = await getLlama();

// 1. Load the Senior Model
const seniorModel = await llama.loadModel({
    modelPath: path.join(process.cwd(), "../models", "llama-3.1-8b.gguf")
});

// 2. Load the Junior (Draft) Model
const juniorModel = await llama.loadModel({
    modelPath: path.join(process.cwd(), "../models", "llama-3.2-1b.gguf")
});

async function runTest(useSpeculation) {
    const context = await seniorModel.createContext();
    const session = new LlamaChatSession({
        contextSequence: context.getSequence(),
        // This is where the magic happens:
        draftModel: useSpeculation ? juniorModel : undefined 
    });

    const prompt = "Explain the concept of black holes to a five-year-old in 200 words.";
    
    console.log(`\n--- Running Test: ${useSpeculation ? "WITH Speculation" : "WITHOUT Speculation"} ---`);
    
    const startTime = Date.now();
    let tokenCount = 0;

    const response = await session.prompt(prompt, {
        onToken: () => { tokenCount++; }
    });

    const endTime = Date.now();
    const duration = (endTime - startTime) / 1000;
    
    console.log(`\nResult: ${tokenCount} tokens in ${duration.toFixed(2)}s`);
    console.log(`Speed: ${(tokenCount / duration).toFixed(2)} tokens/sec`);
}

// Start the race
await runTest(false); // Baseline
await runTest(true);  // Speculative Race