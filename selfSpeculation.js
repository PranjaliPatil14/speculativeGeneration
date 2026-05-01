import { getLlama, LlamaChatSession } from "node-llama-cpp";
import path from "path";
const llama = await getLlama();

const model = await llama.loadModel({
   modelPath: path.join(process.cwd(), "../models", "llama-3.1-8b.gguf")
});

const context = await model.createContext();
const session = new LlamaChatSession({
    contextSequence: context.getSequence(),
    // SELF-SPECULATIVE SETTINGS:
    // This tells the engine to use n-gram patterns instead of a second model
    speculativeType: "ngram-map", 
    maxDraftTokens: 16
});

const startTime = Date.now();
    let tokenCount = 0;
// Test with repetitive text (Code or JSON) to see the speedup!
const response = await session.prompt("Explain the concept of black holes to a five-year-old in 200 words.", {
    onToken: () => { tokenCount++; }
});
 const endTime = Date.now();
    const duration = (endTime - startTime) / 1000;
    
    console.log(`\nResult: ${tokenCount} tokens in ${duration.toFixed(2)}s`);
    console.log(`Speed: ${(tokenCount / duration).toFixed(2)} tokens/sec`);