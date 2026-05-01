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

const context = await seniorModel.createContext();
const session = new LlamaChatSession({
    contextSequence: context.getSequence(),
    // SELF-SPECULATIVE SETTINGS:
    // This tells the engine to use n-gram patterns instead of a second model
    speculativeType: "ngram-map", 
    maxDraftTokens: 16
});

const hugePrompt = "Explain the concept of black holes to a five-year-old in 200 words. " ;


const scoutResponse = await juniorModel.prompt(
    `Summarize this context into a dense set of technical instructions for a 31B model: ${hugePrompt}`,
    { maxTokens: 512 } // Keep the "summary" small
);

// 2. Senior Verifier takes the 'scouted' instructions
// This prefills much faster because the prompt is 90% smaller.
const result = await session.prompt(scoutResponse);
    

