import { getLlama } from "node-llama-cpp";
import path from "path";

const llama = await getLlama();

// 1. Load your existing Senior Model
const model = await llama.loadModel({
    modelPath: path.join(process.cwd(), "models", "llama-3.1-8b.gguf")
});

const context = await model.createContext();

// 2. Setup the session with Medusa
const session = new LlamaChatSession({
    contextSequence: context.getSequence(),
    // Instead of draftModel, we use the Medusa Head file
    medusa: {
        modelPath: path.join(process.cwd(), "models", "llama-3.1-8b-medusa-heads.gguf")
    }
});

const response = await session.prompt("Explain the theory of relativity.");