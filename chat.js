import readLine from 'node:readline/promises';
import Groq from "groq-sdk";
import { vectorStore } from './index.js';

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });


export async function chat() {

    const rl = readLine.createInterface({
        input: process.stdin,
        output: process.stdout,
    });

    while(true) {
        const question = await rl.question('You: ');
        if(question === '/bye') {
            break;
        }

         //retrival
        const relevantChunks = await vectorStore.similaritySearch(question, 3);
        const relevant = relevantChunks.map((chunk) => chunk.pageContent).join('\n\n');

        const SYSTEM_PROMPT = `You are an assistant for question-answering tasks. Use the following relevant pieces of retrieved context to answer the question. If you don't know the answer, say I don't know.`;

        const userQuery = `
            Question : ${question}
            Relevant Context : ${relevant}
            Answer: 
        `;

        const completion = await groq.chat.completions.create({
            messages: [
            {
                role: "system",
                content: SYSTEM_PROMPT,
            },
            {
                role: "user",
                content: userQuery,
            },
            ],
            model: "openai/gpt-oss-20b",
        });

        console.log(`Assistant: ${completion.choices[0].message.content}`);
    }




  rl.close();
}

chat(); 