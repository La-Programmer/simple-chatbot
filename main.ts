import "dotenv/config";
import { ChatGroq } from "@langchain/groq";
import {
  START,
  END,
  MessagesAnnotation,
  StateGraph,
  MemorySaver,
  Annotation,
} from "@langchain/langgraph";
import { config, config2, config4 } from "./config";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { AIMessage, HumanMessage, SystemMessage, trimMessages } from "@langchain/core/messages";

// Incorporating ChatPromptTemplate
const promptTemplate = ChatPromptTemplate.fromMessages([
  [
    "system",
    "You are a helpful assistant. Answer all questions to the best of your ability in {language}.",
  ],
  ["placeholder", "{messages}"],
])

const trimmer = trimMessages({
  maxTokens: 10,
  strategy: "last",
  tokenCounter: (msgs) => msgs.length,
  includeSystem: true,
  allowPartial: false,
  startOn: "human",
});

const messages = [
  new SystemMessage("you're a good assistant"),
  new HumanMessage("hi! I'm bob"),
  new AIMessage("hi!"),
  new HumanMessage("I like vanilla ice cream"),
  new AIMessage("nice"),
  new HumanMessage("whats 2 + 2"),
  new AIMessage("4"),
  new HumanMessage("thanks"),
  new AIMessage("no problem!"),
  new HumanMessage("having fun?"),
  new AIMessage("yes!"),
];

const GraphAnnotation = Annotation.Root({
  ...MessagesAnnotation.spec,
  language: Annotation<string>(),
})

const llm = new ChatGroq({
    apiKey: process.env.GROQ_API_KEY,
    model: "llama-3.3-70b-versatile",
    temperature: 0.2,
  });

const callModel = async (state: typeof MessagesAnnotation.State) => {
  const prompt = await promptTemplate.invoke(state);
  const response = await llm.invoke(prompt);
  return { messages: response };
}

const callModel2 = async (state: typeof GraphAnnotation.State) => {
  const trimmedMessage = await trimmer.invoke(state.messages);
  const prompt = await promptTemplate.invoke({
    messages: trimmedMessage,
    language: state.language,
  });
  const response = await llm.invoke(prompt);
  return { messages: [response] };
}

const workFlow = new StateGraph(MessagesAnnotation).addNode("model", callModel)
  .addEdge(START, "model")
  .addEdge("model", END)

const workFlow2 = new StateGraph(GraphAnnotation)
  .addNode("model", callModel2)
  .addEdge(START, "model")
  .addEdge("model", END);


const memory = new MemorySaver();
const app = workFlow.compile({ checkpointer: memory });
const app2 = workFlow2.compile({ checkpointer: memory });

const input = [
  {
    role: "user",
    content: "Hi! I'm Justin.",
  },
];

const input2 = [
  {
    role: "user",
    content: "What's my name.",
  },
];

const input6 = {
  messages: [
    {
      role: "user",
      content: "Hi I'm Justin",
    },
  ],
  language: "Spanish"
};

const input7 = {
  messages: [...messages, new HumanMessage("What is my name?")],
  language: "English",
};

const input8 = {
  messages: [
    {
      role: "user",
      content: "What is my name?",
    },
  ],
};

async function main() {
  const output = await app2.invoke(input6, config4);
  console.log(output.messages[output.messages.length - 1]);

  const output2 = await app2.invoke(input7, config4);
  console.log(output2.messages[output2.messages.length - 1]);

  // const output4 = await app.invoke({ messages: input2 }, config);
  // console.log(output4.messages[output4.messages.length - 1]);

  // console.log(output4.messages);
}

main().catch(console.error);
