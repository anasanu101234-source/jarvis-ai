
/* =====================================================
   JARVIS BRAIN V3
   Seven integrated experimental intelligence modules
   No Cloudflare, no external AI API.
   ===================================================== */

const $ = selector => document.querySelector(selector);

const DB = {
  memories: 'jarvis_memories',
  history: 'jarvis_history',
  language: 'jarvis_language',
  knowledge: 'jarvis_knowledge',
  experiences: 'jarvis_experiences',
  network: 'jarvis_network',
  improvements: 'jarvis_improvements'
};

function read(key, fallback) {
  try {
    const value = JSON.parse(localStorage.getItem(key));
    return value ?? fallback;
  } catch {
    return fallback;
  }
}

function write(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch (error) {
    console.error('Jarvis storage error:', error);
    return false;
  }
}

let memories = read(DB.memories, []);
let history = read(DB.history, []);
let experiences = read(DB.experiences, []);
let improvements = read(DB.improvements, []);

/* =====================================================
   STAGE 1 — NEURAL FOUNDATION
   A small trainable neural network for intent patterns.
   ===================================================== */

const INPUTS = 64;
const HIDDEN = 16;

const INTENTS = [
  'greeting',
  'identity',
  'memory',
  'reasoning',
  'learning',
  'help',
  'question'
];

function randomWeight() {
  return (Math.random() - 0.5) * 0.2;
}

function newNetwork() {
  return {
    w1: Array.from({length: HIDDEN}, () =>
      Array.from({length: INPUTS}, randomWeight)),
    b1: Array(HIDDEN).fill(0),
    w2: Array.from({length: INTENTS.length}, () =>
      Array.from({length: HIDDEN}, randomWeight)),
    b2: Array(INTENTS.length).fill(0),
    training: 0
  };
}

let network = read(DB.network, null) || newNetwork();

function tokenize(text) {
  return String(text).toLowerCase()
    .match(/[a-z0-9']+/g) || [];
}

function hash(word) {
  let h = 2166136261;

  for (let i = 0; i < word.length; i++) {
    h ^= word.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }

  return (h >>> 0) % INPUTS;
}

function vectorize(text) {
  const vector = Array(INPUTS).fill(0);

  tokenize(text).forEach(word => {
    vector[hash(word)]++;
  });

  const magnitude = Math.sqrt(
    vector.reduce((sum, value) => sum + value * value, 0)
  ) || 1;

  return vector.map(value => value / magnitude);
}

function softmax(values) {
  const max = Math.max(...values);
  const exp = values.map(value => Math.exp(value - max));
  const total = exp.reduce((a, b) => a + b, 0);

  return exp.map(value => value / total);
}

function predictIntent(text) {
  const input = vectorize(text);

  const hidden = network.w1.map((weights, i) => {
    let total = network.b1[i];

    weights.forEach((weight, j) => {
      total += weight * input[j];
    });

    return Math.tanh(total);
  });

  const output = network.w2.map((weights, i) => {
    let total = network.b2[i];

    weights.forEach((weight, j) => {
      total += weight * hidden[j];
    });

    return total;
  });

  const probabilities = softmax(output);
  const index = probabilities.indexOf(Math.max(...probabilities));

  return {
    intent: INTENTS[index],
    confidence: probabilities[index],
    input,
    hidden,
    probabilities
  };
}

function trainNetwork(text, label) {
  const target = INTENTS.indexOf(label);
  if (target < 0) return;

  const prediction = predictIntent(text);
  const error = prediction.probabilities.map((p, i) =>
    p - (i === target ? 1 : 0)
  );

  const hiddenError = Array(HIDDEN).fill(0);
  const rate = 0.025;

  for (let i = 0; i < INTENTS.length; i++) {
    for (let j = 0; j < HIDDEN; j++) {
      hiddenError[j] += error[i] * network.w2[i][j];
      network.w2[i][j] -= rate * error[i] * prediction.hidden[j];
    }

    network.b2[i] -= rate * error[i];
  }

  for (let j = 0; j < HIDDEN; j++) {
    const gradient = hiddenError[j] *
      (1 - prediction.hidden[j] ** 2);

    for (let k = 0; k < INPUTS; k++) {
      network.w1[j][k] -= rate * gradient * prediction.input[k];
    }

    network.b1[j] -= rate * gradient;
  }

  network.training++;
  write(DB.network, network);
}

// Initial training examples.
const trainingExamples = {
  greeting: ['hello', 'hi', 'hey', 'good morning'],
  identity: ['who are you', 'what is your name'],
  memory: ['what do you remember', 'show my memories'],
  reasoning: ['help me solve a problem', 'analyze this problem'],
  learning: ['teach yourself', 'learn something new'],
  help: ['help me', 'what can you do'],
  question: ['explain artificial intelligence', 'how does a computer work']
};

if (network.training === 0) {
  Object.entries(trainingExamples).forEach(([label, phrases]) => {
    phrases.forEach(phrase => trainNetwork(phrase, label));
  });
}

/* =====================================================
   STAGE 2 — LANGUAGE EXPERIENCE
   Learns vocabulary and word associations.
   ===================================================== */

let language = read(DB.language, {
  vocabulary: {},
  associations: {},
  sentences: [],
  corrections: []
});

function learnLanguage(text) {
  const words = tokenize(text);

  words.forEach((word, index) => {
    language.vocabulary[word] =
      (language.vocabulary[word] || 0) + 1;

    if (!language.associations[word]) {
      language.associations[word] = {};
    }

    words.forEach((other, otherIndex) => {
      if (word === other || Math.abs(index - otherIndex) > 4) {
        return;
      }

      const connections = language.associations[word];

      connections[other] = (connections[other] || 0) + 1;
    });
  });

  if (text.trim() && !language.sentences.includes(text)) {
    language.sentences.push(text);
    language.sentences = language.sentences.slice(-500);
  }

  write(DB.language, language);
}

function languageStatus() {
  return {
    vocabulary: Object.keys(language.vocabulary).length,
    associations: Object.keys(language.associations).length,
    sentences: language.sentences.length,
    corrections: language.corrections.length
  };
}

function findLanguageExamples(query) {
  const queryWords = new Set(tokenize(query));

  return language.sentences
    .map(sentence => ({
      sentence,
      score: tokenize(sentence)
        .filter(word => queryWords.has(word)).length
    }))
    .filter(item => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);
}

/* =====================================================
   STAGE 3 — KNOWLEDGE GRAPH
   Stores facts as subject, relation and object.
   ===================================================== */

let knowledge = read(DB.knowledge, {
  facts: []
});

function learnFact(subject, relation, object) {
  subject = subject.trim().toLowerCase();
  relation = relation.trim().toLowerCase();
  object = object.trim().toLowerCase();

  if (!subject || !relation || !object) {
    return 'All three fact fields are required.';
  }

  const duplicate = knowledge.facts.some(f =>
    f.subject === subject &&
    f.relation === relation &&
    f.object === object
  );

  if (duplicate) return 'I already have that fact.';

  const conflict = knowledge.facts.filter(f =>
    f.subject === subject &&
    f.relation === relation &&
    f.object !== object
  );

  knowledge.facts.push({
    subject,
    relation,
    object,
    time: new Date().toISOString()
  });

  knowledge.facts = knowledge.facts.slice(-2000);
  write(DB.knowledge, knowledge);

  if (conflict.length) {
    return 'Fact saved, but possible contradiction found. Check the other stored facts.';
  }

  return 'Fact added to my knowledge graph.';
}

function factsAbout(concept) {
  const name = concept.trim().toLowerCase();

  return knowledge.facts.filter(f =>
    f.subject === name || f.object === name
  );
}

function findKnowledgePath(start, destination) {
  start = start.toLowerCase().trim();
  destination = destination.toLowerCase().trim();

  const queue = [[start]];
  const visited = new Set([start]);

  while (queue.length) {
    const path = queue.shift();
    const current = path[path.length - 1];

    if (current === destination) return path;
    if (path.length >= 6) continue;

    const nextFacts = knowledge.facts.filter(
      f => f.subject === current
    );

    for (const fact of nextFacts) {
      if (visited.has(fact.object)) continue;

      visited.add(fact.object);
      queue.push([...path, fact.object]);
    }
  }

  return null;
}

function explainPath(path) {
  if (!path) return 'No connection found in my stored knowledge.';

  const lines = [];

  for (let i = 0; i < path.length - 1; i++) {
    const fact = knowledge.facts.find(f =>
      f.subject === path[i] &&
      f.object === path[i + 1]
    );

    if (fact) {
      lines.push(
        fact.subject + ' --[' + fact.relation + ']--> ' + fact.object
      );
    }
  }

  return lines.join('\n') || 'No connection found.';
}

/* =====================================================
   STAGE 4 — REASONING AND PLANNING
   Creates explicit problem-solving steps.
   ===================================================== */

function reason(problem) {
  const related = [];

  tokenize(problem).forEach(word => {
    factsAbout(word).forEach(fact => related.push(fact));
  });

  const unique = [...new Set(related)];

  return [
    'REASONING REPORT',
    '',
    'Problem: ' + problem,
    '',
    'Step 1 — Identify the problem.',
    'Step 2 — Retrieve relevant stored information.',
    'Step 3 — Compare available facts.',
    'Step 4 — Identify missing information.',
    'Step 5 — Form a provisional conclusion.',
    '',
    'Relevant knowledge:',
    unique.length
      ? unique.map(f =>
          f.subject + ' ' + f.relation + ' ' + f.object
        ).join('\n')
      : 'No matching facts were found.',
    '',
    'Conclusion: This is a structured analysis, not a verified answer.'
  ].join('\n');
}

function makePlan(goal) {
  return [
    'GOAL: ' + goal,
    '',
    '1. Define the desired result.',
    '2. Identify available resources.',
    '3. Divide the goal into smaller tasks.',
    '4. Work on the highest-priority task.',
    '5. Check whether the result meets the goal.',
    '6. Revise the plan if the result fails.',
    '',
    'This is a suggested plan, not an executed task.'
  ].join('\n');
}

/* =====================================================
   STAGE 5 — CONTINUOUS LEARNING
   Learns language patterns from conversations.
   Explicit teaching is required for trusted facts.
   ===================================================== */

function recordExperience(userText, answer) {
  experiences.push({
    input: userText,
    output: answer,
    time: new Date().toISOString()
  });

  experiences = experiences.slice(-500);
  write(DB.experiences, experiences);

  // Automatically learns word patterns, not factual truth.
  learnLanguage(userText);
}

function teachExample(text, label) {
  if (!INTENTS.includes(label)) {
    return 'Unknown category. Available categories: ' + INTENTS.join(', ');
  }

  trainNetwork(text, label);

  return 'Training example processed for category: ' + label;
}

function addCorrection(text) {
  language.corrections.push({
    correction: text,
    time: new Date().toISOString()
  });

  language.corrections = language.corrections.slice(-200);
  write(DB.language, language);

  return 'Correction stored. It is not automatically treated as verified knowledge.';
}

/* =====================================================
   STAGE 6 — CODING MODULE
   Produces starter code templates.
   Does not execute arbitrary generated code.
   ===================================================== */

function generateCode(request) {
  const q = request.toLowerCase();

  if (q.includes('html') || q.includes('website')) {
    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>My Project</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      margin: 40px;
    }
  </style>
</head>
<body>
  <h1>My Project</h1>
  <p>Describe your website here.</p>
  <script>
    console.log("Project started");
  <\/script>
</body>
</html>`;
  }

  if (q.includes('javascript') || q.includes('js')) {
    return `// JavaScript starter code

function main() {
  // Break your task into smaller steps.
  console.log("Program started");
}

main();`;
  }

  if (q.includes('python')) {
    return `# Python starter code

def main():
    # Break your task into smaller steps.
    print("Program started")

if __name__ == "__main__":
    main()`;
  }

  return 'I have not learned to generate that kind of program yet. Try requesting an HTML, JavaScript or Python starter template.';
}

/* =====================================================
   STAGE 7 — SELF-EVALUATION
   Tracks unknown questions and suggests improvements.
   Does not rewrite its own source code.
   ===================================================== */

function evaluatePerformance(input, answer) {
  const prediction = predictIntent(input);

  if (prediction.confidence < 0.35) {
    improvements.push({
      problem: input,
      reason: 'Low intent recognition confidence',
      time: new Date().toISOString()
    });

    improvements = improvements.slice(-200);
    write(DB.improvements, improvements);
  }

  return prediction;
}

function selfReport() {
  const lang = languageStatus();

  return [
    'JARVIS SELF-EVALUATION',
    '',
    'Neural training updates: ' + network.training,
    'Vocabulary entries: ' + lang.vocabulary,
    'Word associations: ' + lang.associations,
    'Learned sentences: ' + lang.sentences,
    'Stored knowledge facts: ' + knowledge.facts.length,
    'Memories: ' + memories.length,
    'Conversation experiences: ' + experiences.length,
    'Improvement opportunities: ' + improvements.length,
    '',
    'I can track weaknesses and suggest improvements.',
    'I cannot autonomously rewrite or safely upgrade my own source code.'
  ].join('\n');
}

/* =====================================================
   MEMORY SYSTEM
   ===================================================== */

function remember(text) {
  memories.unshift({
    text,
    time: new Date().toISOString()
  });

  memories = memories.slice(0, 500);
  write(DB.memories, memories);
  renderMemories();
}

function recall(query) {
  const words = tokenize(query);

  return memories
    .map(memory => {
      const text = typeof memory === 'string'
        ? memory
        : memory.text;

      const score = words.filter(word =>
        text.toLowerCase().includes(word)
      ).length;

      return {text, score};
    })
    .filter(item => item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);
}

function renderMemories() {
  if (!$('#count') || !$('#memories')) return;

  $('#count').textContent = memories.length + ' notes';
  $('#memories').innerHTML = '';

  memories.forEach((memory, index) => {
    const text = typeof memory === 'string'
      ? memory
      : memory.text;

    const div = document.createElement('div');
    div.className = 'note';
    div.textContent = text;

    const button = document.createElement('button');
    button.textContent = '×';

    button.onclick = () => {
      memories.splice(index, 1);
      write(DB.memories, memories);
      renderMemories();
    };

    div.append(button);
    $('#memories').append(div);
  });
}

/* =====================================================
   CENTRAL BRAIN — ONE MESSAGE HANDLER
   ===================================================== */

function brainResponse(input) {
  const text = input.trim();
  const lower = text.toLowerCase();

  if (!text) return 'Give me something to think about.';

  // Memory commands
  if (/^(remember that|learn that)\s+/i.test(text)) {
    const fact = text.replace(/^(remember that|learn that)\s+/i, '');
    remember(fact);
    return 'Saved in long-term memory: ' + fact;
  }

  if (lower === 'what do you remember' ||
      lower === 'show my memories') {
    return memories.length
      ? memories.map((m, i) =>
          (i + 1) + '. ' + (typeof m === 'string' ? m : m.text)
        ).join('\n')
      : 'My memory is empty.';
  }

  if (lower === 'forget everything') {
    memories = [];
    experiences = [];
    write(DB.memories, memories);
    write(DB.experiences, experiences);
    renderMemories();
    return 'Memories and conversation experiences cleared.';
  }

  // Stage 2 commands
  if (lower.startsWith('teach language:')) {
    const lesson = text.slice(15).trim();
    learnLanguage(lesson);
    return 'Language example learned.';
  }

  if (lower.startsWith('find language:')) {
    const query = text.slice(14).trim();
    const results = findLanguageExamples(query);

    return results.length
      ? results.map(x => x.sentence).join('\n')
      : 'No matching language examples found.';
  }

  if (lower === 'language status') {
    return JSON.stringify(languageStatus(), null, 2);
  }

  if (lower.startsWith('correct yourself:')) {
    const correction = text.slice(17).trim();
    return addCorrection(correction);
  }

  if (lower.startsWith('teach example:')) {
    const parts = text.slice(14).split('|');

    if (parts.length !== 2) {
      return 'Format: teach example: hello there | greeting';
    }

    return teachExample(parts[0].trim(), parts[1].trim());
  }

  // Stage 3 commands
  if (lower.startsWith('learn fact:')) {
    const parts = text.slice(11).split('|');

    if (parts.length !== 3) {
      return 'Format: learn fact: Earth | orbits | Sun';
    }

    return learnFact(parts[0], parts[1], parts[2]);
  }

  if (lower.startsWith('knowledge about:')) {
    const concept = text.slice(16).trim();
    const results = factsAbout(concept);

    return results.length
      ? results.map(f =>
          f.subject + ' --[' + f.relation + ']--> ' + f.object
        ).join('\n')
      : 'No stored facts about that concept.';
  }

  if (lower.startsWith('connect:')) {
    const parts = text.slice(8).split('|');

    if (parts.length !== 2) {
      return 'Format: connect: Earth | Sun';
    }

    return explainPath(findKnowledgePath(parts[0], parts[1]));
  }

  if (lower === 'knowledge status') {
    return 'Stored facts: ' + knowledge.facts.length;
  }

  // Stage 4 commands
  if (lower.startsWith('reason:')) {
    return reason(text.slice(7).trim());
  }

  if (lower.startsWith('plan:')) {
    return makePlan(text.slice(5).trim());
  }

  // Stage 6 commands
  if (lower.startsWith('code:')) {
    return generateCode(text.slice(5).trim());
  }

  // Stage 7 command
  if (lower === 'self report' || lower === 'brain status') {
    return selfReport();
  }

  // Basic conversation
  if (/^(hi|hello|hey)\b/.test(lower)) {
    return 'Hello. I am Jarvis. My local learning systems are active.';
  }

  if (lower.includes('who are you')) {
    return 'I am Jarvis, an experimental JavaScript learning system.';
  }

  if (lower.includes('how are you')) {
    return 'My systems are running. What would you like me to investigate?';
  }

  if (lower.includes('help')) {
    return [
      'JARVIS COMMANDS',
      'remember that [information]',
      'teach language: [sentence]',
      'teach example: [phrase] | [category]',
      'correct yourself: [correction]',
      'learn fact: [subject] | [relation] | [object]',
      'knowledge about: [concept]',
      'connect: [concept] | [concept]',
      'reason: [problem]',
      'plan: [goal]',
      'code: [website/javascript/python request]',
      'language status',
      'knowledge status',
      'self report'
    ].join('\n');
  }

  if (/^[0-9+\-*/().\s]+$/.test(text)) {
    try {
      const result = Function('"use strict"; return (' + text + ')')();

      if (typeof result === 'number' && Number.isFinite(result)) {
        return 'Calculation result: ' + result;
      }
    } catch {}
  }

  // Recall relevant memories
  const saved = recall(text);

  if (saved.length) {
    return 'I found related memories:\n' +
      saved.map(item => item.text).join('\n');
  }

  // Use the neural classifier
  const prediction = predictIntent(text);

  if (prediction.confidence > 0.40) {
    if (prediction.intent === 'identity') {
      return 'I am Jarvis, your experimental local AI project.';
    }

    if (prediction.intent === 'memory') {
      return 'I have ' + memories.length + ' saved memories.';
    }

    if (prediction.intent === 'reasoning') {
      return reason(text);
    }

    if (prediction.intent === 'learning') {
      return 'You can teach me using remember that, teach language, or learn fact.';
    }

    if (prediction.intent === 'help') {
      return 'Ask me for help, or type "help" to see my commands.';
    }

    if (prediction.intent === 'greeting') {
      return 'Hello. What shall we work on?';
    }
  }

  return 'I do not yet know how to answer that. I recorded this as an area where I need improvement. You can teach me using "teach language:" or "learn fact:".';
}

/* =====================================================
   INTERFACE CONNECTION
   ===================================================== */

function addMessage(role, text) {
  if (!$('#chat')) return;

  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;

  $('#chat').append(div);
  $('#chat').scrollTop = $('#chat').scrollHeight;
}

if ($('#state')) {
  $('#state').textContent = 'LOCAL BRAIN ACTIVE';
  $('#state').style.color = '#7be0b5';
}

$('#settings')?.addEventListener('submit', event => {
  event.preventDefault();
  alert('Jarvis runs locally. No Cloudflare Worker is required.');
});

$('#memform')?.addEventListener('submit', event => {
  event.preventDefault();

  const input = $('#memory')?.value.trim();
  if (!input) return;

  remember(input);
  $('#memory').value = '';
});

$('#form')?.addEventListener('submit', event => {
  event.preventDefault();

  const input = $('#message')?.value.trim();
  if (!input) return;

  $('#message').value = '';
  addMessage('user', input);

  const answer = brainResponse(input);

  addMessage('ai', answer);

  history.push(
    {role: 'user', content: input},
    {role: 'assistant', content: answer}
  );

  history = history.slice(-100);
  write(DB.history, history);

  recordExperience(input, answer);
  evaluatePerformance(input, answer);
});

$('#reflect')?.addEventListener('click', () => {
  if ($('#reflection')) {
    $('#reflection').textContent = selfReport();
  }
});

$('#codeform')?.addEventListener('submit', event => {
  event.preventDefault();

  const request = $('#codereq')?.value.trim();
  if (!request || !$('#codeout')) return;

  $('#codeout').textContent = generateCode(request);
});

$('#clear')?.addEventListener('click', () => {
  if ($('#chat')) $('#chat').innerHTML = '';

  history = [];
  write(DB.history, history);
});

renderMemories();

console.log('JARVIS BRAIN V3: ALL SEVEN MODULES LOADED');
