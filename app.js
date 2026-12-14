
const $ = s => document.querySelector(s);

const STORAGE = {
  memories: 'jarvis_memories',
  history: 'jarvis_history',
  brain: 'jarvis_brain_v2',
  experiences: 'jarvis_experiences'
};

const load = (key, fallback) => {
  try {
    return JSON.parse(localStorage.getItem(key)) ?? fallback;
  } catch {
    return fallback;
  }
};

let memories = load(STORAGE.memories, []);
let history = load(STORAGE.history, []);
let experiences = load(STORAGE.experiences, []);

const INPUTS = 96;
const HIDDEN = 24;
const INTENTS = [
  'greeting', 'identity', 'memory', 'reasoning',
  'learning', 'help', 'question'
];

const randomWeight = () => (Math.random() - 0.5) * 0.2;

function createBrain() {
  return {
    w1: Array.from({length: HIDDEN}, () =>
      Array.from({length: INPUTS}, randomWeight)),
    b1: Array(HIDDEN).fill(0),
    w2: Array.from({length: INTENTS.length}, () =>
      Array.from({length: HIDDEN}, randomWeight)),
    b2: Array(INTENTS.length).fill(0),
    trained: 0
  };
}

let brain = load(STORAGE.brain, null) || createBrain();

function saveBrain() {
  localStorage.setItem(STORAGE.brain, JSON.stringify(brain));
}

function saveAll() {
  localStorage.setItem(STORAGE.memories, JSON.stringify(memories));
  localStorage.setItem(STORAGE.history, JSON.stringify(history.slice(-100)));
  localStorage.setItem(STORAGE.experiences, JSON.stringify(experiences.slice(-300)));
}

function hashWord(word) {
  let hash = 2166136261;
  for (let i = 0; i < word.length; i++) {
    hash ^= word.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0) % INPUTS;
}

function vectorize(text) {
  const vector = Array(INPUTS).fill(0);
  const words = text.toLowerCase().match(/[a-z0-9']+/g) || [];

  words.forEach(word => {
    vector[hashWord(word)] += 1;
  });

  const length = Math.sqrt(vector.reduce((s, x) => s + x * x, 0)) || 1;
  return vector.map(x => x / length);
}

function softmax(values) {
  const max = Math.max(...values);
  const exps = values.map(x => Math.exp(x - max));
  const total = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map(x => x / total);
}

function forward(input) {
  const hidden = brain.w1.map((weights, i) => {
    let sum = brain.b1[i];
    weights.forEach((w, j) => sum += w * input[j]);
    return Math.tanh(sum);
  });

  const output = brain.w2.map((weights, i) => {
    let sum = brain.b2[i];
    weights.forEach((w, j) => sum += w * hidden[j]);
    return sum;
  });

  return {hidden, probabilities: softmax(output)};
}

function train(text, label) {
  const target = INTENTS.indexOf(label);
  if (target < 0) return;

  const input = vectorize(text);
  const {hidden, probabilities} = forward(input);
  const error = probabilities.map((p, i) =>
    p - (i === target ? 1 : 0)
  );

  const learningRate = 0.025;
  const hiddenError = Array(HIDDEN).fill(0);

  for (let i = 0; i < INTENTS.length; i++) {
    for (let j = 0; j < HIDDEN; j++) {
      hiddenError[j] += error[i] * brain.w2[i][j];
      brain.w2[i][j] -= learningRate * error[i] * hidden[j];
    }
    brain.b2[i] -= learningRate * error[i];
  }

  for (let j = 0; j < HIDDEN; j++) {
    const gradient = hiddenError[j] * (1 - hidden[j] * hidden[j]);
    for (let k = 0; k < INPUTS; k++) {
      brain.w1[j][k] -= learningRate * gradient * input[k];
    }
    brain.b1[j] -= learningRate * gradient;
  }

  brain.trained++;
}

function predict(text) {
  const result = forward(vectorize(text)).probabilities;
  const index = result.indexOf(Math.max(...result));
  return {
    intent: INTENTS[index],
    confidence: result[index]
  };
}

// Initial examples teach the network basic language patterns.
const examples = {
  greeting: [
    'hello', 'hi jarvis', 'hey there', 'good morning',
    'good evening', 'howdy'
  ],
  identity: [
    'who are you', 'what is your name',
    'tell me about yourself', 'what are you'
  ],
  memory: [
    'what do you remember', 'show my memories',
    'what have you learned', 'recall information'
  ],
  reasoning: [
    'help me solve a problem', 'think through this',
    'explain your reasoning', 'analyze this problem'
  ],
  learning: [
    'learn something new', 'remember this fact',
    'I want to teach you', 'learn from my correction'
  ],
  help: [
    'help me', 'what can you do',
    'how do I use you', 'show commands'
  ],
  question: [
    'why is the sky blue', 'what is artificial intelligence',
    'how does a computer work', 'explain something'
  ]
};

if (brain.trained === 0) {
  for (const [intent, phrases] of Object.entries(examples)) {
    for (const phrase of phrases) train(phrase, intent);
  }
  saveBrain();
}

// Memory and experience system.
function remember(value) {
  memories.unshift({
    text: value,
    time: new Date().toISOString()
  });
  memories = memories.slice(0, 300);
  saveAll();
}

function findMemories(query) {
  const words = query.toLowerCase().match(/[a-z0-9']+/g) || [];

  return memories
    .map(m => {
      const text = typeof m === 'string' ? m : m.text;
      const target = text.toLowerCase();
      const score = words.reduce((n, word) =>
        n + (target.includes(word) ? 1 : 0), 0);
      return {text, score};
    })
    .filter(m => m.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);
}

function saveExperience(user, answer) {
  experiences.push({
    user,
    answer,
    time: new Date().toISOString()
  });
  experiences = experiences.slice(-300);
  saveAll();
}

// A transparent, step-by-step reasoning scaffold.
function reason(problem) {
  const related = findMemories(problem);

  return [
    'My current reasoning process:',
    '',
    '1. Problem: ' + problem,
    '2. Information available: ' +
      (related.length
        ? related.map(x => x.text).join('; ')
        : 'No matching saved memories.'),
    '3. Limitation: I do not have enough verified information to establish every fact.',
    '4. Next step: identify missing information and test possible explanations.'
  ].join('\n');
}

function brainResponse(input) {
  const text = input.trim();
  const lower = text.toLowerCase();

  if (!text) return 'Give me something to think about.';

  if (/^(remember that|learn that|store that)\s+/i.test(text)) {
    const fact = text.replace(/^(remember that|learn that|store that)\s+/i, '');
    remember(fact);
    return 'Saved to my long-term memory: ' + fact;
  }

  if (/^correct yourself:/i.test(text)) {
    const correction = text.replace(/^correct yourself:/i, '');
    remember('Correction: ' + correction);
    return 'Correction stored. I can retrieve it in future conversations.';
  }

  if (lower.includes('forget everything')) {
    memories = [];
    experiences = [];
    saveAll();
    return 'My saved memories and experiences have been cleared.';
  }

  if (lower.includes('show your memory') ||
      lower.includes('what do you remember')) {
    return memories.length
      ? memories.map((m, i) =>
          (i + 1) + '. ' + (typeof m === 'string' ? m : m.text)
        ).join('\n')
      : 'My long-term memory is empty.';
  }

  if (lower.includes('how much have you learned') ||
      lower.includes('brain status')) {
    return [
      'JARVIS BRAIN STATUS',
      'Training updates: ' + brain.trained,
      'Saved memories: ' + memories.length,
      'Conversation experiences: ' + experiences.length,
      'Neural network: ' + INPUTS + ' inputs, ' + HIDDEN +
        ' hidden neurons, ' + INTENTS.length + ' output classes.',
      'Mode: local learning prototype.'
    ].join('\n');
  }

  if (lower.includes('time')) {
    return 'Device time: ' + new Date().toLocaleString();
  }

  if (lower.includes('date') || lower.includes('today')) {
    return 'Today: ' + new Date().toLocaleDateString();
  }

  if (lower.includes('reason') || lower.includes('analyze') ||
      lower.includes('solve this problem')) {
    return reason(text);
  }

  const prediction = predict(text);

  if (prediction.confidence > 0.48) {
    if (prediction.intent === 'greeting')
      return 'Hello. I am Jarvis. My learning system is running locally.';

    if (prediction.intent === 'identity')
      return 'I am Jarvis, an experimental learning system built in JavaScript.';

    if (prediction.intent === 'memory')
      return memories.length
        ? 'I have ' + memories.length + ' saved memories. Ask me to show my memory.'
        : 'I have no saved memories yet.';

    if (prediction.intent === 'reasoning')
      return reason(text);

    if (prediction.intent === 'learning')
      return 'Teach me with "remember that..." or correct me with "correct yourself:...".';

    if (prediction.intent === 'help')
      return 'I can save memories, recall them, learn language patterns from examples and perform basic structured reasoning.';
  }

  const related = findMemories(text);
  if (related.length) {
    return 'I found related information in my memory:\n' +
      related.map(x => x.text).join('\n') +
      '\n\nI cannot yet reliably answer every open-ended question.';
  }

  return 'I have not learned how to respond to that yet. You can teach me a fact with "remember that..." or give me a correction. My neural network currently recognises a limited set of patterns.';
}

function add(role, text) {
  const chat = $('#chat');
  if (!chat) return;

  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.textContent = text;
  chat.append(d);
  chat.scrollTop = chat.scrollHeight;
}

function renderMem() {
  if (!$('#count') || !$('#memories')) return;

  $('#count').textContent = memories.length + ' notes';
  $('#memories').innerHTML = '';

  memories.forEach((m, i) => {
    const d = document.createElement('div');
    d.className = 'note';
    d.textContent = typeof m === 'string' ? m : m.text;

    const b = document.createElement('button');
    b.textContent = '×';
    b.onclick = () => {
      memories.splice(i, 1);
      saveAll();
      renderMem();
    };

    d.append(b);
    $('#memories').append(d);
  });
}

$('#settings')?.addEventListener('submit', e => {
  e.preventDefault();
  alert('Jarvis is running locally. No worker URL is required.');
});

if ($('#state')) {
  $('#state').textContent = 'LOCAL BRAIN ACTIVE';
  $('#state').style.color = '#7be0b5';
}

$('#worker')?.setAttribute('placeholder', 'Not required - local brain');

$('#memform')?.addEventListener('submit', e => {
  e.preventDefault();
  const value = $('#memory')?.value.trim();
  if (!value) return;
  remember(value);
  $('#memory').value = '';
  renderMem();
});

$('#form')?.addEventListener('submit', e => {
  e.preventDefault();

  const input = $('#message')?.value.trim();
  if (!input) return;

  $('#message').value = '';
  add('user', input);

  const answer = brainResponse(input);
  add('ai', answer);

  history.push(
    {role: 'user', content: input},
    {role: 'assistant', content: answer}
  );

  // Store conversation experiences, but do not assume
  // everything said in a conversation is a true fact.
  saveExperience(input, answer);

  // Learn the network's recognition of this input.
  const prediction = predict(input);
  if (prediction.confidence > 0.48) {
    train(input, prediction.intent);
    saveBrain();
  }

  saveAll();
});

$('#reflect')?.addEventListener('click', () => {
  const report = [
    'JARVIS SELF-REFLECTION',
    '',
    'Training updates: ' + brain.trained,
    'Long-term memories: ' + memories.length,
    'Conversation experiences: ' + experiences.length,
    '',
    'I can recognise patterns in text and retrieve stored information.',
    'My current reasoning is limited and I cannot verify facts independently.',
    'I need more training examples to improve.'
  ];

  if ($('#reflection')) $('#reflection').textContent = report.join('\n');
});

$('#codeform')?.addEventListener('submit', e => {
  e.preventDefault();
  if ($('#codeout')) {
    $('#codeout').textContent =
      'My coding system is not yet implemented. ' +
      'I need a code-planning, execution and testing module before I can safely write and evaluate programs.';
  }
});

$('#clear')?.addEventListener('click', () => {
  if ($('#chat')) $('#chat').innerHTML = '';
  history = [];
  localStorage.removeItem(STORAGE.history);
});

renderMem();
saveAll();


/* =====================================
   JARVIS STAGE 2: LANGUAGE INTELLIGENCE
   ===================================== */

const LanguageBrain = (() => {
  const KEY = 'jarvis_language_v2';

  let data;

  try {
    data = JSON.parse(localStorage.getItem(KEY)) || {
      vocabulary: {},
      associations: {},
      sentences: [],
      corrections: [],
      context: []
    };
  } catch {
    data = {
      vocabulary: {},
      associations: {},
      sentences: [],
      corrections: [],
      context: []
    };
  }

  const save = () =>
    localStorage.setItem(KEY, JSON.stringify(data));

  function words(text) {
    return (text.toLowerCase().match(/[a-z0-9']+/g) || [])
      .filter(w => w.length > 1);
  }

  function learnVocabulary(text) {
    const tokens = words(text);

    tokens.forEach(word => {
      if (!data.vocabulary[word]) {
        data.vocabulary[word] = {
          occurrences: 0,
          examples: []
        };
      }

      const entry = data.vocabulary[word];
      entry.occurrences++;

      if (!entry.examples.includes(text)) {
        entry.examples.push(text);
        entry.examples = entry.examples.slice(-5);
      }
    });
  }

  function learnAssociations(text) {
    const tokens = [...new Set(words(text))];

    tokens.forEach((word, index) => {
      if (!data.associations[word]) {
        data.associations[word] = {};
      }

      tokens.forEach((other, otherIndex) => {
        if (word === other || Math.abs(index - otherIndex) > 4) {
          return;
        }

        data.associations[word][other] =
          (data.associations[word][other] || 0) + 1;
      });
    });
  }

  function learnSentence(text) {
    if (!data.sentences.includes(text)) {
      data.sentences.push(text);
      data.sentences = data.sentences.slice(-500);
    }
  }

  function learn(text) {
    if (!text || !text.trim()) return;

    learnVocabulary(text);
    learnAssociations(text);
    learnSentence(text);

    data.context.push({
      text,
      time: Date.now()
    });

    data.context = data.context.slice(-30);
    save();
  }

  function correct(original, corrected) {
    data.corrections.push({
      original,
      corrected,
      time: Date.now()
    });

    data.corrections = data.corrections.slice(-200);
    learn(corrected);
    save();
  }

  function related(word) {
    const associations = data.associations[word.toLowerCase()] || {};

    return Object.entries(associations)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10)
      .map(x => x[0]);
  }

  function understand(input) {
    const tokens = words(input);

    const known = tokens.filter(
      word => !!data.vocabulary[word]
    );

    const unknown = tokens.filter(
      word => !data.vocabulary[word]
    );

    const connections = {};

    tokens.forEach(word => {
      connections[word] = related(word);
    });

    return {
      words: tokens,
      known,
      unknown,
      connections,
      learnedSentences: data.sentences.length
    };
  }

  function findExamples(input) {
    const query = new Set(words(input));

    return data.sentences
      .map(sentence => {
        const sentenceWords = words(sentence);
        const score = sentenceWords.filter(
          word => query.has(word)
        ).length;

        return { sentence, score };
      })
      .filter(item => item.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, 5);
  }

  function report() {
    return {
      vocabulary: Object.keys(data.vocabulary).length,
      associations: Object.keys(data.associations).length,
      sentences: data.sentences.length,
      corrections: data.corrections.length,
      context: data.context.length
    };
  }

  return {
    learn,
    correct,
    understand,
    findExamples,
    report
  };
})();

// Automatically learn language patterns from conversations.
// This does not mean every statement is a verified fact.

const originalBrainResponse = brainResponse;

brainResponse = function(input) {
  const text = input.trim();
  const lower = text.toLowerCase();

  if (lower.startsWith('teach language:')) {
    const lesson = text.slice('teach language:'.length).trim();
    LanguageBrain.learn(lesson);
    return 'Language lesson processed and stored.';
  }

  if (lower.startsWith('correct yourself:')) {
    const correction = text.slice('correct yourself:'.length).trim();
    LanguageBrain.correct(text, correction);
    remember('Language correction: ' + correction);
    return 'Correction processed and added to my language experience.';
  }

  if (lower === 'language status') {
    const s = LanguageBrain.report();

    return [
      'JARVIS LANGUAGE STATUS',
      'Vocabulary entries: ' + s.vocabulary,
      'Word connections: ' + s.associations,
      'Learned sentences: ' + s.sentences,
      'Corrections: ' + s.corrections,
      'Recent context entries: ' + s.context
    ].join('\n');
  }

  if (lower.startsWith('analyze language:')) {
    const sentence = text.slice('analyze language:'.length).trim();
    const result = LanguageBrain.understand(sentence);

    return [
      'LANGUAGE ANALYSIS',
      'Words: ' + result.words.join(', '),
      'Previously seen: ' + (result.known.join(', ') || 'None'),
      'New words: ' + (result.unknown.join(', ') || 'None'),
      'Learned examples: ' + result.learnedSentences,
      'Word associations: ' + JSON.stringify(result.connections, null, 2)
    ].join('\n');
  }

  if (lower.startsWith('find language:')) {
    const query = text.slice('find language:'.length).trim();
    const matches = LanguageBrain.findExamples(query);

    return matches.length
      ? matches.map(x => x.sentence).join('\n')
      : 'I have not learned a matching sentence yet.';
  }

  return originalBrainResponse(input);
};

console.log('Jarvis Language Intelligence loaded.');

/* ==========================================
   JARVIS STAGE 3: KNOWLEDGE & REASONING ENGINE
   ========================================== */

const KnowledgeBrain = (() => {
  const KEY = 'jarvis_knowledge_v3';

  function load() {
    try {
      const saved = JSON.parse(localStorage.getItem(KEY));
      return saved && Array.isArray(saved.facts)
        ? saved
        : { facts: [], concepts: {} };
    } catch {
      return { facts: [], concepts: {} };
    }
  }

  let data = load();

  function save() {
    localStorage.setItem(KEY, JSON.stringify(data));
  }

  function normalize(value) {
    return String(value).trim().toLowerCase();
  }

  function addFact(subject, relation, object) {
    subject = normalize(subject);
    relation = normalize(relation);
    object = normalize(object);

    if (!subject || !relation || !object) {
      return { success: false, message: 'All three fields are required.' };
    }

    const contradiction = data.facts.find(f =>
      f.subject === subject &&
      f.relation === relation &&
      f.object !== object
    );

    const duplicate = data.facts.some(f =>
      f.subject === subject &&
      f.relation === relation &&
      f.object === object
    );

    if (duplicate) {
      return { success: true, duplicate: true };
    }

    data.facts.push({
      subject,
      relation,
      object,
      created: new Date().toISOString()
    });

    data.concepts[subject] = true;
    data.concepts[object] = true;

    save();

    return {
      success: true,
      contradiction: contradiction || null
    };
  }

  function searchConcept(name) {
    const query = normalize(name);

    return data.facts.filter(f =>
      f.subject === query ||
      f.object === query
    );
  }

  function searchRelation(subject, relation) {
    subject = normalize(subject);
    relation = normalize(relation);

    return data.facts.filter(f =>
      f.subject === subject &&
      f.relation === relation
    );
  }

  function related(subject) {
    subject = normalize(subject);

    return data.facts
      .filter(f => f.subject === subject)
      .map(f => ({
        relation: f.relation,
        object: f.object
      }));
  }

  // Search for a chain of connected facts.
  function findPath(start, destination, maxDepth = 4) {
    start = normalize(start);
    destination = normalize(destination);

    if (start === destination) return [start];

    const queue = [[start]];
    const visited = new Set([start]);

    while (queue.length) {
      const path = queue.shift();
      const current = path[path.length - 1];

      if (path.length > maxDepth) continue;

      const nextFacts = data.facts.filter(
        f => f.subject === current
      );

      for (const fact of nextFacts) {
        const next = fact.object;

        if (visited.has(next)) continue;

        const newPath = [...path, next];

        if (next === destination) return newPath;

        visited.add(next);
        queue.push(newPath);
      }
    }

    return null;
  }

  function explainPath(path) {
    if (!path) return 'No connected knowledge path was found.';

    const explanations = [];

    for (let i = 0; i < path.length - 1; i++) {
      const fact = data.facts.find(f =>
        f.subject === path[i] &&
        f.object === path[i + 1]
      );

      if (fact) {
        explanations.push(
          fact.subject + ' --[' + fact.relation + ']--> ' +
          fact.object
        );
      }
    }

    return explanations.join('\n');
  }

  function reason(question) {
    const words = question.match(/[a-z0-9]+/gi) || [];
    const concepts = Object.keys(data.concepts);

    const matched = concepts.filter(concept =>
      words.some(word => normalize(word) === concept)
    );

    if (matched.length === 0) {
      return 'I could not identify a concept in my knowledge graph. Teach me using the learn fact command.';
    }

    const results = [];

    matched.forEach(concept => {
      const facts = searchConcept(concept);

      results.push('Concept: ' + concept);

      facts.forEach(f => {
        results.push(
          f.subject + ' ' + f.relation + ' ' + f.object
        );
      });
    });

    if (matched.length >= 2) {
      const path = findPath(matched[0], matched[1]);

      results.push('');
      results.push('Connection analysis:');
      results.push(explainPath(path));
    }

    results.push('');
    results.push('These conclusions are based only on stored facts.');

    return results.join('\n');
  }

  function stats() {
    return {
      facts: data.facts.length,
      concepts: Object.keys(data.concepts).length
    };
  }

  return {
    addFact,
    searchConcept,
    searchRelation,
    related,
    findPath,
    explainPath,
    reason,
    stats
  };
})();

// Connect Stage 3 to the existing Jarvis brain.

const previousBrainResponse = brainResponse;

brainResponse = function(input) {
  const text = input.trim();
  const lower = text.toLowerCase();

  // Teach Jarvis a structured fact:
  // learn fact: subject | relation | object

  if (lower.startsWith('learn fact:')) {
    const value = text.slice('learn fact:'.length);
    const parts = value.split('|').map(x => x.trim());

    if (parts.length !== 3) {
      return 'Use this format:\nlearn fact: Paris | capital of | France';
    }

    const result = KnowledgeBrain.addFact(
      parts[0], parts[1], parts[2]
    );

    if (!result.success) return result.message;

    if (result.duplicate) return 'I already know that fact.';

    if (result.contradiction) {
      return 'Fact saved, but I found a possible contradiction:\n' +
        result.contradiction.subject + ' ' +
        result.contradiction.relation + ' ' +
        result.contradiction.object +
        '\nNew fact: ' + parts[0] + ' ' +
        parts[1] + ' ' + parts[2] +
        '\nPlease check which one is correct.';
    }

    return 'Fact learned and added to my knowledge graph.';
  }

  if (lower.startsWith('knowledge about:')) {
    const concept = text.slice('knowledge about:'.length).trim();
    const facts = KnowledgeBrain.searchConcept(concept);

    return facts.length
      ? facts.map(f =>
          f.subject + ' --[' + f.relation + ']--> ' + f.object
        ).join('\n')
      : 'I have no stored facts about ' + concept + '.';
  }

  if (lower.startsWith('connect:')) {
    const parts = text.slice('connect:'.length)
      .split('|').map(x => x.trim());

    if (parts.length !== 2) {
      return 'Use: connect: Paris | Europe';
    }

    const path = KnowledgeBrain.findPath(parts[0], parts[1]);

    return KnowledgeBrain.explainPath(path);
  }

  if (lower.startsWith('reason over:')) {
    return KnowledgeBrain.reason(
      text.slice('reason over:'.length)
    );
  }

  if (lower === 'knowledge status') {
    const s = KnowledgeBrain.stats();

    return [
      'JARVIS KNOWLEDGE STATUS',
      'Stored facts: ' + s.facts,
      'Known concepts: ' + s.concepts,
      'Knowledge graph: active'
    ].join('\n');
  }

  return previousBrainResponse(input);
};

console.log('Jarvis Stage 3 Knowledge Engine loaded.');

const previousBrainResponse = brainResponse;