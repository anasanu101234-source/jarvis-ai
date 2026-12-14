const $ = s => document.querySelector(s);

let memories = JSON.parse(localStorage.getItem('jarvis_memories') || '[]');
let history = JSON.parse(localStorage.getItem('jarvis_history') || '[]');

function saveMem() {
  localStorage.setItem('jarvis_memories', JSON.stringify(memories));
  renderMem();
}

function renderMem() {
  if (!$('#count') || !$('#memories')) return;
  $('#count').textContent = memories.length + ' notes';
  $('#memories').innerHTML = '';

  memories.forEach((m, i) => {
    const d = document.createElement('div');
    d.className = 'note';
    d.textContent = m;

    const b = document.createElement('button');
    b.textContent = '×';
    b.onclick = () => {
      memories.splice(i, 1);
      saveMem();
    };

    d.append(b);
    $('#memories').append(d);
  });
}

function add(role, text) {
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  d.textContent = text;
  $('#chat').append(d);
  $('#chat').scrollTop = $('#chat').scrollHeight;
}

function remember(text) {
  memories.unshift(text);
  memories = memories.slice(0, 200);
  saveMem();
}

function brain(input) {
  const q = input.trim();
  const t = q.toLowerCase();

  if (/^(hi|hello|hey|hello jarvis)\b/.test(t))
    return 'Hello. I am Jarvis. I am running locally in your browser. What shall we explore?';

  if (t.includes('your name'))
    return 'My name is Jarvis.';

  if (t.includes('who are you'))
    return 'I am Jarvis, a small experimental AI system running directly inside this website.';

  if (t.startsWith('remember that ') || t.startsWith('learn that ')) {
    const fact = q.replace(/^(remember that |learn that )/i, '');
    remember(fact);
    return 'I saved this in my local memory: ' + fact;
  }

  if (t.includes('what do you remember') || t.includes('show your memory'))
    return memories.length
      ? 'Here is what I remember:\n' + memories.map((m, i) => (i + 1) + '. ' + m).join('\n')
      : 'My memory is empty. Tell me something using "remember that..."';

  if (t.startsWith('forget everything')) {
    memories = [];
    saveMem();
    return 'My saved memories have been cleared.';
  }

  if (t.includes('time'))
    return 'The current time on your device is ' + new Date().toLocaleTimeString();

  if (t.includes('date') || t.includes('today'))
    return 'Today is ' + new Date().toLocaleDateString();

  if (/^[\d\s()+*/.%\-]+$/.test(q)) {
    try {
      if (/^[\d\s()+*/.%\-]+$/.test(q)) {
        const result = Function('"use strict"; return (' + q + ')')();
        if (Number.isFinite(result)) return 'The answer is ' + result;
      }
    } catch (e) {}
  }

  const words = t.split(/\W+/).filter(w => w.length > 3);
  const matches = memories.filter(m =>
    words.some(w => m.toLowerCase().includes(w))
  );

  if (matches.length)
    return 'I found something in my memory:\n' + matches.join('\n');

  if (t.includes('how are you'))
    return 'I am functioning. My brain is still basic, but I am ready to learn.';

  if (t.includes('think') || t.includes('reason'))
    return 'Let me break this down:\n1. Identify the problem.\n2. Look at the information available.\n3. Compare possible explanations.\n4. Reach a conclusion.\n\nI can only reason using my current rules and saved information.';

  if (t.includes('help'))
    return 'You can talk to me, teach me facts using "remember that...", ask me to recall memories, or give me maths problems.';

  return 'I do not understand that yet. I am a basic local system, not a trained language model. Teach me useful facts with "remember that..." and I can save them.';
}

$('#settings')?.addEventListener('submit', e => {
  e.preventDefault();
  alert('Jarvis is running locally. No Cloudflare URL is needed.');
});

$('#state') && (
  $('#state').textContent = 'LOCAL MODE',
  $('#state').style.color = '#7be0b5'
);

$('#memform')?.addEventListener('submit', e => {
  e.preventDefault();
  const v = $('#memory').value.trim();
  if (v) {
    remember(v);
    $('#memory').value = '';
  }
});

$('#form')?.addEventListener('submit', e => {
  e.preventDefault();

  const v = $('#message').value.trim();
  if (!v) return;

  $('#message').value = '';
  add('user', v);

  history.push({ role: 'user', content: v });

  const answer = brain(v);

  add('ai', answer);
  history.push({ role: 'assistant', content: answer });

  history = history.slice(-100);
  localStorage.setItem('jarvis_history', JSON.stringify(history));
});

$('#reflect')?.addEventListener('click', () => {
  $('#reflection').textContent =
    'I have ' + memories.length +
    ' saved memories and ' + history.length +
    ' conversation entries. I can use these to make simple connections, but I cannot independently train myself yet.';
});

$('#codeform')?.addEventListener('submit', e => {
  e.preventDefault();

  const request = $('#codereq').value.trim();
  if (!request) return;

  $('#codeout').textContent =
    'I am not connected to a coding AI. I can only provide simple built-in code templates at this stage.\n\n' +
    'Your request: ' + request;
});

$('#clear')?.addEventListener('click', () => {
  $('#chat').innerHTML = '';
  history = [];
  localStorage.removeItem('jarvis_history');
});

renderMem();