// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
//
// The chat page: a small client of the server's own OpenAI-compatible API. Text from the model only ever
// becomes text nodes and the elements made below, never HTML.
"use strict";

const MAX_PIXELS = 3e6; // a picture is scaled down to this in the browser: under every model's own limit
const SLOW_MS = 10_000; // no word from the model for this long: say why that may be
const SAVE_MS = 3_000; // a running answer is saved this often
const PLAIN = { pictures: 0, thinking: [] }; // until the server says what the model can do
const NO_END = "This answer is not complete: the page was closed while the model was writing.";

const $ = (id) => document.getElementById(id);

function el(tag, props = {}, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
}

// --- Markdown: the part of it that answers use ---------------------------------------------------------------------

const FENCE = /^ *(`{3,}|~{3,}) *([^`\s]*)[^`]*$/;
const HEADING = /^ {0,3}(#{1,6}) +(.*)$/;
const RULE = /^ {0,3}(?:(?:- *){3,}|(?:\* *){3,}|(?:_ *){3,})$/;
const ITEM = /^( *)([-*+]|\d{1,9}[.)]) +(?=\S)/;
const DIVIDER = /^ *\|?(?: *:?-+:? *\|)+ *(?::?-+:? *)?$/;
const INLINE = new RegExp(
  [
    /\\([*_`|~#])/, // 1: an escaped sign
    /(?<!`)(`+)(?!`)([^\n]*?[^`\n])\2(?!`)/, // 3: code; whole runs only: a long run of ` must not be retried from every sign
    /\*\*([^\n]{1,2000}?)\*\*(?!\*)/, // 4: bold
    /(?<![\w*])\*([^\s*](?:[^*\n]{0,2000}[^\s*])?)\*(?!\w)/, // 5: italic
    /~~([^~\n]+)~~/, // 6: struck out
    /!?\[([^\]\n]{1,500})\]\((https?:\/\/(?:[^\s()]|\([^\s()]*\))+)(?: [^)\n]{0,300})?\)/, // 7, 8: a link (a picture's too: nothing is loaded)
    /(<br *\/?>)/, // 9
    /(https?:\/\/[^\s<>"'`)\]]*[^\s<>"'`)\].,;:!?*])/, // 10: a bare address
  ]
    .map((part) => part.source)
    .join("|"),
  "gi",
);

const closes = (line, mark) => line.trim().startsWith(mark) && !line.trim().replaceAll(mark[0], "");

function kindOf(lines, i) {
  const line = lines[i];
  if (!line.trim()) return "";
  if (FENCE.test(line)) return "code";
  if (HEADING.test(line)) return "heading";
  if (RULE.test(line)) return "rule";
  if (line.startsWith(">")) return "quote";
  if (ITEM.test(line)) return "list";
  return line.includes("|") && DIVIDER.test((lines[i + 1] ?? "").trim()) ? "table" : "text"; // trimmed: many blanks took long
}

// The list that starts at lines[from]: its items' own lines, and the line after it.
function readList(lines, from) {
  const [, lead, sign] = ITEM.exec(lines[from]);
  const numbered = (s) => /\d/.test(s);
  const items = [];
  let pad = 0;
  let fence = "";
  let next = from; // the first line at or after i that is not blank: looked up once per run of blank lines
  let i = from;
  for (; i < lines.length; i++) {
    let line = lines[i];
    const indent = line.search(/\S/);
    if (!fence) {
      const item = RULE.test(line) ? null : ITEM.exec(line);
      if (item && item[1].length <= lead.length + 1) {
        if (numbered(item[2]) !== numbered(sign)) break;
        pad = item[0].length;
        line = " ".repeat(pad) + line.slice(pad);
        items.push([]);
      } else if (indent < 0) {
        if (next < i) for (next = i; next < lines.length && !lines[next].trim(); ) next++;
        if (next === lines.length) break;
        const more = ITEM.exec(lines[next]);
        if (!(lines[next].search(/\S/) > lead.length || (more && numbered(more[2]) === numbered(sign)))) break;
      } else if (indent <= lead.length && (kindOf(lines, i) !== "text" || !lines[i - 1].trim())) break;
    }
    line = line.slice(Math.min(pad, Math.max(line.search(/\S/), 0)));
    items.at(-1).push(line);
    if (fence) fence = closes(line, fence) ? "" : fence;
    else fence = FENCE.exec(line)?.[1] ?? "";
  }
  return { items, end: i, start: numbered(sign) ? parseInt(sign, 10) : null };
}

// Cuts a text into blocks: [kind, lines]. Each block becomes exactly one element.
function split(lines) {
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const kind = kindOf(lines, i);
    const from = i++;
    if (kind === "code") {
      const mark = FENCE.exec(lines[from])[1];
      while (i < lines.length && !closes(lines[i], mark)) i++;
      i++;
    } else if (kind === "list") i = readList(lines, from).end;
    else if (kind === "table") while (i < lines.length && lines[i].includes("|") && !FENCE.test(lines[i])) i++;
    else if (kind === "text" || kind === "quote") while (i < lines.length && kindOf(lines, i) === kind) i++;
    if (kind) blocks.push([kind, lines.slice(from, i)]);
  }
  return blocks;
}

function link(address, ...kids) {
  return el("a", { href: address, title: address, target: "_blank", rel: "noopener noreferrer" }, ...kids);
}

function inline(text) {
  const out = [];
  let at = 0;
  for (const m of text.matchAll(INLINE)) {
    if (m.index > at) out.push(text.slice(at, m.index));
    at = m.index + m[0].length;
    if (m[1]) out.push(m[1]);
    else if (m[3]) out.push(el("code", {}, m[3]));
    else if (m[4]) out.push(el("strong", {}, ...inline(m[4])));
    else if (m[5]) out.push(el("em", {}, ...inline(m[5])));
    else if (m[6]) out.push(el("s", {}, ...inline(m[6])));
    else if (m[7]) out.push(link(m[8], m[7]));
    else if (m[9]) out.push(el("br"));
    else out.push(link(m[10], m[10]));
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

function copyButton(text) {
  const button = el("button", { type: "button", className: "quiet", textContent: "Copy" });
  button.hidden = !navigator.clipboard; // browsers offer it on 127.0.0.1 and over https only
  button.onclick = async () => {
    const copied = await navigator.clipboard.writeText(text()).then(() => true, () => false);
    button.textContent = copied ? "Copied" : "Not allowed by the browser";
    setTimeout(() => (button.textContent = "Copy"), 1500);
  };
  return button;
}

function table(lines) {
  const cells = (line) => line.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/);
  const sides = cells(lines[1]).map((c) => (/^ *:.*: *$/.test(c) ? "center" : /: *$/.test(c) ? "right" : ""));
  const row = (tag, line) =>
    el("tr", {}, ...cells(line).map((c, i) => {
      const cell = el(tag, {}, ...inline(c.trim()));
      cell.style.textAlign = sides[i] ?? "";
      return cell;
    }));
  const body = el("tbody", {}, ...lines.slice(2).map((line) => row("td", line)));
  return el("div", { className: "wide" }, el("table", {}, el("thead", {}, row("th", lines[0])), body));
}

function draw([kind, lines], depth) {
  if (kind === "text" || depth > 8) return el("p", {}, ...inline(lines.map((l) => l.trim()).join("\n")));
  if (kind === "rule") return el("hr");
  if (kind === "table") return table(lines);
  if (kind === "heading") {
    const [, marks, title] = HEADING.exec(lines[0]);
    return el(`h${Math.min(marks.length + 1, 6)}`, {}, ...inline(title.replace(/ +#+ *$/, "")));
  }
  if (kind === "code") {
    const [, mark, language] = FENCE.exec(lines[0]);
    const closed = lines.length > 1 && closes(lines.at(-1), mark);
    const code = lines.slice(1, closed ? -1 : undefined).join("\n");
    const bar = el("div", { className: "bar" }, el("span", {}, language), copyButton(() => code));
    return el("div", { className: "code" }, bar, el("pre", {}, el("code", {}, code)));
  }
  const inside = (part) => split(part).map((block) => draw(block, depth + 1));
  if (kind === "quote") return el("blockquote", {}, ...inside(lines.map((l) => l.replace(/^> ?/, ""))));
  const { items, start } = readList(lines, 0);
  const list = start === null ? el("ul") : el("ol", { start });
  list.append(...items.map((item) => el("li", {}, ...inside(item))));
  return list;
}

// Shows `text` in `box`. Blocks that did not change keep their element, so a selection or a scrolled code block
// survives while the answer grows below it.
function show(box, text) {
  const old = box.blocks ?? [];
  const blocks = split(text.split(/\r?\n/));
  box.blocks = blocks.map(([, lines]) => lines.join("\n"));
  blocks.forEach((block, i) => {
    if (old[i] === box.blocks[i]) return;
    const node = draw(block, 0);
    node.dir = block[0] === "code" ? "ltr" : "auto"; // right-to-left text
    if (box.children[i]) box.children[i].replaceWith(node);
    else box.append(node);
  });
  while (box.children.length > blocks.length) box.lastChild.remove();
}

// --- What the browser keeps ----------------------------------------------------------------------------------------

// Storage can be switched off in a browser; the page then works without it.
function kept(store, name, value) {
  try {
    if (value === undefined) return window[store].getItem(`merlin-${name}`) ?? "";
    window[store].setItem(`merlin-${name}`, value);
  } catch {}
  return "";
}

const database = new Promise((ok, fail) => {
  const open = indexedDB.open("merlin-chat", 1);
  open.onupgradeneeded = () =>
    open.result.createObjectStore("chats", { keyPath: "id" }).createIndex("list", ["updated", "title"]);
  open.onsuccess = () => ok(open.result);
  open.onerror = () => fail(open.error);
});

async function chats(mode, work) {
  const db = await database;
  return new Promise((ok, fail) => {
    const change = db.transaction("chats", mode);
    const request = work(change.objectStore("chats"));
    change.oncomplete = () => ok(request.result);
    change.onabort = change.onerror = () => fail(change.error);
  });
}

// One after the other: each compares what is stored with what this tab stored last.
let saving = Promise.resolve();
const save = (chat) => (saving = saving.then(() => write(chat)));

async function write(chat) {
  const { id, updated: before } = chat;
  chat.updated = Date.now();
  let gone = false;
  try {
    await chats("readwrite", (store) => {
      const stored = store.get(id);
      stored.onsuccess = () => {
        const now = stored.result?.updated ?? 0;
        gone = before && !now;
        if (gone) return;
        if (now !== before) chat.id = newChat().id; // another tab went on with it: keep both
        store.put(chat);
      };
      return stored;
    });
    if (gone) say("This chat was deleted in another tab. It is no longer saved.");
  } catch {
    Object.assign(chat, { id, updated: before }); // as it is stored
    say("This browser could not save the chat; it is gone when you close the page. Deleting old chats can make room.");
  }
}

// --- The page ------------------------------------------------------------------------------------------------------

const talk = $("talk");
const hello = $("hello");
const input = $("text");
const KEY = `key${(globalThis.location?.pathname ?? "/").replace(/[^/]*$/, "")}`; // two servers behind one address: each its own key
let key = kept("sessionStorage", KEY);
let model = "";
let options = PLAIN;
let chat = newChat();
let pictures = []; // for the next message
let run = null; // the running answer: { stop, done }
let retry = 0;
let reading = 0; // pictures not read yet
let opening = 0; // counts the chats that were asked for: only the last one is shown
let wanted = null; // that one's id
let busy = 0; // a chat is being opened: nothing is sent until it is there
const drafts = new Map(); // typed and not sent, by chat; an empty chat's under ""

function newChat() {
  // crypto.randomUUID is missing on a plain http network address
  const id = Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
  return { id, title: "", updated: 0, messages: [] };
}

function say(text) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}

function api(path, init = {}) {
  const headers = {};
  if (key) headers.Authorization = `Bearer ${key}`;
  if (init.body) headers["Content-Type"] = "application/json";
  return fetch(path, { ...init, headers });
}

function askKey() {
  $("key-wrong").hidden = !key;
  if (!$("key-box").open) $("key-box").showModal();
}

// Reads what is served. When nobody answers it says so and tries again until the server is there.
async function connect() {
  clearTimeout(retry);
  let told;
  try {
    const answer = await api("v1/models");
    if (answer.status === 401) return askKey();
    if (!answer.ok) throw new Error(answer.statusText);
    model = (await answer.json()).data[0].id;
    const answered = await api("chat/settings");
    told = answered.ok && (await answered.json().catch(() => null)); // the chat works without them
  } catch {
    say("The server is not answering. It is still starting, or it was stopped. This page connects by itself when it is ready.");
    retry = setTimeout(connect, 3000);
    return;
  }
  say(told ? "" : "The server did not say what the model can do, so pictures and thinking levels are missing here. Chatting works.");
  options = { ...PLAIN, ...told, known: Boolean(told) };
  $("model").textContent = options.name || model;
  $("model").title = `Name in the API: ${model}`;
  $("engine").textContent = options.engine ? `engine ${options.engine}` : "";
  $("add").hidden = !options.pictures;
  $("thinking-box").hidden = options.thinking.length < 2;
  $("thinking").replaceChildren(...options.thinking.map((t) => el("option", { value: t.label }, t.label)));
  const wanted = options.thinking.findIndex((t) => t.label === kept("localStorage", "thinking"));
  $("thinking").selectedIndex = wanted < 0 ? options.thinking.findIndex((t) => !Object.keys(t.send).length) : wanted;
}

async function listChats() {
  const rows = [];
  try {
    await chats("readonly", (store) => {
      const request = store.index("list").openKeyCursor(null, "prev"); // titles only: the chats stay unread
      request.onsuccess = () => {
        const row = request.result;
        if (!row) return;
        rows.push([row.primaryKey, row.key[1]]);
        row.continue();
      };
      return request;
    });
  } catch {}
  $("chats").replaceChildren(...rows.map(([id, title]) => {
    const open = el("button", { type: "button", className: "chat", textContent: title, onclick: () => openChat(id) });
    if (id === chat.id) open.setAttribute("aria-current", "true");
    const remove = el("button", { type: "button", className: "quiet", textContent: "Delete", onclick: () => deleteChat(id, title) });
    remove.setAttribute("aria-label", `Delete the chat ${title}`);
    return el("li", {}, open, remove);
  }));
}

async function stop() {
  run?.stop.abort();
  await run?.done;
  await saving;
}

async function openChat(id) {
  if (id === chat.id && run) return showSide(false); // it is on the screen and still being answered
  const turn = ++opening;
  wanted = id;
  let found;
  busy++;
  try {
    await stop();
    found = id && (await chats("readonly", (store) => store.get(id)));
  } catch {
    return say("This browser could not read the chat.");
  } finally {
    busy--;
    if (turn === opening) wanted = null;
  }
  if (turn !== opening) return; // another one was chosen meanwhile
  const next = sound(found) || newChat();
  if (next.id !== chat.id) {
    pictures = []; // they were meant for the chat that closes, and so was the text
    drawPictures();
    drafts.set(chat.messages.length ? chat.id : "", input.value);
    input.value = drafts.get(next.messages.length ? next.id : "") ?? "";
    fit();
  }
  chat = next;
  drawChat();
  showSide(false);
  listChats();
  input.focus();
}

// A stored chat with every part the page draws; what is damaged is left out.
function sound(stored) {
  if (!Array.isArray(stored?.messages)) return null;
  const text = (value) => (typeof value === "string" ? value : "");
  const messages = []; // always a question and its answer
  stored.messages.forEach((m, i, all) => {
    if (m?.role !== "user") return;
    const answer = all[i + 1]?.role === "assistant" ? all[i + 1] : { note: NO_END };
    const pictures = Array.isArray(m.pictures) ? m.pictures.filter((src) => typeof src === "string") : [];
    messages.push({ role: "user", text: text(m.text), pictures });
    messages.push({ role: "assistant", text: text(answer.text), thinking: text(answer.thinking), seconds: Number(answer.seconds) || 0, note: text(answer.note) });
  });
  return { ...stored, messages };
}

async function deleteChat(id, title) {
  if (!confirm(`Delete the chat “${title}”? This cannot be undone.`)) return;
  if (id === chat.id || id === wanted) await openChat(null);
  try {
    await chats("readwrite", (store) => store.delete(id));
    drafts.delete(id);
  } catch {
    say("This browser could not delete the chat.");
  }
  listChats();
}

function showSide(open) {
  $("side").classList.toggle("open", open);
  $("menu").setAttribute("aria-expanded", open);
}

function drawChat() {
  talk.replaceChildren();
  if (!chat.messages.length) talk.append(hello);
  chat.messages.forEach((m, i) => (m.role === "user" ? addQuestion(m) : paint(addAnswer(), m, false, i === chat.messages.length - 1)));
  talk.scrollTop = talk.scrollHeight;
}
function addQuestion(m) {
  const shown = m.pictures.map((src) => el("img", { src, alt: "Your picture" }));
  talk.append(el("article", { className: "question", ariaLabel: "You" }, ...shown, el("p", { dir: "auto" }, m.text)));
}

function addAnswer() {
  const view = {
    title: el("summary"),
    thought: document.createTextNode(""),
    body: el("div", { className: "answer" }),
    foot: el("p", { className: "foot" }),
  };
  view.thinking = el("details", { hidden: true }, view.title, el("div", { dir: "auto" }, view.thought));
  talk.append(el("article", { ariaLabel: "Answer" }, view.thinking, view.body, view.foot));
  return view;
}

function paint(view, m, running, last) {
  const atEnd = talk.scrollHeight - talk.scrollTop - talk.clientHeight < 80;
  if (m.thinking.length > view.thought.length) view.thought.appendData(m.thinking.slice(view.thought.length));
  view.thinking.hidden = !m.thinking;
  view.title.textContent = running && !m.text ? "Thinking…" : `Thought for ${m.seconds} s`;
  if (view.plain) view.body.replaceChildren();
  try {
    view.plain = false;
    show(view.body, m.text);
  } catch { // too much for the formatting: as it came
    view.plain = true;
    view.body.blocks = [];
    view.body.replaceChildren(m.text);
  }
  view.foot.replaceChildren(
    ...(running || !m.text ? [] : [copyButton(() => m.text)]),
    running ? view.wait ?? "" : m.note,
    ...(!running && last && m.note ? [el("button", { type: "button", className: "quiet again", onclick: again }, "Try again")] : []),
  );
  if (atEnd) talk.scrollTop = talk.scrollHeight;
}

// --- Asking --------------------------------------------------------------------------------------------------------

// The server runs a model that takes no pictures now, and the chat has some from before.
const withoutPictures = () => options.known && !options.pictures;

function toApi(m) {
  if (m.role === "assistant") return { role: m.role, content: m.text, ...(m.thinking && { reasoning: m.thinking }) };
  if (withoutPictures() || !m.pictures.length) return { role: m.role, content: m.text || (m.pictures.length ? "(a picture)" : "") };
  const content = m.pictures.map((url) => ({ type: "image_url", image_url: { url } }));
  if (m.text) content.push({ type: "text", text: m.text });
  return { role: m.role, content };
}

// A question without an answer is left out: many models only take turns that alternate.
const history = () => chat.messages.filter((m, i, all) => (m.role === "user" ? all[i + 1] : m).text);

class Refused extends Error {}

function refusal(status, text) {
  if (/maximum context length|longer than the maximum/i.test(text))
    return "This chat is too long for the model. Start a new chat, or choose a shorter length below.";
  if (/^The model .* does not exist/.test(text)) return "The server runs another model now. Try again to ask that one.";
  if (status === 429 || status === 503) return "The server is busy and takes no new messages right now. Try again in a moment.";
  return `The server could not answer: ${String(text || `error ${status ?? ""}`).slice(0, 500)}`;
}

// Streams one answer into `m`; returns why it ended, or "" when the connection broke off.
async function stream(messages, m, signal, changed, limit) {
  const chosen = options.thinking[$("thinking").selectedIndex]?.send ?? {};
  const length = Number(limit);
  const body = { model, messages, stream: true, ...chosen, ...(length && { max_completion_tokens: length }) };
  const answer = await api("v1/chat/completions", { method: "POST", body: JSON.stringify(body), signal });
  if (answer.status === 401) {
    askKey();
    throw new Refused("The server asks for its API key.");
  }
  if (!answer.ok) {
    if (answer.status === 404) connect(); // restarted with another model: read which
    const said = await answer.json().catch(() => ({}));
    throw new Refused(refusal(answer.status, said.error?.message ?? ""));
  }
  const reader = answer.body.pipeThrough(new TextDecoderStream()).getReader();
  const began = Date.now();
  let rest = "";
  let reason = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done && (reason || !rest.trim())) return reason;
    const lines = (rest + (done ? "\n" : value)).split("\n"); // the last line may come without its end
    rest = lines.pop();
    for (const line of lines) {
      if (!line.startsWith("data:")) continue;
      if (line.slice(5).trim() === "[DONE]") {
        reader.cancel?.().catch(() => {}); // complete: what happens to the connection now doesn't matter
        return reason;
      }
      const event = JSON.parse(line.slice(5));
      if (event.error) throw new Refused(refusal(event.error.code, event.error.message));
      const choice = event.choices?.[0];
      if (!choice) continue;
      m.thinking += choice.delta?.reasoning ?? "";
      m.text += choice.delta?.content ?? "";
      if (!m.text.trim()) m.seconds = Math.ceil((Date.now() - began) / 1000);
      reason = choice.finish_reason ?? reason;
      if (m.thinking || m.text) changed();
    }
  }
}

async function ask(question) {
  const own = chat;
  const length = $("length").value; // as it is sent: it can be changed while the model writes
  const m = { role: "assistant", text: "", thinking: "", seconds: 0, note: NO_END };
  const messages = [...history(), question].map(toApi);
  own.title ||= question.text.replace(/\s+/g, " ").slice(0, 60) || "A picture";
  own.messages.push(question, m);
  hello.remove();
  talk.querySelectorAll(".again").forEach((button) => button.remove()); // it belongs to the last answer only
  addQuestion(question);
  const view = addAnswer();
  view.wait = "Waiting for the model…";
  paint(view, m, true);
  talk.scrollTop = talk.scrollHeight;
  $("send").textContent = "Stop";
  const left = withoutPictures() && own.messages.some((one) => one.pictures?.length);
  say(left ? "This model takes no pictures. The ones in this chat are not sent to it." : "");

  const slow = setTimeout(() => {
    view.wait = "Still waiting. The server may be busy with other requests, or reading a long text.";
    paint(view, m, true);
  }, SLOW_MS);
  let frame = 0;
  let saved = Date.now();
  const changed = () => {
    clearTimeout(slow);
    view.wait = "";
    frame ||= requestAnimationFrame(() => {
      frame = 0;
      if (run) paint(view, m, true);
    });
    if (Date.now() - saved > SAVE_MS) {
      saved = Date.now();
      save(own);
    }
  };

  const stop = new AbortController();
  let finished;
  run = { stop, done: new Promise((ok) => (finished = ok)) };
  let lost = false;
  try {
    await save(own);
    listChats();
    const reason = await stream(messages, m, stop.signal, changed, length);
    if (!m.text.trim()) m.text = "";
    lost = !reason || reason === "abort";
    if (lost && stop.signal.aborted) {
      lost = false;
      m.note = "Stopped.";
    } else if (reason === "length")
      m.note = !length
        ? "The chat has reached the model's limit. Start a new chat to go on."
        : m.text
        ? "The answer reached the length limit. Choose a longer one below and try again, or ask the model to go on."
        : "The length limit was reached while the model was still thinking. Choose a longer one below, or less thinking.";
    else m.note = m.text ? "" : "The model sent an empty answer.";
  } catch (error) {
    if (!m.text.trim()) m.text = "";
    if (error instanceof Refused) m.note = error.message;
    else if (stop.signal.aborted) m.note = "Stopped.";
    else lost = true;
  }
  if (lost)
    m.note = m.thinking || m.text
      ? "The connection to the server broke off before the answer was complete."
      : "The server could not be reached.";
  clearTimeout(slow);
  cancelAnimationFrame(frame);
  await save(own); // stored first: Send and Try again are there only when they work
  run = null;
  $("send").textContent = "Send";
  paint(view, m, false, true);
  listChats();
  finished();
  if (lost) connect();
}

function send() {
  const text = input.value.trim();
  if (run || busy || !(text || pictures.length || reading)) return;
  if (reading) return say("The picture is still being read. Send again in a moment.");
  if (!model) return connect(); // no server or no key yet: it says which
  const question = { role: "user", text, pictures };
  pictures = [];
  drawPictures();
  input.value = "";
  drafts.delete(chat.messages.length ? chat.id : "");
  fit();
  ask(question);
}

function again() {
  if (run || busy) return;
  const [question] = chat.messages.splice(-2);
  drawChat();
  ask(question);
}

// --- Pictures ------------------------------------------------------------------------------------------------------

async function shrink(file) {
  const picture = await createImageBitmap(file);
  const scale = Math.min(1, Math.sqrt(MAX_PIXELS / (picture.width * picture.height)));
  const [width, height] = [picture.width, picture.height].map((n) => Math.max(1, Math.floor(n * scale)));
  const canvas = el("canvas", { width, height });
  const pen = canvas.getContext("2d");
  pen.imageSmoothingQuality = "high";
  pen.fillStyle = "#fff"; // JPEG has no transparency
  pen.fillRect(0, 0, width, height);
  pen.drawImage(picture, 0, 0, width, height);
  picture.close?.();
  return canvas.toDataURL("image/jpeg", 0.9);
}

async function addPictures(files) {
  const own = chat.id;
  for (const file of files) {
    if (!file.type.startsWith("image/")) continue;
    const used = history().reduce((n, m) => n + (m.pictures?.length ?? 0), pictures.length + reading);
    if (used >= options.pictures) {
      const most = `This model takes at most ${options.pictures} pictures in one chat. Start a new chat for more.`;
      say(options.pictures ? most : "This model takes no pictures.");
      break;
    }
    reading++;
    try {
      const picture = await shrink(file);
      if (own === chat.id) pictures.push(picture);
    } catch {
      say(`${file.name} could not be read as a picture. Use PNG, JPEG or WebP.`);
    }
    reading--;
    if (own !== chat.id) return; // another chat is open now
  }
  drawPictures();
}

function drawPictures() {
  $("pictures").replaceChildren(...pictures.map((src, i) => {
    const remove = el("button", { type: "button" }, el("img", { src, alt: "" }), "Remove");
    remove.onclick = () => {
      pictures.splice(i, 1);
      drawPictures();
    };
    return remove;
  }));
}

// --- Wiring --------------------------------------------------------------------------------------------------------

function fit() {
  input.style.height = "auto";
  const border = input.offsetHeight - input.clientHeight; // the height counts it, scrollHeight does not
  input.style.height = `${input.scrollHeight + border}px`;
}

input.oninput = fit;
input.onkeydown = (event) => {
  const phone = matchMedia("(pointer: coarse)").matches; // no Shift key there: Enter is a new line
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || phone) return;
  event.preventDefault();
  send();
};
input.onpaste = (event) => {
  // Word and Excel put a picture of the text next to it: the text is what was meant
  if (!event.clipboardData.files.length || event.clipboardData.getData("text/plain")) return;
  event.preventDefault();
  addPictures(event.clipboardData.files);
};
$("composer").onsubmit = (event) => {
  event.preventDefault();
  if (run) stop();
  else send();
};
// Words dragged into the message are left to the browser.
const dragsText = (event) => event.target === input && !event.dataTransfer.types.includes("Files");
document.ondragover = (event) => {
  if (!dragsText(event)) event.preventDefault();
};
document.ondrop = (event) => {
  if (dragsText(event)) return;
  event.preventDefault(); // else the browser leaves the page to show the file
  addPictures(event.dataTransfer.files);
};
$("add").onclick = () => $("file").click();
$("file").onchange = async () => {
  await addPictures($("file").files);
  $("file").value = "";
};
$("new").onclick = () => openChat(null);
$("menu").onclick = () => showSide(!$("side").classList.contains("open"));
talk.onclick = () => showSide(false);
addEventListener("keydown", (event) => event.key === "Escape" && showSide(false));
// Day or night: as the system has it, until the switch says otherwise. Going back to the system's own choice follows it again.
const dark = matchMedia("(prefers-color-scheme: dark)");
const systemLook = () => (dark.matches ? "night" : "day");
let chosenLook = kept("localStorage", "look");
function showLook() {
  const look = /^(day|night)$/.test(chosenLook) ? chosenLook : systemLook();
  document.documentElement.dataset.look = look;
  $("look").setAttribute("aria-checked", look === "night");
}
$("look").onclick = () => {
  const other = document.documentElement.dataset.look === "night" ? "day" : "night";
  chosenLook = other === systemLook() ? "" : other; // held here too: a browser may refuse to store it
  kept("localStorage", "look", chosenLook);
  showLook();
};
dark.addEventListener("change", showLook);
addEventListener("storage", (event) => { // switched in another tab
  if (event.key !== null && event.key !== "merlin-look") return;
  chosenLook = kept("localStorage", "look");
  showLook();
});
showLook();

$("thinking").onchange = () => kept("localStorage", "thinking", $("thinking").value);
$("length").onchange = () => kept("localStorage", "length", $("length").value);
$("length").value = kept("localStorage", "length");
if ($("length").selectedIndex < 0) $("length").value = ""; // a length this page does not have
$("key-form").onsubmit = (event) => {
  event.preventDefault();
  key = $("key").value.trim().replace(/[^\x21-\x7e]/g, "");
  kept("sessionStorage", KEY, key);
  $("key").value = "";
  $("key-box").close();
  connect();
};

connect();
listChats();
