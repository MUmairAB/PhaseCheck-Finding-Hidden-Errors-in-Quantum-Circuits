// Minimal DOM for running the PhaseCheck page script under Node, with no browser or packages.
//
// The document is parsed from the served index.html. Only what app.js uses is implemented,
// plus the browser rules the page tests rely on: disabled controls ignore clicks, a link
// without href cannot navigate, constraint validation runs before a submit event, radios in
// a group are exclusive, and a focused control that becomes disabled gives up focus.

const HTML_NAMESPACE = "http://www.w3.org/1999/xhtml";
const VOID_ELEMENTS = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"]);
const RAW_TEXT_ELEMENTS = new Set(["script", "style"]);
const FORM_CONTROLS = new Set(["BUTTON", "INPUT", "SELECT", "TEXTAREA"]);
const ENTITIES = { amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " };
// HTML's "valid floating-point number"; a number input reports anything else as bad input.
const VALID_FLOAT = /^-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?$/;

export class Event {
  constructor(type, { bubbles = false, cancelable = false } = {}) {
    this.type = type;
    this.bubbles = bubbles;
    this.cancelable = cancelable;
    this.defaultPrevented = false;
    this.target = null;
    this.currentTarget = null;
  }

  preventDefault() {
    if (this.cancelable) this.defaultPrevented = true;
  }
}

class EventTarget {
  #listeners = new Map();

  addEventListener(type, listener) {
    if (!this.#listeners.has(type)) this.#listeners.set(type, []);
    this.#listeners.get(type).push(listener);
  }

  removeEventListener(type, listener) {
    const listeners = this.#listeners.get(type) ?? [];
    if (listeners.includes(listener)) listeners.splice(listeners.indexOf(listener), 1);
  }

  dispatchEvent(event) {
    event.target ??= this;
    event.currentTarget = this;
    for (const listener of [...(this.#listeners.get(event.type) ?? [])]) listener.call(this, event);
    if (event.bubbles && this.parentNode) this.parentNode.dispatchEvent(event);
    return !event.defaultPrevented;
  }
}

export class Node extends EventTarget {
  constructor(ownerDocument) {
    super();
    this.ownerDocument = ownerDocument;
    this.parentNode = null;
    this.childNodes = [];
  }

  get textContent() {
    return this.childNodes.map((child) => child.textContent).join("");
  }

  append(...nodes) {
    const document = this.ownerDocument ?? this;
    for (const node of nodes) {
      const child = node instanceof Node ? node : document.createTextNode(String(node));
      child.remove();
      child.parentNode = this;
      this.childNodes.push(child);
    }
  }

  replaceChildren(...nodes) {
    for (const child of [...this.childNodes]) child.remove();
    this.append(...nodes);
  }

  remove() {
    if (!this.parentNode) return;
    const siblings = this.parentNode.childNodes;
    siblings.splice(siblings.indexOf(this), 1);
    this.parentNode = null;
    // Removing the focused element returns focus to the page.
    const document = this.ownerDocument;
    if (document && document.activeElement && (document.activeElement === this || this.contains(document.activeElement))) {
      document.activeElement = document.body;
    }
  }

  contains(node) {
    for (let current = node; current; current = current.parentNode) if (current === this) return true;
    return false;
  }

  root() {
    let current = this;
    while (current.parentNode) current = current.parentNode;
    return current;
  }

  // Descendant elements in document order.
  *descendants() {
    for (const child of this.childNodes) {
      if (child instanceof Element) {
        yield child;
        yield* child.descendants();
      }
    }
  }
}

class Text extends Node {
  constructor(ownerDocument, data) {
    super(ownerDocument);
    this.data = String(data);
  }

  get textContent() {
    return this.data;
  }

  set textContent(value) {
    this.data = String(value);
  }
}

export class Element extends Node {
  constructor(ownerDocument, localName, namespaceURI = HTML_NAMESPACE) {
    super(ownerDocument);
    this.namespaceURI = namespaceURI;
    this.isHTML = namespaceURI === HTML_NAMESPACE;
    this.localName = this.isHTML ? localName.toLowerCase() : localName;
    this.tagName = this.isHTML ? this.localName.toUpperCase() : this.localName;
    this.attributeMap = new Map();
    // Form-control state that browsers keep apart from the attributes once it is set.
    this.rawValue = null; // the text a user typed, before number sanitization
    this.dirtyValue = null;
    this.checkedness = null;
    this.selectedIndexState = null;
  }

  #attributeName(name) {
    return this.isHTML ? String(name).toLowerCase() : String(name);
  }

  getAttribute(name) {
    const key = this.#attributeName(name);
    return this.attributeMap.has(key) ? this.attributeMap.get(key) : null;
  }

  hasAttribute(name) {
    return this.attributeMap.has(this.#attributeName(name));
  }

  setAttribute(name, value) {
    this.attributeMap.set(this.#attributeName(name), String(value));
  }

  removeAttribute(name) {
    this.attributeMap.delete(this.#attributeName(name));
  }

  #toggleAttribute(name, present) {
    if (present) this.setAttribute(name, "");
    else this.removeAttribute(name);
  }

  get textContent() {
    return super.textContent;
  }

  set textContent(value) {
    this.replaceChildren();
    if (value !== null && value !== undefined && value !== "") this.append(String(value));
  }

  get id() {
    return this.getAttribute("id") ?? "";
  }

  set id(value) {
    this.setAttribute("id", value);
  }

  get className() {
    return this.getAttribute("class") ?? "";
  }

  set className(value) {
    this.setAttribute("class", value);
  }

  get hidden() {
    return this.hasAttribute("hidden");
  }

  set hidden(value) {
    this.#toggleAttribute("hidden", value);
  }

  get disabled() {
    return this.hasAttribute("disabled");
  }

  set disabled(value) {
    this.#toggleAttribute("disabled", value);
    // Focus fixup: a control that stops being focusable gives focus back to the page.
    if (value && this.ownerDocument.activeElement === this) this.ownerDocument.activeElement = this.ownerDocument.body;
  }

  get max() {
    return this.getAttribute("max") ?? "";
  }

  set max(value) {
    this.setAttribute("max", value);
  }

  get name() {
    return this.getAttribute("name") ?? "";
  }

  get type() {
    const fallback = this.tagName === "BUTTON" ? "submit" : "text";
    return (this.getAttribute("type") ?? fallback).toLowerCase();
  }

  get href() {
    const value = this.getAttribute("href");
    return value === null ? "" : new URL(value, this.ownerDocument.URL).href;
  }

  set href(value) {
    this.setAttribute("href", value);
  }

  get options() {
    return [...this.descendants()].filter((element) => element.tagName === "OPTION");
  }

  // A select shows its first option until a value is chosen; an unknown value selects nothing.
  get selectedIndex() {
    const count = this.options.length;
    if (this.selectedIndexState === null) return count > 0 ? 0 : -1;
    return this.selectedIndexState < count ? this.selectedIndexState : -1;
  }

  get value() {
    if (this.tagName === "SELECT") return this.options[this.selectedIndex]?.value ?? "";
    if (this.tagName === "OPTION") return this.getAttribute("value") ?? this.textContent;
    if (this.tagName === "INPUT" && (this.type === "radio" || this.type === "checkbox")) {
      return this.getAttribute("value") ?? "on";
    }
    if (this.tagName === "INPUT") return this.dirtyValue ?? sanitize(this.type, this.getAttribute("value") ?? "");
    return this.getAttribute("value") ?? "";
  }

  set value(value) {
    if (this.tagName === "SELECT") {
      this.selectedIndexState = this.options.findIndex((option) => option.value === String(value));
    } else if (this.tagName === "INPUT") {
      this.dirtyValue = sanitize(this.type, String(value));
      this.rawValue = this.dirtyValue;
    } else {
      this.setAttribute("value", value);
    }
  }

  // What a user typing into the field produces: the raw text, and the sanitized value.
  setUserInput(text) {
    this.rawValue = String(text);
    this.dirtyValue = sanitize(this.type, this.rawValue);
  }

  get checked() {
    return this.checkedness ?? this.hasAttribute("checked");
  }

  set checked(value) {
    this.checkedness = Boolean(value);
    if (!value || this.type !== "radio" || !this.name) return;
    // Checking a radio unchecks the others in its group: same name, same tree.
    for (const other of this.root().descendants()) {
      if (other !== this && other.tagName === "INPUT" && other.type === "radio" && other.name === this.name) {
        other.checkedness = false;
      }
    }
  }

  get form() {
    let current = this.parentNode;
    while (current && current.tagName !== "FORM") current = current.parentNode;
    return current ?? null;
  }

  get control() {
    const target = this.getAttribute("for");
    if (target !== null) return this.ownerDocument.getElementById(target);
    return [...this.descendants()].find((element) => FORM_CONTROLS.has(element.tagName)) ?? null;
  }

  get isConnected() {
    return this.root() === this.ownerDocument;
  }

  isRendered() {
    for (let current = this; current instanceof Element; current = current.parentNode) {
      if (current.hidden) return false;
    }
    return this.isConnected;
  }

  isFocusable() {
    if (!this.isRendered()) return false;
    if (FORM_CONTROLS.has(this.tagName)) return !this.disabled;
    if (this.hasAttribute("tabindex")) return true;
    return this.tagName === "A" && this.hasAttribute("href");
  }

  // Whether Tab can reach the element; tabindex -1 allows focus only from script.
  isInTabOrder() {
    if (!this.isFocusable()) return false;
    const tabIndex = this.getAttribute("tabindex");
    return tabIndex === null || Number(tabIndex) >= 0;
  }

  focus() {
    if (this.isFocusable()) this.ownerDocument.activeElement = this;
  }

  blur() {
    if (this.ownerDocument.activeElement === this) this.ownerDocument.activeElement = this.ownerDocument.body;
  }

  scrollIntoView() {}

  get clientWidth() {
    return 0;
  }

  click() {
    // Disabled form controls ignore clicks, including clicks from script.
    if (FORM_CONTROLS.has(this.tagName) && this.disabled) return;
    if (!this.dispatchEvent(new Event("click", { bubbles: true, cancelable: true }))) return;
    this.#activate();
  }

  #activate() {
    if (this.tagName === "LABEL") {
      this.control?.click();
    } else if (this.tagName === "INPUT" && this.type === "radio") {
      if (this.checked) return;
      this.checked = true;
      this.dispatchEvent(new Event("input", { bubbles: true }));
      this.dispatchEvent(new Event("change", { bubbles: true }));
    } else if (this.tagName === "BUTTON" && this.type === "submit" && this.form) {
      this.form.submitFrom(this);
    } else if (this.tagName === "A" && this.hasAttribute("href")) {
      this.ownerDocument.navigations.push({ href: this.href, download: this.getAttribute("download") });
    }
  }

  // Submission from a submit button: constraint validation first, then a cancelable submit event.
  submitFrom(submitter) {
    const controls = [...this.descendants()].filter((element) => FORM_CONTROLS.has(element.tagName));
    if (!this.hasAttribute("novalidate") && !controls.every(satisfiesConstraints)) {
      this.ownerDocument.blockedSubmissions.push(submitter);
      return;
    }
    const submit = new Event("submit", { bubbles: true, cancelable: true });
    submit.submitter = submitter;
    if (this.dispatchEvent(submit)) this.ownerDocument.navigations.push({ form: this.id });
  }
}

export class Document extends Node {
  constructor(url) {
    super(null);
    this.URL = url;
    this.activeElement = null;
    this.navigations = []; // link activations and form submissions that would leave the page
    this.blockedSubmissions = []; // submissions stopped by constraint validation
  }

  createElement(localName) {
    return new Element(this, localName);
  }

  createElementNS(namespaceURI, qualifiedName) {
    return new Element(this, qualifiedName, namespaceURI);
  }

  createTextNode(data) {
    return new Text(this, data);
  }

  getElementById(id) {
    for (const element of this.descendants()) if (element.id === id) return element;
    return null;
  }

  get body() {
    for (const element of this.descendants()) if (element.tagName === "BODY") return element;
    return null;
  }
}

export class Window extends EventTarget {
  constructor(document) {
    super();
    this.document = document;
    this.location = new URL(document.URL);
  }
}

function sanitize(type, value) {
  return type === "number" && !VALID_FLOAT.test(value) ? "" : value;
}

// Constraint validation for the controls the page uses; disabled controls are exempt.
function satisfiesConstraints(control) {
  if (control.tagName !== "INPUT" || control.disabled) return true;
  const raw = control.rawValue ?? control.value;
  if (raw === "") return !control.hasAttribute("required");
  if (control.type !== "number") return true;
  if (!VALID_FLOAT.test(raw)) return false;
  const number = Number(raw);
  const min = control.getAttribute("min");
  const max = control.getAttribute("max");
  const step = control.getAttribute("step") ?? "1";
  if (min !== null && number < Number(min)) return false;
  if (max !== null && number > Number(max)) return false;
  return step === "any" || Number.isInteger((number - (min === null ? 0 : Number(min))) / Number(step));
}

function decodeEntities(text) {
  return text.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (entity, body) => {
    if (body[0] !== "#") return ENTITIES[body.toLowerCase()] ?? entity;
    return String.fromCodePoint(body[1].toLowerCase() === "x" ? parseInt(body.slice(2), 16) : Number(body.slice(1)));
  });
}

// Builds a document from well-formed HTML such as index.html; anything else is an error.
export function parseDocument(html, url) {
  const document = new Document(url);
  const token = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/([a-z][\w-]*)\s*>|<([a-z][\w-]*)((?:\s+[^\s"'>\/=]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*)\s*\/?>|[^<]+/iy;
  const attribute = /([^\s"'>\/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  const open = [document];
  let index = 0;
  while (index < html.length) {
    token.lastIndex = index;
    const match = token.exec(html);
    if (!match) throw new Error(`Unparsed HTML at offset ${index}: ${html.slice(index, index + 40)}`);
    index = token.lastIndex;
    const [text, closingName, openingName, attributeText] = match;
    if (closingName) {
      const position = open.findLastIndex((node) => node.localName === closingName.toLowerCase());
      if (position > 0) open.length = position;
    } else if (openingName) {
      const element = document.createElement(openingName);
      for (const [, name, double, single, bare] of attributeText.matchAll(attribute)) {
        element.setAttribute(name, decodeEntities(double ?? single ?? bare ?? ""));
      }
      open.at(-1).append(element);
      if (RAW_TEXT_ELEMENTS.has(element.localName)) {
        const end = html.toLowerCase().indexOf(`</${element.localName}`, index);
        if (end < 0) throw new Error(`Unclosed <${element.localName}> at offset ${index}`);
        if (end > index) element.append(html.slice(index, end));
        index = end;
        open.push(element);
      } else if (!VOID_ELEMENTS.has(element.localName) && !text.endsWith("/>")) {
        open.push(element);
      }
    } else if (!text.startsWith("<!")) {
      open.at(-1).append(decodeEntities(text));
    }
  }
  document.activeElement = document.body;
  return document;
}
