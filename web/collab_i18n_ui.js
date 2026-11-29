// SPDX-License-Identifier: MIT
// ComfyUI-CollaborativeAttention · 画布侧中英切换挂钩层（学 MOSS Storyboard）。
// 节点内 DOM 按钮；CSS 伪元素文字（翻译插件碰不到）；默认跟随宿主，点击才覆盖。
// 启动不依赖 setup：模块自己轮询到 app.graph；任何异常不掀画布。

import { app } from "../../scripts/app.js";
import { LANG_EVENT, LANG_KEY, NODES, applyLang, defaultLang, normLang, ownNodes } from "./collab_i18n.js";

const TAG = "[CollabAttn] i18n";
const BTN_CLASS = "collab-i18n-btn";
const STYLE_ID = "collab-i18n-btn-style";
const BAR_NAME = "collab_i18n_bar";
let _lang = null, booted = false, tries = 0;

function readHostLang() {
    try { const t = String((document.body && document.body.innerText) || "").slice(0, 500); if (/运行|任务队列|工作流程|图形|显存/.test(t)) return "zh"; } catch (e) {}
    try { const h = document.documentElement && document.documentElement.getAttribute("lang"); if (h) return h; } catch (e) {}
    try { if (globalThis.Comfy && Comfy.Locale) return Comfy.Locale; } catch (e) {}
    return "";
}
function readStored() { try { return globalThis.localStorage?.getItem(LANG_KEY) || ""; } catch (e) { return ""; } }
export function currentLang() {
    if (readStored()) { if (_lang == null) _lang = normLang(readStored()); return _lang; }
    return normLang(defaultLang(readHostLang));
}
export function setLang(v) {
    const L = normLang(v); _lang = L;
    try { globalThis.localStorage?.setItem(LANG_KEY, L); } catch (e) {}
    applyAll(); paintAll();
    try { window.dispatchEvent(new CustomEvent(LANG_EVENT, { detail: { lang: L } })); } catch (e) {}
    console.info("%s: lang -> %s", TAG, L); return L;
}
export function clearLangOverride() {
    _lang = null; try { globalThis.localStorage?.removeItem(LANG_KEY); } catch (e) {}
    applyAll(); paintAll();
    try { window.dispatchEvent(new CustomEvent(LANG_EVENT, { detail: { lang: currentLang() } })); } catch (e) {}
    return currentLang();
}
export function toggleLang() { return setLang(currentLang() === "zh" ? "en" : "zh"); }
function applyAll() {
    let n = 0;
    try { for (const node of ownNodes(app?.graph?._nodes)) { try { applyLang(node, currentLang()); n += 1; } catch (e) {} } if (n) app?.canvas?.setDirty(true, true); } catch (e) {}
    return n;
}

function ensureStyle() {
    try {
        if (document.getElementById(STYLE_ID)) return;
        const st = document.createElement("style"); st.id = STYLE_ID;
        st.textContent = `.${BTN_CLASS}::before{content:'EN'}` + `.${BTN_CLASS}.zh::before{content:'\\4e2d'}`;
        (document.head || document.documentElement).appendChild(st);
    } catch (e) {}
}
function paintBtn(btn) {
    if (!btn) return; const zh = currentLang() === "zh";
    try { btn.classList.toggle("zh", zh); } catch (e) {}
    btn.style.background = zh ? "#2d6cdf" : "#c0392b";
    btn.title = zh ? "Collaborative Attention: switch to English (this package only)"
        : "Collaborative Attention: 切换到中文（只改本包节点）";
}
const _BTNS = new Set();
function paintAll() { for (const b of Array.from(_BTNS)) paintBtn(b); }
function makeBtn() {
    const btn = document.createElement("button"); btn.type = "button";
    btn.setAttribute("translate", "no"); btn.classList.add("notranslate", BTN_CLASS); ensureStyle();
    btn.style.cssText = "color:#fff;border:1px solid rgba(0,0,0,.35);border-radius:4px;"
        + "width:36px;height:22px;font-size:12px;font-weight:bold;cursor:pointer;"
        + "display:flex;align-items:center;justify-content:center;padding:0;margin:0;"
        + "flex:0 0 auto;user-select:none;transition:filter .15s;";
    btn.onmouseenter = () => (btn.style.filter = "brightness(1.2)");
    btn.onmouseleave = () => (btn.style.filter = "none");
    btn.onclick = (e) => { e.stopPropagation(); try { toggleLang(); } catch (err) {} };
    paintBtn(btn); _BTNS.add(btn); return btn;
}
function mountBtn(node) {
    if (!node || !NODES[String(node.type || "")]) return false;
    if (node.__collabBar) return false;
    try {
        const bar = document.createElement("div");
        bar.style.cssText = "display:flex;align-items:center;gap:6px;padding:2px 10px;";
        bar.appendChild(makeBtn());
        for (const ev of ["pointerdown", "mousedown", "dblclick", "keydown", "click"]) bar.addEventListener(ev, e => e.stopPropagation());
        node.addDOMWidget(BAR_NAME, "custom", bar, { serialize: false, hideOnZoom: false, getMinHeight: () => 28 });
        node.__collabBar = bar; return true;
    } catch (e) { console.warn("%s: 节点 DOM 组件不支持，翻译仍生效", TAG, e); return false; }
}
function mountAllBtns() { let n=0; for (const node of ownNodes(app?.graph?._nodes)) if (mountBtn(node)) n+=1; return n; }
function guard() {
    try { applyAll(); mountAllBtns(); } catch (e) {}
    try {
        for (const node of ownNodes(app?.graph?._nodes)) for (const w of (node.widgets || [])) {
            if (!w) continue;
            if (w.__collabWant !== undefined && w.label !== w.__collabWant) w.label = w.__collabWant;
        }
    } catch (e) {}
}
function bootstrap(why) {
    if (booted) return;
    try {
        if (!document.body || !app || !app.graph) { if (tries++ < 60) setTimeout(() => bootstrap("retry"), 500); return; }
        booted = true; applyAll(); mountAllBtns(); setInterval(guard, 1500);
        try { app.graph?.onGraphChanged?.(() => { applyAll(); mountAllBtns(); }); } catch (e) {}
        console.info("%s: 就绪 lang=%s 本包节点=%d (%s)", TAG, currentLang(), ownNodes(app?.graph?._nodes).length, why);
    } catch (e) { console.error(TAG, "启动异常（翻译不可用）", e); }
}
app.registerExtension({
    name: "collabattn.i18n",
    async setup() { bootstrap("setup"); },
    nodeCreated(node) { try { if (!NODES[String(node?.type || "")]) return; applyLang(node, currentLang()); mountBtn(node); } catch (e) {} },
});
bootstrap("module");
try {
    globalThis.COLLAB_LANG = { get: currentLang, set: setLang, toggle: toggleLang, clear: clearLangOverride, apply: applyAll, nodes: NODES,
        graph: () => app?.graph, loadGraph: (wf) => app.loadGraphData(wf), where: () => ({ booted, lang: currentLang(), nodes: ownNodes(app?.graph?._nodes).length, buttons: _BTNS.size }) };
} catch (e) {}
