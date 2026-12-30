"use strict";

/*
 * Select, menu, popover and help button. Shared by the live app and the offline report. Load it after core.js.
 *
 * Each floating part uses the browser's popover layer, so it shows above dialogs, and a click outside closes it.
 */
(() => {
  const { h, icon, fill } = FL;
  let count = 0;

  /** Place a floating part next to its button, or another `anchor`, inside the window. */
  function place(panel, anchor) {
    const at = anchor.getBoundingClientRect();
    const box = panel.getBoundingClientRect();
    const isBelow = at.bottom + 4 + box.height <= innerHeight - 8;
    panel.style.left = `${Math.max(8, Math.min(at.left, innerWidth - box.width - 8))}px`;
    // Above the anchor, the part holds on to its bottom edge, so it grows up when its content comes in late.
    panel.style.top = isBelow ? `${at.bottom + 4}px` : "auto";
    panel.style.bottom = isBelow ? "auto" : `${Math.max(8, Math.min(innerHeight - at.top + 4, innerHeight - box.height - 8))}px`;
  }

  /**
   * Tie a floating part to its button. The caller adds both to the page. `beforeOpen` runs before the part shows, and
   * `onOpen` after it has its place. The part goes next to `anchor`. Returns `panel`.
   */
  function popover(button, panel, { beforeOpen, onOpen, anchor = button } = {}) {
    let whileOpen = null;
    const close = () => { if (panel.matches(":popover-open")) panel.hidePopover(); };

    panel.id ||= `pop-${++count}`;
    panel.setAttribute("popover", "auto");
    button.setAttribute("popovertarget", panel.id);
    button.setAttribute("aria-controls", panel.id);
    button.setAttribute("aria-expanded", "false");

    panel.addEventListener("beforetoggle", (ev) => {
      if (ev.newState !== "open") return;
      panel.style.visibility = "hidden"; // until it has its place
      beforeOpen?.();
    });
    panel.addEventListener("toggle", (ev) => {
      const isOpen = ev.newState === "open";
      button.setAttribute("aria-expanded", String(isOpen));
      whileOpen?.abort();
      if (!isOpen) return;
      place(panel, anchor);
      panel.style.visibility = "";
      onOpen?.();
      // The part does not move with its button, so close it when the button can move.
      whileOpen = new AbortController();
      const { signal } = whileOpen;
      window.addEventListener("resize", close, { signal });
      document.addEventListener("scroll", (e) => { if (!panel.contains(e.target)) close(); }, { signal, capture: true, passive: true });
    });
    // Escape closes only this part, and not the dialog or the X-ray behind it.
    for (const el of [button, panel]) {
      el.addEventListener("keydown", (ev) => {
        if (ev.key !== "Escape" || !panel.matches(":popover-open")) return;
        ev.stopPropagation();
        ev.preventDefault();
        close();
        button.focus();
      });
    }
    return panel;
  }

  /**
   * The list under a select or a menu button. The list has the focus while it is open, and `aria-activedescendant`
   * names the marked row. A row is `{ text, note, state }`, where `state` holds the ARIA attributes of the row.
   * Returns the list and `refresh`, which draws the rows again if the list is open.
   */
  function rowList(button, { label, role, rowRole, getRows, onPick, anchor = button }) {
    const list = h("ul", { class: "menu", role, tabindex: -1, "aria-label": label });
    let rows = [];
    let at = 0;
    let typed = "";
    let typedAt = 0;

    function mark(index) {
      at = Math.max(0, Math.min(rows.length - 1, index));
      [...list.children].forEach((li, i) => li.classList.toggle("is-at", i === at));
      const li = list.children[at];
      if (!li) return;
      li.scrollIntoView({ block: "nearest" });
      list.setAttribute("aria-activedescendant", li.id);
    }
    function pick(index) {
      list.hidePopover();
      button.focus();
      if (rows[index]) onPick(index);
    }
    function draw() {
      rows = getRows();
      fill(list, rows.map(({ text, note, state }, i) =>
        h("li", { id: `${list.id}-${i}`, role: rowRole, ...state, onclick: () => pick(i), onpointermove: () => { if (at !== i) mark(i); } },
          icon("check"), h("span", null, text), note !== undefined && note !== null && h("span", { class: "menu-note" }, note))));
    }

    const markChosen = () => mark(rows.findIndex(({ state }) => Object.values(state).includes("true")));
    const refresh = () => { if (list.matches(":popover-open")) { draw(); markChosen(); } };

    popover(button, list, {
      anchor,
      beforeOpen: draw,
      onOpen() {
        list.style.minWidth = `${anchor.offsetWidth}px`;
        place(list, anchor);
        list.focus();
        markChosen();
      },
    });
    button.addEventListener("keydown", (ev) => {
      if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
      ev.preventDefault();
      ev.stopPropagation();
      if (!button.disabled) list.showPopover();
    });
    list.addEventListener("keydown", (ev) => {
      if (ev.metaKey || ev.ctrlKey) return;
      if (ev.key === "Tab") { list.hidePopover(); button.focus(); return; } // the browser then moves to the next control
      ev.stopPropagation(); // keep letters and arrows away from the workspace shortcuts
      const to = { ArrowDown: at + 1, ArrowUp: at - 1, PageDown: at + 10, PageUp: at - 10, Home: 0, End: rows.length - 1 }[ev.key];
      if (to !== undefined) { ev.preventDefault(); mark(to); return; }
      if (ev.timeStamp - typedAt > 700) typed = "";
      if (ev.key === "Enter" || (ev.key === " " && !typed)) { ev.preventDefault(); pick(at); return; }
      if (ev.key.length !== 1) return;
      ev.preventDefault();
      typed += ev.key.toLowerCase();
      typedAt = ev.timeStamp;
      const hit = rows.findIndex(({ text }) => String(text).toLowerCase().startsWith(typed));
      if (hit >= 0) mark(hit);
    });
    return { list, refresh };
  }

  /**
   * Select box. `options` is a list of `[value, text, note]`. `name` adds it to forms, and `cls` "is-quiet" removes
   * the border. The element has `value`, `disabled` and `setOptions(options, value)`. When the user picks another
   * value, it calls `onChange(value)` and sends `input` and `change`. Setting `value` from code does neither.
   */
  function select({ label, options, value, name, onChange, cls }) {
    const text = h("span", { class: "select-text" });
    const button = h("button", { type: "button", class: "select-button", "aria-haspopup": "listbox" }, text, icon("updown"));
    const input = name ? h("input", { type: "hidden", name }) : null;
    let items = [];
    let current;

    const { list, refresh } = rowList(button, {
      label, role: "listbox", rowRole: "option",
      getRows: () => items.map(([v, itemText, note]) => ({ text: itemText, note, state: { "aria-selected": String(v === current) } })),
      onPick(index) {
        const next = items[index][0];
        if (next === current) return;
        show(next);
        onChange?.(next);
        for (const type of ["input", "change"]) root.dispatchEvent(new Event(type, { bubbles: true }));
      },
    });
    const root = h("div", { class: `select ${cls || ""}` }, button, list, input);

    /** Show `next`, or the first option if `next` is not in the list. */
    function show(next) {
      const found = items.find(([v]) => String(v) === String(next)) || items[0];
      current = found ? found[0] : "";
      text.textContent = found ? found[1] : "";
      button.setAttribute("aria-label", `${label}: ${text.textContent}`);
      if (input) input.value = current;
    }
    root.setOptions = (next, keep = current) => { items = next; show(keep); refresh(); };
    Object.defineProperties(root, {
      value: { get: () => current, set: show },
      disabled: { get: () => button.disabled, set: (isOff) => { button.disabled = isOff; } },
    });
    root.setOptions(options, value);
    return root;
  }

  /**
   * Menu under any button. `items` is a list, or a function that returns one each time the menu opens, of
   * `{ text, note, checked, onPick }`. A row with `checked` true or false shows a check mark when it is on.
   * The menu goes under `anchor` and is as wide, which is the button if you leave it out. Returns the button and the menu
   * in one element. Add that element to the page, not the button.
   */
  function menu(button, { label, items, anchor }) {
    let current = [];
    button.setAttribute("aria-haspopup", "menu");
    const { list } = rowList(button, {
      label, role: "menu", rowRole: "menuitem", anchor,
      getRows() {
        current = typeof items === "function" ? items() : items;
        return current.map(({ text, note, checked }) =>
          ({ text, note, state: checked === undefined ? {} : { role: "menuitemcheckbox", "aria-checked": String(checked) } }));
      },
      onPick: (index) => current[index].onPick?.(),
    });
    return h("div", { class: "select" }, button, list);
  }

  /**
   * A "?" button that opens a card with the text of `FL.explain.GLOSSARY[key]`. `opts` can replace the `title`,
   * `text` and `technical` name, for help that is not in the glossary.
   */
  function helpButton(key, opts = {}) {
    const read = () => ({ ...FL.explain?.GLOSSARY?.[key], ...opts });
    const title = read().title;
    const button = h("button", { type: "button", class: "help", "aria-label": title ? `Help: ${title}` : "Help" });
    const card = h("div", { class: "popover", role: "note" });
    popover(button, card, {
      beforeOpen() {
        const { title: name, text, technical } = read();
        fill(card, h("h3", null, name || "Help"), h("p", null, text || "There is no help text for this term."),
          technical && technical !== name && h("p", { class: "popover-term" }, `Technical name: ${technical}`));
      },
    });
    // The button can be in a row or a <summary> that reacts to clicks. A click on the card must not reach it.
    card.addEventListener("click", (ev) => ev.preventDefault());
    return h("span", { class: "help-wrap", onclick: (ev) => ev.stopPropagation() }, button, card);
  }

  FL.controls = { select, menu, segmented: FL.segmented, popover };
  FL.select = select;
  FL.helpButton = helpButton;
})();
