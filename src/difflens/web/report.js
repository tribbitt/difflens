"use strict";

/* Offline report: top bar and run view. export_html.py puts this file last. Nothing here uses the network. */
(() => {
  const { h, s, icon, fill, prefs } = FL;
  const run = JSON.parse(document.getElementById("difflens-bundle").textContent);
  const { a, b } = FL.explain.names(run);

  const mark = s("svg", { viewBox: "0 0 20 20", "aria-hidden": "true" },
    s("rect", { class: "is-a", x: 1.5, y: 1.5, width: 11.5, height: 11.5, rx: 3 }), s("rect", { class: "is-b", x: 7, y: 7, width: 11.5, height: 11.5, rx: 3 }));
  const model = (key, name) => h("span", { class: "report-model", title: `Model ${key.toUpperCase()}: ${run[`model_${key}`].raw}` }, FL.charts.side(key), h("span", { class: "truncate" }, name));
  const themeText = "Switch between light and dark";
  const theme = h("button", { type: "button", class: "btn btn-icon", title: themeText, "aria-label": themeText, onclick: prefs.flipTheme }, icon("theme"));

  fill(document.querySelector(".topbar"),
    h("span", { class: "report-brand" }, mark, "DiffLens"),
    h("div", { class: "report-pair" }, model("a", a), h("span", { class: "muted" }, "→"), model("b", b)),
    h("div", { class: "spacer" }),
    h("span", { class: "report-meta", title: run.run_id }, new Date(run.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })), FL.controls.viewMenu({ isLive: false }), theme);

  new FL.RunView(document.getElementById("run-view"), run, { mode: "report", api: null });
})();
