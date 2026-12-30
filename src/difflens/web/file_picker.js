"use strict";

/*
 * File picker: the same field as the model picker, for a prompt suite or an eval file. Open, it shows one folder, and the text
 * filters it or gives a full path. A path without a folder at its start counts from where the server started.
 */
FL.ICONS.file = "M4 2h5l3.5 3.5V14H4zM9 2v3.5h3.5";

FL.FilePicker = class FilePicker extends FL.ModelPicker {
  /** `kind` is "suite" or "results", and `types` are the entries of the system dialog. `takenBy(ref, picker)` is as in ModelPicker. */
  constructor({ kind, types, api, takenBy = () => undefined, ...rest }) {
    const source = { models: () => [], hosts: () => [{ host: "local" }], limit: () => null, reload() {}, takenBy, api };
    super({ placeholder: "Choose a file", hint: "Type a path, or go to its folder", source, ...rest });
    Object.assign(this, { kind, types, folder: "~/" });
  }

  nameOf(ref) { return ref.split("/").pop(); }

  isChoice(entry) { return Boolean(entry.is_file); }

  browseUrl(host, path) { return `${super.browseUrl(host, path)}&files=${this.kind}`; }

  /** The typed text as a path that names a folder, or null for a word, a folder, or the top of a disk. */
  typedRef() {
    const text = this.input.value.trim();
    if (!text.includes("/") || text.endsWith("/")) return null;
    const ref = FL.models.parsePath(text) ? text : `./${text}`;
    return this.isPlainFolder(ref) ? null : ref;
  }

  open(text) {
    if (!this.isOpen) this.folder = (this.ref && FL.ModelPicker.split(this.ref).folder) || FilePicker.lastFolder || "~/";
    super.open(text);
  }

  go(text) {
    if (text.endsWith("/")) this.folder = text;
    super.go(text.endsWith("/") ? "" : text);
  }

  /** A word filters the open folder. */
  searchGroups(text) { return this.folderGroups({ host: "local", prefix: "", path: `${text.includes("/") ? "./" : this.folder}${text}` }); }

  folderGroups(where) {
    const out = super.folderGroups(where);
    const { folder } = FL.ModelPicker.split(where.path);
    if (out.groups.length) out.groups[0].title = FL.models.nearPlace(FL.models.shortPath(folder.replace(/(.)\/$/, "$1")));
    return out;
  }

  folderRow(entry, base, typed) {
    if (!entry.is_file) return super.folderRow({ ...entry, is_checkpoint: false }, base, typed);
    const ref = base + entry.name;
    const run = () => this.pick(ref);
    return {
      key: ref, name: entry.name, title: ref, icon: "file", facts: [FL.models.size(entry.size_bytes)].filter(Boolean), when: `saved ${FL.timeAgo(entry.saved_at)}`,
      isChosen: ref === this.ref, takenBy: this.source.takenBy(ref, this), run, complete: typed && entry.name !== typed ? run : null,
    };
  }

  openFolder({ listing, folder, rows }) {
    const parent = folder !== "/" && { key: "up", name: "Parent folder", icon: "up", run: () => this.go(FL.ModelPicker.parentOf(folder)) };
    const chosen = rows.findIndex((row) => row.isChosen);
    const free = rows.findIndex((row) => !row.takenBy);
    return {
      message: listing.entries.some((e) => e.is_file) ? null : `No ${this.kind === "suite" ? ".jsonl, .json, or .yaml" : ".jsonl or .json"} files in this folder`,
      groups: [{ rows: [parent, ...rows].filter(Boolean) }], first: rows.length ? Math.max(0, chosen >= 0 ? chosen : free) + (parent ? 1 : 0) : 0,
    };
  }

  noFolder({ name, here }) { return { message: `There is no file “${name}” in ${here}`, isBad: true, groups: [] }; }

  actionRows() {
    return [
      FL.desktop.available && { name: "Choose file…", icon: "folder", run: () => this.chooseFile() },
      this.ref && { name: "Edit current path", icon: "note", run: () => { this.go(this.ref); this.isTyped = true; } },
    ].filter(Boolean).map((row) => ({ ...row, key: row.name, isAction: true }));
  }

  async chooseFile() {
    this.close();
    try {
      const chosen = await FL.desktop.pickFile(`Choose ${this.label}`, this.types, this.ref || this.folder);
      if (chosen) this.pick(chosen); else this.focus();
    } catch (err) {
      this.open();
      this.say(`The system file dialog did not open. ${err.message || err}`, true);
    }
  }
};
