"use strict";
/* CIPOC workbench -- shell, data indexing, routing and shared helpers.
 *
 * Input is one JSON file: a canonical OrchestratorRunResult. Nothing here
 * re-implements orchestration logic; every status, reason and value is read
 * from the state as recorded. The one thing the UI derives is *presentation*
 * grouping (waves, per-group roll-ups), which is layout, not a decision.
 *
 * All model- and note-produced text reaches the DOM through h(), which sets
 * textContent -- never innerHTML -- so nothing in the state can inject markup.
 */

const STATE_URL = "case_state.json";

/* ------------------------------------------------------------- DOM helpers */

function h(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "html") throw new Error("h(): raw HTML is not allowed");
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    /* Not Object.assign: assigning null to a dataset property stringifies it,
       so `{annotated: null}` yields data-annotated="null" -- present, and matched
       by every [data-annotated] selector. Skip absent keys the same way the
       top-level props above do. */
    else if (key === "dataset") {
      for (const [name, item] of Object.entries(value)) {
        if (item === null || item === undefined || item === false) continue;
        node.dataset[name] = item;
      }
    }
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const $ = (sel) => document.querySelector(sel);
const clear = (node) => { while (node.firstChild) node.removeChild(node.firstChild); return node; };

/* The lens the control room opens on, and the fallback whenever a stored or
   requested one is unavailable. There is only ever one other (accuracy, and
   only with a reference file loaded), so most runs never show a toggle. */
const DEFAULT_LENS = "confidence";

/* --------------------------------------------------------------- run state */

const App = {
  schemaVersion: null,
  runSource: "",
  activation: 0,
  loadGeneration: 0,
  truthGeneration: 0,
  run: {},
  case: {},
  inputs: {},
  corpus: {},
  observability: {},
  view: "variables",
  mode: "control",
  grouped: true,
  selection: null,          // {kind: 'note'|'group'|'variable'|'telemetry', id}
  noteFilter: "",
  varFilter: "",
  sort: { key: "item_id", dir: 1 },

  truth: new Map(),         // item_id (number) -> expected value (string)
  truthSource: null,        // where the reference file came from, for the chrome

  lens: DEFAULT_LENS,       // which metric the control room colours by
  classFilter: new Set(),   // lens classes the legend has narrowed to; empty = all

  feedback: { variable: {}, group: {}, note: {} },
  feedbackDraft: new Map(),  // kind:id -> unsaved edits, kept across re-renders
  feedbackWritable: false,   // false under a plain static server
  feedbackStatus: "unavailable",
  feedbackReason: "No run loaded.",
  feedbackGeneration: 0,
  feedbackPending: new Map(),
  feedbackErrors: new Map(),

  notes: new Map(),         // note_id (string) -> ProcessedClinicalNote
  noteDigests: new Map(),
  descriptors: {},
  groups: [],               // TargetGroup[], in configured order
  groupById: new Map(),
  results: new Map(),       // item_id (number) -> CaseVariableResult
  variables: [],            // flattened {item_id, name, group_id, result, requested, ssf?}
  groupOfItem: new Map(),
  ssfEquivalents: new Map(), // SSF item_id -> case.ssf_equivalents record
  replacedBy: new Map(),     // requested item_id -> the SSF records standing in for it
  unrequestedKeys: new Map(), // unrequested item_id -> its telemetry key
  exchanges: {},
  noteSelections: {},       // note_selection, keyed group:<id>
  attempts: {},
};

const STATUS = {
  extracted:       { label: "Extracted" },
  structured_data: { label: "Structured" },
  default_code:    { label: "Default code" },
  not_found:       { label: "Not found" },
  not_applicable:  { label: "Not applicable" },
  blocked:         { label: "Blocked" },
  error:           { label: "Error" },
  pending:         { label: "Pending" },
};
const statusLabel = (s) => (STATUS[s] || { label: s }).label;

/* A case-level determination, such as a reportability checkpoint, closes the
 * variables still pending as not applicable and flags them `stopped_by`. The
 * evidence is recorded once, on the case (`reportability_stop`), so a stopped
 * variable shows the flag in place of its status and has no reason of its own. */
const STOP = {
  not_reportable: { label: "Not reportable" },
};
const stopLabel = (s) => (STOP[s] || { label: String(s).replace(/_/g, " ") }).label;
const resultLabel = (result) => (result.stopped_by ? stopLabel(result.stopped_by) : statusLabel(result.status));
const resultReason = (result) => result.reason || (result.stopped_by ? stopLabel(result.stopped_by) : null);

/* A `default_code` value wasn't read from the notes: the case is finalized with
 * the item's no-value code (absent) or unknown code, for the reason its basis
 * names. Its extraction, when there is one, is the null it replaced. */
const DEFAULT_KIND = { absent: "no-value code", unknown: "unknown code" };
const DEFAULT_BASIS = {
  not_mentioned: "the notes don't mention it",
  unsettled: "the notes discuss it without settling a code",
  gate_unmet: "its group's corpus gate wasn't met",
};
const defaultSummary = (result) => result.status !== "default_code" ? null
  : (DEFAULT_KIND[result.default_kind] || result.default_kind) + ", because "
    + (DEFAULT_BASIS[result.default_basis] || result.default_basis);
const isGateClosed = (result) => result.status === "not_applicable"
  || (result.status === "default_code" && result.default_basis === "gate_unmet");

const CONFIDENCE_LEVELS = ["max", "high", "medium", "low"];

const hasValue = (result) => result.value != null && result.value !== "";

/* ----------------------------------------------------------------- lenses
 *
 * A bubble's dot and outline answer whichever question the result actually
 * raises: for a coded value, how far to trust it (confidence); for an empty
 * one, why it is empty (status), drawn hollow so the two never read alike.
 * That is one reading, not two -- `extracted` and `not found` are not rival
 * answers to the same question, and no variable is ever eligible for both
 * halves. Splitting them across two tabs made the reader toggle to learn
 * something the single dot had already told them.
 *
 * The lens picks between *metrics that genuinely compete for the same pixel*:
 * this one and, when a reference file is loaded, the ground-truth verdict.
 * With no reference file there is nothing to choose and the toggle is hidden.
 *
 * Each entry answers three questions and nothing else: which classes exist and
 * in what order (`classes`), what a class is called (`labelFor`), and which
 * class a variable falls in (`reading`). `classFor` maps a class to its CSS
 * class -- per class, not per lens, because this lens draws from two ramps.
 *
 * `classes` is a thunk because the accuracy lens reads VERDICTS out of
 * truth.js, which is a later <script> -- the binding does not exist yet when
 * this object is built, only by the time anything renders.
 */
const LENSES = {
  confidence: {
    label: "Confidence",
    /* Confidence levels first, best to worst, then the reasons a variable has
       no value to rate. Zero-count classes are dropped by lensTally, so the
       legend only ever spells out the halves this run actually produced. */
    classes: () => CONFIDENCE_LEVELS.concat(Object.keys(STATUS)),
    classFor: (cls) => (CONFIDENCE_LEVELS.includes(cls) ? "c-" : "s-") + cls,
    /* Lower-cased: the legend sets the confidence terms beside the status ones
       in one row, and STATUS.label is title-cased for the table's own column. */
    labelFor: (cls) => (CONFIDENCE_LEVELS.includes(cls) ? cls : statusLabel(cls).toLowerCase()),
    /* `structured_data` carries a value but never an extraction, so it has no
       rating to show and falls through to its status colour -- filled, because
       it does hold a value. A `default_code` does the same: its extraction's
       confidence belongs to the null it replaced, not to the code. */
    reading: (entry) => {
      const level = (entry.result.extraction || {}).presence_confidence;
      return hasValue(entry.result) && entry.result.status !== "default_code"
        && CONFIDENCE_LEVELS.includes(level)
        ? level : entry.result.status;
    },
    /* What a screen reader says for a bubble. Separate from labelFor because
       the legend wants the bare term and speech wants the sentence. */
    aria: (cls) => (CONFIDENCE_LEVELS.includes(cls) ? cls + " confidence" : statusLabel(cls)),
    available: () => true,
  },
  accuracy: {
    label: "Accuracy",
    classes: () => VERDICTS,
    classFor: (cls) => "m-" + cls,
    labelFor: (cls) => VERDICT_LABEL[cls],
    reading: (entry) => verdictFor(entry).verdict,
    aria: (cls) => "verdict " + VERDICT_LABEL[cls],
    available: () => hasTruth(),
    /* The one lens whose indicator is a glyph rather than a dot, and it has to
       be. Its two most consequential classes are `match` and `mismatch` --
       correct and wrong -- which are green and red, dE 2.2 under deuteranopia:
       indistinguishable. Both carry a value, so the hollow rule cannot separate
       them either. Shape is the channel that survives, and these verdicts
       already had a designed glyph vocabulary. It rides in the indicator column
       the dot would have used, so this costs no width and shifts nothing. */
    mark: (cls) => VERDICT_MARK[cls],
  },
};

/* True only when there is a real choice to offer. */
const lensChoices = () => Object.keys(LENSES).filter((id) => LENSES[id].available());

const activeLens = () => LENSES[App.lens] || LENSES[DEFAULT_LENS];

/* {key, cls, hollow} for one App.variables entry under a lens.
 *
 * `hollow` means exactly one thing under both lenses -- this variable holds no
 * value. It is what tells the confidence half of a reading from the status
 * half at a glance, and it is the secondary encoding the ramps need where
 * colour alone fails under CVD: `missed` vs `mismatch`, `not_found` vs
 * `structured_data`. */
function indicatorFor(entry, lensId) {
  const lens = LENSES[lensId] || LENSES[DEFAULT_LENS];
  const key = lens.reading(entry);
  return {
    key,
    cls: lens.classFor(key),
    hollow: !hasValue(entry.result),
    mark: lens.mark ? lens.mark(key) : null,
  };
}

/* The status dot for the table and the detail pane. Those two show every axis
   at once in labelled columns, so their dot is fixed on status and does NOT
   follow the lens -- the lens is the control room's way of choosing what to
   show, and a table has no such shortage of room. */
const statusDot = (result) =>
  "s-" + result.status + (hasValue(result) ? "" : " hollow");

/* Counts per class for the active lens, in the lens's own order, dropping the
   classes this run never produced -- the legend then shows what actually
   happened rather than the vocabulary in the abstract. */
function lensTally(lensId) {
  const lens = LENSES[lensId] || LENSES[DEFAULT_LENS];
  const counts = new Map();
  for (const entry of App.variables) {
    const { key, hollow } = indicatorFor(entry, lensId);
    const row = counts.get(key) || { key, count: 0, valued: 0 };
    row.count += 1;
    if (!hollow) row.valued += 1;
    counts.set(key, row);
  }
  return lens.classes()
    .filter((cls) => counts.has(cls))
    .map((cls) => ({
      ...counts.get(cls),
      label: lens.labelFor(cls),
      cls: lens.classFor(cls),
      mark: lens.mark ? lens.mark(cls) : null,
    }));
}

/* The legend narrows the grid to one or more classes; it ANDs with the text
   filter rather than replacing it. */
function passesLens(entry) {
  if (!App.classFilter.size) return true;
  return App.classFilter.has(indicatorFor(entry, App.lens).key);
}

/* ------------------------------------------------------------------ index */

const isRecord = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
const canonicalRunId = (value) => typeof value === "string" && value.length === 36 &&
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/.test(value);

function normalizeRunResult(result) {
  if (!result || typeof result !== "object" || Array.isArray(result)) {
    throw new Error("Expected an OrchestratorRunResult JSON object.");
  }
  if (!["1.0", "1.1", "1.2", "1.3", "1.4"].includes(result.schema_version)) {
    const version = result.schema_version == null ? "missing" : String(result.schema_version);
    throw new Error("Unsupported schema_version " + version + "; expected 1.0, 1.1, 1.2, 1.3 or 1.4.");
  }

  for (const domain of ["run", "case", "inputs", "corpus", "observability"]) {
    if (!result[domain] || typeof result[domain] !== "object" || Array.isArray(result[domain])) {
      throw new Error("OrchestratorRunResult is missing the " + domain + " object.");
    }
  }
  if (result.run.status !== "completed") throw new Error("Only completed run artifacts can be loaded.");
  if (!canonicalRunId(result.run.run_id)) throw new Error("Expected run.run_id to be a canonical lowercase UUID.");

  // Check containers consumed by indexing and renderers, not clinical decisions.
  const object = (value, name) => {
    if (!isRecord(value)) throw new Error(name + " must be an object.");
    return value;
  };
  const array = (value, name) => {
    if (!Array.isArray(value)) throw new Error(name + " must be an array.");
    return value;
  };
  const records = (value, name) => Object.values(object(value, name)).map((v) => object(v, name + " entry"));
  const list = (value, name) => array(value, name).map((v) => object(v, name + " entry"));
  const text = (value, name) => {
    if (typeof value !== "string") throw new Error(name + " must be text.");
  };
  const texts = (value, keys, name) => {
    for (const key of keys) if (value[key] != null) text(value[key], name + "." + key);
  };
  const identifier = (value, name) => {
    if (typeof value !== "string" && !Number.isSafeInteger(value)) throw new Error(name + " must be a string or integer ID.");
  };
  const textList = (value, name) => array(value, name).forEach((v) => text(v, name + " entry"));
  const optionalArrays = (value, keys, name) => {
    for (const key of keys) if (value[key] != null) textList(value[key], name + "." + key);
  };
  const idArrays = (value, keys, name) => {
    for (const key of keys) if (value[key] != null) {
      array(value[key], name + "." + key).forEach((v) => identifier(v, name + "." + key));
    }
  };
  const evidence = (value, name) => {
    texts(value, ["value", "explanation", "presence_confidence", "confidence", "affected_tissue", "status",
      "behavior", "diagnostic_certainty"], name);
    if (value.most_important_note != null) identifier(value.most_important_note, name + ".most_important_note");
    for (const key of ["spans", "evidence"]) if (value[key] != null) {
      for (const span of list(value[key], name + "." + key)) {
        identifier(span.note_id, "span.note_id");
        texts(span, ["text"], "span");
      }
    }
    optionalArrays(value, ["validation_errors"], name);
  };
  texts(result.run, ["started_at", "finished_at"], "run");
  for (const group of list(result.inputs.target_variables, "inputs.target_variables")) {
    if (typeof group.group_id !== "string" || !group.group_id) throw new Error("A target group needs a group_id.");
    text(group.name, "group.name");
    texts(group, ["stage"], "group");
    for (const variable of list(group.variables, "group.variables")) {
      if (!Number.isSafeInteger(variable.item_id)) throw new Error("A variable needs an integer item_id.");
      text(variable.name, "variable.name");
    }
    optionalArrays(group, ["gate", "depends_on"], "group");
    if (group.note_filter != null) optionalArrays(object(group.note_filter, "note_filter"),
      ["note_types", "keywords", "cancer_status"], "note_filter");
    if (group.applies_to != null) object(group.applies_to, "applies_to");
  }
  for (const value of records(result.case.variable_results, "case.variable_results")) {
    text(value.status, "variable result.status");
    texts(value, ["value", "reason", "stopped_by"], "variable result");
    idArrays(value, ["blocking_item_ids"], "variable result");
    if (value.extraction != null) {
      const extraction = object(value.extraction, "extraction");
      evidence(extraction, "extraction");
      /* Histology (522) from the two-step extraction, in 1.3 artifacts. */
      if (extraction.histology != null) {
        const choice = object(extraction.histology, "extraction.histology");
        optionalArrays(choice, ["families", "blocks"], "extraction.histology");
        texts(choice, ["reasoning"], "extraction.histology");
      }
    }
  }
  /* CS Site-Specific Factors extracted in place of requested items, in 1.3
     artifacts. Each keys its own result, which no group requested. */
  if (result.case.ssf_equivalents != null) {
    for (const [key, record] of Object.entries(object(result.case.ssf_equivalents, "case.ssf_equivalents"))) {
      object(record, "ssf_equivalents entry");
      if (!Number.isSafeInteger(record.item_id) || String(record.item_id) !== key) {
        throw new Error("An SSF equivalent needs an integer item_id matching its key.");
      }
      text(record.label, "ssf_equivalents.label");
      text(record.name, "ssf_equivalents.name");
      for (const itemId of array(record.replaces, "ssf_equivalents.replaces")) {
        if (!Number.isSafeInteger(itemId)) throw new Error("ssf_equivalents.replaces must list integer item IDs.");
      }
      optionalArrays(record, ["schemas"], "ssf_equivalents");
      texts(record, ["group_id"], "ssf_equivalents");
    }
  }
  for (const note of records(result.corpus.note_corpus, "corpus.note_corpus")) {
    identifier(note.note_id, "note.note_id");
    texts(note, ["content", "date", "note_type", "summary"], "note");
    optionalArrays(note, ["cancer_status", "flags"], "note");
    if (note.concepts != null) for (const c of records(note.concepts, "note.concepts")) evidence(c, "concept");
    if (note.cancer_mentions != null) for (const m of list(note.cancer_mentions, "cancer_mentions")) evidence(m, "mention");
  }
  if (result.corpus.note_digests != null) for (const digest of records(result.corpus.note_digests, "note_digests")) {
    identifier(digest.note_id, "digest.note_id");
    texts(digest, ["date", "note_type", "summary"], "digest");
  }
  if (result.corpus.note_corpus_descriptors != null) {
    const descriptors = object(result.corpus.note_corpus_descriptors, "note_corpus_descriptors");
    if (descriptors.concepts != null) records(descriptors.concepts, "descriptor concepts");
  }
  if (result.case.case_facts != null) {
    const facts = object(result.case.case_facts, "case_facts");
    texts(facts, ["primary_site", "gross_primary_site", "histology", "behavior", "sex", "date_of_diagnosis"], "case_facts");
    optionalArrays(facts, ["candidate_gross_sites", "candidate_histology_families"], "case_facts");
  }
  texts(result.case, ["fatal_blocker"], "case");
  if (result.case.reportability_stop != null) {
    const stop = object(result.case.reportability_stop, "reportability_stop");
    if (!Number.isSafeInteger(stop.checkpoint)) throw new Error("reportability_stop.checkpoint must be an integer.");
    text(stop.reason, "reportability_stop.reason");
  }
  if (result.case.report != null) {
    const report = object(result.case.report, "report");
    if (report.flags != null) for (const flag of list(report.flags, "report.flags")) texts(flag, ["flag_type", "detail"], "report flag");
  }
  if (result.case.note_selection != null) for (const selection of records(result.case.note_selection, "note_selection")) {
    idArrays(selection, ["requested_item_ids", "candidate_note_ids", "selected_note_ids", "discarded_note_ids"], "note_selection");
    optionalArrays(selection, ["unevaluated_checks"], "note_selection");
    if (selection.rejected_note_ids != null) for (const codes of Object.values(object(selection.rejected_note_ids, "rejected_note_ids"))) {
      textList(codes, "rejected_note_ids codes");
    }
  }
  const telemetry = result.observability;
  texts(telemetry, ["collection_status"], "observability");
  const invocation = (entry) => {
    texts(entry, ["entity_key", "invocation_id", "agent", "node", "model", "error", "mode", "started_at", "finished_at"], "invocation");
    optionalArrays(entry, ["namespace", "usage_reported_fields", "validation_errors"], "invocation");
    if (entry.prompt_messages != null) for (const message of list(entry.prompt_messages, "prompt_messages")) {
      texts(message, ["role", "content"], "prompt message");
    }
    if (entry.usage != null) object(entry.usage, "usage");
    if (entry.candidate != null) evidence(object(entry.candidate, "candidate"), "candidate");
  };
  for (const key of ["llm_exchanges", "variable_attempts"]) {
    if (telemetry[key] == null) continue;
    for (const entries of Object.values(object(telemetry[key], key))) {
      for (const entry of list(entries, key)) {
        invocation(entry);
      }
    }
  }
  for (const key of ["collection_issues", "unattributed_exchanges"]) {
    if (telemetry[key] != null) for (const entry of list(telemetry[key], key)) {
      invocation(entry);
      texts(entry, ["code", "message"], key);
    }
  }
  if (telemetry.llm_usage_summary != null) {
    const summary = object(telemetry.llm_usage_summary, "llm_usage_summary");
    for (const key of ["by_agent", "by_node", "by_model"]) if (summary[key] != null) records(summary[key], key);
  }
  return result;
}

function buildRunState(raw) {
  const result = normalizeRunResult(raw);
  const next = {
    schemaVersion: result.schema_version, run: result.run, case: result.case,
    inputs: result.inputs, corpus: result.corpus, observability: result.observability,
  };

  next.notes = new Map(Object.entries(next.corpus.note_corpus));
  next.noteDigests = new Map(Object.entries(next.corpus.note_digests || {}));
  next.descriptors = next.corpus.note_corpus_descriptors || {};

  next.groups = next.inputs.target_variables;
  next.groupById = new Map(next.groups.map((g) => [g.group_id, g]));

  next.results = new Map(
    Object.entries(next.case.variable_results).map(([k, v]) => [Number(k), v])
  );

  next.variables = [];
  next.groupOfItem = new Map();
  for (const group of next.groups) {
    for (const variable of group.variables) {
      next.groupOfItem.set(variable.item_id, group.group_id);
      next.variables.push({
        item_id: variable.item_id,
        name: variable.name,
        group_id: group.group_id,
        group_name: group.name,
        result: next.results.get(variable.item_id) || { item_id: variable.item_id, status: "pending" },
        requested: true,
      });
    }
  }

  next.exchanges = next.observability.llm_exchanges || {};
  next.noteSelections = next.case.note_selection || {};
  next.attempts = next.observability.variable_attempts || {};
  indexUnrequested(next);
  return next;
}

/* The id and name of the group holding results no requested group lists. */
const OTHER_RESULTS_ID = "not-requested";
const OTHER_RESULTS_NAME = "Other results";

/* Results for items no group requested. A CS Site-Specific Factor extracted in
 * place of a requested item (case.ssf_equivalents, 1.3) joins the group it was
 * extracted with, under the SSF's label and the schemas' name for it. Anything
 * else, with no record or a record naming no known group, goes in one "Other
 * results" group appended after the configured ones, so nothing in
 * variable_results is left unshown. `App.groups` gains that group only when it
 * has members, and `inputs` is never modified: an artifact with only requested
 * results indexes exactly as before. */
function indexUnrequested(next) {
  next.ssfEquivalents = new Map(
    Object.values(next.case.ssf_equivalents || {}).map((record) => [record.item_id, record]));
  next.replacedBy = new Map();
  for (const record of next.ssfEquivalents.values()) {
    for (const itemId of record.replaces) {
      next.replacedBy.set(itemId, [...(next.replacedBy.get(itemId) || []), record]);
    }
  }
  next.unrequestedKeys = new Map();

  const requested = new Set(next.groupOfItem.keys());
  const unrequested = [...new Set([...next.results.keys(), ...next.ssfEquivalents.keys()])]
    .filter((itemId) => !requested.has(itemId))
    .sort((a, b) => a - b);
  if (!unrequested.length) return;

  let otherId = OTHER_RESULTS_ID;
  while (next.groupById.has(otherId)) otherId += "_";
  const other = [];
  for (const itemId of unrequested) {
    const ssf = next.ssfEquivalents.get(itemId) || null;
    const group = ssf && ssf.group_id != null ? next.groupById.get(ssf.group_id) : null;
    const entry = {
      item_id: itemId,
      name: ssf ? ssf.label + " \u00b7 " + ssf.name : "Item " + itemId,
      group_id: group ? group.group_id : otherId,
      group_name: group ? group.name : OTHER_RESULTS_NAME,
      result: next.results.get(itemId) || { item_id: itemId, status: "pending" },
      requested: false,
      ssf,
    };
    next.groupOfItem.set(itemId, entry.group_id);
    next.variables.push(entry);
    if (!group) other.push(entry);
  }
  if (other.length) {
    const group = {
      group_id: otherId, name: OTHER_RESULTS_NAME, synthetic: true,
      variables: other.map((entry) => ({ item_id: entry.item_id, name: entry.name })),
    };
    next.groups = [...next.groups, group];
    next.groupById.set(otherId, group);
  }

  /* Telemetry keys a variable by the group it was extracted with. That's the
     SSF record's group, but a result outside any known group can only be found
     by its item ID. */
  const recorded = [...Object.keys(next.attempts), ...Object.keys(next.exchanges)];
  for (const itemId of unrequested) {
    const suffix = "/variable:" + itemId;
    const expected = "group:" + next.groupOfItem.get(itemId) + suffix;
    const key = recorded.includes(expected) ? expected : recorded.find((k) => k.endsWith(suffix));
    if (key) next.unrequestedKeys.set(itemId, key);
  }
}

const isUnrequested = (entry) => entry.requested === false;
const groupEntries = (groupId) => App.variables.filter((v) => v.group_id === groupId);

/* "3836 FIGO Stage": a requested item by its configured name. */
function requestedLabel(itemId) {
  const entry = App.variables.find((v) => v.item_id === itemId && !isUnrequested(v));
  return entry ? itemId + " " + entry.name : String(itemId);
}

/* How an unrequested result came to be in the run, in one line. */
function unrequestedNote(entry) {
  if (!entry.ssf) return "Not requested; no record says why this result is in the run.";
  return "Not requested; extracted in place of " +
    entry.ssf.replaces.map(requestedLabel).join(" and ") + ".";
}

function indexState(raw) { Object.assign(App, buildRunState(raw)); }

/* Lookups over the recorded observability channels. */
const exchangesFor = (key) => App.exchanges[key] || [];
const noteExchanges = (noteId) => exchangesFor("note:" + noteId);
const groupExchanges = (groupId) => exchangesFor("group:" + groupId);
const variableKey = (itemId) => (App.unrequestedKeys && App.unrequestedKeys.get(itemId)) ||
  "group:" + App.groupOfItem.get(itemId) + "/variable:" + itemId;
const variableExchanges = (itemId) => exchangesFor(variableKey(itemId));
const variableAttempts = (itemId) => App.attempts[variableKey(itemId)] || [];
const noteSelection = (groupId) => App.noteSelections["group:" + groupId] || null;

const hasCapture = () => App.observability.llm_content_captured === true;

const collectionStatus = () => App.observability.collection_status || "unknown";

const TREATMENT_CONCEPTS = ["surgery", "chemotherapy", "radiation", "hormonal_therapy", "immunotherapy"];
const conceptPresence = (concept) => concept?.presence === true ? "present"
  : concept?.presence === false ? "absent" : "unknown (not recorded)";

/* Describe the recorded configuration, not whether the case matches it.
   Keep unfamiliar leaf fields visible while preserving explicit AND/OR groups. */
function applicabilityLabel(restriction) {
  const parts = [];
  for (const [key, value] of Object.entries(restriction || {})) {
    if (value == null || (Array.isArray(value) && !value.length)) continue;
    if (["any_of", "all_of"].includes(key) && Array.isArray(value)) {
      parts.push("(" + value.map(applicabilityLabel).join(key === "any_of" ? " OR " : " AND ") + ")");
    } else {
      parts.push(key.replace(/_/g, " ") + ": " +
        (Array.isArray(value) ? value.join(", ") : typeof value === "object" ? JSON.stringify(value) : String(value)));
    }
  }
  return parts.join(" / ") || "unrestricted";
}

const NOTE_SELECTION_REJECTION_MESSAGES = {
  note_type_mismatch: "Note type did not match the configured note filter.",
  cancer_status_mismatch: "Cancer status did not match the configured note filter.",
  missing_or_invalid_date: "Note date was missing or invalid.",
  outside_date_window: "Note date was outside the configured date window.",
};

const NOTE_SELECTION_UNEVALUATED_MESSAGES = {
  keyword_filter_disabled: "Keyword filtering was configured but was not evaluated.",
  temporal_anchor_unavailable: "The date-window check was not evaluated because no temporal anchor was available.",
};

function presentationMessage(messages, code) {
  return messages[code] || String(code).replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase()) + ".";
}

function rejectionMessage(codes) {
  return (codes || []).map((code) =>
    presentationMessage(NOTE_SELECTION_REJECTION_MESSAGES, code)).join(" ");
}

/* Which groups considered, rejected or selected a note. */
function groupsTouchingNote(noteId) {
  const id = String(noteId);
  const out = [];
  for (const group of App.groups) {
    const sel = noteSelection(group.group_id);
    if (!sel) continue;
    const hit = (list) => (list || []).some((n) => String(n) === id);
    let role = null;
    let reason = null;
    if (hit(sel.selected_note_ids)) role = "selected";
    else if (hit(sel.discarded_note_ids)) {
      role = "discarded proposal";
      reason = "The retriever proposed this ID even though it was not offered.";
    }
    else if (Object.prototype.hasOwnProperty.call(sel.rejected_note_ids || {}, id)) {
      role = "filtered out";
      reason = rejectionMessage(sel.rejected_note_ids[id]);
    } else if (hit(sel.candidate_note_ids)) {
      role = "not selected";
      reason = "Survived the note filter but the retriever did not judge it relevant.";
    }
    if (role) out.push({ group, role, reason });
  }
  return out;
}

/* Variables whose evidence cites a note. */
function variablesCitingNote(noteId) {
  const id = String(noteId);
  return App.variables.filter((v) => {
    const extraction = v.result.extraction || {};
    return (extraction.most_important_note != null && String(extraction.most_important_note) === id) ||
      (extraction.spans || []).some((s) => String(s.note_id) === id);
  });
}

/* ------------------------------------------------------ group roll-up state
 * A roll-up of recorded per-variable statuses. No gate is re-evaluated here;
 * the exclusion reason is read off the variables the orchestrator stamped.
 */
function groupState(group) {
  /* Every result shown in the group, so an SSF extracted in place of the
     group's only requested item keeps the group from reading as excluded. */
  const items = groupEntries(group.group_id).map((v) => v.result);
  const counts = {};
  for (const r of items) counts[r.status] = (counts[r.status] || 0) + 1;

  const total = items.length;
  /* A group its corpus gate closed still reads as excluded when its items took
     their no-value codes: the gate decided them, not the notes. */
  const closed = items.filter(isGateClosed).length;
  const unresolved = (counts.error || 0) + (counts.blocked || 0);
  const coded = (counts.extracted || 0) + (counts.structured_data || 0);

  let kind = "ran";
  let label = "complete";
  if (total > 0 && closed === total) {
    kind = "excluded";
    label = "excluded";
  } else if (counts.pending) {
    label = "pending";
  } else if (unresolved) {
    kind = "problem";
    label = unresolved + " unresolved";
  } else if (coded === 0) {
    label = "nothing coded";
  }

  let reason = null;
  if (kind === "excluded") {
    const first = items.find((r) => resultReason(r));
    reason = first ? resultReason(first) : null;
  }

  return { counts, total, coded, unresolved, kind, label, reason, items };
}

/* Waves follow the runtime's stage order, one per stage, labelled with the
 * stage name. A group with no stage counts as `initial`. The artifact doesn't
 * record the config's stage list, so stages not named here come last, in
 * code-point order. `depends_on` is honoured when the state carries it:
 * dependent groups that list it get their own wave after the other dependents. */
const STAGE_ORDER = ["initial", "histology", "discriminator", "dependent"];

function waves() {
  const stages = new Map();
  const unstaged = [];
  for (const group of App.groups) {
    /* The "Other results" group isn't a configured stage, so it follows every wave. */
    if (group.synthetic) { unstaged.push(group); continue; }
    const stage = group.stage || "initial";
    const gated = stage === "dependent" && (group.depends_on || []).length > 0;
    if (!stages.has(stage)) stages.set(stage, { groups: [], gated: [] });
    stages.get(stage)[gated ? "gated" : "groups"].push(group);
  }
  const rank = (stage) => {
    const index = STAGE_ORDER.indexOf(stage);
    return index < 0 ? STAGE_ORDER.length : index;
  };
  const ordered = [...stages.keys()]
    .sort((a, b) => rank(a) - rank(b) || (a < b ? -1 : a > b ? 1 : 0));
  const list = [];
  for (const stage of ordered) {
    const { groups, gated } = stages.get(stage);
    if (groups.length) list.push({ label: stage, groups });
    if (gated.length) list.push({ label: stage + " \u00b7 after prerequisites", groups: gated });
  }
  const numbered = list.map((wave, position) => ({
    title: "wave " + (position + 1) + " \u00b7 " + wave.label,
    groups: wave.groups,
  }));
  if (unstaged.length) numbered.push({ title: "not requested", groups: unstaged });
  return numbered;
}

/* ---------------------------------------------------------------- tooltip */

const Tooltip = {
  node: null,
  show(target, build) {
    if (!this.node) this.node = $("#tooltip");
    clear(this.node).append(build());
    this.node.hidden = false;
    const box = target.getBoundingClientRect();
    const own = this.node.getBoundingClientRect();
    let left = box.left;
    if (left + own.width > window.innerWidth - 12) left = window.innerWidth - own.width - 12;
    let top = box.bottom + 8;
    if (top + own.height > window.innerHeight - 12) top = box.top - own.height - 8;
    this.node.style.left = Math.max(8, left) + "px";
    this.node.style.top = Math.max(8, top) + "px";
  },
  hide() { if (this.node) this.node.hidden = true; },
};

function hoverable(node, build) {
  node.addEventListener("mouseenter", () => Tooltip.show(node, build));
  node.addEventListener("focus", () => Tooltip.show(node, build));
  node.addEventListener("mouseleave", () => Tooltip.hide());
  node.addEventListener("blur", () => Tooltip.hide());
  return node;
}

/* ----------------------------------------------------------------- theme */

const THEME_KEY = "cipoc-theme";
const storedTheme = () => { try { return localStorage.getItem(THEME_KEY); } catch (err) { return null; } };

const Theme = {
  current: () => (document.documentElement.dataset.theme === "light" ? "light" : "dark"),

  apply(theme) {
    document.documentElement.dataset.theme = theme;
    const next = theme === "light" ? "dark" : "light";
    const button = $("#theme-toggle");
    button.textContent = theme === "light" ? "\u263D" : "\u2600";
    button.title = "Switch to " + next + " theme";
    button.setAttribute("aria-label", button.title);
  },

  toggle() {
    const next = Theme.current() === "light" ? "dark" : "light";
    try { localStorage.setItem(THEME_KEY, next); } catch (err) { /* blocked */ }
    Theme.apply(next);
  },

  /* The head script has already painted the resolved theme; this only labels
   * the control and keeps following the OS until the user states a
   * preference of their own. */
  init() {
    Theme.apply(Theme.current());
    $("#theme-toggle").addEventListener("click", Theme.toggle);
    window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", (e) => {
      if (!storedTheme()) Theme.apply(e.matches ? "light" : "dark");
    });
  },
};

/* --------------------------------------------------------------- routing */

/* Clicking the entity that is already open closes the panel; clicking a
 * different one keeps it open and swaps the contents. Cross-links inside the
 * panel navigate with show() so following one never closes it. */
function select(kind, id) {
  if (isSelected(kind, id)) clearSelection();
  else show(kind, id);
}

function show(kind, id) {
  if (!App.run.run_id) return;
  App.selection = { kind, id: String(id) };
  renderDetail();
  markSelection();
}

function clearSelection() {
  App.selection = null;
  $("#detail").hidden = true;
  Tooltip.hide();
  markSelection();
}

const isSelected = (kind, id) =>
  !!App.selection && App.selection.kind === kind && App.selection.id === String(id);

function markSelection() {
  for (const node of document.querySelectorAll("[data-entity]")) {
    const index = node.dataset.entity.indexOf(":");
    const kind = node.dataset.entity.slice(0, index);
    const id = node.dataset.entity.slice(index + 1);
    if (isSelected(kind, id)) node.setAttribute("aria-current", "true");
    else node.removeAttribute("aria-current");
  }
}

function setView(view) {
  if (!App.run.run_id) return;
  App.view = view;
  for (const tab of document.querySelectorAll(".view-tab")) {
    tab.setAttribute("aria-selected", String(tab.dataset.view === view));
  }
  $("#view-notes").hidden = view !== "notes";
  $("#view-variables").hidden = view !== "variables";
  $("#view-run").hidden = view !== "run";
  render();
}

function setMode(mode) {
  App.mode = mode;
  for (const tab of document.querySelectorAll(".mode-tab")) {
    tab.setAttribute("aria-selected", String(tab.dataset.mode === mode));
  }
  $("#control").hidden = mode !== "control";
  $("#table-wrap").hidden = mode !== "table";
  $("#group-toggle").parentElement.style.display = mode === "table" ? "" : "none";
  render();
}

/* The lens is remembered the way the theme is. A stored `accuracy` is only
   honoured when a reference file is actually loaded -- restoring it without one
   would select a tab that is not on screen and paint every bubble `untested`;
   it falls back to DEFAULT_LENS instead. */
/* Bumped when the default changed: the old key had been written on every load
   by the restore below, so a stored `status` recorded "this page has been
   opened", not "this reader chose status", and would have pinned every
   existing browser to the old default forever. */
const LENS_KEY = "cipoc-lens-v2";
const storedLens = () => { try { return localStorage.getItem(LENS_KEY); } catch (err) { return null; } };

/* `remember` is false for the restore at startup -- only a choice gets stored,
   so the remembered lens stays a preference rather than a snapshot of whatever
   the default happened to be. */
function setLens(lens, remember = true) {
  if (!LENSES[lens] || !LENSES[lens].available()) lens = DEFAULT_LENS;
  App.lens = lens;
  if (remember) { try { localStorage.setItem(LENS_KEY, lens); } catch (err) { /* blocked */ } }
  App.classFilter.clear();
  syncLensTabs();
  render();
}

/* The toggle is chrome for a choice; with one lens available there is no
   choice, so the whole control goes away rather than sitting there as a
   single pressed button. */
function syncLensTabs() {
  for (const tab of document.querySelectorAll(".lens-tab")) {
    tab.setAttribute("aria-selected", String(tab.dataset.lens === App.lens));
    tab.hidden = !LENSES[tab.dataset.lens].available();
  }
  $(".lenses").hidden = lensChoices().length < 2;

  /* Tells styles.css whether to reserve the bubble's leading glyph column.
     Keyed on lens AVAILABILITY, not on App.lens: with a reference loaded the
     column is reserved under both lenses, so toggling between them still shifts
     no label sideways -- the invariant the fixed track was there to protect.
     With no reference the accuracy lens cannot be chosen at all, and the column
     would be 20px of dead indent on every row.

     `delete` rather than assigning null, which would write the string "null"
     and leave the attribute present -- and [data-marks] matches on presence. */
  if (lensChoices().some((id) => LENSES[id].mark)) {
    document.documentElement.dataset.marks = "1";
  } else {
    delete document.documentElement.dataset.marks;
  }
}

function render() {
  if (!App.run.run_id) return;
  if (App.view === "notes") renderNotes();
  else if (App.view === "run") renderRun();
  else if (App.mode === "control") renderControlRoom();
  else renderTable();
  markSelection();
}

/* --------------------------------------------------------------- chrome */

function renderChrome() {
  const loaded = !!App.run.run_id;
  for (const tab of document.querySelectorAll(".view-tab")) {
    tab.disabled = !loaded;
    if (!loaded) tab.setAttribute("aria-selected", "false");
  }
  $("#facts").hidden = !loaded;
  if (!loaded) {
    clear($("#case-summary"));
    clear($("#facts"));
    $("#run-source").textContent = "No run loaded";
    $("#run-source").removeAttribute("title");
    return;
  }
  const flags = ((App.case.report || {}).flags || []).length;
  const acc = hasTruth() ? caseAccuracy() : null;

  /* The accuracy lens exists only when there is something to compare against;
     loading a reference file is what makes the toggle appear at all. */
  syncLensTabs();

  /* The per-status counts that used to sit here (`24 extracted`, `2
     unresolved`) are now the status legend, which carries every status rather
     than the two this line had room for. */
  clear($("#case-summary")).append(
    h("span", {}, h("b", { text: String(App.notes.size) }), " notes"),
    h("span", {}, h("b", { text: String(App.variables.length) }), " variables"),
    h("span", { class: flags ? "chip warn" : "chip" },
      flags ? flags + " review flag" + (flags === 1 ? "" : "s") : "no review flags")
  );
  /* The variable count includes results no group requested, such as an SSF
     extracted in place of a requested item; this says how many. */
  const unrequested = App.variables.filter(isUnrequested).length;
  if (unrequested) {
    $("#case-summary").append(h("span", { class: "chip",
      title: "Results for items no group requested, such as CS Site-Specific Factors extracted in place of requested items",
      text: unrequested + " not requested" }));
  }
  if (App.run.run_id) {
    $("#run-source").textContent = App.runSource + " | " + App.run.run_id;
    $("#run-source").title = $("#run-source").textContent;
    const duration = Number.isFinite(App.run.duration_seconds)
      ? " \u00b7 " + App.run.duration_seconds.toFixed(1) + "s" : "";
    $("#case-summary").append(h("span", {
      title: [App.run.started_at, App.run.finished_at].filter(Boolean).join(" to "),
      text: "run " + String(App.run.run_id).slice(0, 8) + duration,
    }));
  }
  $("#case-summary").append(...runSummaryChips());
  if (App.run.run_id) $("#case-summary").append(h("span", {
    class: "chip" + (App.feedbackWritable ? "" : " warn"),
    text: "feedback " + App.feedbackStatus,
    title: App.feedbackReason,
  }));
  /* Appended separately rather than as a conditional argument above:
     Element.append() renders a null argument as the literal text "null",
     unlike h(), which skips falsy children. */
  const annotations = annotationCount();
  if (annotations) {
    $("#case-summary").append(h("span", { class: "chip on",
      text: annotations + " annotation" + (annotations === 1 ? "" : "s") }));
  }
  if (acc && acc.tested) {
    $("#case-summary").append(hoverable(h("span", {
      class: "chip " + (acc.correct === acc.tested ? "good" : "warn"),
      text: acc.correct + "/" + acc.tested + " correct",
    }), accuracyTooltip));
  }

  const facts = App.case.case_facts || {};
  const order = ["primary_site", "gross_primary_site", "candidate_gross_sites", "histology",
    "candidate_histology_families", "behavior", "sex", "date_of_diagnosis"];
  const candidateKeys = ["candidate_gross_sites", "candidate_histology_families"];
  const rail = clear($("#facts"));
  rail.append(h("span", { class: "faint", style: "font-size:11px;text-transform:uppercase;letter-spacing:.08em" },
    "Case facts"));
  const status = collectionStatus();
  const issues = App.observability.collection_issues || [];
  rail.append(h("button", {
    type: "button",
    class: "chip telemetry-link" + (status === "complete" && !issues.length ? "" : " warn"),
    title: "Inspect collection issues, provider usage and unattributed invocations",
    text: "telemetry " + status + (issues.length ? " (" + issues.length + " issue" + (issues.length === 1 ? "" : "s") + ")" : ""),
    onclick: () => { clearSelection(); setView("run"); },
  }));
  for (const key of order) {
    let value = facts[key];
    /* Candidate tissues and histology families are OR, and only artifacts that set them show the row. */
    if (Array.isArray(value)) value = value.join(" or ");
    if (candidateKeys.includes(key) && !value) continue;
    rail.append(h("span", { class: "fact" + (value ? "" : " unset") },
      h("span", { class: "k", text: key.replace(/_/g, " ") }),
      h("span", { class: "v", text: value == null || value === "" ? "unknown" : String(value) })
    ));
  }
  if (App.case.fatal_blocker) {
    rail.append(h("span", { class: "chip bad", text: "fatal: " + App.case.fatal_blocker }));
  }
  /* A normal outcome, so a plain chip rather than the red fatal one. The
     reason can quote every mention's evidence, so it goes in the tooltip. */
  if (App.case.reportability_stop) {
    const stop = App.case.reportability_stop;
    rail.append(h("span", {
      class: "chip",
      title: stop.reason,
      text: "not reportable (checkpoint " + stop.checkpoint + ")",
    }));
  }
  if (!hasCapture()) {
    rail.append(h("span", {
      class: "chip",
      title: "LLM content capture was disabled, so prompt and response bodies are unavailable.",
      text: "no prompt capture",
    }));
  }
}

/* ------------------------------------------------------------------ boot */

function wire() {
  Theme.init();
  for (const tab of document.querySelectorAll(".view-tab")) {
    tab.addEventListener("click", () => setView(tab.dataset.view));
  }
  for (const tab of document.querySelectorAll(".mode-tab")) {
    tab.addEventListener("click", () => setMode(tab.dataset.mode));
  }
  $("#detail-close").addEventListener("click", clearSelection);
  $("#note-filter").addEventListener("input", (e) => {
    App.noteFilter = e.target.value.trim().toLowerCase();
    renderNotes();
  });
  $("#var-filter").addEventListener("input", (e) => {
    App.varFilter = e.target.value.trim().toLowerCase();
    render();
  });
  $("#group-toggle").addEventListener("change", (e) => {
    App.grouped = e.target.checked;
    render();
  });
  for (const tab of document.querySelectorAll(".lens-tab")) {
    tab.addEventListener("click", () => setLens(tab.dataset.lens));
  }
  $("#truth-file").addEventListener("change", onTruthFile);
  $("#run-file").addEventListener("change", onRunFile);
  $("#run-file").addEventListener("cancel", () => loadRunFile(null));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("#run-confirm").open) clearSelection();
  });
  window.addEventListener("scroll", () => Tooltip.hide(), true);
}

function runLoadStatus(message, error = false) {
  const status = $("#run-load-status");
  status.textContent = message;
  status.className = "run-load-status" + (error ? " bad" : "");
}

function readLocalText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read the file. Select it again or check file access."));
    reader.onabort = () => reject(new Error("File read cancelled. Select a file to try again."));
    reader.readAsText(file);
  });
}

let cancelRunConfirmation = null;
function confirmRunReplacement() {
  return new Promise((resolve) => {
    const dialog = $("#run-confirm");
    const finish = (discard) => {
      dialog.close();
      cancelRunConfirmation = null;
      $("#run-confirm-cancel").onclick = null;
      $("#run-confirm-discard").onclick = null;
      dialog.oncancel = null;
      resolve(discard);
    };
    cancelRunConfirmation = () => finish(false);
    $("#run-confirm-cancel").onclick = () => finish(false);
    $("#run-confirm-discard").onclick = () => finish(true);
    dialog.oncancel = (event) => { event.preventDefault(); finish(false); };
    dialog.showModal();
  });
}

async function activateRun(raw, source, generation, startup = false) {
  const next = buildRunState(raw);
  if (generation !== App.loadGeneration) return false;
  if (App.feedbackPending.size) throw new Error("Wait for the pending feedback save before loading another run.");
  if (App.feedbackDraft.size && !await confirmRunReplacement()) {
    if (generation === App.loadGeneration) runLoadStatus("Load cancelled. Current run and drafts kept.");
    return false;
  }
  if (generation !== App.loadGeneration) return false;
  if (App.feedbackPending.size) throw new Error("Wait for the pending feedback save before loading another run.");

  // Rendering is synchronous: restore the same nodes (and their listeners/form
  // values) before the browser can paint if any view rejects the replacement.
  const previous = { ...App };
  const snapshot = (node) => ({
    node, children: Array.from(node.childNodes),
    attributes: node.getAttributeNames ? node.getAttributeNames().map((name) => [name, node.getAttribute(name)]) : null,
    value: node.value, checked: node.checked, display: node.style?.display,
    scrollTop: node.scrollTop, scrollLeft: node.scrollLeft,
  });
  const dom = [snapshot(document.documentElement), ...Array.from(document.querySelectorAll("body, body *"), snapshot)];
  const focused = document.activeElement;
  const selection = focused && [focused.selectionStart, focused.selectionEnd];
  try {
    Object.assign(App, next, {
      runSource: source, activation: App.activation + 1, truthGeneration: App.truthGeneration + 1,
      truth: new Map(), truthSource: null, selection: null,
      noteFilter: "", varFilter: "", sort: { key: "item_id", dir: 1 },
      lens: DEFAULT_LENS, classFilter: new Set(),
      feedback: { variable: {}, group: {}, note: {} }, feedbackDraft: new Map(),
      feedbackPending: new Map(), feedbackErrors: new Map(),
      feedbackWritable: false, feedbackStatus: "loading", feedbackReason: "Loading this run's feedback...",
    });
    $("#note-filter").value = "";
    $("#var-filter").value = "";
    $("#group-toggle").checked = App.grouped;
    clearSelection();
    clear($("#detail-body"));
    clear($("#tooltip"));
    $("#tooltip").hidden = true;
    renderChrome();
    renderNotes();
    renderControlRoom();
    renderTable();
    renderRun();
    setMode(App.mode);
    setView(App.view);
  } catch (error) {
    for (const key of Object.keys(App)) if (!Object.hasOwn(previous, key)) delete App[key];
    Object.assign(App, previous);
    for (const saved of dom) {
      const node = saved.node;
      if (saved.attributes) {
        for (const name of node.getAttributeNames()) node.removeAttribute(name);
        for (const [name, value] of saved.attributes) node.setAttribute(name, value);
        if (node !== document.documentElement) node.replaceChildren(...saved.children);
      }
      // File input values cannot be restored programmatically; clear them only
      // after a successful render, never inside the rollback boundary.
      if (saved.value !== undefined && node.getAttribute("type") !== "file") node.value = saved.value;
      if (saved.checked !== undefined) node.checked = saved.checked;
      if (node.style) node.style.display = saved.display;
      node.scrollTop = saved.scrollTop;
      node.scrollLeft = saved.scrollLeft;
    }
    focused?.focus({ preventScroll: true });
    if (selection?.[0] != null) focused.setSelectionRange(...selection);
    throw error;
  }
  $("#truth-file").value = "";
  $("#boot").hidden = true;
  runLoadStatus(startup ? "Startup run loaded. Use Load Run to choose another artifact."
    : "Loaded locally. Artifact contents are not uploaded.");
  void loadFeedback(App.activation);
  void loadTruth(App.activation, startup ? null : source);
  return true;
}

async function loadRunFile(file) {
  const generation = ++App.loadGeneration;
  if (cancelRunConfirmation) cancelRunConfirmation();
  if (!file) {
    runLoadStatus(App.run.run_id ? "No file selected. Current run kept." : "No file selected. Use Load Run to open a completed JSON artifact.");
    return false;
  }
  try {
    if (App.feedbackPending.size) throw new Error("Wait for the pending feedback save before loading another run.");
    runLoadStatus("Reading " + file.name + "...");
    const text = await readLocalText(file);
    if (generation !== App.loadGeneration) return false;
    return await activateRun(JSON.parse(text), file.name, generation);
  } catch (err) {
    if (generation === App.loadGeneration) runLoadStatus("Could not load " + file.name + ": " + err.message, true);
    return false;
  }
}

async function onRunFile(event) {
  const input = event.target;
  const file = input.files && input.files[0];
  // Reset immediately: selecting the same regenerated file must fire change again.
  input.value = "";
  return loadRunFile(file);
}

function bootError(err) {
  runLoadStatus("Startup load failed: " + err.message + ". Use Load Run to select a completed JSON artifact.", true);
  const boot = $("#boot");
  boot.className = "boot error";
  clear(boot).append(
    h("div", {},
      h("p", { text: "Could not load " + STATE_URL + ": " + err.message }),
      h("p", { text: "Use Load Run above to open a completed run JSON file locally." }),
      h("p", { class: "muted" },
        "Browsers block file:// fetches. Start the installed server with ",
        h("code", { text: "cipoc-workbench serve" }),
        " then open ",
        h("code", { text: "http://127.0.0.1:8000" }),
        "."))
  );
}

async function boot() {
  wire();
  renderChrome();
  const generation = ++App.loadGeneration;
  runLoadStatus("Checking for a configured startup run...");
  if (typeof loadEndpointCatalog === "function") void loadEndpointCatalog();
  try {
    const response = await fetch(STATE_URL, { cache: "no-store" });
    if (generation !== App.loadGeneration) return;
    if (response.status === 204) {
      runLoadStatus("No startup run configured.");
      return;
    }
    if (!response.ok) throw new Error("HTTP " + response.status);
    const raw = await response.json();
    if (generation !== App.loadGeneration) return;
    await activateRun(raw, STATE_URL, generation, true);
  } catch (err) {
    if (generation === App.loadGeneration) bootError(err);
  }
}

document.addEventListener("DOMContentLoaded", boot);
