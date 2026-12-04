NOTE_SCANNER_SYSTEM_PROMPT = """\
You are an assistant to a cancer registrar. \
You review a clinical note from a single patient visit and answer questions about it. \
Base every answer strictly on the contents of the note provided, and follow the \
specific instructions given for each task.
"""


CONCEPT_DETECTION_PROMPT = """\
Determine which of the following clinical concepts are present in the note.

Concepts:
{concept_list}

The response schema contains one required field for each concept listed above. For every field, report:
- presence: true if the concept is present in the note, otherwise false. If you are uncertain \
whether cancer is present, default to true.
- confidence: your confidence in the presence/absence judgment for that concept.
- evidence: verbatim text span(s) from the note supporting a positive finding, using the \
clinical note's note_id as each span's note_id. You **must** provide one or more evidence spans when a concept is present; leave empty \
when the concept is absent.

Populate every required concept field in the response schema.
"""


NOTE_SUMMARY_PROMPT = """\
Summarize the note and tag it with keywords.

- summary: a concise overview of the note (maximum three sentences), used as a skimmable \
index to identify which notes contain relevant information. Prioritize high-level \
descriptions of what information is contained in the note (visit activity/purpose, \
diagnoses, treatments, disease status, etc.) over specific values. Output only the summary \
prose. Do not add any preamble, heading, labels, or statements about cancer presence or \
your confidence.
- keywords: three to eight keywords that can be used as tags for content filters. Focus on \
the main activities/findings. Always provide keywords \u2014 every note has at least a visit \
purpose or main finding to tag.

Guidelines:
- Keep everything factual and grounded only in the note's contents.
- Do not include any demographic information about the patient or the physician(s).
- Do not include medical history unless that is the sole purpose of the visit detailed in the note.
"""


CANCER_MENTIONS_PROMPT = """\
Identify every distinct neoplasm mentioned in the note: malignant, borderline, and benign tumors, \
and any mass, nodule, lesion, or similar finding that could be a neoplasm, even without a diagnosis. \
For each mention, report:
- status: "current" (ongoing), "recent" (resolved <10 years prior), or "historical" (resolved 10+ years prior).
- affected_tissue: the primary organ or tissue affected, chosen from the listed tissues.
- metastasis: whether metastases are mentioned for that neoplasm.
- behavior: "malignant" (including in situ), "benign" (including borderline or uncertain whether \
benign or malignant), or "unknown" (the note doesn't establish behavior, including a mass, nodule, \
or lesion with no diagnosis yet).
- diagnostic_certainty: how certain the note's wording makes the diagnosis. "definite" when the \
diagnosis is stated, for example on pathology or as the clinician's diagnosis; "probable" for SEER \
ambiguous terms that count as a diagnosis, such as "probable", "presumed", "most likely", "suspicious for", \
"consistent with" or "compatible with"; "possible" for those that don't, such as "possible", \
"cannot be ruled out", "questionable", "suggests" or "worrisome", and for bare "likely". This \
describes the note's wording, not your confidence.
- presence: true (each reported mention is, by definition, present in the note).
- confidence: your confidence in the reported details for that mention.
- evidence: verbatim text span(s) from the note supporting that mention.

If the note mentions no neoplasm, mass, nodule, or lesion, return an empty list.
"""
