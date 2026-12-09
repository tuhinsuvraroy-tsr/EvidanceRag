"""Document library table (a Streamlit v2 component): click a row to select it, double-click (or Enter) to open the PDF.

``st.dataframe`` only reports single-click selection, so this small table handles both gestures itself. Double-clicks
are detected from two clicks on the same document within 450 ms (kept on ``window``), because the first click causes
a rerun that may redraw the table between the two clicks. All text is inserted with ``textContent``, never as HTML,
so file names cannot inject markup. Colours come from the app's CSS tokens, so it follows light and dark mode.
"""

from __future__ import annotations

import streamlit as st

_JS = """
export default function (component) {
  const { parentElement, data, setTriggerValue } = component;
  const root = parentElement.querySelector('.er-docs');
  if (!root || !data) return;
  const signature = JSON.stringify(data);
  if (root.dataset.signature === signature) return;  // unchanged (auto-refresh): keep the DOM, focus and hover
  root.dataset.signature = signature;

  const headers = ['Document', 'Collection', 'Status', 'Pages', 'Passages', 'Uploaded', 'Notes'];
  const table = document.createElement('table');
  table.className = 'er-docs-table';
  table.setAttribute('role', 'grid');
  table.setAttribute('aria-label', 'Your documents. Double-click or press Enter to open a document.');
  const head = table.createTHead().insertRow();
  headers.forEach((h, i) => {
    const th = document.createElement('th');
    th.textContent = h;
    if (i === 3 || i === 4) th.className = 'num';
    head.appendChild(th);
  });
  const body = table.createTBody();
  const open = (id) => setTriggerValue('open', id);
  const select = (id) => setTriggerValue('select', id);

  data.rows.forEach((row) => {
    const tr = body.insertRow();
    tr.tabIndex = 0;
    tr.dataset.id = row.id;
    tr.setAttribute('aria-selected', String(row.id === data.selected));
    if (row.id === data.selected) tr.classList.add('selected');
    const cells = [row.name, row.collection, null, row.pages, row.passages, row.uploaded, row.notes];
    cells.forEach((value, i) => {
      const td = tr.insertCell();
      if (i === 2) {
        const badge = document.createElement('span');
        badge.className = 'er-docs-badge ' + row.tone;
        badge.textContent = row.status;
        td.appendChild(badge);
      } else {
        td.textContent = value === null || value === undefined ? '' : String(value);
      }
      if (i === 0) { td.className = 'name'; td.title = 'Double-click to open'; }
      if (i === 3 || i === 4) td.className = 'num';
      if (i === 6) td.className = 'notes';
    });
    tr.addEventListener('click', () => {
      const now = Date.now();
      const last = window.__erDocClick || { id: null, at: 0 };
      window.__erDocClick = { id: row.id, at: now };
      if (last.id === row.id && now - last.at < 450) {
        window.__erDocClick = { id: null, at: 0 };
        open(row.id);
      } else if (row.id !== data.selected) {
        select(row.id);
      }
    });
    tr.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') { event.preventDefault(); open(row.id); }
      if (event.key === ' ') { event.preventDefault(); select(row.id); }
    });
  });
  root.replaceChildren(table);
}
"""

_CSS = """
.er-docs { width: 100%; overflow-x: auto; border: 1px solid var(--er-line, #e7e5e4); border-radius: 10px; }
.er-docs-table { width: 100%; border-collapse: collapse; font-size: 0.9rem; color: var(--er-ink, #1c1917); }
.er-docs-table th { text-align: left; font-weight: 600; font-size: 0.8rem; color: var(--er-faint, #6f6a65);
  padding: 0.6rem 0.8rem; border-bottom: 1px solid var(--er-line, #e7e5e4); white-space: nowrap; }
.er-docs-table td { padding: 0.65rem 0.8rem; border-bottom: 1px solid var(--er-line, #e7e5e4); vertical-align: middle; }
.er-docs-table tbody tr:last-child td { border-bottom: 0; }
.er-docs-table tbody tr { cursor: pointer; transition: background-color .12s; user-select: none; }
.er-docs-table tbody tr:hover { background: var(--er-raised, #f6f5f3); }
.er-docs-table tbody tr.selected { background: var(--er-accent-soft, #eef7f5); }
.er-docs-table tbody tr:focus-visible { outline: 2px solid var(--er-accent, #0f6b63); outline-offset: -2px; }
.er-docs-table .num { text-align: right; font-variant-numeric: tabular-nums; }
.er-docs-table .name { font-weight: 500; max-width: 340px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.er-docs-table .notes { color: var(--er-muted, #57534e); max-width: 260px; overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; }
.er-docs-badge { display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.1rem 0.55rem; border-radius: 999px;
  font-size: 0.76rem; font-weight: 500; white-space: nowrap; }
.er-docs-badge::before { content: ""; width: 6px; height: 6px; border-radius: 999px; background: currentColor; }
.er-docs-badge.ok { color: var(--er-ok, #15703a); background: var(--er-ok-soft, #effaf2); }
.er-docs-badge.warn { color: var(--er-warn, #8a5300); background: var(--er-warn-soft, #fdf6e7); }
.er-docs-badge.bad { color: var(--er-bad, #b42318); background: var(--er-bad-soft, #fdf0ef); }
.er-docs-badge.info { color: var(--er-info, #475467); background: var(--er-info-soft, #f3f4f6); }
"""

_component = st.components.v2.component(
    "evidencerag.document_table", html='<div class="er-docs"></div>', css=_CSS, js=_JS, isolate_styles=False,
)


def document_table(rows: list[dict], selected: str | None, *, key: str):
    """Render the table. Returns the component result: ``.select`` (row clicked) / ``.open`` (double-click, Enter)."""
    return _component(data={"rows": rows, "selected": selected}, key=key,
                      on_select_change=lambda: None, on_open_change=lambda: None)
