// Only load the tree on the Impact map route, and the full archive on first search.
let mapData, sourceData;
const archiveSize = 418;
async function loadJSON(file) {
    const response = await fetch(new URL(file, import.meta.url));
    if (!response.ok) throw new Error(`${file}: ${response.status}`);
    return response.json();
}

const escape = text => String(text).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
})[c]);

function link(url, label) {
    if (!url.startsWith('https://')) return escape(label);
    return `<a href="${escape(url)}" target="_blank" rel="noopener noreferrer">${escape(label)}</a>`;
}

function indexMap(families) {
    const nodes = new Map();
    const highlights = new Set();
    for (const family of families) {
        const ids = new Set();
        for (const group of family.groups) {
            for (const branch of group.branches) {
                for (const node of branch) {
                    // A release and its original contribution can share one evidence record.
                    nodes.set(node.key || node.id, { family, node });
                    highlights.add(node.id);
                    ids.add(node.id);
                }
            }
        }
        family.count = ids.size;
    }
    return { families, nodes, highlights };
}

function renderGroup(group) {
    const heading = group.origin ? link(group.origin, group.title) : escape(group.title);
    const paths = group.branches.map(branch => `<div class="limb">${branch.map(node => `
        <button type="button" class="node weight-${node.size}" data-node="${escape(node.key || node.id)}"
                aria-pressed="false" aria-expanded="false" aria-controls="map-reading">
            <b>${escape(node.label)}</b><small>${escape(node.relationship)}</small>
        </button>`).join('')}</div>`).join('');
    return `<section class="family-branch">
        <h4 class="tree-origin"><strong>${heading}</strong></h4>
        <div class="limbs" style="--count:${group.branches.length}">${paths}</div>
    </section>`;
}

function renderEvidence(node) {
    const refs = node.links.map(({url, label}) => link(url, label)).join('');
    return `<div class="record-heading"><h4>${escape(node.label)}</h4><span>${escape(node.type)}${node.year ? ` · ${escape(node.year)}` : ''}</span></div>
        <p>${escape(node.detail)}</p><div class="origin-links">${refs}</div>`;
}

export async function mountImpact(root, { target, open }) {
    mapData ??= loadJSON('map.json').then(indexMap);
    const { families, nodes, highlights } = await mapData;
    if (!root.isConnected) return;

    root.innerHTML = `
        <div class="map-top"><div><h3>Where the work went</h3>
        <p>Explore ${highlights.size} connections to papers, software and datasets.</p></div></div>
        <div class="source-search" id="index">
            <form id="filters" role="search">
                <label class="search-wrap"><span class="sr-only">Search all ${archiveSize} records</span>
                    <input type="search" id="query" placeholder="Search all ${archiveSize} records" autocomplete="off"></label>
                <div id="search-options" hidden>
                    <div class="choose-row">
                        <label>Collection<select id="collection"><option value="all">All ${archiveSize} records</option><option value="curated">Map highlights</option></select></label>
                        <label>Family<select id="area"><option value="">All families</option></select></label>
                        <label>Evidence<select id="kind"><option value="">All types</option></select></label>
                    </div>
                    <div class="result-meta"><span id="results-count" role="status"></span><button type="reset">Reset filters</button></div>
                </div>
            </form>
            <div id="search-results" hidden>
                <div id="results"></div><button id="more" type="button" hidden></button>
                <p class="x-note">Public sources through 24 December 2026. Includes listings, code matches, copies and first-party posts. Counts describe records, not independent users. Dria work is with Ömer Kaya.</p>
            </div>
        </div>
        <div class="map-pickers"><div class="scope-pick" role="group" aria-label="Project family"></div></div>
        <div id="flow"></div>
        <p class="x-note">Larger nodes show direct use or merged code. The map omits routine copies and code matches.</p>`;

    const flow = root.querySelector('#flow');
    const picker = root.querySelector('.scope-pick');
    const reading = document.createElement('div');
    reading.id = 'map-reading';
    reading.setAttribute('aria-live', 'polite');
    let selected = null;

    function selectNode(button, expanded) {
        if (selected) {
            selected.setAttribute('aria-pressed', 'false');
            selected.setAttribute('aria-expanded', 'false');
        }
        selected = button;
        button.setAttribute('aria-pressed', 'true');
        button.setAttribute('aria-expanded', String(expanded));
        reading.hidden = !expanded;
        if (expanded) {
            reading.innerHTML = renderEvidence(nodes.get(button.dataset.node).node);
            button.closest('.family-branch').append(reading);
        }
    }

    function showFamily(family, key, expanded = false) {
        selected = null;
        for (const control of picker.children) {
            control.setAttribute('aria-pressed', String(control.dataset.family === family.id));
        }
        flow.innerHTML = `<div class="family-credit">${escape(family.credit)} · ${family.count} highlighted connections</div>`
            + family.groups.map(renderGroup).join('');
        reading.hidden = true;
        flow.append(reading);
        if (!key) return;
        const button = flow.querySelector(`[data-node="${CSS.escape(key)}"]`);
        selectNode(button, expanded);
        button.focus({ preventScroll: true });
        const destination = expanded ? button.closest('.family-branch') : button;
        destination.scrollIntoView({ block: 'center', behavior: 'instant' });
    }

    // Family and node choices update the current map position without turning
    // every click into a history entry. Selected work and Impact map are separate stops.
    function remember(key) {
        history.replaceState(null, '', '/#research/map/' + key);
    }
    for (const family of families) {
        const control = document.createElement('button');
        control.type = 'button';
        control.dataset.family = family.id;
        control.innerHTML = family.name.split(' / ').map(s => `<span>${escape(s)}</span>`).join(' / ');
        control.onclick = () => {
            showFamily(family);
            remember(family.id);
        };
        picker.append(control);
    }
    flow.addEventListener('click', event => {
        const button = event.target.closest('[data-node]');
        if (!button) return;
        const before = button.getBoundingClientRect().top;
        selectNode(button, button !== selected || reading.hidden);
        // Moving the panel out of an earlier branch must not move the clicked node.
        const delta = button.getBoundingClientRect().top - before;
        if (delta) window.scrollBy({top: delta, behavior: 'instant'});
        remember(button.dataset.node);
    });
    setupSearch(root, families, nodes, highlights, id => {
        showFamily(nodes.get(id).family, id);
        remember(id);
    });
    const match = nodes.get(target);
    const family = match?.family || families.find(f => f.id === target) || families[0];
    showFamily(family, match && target, open);
}

function normalize(value) {
    return value.toLowerCase().replaceAll('α', 'alpha').replaceAll('ı', 'i')
        .normalize('NFD').replace(/\p{M}/gu, '').replace(/[^\p{L}\p{N}%]/gu, '');
}

function indexSources(records, families) {
    const byId = new Map();
    const byLabel = new Map();
    for (const record of records) {
        byId.set(record.id, record);
        record.family = record.area === 'Memory' || record.work.includes('mem-agent') ? 'memory'
            : record.area === 'Tool calling' ? 'tools' : 'writing';
        // Keep opaque commit hashes and tracking parameters out of text and score matches.
        record.search = [record.area, record.work, record.type, record.relationship,
            record.title, record.date, record.description, ...record.links.map(url => new URL(url).hostname)]
            .map(normalize).join(' ');
    }
    for (const family of families) {
        for (const group of family.groups) {
            for (const node of group.branches.flat()) {
                // Include every visible stage, even when two nodes share one record.
                const record = byId.get(node.id);
                byLabel.set(normalize(node.label), record);
                record.search += ' ' + [family.name, family.credit, group.title, node.label,
                    node.relationship, node.detail, ...node.links.map(ref => ref.label)].map(normalize).join(' ');
            }
        }
    }
    return { records, byId, byLabel };
}

function setupSearch(root, families, nodes, highlights, locate) {
    const form = root.querySelector('#filters');
    const query = form.querySelector('#query');
    const collection = form.querySelector('#collection');
    const area = form.querySelector('#area');
    const kind = form.querySelector('#kind');
    const options = form.querySelector('#search-options');
    const count = form.querySelector('#results-count');
    const panel = root.querySelector('#search-results');
    const results = panel.querySelector('#results');
    const more = panel.querySelector('#more');
    const batch = 12;
    let matches = [], index, pending = false;
    for (const family of families) area.add(new Option(family.name, family.id));

    function clear() {
        panel.hidden = options.hidden = true;
        results.replaceChildren();
        matches = [];
        count.textContent = '';
        collection.selectedIndex = area.selectedIndex = kind.selectedIndex = 0;
    }
    function appendResults() {
        const start = results.childElementCount;
        const rows = matches.slice(start, start + batch).map(row => {
            const references = nodes.get(row.id)?.node.links;
            const links = row.links.map((url, i) => {
                const label = references?.find(ref => ref.url === url)?.label;
                const host = new URL(url).hostname.replace(/^www\./, '');
                return link(url, label || `${i ? `Source ${i + 1}` : 'Source'} · ${host}`);
            }).join('');
            const locateButton = highlights.has(row.id) ? `<button type="button" class="view-in-map" data-locate="${escape(row.id)}">Show on map</button>` : '';
            return `<details class="record"><summary><span><b>${escape(row.title)}</b>
                <small>${escape(row.work)} · ${escape(row.type)} · ${escape(row.relationship)}${row.date ? ` · ${escape(row.date)}` : ''}</small></span></summary>
                <div class="rs-body"><span>${escape(row.id)}</span><p>${escape(row.description)}</p>
                <div class="origin-links">${links}</div>${locateButton}</div></details>`;
        });
        results.insertAdjacentHTML('beforeend', rows.join(''));
        const remaining = matches.length - results.childElementCount;
        more.hidden = remaining <= 0;
        if (remaining > 0) more.textContent = `Show ${Math.min(batch, remaining)} more`;
        if (start) results.children[start].querySelector('summary').focus();
    }
    async function search() {
        const text = query.value.trim();
        const words = text.split(/\s+/).map(normalize).filter(word => /[\p{L}\p{N}]/u.test(word));
        if (!words.length) return clear();
        options.hidden = false;
        if (!index) {
            if (pending) return;
            pending = true;
            count.textContent = 'Searching…';
            try {
                sourceData ??= loadJSON('sources.json').then(rows => indexSources(rows, families));
                index = await sourceData;
            } catch (error) {
                if (!options.hidden) count.textContent = 'Could not load the source archive. Reload to try again.';
                console.error(error);
                return;
            } finally {
                pending = false;
            }
            if (!root.isConnected) return;
            for (const type of new Set(index.records.map(row => row.type))) kind.add(new Option(type, type));
            return search(); // Input may have changed during the first fetch.
        }
        panel.hidden = false;
        const all = collection.value === 'all';
        const { records, byId, byLabel } = index;
        const exact = byId.get(text.toUpperCase());
        const candidates = exact ? [exact] : records;
        const found = candidates.filter(row => (!area.value || area.value === row.family)
            && (!kind.value || kind.value === row.type)
            && (exact || words.every(word => row.search.includes(word) || row.id.toLowerCase() === word)));
        const first = found.indexOf(byLabel.get(normalize(text)));
        if (first > 0) found.unshift(...found.splice(first, 1));
        matches = all ? found : found.filter(row => highlights.has(row.id));
        count.textContent = `${matches.length} of ${all ? records.length : highlights.size} records`;
        results.replaceChildren();
        if (matches.length) return appendResults();
        more.hidden = true;
        results.innerHTML = found.length
            ? `<p class="empty">No map highlights match these filters.</p><button class="view-in-map" data-widen>See ${found.length} ${found.length === 1 ? 'match' : 'matches'} in all records</button>`
            : '<p class="empty">No records match these filters. Try fewer words or reset the filters.</p>';
    }
    form.oninput = search;
    form.onsubmit = event => event.preventDefault();
    form.onreset = clear;
    more.onclick = appendResults;
    results.addEventListener('click', event => {
        if (event.target.closest('[data-widen]')) {
            collection.value = 'all';
            search();
            return;
        }
        const button = event.target.closest('[data-locate]');
        if (!button) return;
        form.reset();
        locate(button.dataset.locate);
    });
}
