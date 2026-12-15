import { benchmarkRecord, dedupeRunsForDisplay, graphConfigurations, variantParamSummaries, isProviderHidden, withoutHiddenProviders, normalizeRecordOutcome, normalizeRecordOutcomeDetail, parseNumQubits, compareManufacturers, getDeviceKey, buildRunManufacturerLookup, } from './records.js';
import { placeDeviceLabels } from './graph-labels.js';
import { graphRouteParams, manufacturersFromRoute } from './results-route.js';
import { normalizeDatasetGeneratedDate } from './dataset-metadata.js';
import { bindCaptionLinks, syncCaptionRecordMode } from './caption-links.js';
import { defaultPlatformSortDirection, parsePlatformListRoute, serializePlatformListRoute } from './platform-route.js';
import { calculateOverlapScores } from './platform-scoring.js';
import { adjustMetriqScoreForRecords, buildBenchmarkRunIndex, comparePlatformScores, getNormalizedBaselineKey, getRunGroupKey, normalizePlatformLifecycle, platformTableRows, } from './platform-records.js';
import { buildMetriqGymDispatchInstructions, classifyPlatformScoreComponent, comparePlatformScoreValues, isSameMetriqGymSuiteRelease, mergePlatformScoreComponents, resolveMetriqGymSuiteMetadata, resolveMetriqGymSuiteDispatch, deviceMetadataNumQubits, extractPlatformCoverage, formatPlatformCoverage, renderPlatformScoreCell, sortPlatformScoreComponents, } from './platform-components.js';
// ---- Config ----
const CONFIG_PATH = "./data/config.json";
const UPDATES_JSON = "./data/updates.json";
const DEFAULT_GYM_DOCS_URL = "https://unitaryfoundation.github.io/metriq-gym/benchmarks/overview/#available-benchmarks";
const DEFAULT_BENCHMARKS_URL = "https://unitaryfoundation.github.io/metriq-data/benchmark.latest.json";
const DEFAULT_PLATFORMS_INDEX_URL = "https://unitaryfoundation.github.io/metriq-data/platforms/index.json";
// ---- Elements ---- (typed for TS)
const searchInput = document.getElementById("benchmark-search");
const searchTrigger = document.getElementById("search-trigger");
const searchDatalist = document.getElementById("benchmark-options");
const detailModal = document.getElementById("detail-modal");
const detailTitle = document.getElementById("detail-title");
const detailSubtitle = document.getElementById("detail-subtitle");
const detailBody = document.getElementById("detail-body");
const detailCloseBtn = detailModal?.querySelector('.detail-modal__close') || null;
let detailModalReturnFocus = null;
// Top-level views
const viewResultsBtn = document.getElementById('view-results-btn');
const viewPlatformsBtn = document.getElementById('view-platforms-btn');
const viewBenchmarksBtn = document.getElementById('view-benchmarks-btn');
const viewResults = document.getElementById('view-results');
const viewPlatforms = document.getElementById('view-platforms');
const viewBenchmarks = document.getElementById('view-benchmarks');
const viewNews = document.getElementById('view-news');
const insightsSection = document.querySelector('.insights');
const heroResultsLead = document.getElementById('hero-results-lead');
const heroPlatformsLead = document.getElementById('hero-platforms-lead');
const heroBenchmarksLead = document.getElementById('hero-benchmarks-lead');
const heroNewsLead = document.getElementById('hero-news-lead');
const benchmarksDocsIframe = document.getElementById('benchmarks-docs');
const captionLinks = Array.from(document.querySelectorAll('.view-caption a[href^="#"]'));
// No extra filters for Platforms
// Results sub-tabs
const tabGraph = document.getElementById("tab-graph");
const tabTable = document.getElementById("tab-table");
const panelGraph = document.getElementById("panel-graph");
const panelTable = document.getElementById("panel-table");
const chartTitleEl = panelGraph?.querySelector('.panel__title') || null;
const downloadChartBtn = document.getElementById('btn-download-chart');
const downloadChartMenu = document.getElementById('chart-download-menu');
const downloadChartRoot = document.getElementById('chart-download');
const metricSelect = document.getElementById("filter-metric");
const graphBenchmarkSelect = document.getElementById('graph-benchmark');
const graphConfigurationSelect = document.getElementById('graph-configuration');
let graphGroups = [];
let selectedManufacturers = [];
let graphProviderScope = '';
let allMetricDefs = [];
let currentMetricId = null;
let appConfigPromise;
let appConfigCache = null;
let metriqGymSuitePromise;
let metriqGymSuiteMetadata = null;
let benchmarksPromise;
let rawBenchmarks = [];
let platformsPromise;
let platformsLoaded = false;
let docsLoaded = false;
let platformsIndexCache = null;
let platformsIndexByKeyCache = null;
let platformScoresCache = null;
let platformDetailsCache = null;
let platformSortKey = 'score';
let platformSortDir = 'desc';
const platformFilters = { provider: '', manufacturer: '' };
let showRetiredDevices = true;
let deviceSeriesCache = null;
let suppressHashHandler = false;
let chartView = null;
let chartDownload = null;
let resizeHandler = null;
let filtersInitialized = false;
let renderSequence = 0;
const dateFormatter = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });
const dateOnlyFormatter = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' });
const datasetDateFormatter = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeZone: 'UTC' });
let datasetGeneratedDateIso = null;
// Canonical scoring baseline published by metriq-data (highlighted in chart/table).
let baselinePlatform = null;
function setDatasetGeneratedDate(value) {
    datasetGeneratedDateIso = normalizeDatasetGeneratedDate(value);
}
function renderDatasetGeneratedDateHtml() {
    if (!datasetGeneratedDateIso)
        return '';
    const label = datasetDateFormatter.format(new Date(`${datasetGeneratedDateIso}T00:00:00Z`));
    return `
    <p class="dataset-generated-at">
      <i class="fa-regular fa-calendar-check" aria-hidden="true"></i>
      <span>Scoreboard generated <time datetime="${escapeAttr(datasetGeneratedDateIso)}">${escapeHtml(label)}</time></span>
    </p>
  `.trim();
}
function setPublishedBaseline(value) {
    const provider = typeof value?.provider === 'string' ? value.provider.trim() : '';
    const device = typeof value?.device === 'string' ? value.device.trim() : '';
    baselinePlatform = provider && device
        ? { provider, device }
        : null;
}
function warnIfPublishedBaselineMissing(platforms) {
    if (!baselinePlatform)
        return;
    const baselineKey = getNormalizedBaselineKey(baselinePlatform.provider, baselinePlatform.device);
    const hasMatch = platforms.some((platform) => (getNormalizedBaselineKey(String(platform?.provider || ''), String(platform?.device || '')) === baselineKey));
    if (!hasMatch) {
        console.warn('[platforms] published baseline does not match any platform in the index:', baselinePlatform);
    }
}
function setPlatformsIndexCache(platforms) {
    const items = Array.isArray(platforms) ? platforms.slice() : [];
    platformsIndexCache = items;
    platformsIndexByKeyCache = new Map();
    items.forEach((platform) => {
        const provider = String(platform?.provider || '');
        const device = String(platform?.device || '');
        if (!provider || !device)
            return;
        platformsIndexByKeyCache.set(getDeviceKey(provider, device), platform);
    });
}
function getPlatformLifecycle(provider, device, source) {
    const direct = normalizePlatformLifecycle(source?.lifecycle);
    if (direct)
        return direct;
    const match = platformsIndexByKeyCache?.get(getDeviceKey(provider, device));
    return normalizePlatformLifecycle(match?.lifecycle);
}
function formatLifecycleEffectiveAt(value) {
    if (!value)
        return '';
    if (/^\d{4}-\d{2}-\d{2}$/.test(value)) {
        const date = new Date(`${value}T00:00:00Z`);
        return Number.isNaN(Number(date)) ? value : dateOnlyFormatter.format(date);
    }
    const date = new Date(value);
    return Number.isNaN(Number(date)) ? value : dateOnlyFormatter.format(date);
}
function titleCaseStatus(status) {
    return status
        .split(/[\s_-]+/)
        .filter(Boolean)
        .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
        .join(' ');
}
function renderLifecycleBadgeHtml(lifecycle) {
    const normalized = normalizePlatformLifecycle(lifecycle);
    if (!normalized)
        return '';
    const label = titleCaseStatus(normalized.status);
    const extraClass = normalized.status === 'retired' ? ' status-badge--retired' : '';
    return `<span class="device-badge${extraClass}">${escapeHtml(label)}</span>`;
}
function renderDeviceBadgesHtml(provider, device, source) {
    const badges = [];
    const lifecycle = getPlatformLifecycle(provider, device, source);
    if (lifecycle) {
        const lifecycleBadge = renderLifecycleBadgeHtml(lifecycle);
        if (lifecycleBadge)
            badges.push(lifecycleBadge);
    }
    if (baselinePlatform
        && getNormalizedBaselineKey(String(provider || ''), String(device || '')) === getNormalizedBaselineKey(baselinePlatform.provider, baselinePlatform.device)) {
        badges.push('<span class="device-badge baseline-badge">Baseline</span>');
    }
    return badges.length ? ` ${badges.join(' ')}` : '';
}
function renderDeviceLabelHtml(provider, device, source) {
    return `${escapeHtml(device || '')}${renderDeviceBadgesHtml(provider, device, source)}`;
}
function renderLifecycleNoteHtml(provider, device, source) {
    const lifecycle = getPlatformLifecycle(provider, device, source);
    if (!lifecycle || lifecycle.status !== 'retired')
        return '';
    const effectiveAt = formatLifecycleEffectiveAt(lifecycle.effective_at);
    const when = effectiveAt ? ` as of ${escapeHtml(effectiveAt)}` : '';
    const sourceLink = lifecycle.source_url
        ? ` <a href="${escapeAttr(lifecycle.source_url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(lifecycle.source_label || 'Source')}</a>.`
        : '';
    return `
    <div class="platform-status-note platform-status-note--retired" role="note">
      <strong>Retired:</strong> This device is retired${when}. Historic benchmark results remain visible.${sourceLink}
    </div>
  `.trim();
}
function setChartDownloadEnabled(enabled) {
    if (downloadChartBtn)
        downloadChartBtn.disabled = !enabled;
    if (!enabled) {
        chartDownload = null;
        closeChartDownloadMenu();
    }
}
function sanitizeFileStem(input) {
    return input
        .toLowerCase()
        .trim()
        .replace(/[^a-z0-9._-]+/g, '-')
        .replace(/-+/g, '-')
        .replace(/^-|-$/g, '');
}
function closeChartDownloadMenu() {
    if (!downloadChartMenu || !downloadChartBtn)
        return;
    downloadChartMenu.hidden = true;
    downloadChartBtn.setAttribute('aria-expanded', 'false');
}
function toggleChartDownloadMenu() {
    if (!downloadChartMenu || !downloadChartBtn)
        return;
    const nextHidden = !downloadChartMenu.hidden ? true : false;
    downloadChartMenu.hidden = nextHidden;
    downloadChartBtn.setAttribute('aria-expanded', nextHidden ? 'false' : 'true');
}
function downloadBlob(filename, blob) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.rel = 'noopener';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 0);
}
async function downloadChartImage(ext) {
    if (!chartDownload)
        return;
    const filename = `${chartDownload.stem}.${ext}`;
    let view;
    try {
        view = chartDownload.createView();
        await view.runAsync();
        let url;
        try {
            url = await view.toImageURL(ext);
        }
        catch (err) {
            if (ext !== 'svg')
                throw err;
            const svgText = await view.toSVG();
            downloadBlob(filename, new Blob([svgText], { type: 'image/svg+xml;charset=utf-8' }));
            return;
        }
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        a.rel = 'noopener';
        document.body.appendChild(a);
        a.click();
        a.remove();
    }
    catch (err) {
        console.warn(`[chart] download ${ext} failed:`, err);
    }
    finally {
        view?.finalize();
    }
}
downloadChartBtn?.addEventListener('click', (event) => {
    if (!downloadChartBtn || downloadChartBtn.disabled)
        return;
    event.preventDefault();
    event.stopPropagation();
    toggleChartDownloadMenu();
});
downloadChartMenu?.addEventListener('click', (event) => {
    const target = event.target;
    const btn = target && target.closest ? target.closest('button[data-format]') : null;
    const fmt = (btn && btn.getAttribute('data-format')) || '';
    if (fmt !== 'png' && fmt !== 'svg')
        return;
    closeChartDownloadMenu();
    downloadChartImage(fmt);
});
document.addEventListener('click', (event) => {
    if (!downloadChartRoot || !downloadChartMenu || downloadChartMenu.hidden)
        return;
    const target = event.target;
    if (!target)
        return;
    if (!downloadChartRoot.contains(target))
        closeChartDownloadMenu();
});
document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape')
        closeChartDownloadMenu();
});
// Use the same manufacturer names in the Results table and graph.
function manufacturerLabel(run) {
    return run.manufacturer || 'Unknown';
}
function manufacturerOptions(runs) {
    return Array.from(new Set(runs.map(manufacturerLabel))).sort((a, b) => a.localeCompare(b));
}
const MANUFACTURER_COLORS = [
    '#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f', '#edc949',
    '#af7aa1', '#ff9da7', '#9c755f', '#bab0ab',
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
];
let manufacturerColors = new Map();
function matchesGraphFilters(run) {
    return (!graphProviderScope || run.provider === graphProviderScope)
        && selectedManufacturers.includes(manufacturerLabel(run));
}
function renderManufacturerLegend() {
    const list = document.getElementById('manufacturer-list');
    if (!list)
        return;
    const scope = document.getElementById('graph-provider-scope');
    if (scope) {
        scope.hidden = !graphProviderScope;
        if (graphProviderScope) {
            scope.textContent = `Via ${graphProviderScope} ×`;
            scope.setAttribute('aria-label', `Remove provider filter for ${graphProviderScope}`);
        }
    }
    const options = graphProviderScope
        ? manufacturerOptions(rawBenchmarks.filter(run => run.provider === graphProviderScope))
        : Array.from(manufacturerColors.keys());
    const search = document.getElementById('filter-search-manufacturer');
    const term = (search?.value || '').trim().toLowerCase();
    const visible = options.filter(name => name.toLowerCase().includes(term));
    function selectManufacturers(selected) {
        selectedManufacturers = selected;
        renderManufacturerLegend();
        graphSelectionChanged();
    }
    const focusedName = list.querySelector('button:focus')?.value;
    const buttons = visible.map(name => {
        const selected = selectedManufacturers.includes(name);
        const button = document.createElement('button');
        button.type = 'button';
        button.value = name;
        button.className = selected ? 'multi-item is-selected' : 'multi-item';
        button.setAttribute('aria-pressed', String(selected));
        const checkIcon = selected ? 'fa-square-check' : 'fa-square';
        button.innerHTML = `<i class="fa-regular ${checkIcon} multi-item__check" aria-hidden="true"></i><span class="symbol-dot" style="background:${manufacturerColors.get(name)}"></span><span>${escapeHtml(name)}</span>`;
        button.onclick = () => selectManufacturers(selected ? selectedManufacturers.filter(m => m !== name) : [...selectedManufacturers, name]);
        return button;
    });
    list.replaceChildren(...buttons);
    buttons.find(button => button.value === focusedName)?.focus({ preventScroll: true });
    const count = document.getElementById('manufacturer-count');
    if (count)
        count.textContent = `${options.filter(name => selectedManufacturers.includes(name)).length} of ${options.length}`;
    const clear = document.getElementById('manufacturer-clear');
    const all = document.getElementById('manufacturer-all');
    if (clear) {
        clear.classList.toggle('is-current', visible.every(name => !selectedManufacturers.includes(name)));
        clear.onclick = () => selectManufacturers(selectedManufacturers.filter(name => !visible.includes(name)));
    }
    if (all) {
        all.classList.toggle('is-current', visible.every(name => selectedManufacturers.includes(name)));
        all.onclick = () => selectManufacturers(visible);
    }
}
function setGraphConfigurations(preferredRun, requestedKey) {
    if (!graphBenchmarkSelect || !graphConfigurationSelect)
        return;
    const previousKey = graphConfigurationSelect.value;
    const runs = rawBenchmarks.filter(run => run.benchmark === graphBenchmarkSelect.value);
    graphGroups = graphConfigurations(runs);
    const hasPoint = (run) => run.timestamp != null && Number.isFinite(Date.parse(run.timestamp))
        && Object.values(run.metrics || {}).some(Number.isFinite);
    graphConfigurationSelect.replaceChildren(...graphGroups.map(group => {
        const label = group.runs.some(hasPoint) ? group.label : `${group.label} (no scores)`;
        return new Option(label, group.key);
    }));
    graphConfigurationSelect.disabled = graphGroups.length <= 1;
    if (requestedKey !== undefined) {
        if (!graphGroups.some(group => group.key === requestedKey)) {
            const missing = new Option('Saved configuration unavailable', requestedKey);
            missing.disabled = true;
            graphConfigurationSelect.add(missing);
            graphConfigurationSelect.disabled = !graphGroups.length;
        }
        graphConfigurationSelect.value = requestedKey;
        return;
    }
    const selected = (preferredRun && graphGroups.find(group => group.runs.includes(preferredRun)))
        || graphGroups.find(group => group.key === previousKey)
        || graphGroups.find(group => group.runs.some(run => matchesGraphFilters(run) && hasPoint(run)))
        || graphGroups[0];
    if (selected)
        graphConfigurationSelect.value = selected.key;
}
function activateTab(which) {
    const isGraph = which === "graph";
    const isTable = which === "table";
    tabGraph?.classList.toggle("is-active", isGraph);
    tabGraph?.setAttribute("aria-selected", String(isGraph));
    tabTable?.classList.toggle("is-active", isTable);
    tabTable?.setAttribute("aria-selected", String(isTable));
    panelGraph?.classList.toggle("is-active", isGraph);
    panelTable?.classList.toggle("is-active", isTable);
    if (isTable) {
        void drawTable();
    }
    if (isGraph) {
        // Force a fresh draw to ensure visibility after being hidden
        void drawChart();
    }
}
function graphHashParams() {
    return graphRouteParams({
        provider: graphProviderScope,
        benchmark: graphBenchmarkSelect?.value || '',
        configuration: graphConfigurationSelect?.value || '',
        manufacturers: selectedManufacturers,
        recordMode: recordAggMode,
    }, Array.from(manufacturerColors.keys()));
}
function graphSelectionChanged() {
    updateHash(graphHashParams());
    void drawChart();
}
function openResultsTab(tab) {
    if (!filtersInitialized) {
        navigateToHash('#' + new URLSearchParams({ view: 'results', results_tab: tab, records: recordAggMode }));
        return;
    }
    activateTab(tab);
    if (tab === 'graph') {
        updateHash(graphHashParams());
    }
    else {
        // Keep the Table's own run link when returning from the independently filtered Graph.
        updateHash({
            view: 'results', results_tab: 'table',
            results_provider: tableState.filterProvider === 'all' ? '' : tableState.filterProvider,
            results_device: tableState.filterDevice === 'all' ? '' : tableState.filterDevice,
            results_benchmark: tableState.filterBenchmark === 'all' ? '' : tableState.filterBenchmark,
            results_timestamp: rawBenchmarks.some(run => run.timestamp === tableState.filterText) ? tableState.filterText : '',
            records: recordAggMode === 'latest' ? 'latest' : '',
        });
    }
}
tabGraph?.addEventListener("click", () => openResultsTab("graph"));
tabTable?.addEventListener("click", () => openResultsTab("table"));
// ---- Duplicate-record aggregation ----
// The dataset can contain multiple records for the same provider/device/benchmark.
// Records of the same benchmark instance (matching params up to sampling-effort
// settings) collapse per the mode below: 'all-time' (default) keeps the
// best-scoring record, 'latest' the most recent one. Records that differ in a
// meaningful param (e.g. num_qubits) always stay visible as distinct results.
// The downloadable JSON always contains every record. See records.ts.
let recordAggMode = 'all-time';
// Runs indexed by provider::device::benchmark, with per-run instance
// signatures precomputed, so score adjustments avoid rescanning all runs.
let benchmarkRunsByGroup = null;
// Params that already have a dedicated display slot, so badges omit them.
const VARIANT_BADGE_EXCLUDED_PARAMS = ['benchmark_name', 'num_qubits', 'max_qubits', 'width', 'num_qubits_in_chain'];
function dedupeRunsForDisplayWithMetric(runs, metricId) {
    return dedupeRunsForDisplay(runs, recordAggMode, (run) => getMetricValue(run, metricId));
}
function syncRecordModeToggle() {
    const newsLinks = Array.from(document.querySelectorAll('[data-news-link]'));
    syncCaptionRecordMode([...captionLinks, ...newsLinks], recordAggMode);
    document.querySelectorAll('[data-record-mode]').forEach((btn) => {
        const isCurrent = btn.getAttribute('data-record-mode') === recordAggMode;
        btn.classList.toggle('is-current', isCurrent);
        btn.setAttribute('aria-pressed', String(isCurrent));
    });
}
function applyRecordModeFromRoute(route) {
    // Only an explicit hash value changes the mode; internal links that drop the
    // param keep the user's current selection.
    const raw = String(route.records || '').trim().toLowerCase();
    if (raw !== 'latest' && raw !== 'all-time')
        return;
    recordAggMode = raw;
    syncRecordModeToggle();
}
function recordModeToggleHtml() {
    return `
    <span class="record-toggle__label">Record type</span>
    <button type="button" class="btn-mini" data-record-mode="all-time" aria-pressed="false" title="Show the highest recorded score for each device and benchmark configuration">Best recorded</button>
    <button type="button" class="btn-mini" data-record-mode="latest" aria-pressed="false" title="Show the most recent recorded result for each device and benchmark configuration">Latest</button>
  `;
}
function setRecordAggMode(mode) {
    if (recordAggMode === mode)
        return;
    recordAggMode = mode;
    syncRecordModeToggle();
    const graphIsVisible = viewResults && !viewResults.hidden && panelGraph?.classList.contains('is-active');
    if (graphIsVisible && filtersInitialized)
        updateHash(graphHashParams());
    else
        updateHash({ records: mode === 'latest' ? 'latest' : '' });
    if (viewResults && !viewResults.hidden) {
        // Redraw only the visible panel; activateTab redraws the other on switch.
        if (panelGraph?.classList.contains('is-active'))
            void drawChart();
        if (panelTable?.classList.contains('is-active'))
            void drawTable();
    }
    if (viewPlatforms && !viewPlatforms.hidden) {
        void rerenderPlatformsRoute();
    }
}
document.addEventListener('click', (event) => {
    const target = event.target;
    const btn = target?.closest?.('[data-record-mode]');
    if (!btn)
        return;
    const mode = btn.getAttribute('data-record-mode');
    if (mode === 'all-time' || mode === 'latest')
        setRecordAggMode(mode);
});
syncRecordModeToggle();
async function initBenchmarksDocsView() {
    if (docsLoaded)
        return;
    docsLoaded = true;
    if (!benchmarksDocsIframe)
        return;
    try {
        const config = appConfigCache || await loadAppConfig();
        const url = (config && typeof config.gymDocsUrl === 'string' && String(config.gymDocsUrl).trim())
            ? String(config.gymDocsUrl).trim()
            : DEFAULT_GYM_DOCS_URL;
        benchmarksDocsIframe.src = url;
    }
    catch (err) {
        benchmarksDocsIframe.src = DEFAULT_GYM_DOCS_URL;
    }
}
function activateView(which, skipHashUpdate = false) {
    // Give navigation into and out of the archive its own history entry, so Back
    // returns to the update or view the reader came from.
    if (!skipHashUpdate && (which === 'news' || (viewNews && !viewNews.hidden))) {
        const params = new URLSearchParams({ view: which });
        appendRecordModeParam(params);
        navigateToHash(which === 'platforms' ? buildPlatformsListHash() : '#' + params.toString());
        return;
    }
    const isResults = which === 'results';
    const isPlatforms = which === 'platforms';
    const isBenchmarks = which === 'benchmarks';
    const isNews = which === 'news';
    viewResultsBtn?.classList.toggle('is-active', isResults);
    viewResultsBtn?.setAttribute('aria-selected', String(isResults));
    viewPlatformsBtn?.classList.toggle('is-active', isPlatforms);
    viewPlatformsBtn?.setAttribute('aria-selected', String(isPlatforms));
    viewBenchmarksBtn?.classList.toggle('is-active', isBenchmarks);
    viewBenchmarksBtn?.setAttribute('aria-selected', String(isBenchmarks));
    if (heroResultsLead)
        heroResultsLead.hidden = !isResults;
    if (heroPlatformsLead)
        heroPlatformsLead.hidden = !isPlatforms;
    if (heroBenchmarksLead)
        heroBenchmarksLead.hidden = !isBenchmarks;
    if (heroNewsLead)
        heroNewsLead.hidden = !isNews;
    if (viewResults)
        viewResults.hidden = !isResults;
    if (viewPlatforms)
        viewPlatforms.hidden = !isPlatforms;
    if (viewBenchmarks)
        viewBenchmarks.hidden = !isBenchmarks;
    if (viewNews)
        viewNews.hidden = !isNews;
    if (insightsSection)
        insightsSection.hidden = isNews;
    // When hash routing is driving view changes, it will load the relevant sub-view
    // (platform list vs platform detail vs help page). Avoid racing those renders here.
    if (!skipHashUpdate) {
        if (isPlatforms)
            initPlatformsView(true);
        if (isBenchmarks)
            void initBenchmarksDocsView();
    }
    if (!skipHashUpdate) {
        if (isPlatforms)
            updatePlatformsListHash();
        else if (isResults)
            openResultsTab(panelGraph?.classList.contains('is-active') ? 'graph' : 'table');
        else
            updateHash({ view: which });
    }
}
viewResultsBtn?.addEventListener('click', () => activateView('results'));
viewPlatformsBtn?.addEventListener('click', () => activateView('platforms'));
viewBenchmarksBtn?.addEventListener('click', () => activateView('benchmarks'));
let benchmarkPages = [];
function stableHash(input) {
    let hash = 0;
    for (let i = 0; i < input.length; i += 1) {
        hash = ((hash * 31) + input.charCodeAt(i)) >>> 0;
    }
    return hash.toString(36);
}
function buildFallbackUpdateId(item, index) {
    const date = String(item?.date || '').trim();
    const title = String(item?.title || '').trim();
    const href = String(item?.href || '').trim();
    const body = String(item?.body || '').trim();
    const signature = [date, title, href, body].filter(Boolean).join('|');
    const stem = sanitizeFileStem([date, title].filter(Boolean).join('-')).slice(0, 64);
    const hash = stableHash(signature || `update-${index + 1}`);
    return `${stem || 'update'}-${hash}`;
}
function focusNewsFromHash() {
    if (!viewNews || viewNews.hidden)
        return;
    const targetId = String(parseHash().update || '').trim();
    const cards = Array.from(viewNews.querySelectorAll('[data-update-id]'));
    const match = cards.find((card) => String(card.getAttribute('data-update-id') || '') === targetId);
    const target = match || document.getElementById('news-heading');
    target?.scrollIntoView({ block: 'start' });
    target?.focus({ preventScroll: true });
    if (!match)
        return;
    match.classList.add('update-card--highlight');
    setTimeout(() => match.classList.remove('update-card--highlight'), 2400);
}
let updatesPromise = null;
function initUpdates() {
    if (!updatesPromise)
        updatesPromise = loadAppConfig().then(renderUpdates);
    return updatesPromise;
}
function renderUpdateCard(u, archive = false) {
    const dateLabel = u.date ? formatDateOnly(u.date) : '';
    const meta = dateLabel ? `<p class="update-card__meta"><time datetime="${escapeAttr(u.date)}">${escapeHtml(dateLabel)}</time></p>` : '';
    const permalink = '#view=news&update=' + encodeURIComponent(u.id);
    const heading = archive ? 'h3' : 'h4';
    const title = u.title ? `<${heading} class="update-card__title"><a href="${escapeAttr(permalink)}" data-news-link>${escapeHtml(u.title)}</a></${heading}>` : '';
    const body = u.body ? `<p class="update-card__body">${escapeHtml(u.body)}</p>` : '';
    const link = u.href
        ? `<a class="update-card__link" href="${escapeAttr(u.href)}" target="_blank" rel="noopener">${escapeHtml(u.linkText || 'Learn more')}</a>`
        : '';
    return `<div class="update-card" id="${archive ? 'news-' : ''}update-${escapeAttr(u.id)}" data-update-id="${escapeAttr(u.id)}" role="listitem" tabindex="-1">${meta}${title}${body}${link}</div>`;
}
async function renderUpdates(config) {
    const section = document.getElementById('updates-section');
    const track = document.getElementById('updates-track');
    const newsList = document.getElementById('news-list');
    const newsStatus = document.getElementById('news-status');
    if (!section || !track || !newsList || !newsStatus)
        return;
    const url = (config && typeof config.updatesUrl === 'string' && String(config.updatesUrl).trim())
        ? String(config.updatesUrl).trim()
        : UPDATES_JSON;
    let items = [];
    try {
        const resp = await fetch(appendCacheBust(url), { cache: 'no-store' });
        if (!resp.ok)
            throw new Error(`HTTP ${resp.status}`);
        const json = await resp.json();
        if (!Array.isArray(json))
            throw new Error('Invalid updates list');
        items = json;
    }
    catch (err) {
        newsStatus.textContent = 'Updates could not be loaded. Please try again later.';
        return;
    }
    const usedUpdateIds = new Set();
    const normalized = items
        .map((u, index) => {
        const explicitId = u?.id ? String(u.id).trim() : '';
        const baseId = explicitId || buildFallbackUpdateId(u, index);
        let uniqueId = baseId;
        let duplicateCounter = 2;
        while (usedUpdateIds.has(uniqueId)) {
            uniqueId = `${baseId}-${duplicateCounter}`;
            duplicateCounter += 1;
        }
        usedUpdateIds.add(uniqueId);
        return {
            id: uniqueId,
            date: u?.date ? String(u.date) : '',
            title: u?.title ? String(u.title) : '',
            body: u?.body ? String(u.body) : '',
            href: u?.href ? String(u.href) : '',
            linkText: u?.linkText ? String(u.linkText) : '',
        };
    })
        .filter((u) => u.title || u.body);
    if (!normalized.length) {
        newsStatus.textContent = 'No updates yet. Check back soon.';
        return;
    }
    const sorted = normalized
        .slice()
        .sort((a, b) => String(b.date || '').localeCompare(String(a.date || '')));
    track.innerHTML = sorted.map((u) => renderUpdateCard(u)).join('');
    newsList.innerHTML = sorted.map((u) => renderUpdateCard(u, true)).join('');
    bindCaptionLinks(Array.from(document.querySelectorAll('.update-card [data-news-link]')), navigateToHash);
    syncRecordModeToggle();
    section.hidden = false;
    newsStatus.hidden = true;
}
(async () => {
    const config = await loadAppConfig();
    setupBenchmarkSearch(config);
    void initUpdates();
    // Wire data download links (force download via Blob when possible)
    const wireDownload = (selector, url, fallbackName, preferFallbackName = false) => {
        document.querySelectorAll(selector).forEach(a => {
            // Set href + download attribute as a fallback
            a.href = url;
            let name = fallbackName;
            if (!preferFallbackName) {
                try {
                    const u = new URL(url, window.location.href);
                    const base = (u.pathname.split('/').pop() || fallbackName).split('?')[0];
                    if (base)
                        name = base;
                }
                catch { }
            }
            a.setAttribute('download', name);
            a.removeAttribute('target');
            a.removeAttribute('rel');
            const handler = async (ev) => {
                ev.preventDefault();
                try {
                    const isCross = (() => {
                        try {
                            const u = new URL(url, window.location.href);
                            return u.origin !== window.location.origin;
                        }
                        catch {
                            return false;
                        }
                    })();
                    // Try CORS fetch first; for same-origin this always works.
                    const res = await fetch(url, { mode: isCross ? 'cors' : 'same-origin', credentials: 'omit' });
                    if (!res.ok)
                        throw new Error(`HTTP ${res.status}`);
                    // If opaque due to CORS, this will throw when reading the body
                    const blob = await res.blob();
                    const objectUrl = URL.createObjectURL(blob);
                    const tmp = document.createElement('a');
                    tmp.href = objectUrl;
                    tmp.download = name;
                    document.body.appendChild(tmp);
                    tmp.click();
                    setTimeout(() => {
                        URL.revokeObjectURL(objectUrl);
                        tmp.remove();
                    }, 0);
                }
                catch (err) {
                    // Fallback: rely on native download attribute (may be ignored cross-origin)
                    try {
                        a.click();
                    }
                    catch {
                        // Last resort: open in a new tab so the user can save manually
                        window.open(url, '_blank', 'noopener');
                    }
                }
            };
            // Avoid duplicate listeners if re-wired
            a.addEventListener('click', handler);
        });
    };
    try {
        const bUrl = (config && config.benchmarksUrl) || DEFAULT_BENCHMARKS_URL;
        wireDownload('.link-benchmarks-json', bUrl, 'benchmarks.json');
    }
    catch { }
    try {
        const pUrl = (config && config.platformsIndexUrl) || DEFAULT_PLATFORMS_INDEX_URL;
        wireDownload('.link-platforms-json', pUrl, 'platform-index.json', true);
    }
    catch { }
    // ---- Guided Tour ----
    // Initializes the tour logic from tour.js (which attaches MetriqTour to window)
    const MetriqTourCtor = window.MetriqTour;
    let tourInstance = null;
    if (typeof MetriqTourCtor === 'function') {
        try {
            tourInstance = new MetriqTourCtor();
        }
        catch {
            tourInstance = null;
        }
    }
    const startTourBtn = document.getElementById('start-tour-btn');
    if (startTourBtn && tourInstance && typeof tourInstance.start === 'function') {
        startTourBtn.addEventListener('click', (e) => {
            e.preventDefault();
            tourInstance.start();
        });
    }
    // Check if it's the first visit (only if the instance is usable)
    // if (tourInstance && typeof tourInstance.checkFirstVisit === 'function') {
    //   tourInstance.checkFirstVisit();
    // }
})();
// Set an initial view without mutating the URL; hash routing below will apply deep links.
activateView('platforms', true);
// ---- Hash routing for deep links ----
function parseHash() {
    const raw = location.hash.replace(/^#/, '').trim();
    const p = new URLSearchParams(raw);
    const o = {};
    p.forEach((v, k) => { o[k] = v; });
    return o;
}
const PLATFORM_LIST_ROUTE_KEYS = [
    'platform_provider',
    'platform_manufacturer',
    'show_retired',
    'platform_sort',
    'platform_sort_dir',
];
const PLATFORM_SUBVIEW_ROUTE_KEYS = [
    'provider',
    'device',
    'help',
    'compare_provider_a',
    'compare_device_a',
    'compare_provider_b',
    'compare_device_b',
];
function currentPlatformListRoute() {
    return {
        ...platformFilters,
        showRetiredDevices,
        sortKey: platformSortKey,
        sortDirection: platformSortDir,
    };
}
function platformListHashUpdate() {
    return {
        platform_provider: '',
        platform_manufacturer: '',
        show_retired: '',
        platform_sort: '',
        platform_sort_dir: '',
        ...serializePlatformListRoute(currentPlatformListRoute()),
    };
}
function updatePlatformsListHash() {
    updateHash({ view: 'platforms', ...platformListHashUpdate() });
}
function applyPlatformListRoute(route) {
    const state = parsePlatformListRoute(route);
    platformFilters.provider = state.provider;
    platformFilters.manufacturer = state.manufacturer;
    showRetiredDevices = state.showRetiredDevices;
    platformSortKey = state.sortKey;
    platformSortDir = state.sortDirection;
}
function updateHash(next) {
    try {
        suppressHashHandler = true;
        const cur = parseHash();
        const merged = { ...cur, ...next };
        if ('view' in next) {
            if (next.view !== 'platforms') {
                PLATFORM_SUBVIEW_ROUTE_KEYS.forEach((key) => { delete merged[key]; });
                PLATFORM_LIST_ROUTE_KEYS.forEach((key) => { delete merged[key]; });
            }
            else {
                const opensPlatformSubview = PLATFORM_SUBVIEW_ROUTE_KEYS.some((key) => Boolean(next[key]));
                if (opensPlatformSubview) {
                    PLATFORM_LIST_ROUTE_KEYS.forEach((key) => { delete merged[key]; });
                }
                else {
                    PLATFORM_SUBVIEW_ROUTE_KEYS.forEach((key) => { delete merged[key]; });
                    PLATFORM_LIST_ROUTE_KEYS.forEach((key) => {
                        if (!(key in next))
                            delete merged[key];
                    });
                }
            }
            for (const key of ['results_provider', 'results_device', 'results_benchmark', 'results_timestamp',
                'results_tab', 'results_anchor', 'results_configuration', 'results_manufacturers']) {
                if (next.view !== 'results' || !(key in next))
                    delete merged[key];
            }
        }
        const hasScopedRoute = Boolean(merged.provider
            || merged.device
            || merged.help
            || merged.compare_provider_a
            || merged.compare_device_a
            || merged.compare_provider_b
            || merged.compare_device_b
            || merged.platform_provider
            || merged.platform_manufacturer
            || merged.show_retired
            || merged.platform_sort
            || merged.platform_sort_dir
            || merged.results_provider
            || merged.results_device
            || merged.results_benchmark
            || merged.results_timestamp
            || merged.results_tab);
        if (hasScopedRoute || ('view' in next && next.view !== 'news')) {
            delete merged.update;
        }
        const p = new URLSearchParams();
        Object.entries(merged).forEach(([k, v]) => { if (v != null && v !== '')
            p.set(k, v); });
        const nh = '#' + p.toString();
        if (location.hash !== nh)
            history.replaceState(null, '', nh);
    }
    finally {
        setTimeout(() => { suppressHashHandler = false; }, 0);
    }
}
function appendRecordModeParam(params) {
    if (recordAggMode === 'latest')
        params.set('records', 'latest');
}
function buildPlatformsListHash() {
    const params = new URLSearchParams({
        view: 'platforms',
        ...serializePlatformListRoute(currentPlatformListRoute()),
    });
    appendRecordModeParam(params);
    return '#' + params.toString();
}
function buildPlatformsHelpHash(topic) {
    const params = new URLSearchParams({ view: 'platforms', help: topic });
    appendRecordModeParam(params);
    return '#' + params.toString();
}
function navigateToPlatform(provider, device) {
    // Let the hashchange event drive routing to avoid “first click” no-op.
    suppressHashHandler = false;
    const params = new URLSearchParams({ view: 'platforms', provider, device });
    appendRecordModeParam(params);
    const newHash = '#' + params.toString();
    if (location.hash !== newHash) {
        location.hash = newHash;
    }
    else {
        // If hash is unchanged, route immediately.
        applyHashRouting();
    }
    // Fallback: ensure routing runs even if the hashchange event is suppressed by the browser.
    setTimeout(() => {
        if (suppressHashHandler)
            suppressHashHandler = false;
        applyHashRouting();
    }, 0);
}
function buildResultsHash(provider, device, benchmark, timestamp = '', tab = 'table') {
    const params = new URLSearchParams({
        view: 'results',
        results_provider: provider,
        results_device: device,
        results_benchmark: benchmark,
        results_tab: tab,
    });
    if (timestamp)
        params.set('results_timestamp', timestamp);
    if (tab === 'table')
        params.set('results_anchor', 'table');
    appendRecordModeParam(params);
    return '#' + params.toString();
}
let pendingResultsTableCenterScroll = false;
function applyResultsRoute(route) {
    const requestedProvider = String(route.results_provider || '').trim();
    const availableProviders = uniqueValues(rawBenchmarks, 'provider');
    const invalidProvider = Boolean(requestedProvider && !availableProviders.includes(requestedProvider));
    const provider = availableProviders.includes(requestedProvider) ? requestedProvider : '';
    const device = invalidProvider ? '' : String(route.results_device || '').trim();
    const benchmark = invalidProvider ? '' : String(route.results_benchmark || '').trim();
    const timestamp = invalidProvider ? '' : String(route.results_timestamp || '').trim();
    const tab = route.results_tab === 'graph' ? 'graph' : 'table';
    const savedGraph = tab === 'graph' && !invalidProvider
        && (route.results_configuration !== undefined || route.results_manufacturers !== undefined);
    applyRecordModeFromRoute(route);
    if (invalidProvider) {
        updateHash({ view: 'results', results_tab: tab });
    }
    const previousScope = graphProviderScope;
    graphProviderScope = provider;
    if (savedGraph || invalidProvider || provider || benchmark || previousScope) {
        selectedManufacturers = manufacturersFromRoute(savedGraph ? route.results_manufacturers : undefined, Array.from(manufacturerColors.keys()));
        if (benchmark && graphBenchmarkSelect) {
            graphBenchmarkSelect.value = benchmark;
            const linkedRun = timestamp && rawBenchmarks.find(run => run.benchmark === benchmark && (!provider || run.provider === provider)
                && (!device || run.device === device) && run.timestamp === timestamp);
            setGraphConfigurations(linkedRun, savedGraph ? route.results_configuration : undefined);
        }
        renderManufacturerLegend();
    }
    if (!savedGraph && (invalidProvider || provider || device || benchmark || timestamp)) {
        tableState.filterProvider = provider || 'all';
        tableState.filterManufacturer = 'all';
        tableState.filterDevice = device || 'all';
        tableState.filterBenchmark = benchmark || 'all';
        tableState.filterText = timestamp || '';
        tableState.sortKey = 'timestamp';
        tableState.sortDir = 'desc';
    }
    pendingResultsTableCenterScroll = tab === 'table' && route.results_anchor === 'table';
    activateTab(tab);
    if (tab === 'graph' && filtersInitialized && graphBenchmarkSelect?.value)
        updateHash(graphHashParams());
}
function scrollHelpPanelIntoView(container) {
    requestAnimationFrame(() => {
        const panel = container.querySelector('.detail-page');
        (panel || container).scrollIntoView({ block: 'center', behavior: 'auto' });
    });
}
function renderInlineMath(tex) {
    const renderer = window.katex;
    if (renderer && typeof renderer.renderToString === 'function') {
        return renderer.renderToString(tex, { throwOnError: false, displayMode: false });
    }
    return `<code>${escapeHtml(tex)}</code>`;
}
function renderDisplayMath(tex) {
    const renderer = window.katex;
    if (renderer && typeof renderer.renderToString === 'function') {
        return renderer.renderToString(tex, { throwOnError: false, displayMode: true });
    }
    return `<pre style="white-space:pre-wrap;margin:8px 0;background:#f8fafc;border:1px solid #eef2ff;border-radius:8px;padding:10px;overflow:auto;">$$\n${escapeHtml(tex)}\n$$</pre>`;
}
function setMetriqGymSuiteMetadata(suiteDefinition) {
    const metadata = resolveMetriqGymSuiteMetadata(suiteDefinition);
    if (metadata)
        metriqGymSuiteMetadata = metadata;
    return metadata;
}
function invalidateMetriqGymSuiteMetadata() {
    metriqGymSuiteMetadata = null;
    document.querySelectorAll('[data-suite-version-context]').forEach((element) => {
        element.remove();
    });
}
function renderSuiteVersionControlHtml() {
    if (!metriqGymSuiteMetadata)
        return '';
    return `
    <label class="suite-version-control" data-suite-version-context>
      <span class="suite-version-control__label">Suite version</span>
      <select class="suite-version-control__select" aria-label="Metriq Score suite version" title="Only suite version ${escapeAttr(metriqGymSuiteMetadata.version)} is currently available">
        <option value="${escapeAttr(metriqGymSuiteMetadata.version)}" selected>${escapeHtml(metriqGymSuiteMetadata.version)}</option>
      </select>
    </label>
  `.trim();
}
function renderMetriqScoreHelp() {
    const container = document.getElementById('platforms-container');
    if (!container)
        return;
    const suiteVersion = metriqGymSuiteMetadata?.version || '';
    container.innerHTML = `
    <div class="detail-page" style="display:flex;flex-direction:column;gap:18px;padding-top:4px;">
      <div class="meta"><a href="${escapeAttr(buildPlatformsListHash())}" style="color:#2563eb;text-decoration:none;">← Back to Platforms</a></div>
      <div style="display:flex;flex-direction:column;gap:8px;">
        <h3 style="margin:0;">Metriq Score</h3>
        <div class="meta">What the “Metriq Score” column means${suiteVersion ? ` <span data-suite-version-context>· Current benchmark suite ${escapeHtml(suiteVersion)}</span>` : ''}</div>
      </div>
      <div style="background:#fff;border:1px solid #dbeafe;border-radius:14px;padding:16px;box-shadow:0 12px 28px rgba(15,23,42,.06);">
        <p style="margin:0 0 10px;line-height:1.55;">
          Metriq Score is an aggregate score computed from benchmark results. It is intended as a single number that summarizes device performance.
        </p>
        ${suiteVersion ? `
          <p data-suite-version-context style="margin:0 0 10px;line-height:1.55;">
            This view is configured with benchmark suite version <strong>${escapeHtml(suiteVersion)}</strong>. Suite definitions are versioned, and later releases may change their benchmark composition or weights. A suite version is distinct from the data series shown for an individual device score.
          </p>
        ` : ''}
        <p style="margin:0 0 8px;line-height:1.55;">
          In broad strokes, the composite score is calculated as:
        </p>
        <ol style="margin:0 0 10px;padding-left:18px;line-height:1.55;">
          <li>
            Measurements at different circuit widths are combined using each benchmark's scoring rule. Most benchmarks aggregate raw measurements first, then normalize against the same aggregate for the baseline device. EPLG uses a harmonic mean of normalized scores.
          </li>
          <li>
            Missing measurements receive the existing coverage penalty; their weights are retained. The benchmark subscores are then combined using the suite weights defined in
            <a href="https://github.com/unitaryfoundation/metriq-data/blob/main/scripts/scoring.json" target="_blank" rel="noopener" style="color:#2563eb;text-decoration:none;font-weight:600;">scoring.json</a>.
          </li>
        </ol>
        <p style="margin:0 0 10px;line-height:1.55;">
          Click any score cell in the Platforms table to view a breakdown (series, value, and component weights) for that device.
        </p>
      </div>
    </div>
  `.trim();
}
function renderOverlapMetriqScoreHelp() {
    const container = document.getElementById('platforms-container');
    if (!container)
        return;
    const compareBackHash = buildCompareHashFromRoute(parseHash());
    const backHash = compareBackHash || buildPlatformsListHash();
    const backLabel = compareBackHash ? 'Back to comparison' : 'Back to Platforms';
    const metriqScoreLink = `<a href="${escapeAttr(buildPlatformsHelpHash('metriq-score'))}" style="color:#2563eb;text-decoration:none;font-weight:600;">Metriq Score</a>`;
    const metriqFormula = renderDisplayMath('\\mathrm{MS}(d,s) = \\sum_{b \\in B} w_b\\mathrm{BS}_b(d,s)');
    const overlapFormula = renderDisplayMath('\\mathrm{OS}(d,s;C) = \\sum_{b \\in B} w_b\\mathrm{BS}_b(d,s;C)');
    container.innerHTML = `
    <div class="detail-page" style="display:flex;flex-direction:column;gap:18px;padding-top:4px;">
      <div class="meta"><a href="${escapeAttr(backHash)}" style="color:#2563eb;text-decoration:none;">← ${escapeHtml(backLabel)}</a></div>
      <div style="display:flex;flex-direction:column;gap:8px;">
        <h3 style="margin:0;">Overlap Score</h3>
        <div class="meta">What the "Overlap Score" comparison value means</div>
      </div>
      <div style="background:#fff;border:1px solid #dbeafe;border-radius:14px;padding:16px;box-shadow:0 12px 28px rgba(15,23,42,.06);">
        <p style="margin:0 0 10px;line-height:1.55;">
          Overlap Score uses the same scoring rules as ${metriqScoreLink}, with a shared set of measurements for the two devices.
        </p>
        <p style="margin:0 0 10px;line-height:1.55;">
          The standard Metriq Score combines benchmark subscores using the suite's weights:
        </p>
        ${metriqFormula}
        <p style="margin:0 0 10px;line-height:1.55;">
          Most benchmark subscores aggregate raw measurements across circuit widths before normalizing against the baseline. EPLG uses a harmonic mean of normalized scores.
        </p>
        <p style="margin:0 0 10px;line-height:1.55;">
          For Overlap Score, a measurement is used only when it is available for both devices. Otherwise it is treated as missing on both sides, using the same missing-measurement rule and coverage penalty as Metriq Score. Each device keeps its original suite and component weights; excluded weights are not redistributed.
        </p>
        ${overlapFormula}
        <p style="margin:0;line-height:1.55;">
          Here, C is the shared measurement set. With complete overlap and coverage, each device's Overlap Score equals its Metriq Score. With partial overlap it can still be higher, because the measurements used in a benchmark's aggregate have changed. The Weight column shows both devices' weights when their score series use different configurations.
        </p>
      </div>
    </div>
  `.trim();
    scrollHelpPanelIntoView(container);
}
async function applyHashRouting() {
    if (suppressHashHandler)
        return;
    const requestedHash = location.hash;
    const h = parseHash();
    // Keep existing RSS and shared #update=… links working in the archive.
    const viewParam = String(h.view || (h.update ? 'news' : 'platforms'));
    const view = (viewParam === 'platforms')
        ? 'platforms'
        : (viewParam === 'news' ? 'news' : (viewParam === 'benchmarks' ? 'benchmarks' : 'results'));
    activateView(view, true);
    applyRecordModeFromRoute(h);
    if (view === 'news') {
        await initUpdates();
        focusNewsFromHash();
        return;
    }
    if (view === 'platforms') {
        await rerenderPlatformsRoute(h);
        return;
    }
    if (view === 'results') {
        if (!Array.isArray(rawBenchmarks) || rawBenchmarks.length === 0) {
            await initBenchmarksView();
            if (location.hash !== requestedHash)
                return;
        }
        applyResultsRoute(h);
        return;
    }
    if (view === 'benchmarks') {
        await initBenchmarksDocsView();
    }
}
async function rerenderPlatformsRoute(h = parseHash()) {
    const helpTopic = String(h.help || '');
    if (helpTopic === 'metriq-score') {
        renderMetriqScoreHelp();
        void loadAppConfig().then(() => {
            if (parseHash().help === 'metriq-score')
                renderMetriqScoreHelp();
            const needsRemoteMetadata = !metriqGymSuiteMetadata;
            void loadMetriqGymSuiteDefinition().then((definition) => {
                if (needsRemoteMetadata && definition && parseHash().help === 'metriq-score') {
                    renderMetriqScoreHelp();
                }
            });
        });
        return;
    }
    if (helpTopic === 'overlap-metriq-score') {
        renderOverlapMetriqScoreHelp();
        return;
    }
    if (h.compare_provider_a && h.compare_device_a && h.compare_provider_b && h.compare_device_b) {
        await showPlatformComparePage(h.compare_provider_a, h.compare_device_a, h.compare_provider_b, h.compare_device_b);
        return;
    }
    if (h.provider && h.device) {
        await showPlatformDetailPage(h.provider, h.device);
        return;
    }
    applyPlatformListRoute(h);
    await initPlatformsView(true);
}
function navigateToHash(hash) {
    suppressHashHandler = false;
    // Reapply an already active link after local view changes.
    if (location.hash === hash)
        void applyHashRouting();
    else
        location.hash = hash;
}
bindCaptionLinks(captionLinks, navigateToHash);
bindCaptionLinks(Array.from(document.querySelectorAll('[data-news-link]')), navigateToHash);
window.addEventListener('hashchange', () => { applyHashRouting(); });
applyHashRouting();
async function loadBenchmarks() {
    if (!benchmarksPromise) {
        benchmarksPromise = (async () => {
            const config = await loadAppConfig();
            const url = config.benchmarksUrl || DEFAULT_BENCHMARKS_URL;
            const requestUrl = appendCacheBust(url);
            const resp = await fetch(requestUrl, { cache: 'no-store' });
            if (!resp.ok) {
                throw new Error(`HTTP ${resp.status} loading ${url}`);
            }
            const json = await resp.json();
            if (!Array.isArray(json)) {
                throw new Error(`Benchmark data at ${url} is not a JSON array`);
            }
            const looksLikeEtl = json.length > 0 && typeof json[0] === 'object' && json[0] !== null && ('results' in json[0] || 'params' in json[0] || 'job_type' in json[0]);
            const manufacturerFor = buildRunManufacturerLookup(json);
            const rows = json.map(row => {
                const run = normalizeRun(looksLikeEtl ? adaptMetriqEtlRow(row) : row);
                run.manufacturer = manufacturerFor(row);
                return run;
            });
            const normalized = withoutHiddenProviders(rows, config);
            benchmarkRunsByGroup = buildBenchmarkRunIndex(normalized);
            return normalized;
        })();
    }
    return benchmarksPromise;
}
async function loadPlatformsIndex() {
    if (!platformsPromise) {
        platformsPromise = (async () => {
            const config = await loadAppConfig();
            const url = (config && config.platformsIndexUrl) || DEFAULT_PLATFORMS_INDEX_URL;
            try {
                const resp = await fetch(appendCacheBust(url), { cache: 'no-store' });
                if (!resp.ok)
                    throw new Error(`HTTP ${resp.status} loading ${url}`);
                const json = await resp.json();
                if (json && Array.isArray(json.platforms)) {
                    setDatasetGeneratedDate(json.generated_at);
                    setPublishedBaseline(json.baseline);
                    const platforms = withoutHiddenProviders(json.platforms, config);
                    setPlatformsIndexCache(platforms);
                    warnIfPublishedBaselineMissing(json.platforms);
                    return { ...json, platforms };
                }
                setDatasetGeneratedDate(null);
                setPublishedBaseline(null);
                setPlatformsIndexCache([]);
                return { generated_at: null, platforms: [] };
            }
            catch (err) {
                console.warn('[platforms] failed to load index:', err);
                setDatasetGeneratedDate(null);
                setPublishedBaseline(null);
                setPlatformsIndexCache([]);
                return { generated_at: null, platforms: [] };
            }
        })();
    }
    return platformsPromise;
}
// Counts behind a coverage ratio, for tooltips and the compare view.
function coverageExclusionNotes(coverage) {
    const notes = [];
    if (coverage.unsupported > 0)
        notes.push(`${coverage.unsupported} not supported`);
    if (coverage.notApplicable > 0)
        notes.push(`${coverage.notApplicable} not applicable`);
    if (coverage.errored > 0)
        notes.push(`${coverage.errored} with a reported error`);
    return notes;
}
function formatCompareCoverage(coverage) {
    if (!coverage)
        return '–';
    const notes = coverageExclusionNotes(coverage);
    if (coverage.runnable <= 0) {
        return notes.length ? `– (${notes.join(', ')})` : '–';
    }
    const pct = Math.round((coverage.covered / coverage.runnable) * 100);
    const base = `${pct}% (${coverage.covered} of ${coverage.runnable})`;
    return notes.length ? `${base}, ${notes.join(', ')}` : base;
}
async function loadPlatformScores() {
    if (platformScoresCache)
        return platformScoresCache;
    platformScoresCache = new Map();
    const data = await loadPlatformsIndex();
    const platforms = Array.isArray(data.platforms) ? data.platforms : [];
    const config = await loadAppConfig();
    const indexUrl = (config && config.platformsIndexUrl) || DEFAULT_PLATFORMS_INDEX_URL;
    const base = getPlatformsBaseUrl(indexUrl) || 'https://unitaryfoundation.github.io/metriq-data/platforms';
    await Promise.all(platforms.map(async (p) => {
        const provider = String(p.provider || '');
        const device = String(p.device || '');
        if (!provider || !device)
            return;
        const key = getDeviceKey(provider, device);
        const detailUrl = `${base}/${encodeURIComponent(provider)}/${encodeURIComponent(device)}.json`;
        try {
            const resp = await fetch(appendCacheBust(detailUrl), { cache: 'no-store' });
            if (!resp.ok)
                return;
            const json = await resp.json();
            if (!platformDetailsCache)
                platformDetailsCache = new Map();
            platformDetailsCache.set(key, json);
            const ms = json && json.metriq_score;
            const val = ms && typeof ms.value === 'number' ? Number(ms.value) : null;
            if (val !== null && Number.isFinite(val)) {
                platformScoresCache.set(key, val);
            }
        }
        catch {
            // ignore errors
        }
    }));
    return platformScoresCache;
}
function withAdjustedMetriqScore(detail) {
    if (recordAggMode !== 'all-time' || !benchmarkRunsByGroup)
        return detail;
    return adjustMetriqScoreForRecords(detail, benchmarkRunsByGroup);
}
function getPlatformsBaseUrl(indexUrl) {
    try {
        if (!indexUrl)
            return null;
        if (indexUrl.endsWith('/index.json')) {
            return indexUrl.slice(0, -('/index.json'.length));
        }
        return indexUrl.replace(/index\.json$/i, '');
    }
    catch {
        return null;
    }
}
function formatPlatformComponentRawValue(value) {
    if (value === null || value === undefined)
        return '–';
    const num = Number(value);
    if (!Number.isFinite(num))
        return String(value);
    const abs = Math.abs(num);
    if ((abs !== 0 && abs < 1e-4) || abs >= 1e6)
        return num.toExponential(3);
    if (abs >= 1000) {
        return num.toLocaleString(undefined, { maximumFractionDigits: 2 });
    }
    if (abs >= 1) {
        return num.toLocaleString(undefined, { maximumFractionDigits: 4 });
    }
    return num.toLocaleString(undefined, { maximumSignificantDigits: 6 });
}
function buildPlatformDetailUrl(provider, device, indexUrl) {
    const base = getPlatformsBaseUrl(indexUrl) || 'https://unitaryfoundation.github.io/metriq-data/platforms';
    return `${base}/${encodeURIComponent(provider)}/${encodeURIComponent(device)}.json`;
}
async function loadPlatformDetail(provider, device) {
    if (!platformDetailsCache)
        platformDetailsCache = new Map();
    const key = getDeviceKey(provider, device);
    const cached = platformDetailsCache.get(key);
    if (cached)
        return cached;
    const config = await loadAppConfig();
    const indexUrl = (config && config.platformsIndexUrl) || DEFAULT_PLATFORMS_INDEX_URL;
    const detailUrl = buildPlatformDetailUrl(provider, device, indexUrl);
    const resp = await fetch(appendCacheBust(detailUrl), { cache: 'no-store' });
    if (!resp.ok)
        throw new Error(`HTTP ${resp.status}`);
    const json = await resp.json();
    platformDetailsCache.set(key, json);
    return json;
}
function buildPlatformDetailHash(provider, device) {
    const params = new URLSearchParams({ view: 'platforms', provider, device });
    appendRecordModeParam(params);
    return '#' + params.toString();
}
function buildCompareHash(providerA, deviceA, providerB, deviceB) {
    const params = new URLSearchParams({
        view: 'platforms',
        compare_provider_a: providerA,
        compare_device_a: deviceA,
        compare_provider_b: providerB,
        compare_device_b: deviceB,
    });
    appendRecordModeParam(params);
    return '#' + params.toString();
}
function buildCompareHashFromRoute(route) {
    const providerA = String(route.compare_provider_a || '');
    const deviceA = String(route.compare_device_a || '');
    const providerB = String(route.compare_provider_b || '');
    const deviceB = String(route.compare_device_b || '');
    if (!providerA || !deviceA || !providerB || !deviceB)
        return '';
    return buildCompareHash(providerA, deviceA, providerB, deviceB);
}
function buildOverlapScoreHelpHashFromRoute(route) {
    const params = new URLSearchParams({
        view: 'platforms',
        help: 'overlap-metriq-score',
    });
    ['compare_provider_a', 'compare_device_a', 'compare_provider_b', 'compare_device_b'].forEach((key) => {
        const value = String(route[key] || '');
        if (value)
            params.set(key, value);
    });
    appendRecordModeParam(params);
    return '#' + params.toString();
}
function scrollToPlatformsLead() {
    heroPlatformsLead?.scrollIntoView({ block: 'start', behavior: 'auto' });
}
function renderPlatformOptionLabel(platform) {
    const provider = String(platform?.provider || '');
    const device = String(platform?.device || '');
    return `${device} · ${provider}`;
}
function sortPlatformsForComparison(platforms) {
    return platforms
        .map((p) => {
        const provider = String(p.provider || '');
        const device = String(p.device || '');
        const score = platformScoresCache?.get(getDeviceKey(provider, device));
        return { ...p, provider, device, score: Number(score) };
    })
        .filter((p) => p.provider && p.device)
        .sort((a, b) => {
        const as = Number.isFinite(a.score) ? a.score : Number.NEGATIVE_INFINITY;
        const bs = Number.isFinite(b.score) ? b.score : Number.NEGATIVE_INFINITY;
        if (bs !== as)
            return bs - as;
        return `${a.provider} ${a.device}`.localeCompare(`${b.provider} ${b.device}`);
    });
}
function findDefaultComparePair(platforms, _preferredProvider = '') {
    const sorted = sortPlatformsForComparison(platforms);
    return [sorted[0] || null, sorted[1] || null];
}
function findDefaultComparePeer(provider, device) {
    const currentProvider = String(provider || '');
    const currentDevice = String(device || '');
    return sortPlatformsForComparison(platformsIndexCache || [])
        .find((p) => p.provider !== currentProvider || p.device !== currentDevice) || null;
}
function normalizeCompareSelection(provider, device, fallback) {
    const exact = (platformsIndexCache || []).find((p) => String(p.provider || '') === provider && String(p.device || '') === device);
    return exact || fallback || null;
}
function extractDeviceMetadataRows(details) {
    const fields = [
        ['num_qubits', 'Device qubits'],
        ['quantum_volume', 'Quantum volume'],
        ['processor_type', 'Processor type'],
        ['basis_gates', 'Basis gates'],
        ['coupling_map', 'Coupling map'],
    ];
    return fields.map(([key, label]) => {
        const values = details.map((detail) => {
            const md = detail?.current?.device_metadata ?? detail?.device_metadata ?? {};
            const value = md?.[key];
            if (Array.isArray(value))
                return value.length > 8 ? `${value.length} entries` : value.join(', ');
            if (value && typeof value === 'object')
                return `${Object.keys(value).length} entries`;
            return value === null || value === undefined || value === '' ? '–' : String(value);
        });
        return { key, label, values };
    }).filter((row) => row.values.some((v) => v !== '–'));
}
function getProviderCompareTheme(provider) {
    const p = String(provider || '').toLowerCase();
    if (p.includes('ibm'))
        return 'ibm';
    if (p.includes('quantinuum') || p.includes('quantinum'))
        return 'quantinuum';
    if (p.includes('aws') || p.includes('amazon') || p.includes('braket'))
        return 'aws';
    if (p.includes('origin'))
        return 'origin';
    return 'default';
}
function getProviderCompareOptionStyle(provider) {
    const theme = getProviderCompareTheme(provider);
    if (theme === 'ibm')
        return 'background-color:#87ceeb;color:#0f172a;';
    if (theme === 'quantinuum')
        return 'background-color:#000;color:#fff;';
    if (theme === 'aws')
        return 'background-color:#ff9900;color:#111827;';
    if (theme === 'origin')
        return 'background-color:#fff;color:#111827;';
    return '';
}
function renderCompareMetricRow(label, aHtml, bHtml) {
    return renderCompareMetricRowHtml(escapeHtml(label), aHtml, bHtml);
}
function renderCompareMetricRowHtml(labelHtml, aHtml, bHtml) {
    return `<tr><th scope="row">${labelHtml}</th><td>${aHtml}</td><td>${bHtml}</td></tr>`;
}
function renderCompareMaybeBetterNumber(value, otherValue, digits) {
    const valueHtml = value !== null && Number.isFinite(value) ? value.toFixed(digits) : '–';
    const isBetter = value !== null && otherValue !== null && Number.isFinite(value) && Number.isFinite(otherValue) && value > otherValue;
    return isBetter ? `<strong class="compare-better-value">${escapeHtml(valueHtml)}</strong>` : escapeHtml(valueHtml);
}
// ---- Reported outcomes ----
// metriq-data records can report the outcome of an attempt instead of a
// result (error / unsupported / not_applicable). The ETL stamps the winning
// outcome onto the Metriq Score component when no completed record exists for
// that benchmark instance; the raw record keeps the full detail.
const REPORTED_OUTCOME_LABELS = {
    unsupported: 'Not supported',
    error: 'Error reported',
    not_applicable: 'N/A',
};
const REPORTED_OUTCOME_DESCRIPTIONS = {
    unsupported: 'reported as not supported by this device',
    error: 'a run was attempted and failed',
    not_applicable: 'reported as not applicable to this device',
};
function reportedOutcomeChipClass(outcome) {
    return outcome === 'error' ? 'component-status--error' : 'component-status--na';
}
// The stamped component carries only outcome, reason and timestamp; the
// verbatim error text stays on the raw record in benchmark.latest.json. Join
// back to it by benchmark group and timestamp (the same anchor
// withAdjustedMetriqScore uses for completed records).
function findReportedOutcomeRun(context, timestamp) {
    if (!context || !timestamp || !benchmarkRunsByGroup)
        return null;
    const entries = benchmarkRunsByGroup.get(getRunGroupKey(context.provider, context.device, context.group)) || [];
    const match = entries.find((e) => e.run?.outcome && String(e.run?.timestamp || '') === timestamp);
    return match ? match.run : null;
}
function truncateText(value, max = 240) {
    return value.length > max ? `${value.slice(0, max - 1).trimEnd()}…` : value;
}
function reportedOutcomeTooltip(availability, context) {
    const outcome = availability.reportedOutcome;
    if (!outcome)
        return '';
    const date = availability.reportedOutcomeTimestamp ? formatDateOnly(availability.reportedOutcomeTimestamp) : 'an unknown date';
    const lines = [`As of ${date}: ${REPORTED_OUTCOME_DESCRIPTIONS[outcome]}.`];
    if (availability.reportedOutcomeReason)
        lines.push(`Reason: ${availability.reportedOutcomeReason}`);
    const run = findReportedOutcomeRun(context, availability.reportedOutcomeTimestamp);
    const errorMessage = run?.outcomeDetail?.errorMessage;
    if (errorMessage)
        lines.push(`Error: ${truncateText(String(errorMessage))}`);
    lines.push('A later successful run supersedes this outcome.');
    return lines.join('\n');
}
function renderPlatformComponentStatusHtml(availability, deviceNumQubits, context = null, options = {}) {
    if (availability.status === 'submitted') {
        return '<span class="component-status component-status--ok">Submitted</span>';
    }
    const outcome = availability.reportedOutcome;
    if (outcome) {
        const chip = `<span class="component-status ${reportedOutcomeChipClass(outcome)}" title="${escapeAttr(reportedOutcomeTooltip(availability, context))}">${escapeHtml(REPORTED_OUTCOME_LABELS[outcome])}</span>`;
        // Outcomes are point-in-time claims, so say when the claim was made where
        // no Date column does it already.
        const asOf = options.inlineDate && availability.reportedOutcomeTimestamp
            ? `<span class="component-status-asof">as of ${escapeHtml(formatDateOnly(availability.reportedOutcomeTimestamp))}</span>`
            : '';
        return asOf ? `<span class="component-status-group">${chip}${asOf}</span>` : chip;
    }
    if (availability.status === 'unsupported') {
        const required = availability.requiredNumQubits;
        const detail = required !== null && deviceNumQubits !== null
            ? ` title="${escapeAttr(`Requires ${required} qubits; this device has ${deviceNumQubits}`)}"`
            : '';
        return `<span class="component-status component-status--na"${detail}>Not supported</span>`;
    }
    return '<span class="component-status component-status--missing">No submission</span>';
}
function renderCompareOverlapScoreLabelHtml() {
    return `<span class="compare-score-help" tabindex="0" data-tip="compare-overlap-score">Overlap Score</span>`;
}
function renderCompareDeviceTitleHtml(provider, device, source) {
    return `<h4>${renderDeviceLabelHtml(provider, device, source)}</h4>`;
}
function renderCompareDeviceHeaderLink(provider, device) {
    const label = `View ${device} device details`;
    return `<a class="compare-table__device-link" href="${escapeAttr(buildPlatformDetailHash(provider, device))}" title="${escapeAttr(label)}" aria-label="${escapeAttr(label)}">${escapeHtml(device)}</a>`;
}
function renderCompareThreeColumnColgroup() {
    return '<colgroup><col style="width:34%" /><col style="width:33%" /><col style="width:33%" /></colgroup>';
}
function renderCompareComponentColgroup() {
    return '<colgroup><col style="width:32%" /><col style="width:8%" /><col style="width:23%" /><col style="width:14%" /><col style="width:23%" /></colgroup>';
}
function renderCompareComponentWeights(name, leftComponents, rightComponents) {
    const weights = [leftComponents[name]?.weight, rightComponents[name]?.weight].map((value) => value !== null && value !== undefined && Number.isFinite(Number(value)) ? Number(value) : null);
    const format = (value) => value === null ? '–' : value.toFixed(4);
    if (weights[0] === weights[1])
        return format(weights[0]);
    return 'A: ' + format(weights[0]) + '<br>B: ' + format(weights[1]);
}
function renderCompareComponentValueCellHtml(valueHtml, resultsHref) {
    const classes = `compare-component-value-cell${resultsHref ? ' compare-component-result-cell' : ''}`;
    const attrs = resultsHref
        ? ` class="${classes}" data-results-href="${escapeAttr(resultsHref)}" tabindex="0" role="link" title="Open matching results"`
        : ` class="${classes}"`;
    return `<td${attrs}>${valueHtml}</td>`;
}
function renderCompareComponentRow(label, weightHtml, aHtml, bHtml, differenceHtml, aHref = '', bHref = '') {
    return renderCompareComponentRowHtml(escapeHtml(label), weightHtml, aHtml, bHtml, differenceHtml, aHref, bHref);
}
function renderCompareComponentRowHtml(labelHtml, weightHtml, aHtml, bHtml, differenceHtml, aHref = '', bHref = '', rowClass = '') {
    const classAttr = rowClass ? ` class="${escapeAttr(rowClass)}"` : '';
    return `<tr${classAttr}><th scope="row">${labelHtml}</th><td class="num">${weightHtml}</td>${renderCompareComponentValueCellHtml(aHtml, aHref)}<td class="compare-component-difference">${differenceHtml}</td>${renderCompareComponentValueCellHtml(bHtml, bHref)}</tr>`;
}
function renderCompareComponentDifferenceHtml(leftValue, rightValue) {
    const comparison = comparePlatformScoreValues(leftValue, rightValue);
    if (!comparison)
        return '–';
    if (comparison.changePercent === null) {
        return '<span class="compare-change--equal" title="Percentage comparison is unavailable when the right device’s score is zero.">N/A</span>';
    }
    const roundedChange = Number(comparison.changePercent.toFixed(1));
    const sign = roundedChange > 0 ? '+' : roundedChange < 0 ? '−' : '';
    const label = `${sign}${Math.abs(roundedChange).toFixed(1)}%`;
    const tone = roundedChange === 0 ? 'equal' : comparison.tone;
    const description = `Left device's normalized score relative to the right device: ${label}`;
    return `<span class="compare-change--${tone}" title="${escapeAttr(description)}" aria-label="${escapeAttr(description)}">${escapeHtml(label)}</span>`;
}
function getCompareComponentRawNumber(component) {
    if (component?.raw === null || component?.raw === undefined || component?.raw === '')
        return null;
    const raw = Number(component.raw);
    return Number.isFinite(raw) ? raw : null;
}
function isLowerRawBetterCompareComponent(name) {
    return new Set(['EPLG-10', 'EPLG-20', 'EPLG-50', 'EPLG-100']).has(String(name || '').trim().toUpperCase());
}
function buildCompareComponentResultsHash(provider, device, componentName, component) {
    const benchmark = typeof component?.group === 'string' && component.group.trim()
        ? String(component.group).trim()
        : String(componentName || '').trim();
    if (!provider || !device || !benchmark)
        return '';
    return buildResultsHash(provider, device, benchmark, String(component?.timestamp || ''), 'table');
}
function renderCompareComponentValueHtml(value, component, isBetter, rawIsBetter = false) {
    const hasValue = value !== null && Number.isFinite(value);
    const valueHtml = hasValue ? escapeHtml(value.toFixed(3)) : '–';
    const emphasizedValueHtml = isBetter ? `<strong class="compare-better-value">${valueHtml}</strong>` : valueHtml;
    const rawValueHtml = component?.raw !== undefined && component?.raw !== null
        ? escapeHtml(formatPlatformComponentRawValue(component.raw))
        : '';
    const emphasizedRawValueHtml = rawIsBetter ? `<strong class="compare-better-value">${rawValueHtml}</strong>` : rawValueHtml;
    const rawHtml = rawValueHtml ? `<div class="compare-subvalue">raw ${emphasizedRawValueHtml}</div>` : '';
    return `${emphasizedValueHtml}${rawHtml}`;
}
function renderCompareComponentDeviceHtml(valueHtml, availability, deviceNumQubits, hasNumericValue, context = null) {
    return hasNumericValue
        ? valueHtml
        : renderPlatformComponentStatusHtml(availability, deviceNumQubits, context, { inlineDate: true });
}
// Reported-outcome cells open the raw record the way scored cells open their run.
function buildCompareComponentOutcomeHash(provider, device, componentName, component, availability) {
    if (!availability.reportedOutcome)
        return '';
    return buildCompareComponentResultsHash(provider, device, componentName, {
        group: component?.group,
        timestamp: availability.reportedOutcomeTimestamp,
    });
}
async function showPlatformComparePage(providerA, deviceA, providerB, deviceB) {
    const container = document.getElementById('platforms-container');
    if (!container)
        return;
    const suiteDefinitionPromise = loadMetriqGymSuiteDefinition();
    container.innerHTML = '<div class="meta">Loading comparison…</div>';
    try {
        const data = await loadPlatformsIndex();
        const platforms = Array.isArray(data.platforms) ? data.platforms : [];
        setPlatformsIndexCache(platforms);
        try {
            await loadPlatformScores();
        }
        catch { }
        try {
            await loadBenchmarks();
        }
        catch { }
        const defaults = findDefaultComparePair(platforms, providerA);
        const left = normalizeCompareSelection(providerA, deviceA, defaults[0]);
        if (!left) {
            container.innerHTML = '<div class="meta">At least two platforms are needed for comparison.</div>';
            return;
        }
        const leftProvider = String(left.provider || '');
        const leftDevice = String(left.device || '');
        const requestedRight = normalizeCompareSelection(providerB, deviceB, defaults[1]);
        const right = requestedRight && (String(requestedRight.provider || '') !== leftProvider || String(requestedRight.device || '') !== leftDevice)
            ? requestedRight
            : findDefaultComparePeer(leftProvider, leftDevice);
        if (!right) {
            container.innerHTML = '<div class="meta">At least two platforms are needed for comparison.</div>';
            return;
        }
        const rightProvider = String(right.provider || '');
        const rightDevice = String(right.device || '');
        const [leftDetail, rightDetail] = await Promise.all([
            loadPlatformDetail(leftProvider, leftDevice).catch((err) => ({ provider: leftProvider, device: leftDevice, error: String(err) })),
            loadPlatformDetail(rightProvider, rightDevice).catch((err) => ({ provider: rightProvider, device: rightDevice, error: String(err) })),
        ]);
        renderPlatformComparePage(withAdjustedMetriqScore(leftDetail), withAdjustedMetriqScore(rightDetail));
        if (!metriqGymSuiteMetadata) {
            void suiteDefinitionPromise.then((definition) => {
                const route = parseHash();
                const sameComparison = route.compare_provider_a === providerA
                    && route.compare_device_a === deviceA
                    && route.compare_provider_b === providerB
                    && route.compare_device_b === deviceB;
                if (definition && sameComparison) {
                    renderPlatformComparePage(withAdjustedMetriqScore(leftDetail), withAdjustedMetriqScore(rightDetail));
                }
            });
        }
    }
    catch (err) {
        console.error('[platforms] compare load failed:', err);
        container.innerHTML = '<div style="padding:12px;color:#f88">Failed to load comparison.</div>';
    }
}
function renderComparePickerHtml(leftProvider, leftDevice, rightProvider, rightDevice) {
    const platforms = (platformsIndexCache || []).slice().sort((a, b) => renderPlatformOptionLabel(a).localeCompare(renderPlatformOptionLabel(b)));
    const optionHtml = (options, selectedProvider, selectedDevice) => options.map((p) => {
        const provider = String(p.provider || '');
        const device = String(p.device || '');
        const selected = provider === selectedProvider && device === selectedDevice ? ' selected' : '';
        const theme = getProviderCompareTheme(provider);
        const style = getProviderCompareOptionStyle(provider);
        return `<option class="compare-picker__option compare-picker__option--${theme}" style="${escapeAttr(style)}" value="${escapeAttr(`${provider}||${device}`)}"${selected}>${escapeHtml(renderPlatformOptionLabel(p))}</option>`;
    }).join('');
    const comparisonPeers = platforms.filter((platform) => (String(platform.provider || '') !== leftProvider || String(platform.device || '') !== leftDevice));
    return `
    <form class="compare-picker" id="compare-picker">
      <label><span>Device A</span><select id="compare-a" class="compare-picker__select">${optionHtml(platforms, leftProvider, leftDevice)}</select></label>
      <label><span>Compare with</span><select id="compare-b" class="compare-picker__select">${optionHtml(comparisonPeers, rightProvider, rightDevice)}</select></label>
    </form>
  `.trim();
}
function bindComparePicker() {
    const form = document.getElementById('compare-picker');
    const a = document.getElementById('compare-a');
    const b = document.getElementById('compare-b');
    if (!form || !a || !b)
        return;
    const navigate = () => {
        const [pa, da] = String(a.value || '').split('||');
        let [pb, db] = String(b.value || '').split('||');
        if (!pa || !da)
            return;
        if (!pb || !db || (pb === pa && db === da)) {
            const peer = findDefaultComparePeer(pa, da);
            if (!peer)
                return;
            pb = String(peer.provider || '');
            db = String(peer.device || '');
        }
        const hash = buildCompareHash(pa, da, pb, db);
        if (location.hash !== hash)
            location.hash = hash;
        else
            applyHashRouting();
    };
    a.addEventListener('change', navigate);
    b.addEventListener('change', navigate);
    form.addEventListener('submit', (ev) => { ev.preventDefault(); });
}
function bindCompareComponentResultCells(root) {
    root.querySelectorAll('.compare-component-result-cell[data-results-href]').forEach((cell) => {
        const href = cell.getAttribute('data-results-href') || '';
        if (!href)
            return;
        const open = () => {
            const componentSection = cell.closest('#compare-benchmark-components');
            componentSection?.scrollIntoView({ block: 'start', behavior: 'auto' });
            const current = parseHash();
            if (current.view === 'platforms' && current.compare_provider_a && current.compare_device_a && current.compare_provider_b && current.compare_device_b) {
                current.compare_anchor = 'components';
                history.replaceState(null, '', '#' + new URLSearchParams(current).toString());
            }
            if (location.hash !== href)
                location.hash = href;
            else
                applyHashRouting();
        };
        cell.addEventListener('click', open);
        cell.addEventListener('keydown', (event) => {
            if (event.key !== 'Enter' && event.key !== ' ')
                return;
            event.preventDefault();
            open();
        });
    });
}
function bindCompareHelpTooltips(root) {
    const tipHtmlFor = (which) => {
        if (which === 'compare-overlap-score') {
            return `Uses the Metriq Score calculation and original weights. Measurements without overlap are treated as missing for both devices, with the usual coverage penalty. <a href="${escapeAttr(buildOverlapScoreHelpHashFromRoute(parseHash()))}">Learn more</a>`;
        }
        return '';
    };
    root.querySelectorAll('.compare-help[data-tip], .compare-score-help[data-tip]').forEach((el) => {
        if (el.dataset.tipBound === '1')
            return;
        const html = tipHtmlFor(el.getAttribute('data-tip') || '');
        if (!html)
            return;
        const show = () => showGlobalTooltip(el, html);
        const hide = () => hideGlobalTooltipSoon();
        el.addEventListener('mouseenter', show);
        el.addEventListener('mouseleave', hide);
        el.addEventListener('mousemove', cancelHideGlobalTooltip);
        el.addEventListener('focus', show);
        el.addEventListener('blur', hide);
        el.dataset.tipBound = '1';
    });
}
function renderPlatformComparePage(left, right) {
    const container = document.getElementById('platforms-container');
    if (!container)
        return;
    const leftProvider = String(left?.provider || 'Unknown');
    const leftDevice = String(left?.device || 'Unknown');
    const rightProvider = String(right?.provider || 'Unknown');
    const rightDevice = String(right?.device || 'Unknown');
    const leftScoreRaw = left?.metriq_score?.value;
    const rightScoreRaw = right?.metriq_score?.value;
    const leftScore = leftScoreRaw === null || leftScoreRaw === undefined ? null : Number(leftScoreRaw);
    const rightScore = rightScoreRaw === null || rightScoreRaw === undefined ? null : Number(rightScoreRaw);
    const leftCoverage = extractPlatformCoverage(left);
    const rightCoverage = extractPlatformCoverage(right);
    const leftComponents = left?.metriq_score?.components && typeof left?.metriq_score?.components === 'object' ? left.metriq_score.components : {};
    const rightComponents = right?.metriq_score?.components && typeof right?.metriq_score?.components === 'object' ? right.metriq_score.components : {};
    const componentNames = mergePlatformScoreComponents([leftComponents, rightComponents]).map(([name]) => name);
    const leftDeviceQubits = deviceMetadataNumQubits(left);
    const rightDeviceQubits = deviceMetadataNumQubits(right);
    const overlap = calculateOverlapScores(leftComponents, rightComponents);
    const overlapComponentNames = overlap.sharedNames;
    const leftOverlapScore = overlap.left;
    const rightOverlapScore = overlap.right;
    const metadataRows = extractDeviceMetadataRows([left, right]);
    const leftHeaderHtml = renderCompareDeviceHeaderLink(leftProvider, leftDevice);
    const rightHeaderHtml = renderCompareDeviceHeaderLink(rightProvider, rightDevice);
    const summaryRows = [
        renderCompareMetricRow('Metriq Score', leftScore !== null && Number.isFinite(leftScore) ? leftScore.toFixed(2) : '–', rightScore !== null && Number.isFinite(rightScore) ? rightScore.toFixed(2) : '–'),
    ].join('');
    const dataRows = [
        renderCompareMetricRow('Benchmark coverage', formatCompareCoverage(leftCoverage), formatCompareCoverage(rightCoverage)),
        renderCompareMetricRow('Runs in suite data', escapeHtml(String(left?.runs ?? '–')), escapeHtml(String(right?.runs ?? '–'))),
        renderCompareMetricRow('First seen in data', left?.first_seen ? escapeHtml(formatDateOnly(left.first_seen)) : '–', right?.first_seen ? escapeHtml(formatDateOnly(right.first_seen)) : '–'),
        renderCompareMetricRow('Last seen in data', left?.last_seen ? escapeHtml(formatDateOnly(left.last_seen)) : '–', right?.last_seen ? escapeHtml(formatDateOnly(right.last_seen)) : '–'),
    ].join('');
    const metadataHtml = metadataRows.length ? metadataRows.map((row) => renderCompareMetricRow(row.label, escapeHtml(row.values[0]), escapeHtml(row.values[1]))).join('') : renderCompareMetricRow('Metadata', '–', '–');
    const componentRows = componentNames.length ? componentNames.map((name) => {
        const lc = leftComponents[name] || {};
        const rc = rightComponents[name] || {};
        const ln = lc?.normalized === null || lc?.normalized === undefined ? null : Number(lc.normalized);
        const rn = rc?.normalized === null || rc?.normalized === undefined ? null : Number(rc.normalized);
        const weightCell = renderCompareComponentWeights(name, leftComponents, rightComponents);
        const leftHasNumericValue = ln !== null && Number.isFinite(ln);
        const rightHasNumericValue = rn !== null && Number.isFinite(rn);
        const leftRaw = getCompareComponentRawNumber(lc);
        const rightRaw = getCompareComponentRawNumber(rc);
        const hasComparableRawValues = leftHasNumericValue && rightHasNumericValue && leftRaw !== null && rightRaw !== null && leftRaw !== rightRaw;
        const lowerRawIsBetter = isLowerRawBetterCompareComponent(name);
        const leftRawIsBetter = hasComparableRawValues && (lowerRawIsBetter ? leftRaw < rightRaw : leftRaw > rightRaw);
        const rightRawIsBetter = hasComparableRawValues && (lowerRawIsBetter ? rightRaw < leftRaw : rightRaw > leftRaw);
        const leftResultsHref = buildCompareComponentResultsHash(leftProvider, leftDevice, name, lc);
        const rightResultsHref = buildCompareComponentResultsHash(rightProvider, rightDevice, name, rc);
        const leftAvailability = classifyPlatformScoreComponent(lc, leftDeviceQubits);
        const rightAvailability = classifyPlatformScoreComponent(rc, rightDeviceQubits);
        const leftValue = renderCompareComponentValueHtml(ln, lc, leftHasNumericValue && rightHasNumericValue && ln > rn, leftRawIsBetter);
        const rightValue = renderCompareComponentValueHtml(rn, rc, leftHasNumericValue && rightHasNumericValue && rn > ln, rightRawIsBetter);
        const leftContext = { provider: leftProvider, device: leftDevice, group: typeof lc?.group === 'string' && lc.group.trim() ? lc.group.trim() : name };
        const rightContext = { provider: rightProvider, device: rightDevice, group: typeof rc?.group === 'string' && rc.group.trim() ? rc.group.trim() : name };
        const leftCell = renderCompareComponentDeviceHtml(leftValue, leftAvailability, leftDeviceQubits, leftHasNumericValue || leftRaw !== null, leftContext);
        const rightCell = renderCompareComponentDeviceHtml(rightValue, rightAvailability, rightDeviceQubits, rightHasNumericValue || rightRaw !== null, rightContext);
        return renderCompareComponentRow(name, weightCell, leftCell, rightCell, renderCompareComponentDifferenceHtml(ln, rn), leftHasNumericValue || leftRaw !== null ? leftResultsHref : buildCompareComponentOutcomeHash(leftProvider, leftDevice, name, lc, leftAvailability), rightHasNumericValue || rightRaw !== null ? rightResultsHref : buildCompareComponentOutcomeHash(rightProvider, rightDevice, name, rc, rightAvailability));
    }).join('') : renderCompareComponentRow('Components', '–', '–', '–', '–');
    const overlapCountLabel = leftOverlapScore === null || rightOverlapScore === null
        ? 'Overlap score unavailable for this data version'
        : overlapComponentNames.length
            ? `${overlapComponentNames.length} shared component${overlapComponentNames.length === 1 ? '' : 's'}`
            : 'No shared components';
    const overlapRow = renderCompareComponentRowHtml(`${renderCompareOverlapScoreLabelHtml()}<div class="compare-subvalue">${escapeHtml(overlapCountLabel)}</div>`, '–', renderCompareMaybeBetterNumber(leftOverlapScore, rightOverlapScore, 2), renderCompareMaybeBetterNumber(rightOverlapScore, leftOverlapScore, 2), renderCompareComponentDifferenceHtml(leftOverlapScore, rightOverlapScore), '', '', 'compare-component-row--overlap');
    container.innerHTML = `
    <div class="compare-view">
      <div class="meta"><a id="compare-back" href="${escapeAttr(buildPlatformsListHash())}">← Back to Platforms</a></div>
      <div class="compare-head">
        <div>
          <h3>Compare devices</h3>
          <p class="meta">Explore side-by-side differences in metadata and available suite results without ranking devices.</p>
        </div>
      </div>
      ${renderSuiteVersionControlHtml()}
      ${renderComparePickerHtml(leftProvider, leftDevice, rightProvider, rightDevice)}
      <div class="compare-cards" aria-label="Selected devices">
        <article class="compare-card">
          <div class="compare-card__top">
            <div class="compare-card__eyebrow">Device A</div>
          </div>
          ${renderCompareDeviceTitleHtml(leftProvider, leftDevice, left)}
          <p>${escapeHtml(leftProvider)}</p>
        </article>
        <article class="compare-card compare-card--accent">
          <div class="compare-card__top">
            <div class="compare-card__eyebrow">Device B</div>
          </div>
          ${renderCompareDeviceTitleHtml(rightProvider, rightDevice, right)}
          <p>${escapeHtml(rightProvider)}</p>
        </article>
      </div>
      <section class="compare-section">
        <h4>Data availability</h4>
        <p class="meta">Coverage, run counts, and dates describe the available Metriq dataset for each device, not intrinsic device capabilities.</p>
        <div class="compare-table-wrap"><table class="compare-table">${renderCompareThreeColumnColgroup()}<thead><tr><th>Dataset field</th><th>${leftHeaderHtml}</th><th>${rightHeaderHtml}</th></tr></thead><tbody>${dataRows}</tbody></table></div>
      </section>
      <section class="compare-section">
        <h4>At a glance</h4>
        <p class="meta">Score values summarize the available benchmark results. A device's score series is separate from the current benchmark suite version shown above.</p>
        <div class="compare-table-wrap"><table class="compare-table">${renderCompareThreeColumnColgroup()}<thead><tr><th>Metric</th><th>${leftHeaderHtml}</th><th>${rightHeaderHtml}</th></tr></thead><tbody>${summaryRows}</tbody></table></div>
      </section>
      <section class="compare-section">
        <h4>Device details</h4>
        <div class="compare-table-wrap"><table class="compare-table">${renderCompareThreeColumnColgroup()}<thead><tr><th>Spec</th><th>${leftHeaderHtml}</th><th>${rightHeaderHtml}</th></tr></thead><tbody>${metadataHtml}</tbody></table></div>
      </section>
      <section class="compare-section" id="compare-benchmark-components">
        <h4>Benchmark components</h4>
        <p class="meta">Measurements without overlap contribute nothing to either Overlap Score; their suite weights are retained. Normalized scores are shown above raw values. Percentages compare the left device against the right: positive means the left scores higher; negative means it scores lower. Score cells open their matching Results run.</p>
        <div class="compare-table-wrap"><table class="compare-table compare-component-table">${renderCompareComponentColgroup()}<thead><tr><th>Component</th><th>Weight</th><th>${leftHeaderHtml}</th><th class="compare-component-difference" title="Percentage difference in normalized score, using the right device as the baseline: 100 × (left − right) / right">vs →</th><th>${rightHeaderHtml}</th></tr></thead><tbody>${overlapRow}${componentRows}</tbody></table></div>
      </section>
    </div>
  `;
    bindCompareHelpTooltips(container);
    bindCompareComponentResultCells(container);
    const compareAnchor = parseHash().compare_anchor;
    if (compareAnchor === 'components' || compareAnchor === 'graph') {
        requestAnimationFrame(() => {
            const target = document.getElementById('compare-benchmark-components');
            target?.scrollIntoView({ block: 'start', behavior: 'auto' });
        });
    }
    const back = document.getElementById('compare-back');
    back?.addEventListener('click', (ev) => {
        ev.preventDefault();
        location.hash = buildPlatformsListHash();
        applyHashRouting();
    });
    bindComparePicker();
}
async function showPlatformDetailPage(provider, device) {
    const container = document.getElementById('platforms-container');
    if (!container)
        return;
    const config = await loadAppConfig();
    if (isProviderHidden(provider, config)) {
        history.replaceState(null, '', buildPlatformsListHash());
        await initPlatformsView(true);
        return;
    }
    const suiteDefinitionPromise = loadMetriqGymSuiteDefinition();
    container.innerHTML = '<div class="meta">Loading platform…</div>';
    try {
        if (!Array.isArray(platformsIndexCache) || platformsIndexCache.length === 0) {
            const data = await loadPlatformsIndex();
            const platforms = Array.isArray(data.platforms) ? data.platforms : [];
            setPlatformsIndexCache(platforms);
        }
        try {
            await loadPlatformScores();
        }
        catch { }
        try {
            await loadBenchmarks();
        }
        catch { }
        const [json, suiteDefinition] = await Promise.all([
            loadPlatformDetail(provider, device),
            suiteDefinitionPromise,
        ]);
        renderPlatformDetailPage(json, suiteDefinition);
        scrollToPlatformsLead();
    }
    catch (err) {
        console.error('[platforms] detail load failed:', err);
        renderPlatformDetailPage({ provider, device, error: String(err) }, null);
        scrollToPlatformsLead();
    }
}
function renderPlatformComponentNotesHtml(derivedUnsupportedCount, reportedOutcomeCount) {
    const notes = [];
    if (derivedUnsupportedCount > 0) {
        const one = derivedUnsupportedCount === 1;
        notes.push(`${derivedUnsupportedCount} component${one ? '' : 's'} require${one ? 's' : ''} more qubits than this device has and cannot be run.`);
    }
    if (reportedOutcomeCount > 0) {
        const one = reportedOutcomeCount === 1;
        notes.push(`${reportedOutcomeCount} component${one ? '' : 's'} ${one ? 'carries' : 'carry'} a reported outcome (not supported, error, or N/A) from an attempted run, dated in the Date column. Hover the status for the reason, or open the row for the full record; a later successful submission supersedes it.`);
    }
    if (!notes.length)
        return '';
    notes.push('Their weight still counts in the Metriq Score denominator, so the score reflects the full benchmark suite rather than only what this device supports.');
    return `<div class="meta" style="margin-top:8px;">${escapeHtml(notes.join(' '))}</div>`;
}
function renderPlatformDetailPage(detail, suiteDefinition = null) {
    const container = document.getElementById('platforms-container');
    if (!container)
        return;
    detail = withAdjustedMetriqScore(detail);
    const provider = detail?.provider || 'Unknown';
    const device = detail?.device || 'Unknown';
    const runs = detail?.runs ?? 0;
    const lastSeen = detail?.last_seen || '';
    const firstSeen = detail?.first_seen || '';
    const currentMeta = detail?.current?.device_metadata || null;
    const history = Array.isArray(detail?.history) ? detail.history : [];
    const metriqScore = detail?.metriq_score || null;
    const lifecycleNote = renderLifecycleNoteHtml(String(provider), String(device), detail);
    const isRetiredPlatform = getPlatformLifecycle(String(provider), String(device), detail)?.status === 'retired';
    const comparePeer = findDefaultComparePeer(String(provider), String(device));
    const compareActionHtml = comparePeer
        ? `<a class="compare-with-link" href="${buildCompareHash(String(provider), String(device), String(comparePeer.provider || ''), String(comparePeer.device || ''))}"><i class="fa-solid fa-code-compare" aria-hidden="true"></i> Compare with another device</a>`
        : '<span class="compare-with-link compare-with-link--disabled">No comparison device available</span>';
    const error = detail?.error ? `<div class="meta" style="color:#f43f5e;">${escapeHtml(String(detail.error))}</div>` : '';
    const metaHtml = currentMeta ? `<pre style="white-space:pre-wrap;word-break:break-word;background:#f8fafc;border:1px solid rgba(0,0,0,.08);padding:10px;border-radius:8px">${escapeHtml(JSON.stringify(currentMeta, null, 2))}</pre>` : '<div class="meta">No current device metadata.</div>';
    const historyHtml = history.length ? history.map((h) => {
        const f = h?.first_seen || '';
        const l = h?.last_seen || '';
        const r = h?.runs ?? 0;
        return `<li>${escapeHtml(f)} → ${escapeHtml(l)} · <strong>${r}</strong> run${r === 1 ? '' : 's'}</li>`;
    }).join('') : '<li>No metadata history</li>';
    const submissionActions = [];
    let scoreHtml = '<div class="meta">No Metriq Score available.</div>';
    if (metriqScore && typeof metriqScore === 'object') {
        const valRaw = metriqScore.value;
        const val = (valRaw === null || valRaw === undefined) ? null : Number(valRaw);
        const series = metriqScore.series || '';
        const components = sortPlatformScoreComponents(metriqScore.components && typeof metriqScore.components === 'object'
            ? Object.entries(metriqScore.components)
            : []);
        const runtimeDeviceId = detail?.runtime_device_id
            ?? detail?.current?.runtime_device_id
            ?? detail?.current?.device_metadata?.runtime_device_id;
        const detailDeviceQubits = deviceMetadataNumQubits(detail);
        let derivedUnsupportedCount = 0;
        let reportedOutcomeCount = 0;
        let dispatchUnavailableCount = 0;
        const rows = components.map(([name, c]) => {
            const benchmark = typeof c?.group === 'string' ? String(c.group).trim() : '';
            const wRaw = c?.weight;
            const rawRaw = c?.raw;
            const nRaw = c?.normalized;
            const w = (wRaw === null || wRaw === undefined) ? null : Number(wRaw);
            const raw = rawRaw === null || rawRaw === undefined ? null : formatPlatformComponentRawValue(rawRaw);
            const n = (nRaw === null || nRaw === undefined) ? null : Number(nRaw);
            const availability = classifyPlatformScoreComponent(c, detailDeviceQubits);
            const hasResult = availability.hasResult;
            const reportedOutcome = availability.reportedOutcome;
            const isUnsupported = availability.status === 'unsupported';
            const isMissing = availability.status === 'missing';
            if (isUnsupported && !reportedOutcome)
                derivedUnsupportedCount += 1;
            if (reportedOutcome)
                reportedOutcomeCount += 1;
            // Date column: the result date for submitted rows, the claim date for a
            // reported outcome (outcomes are point-in-time claims).
            const rowTimestamp = hasResult ? c?.timestamp : availability.reportedOutcomeTimestamp;
            const ts = rowTimestamp ? formatDateOnly(rowTimestamp) : '';
            const href = (hasResult || reportedOutcome) && benchmark
                ? buildResultsHash(String(provider), String(device), benchmark, String(rowTimestamp || ''), 'table')
                : '';
            const dispatch = isMissing && !isRetiredPlatform
                ? resolveMetriqGymSuiteDispatch(suiteDefinition, benchmark)
                : null;
            const instructions = dispatch
                ? buildMetriqGymDispatchInstructions({
                    provider: String(provider),
                    device: String(device),
                    suite: dispatch.suite,
                    component: dispatch.component,
                    runtimeDeviceId,
                })
                : null;
            if (isMissing && !isRetiredPlatform && !instructions) {
                dispatchUnavailableCount += 1;
            }
            let statusHtml = renderPlatformComponentStatusHtml(availability, detailDeviceQubits, { provider: String(provider), device: String(device), group: benchmark });
            const rowClasses = ['platform-component-row'];
            if (isUnsupported || availability.status === 'not_applicable')
                rowClasses.push('platform-component-row--unsupported');
            let rowAttrs = ` class="${rowClasses.join(' ')}"`;
            if (href) {
                rowAttrs += ` data-results-href="${escapeAttr(href)}" tabindex="0" title="${hasResult ? 'Open matching results' : 'Open the reported record'}"`;
            }
            else if (instructions) {
                const actionIndex = submissionActions.push({
                    componentName: name,
                    group: benchmark,
                    provider: String(provider),
                    device: String(device),
                    instructions,
                }) - 1;
                statusHtml = `<button class="component-status component-status--missing component-status-button" type="button" data-submission-action="${actionIndex}" aria-label="${escapeHtml(`Show how to submit ${name} with Metriq-Gym`)}" title="Show how to submit with Metriq-Gym">No submission</button>`;
            }
            return `<tr${rowAttrs}>
        <td>${escapeHtml(name)}</td>
        <td>${statusHtml}</td>
        <td class="num">${w !== null && Number.isFinite(w) ? w.toFixed(2) : '–'}</td>
        <td class="num">${raw !== null ? escapeHtml(raw) : '–'}</td>
        <td class="num">${n !== null && Number.isFinite(n) ? n.toFixed(3) : '–'}</td>
        <td class="num">${escapeHtml(ts)}</td>
      </tr>`;
        }).join('');
        scoreHtml = `
      <div class="meta" style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
        ${metriqGymSuiteMetadata ? `<span data-suite-version-context style="display:inline-flex;align-items:center;gap:6px;background:#eef2ff;color:#312e81;padding:4px 10px;border-radius:999px;font-weight:600;" title="Current benchmark suite definition; distinct from the score data series">Current suite: ${escapeHtml(metriqGymSuiteMetadata.version)}</span>` : ''}
        <span style="display:inline-flex;align-items:center;gap:6px;background:#f8fafc;color:#334155;padding:4px 10px;border-radius:999px;font-weight:600;">Data series: ${escapeHtml(series || '')}</span>
        <span style="display:inline-flex;align-items:center;gap:6px;background:#ecfeff;color:#164e63;padding:4px 10px;border-radius:999px;font-weight:600;">Value: ${val !== null && Number.isFinite(val) ? val.toFixed(2) : '–'}</span>
        <span style="display:inline-flex;align-items:center;gap:6px;background:#f0fdf4;color:#166534;padding:4px 10px;border-radius:999px;font-weight:600;" title="Which record is used when a benchmark has multiple submissions">Records: ${recordAggMode === 'all-time' ? 'Best recorded' : 'Latest'}</span>
      </div>
      ${renderPlatformComponentNotesHtml(derivedUnsupportedCount, reportedOutcomeCount)}
      ${components.length ? `
        <div class="meta" style="margin-top:12px;">Submitted and reported-outcome rows open their matching Results record.${submissionActions.length > 0 ? ' Select an available “No submission” status for a Metriq-Gym dispatch command.' : ''}${dispatchUnavailableCount > 0 ? ` Dispatch instructions are unavailable for ${dispatchUnavailableCount} missing component${dispatchUnavailableCount === 1 ? '' : 's'}.` : ''}</div>
        <div id="platform-detail-table" style="overflow:auto; margin-top:12px;">
          <table class="smart-table" style="width:100%;min-width:720px;">
            <thead>
              <tr>
                <th>Component</th>
                <th>Status</th>
                <th class="num">Weight</th>
                <th class="num">Raw</th>
                <th class="num">Normalized</th>
                <th class="num">Timestamp</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      ` : '<div class="meta">No components</div>'}
    `.trim();
    }
    container.innerHTML = `
    <div class="detail-page" style="display:flex;flex-direction:column;gap:20px;padding-top:4px;">
      <div class="detail-header" style="display:flex;flex-direction:column;gap:6px;">
        <div class="meta"><a id="platform-back" href="${escapeAttr(buildPlatformsListHash())}" style="color:#2563eb;text-decoration:none;">← Back to Platforms</a></div>
        <h3 style="margin:0;">${escapeHtml(provider)} · ${renderDeviceLabelHtml(String(provider), String(device), detail)}</h3>
        <div class="meta" style="margin-top:2px;">${runs} runs · ${firstSeen || '–'} → ${lastSeen || '–'}</div>
        <div class="detail-actions">${compareActionHtml}</div>
      </div>
      ${lifecycleNote}
      ${error}
      <div class="detail-grid" style="display:flex;flex-direction:column;gap:24px;">
        <section class="detail-section" style="padding:8px 0;">
          <h5 style="margin:0 0 12px;">Metriq Score</h5>
          ${scoreHtml}
        </section>
        <section class="detail-section" style="padding:8px 0;">
          <h5 style="margin:0 0 12px;">Current device metadata</h5>
          ${metaHtml}
        </section>
        <section class="detail-section" style="padding:8px 0;">
          <h5 style="margin:0 0 12px;">Metadata history</h5>
          <ul style="margin-top:4px;">${historyHtml}</ul>
        </section>
      </div>
    </div>
  `;
    const backLink = document.getElementById('platform-back');
    if (backLink) {
        backLink.addEventListener('click', (ev) => {
            ev.preventDefault();
            location.hash = buildPlatformsListHash();
            // Route immediately so the list is shown even if hashchange is coalesced.
            applyHashRouting();
        });
    }
    container.querySelectorAll('#platform-detail-table tbody tr[data-results-href]').forEach((row) => {
        const href = row.getAttribute('data-results-href') || '';
        if (!href)
            return;
        const open = () => {
            if (location.hash !== href) {
                location.hash = href;
            }
            else {
                applyHashRouting();
            }
        };
        row.addEventListener('click', () => open());
        row.addEventListener('keydown', (event) => {
            if (event.key !== 'Enter' && event.key !== ' ')
                return;
            event.preventDefault();
            open();
        });
    });
    container.querySelectorAll('#platform-detail-table button[data-submission-action]').forEach((button) => {
        const actionIndex = Number(button.getAttribute('data-submission-action'));
        const action = Number.isInteger(actionIndex) ? submissionActions[actionIndex] : null;
        if (!action)
            return;
        button.addEventListener('click', () => openPlatformSubmissionInstructions(action, button));
    });
}
function escapeHtml(s) {
    return String(s).replace(/[&<>"]|'/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', '\'': '&#39;' }[c] || c));
}
async function initPlatformsView(forceRender = false) {
    if (platformsLoaded && !forceRender)
        return;
    const container = document.getElementById('platforms-container');
    if (!container)
        return;
    const suiteDefinitionPromise = loadMetriqGymSuiteDefinition();
    if (!platformsLoaded || !container.querySelector('#platforms-table-wrap')) {
        container.innerHTML = '<div class="meta">Loading platforms…</div>';
    }
    try {
        const data = await loadPlatformsIndex();
        const platforms = Array.isArray(data.platforms) ? data.platforms : [];
        setPlatformsIndexCache(platforms);
        try {
            await loadPlatformScores();
        }
        catch { }
        try {
            const runs = await loadBenchmarks();
            deviceSeriesCache = computeDeviceSeries(Array.isArray(runs) ? runs : []);
        }
        catch { }
        renderPlatformsTable();
        if (!metriqGymSuiteMetadata) {
            void suiteDefinitionPromise.then((definition) => {
                const route = parseHash();
                const isPlatformsList = String(route.view || 'platforms') === 'platforms'
                    && !route.help
                    && !route.provider
                    && !route.device
                    && !route.compare_provider_a
                    && !route.compare_device_a
                    && !route.compare_provider_b
                    && !route.compare_device_b;
                if (definition && isPlatformsList)
                    renderPlatformsTable();
            });
        }
    }
    catch (err) {
        console.error('[platforms] init failed:', err);
        container.innerHTML = '<div style="padding:12px;color:#f88">Failed to load platforms.</div>';
    }
    finally {
        platformsLoaded = true;
    }
}
function escapeAttr(s) {
    return String(s).replace(/\"/g, '&quot;');
}
function computeDeviceSeries(runs) {
    const weeks = 12;
    const now = Date.now();
    const weekMs = 7 * 24 * 3600 * 1000;
    const edges = Array.from({ length: weeks + 1 }, (_, i) => now - (weeks - i) * weekMs);
    const series = new Map();
    runs.forEach((r) => {
        const provider = String(r.provider || '');
        const device = String(r.device || '');
        const ts = Number(new Date(r.timestamp || 0));
        if (!Number.isFinite(ts))
            return;
        let idx = -1;
        for (let i = 0; i < weeks; i++) {
            if (ts >= edges[i] && ts < edges[i + 1]) {
                idx = i;
                break;
            }
        }
        if (idx === -1)
            return;
        const key = getDeviceKey(provider, device);
        let arr = series.get(key);
        if (!arr) {
            arr = Array.from({ length: weeks }, () => 0);
            series.set(key, arr);
        }
        arr[idx] += 1;
    });
    return series;
}
function renderActivityPreview(values = []) {
    if (!values.length)
        return 'No runs in the last 12 weeks.';
    const total = values.reduce((sum, count) => sum + count, 0);
    const width = 200;
    const height = 32;
    const max = Math.max(...values, 1);
    const step = width / (values.length - 1 || 1);
    const points = values.map((count, i) => {
        const x = i * step;
        const y = height * (1 - count / max);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    return `<strong>${total} ${total === 1 ? 'run' : 'runs'} in the last 12 weeks</strong>
    <svg class="activity-chart" viewBox="-1 -1 ${width + 2} ${height + 2}" width="${width}" height="${height}" aria-hidden="true">
      <polyline fill="none" stroke="currentColor" stroke-width="2" points="${points}"/>
    </svg>
    Runs per week, oldest to newest<span class="sr-only">, ${values.join(', ')}</span>.`;
}
const GLOBAL_TOOLTIP_ID = 'global-tooltip';
let globalTooltipHideTimer = null;
let globalTooltipAnchor = null;
function hideGlobalTooltip() {
    if (!globalTooltipAnchor)
        return;
    const tip = document.getElementById(GLOBAL_TOOLTIP_ID);
    if (tip)
        tip.hidden = true;
    globalTooltipAnchor.removeAttribute('aria-describedby');
    globalTooltipAnchor = null;
}
function hideGlobalTooltipSoon(ms = 180) {
    clearTimeout(globalTooltipHideTimer);
    globalTooltipHideTimer = setTimeout(hideGlobalTooltip, ms);
}
function cancelHideGlobalTooltip() {
    clearTimeout(globalTooltipHideTimer);
}
function ensureGlobalTooltip() {
    let tip = document.getElementById(GLOBAL_TOOLTIP_ID);
    if (tip)
        return tip;
    tip = document.createElement('div');
    tip.id = GLOBAL_TOOLTIP_ID;
    tip.className = 'global-tooltip';
    tip.hidden = true;
    tip.setAttribute('role', 'tooltip');
    tip.addEventListener('mouseenter', cancelHideGlobalTooltip);
    tip.addEventListener('mouseleave', () => hideGlobalTooltipSoon());
    tip.addEventListener('click', (ev) => {
        const target = ev.target;
        const link = target && target.closest ? target.closest('a') : null;
        if (link) {
            // Allow navigation, but hide tooltip immediately.
            hideGlobalTooltip();
        }
    });
    document.body.appendChild(tip);
    window.addEventListener('scroll', hideGlobalTooltip, { passive: true, capture: true });
    window.addEventListener('resize', hideGlobalTooltip);
    window.visualViewport?.addEventListener('scroll', hideGlobalTooltip);
    window.visualViewport?.addEventListener('resize', hideGlobalTooltip);
    window.addEventListener('hashchange', hideGlobalTooltip);
    document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape')
        hideGlobalTooltip(); });
    document.addEventListener('pointerdown', (ev) => {
        const target = ev.target;
        if (globalTooltipAnchor && !globalTooltipAnchor.contains(target) && !tip.contains(target))
            hideGlobalTooltip();
    });
    return tip;
}
function showGlobalTooltip(anchorEl, html) {
    const tip = ensureGlobalTooltip();
    cancelHideGlobalTooltip();
    globalTooltipAnchor?.removeAttribute('aria-describedby');
    globalTooltipAnchor = anchorEl;
    tip.innerHTML = html;
    tip.hidden = false;
    anchorEl.setAttribute('aria-describedby', GLOBAL_TOOLTIP_ID);
    positionTableOverlay(tip, anchorEl, 8);
}
function positionTableOverlay(overlay, anchorEl, pad) {
    // A pinch-zoomed viewport can show only part of the layout viewport.
    const viewport = window.visualViewport;
    const viewLeft = viewport?.offsetLeft ?? 0;
    const viewTop = viewport?.offsetTop ?? 0;
    const viewWidth = viewport?.width ?? window.innerWidth;
    const viewHeight = viewport?.height ?? window.innerHeight;
    const anchor = anchorEl.getBoundingClientRect();
    const spaceBelow = viewTop + viewHeight - anchor.bottom - 2 * pad;
    const spaceAbove = anchor.top - viewTop - 2 * pad;
    overlay.style.setProperty('--overlay-width', `${viewWidth - 2 * pad}px`);
    overlay.style.setProperty('--overlay-height', `${Math.floor(Math.max(0, spaceAbove, spaceBelow))}px`);
    const rect = overlay.getBoundingClientRect();
    const left = Math.max(viewLeft + pad, Math.min(anchor.left, viewLeft + viewWidth - rect.width - pad));
    let top = anchor.bottom + pad;
    if (rect.height > spaceBelow) {
        top = Math.max(viewTop + pad, anchor.top - rect.height - pad);
    }
    overlay.style.left = `${left}px`;
    overlay.style.top = `${top}px`;
}
let globalPopoverAnchor = null;
function ensureGlobalPopover() {
    let pop = document.getElementById('global-popover');
    if (pop)
        return pop;
    pop = document.createElement('div');
    pop.id = 'global-popover';
    pop.className = 'global-popover';
    pop.hidden = true;
    pop.addEventListener('click', (ev) => ev.stopPropagation());
    document.body.appendChild(pop);
    const closeIfOutside = (ev) => {
        const target = ev.target;
        if (globalPopoverAnchor && !globalPopoverAnchor.contains(target) && !pop.contains(target))
            closeGlobalPopover();
    };
    document.addEventListener('pointerdown', closeIfOutside);
    document.addEventListener('focusin', closeIfOutside);
    document.addEventListener('keydown', (ev) => {
        if (ev.key === 'Escape' && globalPopoverAnchor) {
            globalPopoverAnchor.focus({ preventScroll: true });
            closeGlobalPopover();
        }
    });
    window.addEventListener('hashchange', closeGlobalPopover);
    return pop;
}
function showGlobalPopover(anchorEl, html) {
    closeGlobalPopover();
    const pop = ensureGlobalPopover();
    globalPopoverAnchor = anchorEl;
    anchorEl.setAttribute('aria-controls', pop.id);
    anchorEl.setAttribute('aria-expanded', 'true');
    pop.innerHTML = html;
    pop.hidden = false;
    positionTableOverlay(pop, anchorEl, 10);
    return pop;
}
function closeGlobalPopover() {
    const pop = document.getElementById('global-popover');
    if (pop)
        pop.hidden = true;
    globalPopoverAnchor?.setAttribute('aria-expanded', 'false');
    globalPopoverAnchor = null;
}
function bindTableTooltips(table) {
    const tipHtmlFor = (el) => {
        const which = el.dataset.tip;
        if (which === 'platforms-activity') {
            return renderActivityPreview(deviceSeriesCache?.get(el.dataset.deviceKey));
        }
        if (which === 'platforms-coverage') {
            return `Share of the benchmarks this device can run that have a submitted result. Benchmarks the device cannot run are left out of the ratio: those reported as not supported or not applicable after an attempted run, and those requiring more qubits than the device has. Runs reported as errors still count as runnable. Hover a row for the underlying counts.`;
        }
        if (which === 'platforms-score') {
            return `Aggregate score for the device. Bar lengths are relative to the highest score across all platforms in the selected record mode. The current benchmark suite version is shown above the table. Each device detail identifies its data series. Click a score cell to see the breakdown. <a href="${escapeAttr(buildPlatformsHelpHash('metriq-score'))}">Learn more</a>`;
        }
        if (which === 'platforms-qubits') {
            return `Physical qubits available on this device, from its device metadata.`;
        }
        if (which === 'results-qubits') {
            return `Qubits used by the benchmark instance in this row, from its job parameters. A dash means the benchmark declares no circuit width.`;
        }
        return '';
    };
    table.querySelectorAll('[data-tip]').forEach(el => {
        if (el.dataset.tipBound === '1')
            return;
        const html = tipHtmlFor(el);
        if (!html)
            return;
        const show = () => showGlobalTooltip(el, html);
        const hide = () => hideGlobalTooltipSoon();
        el.addEventListener('mouseenter', show);
        el.addEventListener('mouseleave', hide);
        el.addEventListener('mousemove', cancelHideGlobalTooltip);
        el.addEventListener('focus', show);
        el.addEventListener('blur', hide);
        if (el.dataset.tip === 'platforms-activity')
            el.addEventListener('click', show);
        el.dataset.tipBound = '1';
    });
}
function removeLegacyCompareColumn(table) {
    let removed = false;
    while (true) {
        const headers = Array.from(table.querySelectorAll('thead th'));
        const compareIndex = headers.findIndex((th) => {
            const label = (th.getAttribute('data-label') || th.textContent || '').trim();
            return th.classList.contains('compare-col') || label === 'Compare';
        });
        if (compareIndex < 0)
            break;
        table.querySelector(`colgroup col:nth-child(${compareIndex + 1})`)?.remove();
        table.querySelectorAll('tr').forEach((row) => {
            row.children.item(compareIndex)?.remove();
        });
        removed = true;
    }
    return removed;
}
function platformFilterValue(platform, field) {
    return field === 'manufacturer' ? platform.manufacturer || 'Unknown' : String(platform.provider || '').trim();
}
function renderPlatformFilterHeader(th, field, platforms, sortIcon) {
    const label = th.dataset.label;
    const current = platformFilters[field];
    const id = `platform-${field}-filter-btn`;
    th.innerHTML = `<button type="button" id="${id}" class="th-filter-btn${current ? ' is-active' : ''}"
      aria-expanded="false" title="Filter by ${field}${current ? ` (${escapeHtml(current)})` : ''}">
      <span class="th-filter-btn__inner"><i class="fa-solid fa-filter" aria-hidden="true"></i>
        <span class="th-filter-label">${label}</span></span>
    </button>${sortIcon}`;
    const button = th.querySelector('button');
    button.addEventListener('click', (event) => {
        event.stopPropagation();
        if (globalPopoverAnchor === button) {
            closeGlobalPopover();
            return;
        }
        const values = Array.from(new Set(platforms.map(p => platformFilterValue(p, field)).filter(Boolean)))
            .sort((a, b) => a.localeCompare(b));
        const options = ['', ...values].map(value => {
            const selected = current.toLowerCase() === value.toLowerCase();
            return `<button type="button" class="popover-option${selected ? ' is-active' : ''}"
        aria-pressed="${selected}" data-${field}="${escapeHtml(value)}">${escapeHtml(value || `All ${field}s`)}</button>`;
        }).join('');
        const pop = showGlobalPopover(button, `
      <div class="popover-title">${label}</div>
      <div class="popover-options" role="group" aria-label="Filter by ${field}">${options}</div>`);
        pop.querySelectorAll('.popover-option').forEach(option => {
            option.addEventListener('click', () => {
                platformFilters[field] = option.dataset[field];
                closeGlobalPopover();
                updatePlatformsListHash();
                renderPlatformsTable();
                document.getElementById(id)?.focus({ preventScroll: true });
            });
        });
        (pop.querySelector('.is-active') || pop.querySelector('button'))?.focus();
    });
}
function renderPlatformsTable() {
    const container = document.getElementById('platforms-container');
    if (!container)
        return;
    // Legacy controls header (search/select) is no longer used.
    const legacyControls = document.getElementById('platform-controls');
    if (legacyControls)
        legacyControls.remove();
    const platforms = platformTableRows(platformsIndexCache ?? [], platformDetailsCache, recordAggMode === 'all-time' ? benchmarkRunsByGroup : null);
    const maxScore = platforms.reduce((max, row) => Math.max(max, row.score ?? 0), 0);
    let wrap = document.getElementById('platforms-table-wrap');
    if (wrap) {
        if (globalTooltipAnchor && wrap.contains(globalTooltipAnchor))
            hideGlobalTooltip();
        if (globalPopoverAnchor && wrap.contains(globalPopoverAnchor))
            closeGlobalPopover();
        wrap.remove();
        wrap = null;
    }
    let table = null;
    let tbody = null;
    if (!wrap || !table || !tbody) {
        container.innerHTML = '';
        const platformControls = document.createElement('div');
        platformControls.className = 'platform-controls';
        const platformContextHtml = `${renderSuiteVersionControlHtml()}${renderDatasetGeneratedDateHtml()}`;
        if (platformContextHtml) {
            const platformContext = document.createElement('div');
            platformContext.className = 'platform-context';
            platformContext.insertAdjacentHTML('beforeend', platformContextHtml);
            platformControls.appendChild(platformContext);
        }
        const retiredDevicesToggle = document.createElement('label');
        retiredDevicesToggle.className = 'retired-devices-toggle';
        retiredDevicesToggle.innerHTML = `
		      <span>Show retired devices</span>
		      <input type="checkbox"${showRetiredDevices ? ' checked' : ''} />
		    `.trim();
        const retiredDevicesCheckbox = retiredDevicesToggle.querySelector('input');
        retiredDevicesCheckbox?.addEventListener('change', () => {
            showRetiredDevices = retiredDevicesCheckbox.checked;
            updatePlatformsListHash();
            renderPlatformsTable();
        });
        platformControls.appendChild(retiredDevicesToggle);
        const recordToggle = document.createElement('div');
        recordToggle.className = 'record-toggle record-toggle--platforms';
        recordToggle.setAttribute('role', 'group');
        recordToggle.setAttribute('aria-label', 'How to aggregate repeated benchmark records per device');
        recordToggle.innerHTML = recordModeToggleHtml();
        platformControls.appendChild(recordToggle);
        container.appendChild(platformControls);
        wrap = document.createElement('div');
        wrap.id = 'platforms-table-wrap';
        table = document.createElement('table');
        table.className = 'smart-table';
        table.innerHTML = `
		      <colgroup>
		        <col style="width: 21%;" />
		        <col style="width: 8%;" />
		        <col style="width: 13%;" />
		        <col style="width: 17%;" />
		        <col style="width: 14%;" />
		        <col style="width: 11%;" />
		        <col style="width: 16%;" />
		      </colgroup>
		      <thead>
		        <tr>
		          <th data-col="device" data-label="Device" class="sortable">Device</th>
		          <th data-col="num_qubits" data-label="Qubits" class="sortable"><span class="th-help" tabindex="0" data-tip="platforms-qubits">Qubits</span></th>
		          <th data-col="provider" data-label="Provider" class="sortable" tabindex="0">Provider</th>
		          <th data-col="hardware_manufacturer" data-label="Manufacturer" class="sortable" tabindex="0">Manufacturer</th>
		          <th data-col="score" data-label="Metriq Score" class="sortable num">
		            <span class="th-help" tabindex="0" data-tip="platforms-score">Metriq Score</span>
		          </th>
		          <th data-col="coverage" data-label="Coverage" class="sortable num">
		            <span class="th-help" tabindex="0" data-tip="platforms-coverage">Coverage</span>
		          </th>
		          <th data-col="last_seen" data-label="Last Updated" class="sortable num" tabindex="0">Last Updated</th>
		        </tr>
		      </thead>
	      <tbody></tbody>`;
        tbody = table.querySelector('tbody');
        wrap.appendChild(table);
        container.appendChild(wrap);
        const headCellsInit = table.querySelectorAll('thead th[data-col]');
        headCellsInit.forEach((th) => {
            th.style.cursor = 'pointer';
            th.addEventListener('keydown', (ev) => {
                if (ev.target.closest('button'))
                    return;
                if (ev.key !== 'Enter' && ev.key !== ' ')
                    return;
                ev.preventDefault();
                th.click();
            });
            th.addEventListener('click', (ev) => {
                const clickCol = String(th.getAttribute('data-col'));
                if (platformSortKey === clickCol) {
                    platformSortDir = platformSortDir === 'asc' ? 'desc' : 'asc';
                }
                else {
                    platformSortKey = clickCol;
                    platformSortDir = defaultPlatformSortDirection(clickCol);
                }
                updatePlatformsListHash();
                renderPlatformsTable();
            });
        });
    }
    const providerTerm = platformFilters.provider.toLowerCase();
    const manufacturerTerm = platformFilters.manufacturer.toLowerCase();
    const filtered = platforms.filter((p) => {
        const lifecycle = getPlatformLifecycle(String(p.provider || ''), String(p.device || ''), p);
        if (!showRetiredDevices && lifecycle?.status === 'retired')
            return false;
        return (!providerTerm || platformFilterValue(p, 'provider').toLowerCase() === providerTerm)
            && (!manufacturerTerm || platformFilterValue(p, 'manufacturer').toLowerCase() === manufacturerTerm);
    });
    filtered.sort((a, b) => {
        const { coverage: ca, numQubits: qa } = a;
        const { coverage: cb, numQubits: qb } = b;
        const dir = platformSortDir === 'asc' ? 1 : -1;
        if (platformSortKey === 'score') {
            return comparePlatformScores(a, b, platformSortDir);
        }
        else if (platformSortKey === 'coverage') {
            const ra = ca && ca.runnable > 0 ? ca.covered / ca.runnable : Number.NEGATIVE_INFINITY;
            const rb = cb && cb.runnable > 0 ? cb.covered / cb.runnable : Number.NEGATIVE_INFINITY;
            if (ra !== rb)
                return (ra < rb ? -1 : 1) * dir;
            const va = ca?.covered ?? Number.NEGATIVE_INFINITY;
            const vb = cb?.covered ?? Number.NEGATIVE_INFINITY;
            if (va !== vb)
                return (va < vb ? -1 : 1) * dir;
        }
        else if (platformSortKey === 'num_qubits') {
            const va = qa ?? Number.NEGATIVE_INFINITY;
            const vb = qb ?? Number.NEGATIVE_INFINITY;
            if (va !== vb)
                return (va < vb ? -1 : 1) * dir;
        }
        else if (platformSortKey === 'last_seen') {
            const ta = Number(new Date(a.last_seen || 0));
            const tb = Number(new Date(b.last_seen || 0));
            if (ta !== tb)
                return (ta < tb ? -1 : 1) * dir;
        }
        else if (platformSortKey === 'hardware_manufacturer') {
            const order = compareManufacturers(a.manufacturer, b.manufacturer, platformSortDir);
            if (order)
                return order;
        }
        else if (platformSortKey === 'provider') {
            const pa = String(a.provider || '');
            const pb = String(b.provider || '');
            if (pa !== pb)
                return pa.localeCompare(pb) * dir;
        }
        else if (platformSortKey === 'device') {
            const da = String(a.device || '');
            const db = String(b.device || '');
            if (da !== db)
                return da.localeCompare(db) * dir;
        }
        const p = String(a.provider || '').localeCompare(String(b.provider || ''));
        if (p !== 0)
            return p;
        return String(a.device || '').localeCompare(String(b.device || ''));
    });
    if (!tbody)
        return;
    const rows = [];
    filtered.forEach((p) => {
        const provider = String(p.provider || '');
        const device = String(p.device || '');
        const key = getDeviceKey(provider, device);
        const { numQubits, coverage } = p;
        const href = buildPlatformDetailHash(provider, device);
        const lifecycle = getPlatformLifecycle(provider, device, p);
        const isRetired = lifecycle?.status === 'retired';
        const deviceLabel = renderDeviceLabelHtml(provider, device, p);
        const coverageText = formatPlatformCoverage(coverage);
        const coverageTitle = coverage
            ? [`${coverage.covered} of ${coverage.runnable} runnable benchmarks submitted`, ...coverageExclusionNotes(coverage)].join(', ')
            : '';
        const lastTs = p.last_seen ? dateOnlyFormatter.format(new Date(p.last_seen)) : '';
        const lastUpdated = lastTs && deviceSeriesCache
            ? `<button type="button" class="activity-date" data-tip="platforms-activity" data-device-key="${escapeHtml(key)}" aria-label="${escapeHtml(`${lastTs}, recent activity for ${device}`)}">${escapeHtml(lastTs)}</button>`
            : escapeHtml(lastTs);
        rows.push(`
      <tr${isRetired ? ' class="platform-row--retired"' : ''}>
        <td><a href="${href}">${deviceLabel}</a></td>
        <td>${numQubits !== undefined && numQubits !== null ? escapeHtml(String(numQubits)) : '—'}</td>
        <td title="${escapeAttr(provider)}">${escapeHtml(provider)}</td>
        <td class="manufacturer">${escapeHtml(p.manufacturer || 'Unknown')}</td>
        <td class="num metriq-score" data-provider="${escapeAttr(provider)}" data-device="${escapeAttr(device)}" title="View Metriq Score breakdown">${renderPlatformScoreCell(p.score, maxScore)}</td>
        <td class="num"${coverageTitle ? ` title="${escapeAttr(coverageTitle)}"` : ''}>${escapeHtml(coverageText)}</td>
        <td class="num">${lastUpdated}</td>
      </tr>`);
    });
    tbody.innerHTML = rows.length
        ? rows.join('')
        : `<tr class="platforms-empty-row"><td colspan="7">${showRetiredDevices ? 'No devices match the current filters.' : 'No active devices match the current filters.'}</td></tr>`;
    if (table && table.dataset) {
        const dataTable = table;
        if (!dataTable.dataset.scoreClickBound) {
            table.addEventListener('click', (event) => {
                const target = event.target;
                const cell = target && target.closest ? target.closest('td.metriq-score') : null;
                if (cell) {
                    const prov = cell.getAttribute('data-provider') || '';
                    const dev = cell.getAttribute('data-device') || '';
                    navigateToPlatform(prov, dev);
                }
            });
            dataTable.dataset.scoreClickBound = '1';
        }
    }
    const headCells = table.querySelectorAll('thead th[data-col]');
    headCells.forEach((th) => {
        const col = String(th.getAttribute('data-col'));
        const baseLabel = th.getAttribute('data-label') || th.textContent || '';
        const isActive = platformSortKey === col;
        th.classList.toggle('is-sorted', isActive);
        th.setAttribute('aria-sort', isActive ? (platformSortDir === 'asc' ? 'ascending' : 'descending') : 'none');
        const icon = isActive ? `<span class="sort-icon" aria-hidden="true">${platformSortDir === 'asc' ? '▲' : '▼'}</span>` : '';
        if (col === 'score') {
            th.innerHTML = `
			        <span class="th-help" tabindex="0" data-tip="platforms-score">${escapeHtml(baseLabel)}</span>${icon}
			      `.trim();
        }
        else if (col === 'num_qubits') {
            th.innerHTML = `<span class="th-help" tabindex="0" data-tip="platforms-qubits">${escapeHtml(baseLabel)}</span>${icon}`;
        }
        else if (col === 'coverage') {
            th.innerHTML = `
			        <span class="th-help" tabindex="0" data-tip="platforms-coverage">${escapeHtml(baseLabel)}</span>${icon}
			      `.trim();
        }
        else if (col === 'provider' || col === 'hardware_manufacturer') {
            renderPlatformFilterHeader(th, col === 'provider' ? 'provider' : 'manufacturer', platforms, icon);
        }
        else {
            th.innerHTML = `${escapeHtml(baseLabel)}${icon}`;
        }
    });
    // Sorting indicator updates overwrite header markup; re-bind tooltip triggers after update.
    bindTableTooltips(table);
    syncRecordModeToggle();
}
function adaptMetriqEtlRow(row) {
    const record = benchmarkRecord(row);
    const { normalizedScores } = record;
    const parseFinite = (value) => {
        if (value === null || value === undefined)
            return null;
        const num = Number(value);
        return Number.isFinite(num) ? num : null;
    };
    let score = null;
    const rawScore = row?.metriq_score;
    if (rawScore && typeof rawScore === 'object' && 'value' in rawScore) {
        score = parseFinite(rawScore.value);
    }
    else {
        score = parseFinite(rawScore);
    }
    if (score === null) {
        const fallbackVals = Object.values(normalizedScores)
            .map(parseFinite)
            .filter((v) => v !== null);
        if (fallbackVals.length === 1) {
            score = fallbackVals[0];
        }
        else if (fallbackVals.length > 1) {
            // Fallback for older multi-metric rows where scalar metriq_score is absent.
            score = fallbackVals.reduce((acc, v) => acc + v, 0) / fallbackVals.length;
        }
    }
    let metrics = {};
    if (score !== null) {
        // Normalize the exposed metric id from 'metriq_score' → 'score'
        metrics = { score: score };
    }
    else {
        // Fallback: no metriq_score — keep metrics empty so the main view centers on metriq-score only.
        metrics = {};
    }
    const errors = {};
    // Non-completed outcome records (error / unsupported / not_applicable) carry
    // no results; keep the outcome and its detail so the UI can say why.
    const outcome = normalizeRecordOutcome(row?.outcome);
    const outcomeDetail = outcome ? normalizeRecordOutcomeDetail(row?.outcome_detail) : null;
    return { ...record, metrics, errors, outcome, outcomeDetail };
}
function normalizeRun(run) {
    const clone = { ...run };
    clone.provider = clone.provider ?? 'Unknown';
    clone.device = clone.device ?? 'Unknown';
    clone.benchmark = clone.benchmark ?? 'Unknown';
    const metrics = (clone && typeof clone.metrics === 'object' && clone.metrics != null)
        ? { ...clone.metrics }
        : {};
    const errors = (clone && typeof clone.errors === 'object' && clone.errors != null)
        ? { ...clone.errors }
        : {};
    if (clone.accuracy !== undefined && metrics.accuracy === undefined) {
        const val = Number(clone.accuracy);
        if (Number.isFinite(val))
            metrics.accuracy = val;
    }
    Object.keys(metrics).forEach(key => {
        const num = Number(metrics[key]);
        if (!Number.isFinite(num)) {
            delete metrics[key];
        }
        else {
            metrics[key] = num;
        }
    });
    clone.metrics = metrics;
    Object.keys(errors).forEach(key => {
        const num = Number(errors[key]);
        if (!Number.isFinite(num) || num < 0) {
            delete errors[key];
        }
        else {
            errors[key] = num;
        }
    });
    clone.errors = errors;
    const nq = parseNumQubits(clone.num_qubits);
    const maxQubitsFallback = parseNumQubits(clone.max_qubits);
    const qubitsFallback = parseNumQubits(clone.qubits);
    const widthFallback = parseNumQubits(clone.width);
    if (nq !== null) {
        clone.num_qubits = nq;
    }
    else if (maxQubitsFallback !== null) {
        clone.num_qubits = maxQubitsFallback;
    }
    else if (qubitsFallback !== null) {
        clone.num_qubits = qubitsFallback;
    }
    else if (widthFallback !== null) {
        clone.num_qubits = widthFallback;
    }
    else {
        delete clone.num_qubits;
    }
    return clone;
}
function loadAppConfig() {
    if (!appConfigPromise) {
        appConfigPromise = (async () => {
            try {
                const resp = await fetch(CONFIG_PATH, { cache: 'no-store' });
                if (!resp.ok)
                    throw new Error(`HTTP ${resp.status}`);
                const cfg = await resp.json();
                appConfigCache = cfg && typeof cfg === 'object' ? cfg : {};
                setMetriqGymSuiteMetadata(appConfigCache.metriqGymSuite);
                return appConfigCache;
            }
            catch (err) {
                console.warn('[config] failed to load config.json, using defaults:', err);
                appConfigCache = {};
                return appConfigCache;
            }
        })();
    }
    return appConfigPromise;
}
function loadMetriqGymSuiteDefinition() {
    if (!metriqGymSuitePromise) {
        metriqGymSuitePromise = (async () => {
            const config = await loadAppConfig();
            const url = typeof config?.metriqGymSuiteUrl === 'string'
                ? config.metriqGymSuiteUrl.trim()
                : '';
            if (!url)
                return null;
            const controller = new AbortController();
            const timeout = window.setTimeout(() => controller.abort(), 8000);
            try {
                const resp = await fetch(url, { cache: 'force-cache', signal: controller.signal });
                if (!resp.ok)
                    throw new Error(`HTTP ${resp.status}`);
                const definition = await resp.json();
                if (!definition || typeof definition !== 'object' || Array.isArray(definition)) {
                    throw new Error('expected a suite object');
                }
                const fetchedMetadata = resolveMetriqGymSuiteMetadata(definition);
                if (!fetchedMetadata) {
                    console.warn(`[platforms] Metriq-Gym suite definition from ${url} has no valid display metadata.`);
                    invalidateMetriqGymSuiteMetadata();
                    return null;
                }
                else if (metriqGymSuiteMetadata
                    && !isSameMetriqGymSuiteRelease(metriqGymSuiteMetadata, fetchedMetadata)) {
                    console.warn(`[platforms] configured suite metadata does not match the definition at ${url}; hiding the configured label.`);
                    invalidateMetriqGymSuiteMetadata();
                    return null;
                }
                else {
                    metriqGymSuiteMetadata = fetchedMetadata;
                }
                return definition;
            }
            catch (err) {
                console.warn(`[platforms] failed to load Metriq-Gym suite definition from ${url}:`, err);
                metriqGymSuitePromise = null;
                return null;
            }
            finally {
                window.clearTimeout(timeout);
            }
        })();
    }
    return metriqGymSuitePromise;
}
function appendCacheBust(url) {
    const bust = `_=${Date.now()}`;
    if (url.includes('?')) {
        return `${url}&${bust}`;
    }
    return `${url}?${bust}`;
}
function setupBenchmarkSearch(config) {
    benchmarkPages = Array.isArray(config.benchmarkPages)
        ? config.benchmarkPages
            .map(page => {
            if (!page)
                return null;
            const label = String(page.label ?? '').trim();
            const url = String(page.url ?? '').trim();
            if (!label || !url)
                return null;
            return { label, url, lower: label.toLowerCase() };
        })
            .filter(Boolean)
        : [];
    if (searchDatalist) {
        searchDatalist.innerHTML = '';
        benchmarkPages.forEach(page => {
            const option = document.createElement('option');
            option.value = page.label;
            searchDatalist.appendChild(option);
        });
    }
    const hasPages = benchmarkPages.length > 0;
    if (searchInput) {
        searchInput.disabled = !hasPages;
        if (!hasPages)
            searchInput.value = '';
    }
    if (searchTrigger) {
        searchTrigger.disabled = !hasPages;
    }
}
function resolveBenchmarkUrl(query) {
    if (!benchmarkPages.length)
        return null;
    if (!query)
        return benchmarkPages[0].url;
    const lower = query.toLowerCase();
    const exact = benchmarkPages.find(page => page.lower === lower);
    if (exact)
        return exact.url;
    const partial = benchmarkPages.find(page => page.lower.includes(lower));
    if (partial)
        return partial.url;
    return null;
}
function openBenchmark(url) {
    if (!url)
        return;
    window.open(url, '_blank', 'noopener');
}
if (searchTrigger) {
    searchTrigger.addEventListener('click', () => {
        console.info('[search] search triggered (link handling disabled)');
    });
}
if (searchInput) {
    searchInput.addEventListener('keydown', (event) => {
        if (event.key === 'Enter') {
            event.preventDefault();
            console.info('[search] enter pressed (link handling disabled)');
        }
    });
}
if (metricSelect) {
    metricSelect.addEventListener('change', () => {
        currentMetricId = metricSelect.value;
        void drawChart();
        // Refresh static table metric column as well
        void drawTable();
    });
}
document.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
        closeDetail();
        return;
    }
    if (event.key === 'Tab' && detailModal && !detailModal.hidden) {
        const focusable = Array.from(detailModal.querySelectorAll('button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')).filter((element) => !element.hidden && element.getAttribute('aria-hidden') !== 'true');
        if (!focusable.length) {
            event.preventDefault();
            return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
            event.preventDefault();
            last.focus();
        }
        else if (!event.shiftKey && document.activeElement === last) {
            event.preventDefault();
            first.focus();
        }
    }
});
if (detailModal) {
    detailModal.addEventListener('click', (event) => {
        const t = event.target;
        if (t === detailModal || (t && typeof t.hasAttribute === 'function' && t.hasAttribute('data-detail-close'))) {
            closeDetail();
        }
    });
}
if (detailCloseBtn) {
    detailCloseBtn.addEventListener('click', () => closeDetail());
}
function uniqueValues(values, key) {
    const seen = new Set();
    values.forEach(item => {
        const value = item?.[key];
        if (value !== undefined && value !== null && value !== "") {
            seen.add(String(value));
        }
    });
    return Array.from(seen).sort((a, b) => a.localeCompare(b));
}
function setupMetrics(values, config) {
    allMetricDefs = buildMetricDefs(values, config);
    if (!allMetricDefs.length) {
        allMetricDefs = [{ id: 'accuracy', label: 'Accuracy', unit: '', scale: 'linear', format: null, description: '' }];
    }
    if (!currentMetricId || !allMetricDefs.find(def => def.id === currentMetricId)) {
        currentMetricId = allMetricDefs[0].id;
    }
}
function buildMetricDefs(values, config) {
    const defs = new Map();
    const fromConfig = Array.isArray(config?.metrics) ? config.metrics : [];
    fromConfig.forEach(def => {
        if (!def || !def.id)
            return;
        // Normalize config id 'metriq_score' → 'score'
        const rawId = String(def.id);
        const id = rawId === 'metriq_score' ? 'score' : rawId;
        defs.set(id, {
            id,
            label: def.label || (id === 'score' ? 'Score' : id),
            unit: def.unit ? String(def.unit) : '',
            scale: def.scale === 'log' ? 'log' : 'linear',
            format: def.format || null,
            description: def.description || ''
        });
    });
    values.forEach(run => {
        const metrics = run.metrics || {};
        Object.keys(metrics).forEach(key => {
            if (!defs.has(key)) {
                const label = key === 'score' ? 'Score' : key;
                defs.set(key, { id: key, label, unit: '', scale: 'linear', format: null, description: '' });
            }
        });
    });
    return Array.from(defs.values()).sort((a, b) => a.label.localeCompare(b.label));
}
function collectMetricIdsWithValues(runs) {
    const ids = new Set();
    runs.forEach(run => {
        const metrics = run.metrics || {};
        Object.entries(metrics).forEach(([key, value]) => {
            if (Number.isFinite(Number(value))) {
                ids.add(key);
            }
        });
    });
    return ids;
}
function refreshMetricOptions(runs) {
    let visibleDefs = allMetricDefs;
    if (runs.length) {
        const availableIds = collectMetricIdsWithValues(runs);
        visibleDefs = allMetricDefs.filter(def => availableIds.has(def.id));
        if (!visibleDefs.length) {
            visibleDefs = allMetricDefs;
        }
    }
    if (!visibleDefs.length) {
        return [];
    }
    if (!visibleDefs.find(def => def.id === currentMetricId)) {
        currentMetricId = visibleDefs[0].id;
    }
    if (metricSelect) {
        const fragment = document.createDocumentFragment();
        visibleDefs.forEach(def => {
            const option = document.createElement('option');
            option.value = def.id;
            option.textContent = def.unit ? `${def.label} (${def.unit})` : def.label;
            fragment.appendChild(option);
        });
        metricSelect.innerHTML = '';
        metricSelect.appendChild(fragment);
        metricSelect.value = currentMetricId;
        metricSelect.disabled = visibleDefs.length <= 1;
    }
    return visibleDefs;
}
function getActiveMetric() {
    return allMetricDefs.find(def => def.id === currentMetricId) || allMetricDefs[0];
}
function buildMetricLabel(metric) {
    if (!metric)
        return 'Metric';
    return metric.unit ? `${metric.label} (${metric.unit})` : metric.label;
}
function updateChartHeading(metric) {
    if (chartTitleEl) {
        chartTitleEl.textContent = `${buildMetricLabel(metric)} over time`;
    }
}
function getMetricValue(run, metricId) {
    const metrics = run.metrics || {};
    const value = Number(metrics[metricId]);
    return Number.isFinite(value) ? value : null;
}
function getMetricError(run, metricId) {
    const errors = run.errors || {};
    const value = Number(errors[metricId]);
    return Number.isFinite(value) && value >= 0 ? value : null;
}
function initFilterGroupToggles() {
    document.querySelectorAll('.filter-group__toggle').forEach(btn => {
        // Auto-collapse on mobile
        if (window.matchMedia('(max-width: 720px)').matches) {
            btn.setAttribute('aria-expanded', 'false');
        }
        btn.addEventListener('click', () => {
            const expanded = btn.getAttribute('aria-expanded') === 'true';
            btn.setAttribute('aria-expanded', String(!expanded));
        });
    });
}
function setupFilters(values) {
    if (filtersInitialized || !graphBenchmarkSelect || !graphConfigurationSelect)
        return;
    selectedManufacturers = manufacturerOptions(values);
    manufacturerColors = new Map(selectedManufacturers.map((name, index) => [name, name === 'Unknown' ? '#767676' : MANUFACTURER_COLORS[index % MANUFACTURER_COLORS.length]]));
    renderManufacturerLegend();
    document.getElementById('filter-search-manufacturer')?.addEventListener('input', renderManufacturerLegend);
    document.getElementById('graph-provider-scope')?.addEventListener('click', () => {
        const params = new URLSearchParams(graphHashParams());
        params.delete('results_provider');
        navigateToHash('#' + params.toString());
    });
    initFilterGroupToggles();
    const benchmarks = uniqueValues(values, 'benchmark');
    graphBenchmarkSelect.replaceChildren(...benchmarks.map(name => new Option(name, name)));
    setGraphConfigurations();
    graphBenchmarkSelect.addEventListener('change', () => {
        setGraphConfigurations();
        graphSelectionChanged();
    });
    graphConfigurationSelect.addEventListener('change', graphSelectionChanged);
    filtersInitialized = true;
}
function showDetailModal(returnFocus) {
    if (!detailModal)
        return;
    const activeElement = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    detailModalReturnFocus = returnFocus ?? activeElement;
    detailModal.hidden = false;
    document.body.style.overflow = 'hidden';
    window.requestAnimationFrame(() => detailCloseBtn?.focus({ preventScroll: true }));
}
function openPlatformSubmissionInstructions(action, trigger) {
    if (!detailModal || !detailTitle || !detailBody || !detailSubtitle)
        return;
    detailTitle.textContent = `Submit ${action.componentName}`;
    detailSubtitle.textContent = `${action.provider} · ${action.device}`;
    detailBody.innerHTML = `
    <section class="detail-section submission-instructions">
      <p data-submission-summary></p>
      <div class="submission-command">
        <pre><code data-submission-command></code></pre>
        <div class="submission-command__actions">
          <button class="btn-mini" type="button" data-copy-submission-command>
            <i class="fa-regular fa-copy" aria-hidden="true"></i>
            <span data-copy-submission-label>Copy command</span>
          </button>
          <span class="submission-command__copy-status" role="status" aria-live="polite"></span>
        </div>
      </div>
      <p class="submission-instructions__note" data-component-scope-note></p>
      <p class="submission-instructions__warning" data-runtime-device-note hidden></p>
      <p class="submission-instructions__docs">
        <a href="https://unitaryfoundation.github.io/metriq-gym/cli/suite-commands/#dispatch" target="_blank" rel="noopener noreferrer">Metriq-Gym suite dispatch guide</a>
      </p>
    </section>
  `;
    const summary = detailBody.querySelector('[data-submission-summary]');
    const command = detailBody.querySelector('[data-submission-command]');
    const scopeNote = detailBody.querySelector('[data-component-scope-note]');
    const runtimeDeviceNote = detailBody.querySelector('[data-runtime-device-note]');
    const copyButton = detailBody.querySelector('[data-copy-submission-command]');
    const copyLabel = detailBody.querySelector('[data-copy-submission-label]');
    const copyStatus = detailBody.querySelector('.submission-command__copy-status');
    const componentScope = action.group || action.instructions.suiteComponent;
    if (summary) {
        summary.textContent = `Run this command to dispatch the ${componentScope} component from the ${action.instructions.suite} suite on ${action.provider} / ${action.device}.`;
    }
    if (command)
        command.textContent = action.instructions.command;
    if (scopeNote) {
        scopeNote.textContent = `The --component option selects the full ${componentScope} suite component, not only the ${action.componentName} score row. Depending on the component, this can dispatch additional configured scale points.`;
    }
    if (action.instructions.requiresRuntimeDeviceId && runtimeDeviceNote) {
        runtimeDeviceNote.hidden = false;
        runtimeDeviceNote.textContent = `Metriq stores this AWS device as ${action.device}, but dispatch requires its full, case-sensitive Braket ARN. Replace the device placeholder before running the command.`;
    }
    if (action.instructions.requiresRuntimeDeviceId && copyLabel) {
        copyLabel.textContent = 'Copy template';
    }
    copyButton?.addEventListener('click', async () => {
        try {
            if (!navigator.clipboard?.writeText)
                throw new Error('Clipboard API unavailable');
            await navigator.clipboard.writeText(action.instructions.command);
            if (copyStatus)
                copyStatus.textContent = action.instructions.requiresRuntimeDeviceId ? 'Template copied' : 'Command copied';
        }
        catch {
            if (copyStatus)
                copyStatus.textContent = 'Copy failed — select the command manually';
        }
    });
    showDetailModal(trigger);
}
function openRunDetail(run) {
    if (!detailModal || !detailTitle || !detailBody || !detailSubtitle)
        return;
    if (!run)
        return;
    const metric = getActiveMetric();
    const metricFormat = metric.format || '.3f';
    const runMetricValue = getMetricValue(run, metric.id);
    const runMetric = formatMetricValue(runMetricValue, metricFormat, metric.unit);
    const runError = getMetricError(run, metric.id);
    const runMetricWithError = runError !== null
        ? `${runMetric} ± ${formatMetricValue(runError, metricFormat, metric.unit)}`
        : runMetric;
    const lifecycleNote = renderLifecycleNoteHtml(String(run.provider || ''), String(run.device || ''));
    const runOutcome = runMetricValue === null ? normalizeRecordOutcome(run.outcome) : null;
    detailTitle.textContent = `${run.provider} · ${run.device}`;
    detailSubtitle.textContent = `${run.benchmark} · ${runOutcome ? REPORTED_OUTCOME_LABELS[runOutcome] : runMetricWithError} · ${formatTimestamp(run.timestamp)}`;
    detailBody.innerHTML = `
    ${lifecycleNote}
    ${runOutcome ? renderRunOutcomeHtml(run, runOutcome) : ''}
    <section class="detail-section">
      <h5>Job parameters</h5>
      ${renderJobParams(run)}
    </section>
    <section class="detail-section">
      <h5>Raw results</h5>
      <div class="detail-raw">
        ${renderRawResults(run)}
      </div>
    </section>
  `;
    showDetailModal();
}
function renderRunOutcomeChipHtml(run) {
    const outcome = normalizeRecordOutcome(run?.outcome);
    if (!outcome)
        return '';
    const reason = run?.outcomeDetail?.reason;
    const title = `${REPORTED_OUTCOME_LABELS[outcome]}: ${REPORTED_OUTCOME_DESCRIPTIONS[outcome]}.${reason ? ` ${reason}.` : ''} No score; open the row for details.`;
    return `<span class="component-status ${reportedOutcomeChipClass(outcome)}" title="${escapeAttr(title)}">${escapeHtml(REPORTED_OUTCOME_LABELS[outcome])}</span>`;
}
function renderRunOutcomeHtml(run, outcome) {
    const detail = run?.outcomeDetail || {};
    const rows = [
        `<tr><td>Outcome</td><td><span class="component-status ${reportedOutcomeChipClass(outcome)}">${escapeHtml(REPORTED_OUTCOME_LABELS[outcome])}</span> <span class="meta">${escapeHtml(REPORTED_OUTCOME_DESCRIPTIONS[outcome])}</span></td></tr>`,
        `<tr><td>As of</td><td>${escapeHtml(formatTimestamp(run?.timestamp))}</td></tr>`,
    ];
    if (detail.reason)
        rows.push(`<tr><td>Reason</td><td>${escapeHtml(detail.reason)}</td></tr>`);
    if (detail.source)
        rows.push(`<tr><td>Source</td><td>${escapeHtml(detail.source)}</td></tr>`);
    if (detail.sourceUrl && /^https?:\/\//i.test(detail.sourceUrl)) {
        rows.push(`<tr><td>Source URL</td><td><a href="${escapeAttr(detail.sourceUrl)}" target="_blank" rel="noopener">${escapeHtml(detail.sourceUrl)}</a></td></tr>`);
    }
    if (detail.errorMessage) {
        rows.push(`<tr><td>Error</td><td><pre class="detail-outcome-error">${escapeHtml(detail.errorMessage)}</pre></td></tr>`);
    }
    return `
    <section class="detail-section">
      <h5>Reported outcome</h5>
      <div class="meta" style="margin-bottom:8px;">This record reports the outcome of an attempt rather than a result. It contributes no score, and a later successful run of the same benchmark instance supersedes it.</div>
      <table class="smart-table">
        <thead><tr><th>Field</th><th>Value</th></tr></thead>
        <tbody>${rows.join('')}</tbody>
      </table>
    </section>`;
}
function closeDetail() {
    if (!detailModal || detailModal.hidden)
        return;
    detailModal.hidden = true;
    document.body.style.overflow = '';
    const returnFocus = detailModalReturnFocus;
    detailModalReturnFocus = null;
    if (returnFocus?.isConnected) {
        returnFocus.focus({ preventScroll: true });
    }
}
function summarizeMetric(runs, metricId) {
    const values = runs.map(run => getMetricValue(run, metricId)).filter(value => value !== null);
    if (!values.length)
        return null;
    const sum = values.reduce((total, value) => total + value, 0);
    return {
        average: sum / values.length,
        max: Math.max(...values),
        min: Math.min(...values),
    };
}
function formatMetricValue(value, format, unit) {
    if (value === null || value === undefined || Number.isNaN(value))
        return '—';
    let formatted;
    if (typeof format === 'string') {
        const match = format.match(/^\.([0-9]+)f$/);
        if (match) {
            const digits = Number(match[1]);
            formatted = Number(value).toFixed(digits);
        }
        else {
            formatted = Number(value).toLocaleString();
        }
    }
    else {
        formatted = Number(value).toLocaleString();
    }
    return unit ? `${formatted} ${unit}`.trim() : formatted;
}
function renderRawResults(run) {
    try {
        const res = (run && typeof run.rawResults === 'object' && run.rawResults != null) ? run.rawResults : {};
        const errs = (run && typeof run.rawErrors === 'object' && run.rawErrors != null) ? run.rawErrors : {};
        const dirs = (run && typeof run.rawDirections === 'object' && run.rawDirections != null) ? run.rawDirections : {};
        const keys = Object.keys(res);
        if (!keys.length)
            return '<div class="meta">No raw results available.</div>';
        keys.sort((a, b) => a.localeCompare(b));
        const rows = keys.map(k => {
            const vRaw = res[k];
            const v = Number(vRaw);
            const vFmt = Number.isFinite(v) ? v.toLocaleString() : escapeHtml(String(vRaw));
            const e = Number(errs[k]);
            const eFmt = Number.isFinite(e) ? e.toLocaleString() : '';
            const d = (dirs && typeof dirs[k] === 'string') ? String(dirs[k]) : '';
            const disp = eFmt ? `${vFmt} ± ${eFmt}` : vFmt;
            const dirDisp = d ? escapeHtml(d) : '—';
            return `<tr><td>${escapeHtml(k)}</td><td class="num">${disp}</td><td>${dirDisp}</td></tr>`;
        }).join('');
        return `
      <div id="benchmarks-table-wrap">
        <table class="smart-table">
          <thead>
            <tr><th>Metric</th><th class="num">Value</th><th>Direction</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
    }
    catch {
        return '<div class="meta">Raw results unavailable.</div>';
    }
}
function renderJobParams(run) {
    try {
        const params = (run && typeof run.rawParams === 'object' && run.rawParams != null) ? run.rawParams : {};
        const keys = Object.keys(params);
        if (!keys.length)
            return '<div class="meta">No job parameters available.</div>';
        keys.sort((a, b) => a.localeCompare(b));
        const rows = keys.map(k => {
            const v = params[k];
            const disp = (v == null) ? '—' : escapeHtml(String(v));
            return `<tr><td>${escapeHtml(k)}</td><td>${disp}</td></tr>`;
        }).join('');
        return `
      <div id="job-params-wrap">
        <table class="smart-table">
          <thead>
            <tr><th>Parameter</th><th>Value</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>`;
    }
    catch {
        return '<div class="meta">Parameters unavailable.</div>';
    }
}
function buildRunList(runs, metric, limit, includeBenchmark) {
    const format = metric.format || '.3f';
    return runs
        .slice()
        .sort((a, b) => Number(new Date(b.timestamp)) - Number(new Date(a.timestamp)))
        .slice(0, limit)
        .map(entry => {
        const value = formatMetricValue(getMetricValue(entry, metric.id), format, metric.unit);
        const err = getMetricError(entry, metric.id);
        const display = err !== null
            ? `${value} ± ${formatMetricValue(err, format, metric.unit)}`
            : value;
        const label = includeBenchmark ? entry.benchmark : entry.device;
        return `<li>${formatTimestamp(entry.timestamp)} · ${label} · ${display}</li>`;
    })
        .join('');
}
function formatTimestamp(value) {
    if (!value)
        return '—';
    try {
        return dateFormatter.format(new Date(value));
    }
    catch {
        return value;
    }
}
function formatDateOnly(value) {
    if (!value)
        return '—';
    try {
        return dateOnlyFormatter.format(new Date(value));
    }
    catch {
        // Fallback to YYYY-MM-DD if value is a string timestamp
        try {
            const d = new Date(value);
            if (!isNaN(Number(d))) {
                const y = d.getFullYear();
                const m = String(d.getMonth() + 1).padStart(2, '0');
                const day = String(d.getDate()).padStart(2, '0');
                return `${y}-${m}-${day}`;
            }
        }
        catch { }
        return String(value);
    }
}
const deviceLabelFont = { font: 'Inter, system-ui, sans-serif', fontSize: 11, fontWeight: 500 };
// Position labels in plot coordinates so panning, zooming, and resizing all trigger a fresh layout.
function addDeviceLabels(spec) {
    const vega = globalThis.vega;
    vega.expressionFunction('metriqDeviceLabels', placeDeviceLabels);
    const layout = {
        name: 'deviceLabelPositions',
        update: `metriqDeviceLabels(data('graphRuns'), copy('x'), copy('y'), width, height, ${deviceLabelFont.fontSize})`,
    };
    const position = 'deviceLabelPositions[datum.datum.deviceLabelIndex]';
    const pointMark = { from: { data: 'devicePoints_marks' }, interactive: false, aria: false, clip: true };
    const leaders = {
        ...pointMark,
        type: 'rule',
        encode: { update: {
                x: { field: 'x' }, y: { field: 'y' },
                x2: { signal: `${position}.leaderX` }, y2: { signal: `${position}.leaderY` },
                stroke: { field: 'fill' },
                strokeWidth: { value: 0.8 },
                opacity: { signal: `${position}.leader ? 0.7 : 0` },
            } },
    };
    const labels = {
        ...pointMark,
        name: 'deviceLabels',
        type: 'text',
        encode: { update: {
                text: { field: 'datum.device' },
                fill: { field: 'fill' },
                font: { value: deviceLabelFont.font },
                fontSize: { value: deviceLabelFont.fontSize },
                fontWeight: { value: deviceLabelFont.fontWeight },
                baseline: { value: 'top' },
                limit: { signal: 'width' },
                x: { signal: `${position}.x` }, y: { signal: `${position}.y` },
                opacity: { signal: `${position}.visible ? 1 : 0` },
            } },
    };
    return { ...spec, signals: [...spec.signals, layout], marks: [...spec.marks, leaders, labels] };
}
async function renderChart(values, token, metric, benchmark, configurationLabel) {
    const el = document.getElementById("chart");
    const skeletonGraph = document.getElementById("skeleton-graph");
    if (!el) {
        console.error('[chart] #chart element not found');
        setChartDownloadEnabled(false);
        return;
    }
    if (skeletonGraph)
        skeletonGraph.style.display = "block";
    const embed = globalThis.vegaEmbed;
    if (typeof embed !== "function") {
        console.error('[chart] vegaEmbed is undefined — are the Vega scripts loaded?');
        setChartDownloadEnabled(false);
        if (skeletonGraph)
            skeletonGraph.style.display = "none";
        return;
    }
    if (token !== renderSequence) {
        return;
    }
    if (chartView) {
        if (resizeHandler) {
            window.removeEventListener('resize', resizeHandler);
            resizeHandler = null;
        }
        chartView.finalize();
        chartView = null;
    }
    values = values.filter(run => run.timestamp != null && Number.isFinite(new Date(run.timestamp).getTime()));
    if (!values.length) {
        setChartDownloadEnabled(false);
        el.innerHTML = '<div class="chart-empty">No scored runs match the current selection.</div>';
        if (skeletonGraph)
            skeletonGraph.style.display = "none";
        return;
    }
    // An older asynchronous embed may finish after the selected scale changes.
    const plot = document.createElement('div');
    plot.style.width = '100%';
    el.replaceChildren(plot);
    const metricLabel = buildMetricLabel(metric);
    const scaleType = metric?.scale === 'log' ? 'log' : 'linear';
    const tooltipFormat = typeof metric?.format === 'string' ? metric.format : undefined;
    const metricVals = values.map((d) => d.metricValue).filter((v) => v != null && isFinite(v));
    const yMin = Math.min(...metricVals);
    const yMax = Math.max(...metricVals);
    const yPad = (yMax - yMin) * 0.1 || 1;
    const lowerBound = scaleType === 'log' ? Math.max(yMin / 1.1, yMin - yPad) : Math.max(0, yMin - yPad);
    const yScale = { type: scaleType, nice: true, domain: [lowerBound, yMax + yPad] };
    if (metric.id === 'score' && scaleType === 'linear') {
        // The interval selection overrides the initial domain on pan and zoom.
        // Shift its full visible range up when it crosses zero.
        yScale.domainRaw = { expr: 'zoom.metricValue ? clampRange(zoom.metricValue, 0, MAX_VALUE) : null' };
    }
    const timestamps = values.map((d) => new Date(d.timestamp).getTime());
    const tMin = Math.min(...timestamps);
    const tMax = Math.max(...timestamps);
    const tPad = (tMax - tMin) * 0.05 || 86400000;
    const xScale = { domain: [new Date(tMin - tPad).toISOString(), new Date(tMax + tPad).toISOString()] };
    const transform = metric?.scale === 'log'
        ? [{ filter: 'datum.metricValue > 0' }]
        : [];
    const manufacturerColor = {
        field: 'manufacturer', type: 'nominal', legend: null,
        scale: { domain: Array.from(manufacturerColors.keys()), range: Array.from(manufacturerColors.values()) },
    };
    const chartHeight = Math.min(420, window.innerHeight * 0.45);
    // Shared layers for both main chart and overview
    const baseLayers = [
        // Horizontal baseline at Score = 100
        {
            transform: [{
                    aggregate: [
                        { op: 'min', field: 'timestamp', as: 'x_min' },
                        { op: 'max', field: 'timestamp', as: 'x_max' }
                    ]
                },
                { calculate: "timeOffset('day', datum.x_min, -1)", as: 'x_pad_min' },
                { calculate: "timeOffset('day', datum.x_max, 1)", as: 'x_pad_max' }
            ],
            mark: { type: 'rule', strokeDash: [6, 4], opacity: 0.85 },
            encoding: {
                color: { value: '#9ca3af' },
                x: { field: 'x_pad_min', type: 'temporal' },
                x2: { field: 'x_pad_max', type: 'temporal' },
                y: { datum: 100 }
            }
        }
    ];
    const dataLayers = [
        // Error bars layer
        {
            transform: [{ filter: 'datum.metricLower !== null && datum.metricUpper !== null' }],
            mark: { type: 'rule', strokeWidth: 1.5, opacity: 0.5 },
            encoding: {
                y: { field: 'metricLower', type: 'quantitative', scale: yScale },
                y2: { field: 'metricUpper' },
                color: manufacturerColor
            }
        },
        // Points layer
        {
            name: 'devicePoints',
            mark: { type: 'point', filled: true, size: 80, opacity: 0.95, stroke: '#fff', strokeWidth: 0.8 },
            encoding: {
                y: { field: 'metricValue', type: 'quantitative', title: metricLabel, scale: yScale },
                color: manufacturerColor,
                tooltip: [
                    { field: 'device', title: 'Device' },
                    { field: 'manufacturer', title: 'Manufacturer' },
                    { field: 'provider', title: 'Cloud provider' },
                    { field: 'benchmark', title: 'Benchmark' },
                    { field: 'configuration', title: 'Benchmark scale' },
                    { field: 'metricValue', title: metricLabel, type: 'quantitative', format: tooltipFormat },
                    { field: 'metricError', title: 'Error', type: 'quantitative', format: tooltipFormat },
                    { field: 'timestamp', title: 'Timestamp', type: 'temporal', format: '%Y-%m-%d %H:%M' }
                ]
            }
        }
    ];
    const spec = {
        $schema: 'https://vega.github.io/schema/vega-lite/v5.json',
        description: `${benchmark}, ${configurationLabel}. ${metricLabel} over time.`,
        width: 'container',
        height: chartHeight,
        autosize: { type: 'fit', contains: 'padding' },
        padding: { left: 8, top: 8, right: 8, bottom: 8 },
        config: {
            axis: {
                gridColor: '#e8ecf2',
                gridDash: [3, 3],
                gridOpacity: 0.6,
                domain: false,
                tickSize: 4,
                tickColor: '#d0d7e2',
                labelColor: '#6c778a',
                labelFont: 'Inter, system-ui, sans-serif',
                labelFontSize: 11,
                labelPadding: 6,
                titleColor: '#4a5568',
                titleFont: 'Inter, system-ui, sans-serif',
                titleFontSize: 12,
                titleFontWeight: 500,
                titlePadding: 12
            },
            view: { stroke: null }
        },
        data: { name: 'graphRuns', values: values.map((run, deviceLabelIndex) => ({
                ...run,
                deviceLabelIndex,
                deviceLabelWidth: globalThis.vega.textMetrics.width(deviceLabelFont, run.device),
            })) },
        transform,
        encoding: {
            x: { field: 'timestamp', type: 'temporal', title: 'Run date', axis: { format: '%Y-%m-%d' }, scale: xScale },
            y: { field: 'metricValue', type: 'quantitative', title: metricLabel, scale: yScale }
        },
        layer: [
            {
                params: [{
                        name: 'zoom',
                        select: { type: 'interval' },
                        bind: 'scales'
                    }],
                mark: { type: 'point', opacity: 0 }
            },
            ...baseLayers,
            ...dataLayers,
        ]
    };
    // Baseline device no longer emphasized in the graph; use reference line instead.
    try {
        const { view, vgSpec } = await embed(plot, spec, { actions: false, renderer: 'canvas', patch: addDeviceLabels });
        if (token !== renderSequence) {
            view.finalize();
            return;
        }
        chartView = view;
        chartDownload = {
            stem: sanitizeFileStem(`metriq-${metric.id}-over-time-${benchmark}-${configurationLabel}`).slice(0, 250),
            createView() {
                // Freeze the live plot dimensions and zoom domains before adding the export title.
                const vega = globalThis.vega;
                const exportSpec = {
                    ...vgSpec,
                    title: { text: benchmark, subtitle: configurationLabel, anchor: 'start', limit: { signal: 'width' } },
                    autosize: 'pad',
                    width: view.width(),
                    height: view.height(),
                    signals: vgSpec.signals.filter(signal => signal.name !== 'width'),
                    scales: vgSpec.scales.map(scale => scale.name === 'x' || scale.name === 'y'
                        ? { ...scale, domainRaw: undefined, domain: view.scale(scale.name).domain().map(Number), nice: false, zero: false }
                        : scale),
                };
                return new vega.View(vega.parse(exportSpec), { renderer: 'none' });
            },
        };
        setChartDownloadEnabled(true);
        console.info('[chart] rendering Vega view with', values.length, 'rows');
        let resizeTimer = null;
        resizeHandler = () => {
            if (resizeTimer)
                clearTimeout(resizeTimer);
            resizeTimer = setTimeout(() => {
                if (chartView) {
                    chartView.resize().run();
                }
            }, 150);
        };
        // Initial resize without debounce
        if (chartView)
            chartView.resize().run();
        window.addEventListener('resize', resizeHandler, { passive: true });
        // Only open modal when a point (symbol) in the plot area is clicked
        view.addEventListener('click', (event, item) => {
            try {
                if (item && item.mark && item.mark.marktype === 'symbol' && item.datum && typeof item.datum.metricValue !== 'undefined') {
                    openRunDetail(item.datum);
                }
            }
            catch { }
        });
    }
    catch (err) {
        if (token !== renderSequence)
            return;
        console.error('[chart] render failed:', err);
        setChartDownloadEnabled(false);
        el.innerHTML = '<div style="padding:12px;color:#f88">Failed to load chart data. Check the console for details.</div>';
    }
    finally {
        if (token === renderSequence && skeletonGraph) {
            skeletonGraph.style.display = 'none';
        }
    }
}
const DEFAULT_TABLE_STATE = {
    sortKey: 'timestamp',
    sortDir: 'desc',
    filterText: '',
    filterProvider: 'all',
    filterManufacturer: 'all',
    filterDevice: 'all',
    filterBenchmark: 'all',
};
let tableState = { ...DEFAULT_TABLE_STATE };
function ensureTableUI() {
    const container = document.getElementById('table-static');
    if (!container)
        return null;
    if (container.getAttribute('data-smart') === '1')
        return container;
    container.setAttribute('data-smart', '1');
    const controls = document.createElement('div');
    controls.className = 'smart-controls';
    controls.innerHTML = `
	    <label class="smart-field">
	      <span>Search</span>
	      <input id="smart-q" type="search" placeholder="Search all columns" autocomplete="off" />
	    </label>
	    <label class="smart-field">
	      <span>Provider</span>
	      <select id="smart-provider"><option value="all">All</option></select>
	    </label>
	    <label class="smart-field">
	      <span>Manufacturer</span>
	      <select id="smart-manufacturer"><option value="all">All</option></select>
	    </label>
	    <label class="smart-field">
	      <span>Device</span>
      <select id="smart-device"><option value="all">All</option></select>
    </label>
    <label class="smart-field">
      <span>Benchmark</span>
      <select id="smart-benchmark"><option value="all">All</option></select>
    </label>
    <button type="button" class="btn" id="smart-reset">Reset</button>
  `;
    const tableWrap = document.createElement('div');
    tableWrap.id = 'smart-table-wrap';
    container.innerHTML = '';
    container.appendChild(controls);
    container.appendChild(tableWrap);
    return container;
}
function getMetricSortValue(run, metricId) {
    const v = getMetricValue(run, metricId);
    return Number.isFinite(v) ? v : Number.NEGATIVE_INFINITY;
}
function matchesResultsPlatformFilters(run) {
    return (tableState.filterProvider === 'all' || String(run.provider || '') === tableState.filterProvider)
        && (tableState.filterManufacturer === 'all' || manufacturerLabel(run) === tableState.filterManufacturer);
}
function populateSmartFilters(values) {
    const setOptions = (id, options, selected) => {
        const select = document.getElementById(id);
        if (select) {
            select.replaceChildren(new Option('All', 'all'), ...options.map(value => new Option(value, value)));
            select.value = selected;
        }
    };
    const manufacturers = manufacturerOptions(values);
    const devices = uniqueValues(values.filter(matchesResultsPlatformFilters), 'device');
    if (tableState.filterDevice !== 'all' && !devices.includes(tableState.filterDevice)) {
        tableState.filterDevice = 'all';
    }
    setOptions('smart-provider', uniqueValues(values, 'provider'), tableState.filterProvider);
    setOptions('smart-manufacturer', manufacturers, tableState.filterManufacturer);
    setOptions('smart-device', devices, tableState.filterDevice);
    setOptions('smart-benchmark', uniqueValues(values, 'benchmark'), tableState.filterBenchmark);
}
function applyTableFilters(values) {
    const q = (tableState.filterText || '').toLowerCase();
    return values.filter(v => {
        if (!matchesResultsPlatformFilters(v))
            return false;
        if (tableState.filterDevice !== 'all' && String(v.device || '') !== tableState.filterDevice)
            return false;
        if (tableState.filterBenchmark !== 'all' && String(v.benchmark || '') !== tableState.filterBenchmark)
            return false;
        if (q) {
            const blob = `${v.timestamp || ''} ${v.provider || ''} ${manufacturerLabel(v)} ${v.device || ''} ${v.benchmark || ''} ${v.num_qubits ?? ''} ${v.outcome ? REPORTED_OUTCOME_LABELS[v.outcome] : ''}`.toLowerCase();
            if (!blob.includes(q))
                return false;
        }
        return true;
    });
}
function sortTableRows(values) {
    const { sortKey, sortDir } = tableState;
    const mul = sortDir === 'asc' ? 1 : -1;
    const cmp = (a, b) => {
        let av, bv;
        if (sortKey === 'timestamp') {
            av = Number(new Date(a.timestamp));
            bv = Number(new Date(b.timestamp));
        }
        else if (sortKey === 'num_qubits') {
            av = Number(a.num_qubits ?? Number.NEGATIVE_INFINITY);
            bv = Number(b.num_qubits ?? Number.NEGATIVE_INFINITY);
        }
        else if (sortKey === 'provider') {
            av = String(a.provider || '');
            bv = String(b.provider || '');
        }
        else if (sortKey === 'hardware_manufacturer')
            return compareManufacturers(a.manufacturer, b.manufacturer, sortDir);
        else if (sortKey === 'device') {
            av = String(a.device || '');
            bv = String(b.device || '');
        }
        else if (sortKey === 'benchmark') {
            av = String(a.benchmark || '');
            bv = String(b.benchmark || '');
        }
        else if (typeof sortKey === 'string' && sortKey.startsWith('metric:')) {
            const id = sortKey.slice('metric:'.length);
            av = getMetricSortValue(a, id);
            bv = getMetricSortValue(b, id);
        }
        else {
            av = 0;
            bv = 0;
        }
        if (av < bv)
            return -1 * mul;
        if (av > bv)
            return 1 * mul;
        return 0;
    };
    values.sort(cmp);
}
function renderStaticTable(values) {
    const container = ensureTableUI();
    const wrap = document.getElementById('smart-table-wrap');
    const skeletonTable = document.getElementById('skeleton');
    if (!container || !wrap)
        return;
    if (skeletonTable)
        skeletonTable.style.display = 'block';
    const metric = getActiveMetric();
    // Init filters if first time
    populateSmartFilters(values);
    // Apply filters, then collapse duplicate records per device/benchmark instance.
    // Dedupe runs after the filters so timestamp deep-links still pin their exact record.
    const working = dedupeRunsForDisplayWithMetric(applyTableFilters(values.slice()), metric.id);
    // Distinct results can share a device/benchmark while differing in params other
    // than qubit count (e.g. num_layers); badge those so sibling rows stay tellable apart.
    const variantSummaries = variantParamSummaries(working, VARIANT_BADGE_EXCLUDED_PARAMS);
    sortTableRows(working);
    const table = document.createElement('table');
    table.className = 'smart-table';
    const sortIcon = (key) => (tableState.sortKey === key
        ? `<span class="sort-icon" aria-hidden="true">${tableState.sortDir === 'asc' ? '▲' : '▼'}</span>`
        : '');
    // Build metric columns dynamically
    let metricDefs = Array.isArray(allMetricDefs) && allMetricDefs.length ? allMetricDefs : [];
    if (!metricDefs.length) {
        const ids = Array.from(collectMetricIdsWithValues(working));
        metricDefs = ids.map(id => ({ id, label: id, unit: '', scale: 'linear', format: null }));
    }
    const metricHeaders = metricDefs.map((def) => `<th data-sort="metric:${escapeAttr(def.id)}" class="sortable num">${escapeHtml(buildMetricLabel(def))}${sortIcon(`metric:${def.id}`)}</th>`).join('');
    table.innerHTML = `
	    <thead>
	      <tr>
	        <th data-sort="provider" class="sortable">Provider${sortIcon('provider')}</th>
	        <th data-sort="hardware_manufacturer" class="sortable" tabindex="0">Manufacturer${sortIcon('hardware_manufacturer')}</th>
	        <th data-sort="device" class="sortable">Device${sortIcon('device')}</th>
	        <th data-sort="benchmark" class="sortable">Benchmark${sortIcon('benchmark')}</th>
	        <th data-sort="num_qubits" class="sortable num"><span class="th-help" tabindex="0" data-tip="results-qubits">Benchmark size (qubits)</span>${sortIcon('num_qubits')}</th>
	        ${metricHeaders}
	        <th data-sort="timestamp" class="sortable num">Date${sortIcon('timestamp')}</th>
	      </tr>
	    </thead>
	    <tbody></tbody>
	  `;
    const tbody = table.querySelector('tbody');
    working.forEach(run => {
        const metricValue = getMetricValue(run, metric.id);
        const err = getMetricError(run, metric.id);
        const formatted = formatMetricValue(metricValue, metric.format || '.3f', metric.unit);
        const display = err !== null
            ? `${formatted} ± ${formatMetricValue(err, metric.format || '.3f', metric.unit)}`
            : formatted;
        const tr = document.createElement('tr');
        const lifecycle = getPlatformLifecycle(String(run.provider || ''), String(run.device || ''));
        if (lifecycle?.status === 'retired') {
            tr.className = 'results-row--retired';
        }
        const deviceHref = `#`;
        const benchHref = `#`;
        const deviceLabel = renderDeviceLabelHtml(String(run.provider || ''), String(run.device || ''));
        const metricCells = metricDefs.map((def) => {
            const mv = getMetricValue(run, def.id);
            const me = getMetricError(run, def.id);
            const disp = me !== null && me !== undefined && Number.isFinite(Number(me))
                ? `${formatMetricValue(mv, def.format || '.3f', def.unit)} ± ${formatMetricValue(me, def.format || '.3f', def.unit)}`
                : formatMetricValue(mv, def.format || '.3f', def.unit);
            const isScore = def.id === 'score';
            // An outcome record has no score; show what was reported where the score would be.
            const outcomeChip = isScore && mv === null ? renderRunOutcomeChipHtml(run) : '';
            const content = isScore ? `<a href="#" class="metric-link" data-role="score">${outcomeChip || disp}</a>` : disp;
            return `<td class="num">${content}</td>`;
        }).join('');
        const variantLabel = variantSummaries.get(run) || '';
        const variantBadge = variantLabel
            ? ` <span class="param-badge" title="Parameters distinguishing this result from others of the same benchmark on this device">${escapeHtml(variantLabel)}</span>`
            : '';
        tr.innerHTML = `
      <td>${escapeHtml(run.provider || '')}</td>
      <td>${escapeHtml(manufacturerLabel(run))}</td>
      <td><a href="${deviceHref}" class="metric-link" data-role="device">${deviceLabel}</a></td>
      <td><a href="${benchHref}" class="metric-link" data-role="benchmark">${escapeHtml(run.benchmark || '')}</a>${variantBadge}</td>
      <td class="num">${run.num_qubits !== undefined && run.num_qubits !== null ? escapeHtml(String(run.num_qubits)) : '—'}</td>
      ${metricCells}
      <td class="num">${escapeHtml(formatDateOnly(run.timestamp))}</td>`;
        tbody.appendChild(tr);
        // Make entire row clickable to open details
        tr.style.cursor = 'pointer';
        tr.addEventListener('click', (ev) => {
            ev.preventDefault();
            openRunDetail(run);
        });
        // Make score cell clickable to open details
        const scoreLink = tr.querySelector('a.metric-link[data-role="score"]');
        if (scoreLink) {
            scoreLink.addEventListener('click', (ev) => { ev.preventDefault(); openRunDetail(run); });
        }
        // Make device cell open detail (instead of jumping to platforms)
        const deviceLink = tr.querySelector('a.metric-link[data-role="device"]');
        if (deviceLink) {
            deviceLink.addEventListener('click', (ev) => { ev.preventDefault(); openRunDetail(run); });
        }
        // Make benchmark cell open detail (to view parameters)
        const benchLink = tr.querySelector('a.metric-link[data-role="benchmark"]');
        if (benchLink) {
            benchLink.addEventListener('click', (ev) => { ev.preventDefault(); openRunDetail(run); });
        }
    });
    // Attach sort handlers
    table.querySelectorAll('th[data-sort]')
        .forEach((th) => {
        const isSorted = String(th.getAttribute('data-sort')) === tableState.sortKey;
        th.setAttribute('aria-sort', isSorted ? (tableState.sortDir === 'asc' ? 'ascending' : 'descending') : 'none');
        th.addEventListener('keydown', (ev) => {
            if (ev.key !== 'Enter' && ev.key !== ' ')
                return;
            ev.preventDefault();
            th.click();
        });
        th.addEventListener('click', () => {
            const key = String(th.getAttribute('data-sort'));
            if (tableState.sortKey === key) {
                tableState.sortDir = tableState.sortDir === 'asc' ? 'desc' : 'asc';
            }
            else {
                tableState.sortKey = key;
                const isNumeric = key === 'timestamp' || key === 'num_qubits' || (typeof key === 'string' && key.startsWith('metric:'));
                tableState.sortDir = isNumeric ? 'desc' : 'asc';
            }
            renderStaticTable(values);
        });
    });
    // Wire filter controls (debounced text)
    const qInput = document.getElementById('smart-q');
    const provSel = document.getElementById('smart-provider');
    const manufacturerSel = document.getElementById('smart-manufacturer');
    const devSel = document.getElementById('smart-device');
    const benchSel = document.getElementById('smart-benchmark');
    const resetBtn = document.getElementById('smart-reset');
    let qTimer;
    if (qInput) {
        qInput.value = tableState.filterText || '';
        qInput.oninput = () => {
            clearTimeout(qTimer);
            qTimer = setTimeout(() => { tableState.filterText = qInput.value || ''; renderStaticTable(values); }, 150);
        };
    }
    provSel && (provSel.onchange = () => { tableState.filterProvider = provSel.value; renderStaticTable(values); });
    manufacturerSel && (manufacturerSel.onchange = () => { tableState.filterManufacturer = manufacturerSel.value; renderStaticTable(values); });
    devSel && (devSel.onchange = () => { tableState.filterDevice = devSel.value; renderStaticTable(values); });
    benchSel && (benchSel.onchange = () => { tableState.filterBenchmark = benchSel.value; renderStaticTable(values); });
    resetBtn && (resetBtn.onclick = () => {
        tableState = { ...DEFAULT_TABLE_STATE };
        renderStaticTable(values);
    });
    wrap.innerHTML = '';
    wrap.appendChild(table);
    bindTableTooltips(table);
    if (skeletonTable)
        skeletonTable.style.display = 'none';
}
async function drawTable() {
    try {
        const data = await loadBenchmarks();
        // Always include all runs, independent from chart filters
        renderStaticTable(Array.isArray(data) ? data : []);
        if (pendingResultsTableCenterScroll) {
            pendingResultsTableCenterScroll = false;
            requestAnimationFrame(() => {
                const table = document.getElementById('benchmarks-table-wrap') || document.getElementById('panel-table');
                table?.scrollIntoView({ block: 'center', behavior: 'auto' });
            });
        }
    }
    catch (err) {
        const container = document.getElementById('table-static');
        if (container) {
            container.innerHTML = '<div style="padding:12px;color:#f88">Failed to render table.</div>';
        }
        const skeletonTable = document.getElementById('skeleton');
        if (skeletonTable)
            skeletonTable.style.display = 'none';
    }
}
async function drawChart() {
    const token = ++renderSequence;
    setChartDownloadEnabled(false);
    const configuration = graphGroups.find(group => group.key === graphConfigurationSelect?.value);
    const filtered = configuration?.runs.filter(matchesGraphFilters) ?? [];
    const availableMetricDefs = refreshMetricOptions(filtered);
    if (!availableMetricDefs.length) {
        return;
    }
    const metric = getActiveMetric();
    updateChartHeading(metric);
    const dedupedRuns = dedupeRunsForDisplay(filtered, recordAggMode, run => getMetricValue(run, metric.id), { singleConfiguration: true });
    const chartValues = dedupedRuns
        .map(run => {
        const metricValue = getMetricValue(run, metric.id);
        if (metricValue === null)
            return null;
        if (metric.scale === 'log' && metricValue <= 0)
            return null;
        const metricError = getMetricError(run, metric.id);
        let metricLower = null;
        let metricUpper = null;
        if (metricError !== null) {
            metricLower = metricValue - metricError;
            metricUpper = metricValue + metricError;
            if (metric.scale === 'log' && (metricLower <= 0 || metricUpper <= 0)) {
                metricLower = null;
                metricUpper = null;
            }
        }
        return { ...run, manufacturer: manufacturerLabel(run), metricValue, metricError, metricLower, metricUpper, configuration: configuration.label };
    })
        .filter(Boolean);
    await renderChart(chartValues, token, metric, graphBenchmarkSelect?.value || '', configuration?.label || '');
}
async function initBenchmarksView() {
    const el = document.getElementById('chart');
    const skeletonGraph = document.getElementById('skeleton-graph');
    setChartDownloadEnabled(false);
    try {
        const [config, data, platformData] = await Promise.all([
            loadAppConfig(),
            loadBenchmarks(),
            loadPlatformsIndex(),
        ]);
        rawBenchmarks = Array.isArray(data) ? data : [];
        const platforms = Array.isArray(platformData?.platforms) ? platformData.platforms : [];
        setPlatformsIndexCache(platforms);
        if (!rawBenchmarks.length) {
            if (el) {
                el.innerHTML = '<div class="chart-empty">No benchmark data available.</div>';
            }
            if (skeletonGraph)
                skeletonGraph.style.display = 'none';
            return;
        }
        setupMetrics(rawBenchmarks, config);
        setupFilters(rawBenchmarks);
        await drawChart();
        await drawTable();
    }
    catch (err) {
        console.error('[chart] initialization failed:', err);
        if (el) {
            el.innerHTML = '<div style="padding:12px;color:#f88">Unable to load chart data.</div>';
        }
        if (skeletonGraph)
            skeletonGraph.style.display = 'none';
    }
}
initBenchmarksView();
async function injectFooter() {
    const slot = document.getElementById('footer-slot');
    if (!slot)
        return;
    try {
        const resp = await fetch('./footer.html', { cache: 'no-store' });
        if (!resp.ok)
            throw new Error(`HTTP ${resp.status} loading footer.html`);
        const markup = await resp.text();
        slot.innerHTML = markup;
        const yearEl = slot.querySelector('#footer-year');
        if (yearEl) {
            yearEl.textContent = String(new Date().getFullYear());
        }
    }
    catch (err) {
        console.warn('[footer] load failed:', err);
        slot.innerHTML = '<footer class="site-footer"><div class="footer-inner"><small>Metriq — footer unavailable.</small></div></footer>';
    }
}
injectFooter();
