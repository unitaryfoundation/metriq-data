// ---- Record aggregation helpers ----
// Pure functions shared by the app (main.ts) and the Node test suite.
//
// The dataset can contain multiple records for the same provider/device/
// benchmark. Records are true duplicates only when they also represent the
// same benchmark instance — matching params up to sampling-effort settings.
// Records that differ in a meaningful parameter (e.g. num_qubits) are
// distinct results and must all stay visible.
export const DEFAULT_HIDDEN_PROVIDERS = ['local'];
export const RECORD_OUTCOMES = ['error', 'unsupported', 'not_applicable'];
export function normalizeRecordOutcome(value) {
    return typeof value === 'string' && RECORD_OUTCOMES.includes(value)
        ? value
        : null;
}
function optionalText(value) {
    if (typeof value !== 'string')
        return null;
    const trimmed = value.trim();
    return trimmed ? trimmed : null;
}
export function normalizeRecordOutcomeDetail(value) {
    if (value === null || typeof value !== 'object' || Array.isArray(value))
        return null;
    const detail = value;
    const normalized = {
        reason: optionalText(detail.reason),
        errorMessage: optionalText(detail.error_message),
        source: optionalText(detail.source),
        sourceUrl: optionalText(detail.source_url),
    };
    return Object.values(normalized).some((v) => v !== null) ? normalized : null;
}
// Providers can remain in metriq-data as source-of-truth records while being
// omitted from a particular UI deployment (for example, local simulators on
// the production website). Matching is case-insensitive and whitespace-safe.
export function hiddenProvidersFromConfig(config) {
    const providers = Array.isArray(config?.hiddenProviders)
        ? config.hiddenProviders
        : DEFAULT_HIDDEN_PROVIDERS;
    return new Set(providers
        .map((provider) => String(provider ?? '').trim().toLowerCase())
        .filter(Boolean));
}
export function isProviderHidden(provider, config) {
    const normalized = String(provider ?? '').trim().toLowerCase();
    return Boolean(normalized) && hiddenProvidersFromConfig(config).has(normalized);
}
export function withoutHiddenProviders(items, config) {
    if (!Array.isArray(items))
        return [];
    const hidden = hiddenProvidersFromConfig(config);
    if (!hidden.size)
        return items.slice();
    return items.filter((item) => !hidden.has(String(item?.provider ?? '').trim().toLowerCase()));
}
// Params that describe sampling effort rather than the benchmark instance.
export const RECORD_SIG_EXCLUDED_PARAMS = new Set(['shots', 'num_circuits', 'num_random_trials', 'trials', 'seed', 'confidence_level']);
// Benchmark size key per benchmark: mirror-circuits use width, eplg uses num_qubits_in_chain.
export const WIDTH_PARAM_KEYS = ['num_qubits', 'max_qubits', 'width', 'num_qubits_in_chain'];
export function parseNumQubits(value) {
    if (typeof value === 'number' && Number.isFinite(value))
        return value;
    if (typeof value === 'string') {
        const trimmed = value.trim();
        if (!trimmed)
            return null;
        const num = Number(trimmed);
        if (Number.isFinite(num))
            return num;
    }
    return null;
}
export function benchmarkWidthFromParams(params) {
    const p = (params && typeof params === 'object') ? params : {};
    for (const key of WIDTH_PARAM_KEYS) {
        const width = parseNumQubits(p[key]);
        if (width !== null)
            return width;
    }
    return null;
}
// Raw ETL fields used to match and score runs in both the dashboard and the static results.
export function benchmarkRecord(row) {
    const provider = row?.provider ?? 'Unknown';
    const device = row?.device ?? 'Unknown';
    const timestamp = row?.timestamp ?? null;
    const params = (row && typeof row.params === 'object') ? row.params : {};
    const jobType = row?.job_type ?? null;
    const benchmark = params?.benchmark_name ?? jobType ?? 'Unknown';
    const num_qubits = benchmarkWidthFromParams(params);
    const rawResults = (row && typeof row.results === 'object' && row.results != null) ? row.results : {};
    const rawErrors = (row && typeof row.errors === 'object' && row.errors != null) ? row.errors : {};
    const rawDirections = (row && typeof row.directions === 'object' && row.directions != null) ? row.directions : {};
    const rawParams = params;
    const normalizationBaselines = row?.normalization_baselines ?? {};
    const normalizedScores = (row && typeof row.normalized_scores === 'object' && row.normalized_scores != null)
        ? row.normalized_scores
        : {};
    return {
        provider, device, benchmark, timestamp, rawResults, rawErrors, rawDirections, rawParams,
        num_qubits, normalizedScores, normalizationBaselines,
    };
}
export function recordInstanceSig(params) {
    const p = (params && typeof params === 'object') ? params : {};
    const keys = Object.keys(p).filter((k) => !RECORD_SIG_EXCLUDED_PARAMS.has(k)).sort();
    return JSON.stringify(keys.map((k) => [k, p[k]]));
}
// Canonicalize reported workload parameters for cross-device graph comparisons.
// Results-table and score aggregation continue to use the original instance signature.
function graphParams(run) {
    const params = { ...run.rawParams };
    delete params.benchmark_name;
    for (const field of RECORD_SIG_EXCLUDED_PARAMS) {
        // In CLOPS these counts define the timed workload.
        if (run.benchmark === 'CLOPS' && (field === 'num_circuits' || field === 'shots'))
            continue;
        delete params[field];
    }
    delete params.num_shots;
    if (run.benchmark === 'EPLG') {
        delete params.num_samples;
        // Bounded-offset fitting is opt-in; older records predate the switch.
        if (params.constrain_rb_offset_b === false)
            delete params.constrain_rb_offset_b;
    }
    const widthKey = run.benchmark === 'Mirror Circuits' ? 'width'
        : run.benchmark === 'EPLG' ? 'num_qubits_in_chain' : 'num_qubits';
    const min = parseNumQubits(params.min_qubits);
    const max = parseNumQubits(params.max_qubits);
    if (min !== null && min === max) {
        // Historical QED-C records express a single width as a one-element sweep.
        params.num_qubits = min;
        delete params.min_qubits;
        delete params.max_qubits;
        delete params.skip_qubits;
    }
    else if (min === null && max === null) {
        const width = parseNumQubits(params[widthKey]) ?? parseNumQubits(run.num_qubits);
        if (width !== null) {
            if (widthKey !== 'num_qubits')
                delete params[widthKey];
            params.num_qubits = width;
        }
    }
    if (Array.isArray(params.error_mitigation) && !params.error_mitigation.length)
        delete params.error_mitigation;
    return params;
}
function graphScaleLabel(benchmark, params) {
    if (params.max_qubits != null) {
        if (params.min_qubits == null)
            return `Up to ${params.max_qubits} qubits`;
        const step = params.skip_qubits != null ? ` (step ${params.skip_qubits})` : '';
        return `${params.min_qubits}–${params.max_qubits} qubits${step}`;
    }
    if (params.num_qubits != null) {
        const layers = params.num_layers != null ? ` · ${params.num_layers} layers` : '';
        return `${params.num_qubits} qubits${layers}`;
    }
    if (benchmark === 'BSEQ')
        return params.max_colors == null ? 'All colors' : `Up to ${params.max_colors} colors`;
    return 'Size not reported';
}
function stableParamJson(value) {
    return JSON.stringify(value, (_, entry) => entry && typeof entry === 'object' && !Array.isArray(entry)
        ? Object.fromEntries(Object.keys(entry).sort().map(k => [k, entry[k]]))
        : entry) ?? 'unreported';
}
/** Split runs of one benchmark into comparable configurations, across providers and devices. */
export function graphConfigurations(runs) {
    const groups = new Map();
    const byLabel = new Map();
    for (const run of runs) {
        const params = graphParams(run);
        const key = stableParamJson(params);
        let group = groups.get(key);
        if (!group) {
            const label = graphScaleLabel(run.benchmark, params);
            group = { key, label, runs: [] };
            groups.set(key, group);
            if (!byLabel.has(label))
                byLabel.set(label, []);
            byLabel.get(label).push({ group, params });
        }
        group.runs.push(run);
    }
    // Keep scale labels short. When two configurations share a width and depth,
    // add only the parameters that distinguish them (e.g. LR-QAOA graph type).
    for (const peers of byLabel.values()) {
        if (peers.length === 1)
            continue;
        const fields = Array.from(new Set(peers.flatMap(p => Object.keys(p.params)))).sort();
        const differences = fields.filter(field => new Set(peers.map(p => stableParamJson(p.params[field]))).size > 1);
        for (const { group, params } of peers) {
            const details = differences.map(field => `${field}=${stableParamJson(params[field])}`);
            group.label = [group.label, ...details].join(' · ');
        }
    }
    return Array.from(groups.values()).sort((a, b) => a.label.localeCompare(b.label, 'en', { numeric: true }) || a.key.localeCompare(b.key));
}
function runTimestampMs(run) {
    const t = Number(new Date(run?.timestamp));
    return Number.isFinite(t) ? t : Number.NEGATIVE_INFINITY;
}
export function getDeviceKey(provider, device) {
    return `${provider}::${device}`;
}
export function hardwareManufacturer(metadata) {
    return optionalText(metadata?.hardware_manufacturer) ?? '';
}
// The results feed can report the manufacturer on just one run per device.
// Resolve it across the full feed before filters or record selection hide that run.
export function buildRunManufacturerLookup(rows) {
    const latest = new Map();
    for (const row of rows) {
        const manufacturer = hardwareManufacturer(row?.device_metadata);
        if (!manufacturer || !row.provider || !row.device)
            continue;
        const key = getDeviceKey(row.provider, row.device);
        const timestamp = runTimestampMs(row);
        const previous = latest.get(key);
        if (!previous || timestamp > previous.timestamp)
            latest.set(key, { manufacturer, timestamp });
    }
    return (row) => hardwareManufacturer(row?.device_metadata)
        || latest.get(getDeviceKey(row?.provider, row?.device))?.manufacturer || '';
}
export function compareManufacturers(a, b, direction) {
    if (a === b)
        return 0;
    if (!a)
        return 1;
    if (!b)
        return -1;
    return a.localeCompare(b) * (direction === 'asc' ? 1 : -1);
}
export function isPreferredRecord(candidate, incumbent, mode, getValue) {
    const cv = getValue(candidate);
    const iv = getValue(incumbent);
    if (mode === 'latest') {
        // Newest record wins, but a record with a displayable value beats one
        // without (some records lack a metriq_score and would render as "—").
        if ((cv === null) !== (iv === null))
            return cv !== null;
        return runTimestampMs(candidate) > runTimestampMs(incumbent);
    }
    // 'all-time': higher metric value wins (surfaced metrics are higher-is-better);
    // records without a value lose, and ties go to the more recent record.
    const c = cv === null ? Number.NEGATIVE_INFINITY : cv;
    const i = iv === null ? Number.NEGATIVE_INFINITY : iv;
    if (c !== i)
        return c > i;
    return runTimestampMs(candidate) > runTimestampMs(incumbent);
}
// Collapse true duplicates — same provider/device/benchmark AND same instance
// signature — keeping one record per the aggregation mode. Records that differ
// in meaningful params (e.g. qubit count) land in different groups and are all
// returned. A graph already scoped to a single canonical configuration can
// skip the raw signature, which may differ between equivalent schema versions.
export function dedupeRunsForDisplay(runs, mode, getValue, { singleConfiguration = false } = {}) {
    if (!Array.isArray(runs) || runs.length <= 1)
        return Array.isArray(runs) ? runs : [];
    const byGroup = new Map();
    runs.forEach((run) => {
        const signature = singleConfiguration ? '' : recordInstanceSig(run?.rawParams);
        const key = `${String(run?.provider || '')}::${String(run?.device || '')}::${String(run?.benchmark || '')}::${signature}`;
        const prev = byGroup.get(key);
        if (!prev || isPreferredRecord(run, prev, mode, getValue)) {
            byGroup.set(key, run);
        }
    });
    return byGroup.size === runs.length ? runs : Array.from(byGroup.values());
}
// For displayed runs that share a provider/device/benchmark, summarize the
// params that distinguish each run from its siblings (e.g. "num_layers=4").
// Sampling-effort params and params listed in extraExcludedKeys (ones already
// shown elsewhere, like the benchmark size column) are left out. Runs
// with nothing to distinguish map to ''.
export function variantParamSummaries(runs, extraExcludedKeys = []) {
    const summaries = new Map();
    if (!Array.isArray(runs))
        return summaries;
    const excluded = new Set([...RECORD_SIG_EXCLUDED_PARAMS, ...extraExcludedKeys]);
    const groups = new Map();
    runs.forEach((run) => {
        const key = `${String(run?.provider || '')}::${String(run?.device || '')}::${String(run?.benchmark || '')}`;
        if (!groups.has(key))
            groups.set(key, []);
        groups.get(key).push(run);
        summaries.set(run, '');
    });
    groups.forEach((group) => {
        if (group.length <= 1)
            return;
        const paramsOf = (run) => (run?.rawParams && typeof run.rawParams === 'object') ? run.rawParams : {};
        const candidateKeys = new Set();
        group.forEach((run) => {
            Object.keys(paramsOf(run)).forEach((k) => { if (!excluded.has(k))
                candidateKeys.add(k); });
        });
        const varyingKeys = Array.from(candidateKeys).filter((k) => {
            const seen = new Set(group.map((run) => JSON.stringify(paramsOf(run)[k])));
            return seen.size > 1;
        }).sort();
        if (!varyingKeys.length)
            return;
        group.forEach((run) => {
            const p = paramsOf(run);
            const parts = varyingKeys
                .map((k) => {
                const v = p[k];
                if (v === undefined)
                    return `${k}=—`;
                return `${k}=${typeof v === 'object' ? JSON.stringify(v) : String(v)}`;
            });
            summaries.set(run, parts.join(', '));
        });
    });
    return summaries;
}
