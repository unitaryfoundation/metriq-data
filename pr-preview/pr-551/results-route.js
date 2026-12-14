export function graphRouteParams(selection, available) {
    const params = { view: 'results', results_tab: 'graph', records: selection.recordMode };
    if (selection.provider)
        params.results_provider = selection.provider;
    if (selection.benchmark)
        params.results_benchmark = selection.benchmark;
    if (selection.configuration)
        params.results_configuration = selection.configuration;
    const selected = available.filter(name => selection.manufacturers.includes(name));
    if (selected.length !== available.length)
        params.results_manufacturers = JSON.stringify(selected);
    return params;
}
export function manufacturersFromRoute(value, available) {
    if (value === undefined)
        return [...available];
    try {
        const names = JSON.parse(value);
        if (Array.isArray(names))
            return available.filter(name => names.includes(name));
    }
    catch {
        // An unrecognized selection should never broaden a shared comparison.
    }
    return [];
}
